#include "models/qwen4/internal.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/log.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/small_gemm.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "models/common/weight_helpers.h"
#include "nn/moe.h"
#include "kernels/rope/rope.h"
#include "models/common/suffix.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <initializer_list>
#include <optional>
#include <vector>

#include "models/qwen4/forward_helpers.h"

namespace seppia::models::qwen4 {

nn::Linear Qwen4Runtime::make_linear(const weights::Dense& w) const noexcept {
    nn::Linear lin{};
    lin.w = w;
    lin.facts = &cfg_.facts;
    lin.paths = &cfg_.profile.precision.paths;
    return lin;
}

nn::LmHead Qwen4Runtime::make_lm_head() const noexcept {
    nn::LmHead head{};
    head.w = weights_->lm_head;
    head.facts = &cfg_.facts;
    head.paths = &cfg_.profile.precision.paths;
    return head;
}

int Qwen4Runtime::prefill_chunk_cap() const noexcept {
    int cap = std::max(1, std::min(cfg_.profile.prefill_chunk_tokens, 2048));
    if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    return cap;
}

Qwen4Runtime::QuantAct Qwen4Runtime::prepare_prefill_act(
    nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
    std::initializer_list<const weights::Dense*> ws) const {
    QuantAct act{};
    if (x.rows <= kernels::dense::k_max_decode_m || x.cols < 256 || (x.cols % 16) != 0) return act;
    const bool use_fp8 = cfg_.facts.has_fp8 && x.rows >= 64;
    const bool use_int8 = !cfg_.facts.has_fp8 && cfg_.facts.cc_major >= 8 && x.rows >= 256;

    if (use_fp8 || use_int8) {
        int eligible = 0;
        for (const weights::Dense* w : ws) {
            if (w == nullptr || w->data == nullptr) continue;
            const bool ok =
                use_fp8 ? can_prefill_quant_dense(*w, x.rows) : can_prefill_int8_sm86(*w, x.rows);
            if (ok) ++eligible;
        }
        if (eligible >= 2) {
            const int m_pad = math::align_up(x.rows, 16);
            act.rows = x.rows;
            act.m_pad = m_pad;
            act.cols = x.cols;
            act.is_fp8 = use_fp8;
            act.active = true;
            if (use_fp8) {
                auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
                auto x_scales = c.alloc<float>(m_pad, 1);
                act.data = x_fp8.data;
                act.scales = x_scales.data;
                if (!c.is_measuring()) {
                    kernels::dense::quantize_act_fp8(x.data, x.rows, x.cols, x_fp8.data,
                                                     x_scales.data, c.stream);
                    if (m_pad != x.rows) {
                        CUDA_CHECK(cudaMemsetAsync(
                            x_fp8.data + static_cast<std::size_t>(x.rows) * x.cols, 0,
                            static_cast<std::size_t>(m_pad - x.rows) * x.cols, c.stream));
                    }
                }
            } else {
                auto x_i8 = c.alloc<int8_t>(m_pad, x.cols);
                auto x_scales = c.alloc<float>(m_pad, 1);
                act.data = x_i8.data;
                act.scales = x_scales.data;
                if (!c.is_measuring()) {
                    kernels::dense::quantize_act_int8(x.data, 1, x.rows, m_pad, x.cols, x_i8.data,
                                                      x_scales.data, c.stream);
                }
            }
            return act;
        }
    }

    if (cfg_.facts.cc_major >= 8 && x.rows <= kernels::dense::k_small_gemm_max_m &&
        (x.cols & 255) == 0) {
        int small_eligible = 0;
        bool needs_sum = false;
        for (const weights::Dense* w : ws) {
            if (w == nullptr || w->data == nullptr) continue;
            const bool handled_large =
                (cfg_.facts.has_fp8 && can_prefill_quant_dense(*w, x.rows)) ||
                (!cfg_.facts.has_fp8 && can_prefill_int8_sm86(*w, x.rows));
            if (handled_large || !kernels::dense::supports_small_gemm_q8(*w, x.rows)) continue;
            ++small_eligible;
            needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
        }
        if (small_eligible >= 2) {
            auto qws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(x.rows, x.cols));
            act.data = qws.data;
            act.ws_bytes = qws.bytes;
            act.rows = x.rows;
            act.cols = x.cols;
            act.is_q8_small = true;
            act.has_sum = needs_sum;
            act.active = true;
            if (!c.is_measuring()) {
                kernels::dense::prepare_small_gemm_q8(x.data, x.rows, x.cols, needs_sum, qws.data,
                                                      qws.bytes, c.stream);
            }
            return act;
        }
    }
    return act;
}

void Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                   nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> out,
                                   const QuantAct* prefill_act) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16: shape mismatch");
    if (kernels::dense::supports_bf16_row1_dot(w) &&
        (c.is_measuring() || (reinterpret_cast<std::uintptr_t>(x.data) & 15u) == 0u)) {
        if (c.is_measuring()) return;
        kernels::dense::bf16_row1_dot(x.data, x.rows, w, out.data, c.stream);
        return;
    }
    if (kernels::dense::supports_gemv(w, x.rows)) {
        if (w.format == weights::DenseFormat::exl3) {
            auto sc = c.scope();
            auto ws = c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(x.rows, w, cfg_.facts.sms));
            if (c.is_measuring()) return;
            kernels::dense::exl3_gemv(x.data, x.rows, w, nullptr, out.data, ws.data, ws.bytes,
                                      cfg_.facts.sms, c.stream);
            return;
        }
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                  cfg_.profile.precision.paths, c.stream);
        return;
    }
    if (can_prefill_quant_dense(w, x.rows) && cfg_.facts.has_fp8) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        const int n_pad = math::align_up(w.rows, 16);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_fp8 && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols;
        auto w_fp8 = c.alloc<uint8_t>(n_pad, w.cols);
        auto w_scales = c.alloc<float>(n_pad, 1);
        nn::Tensor<uint8_t> x_fp8_local{};
        nn::Tensor<float> x_scales_local{};
        if (!reuse_x) {
            x_fp8_local = c.alloc<uint8_t>(m_pad, w.cols);
            x_scales_local = c.alloc<float>(m_pad, 1);
        }
        const bool need_y_pad = (m_pad != x.rows) || (n_pad != w.rows);
        if (w.format == weights::DenseFormat::exl3) {
            auto dq_sc = c.scope();
            auto stage = c.alloc_ws(kernels::dense::exl3_dequant_fp8_stage_bytes(w));
            if (!c.is_measuring()) {
                kernels::dense::exl3_dequant_fp8_rows(w, w_fp8.data, w_scales.data, stage.data,
                                                      stage.bytes, c.stream);
            }
        }
        auto y_pad = (need_y_pad || c.is_measuring()) ? c.alloc<__nv_bfloat16>(m_pad, n_pad) : out;
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) return;
        const void* x_q_ptr = reuse_x ? prefill_act->data : x_fp8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, w.cols, x_fp8_local.data,
                                             x_scales_local.data, c.stream);
            if (m_pad != x.rows) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8_local.data + static_cast<std::size_t>(x.rows) * w.cols, 0,
                    static_cast<std::size_t>(m_pad - x.rows) * w.cols, c.stream));
            }
        }
        if (w.format != weights::DenseFormat::exl3) {
            kernels::dense::dequant_fp8_rows(w, w_fp8.data, w_scales.data, c.stream);
        }
        if (n_pad != w.rows) {
            CUDA_CHECK(cudaMemsetAsync(
                w_fp8.data + static_cast<std::size_t>(w.rows) * w.cols, 0,
                static_cast<std::size_t>(n_pad - w.rows) * w.cols, c.stream));
            CUDA_CHECK(cudaMemsetAsync(w_scales.data + w.rows, 0,
                                       static_cast<std::size_t>(n_pad - w.rows) * sizeof(float),
                                       c.stream));
        }
        const bool ok = kernels::blas::fp8_gemm(
            x_q_ptr, w.cols, w_fp8.data, w.cols, y_pad.data, n_pad, false, m_pad, n_pad, w.cols,
            false, blas_ws.data, blas_ws.bytes, c.stream, cfg_.profile.precision.paths.prefill_gemm,
            cfg_.facts.sms);
        if (ok) {
            if (!need_y_pad && (w.rows % 8) == 0) {
                kernels::dense::scale_bf16_rows_cols(out.data, w.rows, x_s_ptr, w_scales.data,
                                                     x.rows, w.rows, c.stream);
            } else {
                kernels_q4::scale_bf16_unpad(y_pad.data, n_pad, out.data, w.rows, x_s_ptr,
                                             w_scales.data, x.rows, w.rows, c.stream);
            }
            return;
        }
        perf::state().note("fp8_gemm_fallback", "fp8_gemm unsupported; using bf16 linear");
    } else if (can_prefill_int8_sm86(w, x.rows) && !cfg_.facts.has_fp8 &&
               cfg_.facts.cc_major >= 8) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        const int n_pad = math::align_up(w.rows, 16);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             !prefill_act->is_fp8 && !prefill_act->is_q8_small &&
                             prefill_act->rows == x.rows && prefill_act->cols == w.cols;
        auto w_i8 = c.alloc<int8_t>(n_pad, w.cols);
        auto w_scales = c.alloc<float>(n_pad, 1);
        nn::Tensor<int8_t> x_i8_local{};
        nn::Tensor<float> x_scales_local{};
        if (!reuse_x) {
            x_i8_local = c.alloc<int8_t>(m_pad, w.cols);
            x_scales_local = c.alloc<float>(m_pad, 1);
        }
        {
            auto dq_sc = c.scope();
            auto w_bf16 = c.alloc<__nv_bfloat16>(w.rows, w.cols);
            if (!c.is_measuring()) {
                kernels::dense::dequant_rows(w, w_bf16.data, c.stream);
                kernels::dense::quantize_act_int8(w_bf16.data, 1, w.rows, n_pad, w.cols, w_i8.data,
                                                  w_scales.data, c.stream);
            }
        }
        constexpr std::size_t k_max_i32_tile_bytes = std::size_t{48} << 20;
        const std::size_t row_i32_bytes = static_cast<std::size_t>(n_pad) * sizeof(int32_t);
        int m_tile = m_pad;
        if (row_i32_bytes > 0) {
            const int fit = static_cast<int>(k_max_i32_tile_bytes / row_i32_bytes);
            m_tile = std::clamp(fit & ~15, 16, m_pad);
        }
        auto y_i32 = c.alloc<int32_t>(m_tile, n_pad);
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) return;
        const auto* x_q_ptr =
            reuse_x ? static_cast<const int8_t*>(prefill_act->data) : x_i8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, m_pad, w.cols, x_i8_local.data,
                                              x_scales_local.data, c.stream);
        }
        bool ok = true;
        for (int r0 = 0; r0 < x.rows; r0 += m_tile) {
            const int r_rows = std::min(m_tile, x.rows - r0);
            const int r_pad = math::align_up(r_rows, 16);
            ok = kernels::blas::int8_gemm(
                x_q_ptr + static_cast<std::size_t>(r0) * w.cols, w.cols, w_i8.data, w.cols,
                y_i32.data, n_pad, r_pad, n_pad, w.cols, blas_ws.data, blas_ws.bytes, c.stream,
                cfg_.profile.precision.paths.prefill_gemm, cfg_.facts.sms);
            if (!ok) break;
            auto* dst_row = out.data + static_cast<std::size_t>(r0) * w.rows;
            if (n_pad == w.rows && (w.rows % 8) == 0) {
                kernels::dense::scale_i32_to_bf16(y_i32.data, n_pad, dst_row, w.rows, x_s_ptr + r0,
                                                  w_scales.data, r_rows, w.rows, c.stream);
            } else {
                kernels_q4::scale_i32_to_bf16_unpad(y_i32.data, n_pad, dst_row, w.rows,
                                                    x_s_ptr + r0, w_scales.data, r_rows, w.rows,
                                                    c.stream);
            }
        }
        if (ok) return;
        perf::state().note("int8_gemm_fallback", "int8_gemm unsupported; using bf16 linear");
    } else if (cfg_.facts.cc_major >= 8 && kernels::dense::supports_small_gemm_q8(w, x.rows)) {
        const bool needs_sum = kernels::dense::q8_1_needs_sum(w.format);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_q8_small && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols && (!needs_sum || prefill_act->has_sum);
        if (reuse_x) {
            if (c.is_measuring()) return;
            kernels::dense::small_gemm_bf16(x.data, x.rows, w.cols, w, out.data, prefill_act->data,
                                            prefill_act->ws_bytes, true, cfg_.facts,
                                            cfg_.profile.precision.paths, c.stream);
            return;
        }
        auto sc = c.scope();
        auto qws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(x.rows, w.cols));
        if (c.is_measuring()) return;
        kernels::dense::small_gemm_bf16(x.data, x.rows, w.cols, w, out.data, qws.data, qws.bytes,
                                        false, cfg_.facts, cfg_.profile.precision.paths, c.stream);
        return;
    }
    make_linear(w).forward(c, x, out);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                                        nn::Tensor<const __nv_bfloat16> x,
                                                        const QuantAct* prefill_act) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16(c, w, x, out, prefill_act);
    return out;
}

void Qwen4Runtime::run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                            nn::Tensor<const __nv_bfloat16> x,
                                            nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                            const QuantAct* prefill_act, int q8_slot) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16_prepared: shape mismatch");
    if (q8_ready && kernels::dense::can_prepare_q8_1(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16_prepared(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream, q8_slot);
        return;
    }
    run_linear_bf16(c, w, x, out, prefill_act);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16_prepared(
    nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
    const QuantAct* prefill_act, int q8_slot) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16_prepared(c, w, x, out, q8_ready, prefill_act, q8_slot);
    return out;
}

const float* Qwen4Runtime::next_layer_norm_w(int layer_idx, int end_layer,
                                             bool fuse_head_norm) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return nlw.has_ple ? nullptr : nlw.hc_attn.norm;
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return weights_->hc_head.norm;
    }
    return nullptr;
}

bool Qwen4Runtime::next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                          int tokens) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return !nlw.has_ple && hc_down_is_dp4a(nlw.hc_attn, tokens);
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return hc_down_is_dp4a(weights_->hc_head, tokens);
    }
    return false;
}


}  // namespace seppia::models::qwen4
