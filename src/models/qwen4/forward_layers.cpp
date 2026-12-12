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

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                                   nn::Tensor<const __nv_bfloat16> hc_state,
                                                   nn::Tensor<const __nv_bfloat16> pre_normed,
                                                   float* inject_out, bool xn_q8_ready,
                                                   bool emit_x_q8, uint16_t* taps, int num_taps,
                                                   int tap_slot, bool& x_q8_ready, int seg_layer_idx) const {
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_lowrank = model_.hc_lowrank > 0 ? model_.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    x_q8_ready = false;

    auto mixed = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();
    nn::Tensor<const __nv_bfloat16> xn = pre_normed;
    bool q8_xn = (pre_normed.rows > 0) && xn_q8_ready;
    if (pre_normed.rows == 0) {
        auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
        if (!c.is_measuring()) {
            const bool want_xn_q8 = hc_down_is_dp4a(hc, tokens);
            const kernels::dense::Q8Scratch q8_xn_buf =
                want_xn_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_NORM), c.stream, false);
            q8_xn = kernels_q4::grouped_rms_norm_bf16(
                hc_state.data, hc.norm, xn_buf.data, tokens, hc_count, hidden, model_.rms_norm_eps,
                c.stream, want_xn_q8 ? q8_xn_buf.qs : nullptr, want_xn_q8 ? q8_xn_buf.ds : nullptr);
        }
        xn = xn_buf;
        seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_NORM), c.stream, true);
    }

    const weights::Dense& down_w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    const int tail_rows = (inject_out != nullptr && hc.has_merged_down_inject()) ? hc_count : 0;
    const bool use_small_hc_mix =
        cfg_.facts.cc_major >= 8 && !emit_x_q8 &&
        (inject_out == nullptr || hc.has_merged_down_inject()) &&
        kernels::dense::supports_small_gemm_hc_mix(down_w, hc.up, tokens, hc_lowrank, tail_rows,
                                                   hc_count, hidden);
    if (use_small_hc_mix) {
        auto hws = c.alloc_ws(kernels::dense::small_gemm_hc_mix_scratch_bytes(
            tokens, hc_dim, down_w.rows, hc_lowrank));
        seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_DOWN), c.stream, false);
        if (!c.is_measuring()) {
            const bool want_tap =
                (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps);
            kernels::dense::small_gemm_hc_mix(
                xn.data, tokens, hc_dim, down_w, hc.up, hc_lowrank, tail_rows, hc_count, hidden,
                1.0f / static_cast<float>(hc_count), 2.0f, tail_rows > 0 ? inject_out : nullptr,
                mixed.data, want_tap ? taps : nullptr,
                want_tap ? static_cast<std::size_t>(num_taps) * hidden : 0u,
                want_tap ? static_cast<std::size_t>(tap_slot) * hidden : 0u, hws.data, hws.bytes,
                cfg_.facts, cfg_.profile.precision.paths, c.stream);
        }
        seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_DOWN), c.stream, true);
        return mixed;
    }
    const bool want_lo_q8 = kernels::dense::can_prepare_q8_1(hc.up, tokens);
    const bool use_fused_down =
        want_lo_q8 && (inject_out == nullptr || hc.has_merged_down_inject()) &&
        kernels::dense::can_gemv_silu_q8(down_w, tokens, hc_lowrank, tail_rows);
    const bool use_fused_up =
        kernels::dense::can_gemv_gated_mix(hc.up, tokens, hc_count, hidden);
    const int lo_q8_slot = (use_fused_down || use_fused_up) ? 1 : 0;
    bool lo_q8 = false;
    nn::Tensor<__nv_bfloat16> lo{nullptr, tokens, hc_lowrank};
    seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_DOWN), c.stream, false);
    if (use_fused_down) {
        lo_q8 = true;
        if (!c.is_measuring()) {
            kernels::dense::SiluQ8Spec spec{};
            spec.silu_rows = hc_lowrank;
            spec.tail_rows = tail_rows;
            spec.pre_scale = 1.0f / static_cast<float>(hc_count);
            spec.tail_scale = 2.0f;
            spec.q8_in_slot = 0;
            spec.q8_out_slot = lo_q8_slot;
            kernels::dense::gemv_silu_q8(xn.data, tokens, hc_dim, down_w, spec, q8_xn, nullptr,
                                         tail_rows > 0 ? inject_out : nullptr, cfg_.facts,
                                         cfg_.profile.precision.paths, c.stream);
        }
    } else {
        lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
        const bool emit_lo_q8 = !c.is_measuring() && want_lo_q8;
        const kernels::dense::Q8Scratch q8_lo =
            emit_lo_q8 ? kernels::dense::q8_1_scratch(lo_q8_slot) : kernels::dense::Q8Scratch{};
        if (hc.has_merged_down_inject()) {
            auto raw = run_linear_bf16_prepared(c, hc.down_inject, xn, q8_xn);
            if (!c.is_measuring()) {
                seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_SILU), c.stream, false);
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw.data, nullptr, lo.data, inject_out, tokens, hc_lowrank, hc_count, true,
                    c.stream, q8_lo.qs, q8_lo.ds);
                seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_SILU), c.stream, true);
            }
        } else {
            if (!q8_xn && inject_out != nullptr && hc.inject.data != nullptr) {
                q8_xn = prepare_shared_x(c, xn, {&hc.down, &hc.inject});
            }
            const QuantAct qx_hc =
                (inject_out != nullptr && hc.inject.data != nullptr)
                    ? prepare_prefill_act(c, xn, {&hc.down, &hc.inject})
                    : QuantAct{};
            auto raw_lo = run_linear_bf16_prepared(c, hc.down, xn, q8_xn, &qx_hc);
            nn::Tensor<__nv_bfloat16> raw_inj{};
            if (inject_out != nullptr && hc.inject.data != nullptr) {
                raw_inj = run_linear_bf16_prepared(c, hc.inject, xn, q8_xn, &qx_hc);
            }
            if (!c.is_measuring()) {
                seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_SILU), c.stream, false);
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw_lo.data, raw_inj.data, lo.data, inject_out, tokens, hc_lowrank, hc_count,
                    false, c.stream, q8_lo.qs, q8_lo.ds);
                seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_SILU), c.stream, true);
            }
        }
    }

    seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_DOWN), c.stream, true);
    seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_UP), c.stream, false);
    if (use_fused_up) {
        if (!c.is_measuring()) {
            kernels::dense::GatedMixSpec spec{};
            spec.groups = hc_count;
            spec.group_dim = hidden;
            spec.q8_in_slot = lo_q8_slot;
            spec.q8_out_slot = 0;
            spec.emit_q8 = emit_x_q8;
            if (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps) {
                spec.tap_out = taps;
                spec.tap_row_elems = static_cast<std::size_t>(num_taps) * hidden;
                spec.tap_col_offset = static_cast<std::size_t>(tap_slot) * hidden;
            }
            kernels::dense::gemv_gated_mix(lo.data, xn.data, tokens, hc_lowrank, hc.up, spec,
                                           lo_q8, mixed.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream);
        }
        seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_UP), c.stream, true);
        x_q8_ready = emit_x_q8;
    } else {
        auto gate = run_linear_bf16_prepared(c, hc.up, lo, lo_q8, nullptr, lo_q8_slot);
        seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_UP), c.stream, true);
        seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_PREMIX), c.stream, false);
        if (!c.is_measuring()) {
            const kernels::dense::Q8Scratch q8_x =
                emit_x_q8 ? kernels::dense::q8_1_scratch(0) : kernels::dense::Q8Scratch{};
            x_q8_ready = kernels_q4::hc_pre_mix(xn.data, gate.data, mixed.data, tokens, hidden,
                                                hc_count, c.stream, taps, num_taps, tap_slot,
                                                q8_x.qs, q8_x.ds);
        }
        seg_mark(*state_, seg_pair(seg_layer_idx, SEG_HC_PREMIX), c.stream, true);
    }
    return mixed;
}

void Qwen4Runtime::run_ple_layer(nn::Ctx& c, const LayerWeights& lw,
                                 nn::Tensor<__nv_bfloat16> hc_state, int tokens,
                                 const DeferredStash* deferred,
                                 const int32_t* ple_tokens_dev) const {
    if (!state_->has_ple || !lw.ple.valid() || tokens <= 0) return;

    const PleParams& pp = weights_->ple_table.params();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    auto tmp = c.scope();
    auto ple_emb = c.alloc<__nv_bfloat16>(tokens, pp.embed_dim);
    if (!c.is_measuring()) {
        if (weights_->ple_uva_dev_ptr != nullptr && ple_tokens_dev != nullptr) {
            const int8_t* tree_parent =
                (deferred != nullptr && deferred->tree_spec != nullptr)
                    ? deferred->tree_spec->parent
                    : nullptr;
            kernels_q4::ple_uva_gather_dequant_iq4_nl(
                weights_->ple_uva_dev_ptr, weights_->ple_dev_params, ple_tokens_dev,
                state_->dev_ple_prev, tree_parent, tokens, ple_emb.data, c.stream);
        } else {
            const weights::Storage st = weights_->ple_table.storage();
            if (const auto dfmt = model::storage_to_dense(st); dfmt.has_value()) {
                weights::Dense raw_d{state_->ple_dev_raw.data(), nullptr, nullptr, nullptr,
                                     tokens * pp.n_heads,        pp.head_dim, 0,   *dfmt};
                kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
            } else {
                kernels_q4::dequant_ple_scalar(state_->ple_dev_raw.data(), st,
                                               weights_->ple_table.fp8_scale(),
                                               tokens * pp.embed_dim, ple_emb.data, c.stream);
            }
        }
    }

    const bool q8_ple = prepare_shared_x(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    const QuantAct qx_ple = prepare_prefill_act(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    auto key = run_linear_bf16_prepared(c, lw.ple.key, ple_emb, q8_ple, &qx_ple);
    auto val = run_linear_bf16_prepared(c, lw.ple.value, ple_emb, q8_ple, &qx_ple);
    auto query = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);

    if (!c.is_measuring()) {
        kernels_q4::grouped_rms_norm_bf16(key.data, lw.ple.norm_key, key.data, tokens, hc_count,
                                          hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, query.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::ple_gate_value(key.data, query.data, val.data, gated.data, tokens, hc_count,
                                   hidden, c.stream);
        kernels_q4::grouped_rms_norm_bf16(gated.data, lw.ple.norm_conv, gated_norm.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        if (deferred != nullptr && deferred->ple_conv_in != nullptr) {
            kernels_q4::ple_dilated_conv1d_silu_add_deferred(
                gated_norm.data, gated.data, lw.ple.conv_w, state_->ple_conv, hc_state.data,
                deferred->ple_conv_in, tokens, hc_dim, pp.conv_k, pp.ngram_size,
                deferred->tree_spec, c.stream);
        } else {
            kernels_q4::ple_dilated_conv1d_silu_add(
                gated_norm.data, gated.data, lw.ple.conv_w, state_->ple_conv, state_->ple_conv,
                hc_state.data, tokens, hc_dim, pp.conv_k, pp.ngram_size, c.stream, nullptr, -1, 0);
        }
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_gdn_layer(nn::Ctx& c, const LayerWeights& lw,
                                                      int gdn_idx,
                                                      nn::Tensor<const __nv_bfloat16> x,
                                                      bool x_q8_ready, bool is_prefill,
                                                      const DeferredStash* deferred) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const kernels::gdn::Shape shape{
        .k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads,
        .v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads,
        .head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim,
        .conv_k = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model_.rms_norm_eps,
        .head_map = lw.gdn.head_map,
    };
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();

    seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_LIN), c.stream, false);
    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                          lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                          lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b,
                          lw.gdn.ba.data ? nullptr : &lw.gdn.a});

    const QuantAct qx_gdn =
        is_prefill ? prepare_prefill_act(c, x,
                                         {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                          lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                          lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b,
                                          lw.gdn.ba.data ? nullptr : &lw.gdn.a})
                   : QuantAct{};

    const bool use_deferred = (deferred != nullptr && deferred->gdn_qkv != nullptr);
    const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
    const bool merged_ba = (lw.gdn.ba.data != nullptr);
    const bool par_ba = !is_prefill && !c.is_measuring() && state_->aux_stream && q8_x &&
                        merged_qkvz && merged_ba &&
                        (lw.gdn.qkv_z.format == weights::DenseFormat::q5_k ||
                         lw.gdn.qkv_z.format == weights::DenseFormat::q6_k);
    const cudaStream_t gdn_main_stream = c.stream;
    const __nv_bfloat16* qkv_in = nullptr;
    const __nv_bfloat16* z_in = nullptr;
    int qkv_stride = qkv_dim;
    int z_stride = val_dim;
    nn::Tensor<__nv_bfloat16> ba{};
    nn::Tensor<__nv_bfloat16> b{};
    nn::Tensor<__nv_bfloat16> a{};
    if (par_ba) {
        ba = use_deferred ? nn::Tensor<__nv_bfloat16>{deferred->gdn_ba[gdn_idx], tokens,
                                                      2 * shape.v_heads}
                          : c.alloc<__nv_bfloat16>(tokens, 2 * shape.v_heads);
        state_->fork_event.record(gdn_main_stream);
    }
    if (merged_qkvz) {
        auto qkvz = run_linear_bf16_prepared(c, lw.gdn.qkv_z, x, q8_x, &qx_gdn);
        qkv_in = qkvz.data;
        z_in = qkvz.data ? (qkvz.data + qkv_dim) : nullptr;
        qkv_stride = qkv_dim + val_dim;
        z_stride = qkv_dim + val_dim;
    } else {
        auto qkv = run_linear_bf16_prepared(c, lw.gdn.qkv, x, q8_x, &qx_gdn);
        auto z = run_linear_bf16_prepared(c, lw.gdn.z, x, q8_x, &qx_gdn);
        qkv_in = qkv.data;
        z_in = z.data;
    }
    if (par_ba) {
        state_->fork_event.wait(state_->aux_stream.get());
        c.stream = state_->aux_stream.get();
        run_linear_bf16_prepared(c, lw.gdn.ba, x, ba, q8_x, &qx_gdn);
        state_->join_event.record(state_->aux_stream.get());
        c.stream = gdn_main_stream;
        if (tokens == 1) {
            b = {ba.data, 1, shape.v_heads};
            a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
        }
    }

    if (!par_ba) {
        if (merged_ba) {
            if (use_deferred) {
                ba = {deferred->gdn_ba[gdn_idx], tokens, 2 * shape.v_heads};
                run_linear_bf16_prepared(c, lw.gdn.ba, x, ba, q8_x, &qx_gdn);
            } else {
                ba = run_linear_bf16_prepared(c, lw.gdn.ba, x, q8_x, &qx_gdn);
            }
            if (tokens == 1) {
                b = {ba.data, 1, shape.v_heads};
                a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
            }
        } else {
            if (use_deferred) {
                __nv_bfloat16* const ba_base = deferred->gdn_ba[gdn_idx];
                b = {ba_base, tokens, shape.v_heads};
                a = {ba_base ? (ba_base + static_cast<std::size_t>(deferred->gdn_ba_split_stride) *
                                              shape.v_heads)
                             : nullptr,
                     tokens, shape.v_heads};
                run_linear_bf16_prepared(c, lw.gdn.b, x, b, q8_x, &qx_gdn);
                run_linear_bf16_prepared(c, lw.gdn.a, x, a, q8_x, &qx_gdn);
            } else {
                b = run_linear_bf16_prepared(c, lw.gdn.b, x, q8_x, &qx_gdn);
                a = run_linear_bf16_prepared(c, lw.gdn.a, x, q8_x, &qx_gdn);
            }
        }
    }

    nn::Tensor<__nv_bfloat16> qkv_conv =
        use_deferred ? nn::Tensor<__nv_bfloat16>{deferred->gdn_qkv[gdn_idx], tokens, qkv_dim}
                     : c.alloc<__nv_bfloat16>(tokens, qkv_dim);
    auto core_out = c.alloc<__nv_bfloat16>(tokens, val_dim);

    float* const conv_s = state_->gdn_conv[static_cast<std::size_t>(gdn_idx)];
    float* const rec_s = state_->gdn_rec[static_cast<std::size_t>(gdn_idx)];

    bool out_q8 = false;
    bool norm_done = false;
    bool fused_conv_done = false;
    bool waited_ba = false;
    seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_LIN), c.stream, true);
    if (!is_prefill && !use_deferred && !c.is_measuring() && tokens == 1 &&
        shape.head_dim == 128 && shape.conv_k == 4 && state_->gdn_norm_counters != nullptr &&
        kernels::dense::can_prepare_q8_1(lw.gdn.out, 1)) {
        seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_CONV), c.stream, false);
        seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_REC), c.stream, false);
        seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_NORM), c.stream, false);
        if (par_ba) {
            state_->join_event.wait(gdn_main_stream);
            waited_ba = true;
        }
        const __nv_bfloat16* const a_ptr = merged_ba ? (ba.data + shape.v_heads) : a.data;
        const __nv_bfloat16* const b_ptr = merged_ba ? ba.data : b.data;
        const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch();
        if (kernels::gdn::recurrent_step_conv_norm_gated_q8(
                shape, qkv_in, lw.gdn.conv_w, conv_s, a_ptr, b_ptr, lw.gdn.a_log, lw.gdn.dt_bias,
                lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in, lw.gdn.norm_w, core_out.data, q8.qs, q8.ds,
                state_->gdn_norm_counters, c.stream)) {
            out_q8 = true;
            norm_done = true;
            fused_conv_done = true;
        }
        seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_CONV), c.stream, true);
        seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_REC), c.stream, true);
        seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_NORM), c.stream, true);
    }

    seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_CONV), c.stream, false);
    if (!c.is_measuring() && !fused_conv_done) {
        if (use_deferred) {
            kernels::gdn::conv1d_silu_deferred(
                qkv_in, qkv_stride, lw.gdn.conv_w, conv_s, qkv_conv.data,
                deferred->gdn_conv_in[gdn_idx], tokens, qkv_dim, shape.conv_k, deferred->tree_spec,
                c.stream);
        } else {
            kernels::gdn::conv1d_silu_strided(qkv_in, qkv_stride, lw.gdn.conv_w, conv_s, conv_s,
                                              qkv_conv.data, tokens, qkv_dim, shape.conv_k,
                                              c.stream, nullptr, -1, 0);
        }
        if (par_ba && !waited_ba) {
            state_->join_event.wait(gdn_main_stream);
        }
    }

    seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_CONV), c.stream, true);
    const __nv_bfloat16* const q_ptr = qkv_conv.data;
    const __nv_bfloat16* const k_ptr = qkv_conv.data ? (qkv_conv.data + key_dim) : nullptr;
    const __nv_bfloat16* const v_ptr = qkv_conv.data ? (qkv_conv.data + 2 * key_dim) : nullptr;

    seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_REC), c.stream, false);
    if (!is_prefill) {
        if (!c.is_measuring() && !fused_conv_done) {
            const __nv_bfloat16* const a_ptr = merged_ba ? (ba.data + shape.v_heads) : a.data;
            const __nv_bfloat16* const b_ptr = merged_ba ? ba.data : b.data;
            const int ba_stride = merged_ba ? (2 * shape.v_heads) : shape.v_heads;
            const bool want_q8 = kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens);
            if (use_deferred) {
                const kernels::dense::Q8Scratch q8 =
                    want_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
                out_q8 = kernels::gdn::recurrent_step_deferred_norm_gated_q8(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, z_in, z_stride,
                    lw.gdn.norm_w, core_out.data, want_q8 ? q8.qs : nullptr,
                    want_q8 ? q8.ds : nullptr, state_->gdn_norm_counters, tokens,
                    deferred->tree_spec, c.stream, ba_stride);
                norm_done = true;
            } else if (want_q8 && state_->gdn_norm_counters != nullptr) {
                const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch();
                out_q8 = kernels::gdn::recurrent_step_fused_norm_gated_q8(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in,
                    z_stride, lw.gdn.norm_w, core_out.data, q8.qs, q8.ds,
                    state_->gdn_norm_counters, tokens, c.stream, nullptr, -1, 0, ba_stride);
                norm_done = true;
            } else {
                kernels::gdn::recurrent_step_fused_snap16(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, core_out.data,
                    tokens, c.stream, nullptr, -1, 0, ba_stride);
            }
        }
        seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_REC), c.stream, true);
    } else {
        auto g_buf = c.alloc<float>(tokens, shape.v_heads);
        auto beta_buf = c.alloc<float>(tokens, shape.v_heads);
        const std::size_t wy_bytes = kernels::gdn::prefill_workspace_bytes(shape, tokens);
        auto wy_buf =
            wy_bytes > 0 ? c.alloc<uint8_t>(1, static_cast<int>(wy_bytes)) : nn::Tensor<uint8_t>{};
        if (!c.is_measuring()) {
            if (merged_ba && tokens > 1) {
                kernels_q4::gdn_compute_gates_strided(ba.data, 2 * shape.v_heads, lw.gdn.a_log,
                                                      lw.gdn.dt_bias, tokens, shape.v_heads,
                                                      g_buf.data, beta_buf.data, c.stream,
                                                      lw.gdn.a_is_neg_exp);
            } else {
                kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias, tokens,
                                            shape.v_heads, g_buf.data, beta_buf.data, c.stream,
                                            lw.gdn.a_is_neg_exp);
            }
            kernels::gdn::prefill(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, g_buf.data,
                                  beta_buf.data, rec_s, use_deferred ? nullptr : rec_s,
                                  core_out.data, tokens, c.stream, wy_buf.data, wy_bytes);
        }
    }

    seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_NORM), c.stream, false);
    if (!c.is_measuring() && !norm_done) {
        const bool use_strided_z = merged_qkvz && tokens > 1;
        if (!is_prefill && kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens)) {
            const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch();
            out_q8 = use_strided_z
                         ? kernels::gdn::rms_norm_gated_sigmoid_strided_q8(
                               core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds, c.stream)
                         : kernels::gdn::rms_norm_gated_sigmoid_q8(
                               core_out.data, z_in, lw.gdn.norm_w, tokens * shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds,
                               c.stream);
        } else if (use_strided_z) {
            kernels::gdn::rms_norm_gated_sigmoid_strided(
                core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads, shape.head_dim,
                shape.rms_eps, core_out.data, c.stream);
        } else {
            kernels::gdn::rms_norm_gated_sigmoid(core_out.data, z_in, lw.gdn.norm_w,
                                                 tokens * shape.v_heads, shape.head_dim,
                                                 shape.rms_eps, core_out.data, c.stream);
        }
    }
    seg_mark(*state_, seg_pair(lw.idx, SEG_GDN_NORM), c.stream, true);
    run_linear_bf16_prepared(c, lw.gdn.out, core_out, out, out_q8);
    return out;
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_qsa_layer(nn::Ctx& c, const LayerWeights& lw,
                                                      int full_idx,
                                                      nn::Tensor<const __nv_bfloat16> x,
                                                      bool x_q8_ready, int pos0,
                                                      const int64_t* pos_dev,
                                                      const int32_t* mrope_thw, bool is_prefill,
                                                      bool sparse_qsa,
                                                      const DeferredStash* deferred) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int idx_q_heads = model_.indexer_q_heads > 0 ? model_.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = idx_budget / idx_ratio;

    const kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool use_sparse =
        top_blocks > 0 && ((is_prefill && pos_dev == nullptr)
                               ? (((pos0 + tokens) / idx_ratio) > top_blocks)
                               : sparse_qsa);
    const bool need_idx_q = use_sparse || c.is_measuring();
    const int idx_q_dim = idx_q_heads * idx_hd;
    const int idx_k_dim = idx_kv_heads * idx_hd;
    const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
    const auto idx_k_slice = (merged_idx_qk && !need_idx_q)
                                 ? model::slice_dense_rows(lw.qsa.idx_qk, idx_q_dim, idx_k_dim)
                                 : std::nullopt;
    const bool run_merged_idx_qk = merged_idx_qk && !idx_k_slice.has_value();
    const weights::Dense& idx_k_w = idx_k_slice.has_value() ? *idx_k_slice : lw.qsa.idx_k;
    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                          run_merged_idx_qk ? &lw.qsa.idx_qk
                                            : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                          run_merged_idx_qk ? nullptr : &idx_k_w});

    const QuantAct qx_qsa =
        is_prefill
            ? prepare_prefill_act(c, x,
                                  {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                   lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                   lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                   run_merged_idx_qk ? &lw.qsa.idx_qk
                                                     : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                                   run_merged_idx_qk ? nullptr : &idx_k_w})
            : QuantAct{};

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
    const bool stash_k_idx = (deferred != nullptr && deferred->qsa_k_idx != nullptr);
    const bool fork_idx =
        !is_prefill && !c.is_measuring() && state_->aux_stream && merged_qkv &&
        (kernels::dense::supports_gemv(lw.qsa.qkv, tokens) ||
         kernels::dense::can_prepare_q8_1(lw.qsa.qkv, tokens)) &&
        lw.qsa.qkv.format != weights::DenseFormat::exl3 && lw.qsa.qkv.rows > 2048 &&
        (run_merged_idx_qk
             ? (kernels::dense::supports_gemv(lw.qsa.idx_qk, tokens) &&
                lw.qsa.idx_qk.format == weights::DenseFormat::bf16)
             : ((!need_idx_q || (kernels::dense::supports_gemv(lw.qsa.idx_q, tokens) &&
                                 lw.qsa.idx_q.format == weights::DenseFormat::bf16)) &&
                kernels::dense::supports_gemv(idx_k_w, tokens) &&
                idx_k_w.format == weights::DenseFormat::bf16));
    const cudaStream_t main_stream = c.stream;
    if (fork_idx) state_->fork_event.record(main_stream);

    const __nv_bfloat16* qg_ptr = nullptr;
    const __nv_bfloat16* k_src_ptr = nullptr;
    const __nv_bfloat16* v_src_ptr = nullptr;
    int qg_row_stride = qg_dim;
    int k_src_stride = kv_dim;
    int v_src_stride = kv_dim;
    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (merged_qkv) {
        auto qkv = run_linear_bf16_prepared(c, lw.qsa.qkv, x, q8_x, &qx_qsa);
        const int qkv_stride = qg_dim + 2 * kv_dim;
        qg_ptr = qkv.data;
        k_src_ptr = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src_ptr = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        qg_row_stride = (tokens == 1) ? qg_dim : qkv_stride;
        k_src_stride = qkv_stride;
        v_src_stride = qkv_stride;
        if (tokens == 1 && (qg_dim & 7) == 0 && (kv_dim & 7) == 0) {
            k = {qkv.data ? qkv.data + qg_dim : nullptr, 1, kv_dim};
            v = {qkv.data ? qkv.data + qg_dim + kv_dim : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        }
    } else {
        auto qg = run_linear_bf16_prepared(c, lw.qsa.q, x, q8_x, &qx_qsa);
        k = run_linear_bf16_prepared(c, lw.qsa.k, x, q8_x, &qx_qsa);
        v = run_linear_bf16_prepared(c, lw.qsa.v, x, q8_x, &qx_qsa);
        qg_ptr = qg.data;
        k_src_ptr = k.data;
        v_src_ptr = v.data;
    }

    const __nv_bfloat16* idx_src_ptr = nullptr;
    int idx_src_stride = idx_q_dim;
    nn::Tensor<__nv_bfloat16> q_idx{};
    nn::Tensor<__nv_bfloat16> k_idx{};
    if (fork_idx) {
        state_->fork_event.wait(state_->aux_stream.get());
        c.stream = state_->aux_stream.get();
    }
    if (run_merged_idx_qk) {
        auto qk_idx = run_linear_bf16_prepared(c, lw.qsa.idx_qk, x, q8_x, &qx_qsa);
        idx_src_ptr = qk_idx.data;
        idx_src_stride = idx_q_dim + idx_k_dim;
        if (!stash_k_idx && tokens == 1 && (idx_q_dim & 7) == 0) {
            if (need_idx_q) q_idx = {qk_idx.data, 1, idx_q_dim};
            k_idx = {qk_idx.data ? qk_idx.data + idx_q_dim : nullptr, 1, idx_k_dim};
        } else {
            if (need_idx_q) q_idx = c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
            k_idx = stash_k_idx ? nn::Tensor<__nv_bfloat16>{deferred->qsa_k_idx[full_idx], tokens,
                                                            idx_k_dim}
                                : c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
        }
    } else {
        if (need_idx_q) {
            q_idx = run_linear_bf16_prepared(c, lw.qsa.idx_q, x, q8_x, &qx_qsa);
            idx_src_ptr = q_idx.data;
        }
        if (stash_k_idx) {
            k_idx = {deferred->qsa_k_idx[full_idx], tokens, idx_k_dim};
            run_linear_bf16_prepared(c, idx_k_w, x, k_idx, q8_x, &qx_qsa);
        } else {
            k_idx = run_linear_bf16_prepared(c, idx_k_w, x, q8_x, &qx_qsa);
        }
    }
    if (fork_idx) {
        state_->join_event.record(state_->aux_stream.get());
        c.stream = main_stream;
    }

    auto q = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    if (!c.is_measuring()) {
        const int64_t rope_pos0 = static_cast<int64_t>(pos0) + state_->rope_pos_delta;
        const int8_t* tree_depth =
            (deferred != nullptr && deferred->tree_spec != nullptr) ? deferred->tree_spec->depth
                                                                    : nullptr;
        if (head_dim <= 256) {
            kernels_q4::qsa_qkv_prep_bf16(
                qg_ptr, qg_row_stride, k_src_ptr, k_src_stride, v_src_ptr, v_src_stride,
                lw.qsa.q_norm, lw.qsa.k_norm, q.data, k.data, v.data, tokens, q_heads, kv_heads,
                head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta,
                pos_dev ? int64_t{0} : rope_pos0, pos_dev ? (pos_dev + 1) : nullptr,
                mrope_thw == nullptr, c.stream, tree_depth);
            if (mrope_thw != nullptr) {
                kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                                   kv_heads, head_dim, rotary_dim,
                                                   model_.rope_theta, c.stream);
            }
        } else {
            if (merged_qkv && tokens > 1) {
                auto qg_tmp = c.alloc<__nv_bfloat16>(tokens, qg_dim);
                kernels_q4::split_qkv_bf16(qg_ptr, qg_tmp.data, k.data, v.data, tokens, qg_dim,
                                           kv_dim, kv_dim, c.stream);
                kernels_q4::q_extract_rmsnorm(qg_tmp.data, lw.qsa.q_norm, q.data, tokens, q_heads,
                                              head_dim, model_.rms_norm_eps, c.stream);
            } else {
                kernels_q4::q_extract_rmsnorm(qg_ptr, lw.qsa.q_norm, q.data, tokens, q_heads,
                                              head_dim, model_.rms_norm_eps, c.stream);
            }
            kernels::norm::rms_norm(k.data, lw.qsa.k_norm, tokens * kv_heads, head_dim,
                                    model_.rms_norm_eps, k.data, c.stream);
            if (mrope_thw != nullptr) {
                kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                                   kv_heads, head_dim, rotary_dim,
                                                   model_.rope_theta, c.stream);
            } else {
                kernels::rope::Args ra{};
                ra.q = q.data;
                ra.k = k.data;
                ra.tokens = tokens;
                ra.q_heads = q_heads;
                ra.kv_heads = kv_heads;
                ra.pos_offset = pos_dev ? int64_t{0} : rope_pos0;
                ra.positions = pos_dev ? (pos_dev + 1) : nullptr;
                ra.pos_stride = 0;
                ra.params.theta = model_.rope_theta;
                ra.params.head_dim = head_dim;
                ra.params.rotary_dim = rotary_dim;
                kernels::rope::apply_neox(ra, c.stream);
            }
        }
        if (fork_idx) state_->join_event.wait(main_stream);

        const bool copy_k_idx = run_merged_idx_qk && (k_idx.data != idx_src_ptr + idx_q_dim);
        if (idx_hd <= 128) {
            if (use_sparse || copy_k_idx) {
                kernels_q4::qsa_idx_prep_bf16(
                    idx_src_ptr, idx_src_stride, lw.qsa.idx_q_norm, use_sparse ? q_idx.data : nullptr,
                    copy_k_idx ? k_idx.data : nullptr, tokens, idx_q_heads, idx_kv_heads, idx_hd,
                    rotary_dim, model_.rms_norm_eps, model_.rope_theta, pos_dev ? 0 : pos0, pos_dev,
                    use_sparse, copy_k_idx, c.stream, tree_depth);
            }
        } else {
            if (copy_k_idx) {
                auto q_tmp = use_sparse ? q_idx : c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
                kernels_q4::split_cols_bf16(idx_src_ptr, q_tmp.data, k_idx.data, tokens, idx_q_dim,
                                            idx_k_dim, c.stream);
            }
            if (use_sparse) {
                kernels::norm::rms_norm(q_idx.data, lw.qsa.idx_q_norm, tokens * idx_q_heads, idx_hd,
                                        model_.rms_norm_eps, q_idx.data, c.stream);
                kernels::rope::Args ira{};
                ira.q = q_idx.data;
                ira.tokens = tokens;
                ira.q_heads = idx_q_heads;
                ira.pos_offset = pos_dev ? 0 : pos0;
                ira.positions = pos_dev;
                ira.pos_stride = 0;
                ira.params.theta = model_.rope_theta;
                ira.params.head_dim = idx_hd;
                ira.params.rotary_dim = rotary_dim;
                kernels::rope::apply_neox(ira, c.stream);
            }
        }

        kernels::attn::GqaPackKv pk{};
        pk.format = state_->kv_fmt;
        pk.k = k.data;
        pk.v = v.data;
        pk.tokens = tokens;
        pk.pos0 = pos_dev ? 0 : pos0;
        pk.pos_dev = pos_dev;
        pk.k_cache = state_->kv_k[full_idx];
        pk.v_cache = state_->kv_v[full_idx];
        pk.aux_cache = state_->kv_aux[full_idx];
        pk.k_sink = state_->kv_k_sink[full_idx];
        pk.v_sink = state_->kv_v_sink[full_idx];
        pk.k_win = state_->kv_k_win[full_idx];
        pk.v_win = state_->kv_v_win[full_idx];
        pk.shape = shape;

        if (stash_k_idx) {
            kernels::attn::gqa_pack_kv(pk, c.stream);
        } else {
            kernels::attn::QsaIndexAppend app{};
            app.k_raw = k_idx.data;
            app.k_norm_weight = lw.qsa.idx_k_norm;
            app.norm_eps = model_.rms_norm_eps;
            app.rotary_dim = rotary_dim;
            app.rope_theta = model_.rope_theta;
            app.head_dim = idx_hd;
            app.compress_ratio = idx_ratio;
            app.tokens = tokens;
            app.pos0 = pos_dev ? 0 : pos0;
            app.pos_dev = pos_dev;
            app.k_raw_tail = state_->qsa_k_tail[full_idx];
            app.k_pool_fp8 = state_->qsa_k_pool[full_idx];
            kernels::attn::gqa_pack_and_index_append(pk, app, c.stream);
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    const __nv_bfloat16* const gate_ptr = qg_ptr ? (qg_ptr + head_dim) : nullptr;
    const int gate_hs = 2 * head_dim;
    const int gate_rs = qg_row_stride;

    if (!is_prefill) {
        nn::Tensor<int32_t> sel_blocks{};
        nn::Tensor<int32_t> sel_counts{};
        nn::Workspace sel_ws{};
        if (use_sparse || c.is_measuring()) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
            sel_counts = c.alloc<int32_t>(tokens, 1);
            sel_ws = c.alloc_ws(
                kernels::attn::qsa_index_select_scratch_bytes(tokens, state_->max_qsa_blocks));
        }
        auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_scratch_bytes(tokens, shape));

        if (!c.is_measuring()) {
            const bool is_tree = (deferred != nullptr && deferred->tree_spec != nullptr);
            if (use_sparse) {
                kernels::attn::QsaIndexSelect sel{};
                sel.q_idx = q_idx.data;
                sel.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                sel.m = tokens;
                sel.q_heads = idx_q_heads;
                sel.head_dim = idx_hd;
                sel.compress_ratio = idx_ratio;
                sel.budget_tokens = idx_budget;
                sel.pos0 = pos_dev ? 0 : pos0;
                sel.pos_dev = pos_dev;
                sel.max_blocks = state_->max_qsa_blocks;
                sel.scratch = sel_ws.data;
                sel.scratch_bytes = sel_ws.bytes;
                sel.selected_blocks = sel_blocks.data;
                sel.selected_counts = sel_counts.data;
                sel.tree_mode = is_tree;
                sel.sort_output = false;
                kernels::attn::qsa_index_select(sel, c.stream);
            }

            kernels::attn::GqaDecode dec{};
            dec.q = q.data;
            dec.gate = gate_ptr;
            dec.gate_head_stride = gate_hs;
            dec.gate_row_stride = gate_rs;
            dec.m = tokens;
            dec.format = state_->kv_fmt;
            dec.k_cache = state_->kv_k[full_idx];
            dec.v_cache = state_->kv_v[full_idx];
            dec.aux_cache = state_->kv_aux[full_idx];
            dec.k_sink = state_->kv_k_sink[full_idx];
            dec.v_sink = state_->kv_v_sink[full_idx];
            dec.k_win = state_->kv_k_win[full_idx];
            dec.v_win = state_->kv_v_win[full_idx];
            dec.pos0 = pos_dev ? 0 : pos0;
            dec.pos_dev = pos_dev;
            dec.max_ctx_tokens = state_->max_ctx;
            dec.selected_blocks = use_sparse ? sel_blocks.data : nullptr;
            dec.top_blocks = use_sparse ? top_blocks : 0;
            dec.compress_ratio = idx_ratio;
            dec.budget_tokens = idx_budget;
            dec.scratch = dec_ws.data;
            dec.scratch_bytes = dec_ws.bytes;
            dec.out = attn_out.data;
            dec.tree_attn_mask = is_tree ? deferred->tree_spec->attn_mask : nullptr;
            dec.shape = shape;
            kernels::attn::gqa_decode(dec, c.stream);
        }
    } else {
        constexpr int k_min_sel_slice = 16;
        constexpr std::size_t k_max_sel_scratch_bytes = std::size_t{32} << 20;
        nn::Tensor<int32_t> sel_blocks{};
        if ((use_sparse || c.is_measuring()) && top_blocks > 0) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
        }
        if ((use_sparse || c.is_measuring()) && top_blocks > 0) {
            auto sel_sc = c.scope();
            const int blocks_for_alloc =
                (c.is_measuring() || pos_dev != nullptr)
                    ? state_->max_qsa_blocks
                    : static_cast<int>((pos0 + tokens) / idx_ratio);
            const std::size_t full_sel_bytes =
                kernels::attn::qsa_index_select_scratch_bytes(tokens, blocks_for_alloc);
            const std::size_t min_sel_bytes = kernels::attn::qsa_index_select_scratch_bytes(
                std::min(tokens, k_min_sel_slice), blocks_for_alloc);
            const std::size_t sel_ws_bytes =
                std::max(min_sel_bytes, std::min(full_sel_bytes, k_max_sel_scratch_bytes));
            auto sel_ws = c.alloc_ws(sel_ws_bytes);
            if (!c.is_measuring() && use_sparse && blocks_for_alloc > 0) {
                const std::size_t bytes_per_tok =
                    kernels::attn::qsa_index_select_scratch_bytes(1, blocks_for_alloc);
                int sel_slice = tokens;
                if (pos_dev == nullptr && bytes_per_tok > 0) {
                    const int fit = static_cast<int>(sel_ws.bytes / bytes_per_tok);
                    sel_slice = std::clamp(fit, 1, tokens);
                    if (sel_slice >= k_min_sel_slice && sel_slice < tokens) {
                        sel_slice &= ~(k_min_sel_slice - 1);
                    }
                }
                for (int off = 0; off < tokens; off += sel_slice) {
                    const int m_sub = std::min(sel_slice, tokens - off);
                    kernels::attn::QsaIndexSelect sel{};
                    sel.q_idx = q_idx.data + static_cast<std::size_t>(off) * idx_q_heads * idx_hd;
                    sel.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                    sel.m = m_sub;
                    sel.q_heads = idx_q_heads;
                    sel.head_dim = idx_hd;
                    sel.compress_ratio = idx_ratio;
                    sel.budget_tokens = idx_budget;
                    sel.pos0 = pos_dev ? 0 : (pos0 + off);
                    sel.pos_dev = pos_dev;
                    sel.max_blocks = blocks_for_alloc;
                    sel.scratch = sel_ws.data;
                    sel.scratch_bytes = sel_ws.bytes;
                    sel.selected_blocks =
                        sel_blocks.data + static_cast<std::size_t>(off) * top_blocks;
                    sel.selected_counts = nullptr;
                    sel.sort_output = true;
                    kernels::attn::qsa_index_select(sel, c.stream);
                }
            }
        }
        if (!c.is_measuring()) {
            kernels::attn::GqaPrefill pre{};
            pre.q = q.data;
            pre.gate = gate_ptr;
            pre.gate_head_stride = gate_hs;
            pre.gate_row_stride = gate_rs;
            pre.format = state_->kv_fmt;
            pre.k_cache = state_->kv_k[full_idx];
            pre.v_cache = state_->kv_v[full_idx];
            pre.aux_cache = state_->kv_aux[full_idx];
            pre.k_sink = state_->kv_k_sink[full_idx];
            pre.v_sink = state_->kv_v_sink[full_idx];
            pre.k_win = state_->kv_k_win[full_idx];
            pre.v_win = state_->kv_v_win[full_idx];
            pre.tokens = tokens;
            pre.pos0 = pos_dev ? 0 : pos0;
            pre.pos_dev = pos_dev;
            pre.kv_len = pos_dev ? 0 : (pos0 + tokens);
            pre.selected_blocks = use_sparse ? sel_blocks.data : nullptr;
            pre.top_blocks = use_sparse ? top_blocks : 0;
            pre.compress_ratio = idx_ratio;
            pre.budget_tokens = idx_budget;
            pre.out = attn_out.data;
            pre.shape = shape;
            kernels::attn::gqa_prefill(pre, c.stream);
        }
    }

    run_linear_bf16(c, lw.qsa.o, attn_out, out);
    return out;
}

void Qwen4Runtime::run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw,
                                       nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                       nn::Tensor<__nv_bfloat16> hc_state, const float* inject_w,
                                       const float* next_norm_w,
                                       nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                                       bool& next_hc_q8_ready, bool is_prefill,
                                       const float* cvec_dir) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const kernels::moe::Shape shape = nn::moe_shape(model_);
    next_hc_q8_ready = false;

    auto tmp = c.scope();

    const bool piggyback_gate =
        !is_prefill && lw.moe.shared_gate_inp.format == weights::DenseFormat::bf16 &&
        lw.moe.shared_gate_inp.rows == 1 && lw.moe.shared_gate_inp.cols == shape.hidden &&
        shape.experts == 256 && shape.top_k == 8 && shape.hidden == 2048;

    auto shared_out = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_down.rows);
    auto shared_gate = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate_inp.rows);
    nn::Tensor<int32_t> top_idx{};
    nn::Tensor<int32_t> slot_idx{};
    nn::Tensor<float> top_wts{};
    nn::Tensor<__nv_bfloat16> up_act{};
    nn::Tensor<float> moe_acc{};
    const kernels::moe::cache::Table& cache = lw.moe.cache;
    if (!is_prefill) {
        top_idx = c.alloc<int32_t>(tokens, shape.top_k);
        slot_idx = cache.is_backed() ? c.alloc<int32_t>(tokens, shape.top_k) : top_idx;
        top_wts = c.alloc<float>(tokens, shape.top_k);
        up_act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        moe_acc = c.alloc<float>(tokens, hidden);
    }
    auto run_shared = [&]() {
        auto sh_sc = c.scope();
        const bool q8_x =
            x_q8_ready ||
            prepare_shared_x(c, x,
                             {&lw.moe.shared_gate, &lw.moe.shared_up,
                              piggyback_gate ? nullptr : &lw.moe.shared_gate_inp});
        if (!piggyback_gate) {
            run_linear_bf16_prepared(c, lw.moe.shared_gate_inp, x, shared_gate, q8_x);
        }
        bool gate_q8_ready = false;
        int gate_q8_slot = 0;
        nn::Tensor<__nv_bfloat16> gate_buf{nullptr, tokens, lw.moe.shared_gate.rows};
        const bool want_gate_q8 = kernels::dense::can_prepare_q8_1(lw.moe.shared_down, tokens) &&
                                  kernels::dense::can_gemv_swiglu_q8(lw.moe.shared_gate,
                                                                     lw.moe.shared_up, tokens);
        if (q8_x &&
            kernels::dense::supports_gemv_swiglu(lw.moe.shared_gate, lw.moe.shared_up, tokens)) {
            gate_q8_ready = want_gate_q8;
            gate_q8_slot = want_gate_q8 ? 1 : 0;
            if (!want_gate_q8) {
                gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            }
            if (!c.is_measuring()) {
                (void)kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, tokens, x.cols, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                    cfg_.facts, cfg_.profile.precision.paths, c.stream, 0,
                    want_gate_q8 ? gate_q8_slot : -1);
            }
        } else {
            const QuantAct qx_sh =
                is_prefill ? prepare_prefill_act(c, x, {&lw.moe.shared_gate, &lw.moe.shared_up})
                           : QuantAct{};
            gate_buf = run_linear_bf16_prepared(c, lw.moe.shared_gate, x, q8_x, &qx_sh);
            auto up_sc = c.scope();
            auto up_buf = run_linear_bf16_prepared(c, lw.moe.shared_up, x, q8_x, &qx_sh);
            if (!c.is_measuring()) {
                kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                              gate_buf.numel(), c.stream);
            }
        }
        run_linear_bf16_prepared(c, lw.moe.shared_down, gate_buf, shared_out, gate_q8_ready, nullptr,
                                 gate_q8_slot);
    };

    if (!is_prefill) {
        const cudaStream_t main_stream = c.stream;
        const bool is_exl3_moe = lw.moe.experts.w13_format == weights::ExpertFormat::exl3 ||
                                 lw.moe.experts.w2_format == weights::ExpertFormat::exl3;
        const bool use_exl3_v2 = !cache.active() &&
                                 kernels::moe::exl3_supports_v2(lw.moe.experts, tokens, shape);
        SEPPIA_CHECK(!is_exl3_moe || use_exl3_v2,
                     "qwen4: EXL3 MoE decode requires V2-compatible 4-bit stripped experts");
        auto exl3_ws = use_exl3_v2
                           ? c.alloc_ws(kernels::moe::exl3_v2_scratch_bytes(tokens, shape))
                           : nn::Workspace{};
        const bool fork_shared = !c.is_measuring() && state_->aux_stream;
        if (!c.is_measuring()) {
            kernels::dense::Router rcall{};
            rcall.x_bf16 = x.data;
            rcall.m = tokens;
            rcall.w_bf16 = lw.moe.router_w;
            rcall.idx = top_idx.data;
            rcall.wts = top_wts.data;
            rcall.hidden = shape.hidden;
            rcall.experts = shape.experts;
            rcall.top_k = shape.top_k;
            rcall.workspace = kernels::dense::Workspace{
                state_->router_scratch, state_->router_scratch_bytes, state_->router_counters,
                state_->router_counter_bytes};
            rcall.use_softmax = true;
            if (piggyback_gate) {
                rcall.extra_row_w_bf16 = lw.moe.shared_gate_inp.data;
                rcall.extra_row_out_bf16 = shared_gate.data;
            }
            const int32_t* const exec_idx = cache.active() ? slot_idx.data : top_idx.data;
            const bool split_fill = fork_shared && cache.active() && cache.up_planes > 0 &&
                                    cache.up_planes < cache.plane_count;
            auto launch_router = [&]() {
                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_ROUTER), c.stream, false);
                kernels::dense::router(rcall, cfg_.facts, cfg_.profile.precision.paths, c.stream);
                if (route_recorder_ != nullptr && !graphs_enabled_ && cache.is_backed()) {
                    route_recorder_->record(c.stream, lw.idx, top_idx.data, tokens * shape.top_k,
                                            cache);
                }
                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_ROUTER), c.stream, true);
            };
            if (fork_shared) {
                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_FILL1), main_stream, false);
                state_->fork_event.record(main_stream);
                state_->fork_event.wait(state_->aux_stream.get());
                c.stream = state_->aux_stream.get();
                launch_router();
                if (cache.active()) {
                    kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k,
                                               slot_idx.data, c.stream);
                    if (split_fill) {
                        kernels::moe::cache::fill_planes(cache, cfg_.facts.sms, 0,
                                                         cache.up_planes, c.stream);
                    } else {
                        kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream);
                    }
                }
                state_->join_event.record(state_->aux_stream.get());
                c.stream = main_stream;
                run_shared();
                state_->join_event.wait(main_stream);
                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_FILL1), main_stream, true);
            } else {
                launch_router();
                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_FILL1), c.stream, false);
                if (cache.active()) {
                    kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k,
                                               slot_idx.data, c.stream);
                    kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream);
                }
                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_FILL1), c.stream, true);
            }
            const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
            const float* exl3_slots_f32 = nullptr;
            const kernels::moe::LaunchPolicy mpol =
                nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths);
            if (use_exl3_v2) {
                exl3_slots_f32 = kernels::moe::exl3_up_down_slots(
                    x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, exl3_ws.data,
                    exl3_ws.bytes, mpol, c.stream, shape);
            } else {
                if (split_fill) {
                    state_->fork_event.record(main_stream);
                    state_->fork_event.wait(state_->aux_stream.get());
                    kernels::moe::cache::fill_planes(cache, cfg_.facts.sms, cache.up_planes,
                                                     cache.plane_count,
                                                     state_->aux_stream.get());
                    state_->join_event.record(state_->aux_stream.get());
                }
                auto* act_u16 = reinterpret_cast<uint16_t*>(up_act.data);
                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_UP), c.stream, false);
                kernels::moe::up(x_u16, tokens, exec_idx, lw.moe.experts, act_u16, mpol, c.stream,
                                 shape);
                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_UP), c.stream, true);
                if (split_fill) state_->join_event.wait(main_stream);

                seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_DOWN), c.stream, false);
                kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                            state_->moe_counters, state_->moe_counter_bytes};
                kernels::moe::down(act_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, nullptr,
                                   nullptr, moe_acc.data, nullptr, mws, mpol, c.stream, shape);
            }
            if (!fork_shared) run_shared();
            const bool emit_q8 = want_next_hc_q8 && next_norm_w != nullptr &&
                                 hc_norm_out.data != nullptr;
            const kernels::dense::Q8Scratch q8 =
                emit_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            if (exl3_slots_f32 != nullptr) {
                next_hc_q8_ready = kernels_q4::hc_post_combine_moe_slots(
                    hc_state.data, exl3_slots_f32, exec_idx, shape.top_k, shape.experts,
                    shared_out.data, shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                    emit_q8 ? q8.qs : nullptr, emit_q8 ? q8.ds : nullptr, cvec_dir);
            } else {
                next_hc_q8_ready = kernels_q4::hc_post_combine(
                    hc_state.data, moe_acc.data, nullptr, shared_out.data, shared_gate.data,
                    inject_w, next_norm_w, hc_norm_out.data, tokens, hidden, hc_count,
                    model_.rms_norm_eps, c.stream, emit_q8 ? q8.qs : nullptr,
                    emit_q8 ? q8.ds : nullptr, cvec_dir);
            }
            seg_mark(*state_, seg_pair(lw.idx, SEG_MOE_DOWN), c.stream, true);
        } else {
            run_shared();
        }
        return;
    }

    run_shared();

    auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
    nn::MoE moe{lw.moe.experts, lw.moe.router_w, nullptr, &cfg_.facts,
                &cfg_.profile.precision.paths, shape};
    moe.aux_stream = state_->aux_stream.get();
    moe.prefill(c, x, nullptr, moe_bf16, {}, cache.is_backed() ? &cache : nullptr, true);

    if (!c.is_measuring()) {
        kernels_q4::hc_post_combine(hc_state.data, nullptr, moe_bf16.data, shared_out.data,
                                    shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                                    nullptr, nullptr, cvec_dir);
    }
}

void Qwen4Runtime::run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                             nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid,
                             bool& hc_q8_valid, const float* next_norm_w, bool want_next_hc_q8,
                             int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
                             bool is_prefill, bool sparse_qsa, const DeferredStash* deferred,
                             uint16_t* taps_out, const int32_t* ple_tokens_dev) const {
    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(layer_idx)];
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int full_iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;

    seg_mark(*state_, seg_pair(layer_idx, SEG_PLE), c.stream, false);
    if (lw.has_ple) {
        run_ple_layer(c, lw, hc_state, tokens, deferred, ple_tokens_dev);
        hc_norm_valid = false;
        hc_q8_valid = false;
    }
    seg_mark(*state_, seg_pair(layer_idx, SEG_PLE), c.stream, true);

    const int prev_slot =
        (layer_idx > 0) ? tap_slot_[static_cast<std::size_t>(layer_idx - 1)] : -1;
    uint16_t* const attn_taps = (prev_slot >= 0) ? taps_out : nullptr;

    {
        auto sc = c.scope();
        auto inj = c.alloc<float>(tokens, hc_count);
        const bool want_attn_q8 =
            !is_prefill &&
            (lw.full_attn
                 ? any_dp4a_weight(tokens,
                                   {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                    lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : &lw.qsa.idx_k})
                 : any_dp4a_weight(tokens,
                                   {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                    lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                    lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b}));
        bool x_q8_ready = false;
        seg_mark(*state_, seg_pair(layer_idx, SEG_HC_ATTN_MIX), c.stream, false);
        auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj.data, hc_q8_valid, want_attn_q8, attn_taps, num_taps_, prev_slot,
                            x_q8_ready, layer_idx);
        seg_mark(*state_, seg_pair(layer_idx, SEG_HC_ATTN_MIX), c.stream, true);
        seg_mark(*state_, seg_pair(layer_idx, SEG_ATTN_CORE), c.stream, false);
        auto attn_out =
            lw.full_attn
                ? run_qsa_layer(c, lw, full_attn_index(layer_idx, full_iv), x, x_q8_ready, pos0,
                                pos_dev, mrope_thw, is_prefill, sparse_qsa, deferred)
                : run_gdn_layer(c, lw, gdn_index(layer_idx, full_iv), x, x_q8_ready, is_prefill,
                                deferred);
        seg_mark(*state_, seg_pair(layer_idx, SEG_ATTN_CORE), c.stream, true);
        hc_q8_valid = false;
        seg_mark(*state_, seg_pair(layer_idx, SEG_HC_POST_ATTN), c.stream, false);
        if (!c.is_measuring()) {
            const bool emit_mlp_q8 = !is_prefill && hc_down_is_dp4a(lw.hc_mlp, tokens);
            const kernels::dense::Q8Scratch q8 =
                emit_mlp_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            hc_q8_valid = kernels_q4::hc_post_combine(
                hc_state.data, nullptr, attn_out.data, nullptr, nullptr, inj.data, lw.hc_mlp.norm,
                hc_norm.data, tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                emit_mlp_q8 ? q8.qs : nullptr, emit_mlp_q8 ? q8.ds : nullptr);
        }
        seg_mark(*state_, seg_pair(layer_idx, SEG_HC_POST_ATTN), c.stream, true);
        hc_norm_valid = true;
    }

    {
        auto sc = c.scope();
        auto inj = c.alloc<float>(tokens, hc_count);
        const bool want_mlp_q8 =
            !is_prefill && any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up});
        bool x_q8_ready = false;
        seg_mark(*state_, seg_pair(layer_idx, SEG_HC_MLP_MIX), c.stream, false);
        auto x = run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj.data, hc_q8_valid, want_mlp_q8,
                            nullptr, 0, -1, x_q8_ready, layer_idx);
        seg_mark(*state_, seg_pair(layer_idx, SEG_HC_MLP_MIX), c.stream, true);
        bool next_q8 = false;
        const edit::Visit mlp_edit = edit_plan_.mlp_at(layer_idx);
        const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        seg_mark(*state_, seg_pair(layer_idx, SEG_MOE), c.stream, false);
        run_moe_and_combine(c, lw, x, x_q8_ready, hc_state, inj.data, next_norm_w,
                            next_norm_w ? hc_norm : nn::Tensor<__nv_bfloat16>{}, want_next_hc_q8,
                            next_q8, is_prefill, cvec_dir);
        seg_mark(*state_, seg_pair(layer_idx, SEG_MOE), c.stream, true);
        hc_norm_valid = (next_norm_w != nullptr);
        hc_q8_valid = hc_norm_valid && next_q8;
    }
}


}  // namespace seppia::models::qwen4
