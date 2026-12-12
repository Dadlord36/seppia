#include "kernels/dense/s8tc_impl.cuh"

namespace seppia::kernels::dense {

namespace detail {

void s8tc_gated_mix_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                       const __nv_bfloat16* xn, uint16_t* out_bf16, int32_t* q8_qs_out,
                       float2* q8_ds_out, const GatedMixSpec& spec, int sms, bool use_l2,
                       Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && spec.groups == 4 &&
                     (spec.group_dim % 32) == 0 && w.rows == spec.groups * spec.group_dim &&
                     s8tc_supports_format(w.format),
                 "dense::s8tc_gated_mix_q8: invalid descriptor");
    int32_t* qs_o = spec.emit_q8 ? q8_qs_out : nullptr;
    float2* ds_o = spec.emit_q8 ? q8_ds_out : nullptr;
    dispatch_s8tc_fmt(w.format, "dense::s8tc_gated_mix_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_gated_mix_fmt<std::decay_t<decltype(fmt_c)>::value>(
            w, m, q8_qs, q8_ds, xn, out_bf16, qs_o, ds_o, spec, sms, use_l2, stream);
    });
    CUDA_CHECK(cudaGetLastError());
}

void s8tc_silu_q8_fused(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                        float* split_partial, uint32_t* split_done, uint16_t* silu_bf16_out,
                        float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out,
                        const SiluQ8Spec& spec, int sms, bool use_l2, Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && s8tc_supports_format(w.format) &&
                     m >= 1 && m <= 8 && (spec.silu_rows % 32) == 0 && spec.tail_rows >= 0 &&
                     spec.tail_rows <= 32,
                 "dense::s8tc_silu_q8_fused: invalid descriptor");
    const int row_pairs = (w.rows + 31) >> 5;
    const int n_blks = w.cols >> 5;
    const int eff_sms = std::max(1, sms);
    const int max_partial_tiles = (m == 1) ? 1024 : 512;
    const bool wide_warps = (m == 1) && (n_blks >= 64) && (eff_sms >= row_pairs * 4);
    const int min_blks_per_cta = wide_warps ? 8 : 4;
    const int max_sk = std::min({64, std::max(1, n_blks / min_blks_per_cta),
                                 std::max(1, max_partial_tiles / row_pairs)});
    const int target_ctas = wide_warps ? eff_sms : (2 * eff_sms);
    int split_k = std::clamp(target_ctas / row_pairs, 1, max_sk);
    if (!wide_warps && split_k * row_pairs < eff_sms && split_k < max_sk) {
        split_k = std::min(max_sk, (eff_sms + row_pairs - 1) / row_pairs);
    }
    const dim3 grid(static_cast<unsigned>(row_pairs), static_cast<unsigned>(split_k));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    dispatch_s8tc_fmt(w.format, "dense::s8tc_silu_q8_fused: unsupported format", [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        if (m == 1 && wide_warps) {
            launch_s8tc_silu_q8_cfg<k_fmt, true, 8>(w_bytes, w.rows, w.cols, m, grid, q8_qs, q8_ds,
                                                    split_partial, split_done, silu_bf16_out,
                                                    tail_out, q8_qs_out, q8_ds_out, spec, use_l2,
                                                    stream);
        } else if (m == 1) {
            launch_s8tc_silu_q8_cfg<k_fmt, true, 4>(w_bytes, w.rows, w.cols, m, grid, q8_qs, q8_ds,
                                                    split_partial, split_done, silu_bf16_out,
                                                    tail_out, q8_qs_out, q8_ds_out, spec, use_l2,
                                                    stream);
        } else {
            launch_s8tc_silu_q8_cfg<k_fmt, false, 4>(w_bytes, w.rows, w.cols, m, grid, q8_qs, q8_ds,
                                                     split_partial, split_done, silu_bf16_out,
                                                     tail_out, q8_qs_out, q8_ds_out, spec, use_l2,
                                                     stream);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void s8tc_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                    const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                    uint32_t* split_done, uint16_t* out_bf16, int32_t* q8_qs_out,
                    float2* q8_ds_out, bool emit_q8, int sms, bool use_l2, Stream stream) {
    SEPPIA_CHECK(w_gate.layout == weights::DenseLayout::s8tc_16x32 &&
                     w_up.layout == weights::DenseLayout::s8tc_16x32 &&
                     w_gate.format == w_up.format && s8tc_supports_format(w_gate.format) &&
                     m >= 1 && m <= 8 && (w_gate.rows % 32) == 0,
                 "dense::s8tc_swiglu_q8: invalid descriptor");
    const int row_pairs = w_gate.rows >> 5;
    const int n_blks = w_gate.cols >> 5;
    const int eff_sms = std::max(1, sms);
    const int max_partial_tiles = (m == 1) ? 1024 : 512;
    int split_k = 1;
    if (row_pairs <= 64) {
        const int max_sk = std::min({16, std::max(1, n_blks / 4),
                                     std::max(1, max_partial_tiles / (2 * row_pairs))});
        split_k = std::clamp(eff_sms / row_pairs, 1, max_sk);
        if (split_k * row_pairs < (3 * eff_sms) / 4 && split_k < max_sk) {
            split_k = std::min(max_sk, (eff_sms + row_pairs - 1) / row_pairs);
        }
    }
    const dim3 grid(static_cast<unsigned>(row_pairs), static_cast<unsigned>(split_k));
    const auto* wg = static_cast<const uint8_t*>(w_gate.data);
    const auto* wu = static_cast<const uint8_t*>(w_up.data);
    int32_t* qs_o = emit_q8 ? q8_qs_out : nullptr;
    float2* ds_o = emit_q8 ? q8_ds_out : nullptr;
    dispatch_s8tc_fmt(w_gate.format, "dense::s8tc_swiglu_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_swiglu_q8_fmt<std::decay_t<decltype(fmt_c)>::value>(
            wg, wu, w_gate.rows, w_gate.cols, m, grid, q8_qs, q8_ds, split_partial, split_done,
            out_bf16, qs_o, ds_o, use_l2, stream);
    });
    CUDA_CHECK(cudaGetLastError());
}


}  // namespace detail

}  // namespace seppia::kernels::dense
