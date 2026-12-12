#include "kernels/moe/wgemm_impl.cuh"

namespace seppia::kernels::moe {

bool wgemm_fp8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                         const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (!policy.has_fp8) return false;
    if (is_up && layout != GateUpLayout::interleaved) return false;
    if (format != ExpertFormat::nvfp4 && format != ExpertFormat::mxfp8) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % k_tn) != 0) return false;
    const int fmt = format == ExpertFormat::nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8;
    return fast_smem_fits(policy, fp8_smem_bytes(fmt, k, 128));
}

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                  float* out_scales, cudaStream_t stream) {
    launch_quantize_8bit<true>(x_bf16, rows, cols, out_fp8, out_scales, stream,
                               "moe::quantize_fp8: invalid shape",
                               "moe::quantize_fp8: null pointer");
}

void wgemm_gate_up_fp8(const Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const LaunchPolicy& policy, cudaStream_t stream) {
    dispatch_wgemm_shape<WgemmMode::up>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_fp8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                      WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_fp8, x_scales, tokens, work, act_bf16, policy, stream,
            "moe::wgemm_gate_up_fp8: invalid arguments");
    });
}

void wgemm_down_fp8(const Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const LaunchPolicy& policy, cudaStream_t stream) {
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_fp8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                      WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            GateUpLayout::interleaved, act_fp8, act_scales, tokens, work, down_bf16, policy,
            stream, "moe::wgemm_down_fp8: invalid arguments");
    });
}


}  // namespace seppia::kernels::moe
