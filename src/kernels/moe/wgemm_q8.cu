#include "kernels/moe/wgemm_impl.cuh"

namespace seppia::kernels::moe {

bool wgemm_q8_supported(ExpertFormat format, GateUpLayout, bool is_up,
                        const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (policy.cc < 80) return false;
    if (!is_kquant_fast_format(format) && format != ExpertFormat::iq3_xxs &&
        format != ExpertFormat::iq3_s && format != ExpertFormat::iq2_xxs &&
        format != ExpertFormat::iq2_xs && format != ExpertFormat::iq2_s)
        return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 256) != 0 || (n % k_tn) != 0) return false;
    if (format == ExpertFormat::q6_k && (k % 512) != 0) return false;
    return fast_smem_fits(policy, q8_smem_bytes(128, format));
}

void quantize_q8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_ds,
                 cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 32 == 0), "moe::quantize_q8: invalid shape");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_i8 != nullptr && out_ds != nullptr,
                 "moe::quantize_q8: null pointer");
    const int64_t total_blocks = static_cast<int64_t>(rows) * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_blocks + 63) / 64);
    quantize_q8_kernel<<<grid, 256, 0, stream>>>(
        x_bf16, total_blocks, out_i8, reinterpret_cast<float2*>(out_ds));
    CUDA_CHECK(cudaGetLastError());
}

void wgemm_gate_up_q8(const Expert& expert, const int8_t* x_i8, const float* x_ds,
                      int tokens, const RouteWork& work, uint16_t* act_bf16,
                      const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::up>(expert.w13, expert.w13_format, expert.gate_up, x_i8, x_ds, tokens,
                                work, act_bf16, policy, stream,
                                "moe::wgemm_gate_up_q8: invalid arguments");
}

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds,
                   int tokens, const RouteWork& work, uint16_t* down_bf16,
                   const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::down>(expert.w2, expert.w2_format, GateUpLayout::interleaved,
                                  act_i8, act_ds, tokens, work, down_bf16, policy, stream,
                                  "moe::wgemm_down_q8: invalid arguments");
}


}  // namespace seppia::kernels::moe
