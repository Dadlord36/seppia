#include "kernels/moe/wgemm_impl.cuh"

namespace seppia::kernels::moe {

void wgemm_gate_up_q8(const Expert& expert, const int8_t* x_i8, const float* x_ds,
                      int tokens, const RouteWork& work, uint16_t* act_bf16,
                      const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::up>(expert.w13, expert.w13_format, expert.gate_up, x_i8, x_ds, tokens,
                                work, act_bf16, policy, stream,
                                "moe::wgemm_gate_up_q8: invalid arguments");
}

}  // namespace seppia::kernels::moe
