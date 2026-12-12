#include "kernels/moe/wgemm_impl.cuh"

namespace seppia::kernels::moe {

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds,
                   int tokens, const RouteWork& work, uint16_t* down_bf16,
                   const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::down>(expert.w2, expert.w2_format, GateUpLayout::interleaved,
                                  act_i8, act_ds, tokens, work, down_bf16, policy, stream,
                                  "moe::wgemm_down_q8: invalid arguments");
}

}  // namespace seppia::kernels::moe
