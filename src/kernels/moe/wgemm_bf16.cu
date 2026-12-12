#include "kernels/moe/wgemm_impl.cuh"

namespace seppia::kernels::moe {

void wgemm_gate_up(const Expert& expert, const uint16_t* x_bf16, int tokens,
                   const RouteWork& work, uint16_t* act_bf16, const LaunchPolicy&,
                   cudaStream_t stream, const float2* delta_gu) {
    dispatch_wgemm_shape<WgemmMode::up>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_bf16<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_bf16, tokens, work, act_bf16, stream, "moe::wgemm_gate_up: invalid args", delta_gu);
    });
}

void wgemm_down(const Expert& expert, const uint16_t* act_bf16, int tokens,
                const RouteWork& work, uint16_t* down_bf16, const LaunchPolicy&, cudaStream_t stream) {
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_bf16<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            GateUpLayout::interleaved, act_bf16, tokens, work, down_bf16, stream,
            "moe::wgemm_down: invalid args");
    });
}


}  // namespace seppia::kernels::moe
