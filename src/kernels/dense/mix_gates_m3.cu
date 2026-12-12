#include "kernels/dense/mix_impl.cuh"

namespace seppia::kernels::dense::detail {

void launch_router_fast_l2_m3(const Router& args, int sms, bool use_pdl, bool use_l2,
                                  Stream stream) {
    const RouterL2Args rt = make_router_l2_args(args);
    uint32_t* counters = args.workspace.counters;
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_router_fast_l2_impl<3, decltype(ev_c)::value>(rt, counters, sms, use_pdl,
                                                                stream);
    });
}

void launch_gates_l2_fused_m3(const Gates& args, int l2_b, bool use_pdl, bool use_l2,
                                  Stream stream) {
    const gate::Args a = gate::make_args(args);
    uint32_t* counters = args.workspace.counters;
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        gate::dispatch_fmt(args.weight_format, [&](auto fmt_c) {
            launch_gates_l2_fused_impl<3, decltype(ev_c)::value, decltype(fmt_c)::value>(
                a, args.num_gates, l2_b, counters, use_pdl, stream);
        });
    });
}

}  // namespace seppia::kernels::dense::detail
