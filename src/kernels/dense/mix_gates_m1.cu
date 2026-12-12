#include "kernels/dense/mix_impl.cuh"

namespace seppia::kernels::dense::detail {

void launch_mix_router_m1(int ns, int sms, const MixKernelArgs& ma,
                            const RouterL2Args& rt, uint32_t* counters, bool use_pdl,
                            bool use_l2, Stream stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_mix_router_m<1, decltype(ev_c)::value>(ns, sms, ma, rt, counters, use_pdl,
                                                        stream);
    });
}

void launch_mix_pair_gates_m1(int ns, int q, int sms, const MixKernelArgs& ma,
                                  const MixKernelArgs& mb, const gate::Args& ga,
                                  __nv_bfloat16* ws_norm, uint32_t* counters, bool use_pdl,
                                  bool use_l2, weights::DenseFormat fmt, Stream stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        gate::dispatch_fmt(fmt, [&](auto fmt_c) {
            launch_mix_pair_gates_m<1, decltype(ev_c)::value, decltype(fmt_c)::value>(
                ns, q, sms, ma, mb, ga, ws_norm, counters, use_pdl, stream);
        });
    });
}

void launch_mix_gate_router_m1(int ns, const MixKernelArgs& ma, const gate::Args& ga,
                                  const RouterL2Args& rt, __nv_bfloat16* ws_norm,
                                  uint32_t* counters, bool use_pdl, bool use_l2,
                                  weights::DenseFormat fmt, Stream stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        gate::dispatch_fmt(fmt, [&](auto fmt_c) {
            launch_mix_gate_router_m<1, decltype(ev_c)::value, decltype(fmt_c)::value>(
                ns, ma, ga, rt, ws_norm, counters, use_pdl, stream);
        });
    });
}

void launch_router_fast_l2_m1(const Router& args, int sms, bool use_pdl, bool use_l2,
                                  Stream stream) {
    const RouterL2Args rt = make_router_l2_args(args);
    uint32_t* counters = args.workspace.counters;
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_router_fast_l2_impl<1, decltype(ev_c)::value>(rt, counters, sms, use_pdl,
                                                                stream);
    });
}

void launch_gates_l2_fused_m1(const Gates& args, int l2_b, bool use_pdl, bool use_l2,
                                  Stream stream) {
    const gate::Args a = gate::make_args(args);
    uint32_t* counters = args.workspace.counters;
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        gate::dispatch_fmt(args.weight_format, [&](auto fmt_c) {
            launch_gates_l2_fused_impl<1, decltype(ev_c)::value, decltype(fmt_c)::value>(
                a, args.num_gates, l2_b, counters, use_pdl, stream);
        });
    });
}

}  // namespace seppia::kernels::dense::detail
