#include "kernels/dense/mix_impl.cuh"

namespace seppia::kernels::dense {

void mix_router(const Mix& mix_args, const Router& router_args, const gpu::Facts& facts,
                const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = mix_args.visit.has_ablation() || mix_args.visit.has_steer();
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(mix_args.m) && !has_edit &&
        mix_args.m == router_args.m && mix_args.queries_count == 1 &&
        mix_args.out_bf16 != nullptr && mix_args.out_bf16 == router_args.x_bf16 &&
        facts.sms >= mix_args.m + 32 &&
        router_args.workspace.scratch != nullptr &&
        router_args.workspace.scratch_bytes >= router_logits_bytes(mix_args.m) &&
        router_args.workspace.counters != nullptr &&
        router_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix(mix_args, paths, stream);
        router(router_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(mix_args);
    const RouterL2Args rt = make_router_l2_args(router_args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = mix_args.nblocks + 1;
    uint32_t* counters = router_args.workspace.counters;
    dispatch_fast_m(mix_args.m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            launch_mix_router_m<decltype(mc)::value, decltype(ev_c)::value>(
                ns, facts.sms, ma, rt, counters, use_pdl, stream);
        });
    });
}

void mix_pair_gates(const Mix& primary, const Mix& msg, const Gates& gate_args,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = primary.visit.has_ablation() || primary.visit.has_steer() ||
                          msg.visit.has_ablation() || msg.visit.has_steer();
    const int m = primary.m;
    const std::size_t need_scratch = gates_down_bytes(m) + gates_gated_bytes(m);
    const bool valid_ns_q =
        (primary.queries_count == 1 && primary.nblocks >= 1 && primary.nblocks <= 3) ||
        (primary.queries_count == 3 && (primary.nblocks == 2 || primary.nblocks == 3));
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(m) && !has_edit &&
        msg.m == m && gate_args.m == m && gate_args.num_gates == 3 && valid_ns_q &&
        gate_args.h_shared == (primary.queries_count == 1) &&
        msg.nblocks == 1 && msg.queries_count == 4 &&
        primary.out_bf16 == nullptr && msg.out_bf16 == nullptr &&
        primary.out_f32 == gate_args.h && msg.out_f32 == gate_args.msg &&
        facts.sms >= 2 * m + 48 &&
        gate_args.workspace.scratch != nullptr &&
        gate_args.workspace.scratch_bytes >= need_scratch &&
        gate_args.workspace.counters != nullptr &&
        gate_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix_pair(primary, msg, paths, stream);
        gates(gate_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(primary);
    const MixKernelArgs mb = validate_mix_args(msg);
    const gate::Args ga = gate::make_args(gate_args);
    auto* ws_norm = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(gate_args.workspace.scratch) + gates_down_bytes(m));
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = primary.nblocks + 1;
    uint32_t* counters = gate_args.workspace.counters;
    dispatch_fast_m(m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            gate::dispatch_fmt(gate_args.weight_format, [&](auto fmt_c) {
                launch_mix_pair_gates_m<decltype(mc)::value, decltype(ev_c)::value,
                                        decltype(fmt_c)::value>(
                    ns, primary.queries_count, facts.sms, ma, mb, ga, ws_norm, counters, use_pdl,
                    stream);
            });
        });
    });
}

void mix_gate_router(const Mix& mix_args, const Gates& gate_args, const Router& router_args,
                     const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = mix_args.visit.has_ablation() || mix_args.visit.has_steer();
    const int m = mix_args.m;
    const std::size_t need_scratch = gates_down_bytes(m) + gates_gated_bytes(m);
    const bool has_copies =
        mix_args.copies[0].dst != nullptr || mix_args.copies[1].dst != nullptr;
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(m) && !has_edit &&
        !(m == 1 && has_copies) &&
        gate_args.m == m && router_args.m == m && gate_args.num_gates == 1 &&
        mix_args.queries_count == 1 && (mix_args.nblocks == 2 || mix_args.nblocks == 3) &&
        mix_args.out_bf16 == nullptr && mix_args.out_f32 == gate_args.h &&
        gate_args.out_bf16 != nullptr && gate_args.out_bf16 == router_args.x_bf16 &&
        facts.sms >= 2 * m + 32 &&
        gate_args.workspace.scratch != nullptr &&
        gate_args.workspace.scratch_bytes >= need_scratch &&
        gate_args.workspace.counters != nullptr &&
        gate_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix(mix_args, paths, stream);
        gates(gate_args, facts, paths, stream);
        router(router_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(mix_args);
    const gate::Args ga = gate::make_args(gate_args);
    auto* ws_norm = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(gate_args.workspace.scratch) + gates_down_bytes(m));
    RouterL2Args rt = make_router_l2_args(router_args);
    rt.ws_logits = ga.ws_down;
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = mix_args.nblocks + 1;
    uint32_t* counters = gate_args.workspace.counters;
    dispatch_fast_m(m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            gate::dispatch_fmt(gate_args.weight_format, [&](auto fmt_c) {
                launch_mix_gate_router_m<decltype(mc)::value, decltype(ev_c)::value,
                                         decltype(fmt_c)::value>(ns, ma, ga, rt, ws_norm, counters,
                                                                 use_pdl, stream);
            });
        });
    });
}


namespace detail {

void launch_router_fast_l2(const Router& args, int sms, bool use_pdl, bool use_l2, Stream stream) {
    const RouterL2Args rt = make_router_l2_args(args);
    uint32_t* counters = args.workspace.counters;
    dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            launch_router_fast_l2_impl<decltype(mc)::value, decltype(ev_c)::value>(
                rt, counters, sms, use_pdl, stream);
        });
    });
}

void launch_gates_l2_fused(const Gates& args, int l2_b, bool use_pdl, bool use_l2, Stream stream) {
    const gate::Args a = gate::make_args(args);
    uint32_t* counters = args.workspace.counters;
    dispatch_m(args.m, "dense::gates: m must be in 1..8", [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            gate::dispatch_fmt(args.weight_format, [&](auto fmt_c) {
                launch_gates_l2_fused_impl<decltype(mc)::value, decltype(ev_c)::value,
                                           decltype(fmt_c)::value>(a, args.num_gates, l2_b,
                                                                   counters, use_pdl, stream);
            });
        });
    });
}

}  // namespace detail

}  // namespace seppia::kernels::dense
