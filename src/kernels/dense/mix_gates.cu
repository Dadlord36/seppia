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
        if constexpr (decltype(mc)::value == 1) {
            launch_mix_router_m1(ns, facts.sms, ma, rt, counters, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 2) {
            launch_mix_router_m2(ns, facts.sms, ma, rt, counters, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 4) {
            launch_mix_router_m4(ns, facts.sms, ma, rt, counters, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 6) {
            launch_mix_router_m6(ns, facts.sms, ma, rt, counters, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 8) {
            launch_mix_router_m8(ns, facts.sms, ma, rt, counters, use_pdl, use_l2, stream);
        }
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
        if constexpr (decltype(mc)::value == 1) {
            launch_mix_pair_gates_m1(ns, primary.queries_count, facts.sms, ma, mb, ga,
                                          ws_norm, counters, use_pdl, use_l2,
                                          gate_args.weight_format, stream);
        }
        else if constexpr (decltype(mc)::value == 2) {
            launch_mix_pair_gates_m2(ns, primary.queries_count, facts.sms, ma, mb, ga,
                                          ws_norm, counters, use_pdl, use_l2,
                                          gate_args.weight_format, stream);
        }
        else if constexpr (decltype(mc)::value == 4) {
            launch_mix_pair_gates_m4(ns, primary.queries_count, facts.sms, ma, mb, ga,
                                          ws_norm, counters, use_pdl, use_l2,
                                          gate_args.weight_format, stream);
        }
        else if constexpr (decltype(mc)::value == 6) {
            launch_mix_pair_gates_m6(ns, primary.queries_count, facts.sms, ma, mb, ga,
                                          ws_norm, counters, use_pdl, use_l2,
                                          gate_args.weight_format, stream);
        }
        else if constexpr (decltype(mc)::value == 8) {
            launch_mix_pair_gates_m8(ns, primary.queries_count, facts.sms, ma, mb, ga,
                                          ws_norm, counters, use_pdl, use_l2,
                                          gate_args.weight_format, stream);
        }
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
        if constexpr (decltype(mc)::value == 1) {
            launch_mix_gate_router_m1(ns, ma, ga, rt, ws_norm, counters, use_pdl,
                                              use_l2, gate_args.weight_format,
                                              stream);
        }
        else if constexpr (decltype(mc)::value == 2) {
            launch_mix_gate_router_m2(ns, ma, ga, rt, ws_norm, counters, use_pdl,
                                              use_l2, gate_args.weight_format,
                                              stream);
        }
        else if constexpr (decltype(mc)::value == 4) {
            launch_mix_gate_router_m4(ns, ma, ga, rt, ws_norm, counters, use_pdl,
                                              use_l2, gate_args.weight_format,
                                              stream);
        }
        else if constexpr (decltype(mc)::value == 6) {
            launch_mix_gate_router_m6(ns, ma, ga, rt, ws_norm, counters, use_pdl,
                                              use_l2, gate_args.weight_format,
                                              stream);
        }
        else if constexpr (decltype(mc)::value == 8) {
            launch_mix_gate_router_m8(ns, ma, ga, rt, ws_norm, counters, use_pdl,
                                              use_l2, gate_args.weight_format,
                                              stream);
        }
    });
}


namespace detail {

void launch_router_fast_l2(const Router& args, int sms, bool use_pdl, bool use_l2, Stream stream) {
    dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
        if constexpr (decltype(mc)::value == 1) {
            launch_router_fast_l2_m1(args, sms, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 2) {
            launch_router_fast_l2_m2(args, sms, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 3) {
            launch_router_fast_l2_m3(args, sms, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 4) {
            launch_router_fast_l2_m4(args, sms, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 5) {
            launch_router_fast_l2_m5(args, sms, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 6) {
            launch_router_fast_l2_m6(args, sms, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 7) {
            launch_router_fast_l2_m7(args, sms, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 8) {
            launch_router_fast_l2_m8(args, sms, use_pdl, use_l2, stream);
        }
    });
}

void launch_gates_l2_fused(const Gates& args, int l2_b, bool use_pdl, bool use_l2, Stream stream) {
    dispatch_m(args.m, "dense::gates: m must be in 1..8", [&](auto mc) {
        if constexpr (decltype(mc)::value == 1) {
            launch_gates_l2_fused_m1(args, l2_b, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 2) {
            launch_gates_l2_fused_m2(args, l2_b, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 3) {
            launch_gates_l2_fused_m3(args, l2_b, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 4) {
            launch_gates_l2_fused_m4(args, l2_b, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 5) {
            launch_gates_l2_fused_m5(args, l2_b, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 6) {
            launch_gates_l2_fused_m6(args, l2_b, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 7) {
            launch_gates_l2_fused_m7(args, l2_b, use_pdl, use_l2, stream);
        }
        else if constexpr (decltype(mc)::value == 8) {
            launch_gates_l2_fused_m8(args, l2_b, use_pdl, use_l2, stream);
        }
    });
}

}  // namespace detail

}  // namespace seppia::kernels::dense
