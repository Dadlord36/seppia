#include "kernels/attn/decode_tc_impl.cuh"

namespace seppia::kernels::attn::detail {

void launch_tc_m7(TcParams& p, bool full, bool fp8, bool use_tree, bool use_cluster,
                      bool use_pdl, bool use_l2, const gpu::Facts& facts, Stream stream) {
    dispatch_bool(use_tree, [&](auto tree_c) {
        if (!full) {
            dispatch_bool(use_cluster || facts.sms >= k_hkv * k_cs, [&](auto hi_c) {
                constexpr int k_scs = decltype(hi_c)::value ? k_cs : (k_cs / 2);
                launch_tc_impl<7, false, false, k_scs, l2::Evict::none,
                               decltype(tree_c)::value>(p, facts, use_cluster, use_pdl, stream);
            });
            return;
        }
        dispatch_bool(fp8, [&](auto fp8_c) {
            dispatch_bool(use_l2, [&](auto l2_c) {
                constexpr l2::Evict k_ev = decltype(l2_c)::value ? l2::Evict::first : l2::Evict::none;
                launch_tc_impl<7, true, decltype(fp8_c)::value, k_cs, k_ev,
                               decltype(tree_c)::value>(p, facts, use_cluster, use_pdl, stream);
            });
        });
    });
}

}  // namespace seppia::kernels::attn::detail
