#include "kernels/attn/decode_lb_impl.cuh"

namespace seppia::kernels::attn::detail {

void lb_launch_m4(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream) {
    dispatch_lb_format(fmt, [&](auto codec_tag) {
        using Codec = decltype(codec_tag);
        dispatch_bool(use_tree, [&](auto tree_c) {
            dispatch_bool(use_l2, [&](auto l2_c) {
                constexpr l2::Evict k_ev =
                    decltype(l2_c)::value ? l2::Evict::first : l2::Evict::none;
                launch_lb_impl<4, Codec, k_ev, decltype(tree_c)::value>(
                    p, facts, use_pdl, stream);
            });
        });
    });
}

}  // namespace seppia::kernels::attn::detail
