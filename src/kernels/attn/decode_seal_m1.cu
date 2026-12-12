#include "kernels/attn/decode_seal.cuh"

namespace seppia::kernels::attn::detail {

void seal_decode_m1_44(const SealDecodeParams& p, bool use_tree, bool use_l2, const gpu::Facts& facts, bool use_pdl,
                    Stream stream) {
    SEPPIA_CHECK(!use_tree, "attn::decode_seal: tree_mask requires m > 1");
    dispatch_bool(use_l2, [&](auto l2_c) {
        dispatch_seal_launch<4, 4, 1, false, decltype(l2_c)::value>(
            p, facts, use_pdl, stream);
    });
}

void seal_decode_m1_42(const SealDecodeParams& p, bool use_tree, bool use_l2, const gpu::Facts& facts, bool use_pdl,
                    Stream stream) {
    SEPPIA_CHECK(!use_tree, "attn::decode_seal: tree_mask requires m > 1");
    dispatch_bool(use_l2, [&](auto l2_c) {
        dispatch_seal_launch<4, 2, 1, false, decltype(l2_c)::value>(
            p, facts, use_pdl, stream);
    });
}

void seal_decode_m1_33(const SealDecodeParams& p, bool use_tree, bool use_l2, const gpu::Facts& facts, bool use_pdl,
                    Stream stream) {
    SEPPIA_CHECK(!use_tree, "attn::decode_seal: tree_mask requires m > 1");
    dispatch_bool(use_l2, [&](auto l2_c) {
        dispatch_seal_launch<3, 3, 1, false, decltype(l2_c)::value>(
            p, facts, use_pdl, stream);
    });
}

void seal_decode_m1_22(const SealDecodeParams& p, bool use_tree, bool use_l2, const gpu::Facts& facts, bool use_pdl,
                    Stream stream) {
    SEPPIA_CHECK(!use_tree, "attn::decode_seal: tree_mask requires m > 1");
    dispatch_bool(use_l2, [&](auto l2_c) {
        dispatch_seal_launch<2, 2, 1, false, decltype(l2_c)::value>(
            p, facts, use_pdl, stream);
    });
}

}  // namespace seppia::kernels::attn::detail
