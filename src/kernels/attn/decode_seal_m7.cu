#include "kernels/attn/decode_seal.cuh"

namespace seppia::kernels::attn::detail {

void seal_decode_m7_44(const SealDecodeParams& p, bool use_tree, bool use_l2, const gpu::Facts& facts, bool use_pdl,
                    Stream stream) {
    dispatch_bool(use_tree, [&](auto tree_c) {
        dispatch_bool(use_l2, [&](auto l2_c) {
            dispatch_seal_launch<4, 4, 7, decltype(tree_c)::value,
                                 decltype(l2_c)::value>(p, facts, use_pdl, stream);
        });
    });
}

void seal_decode_m7_42(const SealDecodeParams& p, bool use_tree, bool use_l2, const gpu::Facts& facts, bool use_pdl,
                    Stream stream) {
    dispatch_bool(use_tree, [&](auto tree_c) {
        dispatch_bool(use_l2, [&](auto l2_c) {
            dispatch_seal_launch<4, 2, 7, decltype(tree_c)::value,
                                 decltype(l2_c)::value>(p, facts, use_pdl, stream);
        });
    });
}

void seal_decode_m7_33(const SealDecodeParams& p, bool use_tree, bool use_l2, const gpu::Facts& facts, bool use_pdl,
                    Stream stream) {
    dispatch_bool(use_tree, [&](auto tree_c) {
        dispatch_bool(use_l2, [&](auto l2_c) {
            dispatch_seal_launch<3, 3, 7, decltype(tree_c)::value,
                                 decltype(l2_c)::value>(p, facts, use_pdl, stream);
        });
    });
}

void seal_decode_m7_22(const SealDecodeParams& p, bool use_tree, bool use_l2, const gpu::Facts& facts, bool use_pdl,
                    Stream stream) {
    dispatch_bool(use_tree, [&](auto tree_c) {
        dispatch_bool(use_l2, [&](auto l2_c) {
            dispatch_seal_launch<2, 2, 7, decltype(tree_c)::value,
                                 decltype(l2_c)::value>(p, facts, use_pdl, stream);
        });
    });
}

}  // namespace seppia::kernels::attn::detail
