#include "kernels/dense/mix_impl.cuh"

namespace seppia::kernels::dense {

void mix(const Mix& args, const gpu::Paths& paths, Stream stream) {
    const MixKernelArgs a = validate_mix_args(args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    dispatch_ns(args.nblocks + 1, "dense::mix: invalid nblocks", [&](auto ns_c) {
        dispatch_m<1, 4>(args.queries_count, "dense::mix: queries_count must be in 1..4",
                         [&](auto q_c) {
                             launch_mix_ns_q<decltype(ns_c)::value, decltype(q_c)::value>(
                                 args.m, a, use_pdl, stream);
                         });
    });
}

void mix_pair(const Mix& primary, const Mix& msg, const gpu::Paths& paths, Stream stream) {
    const MixKernelArgs a = validate_mix_args(primary);
    const MixKernelArgs b = validate_mix_args(msg);
    SEPPIA_CHECK(msg.nblocks == 1 && msg.queries_count == 4,
                 "dense::mix_pair: msg must have nblocks == 1 and queries_count == 4");
    SEPPIA_CHECK(primary.m == msg.m, "dense::mix_pair: primary.m must equal msg.m");
    SEPPIA_CHECK(!a.copies[0].dst && !a.copies[1].dst && !b.copies[0].dst && !b.copies[1].dst,
                 "dense::mix_pair: row copies not allowed");
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    dispatch_ns(primary.nblocks + 1, "dense::mix_pair: primary nblocks must be in 1..4", [&](auto ns_c) {
        constexpr int k_ns = decltype(ns_c)::value;
        if constexpr (k_ns >= 2 && k_ns <= 5) launch_pair_q<k_ns>(primary.queries_count, primary.m, a, b, use_pdl, stream);
        else SEPPIA_CHECK(false, "dense::mix_pair: primary nblocks must be in 1..4");
    });
}


}  // namespace seppia::kernels::dense
