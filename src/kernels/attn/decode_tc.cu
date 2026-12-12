#include "kernels/attn/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "kernels/attn/decode_tc_impl.cuh"

namespace seppia::kernels::attn::detail {
namespace {

template <class T>
struct Ptr4 {
    T* p[4];
};

constexpr int k_hidden_fast = 2304;
constexpr int k_visits_fast = 48;
constexpr int k_conv_row_f4 = (2 * k_conv_c + 2 * k_hidden_fast) / 4;
constexpr int k_conv_total_f4 = k_visits_fast * k_conv_row_f4;

__global__ void __launch_bounds__(k_nt)
compact_conv_kernel(Ptr4<float> dst, Ptr4<const float> backup, Ptr4<const float> hist, int m,
                    int path_len, uint64_t path_pack) {
    const int i = blockIdx.x * k_nt + threadIdx.x;
    if (i >= 3 * k_conv_total_f4) return;
    const int j = i / k_conv_total_f4;
    const int q = i % k_conv_total_f4;
    const int v = q / k_conv_row_f4;
    const int c = q % k_conv_row_f4;
    constexpr int k_k4 = k_conv_c / 4;
    constexpr int k_h4 = k_hidden_fast / 4;
    int t = 3, col = c - 2 * k_k4 - k_h4, cols = k_h4;
    if (c < k_k4) {
        t = 0; col = c; cols = k_k4;
    } else if (c < 2 * k_k4) {
        t = 1; col = c - k_k4; cols = k_k4;
    } else if (c < 2 * k_k4 + k_h4) {
        t = 2; col = c - 2 * k_k4; cols = k_h4;
    }
    const int src = path_len + j;
    float4 x;
    if (src < 3) {
        x = reinterpret_cast<const float4*>(pick4(backup.p, t))[(static_cast<std::size_t>(v) * 3 + src) * cols + col];
    } else {
        const int slot = static_cast<int>((path_pack >> ((src - 3) * 8)) & 0xFFu);
        x = reinterpret_cast<const float4*>(pick4(hist.p, t))[(static_cast<std::size_t>(v) * m + slot) * cols + col];
    }
    reinterpret_cast<float4*>(pick4(dst.p, t))[(static_cast<std::size_t>(v) * 3 + j) * cols + col] = x;
}

}  // namespace

void decode_tc(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK((args.tree_mask == nullptr) == (args.pos_delta == nullptr),
                 "attn::decode_tc: tree_mask and pos_delta must both be null or both non-null");
    const bool full = (args.window == 0);
    const bool fp8 = (args.format == kv::Format::fp8);
    const bool use_tree = (args.tree_mask != nullptr);
    const bool use_cluster = (paths.attn == gpu::AttnPath::cluster_reduce) && facts.has_clusters;
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;

    TcParams p{};
    fill_decode_base(p, args, full, k_cs, use_cluster);
    p.proj_cols = full ? k_proj_cols_full : k_proj_cols_sliding;
    p.tree_mask = args.tree_mask;
    p.pos_delta = args.pos_delta;

    dispatch_m<2, k_max_decode_m>(args.m, "attn::decode_tc: m must be in 2..8", [&](auto m_c) {
        if constexpr (decltype(m_c)::value == 2) {
            launch_tc_m2(p, full, fp8, use_tree, use_cluster, use_pdl, use_l2, facts, stream);
        }
        else if constexpr (decltype(m_c)::value == 3) {
            launch_tc_m3(p, full, fp8, use_tree, use_cluster, use_pdl, use_l2, facts, stream);
        }
        else if constexpr (decltype(m_c)::value == 4) {
            launch_tc_m4(p, full, fp8, use_tree, use_cluster, use_pdl, use_l2, facts, stream);
        }
        else if constexpr (decltype(m_c)::value == 5) {
            launch_tc_m5(p, full, fp8, use_tree, use_cluster, use_pdl, use_l2, facts, stream);
        }
        else if constexpr (decltype(m_c)::value == 6) {
            launch_tc_m6(p, full, fp8, use_tree, use_cluster, use_pdl, use_l2, facts, stream);
        }
        else if constexpr (decltype(m_c)::value == 7) {
            launch_tc_m7(p, full, fp8, use_tree, use_cluster, use_pdl, use_l2, facts, stream);
        }
        else if constexpr (decltype(m_c)::value == 8) {
            launch_tc_m8(p, full, fp8, use_tree, use_cluster, use_pdl, use_l2, facts, stream);
        }
    });
}

}  // namespace seppia::kernels::attn::detail

namespace seppia::kernels::attn {

void compact_conv(const CompactConv& args, Stream stream) {
    SEPPIA_CHECK(args.shape.hidden == detail::k_hidden_fast && args.shape.num_visits == detail::k_visits_fast,
                 "attn::compact_conv: unsupported shape");
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "attn::compact_conv: m out of range");
    SEPPIA_CHECK(args.path_len >= 1 && args.path_len <= args.m,
                 "attn::compact_conv: path_len out of range");
    detail::Ptr4<float> dst{};
    detail::Ptr4<const float> bk{};
    detail::Ptr4<const float> hist{};
    for (int t = 0; t < 4; ++t) {
        SEPPIA_CHECK(args.conv[t] && args.backup[t] && args.hist[t],
                     "attn::compact_conv: null pointer");
        dst.p[t] = args.conv[t];
        bk.p[t] = args.backup[t];
        hist.p[t] = args.hist[t];
    }
    const uint64_t path_pack =
        detail::pack_strict_path(args.path, args.m, args.path_len, "attn::compact_conv: invalid path");
    constexpr int k_items = 3 * detail::k_conv_total_f4;
    const unsigned blocks = static_cast<unsigned>((k_items + detail::k_nt - 1) / detail::k_nt);
    detail::compact_conv_kernel<<<blocks, detail::k_nt, 0, stream>>>(
        dst, bk, hist, args.m, args.path_len, path_pack);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn
