#include "kernels/attn/decode_lb_impl.cuh"
#include "kernels/attn/kv_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

template <class Codec>
__global__ void __launch_bounds__(k_nt) pack_lb_kernel(const __nv_bfloat16* __restrict__ k,
                                                       const __nv_bfloat16* __restrict__ v,
                                                       int tokens, int64_t pos0,
                                                       char* __restrict__ kc,
                                                       char* __restrict__ vc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * k_nw + warp;
    if (item >= tokens * k_hkv) return;
    const int t = item / k_hkv;
    const int g = item % k_hkv;
    const int64_t pos = pos0 + t;
    const int64_t bi = pos / k_lb_blk;
    const int slot = static_cast<int>(pos % k_lb_blk);

    const std::size_t src_off = (static_cast<std::size_t>(t) * k_hkv + g) * k_d + 4 * lane;
    float yk[4], yv[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        yk[e] = __bfloat162float(k[src_off + e]);
        yv[e] = __bfloat162float(v[src_off + e]);
    }
    char* const k_blk = kc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_key_block_bytes;
    char* const v_blk = vc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_val_block_bytes;
    Codec::pack_k_warp(yk, lane, slot, k_blk);
    Codec::pack_v_warp(yv, lane, slot, v_blk);
}

__global__ void __launch_bounds__(256) pack_bf16_kernel(const uint4* __restrict__ k,
                                                        const uint4* __restrict__ v,
                                                        int tokens, int64_t pos0,
                                                        uint4* __restrict__ kc,
                                                        uint4* __restrict__ vc) {
    constexpr int k_vecs_per_tok = (k_hkv * k_d) / 8;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * k_vecs_per_tok;
    if (idx >= total) return;
    const std::size_t dst = static_cast<std::size_t>(pos0) * k_vecs_per_tok + idx;
    kc[dst] = k[idx];
    vc[dst] = v[idx];
}

__global__ void __launch_bounds__(256) pack_fp8_kernel(const uint4* __restrict__ k,
                                                       const uint4* __restrict__ v,
                                                       int tokens, int64_t pos0,
                                                       uint2* __restrict__ kc,
                                                       uint2* __restrict__ vc) {
    constexpr int k_vecs_per_tok = (k_hkv * k_d) / 8;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * k_vecs_per_tok;
    if (idx >= total) return;
    float fk[8], fv[8];
    unpack_bf16x8(k[idx], fk);
    unpack_bf16x8(v[idx], fv);
    const std::size_t dst = static_cast<std::size_t>(pos0) * k_vecs_per_tok + idx;
    kc[dst] = make_uint2(fp8x::f32x4_to_e4m3x4(fk[0], fk[1], fk[2], fk[3]),
                         fp8x::f32x4_to_e4m3x4(fk[4], fk[5], fk[6], fk[7]));
    vc[dst] = make_uint2(fp8x::f32x4_to_e4m3x4(fv[0], fv[1], fv[2], fv[3]),
                         fp8x::f32x4_to_e4m3x4(fv[4], fv[5], fv[6], fv[7]));
}


constexpr int k_vecs_per_tok = (k_hkv * k_d) / 8;

template <class VecT>
__global__ void __launch_bounds__(k_vecs_per_tok)
compact_full_vec_kernel(VecT* __restrict__ kc, VecT* __restrict__ vc, int64_t pos0,
                        const int64_t* __restrict__ pos_dev, int path_len, uint64_t path_pack) {
    const int c = threadIdx.x;
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0;
    for (int k = 0; k < path_len; ++k) {
        const int s = static_cast<int>((path_pack >> (k * 8)) & 0xFFu);
        if (s == k) continue;
        const std::size_t src = static_cast<std::size_t>(p0 + s) * k_vecs_per_tok + c;
        const std::size_t dst = static_cast<std::size_t>(p0 + k) * k_vecs_per_tok + c;
        kc[dst] = kc[src];
        vc[dst] = vc[src];
    }
}

template <class Codec>
__global__ void __launch_bounds__(k_hkv * 32)
compact_lb_kernel(char* __restrict__ kc, char* __restrict__ vc, int64_t pos0,
                  const int64_t* __restrict__ pos_dev, int path_len, uint64_t path_pack) {
    const int g = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0;
    auto blk_k = [&](int64_t bi) {
        return kc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_key_block_bytes;
    };
    auto blk_v = [&](int64_t bi) {
        return vc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_val_block_bytes;
    };
    for (int k = 0; k < path_len; ++k) {
        const int s = static_cast<int>((path_pack >> (k * 8)) & 0xFFu);
        if (s == k) continue;
        const int64_t sp = p0 + s;
        const int64_t dp = p0 + k;
        Codec::copy_k_slot(blk_k(sp / k_lb_blk), static_cast<int>(sp % k_lb_blk),
                           blk_k(dp / k_lb_blk), static_cast<int>(dp % k_lb_blk), lane);
        Codec::copy_v_slot(blk_v(sp / k_lb_blk), static_cast<int>(sp % k_lb_blk),
                           blk_v(dp / k_lb_blk), static_cast<int>(dp % k_lb_blk), lane);
        __syncwarp();
    }
}

__global__ void __launch_bounds__(k_vecs_per_tok)
compact_ring_kernel(uint4* __restrict__ k_ring, uint4* __restrict__ v_ring,
                    int64_t* __restrict__ kpos, const uint4* __restrict__ bk_k,
                    const uint4* __restrict__ bk_v, const int64_t* __restrict__ bk_pos,
                    int64_t pos0, const int64_t* __restrict__ pos_dev, int m, int path_len,
                    uint64_t path_pack) {
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0;
    uint4* const kr = k_ring + static_cast<std::size_t>(r) * k_window * k_vecs_per_tok;
    uint4* const vr = v_ring + static_cast<std::size_t>(r) * k_window * k_vecs_per_tok;
    for (int k = 0; k < path_len; ++k) {
        const int s = static_cast<int>((path_pack >> (k * 8)) & 0xFFu);
        if (s == k) continue;
        const std::size_t src = static_cast<std::size_t>((p0 + s) & (k_window - 1)) * k_vecs_per_tok + c;
        const std::size_t dst = static_cast<std::size_t>((p0 + k) & (k_window - 1)) * k_vecs_per_tok + c;
        kr[dst] = kr[src];
        vr[dst] = vr[src];
    }
    if (bk_k != nullptr) {
        const uint4* const bk = bk_k + static_cast<std::size_t>(r) * k_max_decode_m * k_vecs_per_tok;
        const uint4* const bv = bk_v + static_cast<std::size_t>(r) * k_max_decode_m * k_vecs_per_tok;
        for (int row = path_len; row < m; ++row) {
            const std::size_t dst = static_cast<std::size_t>((p0 + row) & (k_window - 1)) * k_vecs_per_tok + c;
            kr[dst] = bk[static_cast<std::size_t>(row) * k_vecs_per_tok + c];
            vr[dst] = bv[static_cast<std::size_t>(row) * k_vecs_per_tok + c];
        }
    }
    if (c == 0 && kpos != nullptr) {
        int64_t* const kp = kpos + static_cast<std::size_t>(r) * k_window;
        for (int k = 0; k < path_len; ++k) {
            kp[(p0 + k) & (k_window - 1)] = p0 + k;
        }
        for (int row = path_len; row < m; ++row) {
            kp[(p0 + row) & (k_window - 1)] =
                bk_pos != nullptr ? bk_pos[static_cast<std::size_t>(r) * k_max_decode_m + row] : int64_t{-1};
        }
    }
}

}  // namespace

void decode_lb(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.log_scaling, "attn::decode_lb requires log_scaling=true");
    SEPPIA_CHECK((args.tree_mask == nullptr) == (args.pos_delta == nullptr),
                 "attn::decode_lb: tree_mask and pos_delta must both be null or both non-null");
    const bool use_tree = (args.tree_mask != nullptr);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;

    LbParams p{};
    fill_decode_base(p, args, true, 0, false);
    p.tree_mask = args.tree_mask;
    p.pos_delta = args.pos_delta;

    dispatch_m<1, k_max_decode_m>(args.m, "attn::decode_lb: m must be in 1..8", [&](auto m_c) {
        if constexpr (decltype(m_c)::value == 1) {
            lb_launch_m1(p, args.format, use_tree, use_l2, facts, use_pdl, stream);
        }        else if constexpr (decltype(m_c)::value == 2) {
            lb_launch_m2(p, args.format, use_tree, use_l2, facts, use_pdl, stream);
        }        else if constexpr (decltype(m_c)::value == 3) {
            lb_launch_m3(p, args.format, use_tree, use_l2, facts, use_pdl, stream);
        }        else if constexpr (decltype(m_c)::value == 4) {
            lb_launch_m4(p, args.format, use_tree, use_l2, facts, use_pdl, stream);
        }        else if constexpr (decltype(m_c)::value == 5) {
            lb_launch_m5(p, args.format, use_tree, use_l2, facts, use_pdl, stream);
        }        else if constexpr (decltype(m_c)::value == 6) {
            lb_launch_m6(p, args.format, use_tree, use_l2, facts, use_pdl, stream);
        }        else if constexpr (decltype(m_c)::value == 7) {
            lb_launch_m7(p, args.format, use_tree, use_l2, facts, use_pdl, stream);
        }        else if constexpr (decltype(m_c)::value == 8) {
            lb_launch_m8(p, args.format, use_tree, use_l2, facts, use_pdl, stream);
        }
    });
}

void pack_kv_impl(const PackKv& args, Stream stream) {
    if (args.tokens <= 0) return;
    if (args.format == kv::Format::bf16) {
        const std::size_t total = static_cast<std::size_t>(args.tokens) * (k_hkv * k_d / 8);
        pack_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
            static_cast<const uint4*>(args.k), static_cast<const uint4*>(args.v), args.tokens,
            args.pos0, static_cast<uint4*>(args.k_cache), static_cast<uint4*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (args.format == kv::Format::fp8) {
        const std::size_t total = static_cast<std::size_t>(args.tokens) * (k_hkv * k_d / 8);
        pack_fp8_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
            static_cast<const uint4*>(args.k), static_cast<const uint4*>(args.v), args.tokens,
            args.pos0, static_cast<uint2*>(args.k_cache), static_cast<uint2*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    dispatch_lb_format(args.format, [&](auto codec_tag) {
        using Codec = decltype(codec_tag);
        const int blocks = (args.tokens * k_hkv + k_nw - 1) / k_nw;
        pack_lb_kernel<Codec><<<blocks, k_nt, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args.k), static_cast<const __nv_bfloat16*>(args.v),
            args.tokens, args.pos0, static_cast<char*>(args.k_cache),
            static_cast<char*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace seppia::kernels::attn::detail

namespace seppia::kernels::attn {

void compact_kv(const CompactKv& args, Stream stream) {
    SEPPIA_CHECK(args.window == 0 || args.window == k_window,
                 "attn::compact_kv: window must be 0 or 1024");
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "attn::compact_kv: m out of range");
    SEPPIA_CHECK(args.path_len >= 1 && args.path_len <= args.m,
                 "attn::compact_kv: path_len out of range");
    SEPPIA_CHECK(args.k_cache && args.v_cache, "attn::compact_kv: null cache pointer");
    SEPPIA_CHECK((args.backup_k == nullptr) == (args.backup_v == nullptr),
                 "attn::compact_kv: backup_k and backup_v must both be null or both non-null");
    bool identity = true;
    const uint64_t path_pack = detail::pack_strict_path(
        args.path, args.m, args.path_len, "attn::compact_kv: invalid path", &identity);

    if (args.window == k_window) {
        SEPPIA_CHECK(args.format == kv::Format::bf16, "attn::compact_kv: sliding must be bf16");
        SEPPIA_CHECK(args.num_rings >= 1, "attn::compact_kv: num_rings must be positive");
        if (identity && args.path_len == args.m) return;
        detail::compact_ring_kernel<<<static_cast<unsigned>(args.num_rings), detail::k_vecs_per_tok,
                                      0, stream>>>(
            static_cast<uint4*>(args.k_cache), static_cast<uint4*>(args.v_cache), args.kpos,
            static_cast<const uint4*>(args.backup_k), static_cast<const uint4*>(args.backup_v),
            args.backup_pos, args.pos0, args.pos, args.m, args.path_len, path_pack);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (identity) return;
    if (args.format == kv::Format::bf16) {
        detail::compact_full_vec_kernel<uint4><<<1, detail::k_vecs_per_tok, 0, stream>>>(
            static_cast<uint4*>(args.k_cache), static_cast<uint4*>(args.v_cache), args.pos0,
            args.pos, args.path_len, path_pack);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (args.format == kv::Format::fp8) {
        detail::compact_full_vec_kernel<uint2><<<1, detail::k_vecs_per_tok, 0, stream>>>(
            static_cast<uint2*>(args.k_cache), static_cast<uint2*>(args.v_cache), args.pos0,
            args.pos, args.path_len, path_pack);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink && args.v_sink && args.k_win && args.v_win,
                     "attn::compact_kv: sealed format requires sink and win buffers");
        detail::compact_seal_impl(args, path_pack, stream);
        return;
    }
    detail::dispatch_lb_format(args.format, [&](auto codec_tag) {
        using Codec = decltype(codec_tag);
        detail::compact_lb_kernel<Codec><<<1, detail::k_hkv * 32, 0, stream>>>(
            static_cast<char*>(args.k_cache), static_cast<char*>(args.v_cache), args.pos0,
            args.pos, args.path_len, path_pack);
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace seppia::kernels::attn
