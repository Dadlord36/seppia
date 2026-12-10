#pragma once

#include "kernels/moe/moe_common_device.cuh"

namespace seppia::kernels::moe::detail {

template <bool k_split, int kI = k_i>
__device__ __forceinline__ void up_row_pair(int e, int tile, int g, std::size_t& row0,
                                            std::size_t& row1) {
    constexpr int k_r = 2 * kI;
    row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                   : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
    row1 = k_split ? (row0 + kI) : (row0 + 8);
}
template <int k_warps, bool k_split, int kI = k_i, bool k_softcap = true>
__device__ __forceinline__ void store_up_tile(int warp, int lane, int g, int t, int tile, int m,
                                              uint64_t mask, const float (&d)[4],
                                              float (&red)[k_warps][32][4],
                                              float (&tile_out)[k_tile][k_max_m + 1],
                                              uint16_t* __restrict__ out) {
#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp != 0) return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ww = 0; ww < k_warps; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
    }
    tile_out[g][2 * t] = s[0];
    tile_out[g][2 * t + 1] = s[1];
    tile_out[g + 8][2 * t] = s[2];
    tile_out[g + 8][2 * t + 1] = s[3];
    __syncwarp();
    for (int idx2 = lane; idx2 < 8 * m; idx2 += 32) {
        const int p = idx2 & 7;
        const int n = idx2 >> 3;
        uint32_t kmask = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
        if (kmask != 0u) {
            const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
            const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
            const uint16_t ab = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
            while (kmask != 0u) {
                const int k = __ffs(kmask) - 1;
                kmask &= kmask - 1u;
                out[(static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p] = ab;
            }
        }
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_loop, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__((kH / 128) * 32)
moe_up_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                   const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                   const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint64_t pol = l2::policy<E>();

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int, int e, uint64_t mask) {
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                              ws + row1 * k_sb, 4 * warp + t, k_fmt == 0 ? wfactor[e] : 1.0f, pol);
        load_fast_x(f, on ? x + static_cast<std::size_t>(g) * k_k : nullptr, 4 * warp + t);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d,
                                                             red, tile_out, out);
        if constexpr (k_loop) __syncthreads();
    });
}
template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_m1,
          bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__((kH / 128) * 32)
moe_up_compact_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    if constexpr (k_m1) {
        const int u = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + u);
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                              ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, pol);
        load_fast_x(f, g == 0 ? x : nullptr, c);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
        if (t == 0) {
            red[warp][g][0] = d[0];
            red[warp][g][2] = d[2];
        }
        __syncthreads();
        if (warp != 0) return;
        if (lane < k_tile) {
            const int r = lane & 7;
            const int hi = lane >> 3;
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < D::k_up_warps; ++ww) s += red[ww][r][hi ? 2 : 0];
            tile_out[lane][0] = s;
        }
        __syncwarp();
        if (lane < 8) {
            const float gate = k_split ? tile_out[lane][0] : tile_out[2 * lane][0];
            const float up = k_split ? tile_out[lane + 8][0] : tile_out[2 * lane + 1][0];
            out[static_cast<std::size_t>(u) * kI + tile * 8 + lane] =
                f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
        }
        return;
    }

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                              ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, pol);
        load_fast_x(f, on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr, c);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d,
                                                             red, tile_out, out);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__((kH / 256) * 32, 3)
moe_up_compact_w9_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                         const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    constexpr int k_warps = kH / 256;
    constexpr int k_half_chunks = kH / 64;

    __shared__ float red[k_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c0 = 4 * warp + t;
    const int c1 = c0 + k_half_chunks;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const float fac = k_fmt == 0 ? load_ro_f32(wfactor + e) : 1.0f;
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const uint8_t* w0 = w + row0 * k_cb;
        const uint8_t* s0 = ws + row0 * k_sb;
        const uint8_t* w1 = w + row1 * k_cb;
        const uint8_t* s1 = ws + row1 * k_sb;

        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        const uint16_t* xrow = on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const FastWeights<k_fmt> fa{load_fast_chunk<k_fmt, E>(w0, s0, c0, pol),
                                    load_fast_chunk<k_fmt, E>(w1, s1, c0, pol), fac};
        const FastWeights<k_fmt> fb{load_fast_chunk<k_fmt, E>(w0, s0, c1, pol),
                                    load_fast_chunk<k_fmt, E>(w1, s1, c1, pol), fac};
        mma_fast_weights<k_fmt>(fa, xrow, c0, d);
        mma_fast_weights<k_fmt>(fb, xrow, c1, d);
        store_up_tile<k_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d, red,
                                                       tile_out, out);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}
template <int kH, int kI, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_stream_nvfp4_interleaved_kernel(const uint16_t* __restrict__ x,
                                          const int32_t* __restrict__ idx,
                                          const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws,
                                          const float* __restrict__ wfactor,
                                          uint16_t* __restrict__ out) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<0>::code_bytes(kH);
    constexpr int k_sb = FastLayout<0>::scale_bytes(kH);
    constexpr int k_chunks = kH / 32;
    constexpr int k_sc_u4 = (2 * k_sb) / 16;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];

    const int exp_slot = static_cast<int>(threadIdx.x) >> 4;
    const int hl = static_cast<int>(threadIdx.x) & 15;
    const int col0 = static_cast<int>(blockIdx.x) * 2;
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = (static_cast<int>(threadIdx.x) & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const float factor = load_ro_f32(wfactor + e);
    const std::size_t row_base = static_cast<std::size_t>(e) * (2 * kI) + 2 * col0;
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[exp_slot]);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint8_t* wbase = w + (row_base + 2 * p) * k_cb;
        const uint8_t* sbase = ws + (row_base + 2 * p) * k_sb;
        sc_sh[exp_slot][hl] = l2::ld_stream_256b<E>(sbase + 16 * hl, wpol);
        if (hl < 2) sc_sh[exp_slot][16 + hl] = l2::ld_stream_256b<E>(sbase + 16 * (16 + hl), wpol);
        __syncwarp();
        float ag = 0.0f;
        float au = 0.0f;
#pragma unroll
        for (int base = 0; base < 9; base += 3) {
            uint4 qv[3];
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                qv[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (base + b) + hl), wpol);
            }
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const int s = base + b;
                const int ic = 16 * s + hl;
                const bool is_up = (s > 4) || (s == 4 && hl >= 8);
                const int c_idx = is_up ? (ic - k_chunks) : ic;
                const float d = dot_nvfp4_chunk_fast(qv[b], sc16[ic], factor, x + 32 * c_idx);
                if (!is_up) ag += d;
                else au += d;
            }
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ag += __shfl_xor_sync(hmask, ag, off);
            au += __shfl_xor_sync(hmask, au, off);
        }
        if (p == 1) pdl_trigger();
        if (hl == 0) {
            out[static_cast<std::size_t>(exp_slot) * kI + col0 + p] =
                f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au));
        }
        if (p == 0) __syncwarp();
    }
}
template <int kH, int kI, ExpertFormat k_fmt, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(256, 3)
moe_up_q8_m1_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, uint16_t* __restrict__ out) {
    static_assert(kH == 2048);
    constexpr int k_warps = 8;
    constexpr int k_pairs_per_warp = 2;
    constexpr int k_blocks = kH / 32;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kH);

    __shared__ int32_t q_qs[1][k_blocks][8];
    __shared__ float q_d[1][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, 1, k_blocks> q_sum;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const uint64_t pol = l2::policy<E>();

    const int slot = static_cast<int>(blockIdx.y);
    pdl_wait();
    const int e = pdl_load_dep_i32(idx + slot);
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    const int col0 = static_cast<int>(blockIdx.x) * (k_warps * k_pairs_per_warp) +
                     warp * k_pairs_per_warp;
    const std::size_t gr0 = k_split ? (ebase + col0) : (ebase + 2 * col0);
    const std::size_t ur0 = k_split ? (ebase + kI + col0) : (ebase + 2 * col0 + 1);
    const std::size_t gr1 = k_split ? (ebase + col0 + 1) : (ebase + 2 * (col0 + 1));
    const std::size_t ur1 = k_split ? (ebase + kI + col0 + 1) : (ebase + 2 * (col0 + 1) + 1);

    const Sb256Raw4L<k_fmt> r0 = load_sb256_raw_4l<k_fmt, E>(w + gr0 * k_rb, sb, g, pol);

    quantize_q8_1_coop<256, 1, kH, k_need_sum>(x, 1, q_qs, q_d, q_sum);
    __syncthreads();

    auto warp_sum = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        return v;
    };

    const Sb256Raw4L<k_fmt> r1 = load_sb256_raw_4l<k_fmt, E>(w + ur0 * k_rb, sb, g, pol);
    const float dg0 = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
        r0, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
    const Sb256Raw4L<k_fmt> r2 = load_sb256_raw_4l<k_fmt, E>(w + gr1 * k_rb, sb, g, pol);
    const float du0 = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
        r1, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
    if (lane == 0) {
        out[static_cast<std::size_t>(slot) * kI + col0] =
            f32_to_bf16_bits(swiglu_act<k_softcap>(dg0, du0));
    }
    const Sb256Raw4L<k_fmt> r3 = load_sb256_raw_4l<k_fmt, E>(w + ur1 * k_rb, sb, g, pol);
    const float dg1 = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
        r2, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
    const float du1 = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
        r3, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
    pdl_trigger();
    if (lane == 0) {
        out[static_cast<std::size_t>(slot) * kI + col0 + 1] =
            f32_to_bf16_bits(swiglu_act<k_softcap>(dg1, du1));
    }
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__(256, 3)
moe_up_q8_multi_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                            const uint8_t* __restrict__ w, int m, uint16_t* __restrict__ out) {
    static_assert(kH == 2048);
    constexpr int k_warps = 8;
    constexpr int k_pairs_per_warp = 2;
    constexpr int k_blocks = kH / 32;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kH);

    __shared__ int32_t q_qs[k_max_m][k_blocks][8];
    __shared__ float q_d[k_max_m][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_m, k_blocks> q_sum;
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int tok_id[k_max_m];
    __shared__ uint8_t tok_km[k_max_m];
    __shared__ int ntok;
    __shared__ float s_gate[k_warps][k_max_m];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
        if (lane == 0) {
            const int u = static_cast<int>(blockIdx.y);
            int nt = 0;
            if (u < nuniq) {
                const uint64_t mask = umask[u];
#pragma unroll
                for (int mi = 0; mi < k_max_m; ++mi) {
                    const uint32_t km =
                        mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
                    if (km != 0u) {
                        tok_id[nt] = mi;
                        tok_km[nt] = static_cast<uint8_t>(km);
                        ++nt;
                    }
                }
            }
            ntok = nt;
        }
    }
    __syncthreads();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= nuniq) return;

    const int nt = ntok;
    const int e = uexp[u];
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    const int col0 = static_cast<int>(blockIdx.x) * (k_warps * k_pairs_per_warp) +
                     warp * k_pairs_per_warp;
    const std::size_t gr0 = k_split ? (ebase + col0) : (ebase + 2 * col0);
    const std::size_t ur0 = k_split ? (ebase + kI + col0) : (ebase + 2 * col0 + 1);
    const std::size_t gr1 = k_split ? (ebase + col0 + 1) : (ebase + 2 * (col0 + 1));
    const std::size_t ur1 = k_split ? (ebase + kI + col0 + 1) : (ebase + 2 * (col0 + 1) + 1);

    {
        const int grp = tid >> 2;
        const int t = tid & 3;
        const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
        const int total = nt * k_blocks;
        for (int bi = grp; bi < total; bi += 64) {
            const int ti = bi / k_blocks;
            const int b = bi - ti * k_blocks;
            const int mi = tok_id[ti];
            const uint4 v = load_ro_u4(x + static_cast<std::size_t>(mi) * kH + b * 32 + t * 8);
            __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                        __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
            vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                     __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
            const float2 fm = __bfloat1622float2(vm);
            float amax = fmaxf(fm.x, fm.y);
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
            const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
            q_qs[ti][b][2 * t + 0] = q0;
            q_qs[ti][b][2 * t + 1] = q1;
            if constexpr (k_need_sum) {
                int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
                sq += __shfl_xor_sync(gmask, sq, 2);
                sq += __shfl_xor_sync(gmask, sq, 1);
                if (t == 0) q_sum.v[ti][b] = static_cast<int16_t>(sq);
            }
            if (t == 0) q_d[ti][b] = d;
        }
    }
    const Sb256Raw4L<k_fmt> r0 = load_sb256_raw_4l<k_fmt, E>(w + gr0 * k_rb, sb, g, pol);
    __syncthreads();

    auto warp_sum = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        return v;
    };

    auto eval_gate = [&](const Sb256Raw4L<k_fmt>& wg) {
        for (int ti = 0; ti < nt; ++ti) {
            const float dg = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
                wg, sb, g, sb_base, q_qs[ti], q_d[ti], q_sum.v[k_need_sum ? ti : 0]));
            if (lane == 0) s_gate[warp][ti] = dg;
        }
    };
    auto eval_up_store = [&](const Sb256Raw4L<k_fmt>& wu, int col) {
        for (int ti = 0; ti < nt; ++ti) {
            const float du = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
                wu, sb, g, sb_base, q_qs[ti], q_d[ti], q_sum.v[k_need_sum ? ti : 0]));
            if (lane == 0) {
                const uint16_t bits = f32_to_bf16_bits(swiglu_act<k_softcap>(s_gate[warp][ti], du));
                const int mi = tok_id[ti];
                uint32_t km = static_cast<uint32_t>(tok_km[ti]);
                while (km != 0u) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1u;
                    out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = bits;
                }
            }
        }
    };

    const Sb256Raw4L<k_fmt> r1 = load_sb256_raw_4l<k_fmt, E>(w + ur0 * k_rb, sb, g, pol);
    eval_gate(r0);
    const Sb256Raw4L<k_fmt> r2 = load_sb256_raw_4l<k_fmt, E>(w + gr1 * k_rb, sb, g, pol);
    eval_up_store(r1, col0);
    const Sb256Raw4L<k_fmt> r3 = load_sb256_raw_4l<k_fmt, E>(w + ur1 * k_rb, sb, g, pol);
    eval_gate(r2);
    pdl_trigger();
    eval_up_store(r3, col0 + 1);
}

#ifdef SEPPIA_HAS_SM120A

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, dim3 grid, bool split, bool loop, bool evict_first,
             bool enable_pdl, const Shape& shape, cudaStream_t stream);

#endif
}  // namespace seppia::kernels::moe::detail
