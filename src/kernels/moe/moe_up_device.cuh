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
                                              uint16_t* __restrict__ out,
                                              const float2* __restrict__ delta_gu = nullptr) {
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
            if (delta_gu == nullptr) {
                const uint16_t ab = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1u;
                    out[(static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p] = ab;
                }
            } else {
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1u;
                    const std::size_t oi =
                        (static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p;
                    const float2 dg = delta_gu[oi];
                    out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate + dg.x, up + dg.y));
                }
            }
        }
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_m1,
          bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__((kH / 128) * 32)
moe_up_compact_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                      const float2* __restrict__ delta_gu = nullptr) {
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
        const FastWeights<k_fmt> fw{
            load_fast_chunk<k_fmt, E>(w + row0 * k_cb, ws + row0 * k_sb, c, pol),
            load_fast_chunk<k_fmt, E>(w + row1 * k_cb, ws + row1 * k_sb, c, pol),
            k_fmt == 0 ? wfactor[e] : 1.0f};
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(fw, g == 0 ? x : nullptr, c, d);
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
            float gate = k_split ? tile_out[lane][0] : tile_out[2 * lane][0];
            float up = k_split ? tile_out[lane + 8][0] : tile_out[2 * lane + 1][0];
            const std::size_t oi = static_cast<std::size_t>(u) * kI + tile * 8 + lane;
            if (delta_gu != nullptr) {
                const float2 dg = delta_gu[oi];
                gate += dg.x;
                up += dg.y;
            }
            out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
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
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const FastWeights<k_fmt> fw{
            load_fast_chunk<k_fmt, E>(w + row0 * k_cb, ws + row0 * k_sb, c, pol),
            load_fast_chunk<k_fmt, E>(w + row1 * k_cb, ws + row1 * k_sb, c, pol),
            k_fmt == 0 ? wfactor[e] : 1.0f};
        const bool on = g < m && (((umask[u] >> (8 * g)) & 0xFFu) != 0);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(fw, on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr, c, d);
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, umask[u], d,
                                                             red, tile_out, out, delta_gu);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__((kH / 256) * 32, 3)
moe_up_compact_w9_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                         const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                         const float2* __restrict__ delta_gu = nullptr) {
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
                                                       tile_out, out, delta_gu);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

template <bool k_softcap>
__device__ __forceinline__ void store_swiglu_slot(std::size_t oi, float ag, float au,
                                                  const float2* __restrict__ delta_gu,
                                                  uint16_t* __restrict__ out) {
    if (delta_gu != nullptr) {
        const float2 dg = delta_gu[oi];
        ag += dg.x;
        au += dg.y;
    }
    out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au));
}

template <int kH, int kI, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_stream_nvfp4_interleaved_kernel(const uint16_t* __restrict__ x,
                                          const int32_t* __restrict__ idx,
                                          const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws,
                                          const float* __restrict__ wfactor,
                                          uint16_t* __restrict__ out,
                                          const float2* __restrict__ delta_gu = nullptr) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<0>::code_bytes(kH);
    constexpr int k_sb = FastLayout<0>::scale_bytes(kH);
    constexpr int k_chunks = kH / 32;
    constexpr int k_sc_u4 = (2 * k_sb) / 16;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];

    const int tid = static_cast<int>(threadIdx.x);
    const int exp_slot = tid >> 4;
    const int hl = tid & 15;
    const int grid_x = static_cast<int>(gridDim.x);
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = lane_group_mask<16>();
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[exp_slot]);

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const float factor = load_ro_f32(wfactor + e);
    const std::size_t exp_row_base = static_cast<std::size_t>(e) * (2 * kI);
    const std::size_t out_exp_base = static_cast<std::size_t>(exp_slot) * kI;

#pragma unroll 1
    for (int col = static_cast<int>(blockIdx.x); col < kI; col += grid_x) {
        const std::size_t row = exp_row_base + static_cast<std::size_t>(2 * col);
        const uint8_t* wbase = w + row * k_cb;
        {
            const uint8_t* sbase = ws + row * k_sb;
            sc_sh[exp_slot][hl] = l2::ld_stream_256b<E>(sbase + 16 * hl, wpol);
            if (hl < 2) sc_sh[exp_slot][16 + hl] = l2::ld_stream<E>(sbase + 16 * (16 + hl), wpol);
        }

        float ag = 0.0f;
        float au = 0.0f;
#if SEPPIA_HAS_BLACKWELL_CVT
        uint4 q0 = l2::ld_stream_256b<E>(wbase + 16 * hl, wpol);
        uint4 q1 = l2::ld_stream_256b<E>(wbase + 16 * (16 + hl), wpol);
        __syncwarp(hmask);
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint4 q = q0;
            q0 = q1;
            if (s + 2 < 9) {
                q1 = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 2) + hl), wpol);
            }
            const int ic = 16 * s + hl;
            const bool is_up = (s > 4) || (s == 4 && hl >= 8);
            const int c_idx = is_up ? (ic - k_chunks) : ic;
            const float d = dot_nvfp4_chunk_const(q, sc16[ic], x + 32 * c_idx);
            if (!is_up) ag += d;
            else au += d;
        }
#else
        uint4 ring[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
        }
        __syncwarp(hmask);
#pragma unroll 1
        for (int base = 0; base < 9; base += 3) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const int s = base + b;
                const uint4 q = ring[b];
                if (s + 3 < 9) {
                    ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 3) + hl), wpol);
                }
                const int ic = 16 * s + hl;
                const bool is_up = (s > 4) || (s == 4 && hl >= 8);
                const int c_idx = is_up ? (ic - k_chunks) : ic;
                const float d = dot_nvfp4_chunk_const(q, sc16[ic], x + 32 * c_idx);
                if (!is_up) ag += d;
                else au += d;
            }
        }
#endif
        ag = half_warp_reduce_sum(ag);
        au = half_warp_reduce_sum(au);
        if (hl == 0) {
            store_swiglu_slot<k_softcap>(out_exp_base + col, ag * factor, au * factor, delta_gu,
                                         out);
        }
        if (col + grid_x < kI) __syncwarp(hmask);
    }
    pdl_trigger();
}

template <int kH, int kI, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_stream_mxfp8_interleaved_kernel(const uint16_t* __restrict__ x,
                                          const int32_t* __restrict__ idx,
                                          const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws,
                                          uint16_t* __restrict__ out,
                                          const float2* __restrict__ delta_gu = nullptr) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<1>::code_bytes(kH);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kH);
    constexpr int k_u4_row = k_cb / 16;

    __shared__ uint8_t sc_sh[k_topk][2 * k_sb];

    const int tid = static_cast<int>(threadIdx.x);
    const int exp_slot = tid >> 4;
    const int hl = tid & 15;
    const int grid_x = static_cast<int>(gridDim.x);
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = lane_group_mask<16>();
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[exp_slot]);

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const std::size_t exp_row_base = static_cast<std::size_t>(e) * (2 * kI);
    const std::size_t out_exp_base = static_cast<std::size_t>(exp_slot) * kI;

#pragma unroll 1
    for (int col = static_cast<int>(blockIdx.x); col < kI; col += grid_x) {
        const std::size_t row = exp_row_base + static_cast<std::size_t>(2 * col);
        const uint8_t* wbase = w + row * k_cb;
        load_stream_u32_16<(2 * k_sb) / 4, E>(sc_u32, ws + row * k_sb, hl, wpol);

        uint4 ring[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
        }
        __syncwarp(hmask);

        float ag = 0.0f;
        float au = 0.0f;
#pragma unroll 1
        for (int base = 0; base < 18; base += 3) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const int s = base + b;
                const uint4 q = ring[b];
                if (s + 3 < 18) {
                    ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 3) + hl), wpol);
                }
                const int iu = 16 * s + hl;
                const bool is_up = (s >= 9);
                const int u_in_row = is_up ? (iu - k_u4_row) : iu;
                const float d = dot_mxfp8_u4_bf16(q, sc_sh[exp_slot][iu >> 1], x + 16 * u_in_row);
                if (!is_up) ag += d;
                else au += d;
            }
        }
        ag = half_warp_reduce_sum(ag);
        au = half_warp_reduce_sum(au);
        if (hl == 0) {
            store_swiglu_slot<k_softcap>(out_exp_base + col, ag, au, delta_gu, out);
        }
        if (col + grid_x < kI) __syncwarp(hmask);
    }
    pdl_trigger();
}

template <int kH, int kI, int kExperts, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 6)
moe_up_multi_stream_mxfp8_interleaved_kernel(const uint16_t* __restrict__ x,
                                             const int32_t* __restrict__ idx,
                                             const uint8_t* __restrict__ w,
                                             const uint8_t* __restrict__ ws, int m,
                                             uint16_t* __restrict__ out,
                                             const float2* __restrict__ delta_gu = nullptr) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<1>::code_bytes(kH);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kH);
    constexpr int k_steps = 18;
    constexpr int k_row_units = k_cb / 16;

    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    alignas(16) __shared__ uint8_t sc_sh[8][2 * k_sb];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const uint32_t hmask = lane_group_mask<16>();
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    if (tid < 32) {
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
    }
    __syncthreads();

    const int total_tasks = nuniq * kI;
    const int stride = static_cast<int>(gridDim.x) * 8;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[hw]);

#pragma unroll 1
    for (int task = static_cast<int>(blockIdx.x) * 8 + hw; task < total_tasks; task += stride) {
        const int u = task / kI;
        const int col = task - u * kI;
        const int e = uexp[u];
        const uint64_t mask = umask[u];

        uint32_t tok_mask = 0u;
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            if (mi < m && ((mask >> (8 * mi)) & 0xFFu) != 0u) tok_mask |= (1u << mi);
        }
        if (tok_mask == 0u) continue;

        const std::size_t row =
            static_cast<std::size_t>(e) * (2 * kI) + static_cast<std::size_t>(2 * col);
        const uint8_t* wg = w + row * k_cb;
        load_stream_u32_16<(2 * k_sb) / 4, E>(sc_u32, ws + row * k_sb, hl, wpol);

        auto load_w_step = [&](int s) -> uint4 {
            return l2::ld_stream_256b<E>(wg + 16 * (16 * s + hl), wpol);
        };
        auto finish_tok = [&](int mi, float ag, float au) {
            ag = half_warp_reduce_sum(ag);
            au = half_warp_reduce_sum(au);
            if (hl == 0) {
                uint32_t km = static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu);
                if (delta_gu == nullptr) {
                    const uint16_t ab = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au));
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = ab;
                    }
                } else {
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        store_swiglu_slot<k_softcap>(
                            (static_cast<std::size_t>(mi) * k_topk + k) * kI + col, ag, au,
                            delta_gu, out);
                    }
                }
            }
        };

        uint4 q0 = load_w_step(0);
        uint4 q1 = load_w_step(1);
        __syncwarp(hmask);
#pragma unroll 1
        while (tok_mask != 0u) {
            const int mi0 = __ffs(tok_mask) - 1;
            tok_mask &= tok_mask - 1u;
            const uint16_t* x0 = x + static_cast<std::size_t>(mi0) * kH;
            if (tok_mask == 0u) {
                float ag = 0.0f;
                float au = 0.0f;
#pragma unroll 1
                for (int s = 0; s < k_steps; ++s) {
                    const uint4 q = q0;
                    q0 = q1;
                    if (s + 2 < k_steps) q1 = load_w_step(s + 2);
                    const int ic = 16 * s + hl;
                    const bool is_up = (s >= 9);
                    const int u_idx = is_up ? (ic - k_row_units) : ic;
                    const float d = dot_mxfp8_u4_bf16(q, sc_sh[hw][ic >> 1], x0 + 16 * u_idx);
                    if (!is_up) ag += d;
                    else au += d;
                }
                finish_tok(mi0, ag, au);
            } else {
                const int mi1 = __ffs(tok_mask) - 1;
                tok_mask &= tok_mask - 1u;
                const uint16_t* x1 = x + static_cast<std::size_t>(mi1) * kH;
                float ag0 = 0.0f;
                float au0 = 0.0f;
                float ag1 = 0.0f;
                float au1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < k_steps; ++s) {
                    const uint4 q = q0;
                    q0 = q1;
                    if (s + 2 < k_steps) q1 = load_w_step(s + 2);
                    const int ic = 16 * s + hl;
                    const bool is_up = (s >= 9);
                    const int u_idx = is_up ? (ic - k_row_units) : ic;
                    const float2 d = dot_mxfp8_u4_bf16_2(q, sc_sh[hw][ic >> 1], x0 + 16 * u_idx,
                                                         x1 + 16 * u_idx);
                    if (!is_up) {
                        ag0 += d.x;
                        ag1 += d.y;
                    } else {
                        au0 += d.x;
                        au1 += d.y;
                    }
                }
                finish_tok(mi0, ag0, au0);
                finish_tok(mi1, ag1, au1);
                if (tok_mask != 0u) {
                    q0 = load_w_step(0);
                    q1 = load_w_step(1);
                }
            }
        }
        if (task + stride < total_tasks) __syncwarp(hmask);
    }
    pdl_trigger();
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
template <int kH, int kI, int kExperts, int k_fmt, bool k_softcap>
inline void launch_up_fast_impl(const uint16_t* x, int m, const int32_t* idx, const Expert& expert,
                                uint16_t* out, const LaunchPolicy& policy, bool split,
                                bool evict_first, bool enable_pdl, cudaStream_t stream,
                                const float2* delta_gu) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const float* wf = k_fmt == 0 ? expert.w13_factor : nullptr;
    const int sms = policy.sms > 0 ? policy.sms : 82;
    const int gy =
        m == 1 ? k_topk
               : std::min(m * k_topk, k_fmt == 0 ? (policy.sms >= 100 ? 48 : 24) : 16);
    const dim3 grid(2 * kI / k_tile, gy);
    dispatch_bool(split, [&](auto split_c) {
        dispatch_evict(evict_first, [&](auto evict_c) {
            if constexpr (kH == 2304 && kI == 1152 && kExperts == 128) {
                if (m == 1 && !std::decay_t<decltype(split_c)>::value) {
                    const int grid_x = pick_balanced_grid(kI, sms);
                    if constexpr (k_fmt == 0) {
                        CUDA_CHECK(pdl_launch(
                            moe_up_m1_stream_nvfp4_interleaved_kernel<
                                2304, 1152, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                            dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, wf, out,
                            delta_gu));
                    } else {
                        CUDA_CHECK(pdl_launch(
                            moe_up_m1_stream_mxfp8_interleaved_kernel<
                                2304, 1152, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                            dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, out,
                            delta_gu));
                    }
                    return;
                }
                if constexpr (k_fmt == 1 && !std::decay_t<decltype(split_c)>::value) {
                    if (m > 1 && m <= 6) {
                        const int grid_x = sms * 8;
                        CUDA_CHECK(pdl_launch(
                            moe_up_multi_stream_mxfp8_interleaved_kernel<
                                2304, 1152, 128, k_softcap,
                                std::decay_t<decltype(evict_c)>::value>,
                            dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, m, out,
                            delta_gu));
                        return;
                    }
                }
                if constexpr (k_fmt == 0) {
                    if (m > 1) {
                        CUDA_CHECK(pdl_launch(
                            moe_up_compact_w9_kernel<2304, 1152, 128, 0,
                                                     std::decay_t<decltype(split_c)>::value,
                                                     k_softcap,
                                                     std::decay_t<decltype(evict_c)>::value>,
                            grid, dim3(D::k_split_warps * 32), 0, stream, enable_pdl, x, idx, w, ws,
                            wf, m, out, delta_gu));
                        return;
                    }
                }
            }
            dispatch_bool(m == 1, [&](auto m1_c) {
                CUDA_CHECK(pdl_launch(
                    moe_up_compact_kernel<kH, kI, kExperts, k_fmt,
                                          std::decay_t<decltype(split_c)>::value,
                                          std::decay_t<decltype(m1_c)>::value, k_softcap,
                                          std::decay_t<decltype(evict_c)>::value>,
                    grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                    out, delta_gu));
            });
        });
    });
}


#ifdef SEPPIA_HAS_SM120A

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, bool split, bool evict_first,
             bool enable_pdl, const Shape& shape, cudaStream_t stream,
             const float2* delta_gu = nullptr);

#endif

}  // namespace seppia::kernels::moe::detail
