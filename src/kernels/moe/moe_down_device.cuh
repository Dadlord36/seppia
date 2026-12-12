#pragma once

#include "kernels/moe/moe_common_device.cuh"

namespace seppia::kernels::moe::detail {

template <int TileCols = k_tile, bool Tree = false, int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue(int tile, int m,
                                                    const float (&sbuf)[k_max_m][TileCols],
                                                    const float* __restrict__ conv_w,
                                                    float* __restrict__ conv_state,
                                                    float* __restrict__ out,
                                                    float* __restrict__ conv_hist,
                                                    const uint8_t* __restrict__ tree_mask = nullptr,
                                                    int hidden_rt = kH) {
    const int hidden = kH > 0 ? kH : hidden_rt;
    const int col = static_cast<int>(threadIdx.x);
    if (col >= TileCols) return;
    const int ch = tile * TileCols + col;
    if constexpr (kH == 0) {
        if (ch >= hidden) return;
    }
    if (conv_w == nullptr) {
#pragma unroll
        for (int mm = 0; mm < k_max_m; ++mm) {
            if (mm < m) out[static_cast<std::size_t>(mm) * hidden + ch] = sbuf[mm][col];
        }
        return;
    }

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    if constexpr (Tree) {
        auto load_e = [&](int idx) -> float {
            return idx < 3 ? pdl_load_dep_f32(conv_state + static_cast<std::size_t>(idx) * hidden + ch)
                           : sbuf[idx - 3][col];
        };
#pragma unroll 1
        for (int mm = 0; mm < m; ++mm) {
            int i1 = 2;
            int i2 = 1;
            int i3 = 0;
            decode_tree_ancestors(__ldg(tree_mask + mm), mm, i1, i2, i3);
            const float v0 = sbuf[mm][col];
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, load_e(i3), load_e(i2), load_e(i1), v0);
            if (conv_hist != nullptr) conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = v0;
        }
        return;
    }

    float ext[k_max_m + 3];
    ext[0] = pdl_load_dep_f32(conv_state + ch);
    ext[1] = pdl_load_dep_f32(conv_state + hidden + ch);
    ext[2] = pdl_load_dep_f32(conv_state + static_cast<std::size_t>(2) * hidden + ch);
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) ext[mm + 3] = mm < m ? sbuf[mm][col] : 0.0f;
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        if (mm < m) {
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, ext[mm], ext[mm + 1], ext[mm + 2], ext[mm + 3]);
            if (conv_hist != nullptr) {
                conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = ext[mm + 3];
            }
        }
    }
    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float v = ext[j];
#pragma unroll
        for (int mm = 1; mm <= k_max_m; ++mm) v = mm <= m ? ext[mm + j] : v;
        conv_state[static_cast<std::size_t>(j) * hidden + ch] = v;
    }
}

__device__ __forceinline__ std::size_t down_y_offset(int tile, int slot, int r, int n, int m) {
    return ((static_cast<std::size_t>(tile) * (k_topk * m) + slot) * k_tile + r) * m + n;
}

__device__ __forceinline__ void compact_unique_with_slot_map_warp0(
    const int32_t* __restrict__ idx, int nslots, int (&uexp)[k_topk * k_max_m],
    unsigned long long (&umask)[k_topk * k_max_m], uint8_t (&slot_u)[k_topk * k_max_m],
    int& nuniq) {
    const int lane = threadIdx.x & 31;
    // idx is read before pdl_wait because router completed before moe_up triggered dependents.
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    uint64_t remaining = nslots == 64 ? ~0ULL : ((1ULL << nslots) - 1ULL);
    int u = 0;
    for (; remaining != 0ULL; ++u) {
        const int s = __ffsll(static_cast<long long>(remaining)) - 1;
        const int e = __shfl_sync(0xFFFFFFFFu, s < 32 ? lo : hi, s & 31);
        const uint64_t mask = slot_mask(e, lo, hi);
        remaining &= ~mask;
        if (lane == 0) {
            uexp[u] = e;
            umask[u] = mask;
        }
        if ((mask >> lane) & 1ULL) slot_u[lane] = static_cast<uint8_t>(u);
        if ((mask >> (lane + 32)) & 1ULL) slot_u[lane + 32] = static_cast<uint8_t>(u);
    }
    if (lane == 0) nuniq = u;
}

template <int k_groups = k_down_groups, int k_warps = k_down_warps>
__device__ __forceinline__ void reduce_down_par_tile(int warp, int lane, int g, int t, int base,
                                                     int u_count, const float (&d)[4],
                                                     float (&part)[k_warps][32][4],
                                                     float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m]) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (threadIdx.x < k_down_par * 32 && base + (threadIdx.x >> 5) < u_count) {
        const int pp = threadIdx.x >> 5;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_groups; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[pp * k_groups + j][lane][v];
        }
        float (&y)[k_tile][k_max_m] = ybuf[base + pp];
        y[g][2 * t] = round_bf16(s[0]);
        y[g][2 * t + 1] = round_bf16(s[1]);
        y[g + 8][2 * t] = round_bf16(s[2]);
        y[g + 8][2 * t + 1] = round_bf16(s[3]);
    }
    __syncthreads();
}

__device__ __forceinline__ void combine_ybuf_to_sbuf(
    int m, const float* __restrict__ wts, const uint8_t (&slot_u)[k_topk * k_max_m],
    const float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m], float (&sbuf)[k_max_m][k_tile]) {
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), ybuf[slot_u[sl]][r][n]));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
}

template <int k_swarps = k_split_warps>
__device__ __forceinline__ void store_down_split_tile(int warp, int lane, int g, int t, int tile,
                                                      int slot, int m, const float (&d)[4],
                                                      float (&part)[k_swarps][32][4],
                                                      uint16_t* __restrict__ down_y) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_swarps; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[j][lane][v];
        }
        if (2 * t < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t, m)] = f32_to_bf16_bits(s[0]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t, m)] = f32_to_bf16_bits(s[2]);
        }
        if (2 * t + 1 < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t + 1, m)] = f32_to_bf16_bits(s[1]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t + 1, m)] = f32_to_bf16_bits(s[3]);
        }
    }
    __syncthreads();
}

template <bool Tree = false, int kH = k_h, int kExperts = k_experts>
__device__ __forceinline__ void finish_down_split(
    int tile, int m, int warp, int lane, int lo, int hi, const float* __restrict__ wts,
    const float* __restrict__ conv_w, float* __restrict__ conv_state, float* __restrict__ out,
    float* __restrict__ conv_hist, const uint16_t* __restrict__ down_y,
    uint32_t* __restrict__ arrived, int (&first)[k_topk * k_max_m + kExperts],
    float (&sbuf)[k_max_m][k_tile], bool& last, const uint8_t* __restrict__ tree_mask = nullptr) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&arrived[tile], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) arrived[tile] = 0u;
    if (warp == 0) {
        for (int i = lane; i < kExperts; i += 32) first[i] = k_topk * k_max_m;
        __syncwarp();
        if (lo >= 0) atomicMin(&first[lo], lane);
        if (hi >= 0) atomicMin(&first[hi], lane + 32);
        __syncwarp();
        if (lo >= 0) first[kExperts + lane] = first[lo];
        if (hi >= 0) first[kExperts + lane + 32] = first[hi];
    }
    __syncthreads();
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            const uint16_t y =
                __ldcg(&down_y[down_y_offset(tile, first[kExperts + sl], r, n, m)]);
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), bf16_bits_to_f32(y)));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

__device__ __forceinline__ void accum_weighted_mask2(
    uint64_t mask, int n, int m, float s0, float s2, const float* swts, float& acc0, float& acc2) {
    if (n >= m) return;
    uint32_t km = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
    if (km == 0u) return;
    const float b0 = round_bf16(s0);
    const float b2 = round_bf16(s2);
    while (km != 0u) {
        const int k = __ffs(km) - 1;
        km &= km - 1u;
        const float wt = swts[n * k_topk + k];
        acc0 = __fadd_rn(acc0, __fmul_rn(wt, b0));
        acc2 = __fadd_rn(acc2, __fmul_rn(wt, b2));
    }
}

template <int k_fmt, l2::Evict E, int kH = k_h, int kI = k_i>
__device__ __forceinline__ void load_down_weights_16(
    int e, int tile, int g, int c, uint64_t wpol, const uint8_t* w, const uint8_t* ws,
    const float* wfactor, FastWeights<k_fmt>& fw) {
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(kI);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(kI);
    const std::size_t row0 =
        static_cast<std::size_t>(e) * kH + static_cast<std::size_t>(tile) * k_tile + g;
    const std::size_t row1 = row0 + 8;
    fw.r0 = load_fast_chunk<k_fmt, E>(w + row0 * k_cb, ws + row0 * k_sb, c, wpol);
    fw.r1 = load_fast_chunk<k_fmt, E>(w + row1 * k_cb, ws + row1 * k_sb, c, wpol);
    fw.factor = (k_fmt == 0) ? wfactor[e] : 1.0f;
}

template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_fused_compact_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][D::k_split_warps][32][4];
    __shared__ uint16_t yslot[k_max_m][k_topk][k_tile];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
    };

    FastWeights<k_fmt> nxt;
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
#pragma unroll
        for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        __syncthreads();
        if (warp < 2) {
            const int r = (warp << 5) | lane;
            const int hi = r >> 5;
            const int rr = r & 31;
            const int p = rr >> 2;
            const int t2 = rr & 3;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int j = 0; j < D::k_split_warps; ++j) {
                s0 += part[buf][j][rr][hi ? 2 : 0];
                s1 += part[buf][j][rr][hi ? 3 : 1];
            }
            const int row_out = p + (hi ? 8 : 0);
            auto scatter_slot = [&](int n, float val) {
                if (n >= m) return;
                uint32_t km = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
                if (km == 0u) return;
                const uint16_t vb = f32_to_bf16_bits(val);
                while (km != 0u) {
                    const int kk = __ffs(km) - 1;
                    km &= km - 1;
                    yslot[n][kk][row_out] = vb;
                }
            };
            scatter_slot(2 * t2, s0);
            scatter_slot(2 * t2 + 1, s1);
        }
    }
    __syncthreads();

    const int total_out = m * k_tile;
    if (threadIdx.x < total_out) {
        const int mm = threadIdx.x >> 4;
        const int col = threadIdx.x & 15;
        float s = 0.0f;
#pragma unroll
        for (int kk = 0; kk < k_topk; ++kk) {
            s = fmaf(swts[mm * k_topk + kk], bf16_bits_to_f32(yslot[mm][kk][col]), s);
        }
        sbuf[mm][col] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue_m1(int ch, float s0,
                                                       const float* __restrict__ conv_w,
                                                       float* __restrict__ conv_state,
                                                       float* __restrict__ out,
                                                       float* __restrict__ conv_hist) {
    if (conv_w == nullptr) {
        out[ch] = s0;
        return;
    }
    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    const float e0 = load_rw_f32(conv_state + ch);
    const float e1 = load_rw_f32(conv_state + kH + ch);
    const float e2 = load_rw_f32(conv_state + 2 * kH + ch);
    out[ch] = conv4_residual(cw, e0, e1, e2, s0);
    if (conv_hist != nullptr) conv_hist[ch] = s0;
    conv_state[ch] = e1;
    conv_state[kH + ch] = e2;
    conv_state[2 * kH + ch] = s0;
}

__device__ __forceinline__ float dot_mxfp8_chunk(const FastChunk<1>& ch,
                                                 const uint32_t (&xv)[16]) {
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w,
                               ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float2 lo = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
        const float2 hi = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
        acc = fmaf(lo.x, __uint_as_float(xv[2 * w + 0] << 16), acc);
        acc = fmaf(lo.y, __uint_as_float(xv[2 * w + 0] & 0xFFFF0000u), acc);
        acc = fmaf(hi.x, __uint_as_float(xv[2 * w + 1] << 16), acc);
        acc = fmaf(hi.y, __uint_as_float(xv[2 * w + 1] & 0xFFFF0000u), acc);
    }
    return acc * e8m0_to_f32(ch.s);
}

template <int k_rows, int k_stride = k_rows, int kH = k_h>
__device__ __forceinline__ void finish_down_m1_ybuf(int tile, const float (&ybuf)[k_topk][k_stride],
                                                    const float* wts, const float* conv_w,
                                                    float* conv_state, float* out,
                                                    float* conv_hist, bool trigger_pdl = true) {
    __syncthreads();
    if (trigger_pdl) pdl_trigger();
    if (threadIdx.x < k_rows) {
        const int r = threadIdx.x;
        float s = 0.0f;
#pragma unroll
        for (int u = 0; u < k_topk; ++u) {
            s = __fadd_rn(s, __fmul_rn(load_ro_f32(wts + u), ybuf[u][r]));
        }
        apply_down_epilogue_m1<kH>(tile * k_rows + r, round_bf16(s), conv_w, conv_state, out,
                                   conv_hist);
    }
}

template <int kH, int kI, l2::Evict E, bool Pipe>
__global__ void __launch_bounds__(128, 8)
moe_down_m1_stream4_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                           const float* __restrict__ conv_w, float* __restrict__ conv_state,
                           float* __restrict__ out, float* __restrict__ conv_hist) {
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_cb = FastLayout<0>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<0>::scale_bytes(k_k);
    constexpr int k_chunks = k_k / 32;
    constexpr int k_rows = 4;
    constexpr int k_steps = (k_rows * k_chunks) / 16;
    constexpr int k_sc_u4 = (k_rows * k_sb) / 16;
    constexpr int k_batch = (k_steps % 3 == 0) ? 3 : 2;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];
    __shared__ float ybuf[k_topk][k_rows];

    const int exp_slot = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    const int e = load_ro_i32(idx + exp_slot);
    const float factor = load_ro_f32(wfactor + e);
    const std::size_t row_base =
        static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * k_rows;
    const uint8_t* wbase = w + row_base * k_cb;
    const uint8_t* sbase = ws + row_base * k_sb;
    const uint16_t* xrow = act + static_cast<std::size_t>(exp_slot) * k_k;
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[exp_slot]);

    if (hl < k_sc_u4) {
        sc_sh[exp_slot][hl] = l2::ld_stream_256b<E>(sbase + 16 * hl, wpol);
    }
    if constexpr (k_sc_u4 > 16) {
        if (hl < k_sc_u4 - 16) {
            sc_sh[exp_slot][16 + hl] = l2::ld_stream<E>(sbase + 16 * (16 + hl), wpol);
        }
    }

    if constexpr (k_chunks == 16) {
        __syncwarp();
        pdl_wait();
#pragma unroll 1
        for (int r = 0; r < k_rows; ++r) {
            const uint4 q = l2::ld_stream_256b<E>(wbase + 16 * (16 * r + hl), wpol);
            const float a = half_warp_reduce_sum(
                dot_nvfp4_chunk_const(q, sc16[16 * r + hl], xrow + 32 * hl));
            if (hl == 0) ybuf[exp_slot][r] = round_bf16(a * factor);
        }
    } else {
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        auto accum_chunk = [&](int s, uint4 q) {
            const int ic = 16 * s + hl;
            const int r_lo = (16 * s) / k_chunks;
            const int split_lane = (r_lo + 1) * k_chunks - 16 * s;
            const int c_idx =
                (split_lane >= 16)
                    ? (ic - r_lo * k_chunks)
                    : (hl < split_lane ? (ic - r_lo * k_chunks) : (hl - split_lane));
            const float d = dot_nvfp4_chunk_const(q, sc16[ic], xrow + 32 * c_idx);
            const int r = (split_lane >= 16 || hl < split_lane) ? r_lo : (r_lo + 1);
            if (r == 0) a0 += d;
            else if (r == 1) a1 += d;
            else if (r == 2) a2 += d;
            else a3 += d;
        };

        if constexpr (Pipe) {
#if SEPPIA_HAS_BLACKWELL_CVT
            uint4 q0 = l2::ld_stream_256b<E>(wbase + 16 * hl, wpol);
            uint4 q1 = l2::ld_stream_256b<E>(wbase + 16 * (16 + hl), wpol);
            __syncwarp();
            pdl_wait();
#pragma unroll 1
            for (int s = 0; s < k_steps; ++s) {
                const uint4 q = q0;
                q0 = q1;
                if (s + 2 < k_steps) {
                    q1 = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 2) + hl), wpol);
                }
                accum_chunk(s, q);
            }
#else
            uint4 ring[k_batch];
#pragma unroll
            for (int s = 0; s < k_batch; ++s) {
                ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
            }
            __syncwarp();
            pdl_wait();
#pragma unroll
            for (int s = 0; s < k_steps; ++s) {
                const uint4 q = ring[s % k_batch];
                if (s + k_batch < k_steps) {
                    ring[s % k_batch] =
                        l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + k_batch) + hl), wpol);
                }
                accum_chunk(s, q);
            }
#endif
        } else {
            __syncwarp();
#pragma unroll
            for (int base = 0; base < k_steps; base += k_batch) {
                uint4 qv[k_batch];
#pragma unroll
                for (int b = 0; b < k_batch; ++b) {
                    qv[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (base + b) + hl), wpol);
                }
                if (base == 0) pdl_wait();
#pragma unroll
                for (int b = 0; b < k_batch; ++b) accum_chunk(base + b, qv[b]);
            }
        }

        a0 = half_warp_reduce_sum(a0);
        a1 = half_warp_reduce_sum(a1);
        a2 = half_warp_reduce_sum(a2);
        a3 = half_warp_reduce_sum(a3);
        if (hl == 0) {
            ybuf[exp_slot][0] = round_bf16(a0 * factor);
            ybuf[exp_slot][1] = round_bf16(a1 * factor);
            ybuf[exp_slot][2] = round_bf16(a2 * factor);
            ybuf[exp_slot][3] = round_bf16(a3 * factor);
        }
    }
    finish_down_m1_ybuf<k_rows, k_rows, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, l2::Evict E>
__global__ void __launch_bounds__(k_topk * 32, 4)
moe_down_m1_warp_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w,
                        const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist) {
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_steps = kI / 128;
    constexpr int k_cb = FastLayout<1>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<1>::scale_bytes(k_k);

    __shared__ float ybuf[k_topk][9];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const uint64_t wpol = l2::policy<E>();

    const int e = pdl_load_dep_i32(idx + warp);
    const std::size_t row =
        static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * 8 + g;
    const uint8_t* wrow = w + row * k_cb;
    const uint8_t* srow = ws + row * k_sb;
    const uint16_t* xrow = act + static_cast<std::size_t>(warp) * k_k;

    FastChunk<1> nxt = load_fast_chunk<1, E>(wrow, srow, t, wpol);
    pdl_wait();

    float acc = 0.0f;
#pragma unroll 1
    for (int step = 0; step < k_steps; ++step) {
        const FastChunk<1> cur = nxt;
        const int c = 4 * step + t;
        if (step + 1 < k_steps) {
            nxt = load_fast_chunk<1, E>(wrow, srow, c + 4, wpol);
        }
        uint32_t xv[16];
        load_x_chunk(xrow + 32 * c, xv);
        acc += dot_mxfp8_chunk(cur, xv);
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (t == 0) ybuf[warp][g] = round_bf16(acc);
    finish_down_m1_ybuf<8, 9, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_down_m1_stream2_mxfp8_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state, float* __restrict__ out,
                                 float* __restrict__ conv_hist) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr int k_cb = FastLayout<1>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<1>::scale_bytes(k_k);
    constexpr int k_u4_row = k_cb / 16;
    constexpr int k_rows = 2;
    constexpr int k_tiles = k_r / k_rows;

    __shared__ uint8_t sc_sh[k_topk][k_rows * k_sb];
    __shared__ float ybuf[k_topk][k_rows];

    const int exp_slot = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int grid_x = static_cast<int>(gridDim.x);
    const uint64_t wpol = l2::policy<E>();

    const int e = load_ro_i32(idx + exp_slot);
    const std::size_t e_row_base = static_cast<std::size_t>(e) * k_r;
    const uint16_t* xrow = act + static_cast<std::size_t>(exp_slot) * k_k;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[exp_slot]);

#pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < k_tiles; tile += grid_x) {
        const std::size_t row_base = e_row_base + static_cast<std::size_t>(tile) * k_rows;
        const uint8_t* wbase = w + row_base * k_cb;
        load_stream_u32_16<(k_rows * k_sb) / 4, E>(sc_u32, ws + row_base * k_sb, hl, wpol);

        uint4 ring[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
        }
        __syncwarp();
        if (tile == static_cast<int>(blockIdx.x)) pdl_wait();

        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll 1
        for (int base = 0; base < 9; base += 3) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const int s = base + b;
                const uint4 q = ring[b];
                if (s + 3 < 9) {
                    ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 3) + hl), wpol);
                }
                const int iu = 16 * s + hl;
                const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
                const int u_in_row = is_r1 ? (iu - k_u4_row) : iu;
                const float d =
                    dot_mxfp8_u4_bf16(q, sc_sh[exp_slot][iu >> 1], xrow + 16 * u_in_row);
                if (!is_r1) a0 += d;
                else a1 += d;
            }
        }
        a0 = half_warp_reduce_sum(a0);
        a1 = half_warp_reduce_sum(a1);
        if (hl == 0) {
            ybuf[exp_slot][0] = round_bf16(a0);
            ybuf[exp_slot][1] = round_bf16(a1);
        }
        const bool last_tile = (tile + grid_x >= k_tiles);
        finish_down_m1_ybuf<k_rows>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist, last_tile);
        if (!last_tile) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__(128, 8)
moe_down_multi_stream_mxfp8_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                   const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                   const uint8_t* __restrict__ ws, int m,
                                   const float* __restrict__ conv_w,
                                   float* __restrict__ conv_state, float* __restrict__ out,
                                   float* __restrict__ conv_hist,
                                   const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<1>::code_bytes(kI);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kI);
    constexpr int k_rows = 2;
    constexpr int k_tiles = kH / k_rows;
    constexpr int k_row_units = k_cb / 16;

    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    alignas(16) __shared__ uint8_t sc_sh[8][k_rows * k_sb];
    __shared__ float wacc[8][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const uint32_t hmask = lane_group_mask<16>();
    const int grid_x = static_cast<int>(gridDim.x);
    const uint64_t wpol = l2::policy<E>();

    if (tid < 32) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, m * k_topk, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    pdl_wait();

    const int u_count = nuniq;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[hw]);

    auto accum_slot = [&](int sl, float a0, float a1) {
        a0 = half_warp_reduce_sum(a0);
        a1 = half_warp_reduce_sum(a1);
        if (hl == 0) {
            const int mi = sl >> 3;
            const float wt = swts[sl];
            wacc[hw][mi][0] = __fadd_rn(wacc[hw][mi][0], __fmul_rn(wt, round_bf16(a0)));
            wacc[hw][mi][1] = __fadd_rn(wacc[hw][mi][1], __fmul_rn(wt, round_bf16(a1)));
        }
    };

#pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < k_tiles; tile += grid_x) {
        if (hl == 0) {
#pragma unroll
            for (int mi = 0; mi < k_max_m; ++mi) {
                if (mi < m) {
                    wacc[hw][mi][0] = 0.0f;
                    wacc[hw][mi][1] = 0.0f;
                }
            }
        }
        const std::size_t tile_row = static_cast<std::size_t>(tile) * k_rows;

#pragma unroll 1
        for (int u = hw; u < u_count; u += 8) {
            const int e = uexp[u];
            uint64_t mask = umask[u];
            if (mask == 0ULL) continue;
            const std::size_t row_base = static_cast<std::size_t>(e) * kH + tile_row;
            const uint8_t* wbase = w + row_base * k_cb;
            load_stream_u32_16<(k_rows * k_sb) / 4, E>(sc_u32, ws + row_base * k_sb, hl, wpol);

            auto load_step = [&](int s) -> uint4 {
                return l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
            };

            uint4 q0 = load_step(0);
            uint4 q1 = load_step(1);
            __syncwarp(hmask);
#pragma unroll 1
            while (mask != 0ULL) {
                const int sl0 = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= mask - 1ULL;
                const uint16_t* x0 = act + static_cast<std::size_t>(sl0) * kI;
                if (mask == 0ULL) {
                    float a0 = 0.0f;
                    float a1 = 0.0f;
#pragma unroll 1
                    for (int s = 0; s < 9; ++s) {
                        const uint4 q = q0;
                        q0 = q1;
                        if (s + 2 < 9) q1 = load_step(s + 2);
                        const int iu = 16 * s + hl;
                        const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
                        const int u_idx = is_r1 ? (iu - k_row_units) : iu;
                        const float d =
                            dot_mxfp8_u4_bf16(q, sc_sh[hw][iu >> 1], x0 + 16 * u_idx);
                        if (!is_r1) a0 += d;
                        else a1 += d;
                    }
                    accum_slot(sl0, a0, a1);
                } else {
                    const int sl1 = __ffsll(static_cast<long long>(mask)) - 1;
                    mask &= mask - 1ULL;
                    const uint16_t* x1 = act + static_cast<std::size_t>(sl1) * kI;
                    float a0_0 = 0.0f;
                    float a1_0 = 0.0f;
                    float a0_1 = 0.0f;
                    float a1_1 = 0.0f;
#pragma unroll 1
                    for (int s = 0; s < 9; ++s) {
                        const uint4 q = q0;
                        q0 = q1;
                        if (s + 2 < 9) q1 = load_step(s + 2);
                        const int iu = 16 * s + hl;
                        const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
                        const int u_idx = is_r1 ? (iu - k_row_units) : iu;
                        const float2 d = dot_mxfp8_u4_bf16_2(q, sc_sh[hw][iu >> 1],
                                                             x0 + 16 * u_idx, x1 + 16 * u_idx);
                        if (!is_r1) {
                            a0_0 += d.x;
                            a0_1 += d.y;
                        } else {
                            a1_0 += d.x;
                            a1_1 += d.y;
                        }
                    }
                    accum_slot(sl0, a0_0, a1_0);
                    accum_slot(sl1, a0_1, a1_1);
                    if (mask != 0ULL) {
                        q0 = load_step(0);
                        q1 = load_step(1);
                    }
                }
            }
            if (u + 8 < u_count) __syncwarp(hmask);
        }

        __syncthreads();
        if (tid < m * k_rows) {
            const int r = tid & 1;
            const int mi = tid >> 1;
            float s = 0.0f;
#pragma unroll
            for (int g_idx = 0; g_idx < 8; ++g_idx) s = __fadd_rn(s, wacc[g_idx][mi][r]);
            sbuf[mi][r] = round_bf16(s);
        }
        __syncthreads();
        const bool last_tile = (tile + grid_x >= k_tiles);
        if (last_tile) pdl_trigger();
        apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                              tree_mask);
        if (!last_tile) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_fused16_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                               const float* __restrict__ wts, const uint8_t* __restrict__ w,
                               const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                               int m, const float* __restrict__ conv_w,
                               float* __restrict__ conv_state, float* __restrict__ out,
                               float* __restrict__ conv_hist,
                               const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][D::k_split_warps][32][4];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
    };

    FastWeights<k_fmt> nxt{};
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const int n0 = 2 * t;
    const int n1 = 2 * t + 1;

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
#pragma unroll
        for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < D::k_split_warps; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[buf][j][lane][v];
            }
            accum_weighted_mask2(mask, n0, m, s[0], s[2], swts, acc0, acc2);
            accum_weighted_mask2(mask, n1, m, s[1], s[3], swts, acc1, acc3);
        }
    }
    pdl_trigger();
    if (warp != 0) return;

    if (n0 < m) {
        sbuf[n0][g] = round_bf16(acc0);
        sbuf[n0][g + 8] = round_bf16(acc2);
    }
    if (n1 < m) {
        sbuf[n1][g] = round_bf16(acc1);
        sbuf[n1][g + 8] = round_bf16(acc3);
    }
    __syncwarp();
    apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_streamk, l2::Evict E,
          bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_16_4wred_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w,
                         const uint8_t* __restrict__ ws, const float* __restrict__ wfactor, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         float* __restrict__ scratch, uint32_t* __restrict__ arrived,
                         int max_sharers, const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][4][D::k_split_warps][32];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int sched[6];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    if constexpr (k_streamk) {
        if (threadIdx.x == 0) {
            const int total_work = D::k_down_tiles * u_count;
            const int grid_n = static_cast<int>(gridDim.x);
            const int bid = static_cast<int>(blockIdx.x);
            const int wb = (bid * total_work) / grid_n;
            const int we = ((bid + 1) * total_work) / grid_n;
            if (wb >= we) {
                sched[0] = 0;
            } else {
                const int t0 = wb / u_count;
                const int u0 = wb - t0 * u_count;
                const int t0_end = (t0 + 1) * u_count;
                if (we <= t0_end) {
                    sched[0] = 1;
                    sched[1] = t0;
                    sched[2] = u0;
                    sched[3] = u0 + (we - wb);
                } else {
                    sched[0] = 2;
                    sched[1] = t0;
                    sched[2] = u0;
                    sched[3] = u_count;
                    sched[4] = t0 + 1;
                    sched[5] = we - t0_end;
                }
            }
        }
        __syncthreads();
    } else {
        (void)scratch;
        (void)arrived;
        (void)max_sharers;
    }

    const int n_phases = k_streamk ? sched[0] : 1;
    const int my_n = 2 * t + (warp & 1);
    const int my_r = g + ((warp & 2) ? 8 : 0);
    pdl_wait();

    for (int ph = 0; ph < n_phases; ++ph) {
        const int tile =
            k_streamk ? (ph == 0 ? sched[1] : sched[4]) : static_cast<int>(blockIdx.x);
        const int u_start = k_streamk ? (ph == 0 ? sched[2] : 0) : 0;
        const int u_stop = k_streamk ? (ph == 0 ? sched[3] : sched[5]) : u_count;

        auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
            load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
        };

        FastWeights<k_fmt> nxt{};
        if (u_start < u_stop) load_w(u_start, nxt);

        float acc = 0.0f;
#pragma unroll 1
        for (int u = u_start; u < u_stop; ++u) {
            const FastWeights<k_fmt> cur = nxt;
            if (u + 1 < u_stop) load_w(u + 1, nxt);
            const uint64_t mask = umask[u];
            const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_fast_weights<k_fmt>(cur, xrow, c, d);
            const int buf = u & 1;
            part[buf][0][warp][lane] = d[0];
            part[buf][1][warp][lane] = d[1];
            part[buf][2][warp][lane] = d[2];
            part[buf][3][warp][lane] = d[3];
            __syncthreads();
            if (warp < 4 && my_n < m) {
                uint32_t km = static_cast<uint32_t>((mask >> (8 * my_n)) & 0xFFu);
                if (km != 0u) {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < D::k_split_warps; ++j) s += part[buf][warp][j][lane];
                    const float b = round_bf16(s);
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        acc = __fadd_rn(acc, __fmul_rn(swts[my_n * k_topk + k], b));
                    }
                }
            }
        }

        if constexpr (!k_streamk) {
            pdl_trigger();
            if (warp < 4 && my_n < m) sbuf[my_n][my_r] = round_bf16(acc);
            __syncthreads();
            if (warp == 0) apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
        } else {
            const int total_work = D::k_down_tiles * u_count;
            const int grid_n = static_cast<int>(gridDim.x);
            const int tw0 = tile * u_count;
            const int tw1 = tw0 + u_count - 1;
            const int b0 = (tw0 * grid_n + grid_n - 1) / total_work;
            const int b1 = (tw1 * grid_n + grid_n - 1) / total_work;
            const int n_sharers = b1 - b0 + 1;
            bool do_epi = false;
            if (n_sharers == 1) {
                if (warp < 4 && my_n < m) sbuf[my_n][my_r] = round_bf16(acc);
                __syncthreads();
                do_epi = (warp == 0);
            } else {
                const int slot = static_cast<int>(blockIdx.x) - b0;
                const int stride = m * k_tile;
                if (warp < 4 && my_n < m) {
                    scratch[static_cast<std::size_t>(tile * max_sharers + slot) * stride +
                            my_n * k_tile + my_r] = acc;
                }
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) {
                    last = atomicAdd(&arrived[tile], 1u) == static_cast<uint32_t>(n_sharers - 1);
                }
                __syncthreads();
                if (last) {
                    __threadfence();
                    if (threadIdx.x == 0) arrived[tile] = 0u;
                    if (warp == 0) {
                        for (int i = lane; i < stride; i += 32) {
                            const int r = i & 15;
                            const int n = i >> 4;
                            float s = 0.0f;
                            for (int sh = 0; sh < n_sharers; ++sh) {
                                s = __fadd_rn(
                                    s, __ldcg(&scratch[static_cast<std::size_t>(tile * max_sharers +
                                                                                sh) *
                                                           stride +
                                                       i]));
                            }
                            sbuf[n][r] = round_bf16(s);
                        }
                        __syncwarp();
                        do_epi = true;
                    }
                }
            }
            if (do_epi) {
                apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                                  tree_mask);
            }
            if (ph + 1 < n_phases) __syncthreads();
        }
    }
}

template <int kH, int kI, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_down_q4k_m1_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const float* __restrict__ conv_w, float* __restrict__ conv_state,
                              float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr std::size_t k_rb = expert_row_bytes(ExpertFormat::q4_k, kI);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const std::size_t row_off = static_cast<std::size_t>(blockIdx.x) * k_rows + warp;
    const uint64_t pol = l2::policy<E>();

    auto load_slot = [&](int slot) {
        const int e = load_ro_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        return load_sb256_raw_8l<ExpertFormat::q4_k, E>(w + row * k_rb, sb, l8, pol);
    };

    pdl_wait();
    Sb256Raw8L<ExpertFormat::q4_k> nxt = load_slot(hw);
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const Sb256Raw8L<ExpertFormat::q4_k> cur = nxt;
        if (step + 1 < 4) nxt = load_slot(slot + 2);
        const auto dec = decode_sb256_8l<ExpertFormat::q4_k>(cur, l8, sb_base, 0xFFFFFFFFu);
        float dot = dot_q4k_8l_bf16(dec, sb, l8, act + static_cast<std::size_t>(slot) * kI);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(load_ro_f32(wts + slot), round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    pdl_trigger();
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(static_cast<int>(row_off), round_bf16(acc), conv_w, conv_state,
                                   out, conv_hist);
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ float dot_kquant_8l_bf16(const Sb256Dec8L<k_fmt>& dec, int sb, int l8,
                                                    const uint16_t* __restrict__ act_row) {
    if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int col0 = sb * 256 + g * 64 + h * 16;
        const int col1 = col0 + 32;
        const __nv_bfloat162 k128 = __float2bfloat162_rn(128.0f);
        __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 s1 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 sx0 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 sx1 = __float2bfloat162_rn(0.0f);
        auto accum_pair = [&](uint32_t w0, uint32_t w1, uint32_t ax0, uint32_t ax1, uint32_t bx0,
                              uint32_t bx1) {
            const uint32_t wl0_u = prmt(w0, 0x00000043u, 0x4140u);
            const uint32_t wl1_u = prmt(w0, 0x00000043u, 0x4342u);
            const uint32_t wh0_u = prmt(w1, 0x00000043u, 0x4140u);
            const uint32_t wh1_u = prmt(w1, 0x00000043u, 0x4342u);
            const __nv_bfloat162 wl0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl0_u), k128);
            const __nv_bfloat162 wl1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl1_u), k128);
            const __nv_bfloat162 wh0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh0_u), k128);
            const __nv_bfloat162 wh1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh1_u), k128);
            const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&ax0);
            const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&ax1);
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bx0);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bx1);
            sx0 = __hadd2(sx0, __hadd2(a0, a1));
            s0 = __hfma2(wl0, a0, s0);
            s0 = __hfma2(wl1, a1, s0);
            sx1 = __hadd2(sx1, __hadd2(b0, b1));
            s1 = __hfma2(wh0, b0, s1);
            s1 = __hfma2(wh1, b1, s1);
        };
        {
            const uint4 x0a = load_ro_u4(act_row + col0);
            const uint4 x1a = load_ro_u4(act_row + col1);
            accum_pair(static_cast<uint32_t>(dec.w0[0]), static_cast<uint32_t>(dec.w1[0]), x0a.x,
                       x0a.y, x1a.x, x1a.y);
            accum_pair(static_cast<uint32_t>(dec.w0[1]), static_cast<uint32_t>(dec.w1[1]), x0a.z,
                       x0a.w, x1a.z, x1a.w);
        }
        {
            const uint4 x0b = load_ro_u4(act_row + col0 + 8);
            const uint4 x1b = load_ro_u4(act_row + col1 + 8);
            accum_pair(static_cast<uint32_t>(dec.w0[2]), static_cast<uint32_t>(dec.w1[2]), x0b.x,
                       x0b.y, x1b.x, x1b.y);
            accum_pair(static_cast<uint32_t>(dec.w0[3]), static_cast<uint32_t>(dec.w1[3]), x0b.z,
                       x0b.w, x1b.z, x1b.w);
        }
        const float2 fs0 = __bfloat1622float2(s0);
        const float2 fs1 = __bfloat1622float2(s1);
        const float2 fx0 = __bfloat1622float2(sx0);
        const float2 fx1 = __bfloat1622float2(sx1);
        return fmaf(dec.d0, fs0.x + fs0.y, -dec.mn0 * (fx0.x + fx0.y)) +
               fmaf(dec.d1, fs1.x + fs1.y, -dec.mn1 * (fx1.x + fx1.y));
    } else {
        const __nv_bfloat162 k160 = __float2bfloat162_rn(160.0f);
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const uint2 x = __ldg(reinterpret_cast<const uint2*>(act_row + sb * 256 + sub * 32 +
                                                                 l8 * 4));
            const uint32_t u_raw = (static_cast<uint32_t>(dec.w[sub]) ^ 0x80808080u) - 0x60606060u;
            const uint32_t w0_u = prmt(u_raw, 0x00000043u, 0x4140u);
            const uint32_t w1_u = prmt(u_raw, 0x00000043u, 0x4342u);
            const __nv_bfloat162 w0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&w0_u), k160);
            const __nv_bfloat162 w1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&w1_u), k160);
            const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&x.x);
            const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&x.y);
            const float2 f = __bfloat1622float2(__hfma2(w1, x1, __hmul2(w0, x0)));
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const float sc =
                static_cast<float>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            acc = fmaf(dec.d * sc, f.x + f.y, acc);
        }
        return acc;
    }
}

template <int kH, int kI, ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(128, 6)
moe_down_kquant_m1_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                 float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const std::size_t row_off = static_cast<std::size_t>(blockIdx.x) * k_rows + warp;
    const uint64_t pol = l2::policy<E>();

    auto load_slot = [&](int slot) {
        const int e = load_ro_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    pdl_wait();
    Sb256Raw8L<k_fmt> nxt = load_slot(hw);
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (step + 1 < 4) nxt = load_slot(slot + 2);
        const auto dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, 0xFFFFFFFFu);
        float dot = dot_kquant_8l_bf16<k_fmt>(dec, sb, l8, act + static_cast<std::size_t>(slot) * kI);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(load_ro_f32(wts + slot), round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    pdl_trigger();
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(static_cast<int>(row_off), round_bf16(acc), conv_w, conv_state,
                                   out, conv_hist);
    }
}

template <int kH, int kI, int kExperts, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128, 6)
moe_down_q4k_multi_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 int m, const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state, float* __restrict__ out,
                                 float* __restrict__ conv_hist,
                                 const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(ExpertFormat::q4_k, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + warp;
    auto load_u = [&](int u) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * kH + row_off;
        return load_sb256_raw_8l<ExpertFormat::q4_k, E>(w + row * k_rb, sb, l8, pol);
    };

    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

    Sb256Raw8L<ExpertFormat::q4_k> nxt{};
    if (hw < u_count) nxt = load_u(hw);

#pragma unroll 1
    for (int u = hw; u < u_count; u += 2) {
        const Sb256Raw8L<ExpertFormat::q4_k> cur = nxt;
        if (u + 2 < u_count) nxt = load_u(u + 2);
        const auto dec = decode_sb256_8l<ExpertFormat::q4_k>(cur, l8, sb_base, hmask);
        const uint64_t mask = umask[u];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_q4k_8l_bf16(dec, sb, l8, act + static_cast<std::size_t>(sl) * kI);
                dot += __shfl_xor_sync(hmask, dot, 8);
                dot += __shfl_xor_sync(hmask, dot, 4);
                dot += __shfl_xor_sync(hmask, dot, 2);
                dot += __shfl_xor_sync(hmask, dot, 1);
                if (l16 == 0) acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
            if (lane == 0 && mi < m) {
                out[static_cast<std::size_t>(mi) * kH + row_off] = round_bf16(acc[mi]);
            }
        }
        return;
    }
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) {
        acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
        if (lane == 0 && mi < m) sbuf[mi][warp] = round_bf16(acc[mi]);
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_down_q8_m1_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const float* __restrict__ conv_w, float* __restrict__ conv_state,
                           float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_topk][k_blocks][8];
    __shared__ float q_d[k_topk][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_topk, k_blocks> q_sum;
    __shared__ float s_wts[k_topk];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t pol = l2::policy<E>();

    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + warp;
    Sb256Raw8L<k_fmt> pref[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const int e = load_ro_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        pref[step] = load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    }

    pdl_wait();
    if (tid < k_topk) {
        s_wts[tid] = load_ro_f32(wts + tid);
    }
    quantize_q8_1_coop<256, k_topk, kI, k_need_sum>(act, k_topk, q_qs, q_d, q_sum);
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(pref[step], l8, sb_base, 0xFFFFFFFFu);
        float dot = dot_sb256_8l_smem<k_fmt, k_blocks, k_need_sum>(
            dec, sb, l8, q_qs[slot], q_d[slot], q_sum.v[k_need_sum ? slot : 0]);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(s_wts[slot], round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    pdl_trigger();
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(static_cast<int>(row_off), round_bf16(acc), conv_w, conv_state,
                                   out, conv_hist);
    }
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(256, 4)
moe_down_q8_multi_preq_kernel(const Q8Block* __restrict__ q_act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                              const float* __restrict__ conv_w, float* __restrict__ conv_state,
                              float* __restrict__ out, float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float wred[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_in_blk = warp & 3;
    const int wgrp = warp >> 2;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + r_in_blk;
    auto load_u = [&](int u) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int u0 = wgrp * 2 + hw;
    Sb256Raw8L<k_fmt> nxt{};
    if (u0 < u_count) nxt = load_u(u0);

#pragma unroll 1
    for (int u = u0; u < u_count; u += 4) {
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (u + 4 < u_count) nxt = load_u(u + 4);
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, hmask);
        const uint64_t mask = umask[u];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_8l_global<k_fmt>(
                    dec, sb, l8, q_act + static_cast<std::size_t>(sl) * k_blocks);
                dot += __shfl_xor_sync(hmask, dot, 8);
                dot += __shfl_xor_sync(hmask, dot, 4);
                dot += __shfl_xor_sync(hmask, dot, 2);
                dot += __shfl_xor_sync(hmask, dot, 1);
                if (l16 == 0) acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) {
        acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
        if (lane == 0) wred[wgrp][mi][r_in_blk] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
        if (threadIdx.x < k_rows * m) {
            const int r = static_cast<int>(threadIdx.x) & 3;
            const int mi = static_cast<int>(threadIdx.x) >> 2;
            out[static_cast<std::size_t>(mi) * kH + static_cast<std::size_t>(tile) * k_rows + r] =
                round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
        }
        return;
    }
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & 3;
        const int mi = static_cast<int>(threadIdx.x) >> 2;
        sbuf[mi][r] = round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128, 1)
moe_down_q8_multi_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_max_slots][k_blocks][8];
    __shared__ float q_d[k_max_slots][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_slots, k_blocks> q_sum;
    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float pbuf[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_grp = warp & 1;
    const int p = warp >> 1;
    const int r_in_w = lane >> 3;
    const int sb = (lane >> 2) & 1;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const int b0 = sb * 8 + 2 * g;
    const int b1 = b0 + 1;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    quantize_q8_1_coop<128, k_max_slots, kI, k_need_sum>(act, nslots, q_qs, q_d, q_sum);
    __syncthreads();

    const int u_count = nuniq;
    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

#pragma unroll 1
    for (int u = p; u < u_count; u += 2) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const std::size_t row = static_cast<std::size_t>(e) * kH +
                                static_cast<std::size_t>(tile) * k_rows + r_grp * 4 + r_in_w;
        const Sb256Lane<k_fmt> wl = load_sb256_lane<k_fmt, E>(w + row * k_rb, sb, g, sb_base, pol);
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_q8<k_fmt, k_blocks, k_need_sum>(
                    wl, b0, b1, q_qs[sl], q_d[sl], q_sum.v[k_need_sum ? sl : 0]);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

    if ((lane & 7) == 0) {
        const int r = r_grp * 4 + r_in_w;
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) pbuf[p][mi][r] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & (k_rows - 1);
        const int mi = static_cast<int>(threadIdx.x) >> 3;
        sbuf[mi][r] = round_bf16(__fadd_rn(pbuf[0][mi][r], pbuf[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool Tree>
inline void launch_down_fast_impl(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                                  const Expert& expert, const float* conv_w, float* conv_state,
                                  float* out, float* conv_hist, const uint8_t* tree_mask,
                                  const Workspace& ws, const LaunchPolicy& policy, bool evict_first,
                                  bool enable_pdl, cudaStream_t stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = k_fmt == 0 ? expert.w2_factor : nullptr;
    const int sms = policy.sms > 0 ? policy.sms : 82;

    dispatch_evict(evict_first, [&](auto evict_c) {
        if (m == 1) {
            if constexpr (k_fmt == 0) {
                const bool small_sm_grid = policy.sms > 0 && policy.sms < 100;
                dispatch_bool(small_sm_grid, [&](auto pipe_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_down_m1_stream4_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value,
                                                   std::decay_t<decltype(pipe_c)>::value>,
                        dim3(kH / 4), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, wf,
                        conv_w, conv_state, out, conv_hist));
                });
            } else if constexpr (kI == 1152) {
                const int grid_x = pick_balanced_grid(kH / 2, sms);
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_stream2_mxfp8_kernel<std::decay_t<decltype(evict_c)>::value>,
                    dim3(grid_x), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, conv_w,
                    conv_state, out, conv_hist));
            } else {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_warp_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 8), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts, w, sc,
                    conv_w, conv_state, out, conv_hist));
            }
            return;
        }

        if constexpr (kH == 2304 && kI == 1152 && kExperts == 128 && k_fmt == 1) {
            if (m <= 2) {
                const int grid_x = pick_balanced_grid(kH / 2, sms);
                CUDA_CHECK(pdl_launch(
                    moe_down_multi_stream_mxfp8_kernel<2304, 1152, 128,
                                                       std::decay_t<decltype(evict_c)>::value,
                                                       Tree>,
                    dim3(grid_x), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, m, conv_w,
                    conv_state, out, conv_hist, tree_mask));
                return;
            }
        }

        auto launch_16 = [&](auto streamk_c, int grid_n, float* scr, uint32_t* cnt, int max_sh) {
            const bool pdl = std::decay_t<decltype(streamk_c)>::value ? false : enable_pdl;
            CUDA_CHECK(pdl_launch(
                moe_down_16_4wred_kernel<kH, kI, kExperts, k_fmt,
                                         std::decay_t<decltype(streamk_c)>::value,
                                         std::decay_t<decltype(evict_c)>::value, Tree>,
                dim3(grid_n), dim3(D::k_split_warps * 32), 0, stream, pdl, act, idx, wts, w, sc, wf,
                m, conv_w, conv_state, out, conv_hist, scr, cnt, max_sh, tree_mask));
        };

        if (policy.sms > 0) {
            const bool want_streamk = (policy.sms >= 100) || (m >= 5);
            if (want_streamk) {
                const int grid_n = std::max(D::k_down_tiles + 1, 2 * policy.sms);
                const int max_sharers = (grid_n + D::k_down_tiles - 1) / D::k_down_tiles + 1;
                const std::size_t need_scratch_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) *
                    static_cast<std::size_t>(max_sharers) * static_cast<std::size_t>(m) *
                    static_cast<std::size_t>(k_tile) * sizeof(float);
                const std::size_t need_counter_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) * sizeof(uint32_t);
                if (ws.scratch != nullptr && ws.counters != nullptr &&
                    ws.scratch_bytes >= need_scratch_bytes &&
                    ws.counter_bytes >= need_counter_bytes) {
                    launch_16(std::true_type{}, grid_n, static_cast<float*>(ws.scratch),
                              ws.counters, max_sharers);
                    return;
                }
            }
            if constexpr (k_fmt == 0) {
                CUDA_CHECK(pdl_launch(
                    moe_down_fused16_direct_kernel<kH, kI, kExperts, 0,
                                                   std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act,
                    idx, wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
            } else {
                launch_16(std::false_type{}, D::k_down_tiles, nullptr, nullptr, 1);
            }
            return;
        }
        CUDA_CHECK(pdl_launch(
            moe_down_fused_compact_kernel<kH, kI, kExperts, k_fmt,
                                          std::decay_t<decltype(evict_c)>::value, Tree>,
            dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act, idx,
            wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
    });
}


#ifdef SEPPIA_HAS_SM120A

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, bool evict_first, bool enable_pdl, const Shape& shape,
               cudaStream_t stream);
#endif

}  // namespace seppia::kernels::moe::detail
