#pragma once
#include "kernels/dense/s8tc_tiles.cuh"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

template <l2::Evict E>
__device__ __forceinline__ uint4 ld_s8tc_u4(const void* ptr, uint64_t pol) {
    (void)pol;
    if constexpr (E == l2::Evict::none) {
        return __ldg(static_cast<const uint4*>(ptr));
    } else {
        return __ldcs(static_cast<const uint4*>(ptr));
    }
}

template <l2::Evict E>
__device__ __forceinline__ uint2 ld_s8tc_u2(const void* ptr, uint64_t pol) {
    (void)pol;
    if constexpr (E == l2::Evict::none) {
        return __ldg(static_cast<const uint2*>(ptr));
    } else {
        return __ldcs(static_cast<const uint2*>(ptr));
    }
}

template <l2::Evict E>
__device__ __forceinline__ uint32_t ld_s8tc_u32(const void* ptr) {
    if constexpr (E == l2::Evict::none) {
        return __ldg(static_cast<const uint32_t*>(ptr));
    } else {
        return __ldcs(static_cast<const uint32_t*>(ptr));
    }
}

template <l2::Evict E>
__device__ __forceinline__ uint16_t ld_s8tc_u16(const void* ptr) {
    if constexpr (E == l2::Evict::none) {
        return __ldg(static_cast<const uint16_t*>(ptr));
    } else {
        return __ldcs(static_cast<const uint16_t*>(ptr));
    }
}

template <weights::DenseFormat Fmt>
struct RawTile;

template <>
struct RawTile<weights::DenseFormat::q4_0> {
    uint2 ql;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q5_0> {
    uint2 ql;
    uint16_t qh;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q8_0> {
    uint4 q;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q4_k> {
    uint2 ql;
    __half2 dm0;
    __half2 dm1;
};

template <>
struct RawTile<weights::DenseFormat::q5_k> {
    uint2 ql;
    uint16_t qh;
    __half2 dm0;
    __half2 dm1;
};

template <>
struct RawTile<weights::DenseFormat::q6_k> {
    uint2 ql;
    uint32_t qh;
    __half2 sc0;
    __half2 sc1;
};

template <>
struct RawTile<weights::DenseFormat::iq4_nl> {
    uint2 ql;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::iq4_xs> {
    uint2 ql;
    float d0;
    float d1;
};

template <weights::DenseFormat Fmt, l2::Evict Evict>
__device__ __forceinline__ RawTile<Fmt> fetch_raw_tile(const void* __restrict__ tile_ptr, int lane,
                                                       int gid, uint64_t wpol) {
    RawTile<Fmt> rt{};
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const auto* t = static_cast<const detail::S8tcTileQ4_0*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const auto* t = static_cast<const detail::S8tcTileQ5_0*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u16<Evict>(&t->qh[lane]);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const auto* t = static_cast<const detail::S8tcTileQ8_0*>(tile_ptr);
        rt.q = ld_s8tc_u4<Evict>(&t->q[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const auto* t = static_cast<const detail::S8tcTileQ4_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.dm0 = __ldg(&t->dm[gid]);
        rt.dm1 = __ldg(&t->dm[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const auto* t = static_cast<const detail::S8tcTileQ5_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u16<Evict>(&t->qh[lane]);
        rt.dm0 = __ldg(&t->dm[gid]);
        rt.dm1 = __ldg(&t->dm[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const auto* t = static_cast<const detail::S8tcTileQ6_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u32<Evict>(&t->qh[lane]);
        rt.sc0 = __ldg(&t->sc[gid]);
        rt.sc1 = __ldg(&t->sc[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const auto* t = static_cast<const detail::S8tcTileIQ4_NL*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const auto* t = static_cast<const detail::S8tcTileIQ4_XS*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    }
    return rt;
}

template <weights::DenseFormat Fmt, int BT, bool IsM1 = false>
__device__ __forceinline__ void mma_raw_tile_step(const RawTile<Fmt>& rt,
                                                  const int32_t* __restrict__ q8_qs,
                                                  const float2* __restrict__ q8_ds, int nblocks,
                                                  int blk, int loc_m, int gid, int gth,
                                                  float (&acc)[BT][4]) {
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        a0 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.x >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a2 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.x >> 4) & 0x0F0F0F0Fu), 0x08080808));
        a1 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.y >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a3 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.y >> 4) & 0x0F0F0F0Fu), 0x08080808));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const uint32_t qh16 = static_cast<uint32_t>(rt.qh);
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u)),
            0x10101010));
        a2 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u)),
            0x10101010));
        a1 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u)),
            0x10101010));
        a3 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u)),
            0x10101010));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        a0 = rt.q.x;
        a1 = rt.q.y;
        a2 = rt.q.z;
        a3 = rt.q.w;
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        a0 = (rt.ql.x >> 0) & 0x0F0F0F0Fu;
        a2 = (rt.ql.x >> 4) & 0x0F0F0F0Fu;
        a1 = (rt.ql.y >> 0) & 0x0F0F0F0Fu;
        a3 = (rt.ql.y >> 4) & 0x0F0F0F0Fu;
        const float2 f0 = __half22float2(rt.dm0);
        const float2 f1 = __half22float2(rt.dm1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const uint32_t qh16 = static_cast<uint32_t>(rt.qh);
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u);
        a2 = ((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u);
        a1 = ((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u);
        a3 = ((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u);
        const float2 f0 = __half22float2(rt.dm0);
        const float2 f1 = __half22float2(rt.dm1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        a0 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((rt.qh << 4) & 0x30303030u)),
            0x20202020));
        a2 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((rt.qh << 2) & 0x30303030u)),
            0x20202020));
        a1 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((rt.qh >> 0) & 0x30303030u)),
            0x20202020));
        a3 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((rt.qh >> 2) & 0x30303030u)),
            0x20202020));
        const float2 f0 = __half22float2(rt.sc0);
        const float2 f1 = __half22float2(rt.sc1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = rt.d0;
        dw1 = rt.d1;
    }

#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int m_base = bt * 8;
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        float2 ds0 = make_float2(0.0f, 0.0f);
        float2 ds1 = make_float2(0.0f, 0.0f);
        if constexpr (IsM1) {
            (void)nblocks;
            (void)loc_m;
            (void)m_base;
            (void)ds1;
            if (gid == 0) {
                const std::size_t qoff = static_cast<std::size_t>(blk) * 8u;
                b0 = static_cast<uint32_t>(__ldg(q8_qs + qoff + static_cast<std::size_t>(gth)));
                b1 = static_cast<uint32_t>(__ldg(q8_qs + qoff + static_cast<std::size_t>(gth + 4)));
            }
            if (gth == 0) ds0 = __ldg(q8_ds + static_cast<std::size_t>(blk));
        } else {
            const int mg = m_base + gid;
            if (mg < loc_m) {
                const std::size_t qoff =
                    (static_cast<std::size_t>(mg) * static_cast<std::size_t>(nblocks) +
                     static_cast<std::size_t>(blk)) *
                    8u;
                b0 = static_cast<uint32_t>(__ldg(q8_qs + qoff + static_cast<std::size_t>(gth)));
                b1 = static_cast<uint32_t>(__ldg(q8_qs + qoff + static_cast<std::size_t>(gth + 4)));
            }
            const int m0 = m_base + 2 * gth;
            const int m1 = m0 + 1;
            if (m0 < loc_m) {
                ds0 = __ldg(q8_ds +
                            static_cast<std::size_t>(m0) * static_cast<std::size_t>(nblocks) +
                            static_cast<std::size_t>(blk));
            }
            if (m1 < loc_m) {
                ds1 = __ldg(q8_ds +
                            static_cast<std::size_t>(m1) * static_cast<std::size_t>(nblocks) +
                            static_cast<std::size_t>(blk));
            }
        }

        if constexpr (Fmt == weights::DenseFormat::q6_k) {
            int32_t s[4] = {0, 0, 0, 0};
            const uint32_t a_lo[4] = {a0, a1, 0u, 0u};
            mma_m16n8k32_s8(s, a_lo, b0, 0u);
            int32_t h[4] = {0, 0, 0, 0};
            const uint32_t a_hi[4] = {0u, 0u, a2, a3};
            mma_m16n8k32_s8(h, a_hi, 0u, b1);
            acc[bt][0] = fmaf(ds0.x, fmaf(dw0, static_cast<float>(s[0]), dm0 * static_cast<float>(h[0])), acc[bt][0]);
            acc[bt][2] = fmaf(ds0.x, fmaf(dw1, static_cast<float>(s[2]), dm1 * static_cast<float>(h[2])), acc[bt][2]);
            if constexpr (!IsM1) {
                acc[bt][1] = fmaf(ds1.x, fmaf(dw0, static_cast<float>(s[1]), dm0 * static_cast<float>(h[1])), acc[bt][1]);
                acc[bt][3] = fmaf(ds1.x, fmaf(dw1, static_cast<float>(s[3]), dm1 * static_cast<float>(h[3])), acc[bt][3]);
            }
        } else {
            int32_t s[4] = {0, 0, 0, 0};
            const uint32_t af[4] = {a0, a1, a2, a3};
            mma_m16n8k32_s8(s, af, b0, b1);
            if constexpr (Fmt == weights::DenseFormat::q4_k || Fmt == weights::DenseFormat::q5_k) {
                acc[bt][0] = fmaf(dw0 * ds0.x, static_cast<float>(s[0]), fmaf(-dm0, ds0.y, acc[bt][0]));
                acc[bt][2] = fmaf(dw1 * ds0.x, static_cast<float>(s[2]), fmaf(-dm1, ds0.y, acc[bt][2]));
                if constexpr (!IsM1) {
                    acc[bt][1] = fmaf(dw0 * ds1.x, static_cast<float>(s[1]), fmaf(-dm0, ds1.y, acc[bt][1]));
                    acc[bt][3] = fmaf(dw1 * ds1.x, static_cast<float>(s[3]), fmaf(-dm1, ds1.y, acc[bt][3]));
                }
            } else {
                acc[bt][0] = fmaf(dw0 * ds0.x, static_cast<float>(s[0]), acc[bt][0]);
                acc[bt][2] = fmaf(dw1 * ds0.x, static_cast<float>(s[2]), acc[bt][2]);
                if constexpr (!IsM1) {
                    acc[bt][1] = fmaf(dw0 * ds1.x, static_cast<float>(s[1]), acc[bt][1]);
                    acc[bt][3] = fmaf(dw1 * ds1.x, static_cast<float>(s[3]), acc[bt][3]);
                }
            }
        }
    }
}

__device__ __forceinline__ void emit_q8_warp32(uint16_t bf_bits, int32_t* q8_qs_out,
                                               float2* q8_ds_out, std::size_t blk, int lane) {
    const float v = bf16_bits_to_f32(bf_bits);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(v * inv_d)));
    int32_t sum_q = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    }
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        q8_qs_out[blk * 8u + static_cast<std::size_t>(lane >> 2)] =
            static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        q8_ds_out[blk] = make_float2(d, d * static_cast<float>(sum_q));
    }
}

__device__ __forceinline__ uint32_t splitk_arrive_last(uint32_t* split_done, int tile_idx,
                                                       int split_k) {
    uint32_t ticket = 0u;
    // Acquire-release atomic orders prior split_partial stores before last-CTA reduction.
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                 : "=r"(ticket)
                 : "l"(split_done + tile_idx)
                 : "memory");
    const uint32_t is_last = (ticket == static_cast<uint32_t>(split_k - 1)) ? 1u : 0u;
    if (is_last != 0u) split_done[tile_idx] = 0u;
    return is_last;
}

__device__ __forceinline__ float sum_splitk_partials_cg(const float* base, int split_k,
                                                        std::size_t stride) {
    if (split_k == 2) {
        return __ldcg(base) + __ldcg(base + stride);
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    for (; k + 3 < split_k; k += 4) {
        s0 += __ldcg(base + static_cast<std::size_t>(k) * stride);
        s1 += __ldcg(base + static_cast<std::size_t>(k + 1) * stride);
        s2 += __ldcg(base + static_cast<std::size_t>(k + 2) * stride);
        s3 += __ldcg(base + static_cast<std::size_t>(k + 3) * stride);
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; k < split_k; ++k) {
        total += __ldcg(base + static_cast<std::size_t>(k) * stride);
    }
    return total;
}

__device__ __forceinline__ void emit_swiglu_bf16_q8(float g_sum, float u_sum, uint16_t* out_bf16,
                                                    std::size_t out_off, int32_t* q8_qs_out,
                                                    float2* q8_ds_out, std::size_t out_blk,
                                                    int lane) {
    const float gf = round_bf16(g_sum);
    const float uf = round_bf16(u_sum);
    const uint16_t bf_bits = f32_to_bf16_bits((gf / (1.0f + expf(-gf))) * uf);
    if (out_bf16 != nullptr) out_bf16[out_off] = bf_bits;
    if (q8_qs_out != nullptr) emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, out_blk, lane);
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void load_raw_row_32(const uint8_t* row_ptr, int blk, int gth,
                                                uint32_t& a_lo, uint32_t& a_hi, float& dw,
                                                float& dm) {
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ4_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 2 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ5_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t qh = load_u32_unaligned(bp + 2);
        const uint32_t w4 = load_u32_unaligned(bp + 6 + gth * 4);
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const uint32_t b = (w4 >> (j * 8)) & 0xFFu;
            const uint32_t v0 = (b & 0x0Fu) | (((qh >> o0) & 1u) << 4);
            const uint32_t v1 = (b >> 4) | (((qh >> (o0 + 16)) & 1u) << 4);
            w_lo |= v0 << (j * 8);
            w_hi |= v1 << (j * 8);
        }
        a_lo = w_lo;
        a_hi = w_hi;
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ8_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        a_lo = load_u32_unaligned(bp + 2 + gth * 4);
        a_hi = load_u32_unaligned(bp + 2 + 16 + gth * 4);
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int chunk64 = sub8 >> 1;
        const int half32 = sub8 & 1;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ4_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const float dmin = quant_f16_to_f32(load_u16_unaligned(bp + 2));
        uint8_t sc = 0, mn = 0;
        decode_k4_scale_min(sub8, bp + 4, sc, mn);
        dw = d * static_cast<float>(sc);
        dm = dmin * static_cast<float>(mn);
        const uint8_t* qs = bp + 16 + chunk64 * 32;
        const uint32_t w0 = load_u32_unaligned(qs + gth * 4);
        const uint32_t w1 = load_u32_unaligned(qs + 16 + gth * 4);
        a_lo = (half32 ? (w0 >> 4) : w0) & 0x0F0F0F0Fu;
        a_hi = (half32 ? (w1 >> 4) : w1) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int chunk64 = sub8 >> 1;
        const int half32 = sub8 & 1;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ5_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const float dmin = quant_f16_to_f32(load_u16_unaligned(bp + 2));
        uint8_t sc = 0, mn = 0;
        decode_k4_scale_min(sub8, bp + 4, sc, mn);
        dw = d * static_cast<float>(sc);
        dm = dmin * static_cast<float>(mn);
        const uint8_t ubit = static_cast<uint8_t>(1u << sub8);
        const uint8_t* qh = bp + 16;
        const uint8_t* qs = bp + 48 + chunk64 * 32;
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const int o1 = 16 + o0;
            const uint8_t b0 = qs[o0];
            const uint8_t b1 = qs[o1];
            const uint32_t v0 =
                (half32 ? static_cast<uint32_t>(b0 >> 4) : static_cast<uint32_t>(b0 & 0x0Fu)) |
                ((qh[o0] & ubit) ? 16u : 0u);
            const uint32_t v1 =
                (half32 ? static_cast<uint32_t>(b1 >> 4) : static_cast<uint32_t>(b1 & 0x0Fu)) |
                ((qh[o1] & ubit) ? 16u : 0u);
            w_lo |= v0 << (j * 8);
            w_hi |= v1 << (j * 8);
        }
        a_lo = w_lo;
        a_hi = w_hi;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int half128 = sub8 >> 2;
        const int quad32 = sub8 & 3;
        const bool hi_nib = quad32 >= 2;
        const int qh_shift = 2 * quad32;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ6_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp + 208));
        const auto* sc_ptr = reinterpret_cast<const int8_t*>(bp + 192) + half128 * 8;
        dw = d * static_cast<float>(sc_ptr[2 * quad32 + 0]);
        dm = d * static_cast<float>(sc_ptr[2 * quad32 + 1]);
        const uint8_t* ql = bp + half128 * 64 + ((quad32 & 1) ? 32 : 0);
        const uint8_t* qh = bp + 128 + half128 * 32;
        uint32_t u_lo = 0u, u_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const int o1 = 16 + o0;
            const uint32_t low0 =
                hi_nib ? static_cast<uint32_t>(ql[o0] >> 4) : static_cast<uint32_t>(ql[o0] & 0x0Fu);
            const uint32_t hi0 = static_cast<uint32_t>((qh[o0] >> qh_shift) & 3u);
            const uint32_t low1 =
                hi_nib ? static_cast<uint32_t>(ql[o1] >> 4) : static_cast<uint32_t>(ql[o1] & 0x0Fu);
            const uint32_t hi1 = static_cast<uint32_t>((qh[o1] >> qh_shift) & 3u);
            u_lo |= (low0 | (hi0 << 4)) << (j * 8);
            u_hi |= (low1 | (hi1 << 4)) << (j * 8);
        }
        a_lo = u_lo;
        a_hi = u_hi;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockIQ4_NL);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 2 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const int kbx = blk >> 3;
        const int ib = blk & 7;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockIQ4_XS);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const uint16_t scales_h = load_u16_unaligned(bp + 2);
        const uint32_t scales_l = load_u32_unaligned(bp + 4);
        const int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        dw = d * static_cast<float>(ls - 32);
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 8 + ib * 16 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
repack_s8tc_kernel(const uint8_t* __restrict__ src_raw, void* __restrict__ dst_tiles, int rows,
                   int cols, std::size_t row_bytes) {
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if (r0 < rows) {
        load_raw_row_32<Fmt>(src_raw + static_cast<std::size_t>(r0) * row_bytes, blk, gth, a0, a2,
                             dw0, dm0);
    }
    if (r1 < rows) {
        load_raw_row_32<Fmt>(src_raw + static_cast<std::size_t>(r1) * row_bytes, blk, gth, a1, a3,
                             dw1, dm1);
    }

    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        auto* t = static_cast<detail::S8tcTileQ4_0*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        auto* t = static_cast<detail::S8tcTileQ5_0*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nib = (((a0 >> (j * 8 + 4)) & 1u) << 0) |
                                 (((a2 >> (j * 8 + 4)) & 1u) << 1) |
                                 (((a1 >> (j * 8 + 4)) & 1u) << 2) |
                                 (((a3 >> (j * 8 + 4)) & 1u) << 3);
            qh |= static_cast<uint16_t>(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        auto* t = static_cast<detail::S8tcTileQ8_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint4(a0, a1, a2, a3);
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        auto* t = static_cast<detail::S8tcTileQ4_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->dm[gid] = __floats2half2_rn(dw0, dm0);
            t->dm[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        auto* t = static_cast<detail::S8tcTileQ5_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nib = (((a0 >> (j * 8 + 4)) & 1u) << 0) |
                                 (((a2 >> (j * 8 + 4)) & 1u) << 1) |
                                 (((a1 >> (j * 8 + 4)) & 1u) << 2) |
                                 (((a3 >> (j * 8 + 4)) & 1u) << 3);
            qh |= static_cast<uint16_t>(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) {
            t->dm[gid] = __floats2half2_rn(dw0, dm0);
            t->dm[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        auto* t = static_cast<detail::S8tcTileQ6_K*>(dst_tiles) + wid;
        if (r0 >= rows) {
            a0 = 0x20202020u;
            a2 = 0x20202020u;
        }
        if (r1 >= rows) {
            a1 = 0x20202020u;
            a3 = 0x20202020u;
        }
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        t->qh[lane] = (((a0 >> 4) & 0x03030303u) << 0) | (((a2 >> 4) & 0x03030303u) << 2) |
                      (((a1 >> 4) & 0x03030303u) << 4) | (((a3 >> 4) & 0x03030303u) << 6);
        if (gth == 0) {
            t->sc[gid] = __floats2half2_rn(dw0, dm0);
            t->sc[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        auto* t = static_cast<detail::S8tcTileIQ4_NL*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        auto* t = static_cast<detail::S8tcTileIQ4_XS*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = dw0;
            t->d[gid + 8] = dw1;
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
dequant_s8tc_bf16_kernel(const uint8_t* __restrict__ w_tiles, __nv_bfloat16* __restrict__ dst_bf16,
                         int rows, int cols) {
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    detail::unpack_s8tc_tile<Fmt, l2::Evict::none>(w_tiles + static_cast<std::size_t>(wid) * k_tb,
                                                   lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1,
                                                   dm1);

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool hi_q6) {
        if (r >= rows) return;
        float f[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Fmt == weights::DenseFormat::q6_k) {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = (hi_q6 ? dm : dw) * static_cast<float>(b);
            } else if constexpr (Fmt == weights::DenseFormat::q4_k ||
                                 Fmt == weights::DenseFormat::q5_k) {
                const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
                f[j] = fmaf(dw, static_cast<float>(b), -dm);
            } else {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = dw * static_cast<float>(b);
            }
        }
        uint2 out;
        reinterpret_cast<__nv_bfloat162*>(&out)[0] = __floats2bfloat162_rn(f[0], f[1]);
        reinterpret_cast<__nv_bfloat162*>(&out)[1] = __floats2bfloat162_rn(f[2], f[3]);
        *reinterpret_cast<uint2*>(dst_bf16 + static_cast<std::size_t>(r) * cols + k_off) = out;
    };

    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    const int k0 = blk * 32 + gth * 4;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k0 + 16, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k0 + 16, a3, dw1, dm1, true);
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
dequant_s8tc_fp8_kernel(const uint8_t* __restrict__ w_tiles, uint8_t* __restrict__ dst_fp8,
                        float* __restrict__ out_scales, int rows, int cols) {
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int n_tiles = (rows + 15) >> 4;
    if (tile_idx >= n_tiles) return;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;

    auto decode4 = [&](uint32_t word, float dw, float dm, bool hi_q6, float (&f)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Fmt == weights::DenseFormat::q6_k) {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = (hi_q6 ? dm : dw) * static_cast<float>(b);
            } else if constexpr (Fmt == weights::DenseFormat::q4_k ||
                                 Fmt == weights::DenseFormat::q5_k) {
                const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
                f[j] = fmaf(dw, static_cast<float>(b), -dm);
            } else {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = dw * static_cast<float>(b);
            }
        }
    };

    float amax0 = 0.0f;
    float amax1 = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
        detail::unpack_s8tc_tile<Fmt, l2::Evict::none>(tp + static_cast<std::size_t>(blk) * k_tb,
                                                       lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0,
                                                       dw1, dm1);
        float f[4];
        decode4(a0, dw0, dm0, false, f);
        amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode4(a2, dw0, dm0, true, f);
        amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode4(a1, dw1, dm1, false, f);
        amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode4(a3, dw1, dm1, true, f);
        amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));

    __shared__ float sm_amax[4][16];
    if (gth == 0) {
        sm_amax[wid][gid] = amax0;
        sm_amax[wid][gid + 8] = amax1;
    }
    __syncthreads();
    amax0 = fmaxf(fmaxf(sm_amax[0][gid], sm_amax[1][gid]),
                  fmaxf(sm_amax[2][gid], sm_amax[3][gid]));
    amax1 = fmaxf(fmaxf(sm_amax[0][gid + 8], sm_amax[1][gid + 8]),
                  fmaxf(sm_amax[2][gid + 8], sm_amax[3][gid + 8]));

    const float inv0 = (amax0 > 0.0f) ? (448.0f / amax0) : 0.0f;
    const float inv1 = (amax1 > 0.0f) ? (448.0f / amax1) : 0.0f;
    if (wid == 0 && gth == 0) {
        if (r0 < rows) out_scales[r0] = amax0 * (1.0f / 448.0f);
        if (r1 < rows) out_scales[r1] = amax1 * (1.0f / 448.0f);
    }

    for (int blk = wid; blk < n_blks; blk += 4) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
        detail::unpack_s8tc_tile<Fmt, l2::Evict::none>(tp + static_cast<std::size_t>(blk) * k_tb,
                                                       lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0,
                                                       dw1, dm1);
        const int k0 = blk * 32 + gth * 4;
        float f[4];
        if (r0 < rows) {
            decode4(a0, dw0, dm0, false, f);
            *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<std::size_t>(r0) * cols + k0) =
                fp8x::f32x4_to_e4m3x4(f[0] * inv0, f[1] * inv0, f[2] * inv0, f[3] * inv0);
            decode4(a2, dw0, dm0, true, f);
            *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<std::size_t>(r0) * cols + k0 + 16) =
                fp8x::f32x4_to_e4m3x4(f[0] * inv0, f[1] * inv0, f[2] * inv0, f[3] * inv0);
        }
        if (r1 < rows) {
            decode4(a1, dw1, dm1, false, f);
            *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<std::size_t>(r1) * cols + k0) =
                fp8x::f32x4_to_e4m3x4(f[0] * inv1, f[1] * inv1, f[2] * inv1, f[3] * inv1);
            decode4(a3, dw1, dm1, true, f);
            *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<std::size_t>(r1) * cols + k0 + 16) =
                fp8x::f32x4_to_e4m3x4(f[0] * inv1, f[1] * inv1, f[2] * inv1, f[3] * inv1);
        }
    }
}

template <weights::DenseFormat Fmt, int BT, int Warps, bool OutF32, l2::Evict Evict,
          bool IsM1 = false>
__global__ void __launch_bounds__(Warps * 32)
s8tc_gemv_16r_sk_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                        const float2* __restrict__ q8_ds, void* __restrict__ out, int rows,
                        int cols, int active_m) {
    const int m_off = static_cast<int>(blockIdx.x) * (BT * 8);
    if (m_off >= active_m) return;
    const int loc_m = min(BT * 8, active_m - m_off);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_idx = static_cast<int>(blockIdx.y);
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const int32_t* q8_qs_sub =
        q8_qs + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks) * 8u;
    const float2* q8_ds_sub =
        q8_ds + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }

    if (wid < n_blks) {
        if constexpr (BT >= 2) {
            for (int blk = wid; blk < n_blks; blk += Warps) {
                const RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk) * k_tb, lane, gid, wpol);
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(wid) * k_tb, lane, gid, wpol);
            for (int blk = wid; blk < n_blks; blk += Warps) {
                RawTile<Fmt> nxt{};
                const int nblk = blk + Warps;
                if (nblk < n_blks) {
                    nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(nblk) * k_tb,
                                                     lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, 1, IsM1>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid,
                                                gth, acc);
                cur = nxt;
            }
        }
    }

    if constexpr (IsM1) {
        __shared__ float sm1[Warps][16];
        if (gth == 0) {
            sm1[wid][gid] = acc[0][0];
            sm1[wid][gid + 8] = acc[0][2];
        }
        __syncthreads();
        if (tid < 16) {
            const int gr = row0 + tid;
            if (gr < rows) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) s += sm1[w][tid];
                if constexpr (OutF32) {
                    static_cast<float*>(out)[gr] = round_bf16(s);
                } else {
                    static_cast<uint16_t*>(out)[gr] = f32_to_bf16_bits(s);
                }
            }
        }
    } else {
        __shared__ float sm[Warps][16][8];
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            const int m_base = bt * 8;
            const int t0 = 2 * gth;
            const int t1 = t0 + 1;
            sm[wid][gid][t0] = acc[bt][0];
            sm[wid][gid][t1] = acc[bt][1];
            sm[wid][gid + 8][t0] = acc[bt][2];
            sm[wid][gid + 8][t1] = acc[bt][3];
            __syncthreads();
            if (tid < 128) {
                const int lr = tid >> 3;
                const int tm = tid & 7;
                const int gr = row0 + lr;
                const int lm = m_base + tm;
                if (gr < rows && lm < loc_m) {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < Warps; ++w) s += sm[w][lr][tm];
                    const std::size_t idx =
                        static_cast<std::size_t>(m_off + lm) * static_cast<std::size_t>(rows) +
                        static_cast<std::size_t>(gr);
                    if constexpr (OutF32) {
                        static_cast<float*>(out)[idx] = round_bf16(s);
                    } else {
                        static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(s);
                    }
                }
            }
            if (bt + 1 < BT) __syncthreads();
        }
    }
}

template <weights::DenseFormat Fmt, bool OutF32, bool IsM1, l2::Evict Evict>
__global__ void __launch_bounds__(128)
s8tc_gemv_16r_splitk_fused_kernel(const uint8_t* __restrict__ w_tiles,
                                  const int32_t* __restrict__ q8_qs,
                                  const float2* __restrict__ q8_ds,
                                  float* __restrict__ split_partial,
                                  uint32_t* __restrict__ split_done, void* __restrict__ out,
                                  int rows, int cols, int active_m) {
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    const int first_blk = blk0 + wid;
    if (first_blk < blk1) {
        RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
            tp + static_cast<std::size_t>(first_blk) * k_tb, lane, gid, wpol);
        for (int blk = first_blk; blk < blk1; blk += 4) {
            RawTile<Fmt> nxt{};
            const int nblk = blk + 4;
            if (nblk < blk1) {
                nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(nblk) * k_tb, lane,
                                                 gid, wpol);
            }
            mma_raw_tile_step<Fmt, 1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc);
            cur = nxt;
        }
    }

    if constexpr (IsM1) {
        __shared__ float sm1[4][16];
        if (gth == 0) {
            sm1[wid][gid] = acc[0][0];
            sm1[wid][gid + 8] = acc[0][2];
        }
        __syncthreads();
        if (wid != 0) return;

        if (lane < 16) {
            const float s = (sm1[0][lane] + sm1[1][lane]) + (sm1[2][lane] + sm1[3][lane]);
            const std::size_t dst_idx =
                static_cast<std::size_t>(tile_idx * split_k + sk) * 16u +
                static_cast<std::size_t>(lane);
            __stcg(split_partial + dst_idx, s);
        }
        __syncwarp();
        uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, tile_idx, split_k) : 0u;
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last == 0u || lane >= 16) return;

        const int gr = row0 + lane;
        if (gr < rows) {
            const std::size_t p_base =
                static_cast<std::size_t>(tile_idx * split_k) * 16u +
                static_cast<std::size_t>(lane);
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 16u);
            if constexpr (OutF32) {
                static_cast<float*>(out)[gr] = round_bf16(total);
            } else {
                static_cast<uint16_t*>(out)[gr] = f32_to_bf16_bits(total);
            }
        }
        return;
    }

    __shared__ float sm[4][16][8];
    __shared__ uint32_t s_last;
    sm[wid][gid][2 * gth] = acc[0][0];
    sm[wid][gid][2 * gth + 1] = acc[0][1];
    sm[wid][gid + 8][2 * gth] = acc[0][2];
    sm[wid][gid + 8][2 * gth + 1] = acc[0][3];
    __syncthreads();

    const int lr = tid >> 3;
    const int tm = tid & 7;
    if (tm < active_m) {
        const float s = (sm[0][lr][tm] + sm[1][lr][tm]) + (sm[2][lr][tm] + sm[3][lr][tm]);
        const std::size_t dst_idx =
            static_cast<std::size_t>(tile_idx * split_k + sk) * 128u + static_cast<std::size_t>(tid);
        __stcg(split_partial + dst_idx, s);
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, tile_idx, split_k);
    __syncthreads();
    if (s_last == 0u) return;

    const int gr = row0 + lr;
    if (gr < rows && tm < active_m) {
        const std::size_t p_base =
            static_cast<std::size_t>(tile_idx * split_k) * 128u + static_cast<std::size_t>(tid);
        const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 128u);
        const std::size_t idx =
            static_cast<std::size_t>(tm) * static_cast<std::size_t>(rows) +
            static_cast<std::size_t>(gr);
        if constexpr (OutF32) {
            static_cast<float*>(out)[idx] = round_bf16(total);
        } else {
            static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(total);
        }
    }
}

template <weights::DenseFormat Fmt, int BT, bool OutF32, l2::Evict Evict>
__global__ void __launch_bounds__(128)
s8tc_gemv_64r_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, void* __restrict__ out, int rows, int cols,
                     int active_m) {
    const int m_off = static_cast<int>(blockIdx.x) * (BT * 8);
    if (m_off >= active_m) return;
    const int loc_m = min(BT * 8, active_m - m_off);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_idx = static_cast<int>(blockIdx.y) * 4 + wid;
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const int32_t* q8_qs_sub =
        q8_qs + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks) * 8u;
    const float2* q8_ds_sub =
        q8_ds + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }

    if (n_blks == 8) {
        RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
        RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(tp + 1u * k_tb, lane, gid, wpol);
        RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(tp + 2u * k_tb, lane, gid, wpol);
        RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(tp + 3u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 0, loc_m, gid, gth, acc);
        r0 = fetch_raw_tile<Fmt, Evict>(tp + 4u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 1, loc_m, gid, gth, acc);
        r1 = fetch_raw_tile<Fmt, Evict>(tp + 5u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 2, loc_m, gid, gth, acc);
        r2 = fetch_raw_tile<Fmt, Evict>(tp + 6u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 3, loc_m, gid, gth, acc);
        r3 = fetch_raw_tile<Fmt, Evict>(tp + 7u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 4, loc_m, gid, gth, acc);
        mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 5, loc_m, gid, gth, acc);
        mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 6, loc_m, gid, gth, acc);
        mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 7, loc_m, gid, gth, acc);
    } else if (n_blks > 0) {
        if constexpr (BT >= 2) {
            for (int blk = 0; blk < n_blks; ++blk) {
                const RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk) * k_tb, lane, gid, wpol);
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
            for (int blk = 0; blk < n_blks; ++blk) {
                RawTile<Fmt> nxt{};
                if (blk + 1 < n_blks) {
                    nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk + 1) * k_tb,
                                                     lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
                cur = nxt;
            }
        }
    }

    const int r0 = row0 + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int lm0 = bt * 8 + 2 * gth;
        const int lm1 = lm0 + 1;
        auto store1 = [&](int r, int lm, float v) {
            if (r >= rows || lm >= loc_m) return;
            const std::size_t idx =
                static_cast<std::size_t>(m_off + lm) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(r);
            if constexpr (OutF32) static_cast<float*>(out)[idx] = round_bf16(v);
            else static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(v);
        };
        store1(r0, lm0, acc[bt][0]);
        store1(r0, lm1, acc[bt][1]);
        store1(r1, lm0, acc[bt][2]);
        store1(r1, lm1, acc[bt][3]);
    }
}

template <weights::DenseFormat Fmt, int BT, l2::Evict Evict>
__global__ void __launch_bounds__(256)
s8tc_gated_mix_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                      const float2* __restrict__ q8_ds, const __nv_bfloat16* __restrict__ xn,
                      uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                      std::size_t tap_row_elems, std::size_t tap_col_offset,
                      int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                      int group_dim, int cols, int active_m) {
    const int m_off = static_cast<int>(blockIdx.y) * (BT * 8);
    if (m_off >= active_m) return;
    const int loc_m = min(BT * 8, active_m - m_off);
    const int qblk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int wid_dt = wid & 1;
    const int wid_s = wid >> 1;
    const int tiles_per_group = group_dim >> 4;
    const int tile_idx = wid_s * tiles_per_group + qblk * 2 + wid_dt;

    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const int32_t* q8_qs_sub =
        q8_qs + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks) * 8u;
    const float2* q8_ds_sub =
        q8_ds + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }

    if (n_blks == 8) {
        RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
        RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(tp + 1u * k_tb, lane, gid, wpol);
        RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(tp + 2u * k_tb, lane, gid, wpol);
        RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(tp + 3u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 0, loc_m, gid, gth, acc);
        r0 = fetch_raw_tile<Fmt, Evict>(tp + 4u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 1, loc_m, gid, gth, acc);
        r1 = fetch_raw_tile<Fmt, Evict>(tp + 5u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 2, loc_m, gid, gth, acc);
        r2 = fetch_raw_tile<Fmt, Evict>(tp + 6u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 3, loc_m, gid, gth, acc);
        r3 = fetch_raw_tile<Fmt, Evict>(tp + 7u * k_tb, lane, gid, wpol);
        mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 4, loc_m, gid, gth, acc);
        mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 5, loc_m, gid, gth, acc);
        mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 6, loc_m, gid, gth, acc);
        mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 7, loc_m, gid, gth, acc);
    } else if (n_blks > 0) {
        if constexpr (BT >= 2) {
            for (int blk = 0; blk < n_blks; ++blk) {
                const RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk) * k_tb, lane, gid, wpol);
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
            for (int blk = 0; blk < n_blks; ++blk) {
                RawTile<Fmt> nxt{};
                if (blk + 1 < n_blks) {
                    nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk + 1) * k_tb,
                                                     lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
                cur = nxt;
            }
        }
    }

    __shared__ float s_acc[4][8][32];
    const int lr0 = wid_dt * 16 + gid;
    const int lr1 = lr0 + 8;
    const int d0 = qblk * 32 + lr0;
    const int d1 = qblk * 32 + lr1;
    const std::size_t hc_dim = static_cast<std::size_t>(group_dim) * 4u;
    const std::size_t grp_off = static_cast<std::size_t>(wid_s) * static_cast<std::size_t>(group_dim);

#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int m_base = bt * 8;
        const int lt0 = m_base + 2 * gth;
        const int lt1 = lt0 + 1;
        if (lt0 < loc_m) {
            const __nv_bfloat16* nr = xn + static_cast<std::size_t>(m_off + lt0) * hc_dim + grp_off;
            const float sig0 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][0])));
            const float sig2 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][2])));
            s_acc[wid_s][2 * gth][lr0] = sig0 * __bfloat162float(__ldg(nr + d0));
            s_acc[wid_s][2 * gth][lr1] = sig2 * __bfloat162float(__ldg(nr + d1));
        }
        if (lt1 < loc_m) {
            const __nv_bfloat16* nr = xn + static_cast<std::size_t>(m_off + lt1) * hc_dim + grp_off;
            const float sig1 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][1])));
            const float sig3 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][3])));
            s_acc[wid_s][2 * gth + 1][lr0] = sig1 * __bfloat162float(__ldg(nr + d0));
            s_acc[wid_s][2 * gth + 1][lr1] = sig3 * __bfloat162float(__ldg(nr + d1));
        }
        __syncthreads();

        const int lt = m_base + wid;
        if (lt < loc_m) {
            const float mix = (s_acc[0][wid][lane] + s_acc[1][wid][lane]) +
                              (s_acc[2][wid][lane] + s_acc[3][wid][lane]);
            const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
            const int gm = m_off + lt;
            const int d = qblk * 32 + lane;
            out_bf16[static_cast<std::size_t>(gm) * static_cast<std::size_t>(group_dim) + d] =
                bf_bits;
            if (tap_out != nullptr) {
                tap_out[static_cast<std::size_t>(gm) * tap_row_elems + tap_col_offset + d] = bf_bits;
            }
            if (q8_qs_out != nullptr) {
                const std::size_t blk =
                    static_cast<std::size_t>(gm) * static_cast<std::size_t>(group_dim >> 5) +
                    static_cast<std::size_t>(qblk);
                emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

template <weights::DenseFormat Fmt, int OutCols, l2::Evict Evict>
__global__ void __launch_bounds__(OutCols * 16)
s8tc_gated_mix_m1_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, const __nv_bfloat16* __restrict__ xn,
                         uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                         std::size_t tap_col_offset, int32_t* __restrict__ q8_qs_out,
                         float2* __restrict__ q8_ds_out, int group_dim) {
    static_assert(OutCols == 16 || OutCols == 32);
    const int blk_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int wid_k = wid & 1;
    const int wid_dt = (OutCols == 32) ? ((wid >> 1) & 1) : 0;
    const int wid_s = (OutCols == 32) ? (wid >> 2) : (wid >> 1);
    const int tiles_per_group = group_dim >> 4;
    const int tile_idx =
        wid_s * tiles_per_group + ((OutCols == 32) ? (blk_idx * 2 + wid_dt) : blk_idx);

    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const int blk0 = wid_k * 4;
    const uint8_t* tp =
        w_tiles + (static_cast<std::size_t>(tile_idx) * 8u + static_cast<std::size_t>(blk0)) * k_tb;
    const uint64_t wpol = l2::policy<Evict>();

    const RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
    const RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(tp + 1u * k_tb, lane, gid, wpol);
    const RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(tp + 2u * k_tb, lane, gid, wpol);
    const RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(tp + 3u * k_tb, lane, gid, wpol);

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    mma_raw_tile_step<Fmt, 1, true>(r0, q8_qs, q8_ds, 8, blk0 + 0, 1, gid, gth, acc);
    mma_raw_tile_step<Fmt, 1, true>(r1, q8_qs, q8_ds, 8, blk0 + 1, 1, gid, gth, acc);
    mma_raw_tile_step<Fmt, 1, true>(r2, q8_qs, q8_ds, 8, blk0 + 2, 1, gid, gth, acc);
    mma_raw_tile_step<Fmt, 1, true>(r3, q8_qs, q8_ds, 8, blk0 + 3, 1, gid, gth, acc);

    __shared__ float s_k[4][2][OutCols];
    if (gth == 0) {
        const int lr0 = wid_dt * 16 + gid;
        s_k[wid_s][wid_k][lr0] = acc[0][0];
        s_k[wid_s][wid_k][lr0 + 8] = acc[0][2];
    }
    __syncthreads();
    const int d = blk_idx * OutCols + lane;
    const std::size_t gd = static_cast<std::size_t>(group_dim);
    if (wid < 4 && (OutCols == 32 || lane < 16)) {
        const float raw = s_k[wid][0][lane] + s_k[wid][1][lane];
        const float sig = 1.0f / (1.0f + expf(-round_bf16(raw)));
        s_k[wid][0][lane] = sig * __bfloat162float(__ldg(xn + static_cast<std::size_t>(wid) * gd + d));
    }
    __syncthreads();
    if (tid >= OutCols) return;

    const float mix =
        (s_k[0][0][lane] + s_k[1][0][lane]) + (s_k[2][0][lane] + s_k[3][0][lane]);
    const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
    out_bf16[d] = bf_bits;
    if (tap_out != nullptr) tap_out[tap_col_offset + d] = bf_bits;
    if constexpr (OutCols == 32) {
        if (q8_qs_out != nullptr) {
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, static_cast<std::size_t>(blk_idx), lane);
        }
    } else {
        (void)q8_qs_out;
        (void)q8_ds_out;
    }
}

__global__ void __launch_bounds__(128)
quantize_bf16_q8_1_m1_kernel(const uint16_t* __restrict__ x_bits, int32_t* __restrict__ q8_qs_out,
                             float2* __restrict__ q8_ds_out, int n_blks) {
    const int blk = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (blk >= n_blks) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint16_t bits = x_bits[static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane)];
    emit_q8_warp32(bits, q8_qs_out, q8_ds_out, static_cast<std::size_t>(blk), lane);
}

template <weights::DenseFormat Fmt, bool IsM1, int WarpsPerTile, l2::Evict Evict>
__global__ void __launch_bounds__(WarpsPerTile * 64)
s8tc_silu_q8_fused_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                          const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                          uint32_t* __restrict__ split_done, uint16_t* __restrict__ silu_bf16_out,
                          float* __restrict__ tail_out, int32_t* __restrict__ q8_qs_out,
                          float2* __restrict__ q8_ds_out, int rows, int cols, int active_m,
                          int silu_rows, int tail_rows, float pre_scale, float tail_scale) {
    static_assert(WarpsPerTile == 4 || WarpsPerTile == 8);
    constexpr int k_wshift = (WarpsPerTile == 8) ? 3 : 2;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int half_tile = wid >> k_wshift;
    const int sub_w = wid & (WarpsPerTile - 1);
    const int tile_idx = bx * 2 + half_tile;
    const int row0 = tile_idx * 16;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    const int blk_start = blk0 + sub_w;
    const uint64_t wpol = l2::policy<Evict>();
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    if (row0 < rows && blk_start < blk1) {
        const uint8_t* tp =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
        RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
            tp + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
        for (int blk = blk_start; blk < blk1; blk += WarpsPerTile) {
            RawTile<Fmt> nxt{};
            const int nblk = blk + WarpsPerTile;
            if (nblk < blk1) {
                nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(nblk) * k_tb, lane,
                                                 gid, wpol);
            }
            mma_raw_tile_step<Fmt, 1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc);
            cur = nxt;
        }
    }

    if constexpr (IsM1) {
        __shared__ float sm1[2][WarpsPerTile][16];
        if (gth == 0) {
            sm1[half_tile][sub_w][gid] = acc[0][0];
            sm1[half_tile][sub_w][gid + 8] = acc[0][2];
        }
        __syncthreads();
        if (wid != 0) return;

        const int ht = lane >> 4;
        const int r16 = lane & 15;
        float s = (sm1[ht][0][r16] + sm1[ht][1][r16]) + (sm1[ht][2][r16] + sm1[ht][3][r16]);
        if constexpr (WarpsPerTile == 8) {
            s += (sm1[ht][4][r16] + sm1[ht][5][r16]) + (sm1[ht][6][r16] + sm1[ht][7][r16]);
        }
        const std::size_t dst_idx =
            static_cast<std::size_t>(bx * split_k + sk) * 32u + static_cast<std::size_t>(lane);
        __stcg(split_partial + dst_idx, s);
        __syncwarp();

        uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, bx, split_k) : 0u;
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last == 0u) return;

        const int r_base = bx * 32;
        const int row = r_base + lane;
        const std::size_t p_base =
            static_cast<std::size_t>(bx * split_k) * 32u + static_cast<std::size_t>(lane);
        if (r_base < silu_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 32u);
            const float scaled = round_bf16(total) * pre_scale;
            const float sv = scaled / (1.0f + expf(-scaled));
            const uint16_t bf_bits = f32_to_bf16_bits(sv);
            if (silu_bf16_out != nullptr) silu_bf16_out[row] = bf_bits;
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, static_cast<std::size_t>(bx), lane);
        } else if (tail_out != nullptr && lane < tail_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 32u);
            const float scaled = round_bf16(total) * pre_scale;
            tail_out[lane] = tail_scale / (1.0f + expf(-scaled));
        }
        return;
    }

    __shared__ float sm[2][4][16][8];
    __shared__ uint32_t s_last;
    sm[half_tile][sub_w][gid][2 * gth] = acc[0][0];
    sm[half_tile][sub_w][gid][2 * gth + 1] = acc[0][1];
    sm[half_tile][sub_w][gid + 8][2 * gth] = acc[0][2];
    sm[half_tile][sub_w][gid + 8][2 * gth + 1] = acc[0][3];
    __syncthreads();

    if (tid < active_m * 32) {
        const int mi = tid >> 5;
        const int lr = tid & 31;
        const int ht = lr >> 4;
        const int r16 = lr & 15;
        const float s =
            (sm[ht][0][r16][mi] + sm[ht][1][r16][mi]) + (sm[ht][2][r16][mi] + sm[ht][3][r16][mi]);
        const std::size_t dst_idx =
            (static_cast<std::size_t>(bx * split_k + sk) * static_cast<std::size_t>(active_m) +
             static_cast<std::size_t>(mi)) *
                32u +
            static_cast<std::size_t>(lr);
        __stcg(split_partial + dst_idx, s);
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, bx, split_k);
    __syncthreads();
    if (s_last == 0u) return;

    if (wid < active_m) {
        const int r_base = bx * 32;
        const int row = r_base + lane;
        const std::size_t step_stride = static_cast<std::size_t>(active_m) * 32u;
        const std::size_t p_base = static_cast<std::size_t>(bx * split_k) * step_stride +
                                   static_cast<std::size_t>(wid) * 32u +
                                   static_cast<std::size_t>(lane);
        if (r_base < silu_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, step_stride);
            const float scaled = round_bf16(total) * pre_scale;
            const float sv = scaled / (1.0f + expf(-scaled));
            const uint16_t bf_bits = f32_to_bf16_bits(sv);
            if (silu_bf16_out != nullptr) {
                silu_bf16_out[static_cast<std::size_t>(wid) * static_cast<std::size_t>(silu_rows) +
                              static_cast<std::size_t>(row)] = bf_bits;
            }
            const std::size_t out_blk =
                static_cast<std::size_t>(wid) * static_cast<std::size_t>(silu_rows >> 5) +
                static_cast<std::size_t>(bx);
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, out_blk, lane);
        } else if (tail_out != nullptr && lane < tail_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, step_stride);
            const float scaled = round_bf16(total) * pre_scale;
            tail_out[static_cast<std::size_t>(wid) * static_cast<std::size_t>(tail_rows) +
                     static_cast<std::size_t>(lane)] = tail_scale / (1.0f + expf(-scaled));
        }
    }
}

template <weights::DenseFormat Fmt, bool IsM1, l2::Evict Evict>
__global__ void __launch_bounds__(256)
s8tc_swiglu_q8_kernel(const uint8_t* __restrict__ w_gate_tiles,
                      const uint8_t* __restrict__ w_up_tiles, const int32_t* __restrict__ q8_qs,
                      const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                      uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                      int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out, int rows,
                      int cols, int active_m) {
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int half_tile = wid >> 2;
    const int sub_w = wid & 3;
    const int tile_idx = bx * 2 + half_tile;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    const int blk_start = blk0 + sub_w;
    const uint64_t wpol = l2::policy<Evict>();
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();

    const std::size_t tile_off =
        static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const uint8_t* tp_g = w_gate_tiles + tile_off;
    const uint8_t* tp_u = w_up_tiles + tile_off;

    float acc_g[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_u[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    if (blk_start < blk1) {
        RawTile<Fmt> cg = fetch_raw_tile<Fmt, Evict>(
            tp_g + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
        RawTile<Fmt> cu = fetch_raw_tile<Fmt, Evict>(
            tp_u + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
        for (int blk = blk_start; blk < blk1; blk += 4) {
            RawTile<Fmt> ng{}, nu{};
            const int nblk = blk + 4;
            if (nblk < blk1) {
                ng = fetch_raw_tile<Fmt, Evict>(tp_g + static_cast<std::size_t>(nblk) * k_tb, lane,
                                                gid, wpol);
                nu = fetch_raw_tile<Fmt, Evict>(tp_u + static_cast<std::size_t>(nblk) * k_tb, lane,
                                                gid, wpol);
            }
            mma_raw_tile_step<Fmt, 1, IsM1>(cg, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc_g);
            mma_raw_tile_step<Fmt, 1, IsM1>(cu, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc_u);
            cg = ng;
            cu = nu;
        }
    }

    if constexpr (IsM1) {
        (void)rows;
        __shared__ float sm_g1[2][4][16];
        __shared__ float sm_u1[2][4][16];
        if (gth == 0) {
            sm_g1[half_tile][sub_w][gid] = acc_g[0][0];
            sm_g1[half_tile][sub_w][gid + 8] = acc_g[0][2];
            sm_u1[half_tile][sub_w][gid] = acc_u[0][0];
            sm_u1[half_tile][sub_w][gid + 8] = acc_u[0][2];
        }
        __syncthreads();
        if (wid != 0) return;

        const int ht = lane >> 4;
        const int r16 = lane & 15;
        float g_sum =
            (sm_g1[ht][0][r16] + sm_g1[ht][1][r16]) + (sm_g1[ht][2][r16] + sm_g1[ht][3][r16]);
        float u_sum =
            (sm_u1[ht][0][r16] + sm_u1[ht][1][r16]) + (sm_u1[ht][2][r16] + sm_u1[ht][3][r16]);
        if (split_k > 1) {
            const std::size_t base =
                static_cast<std::size_t>(bx * (2 * split_k) + sk) * 32u +
                static_cast<std::size_t>(lane);
            __stcg(split_partial + base, g_sum);
            __stcg(split_partial + base + static_cast<std::size_t>(split_k) * 32u, u_sum);
            __syncwarp();

            uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, bx, split_k) : 0u;
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
            if (is_last == 0u) return;

            g_sum = 0.0f;
            u_sum = 0.0f;
            const std::size_t g_base =
                static_cast<std::size_t>(bx * (2 * split_k)) * 32u + static_cast<std::size_t>(lane);
            const std::size_t u_base = g_base + static_cast<std::size_t>(split_k) * 32u;
            for (int k = 0; k < split_k; ++k) {
                g_sum += __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * 32u);
                u_sum += __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * 32u);
            }
        }
        emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, static_cast<std::size_t>(bx * 32 + lane),
                            q8_qs_out, q8_ds_out, static_cast<std::size_t>(bx), lane);
        return;
    }

    __shared__ float sm_g[2][4][16][8];
    __shared__ float sm_u[2][4][16][8];
    __shared__ uint32_t s_last;
    sm_g[half_tile][sub_w][gid][2 * gth] = acc_g[0][0];
    sm_g[half_tile][sub_w][gid][2 * gth + 1] = acc_g[0][1];
    sm_g[half_tile][sub_w][gid + 8][2 * gth] = acc_g[0][2];
    sm_g[half_tile][sub_w][gid + 8][2 * gth + 1] = acc_g[0][3];
    sm_u[half_tile][sub_w][gid][2 * gth] = acc_u[0][0];
    sm_u[half_tile][sub_w][gid][2 * gth + 1] = acc_u[0][1];
    sm_u[half_tile][sub_w][gid + 8][2 * gth] = acc_u[0][2];
    sm_u[half_tile][sub_w][gid + 8][2 * gth + 1] = acc_u[0][3];
    __syncthreads();

    if (split_k == 1) {
        if (wid < active_m) {
            const int ht = lane >> 4;
            const int r16 = lane & 15;
            const float g_sum = (sm_g[ht][0][r16][wid] + sm_g[ht][1][r16][wid]) +
                                (sm_g[ht][2][r16][wid] + sm_g[ht][3][r16][wid]);
            const float u_sum = (sm_u[ht][0][r16][wid] + sm_u[ht][1][r16][wid]) +
                                (sm_u[ht][2][r16][wid] + sm_u[ht][3][r16][wid]);
            const std::size_t out_off =
                static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(bx * 32 + lane);
            const std::size_t out_blk =
                static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows >> 5) +
                static_cast<std::size_t>(bx);
            emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out, out_blk,
                                lane);
        }
        return;
    }

    const std::size_t slice_stride = static_cast<std::size_t>(active_m) * 32u;
    if (tid < active_m * 32) {
        const int mi = tid >> 5;
        const int lr = tid & 31;
        const int ht = lr >> 4;
        const int r16 = lr & 15;
        const float gs = (sm_g[ht][0][r16][mi] + sm_g[ht][1][r16][mi]) +
                         (sm_g[ht][2][r16][mi] + sm_g[ht][3][r16][mi]);
        const float us = (sm_u[ht][0][r16][mi] + sm_u[ht][1][r16][mi]) +
                         (sm_u[ht][2][r16][mi] + sm_u[ht][3][r16][mi]);
        const std::size_t base =
            static_cast<std::size_t>(bx * (2 * split_k) + sk) * slice_stride +
            static_cast<std::size_t>(mi) * 32u + static_cast<std::size_t>(lr);
        __stcg(split_partial + base, gs);
        __stcg(split_partial + base + static_cast<std::size_t>(split_k) * slice_stride, us);
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, bx, split_k);
    __syncthreads();
    if (s_last == 0u) return;

    if (wid < active_m) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const std::size_t g_base = static_cast<std::size_t>(bx * (2 * split_k)) * slice_stride +
                                   static_cast<std::size_t>(wid) * 32u +
                                   static_cast<std::size_t>(lane);
        const std::size_t u_base = g_base + static_cast<std::size_t>(split_k) * slice_stride;
        for (int k = 0; k < split_k; ++k) {
            g_sum += __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * slice_stride);
            u_sum += __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * slice_stride);
        }
        const std::size_t out_off =
            static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows) +
            static_cast<std::size_t>(bx * 32 + lane);
        const std::size_t out_blk =
            static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows >> 5) +
            static_cast<std::size_t>(bx);
        emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out, out_blk, lane);
    }
}

template <weights::DenseFormat Fmt, int BT, bool OutF32, l2::Evict Evict>
void launch_s8tc_gemv_bt(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                         void* out, int sms, cudaStream_t stream) {
    const int n_tiles = (w.rows + 15) >> 4;
    const int n_blks = w.cols >> 5;
    const unsigned gm = static_cast<unsigned>((m + BT * 8 - 1) / (BT * 8));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    auto dispatch_tile = [&](auto ev_tag) {
        constexpr l2::Evict k_ev = decltype(ev_tag)::value;
        if (n_blks <= 8 && ((n_tiles + 3) / 4) * static_cast<int>(gm) >= sms) {
            const dim3 grid(gm, static_cast<unsigned>((n_tiles + 3) / 4));
            s8tc_gemv_64r_kernel<Fmt, BT, OutF32, k_ev>
                <<<grid, 128, 0, stream>>>(w_bytes, q8_qs, q8_ds, out, w.rows, w.cols, m);
        } else {
            const dim3 grid(gm, static_cast<unsigned>(n_tiles));
            if constexpr (BT == 1) {
                if (m == 1) {
                    if (n_tiles <= sms && n_blks >= 32) {
                        s8tc_gemv_16r_sk_kernel<Fmt, 1, 8, OutF32, k_ev, true>
                            <<<grid, 256, 0, stream>>>(w_bytes, q8_qs, q8_ds, out, w.rows, w.cols,
                                                       m);
                    } else {
                        s8tc_gemv_16r_sk_kernel<Fmt, 1, 4, OutF32, k_ev, true>
                            <<<grid, 128, 0, stream>>>(w_bytes, q8_qs, q8_ds, out, w.rows, w.cols,
                                                       m);
                    }
                    return;
                }
            }
            if constexpr (BT <= 2) {
                if (n_tiles * static_cast<int>(gm) <= sms && n_blks >= 32) {
                    s8tc_gemv_16r_sk_kernel<Fmt, BT, 8, OutF32, k_ev>
                        <<<grid, 256, 0, stream>>>(w_bytes, q8_qs, q8_ds, out, w.rows, w.cols, m);
                    return;
                }
            }
            s8tc_gemv_16r_sk_kernel<Fmt, BT, 4, OutF32, k_ev>
                <<<grid, 128, 0, stream>>>(w_bytes, q8_qs, q8_ds, out, w.rows, w.cols, m);
        }
    };
    if (gm > 1u) {
        dispatch_tile(std::integral_constant<l2::Evict, l2::Evict::none>{});
    } else {
        dispatch_tile(std::integral_constant<l2::Evict, Evict>{});
    }
    CUDA_CHECK(cudaGetLastError());
}

template <weights::DenseFormat Fmt, l2::Evict Evict>
void launch_s8tc_gemv_fmt(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                          void* out_bf16, float* out_f32, int sms, float* split_partial,
                          uint32_t* split_done, cudaStream_t stream) {
    void* out = (out_f32 != nullptr) ? static_cast<void*>(out_f32) : out_bf16;
    const int n_tiles = (w.rows + 15) >> 4;
    const int n_blks = w.cols >> 5;
    if (m <= 8 && split_partial != nullptr && split_done != nullptr && n_tiles <= 128 &&
        n_blks >= 32) {
        int split_k = 1;
        if (n_tiles < sms) {
            const int max_sk = std::min({16, n_blks / 4, 1024 / n_tiles});
            for (int cand : {16, 8, 4, 2}) {
                if (cand <= max_sk && n_tiles * cand <= 2 * sms) {
                    split_k = cand;
                    break;
                }
            }
            if (split_k == 1 && max_sk >= 2) split_k = 2;
        } else if (n_tiles < 2 * sms && n_blks >= 64 && n_tiles * 2 <= 1024) {
            split_k = 2;
        }
        if (split_k > 1) {
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));
            const auto* w_bytes = static_cast<const uint8_t*>(w.data);
            const int mode = (out_f32 != nullptr ? 2 : 0) | (m == 1 ? 1 : 0);
            auto launch = [&](auto out_c, auto m1_c) {
                s8tc_gemv_16r_splitk_fused_kernel<Fmt, decltype(out_c)::value,
                                                  decltype(m1_c)::value, Evict>
                    <<<grid, 128, 0, stream>>>(w_bytes, q8_qs, q8_ds, split_partial, split_done,
                                               out, w.rows, w.cols, m);
            };
            switch (mode) {
                case 3: launch(std::true_type{}, std::true_type{}); break;
                case 2: launch(std::true_type{}, std::false_type{}); break;
                case 1: launch(std::false_type{}, std::true_type{}); break;
                default: launch(std::false_type{}, std::false_type{}); break;
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (out_f32 != nullptr) {
        if (m <= 8) {
            launch_s8tc_gemv_bt<Fmt, 1, true, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else if (m <= 16) {
            launch_s8tc_gemv_bt<Fmt, 2, true, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else {
            launch_s8tc_gemv_bt<Fmt, 4, true, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        }
    } else {
        if (m <= 8) {
            launch_s8tc_gemv_bt<Fmt, 1, false, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else if (m <= 16) {
            launch_s8tc_gemv_bt<Fmt, 2, false, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else if (m > 64 && n_tiles >= sms && n_tiles <= 256) {
            launch_s8tc_gemv_bt<Fmt, 8, false, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else {
            launch_s8tc_gemv_bt<Fmt, 4, false, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        }
    }
}

template <class Fn>
void dispatch_s8tc_fmt(weights::DenseFormat fmt, const char* msg, Fn&& fn) {
    using F = weights::DenseFormat;
    switch (fmt) {
        case F::q4_0: fn(std::integral_constant<F, F::q4_0>{}); break;
        case F::q5_0: fn(std::integral_constant<F, F::q5_0>{}); break;
        case F::q8_0: fn(std::integral_constant<F, F::q8_0>{}); break;
        case F::q4_k: fn(std::integral_constant<F, F::q4_k>{}); break;
        case F::q5_k: fn(std::integral_constant<F, F::q5_k>{}); break;
        case F::q6_k: fn(std::integral_constant<F, F::q6_k>{}); break;
        case F::iq4_nl: fn(std::integral_constant<F, F::iq4_nl>{}); break;
        case F::iq4_xs: fn(std::integral_constant<F, F::iq4_xs>{}); break;
        default: SEPPIA_CHECK(false, msg);
    }
}

template <weights::DenseFormat Fmt>
void launch_s8tc_gemv_evict(const weights::Dense& w, int m, const int32_t* q8_qs,
                            const float2* q8_ds, void* out_bf16, float* out_f32, int sms,
                            bool use_l2, float* split_partial, uint32_t* split_done,
                            cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_s8tc_gemv_fmt<Fmt, std::decay_t<decltype(ev_c)>::value>(
            w, m, q8_qs, q8_ds, out_bf16, out_f32, sms, split_partial, split_done, stream);
    });
}

template <weights::DenseFormat Fmt>
void launch_s8tc_gated_mix_fmt(const weights::Dense& w, int m, const int32_t* q8_qs,
                               const float2* q8_ds, const __nv_bfloat16* xn, uint16_t* out_bf16,
                               int32_t* qs_o, float2* ds_o, const GatedMixSpec& spec, int sms,
                               bool use_l2, cudaStream_t stream) {
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    auto* tap = static_cast<uint16_t*>(spec.tap_out);
    const int n_blks = w.cols >> 5;
    const int n_qblk = spec.group_dim >> 5;
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (m == 1 && n_blks == 8) {
            if (qs_o == nullptr || sms >= n_qblk * 2) {
                const dim3 grid16(static_cast<unsigned>(spec.group_dim >> 4), 1u);
                s8tc_gated_mix_m1_kernel<Fmt, 16, k_ev><<<grid16, 256, 0, stream>>>(
                    w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_col_offset, nullptr, nullptr,
                    spec.group_dim);
                if (qs_o != nullptr) {
                    const unsigned qgrid = static_cast<unsigned>((n_qblk + 3) / 4);
                    quantize_bf16_q8_1_m1_kernel<<<qgrid, 128, 0, stream>>>(out_bf16, qs_o, ds_o,
                                                                            n_qblk);
                }
            } else {
                const dim3 grid(static_cast<unsigned>(n_qblk), 1u);
                s8tc_gated_mix_m1_kernel<Fmt, 32, k_ev><<<grid, 512, 0, stream>>>(
                    w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_col_offset, qs_o, ds_o,
                    spec.group_dim);
            }
        } else if (m <= 8) {
            const dim3 grid(static_cast<unsigned>(n_qblk), 1u);
            s8tc_gated_mix_kernel<Fmt, 1, k_ev><<<grid, 256, 0, stream>>>(
                w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems, spec.tap_col_offset,
                qs_o, ds_o, spec.group_dim, w.cols, m);
        } else if (m <= 16) {
            const dim3 grid(static_cast<unsigned>(n_qblk), 1u);
            s8tc_gated_mix_kernel<Fmt, 2, k_ev><<<grid, 256, 0, stream>>>(
                w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems, spec.tap_col_offset,
                qs_o, ds_o, spec.group_dim, w.cols, m);
        } else {
            const dim3 grid(static_cast<unsigned>(n_qblk),
                            static_cast<unsigned>((m + 31) / 32));
            s8tc_gated_mix_kernel<Fmt, 4, k_ev><<<grid, 256, 0, stream>>>(
                w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems, spec.tap_col_offset,
                qs_o, ds_o, spec.group_dim, w.cols, m);
        }
    });
}

template <weights::DenseFormat Fmt, bool IsM1, int Wpt>
void launch_s8tc_silu_q8_cfg(const uint8_t* w_bytes, int rows, int cols, int m, dim3 grid,
                             const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                             uint32_t* split_done, uint16_t* silu_bf16_out, float* tail_out,
                             int32_t* q8_qs_out, float2* q8_ds_out, const SiluQ8Spec& spec,
                             bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        s8tc_silu_q8_fused_kernel<Fmt, IsM1, Wpt, std::decay_t<decltype(ev_c)>::value>
            <<<grid, Wpt * 64, 0, stream>>>(w_bytes, q8_qs, q8_ds, split_partial, split_done,
                                            silu_bf16_out, tail_out, q8_qs_out, q8_ds_out, rows,
                                            cols, m, spec.silu_rows, spec.tail_rows, spec.pre_scale,
                                            spec.tail_scale);
    });
}

template <weights::DenseFormat Fmt>
void launch_s8tc_swiglu_q8_fmt(const uint8_t* wg, const uint8_t* wu, int rows, int cols, int m,
                               dim3 grid, const int32_t* q8_qs, const float2* q8_ds,
                               float* split_partial, uint32_t* split_done, uint16_t* out_bf16,
                               int32_t* qs_o, float2* ds_o, bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (m == 1) {
            s8tc_swiglu_q8_kernel<Fmt, true, k_ev><<<grid, 256, 0, stream>>>(
                wg, wu, q8_qs, q8_ds, split_partial, split_done, out_bf16, qs_o, ds_o, rows, cols,
                m);
        } else {
            s8tc_swiglu_q8_kernel<Fmt, false, k_ev><<<grid, 256, 0, stream>>>(
                wg, wu, q8_qs, q8_ds, split_partial, split_done, out_bf16, qs_o, ds_o, rows, cols,
                m);
        }
    });
}

}  // namespace

}  // namespace seppia::kernels::dense
