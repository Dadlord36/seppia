#pragma once

#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/iq3s_grid.cuh"
#include "kernels/common/iq_grids.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {

inline constexpr int k_h = 2304;
inline constexpr int k_i = 1152;
inline constexpr int k_experts = 128;
inline constexpr int k_topk = 8;
inline constexpr int k_max_m = k_max_decode_m;
inline constexpr int k_tile = k_tile_rows_decode;
inline constexpr int k_up_warps = k_h / 128;
inline constexpr int k_up_slot_div = 4;
inline constexpr int k_down_groups = k_i / 128;
inline constexpr int k_down_par = 2;
inline constexpr int k_down_warps = k_down_groups * k_down_par;
inline constexpr int k_split_warps = k_down_groups;
inline constexpr int k_split_slot_div = 4;

template <int kH, int kI, int kExperts>
struct MoeDims {
    static constexpr int k_h = kH;
    static constexpr int k_i = kI;
    static constexpr int k_experts = kExperts;
    static constexpr int k_up_warps = kH / 128;
    static constexpr int k_down_groups = kI / 128;
    static constexpr int k_down_warps = k_down_groups * k_down_par;
    static constexpr int k_split_warps = k_down_groups;
    static constexpr int k_down_tiles = kH / k_tile;
};

// On sm_90+ PDL, memory-clobber loads keep dependent reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_ro_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ int load_ro_i32(const int* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_i32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_ro_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_rw_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t q5k_hi_bit(uint32_t vh, int sub) {
    return ((sub <= 4) ? (vh << (4 - sub)) : (vh >> (sub - 4))) & 0x10101010u;
}

__device__ __forceinline__ uint32_t q6_sub32_u32(uint32_t u) {
    return (u + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t q6k_hi2_bits(uint32_t qh, int q_idx) {
    return ((q_idx <= 2) ? (qh << (4 - 2 * q_idx)) : (qh >> 2)) & 0x30303030u;
}

constexpr bool is_kquant_fast_format(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::iq4_xs || fmt == ExpertFormat::q4_k ||
           fmt == ExpertFormat::q5_k || fmt == ExpertFormat::q6_k;
}

template <ExpertFormat k_fmt>
inline constexpr bool k_q8_needs_sum =
    (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k);

__device__ __forceinline__ void decode_kquant_dm_scales(uint4 hdr, int g, float& d0, float& d1,
                                                        float& mn0, float& mn1) {
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    uint32_t sc0 = 0u, sc1 = 0u, m0 = 0u, m1 = 0u;
    if (g < 2) {
        const int sh = 16 * g;
        sc0 = (hdr.y >> sh) & 63u;
        sc1 = (hdr.y >> (sh + 8)) & 63u;
        m0 = (hdr.z >> sh) & 63u;
        m1 = (hdr.z >> (sh + 8)) & 63u;
    } else {
        const int sh = 16 * (g - 2);
        sc0 = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
        sc1 = ((hdr.w >> (sh + 8)) & 0x0Fu) | (((hdr.y >> (sh + 14)) & 3u) << 4);
        m0 = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
        m1 = ((hdr.w >> (sh + 12)) & 0x0Fu) | (((hdr.z >> (sh + 14)) & 3u) << 4);
    }
    d0 = dm.x * static_cast<float>(sc0);
    d1 = dm.x * static_cast<float>(sc1);
    mn0 = dm.y * static_cast<float>(m0);
    mn1 = dm.y * static_cast<float>(m1);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// 4 packed E2M1 nibbles -> 4 scaled E4M3 bytes via 1 prmt.b32 magnitude LUT + sign scatter.
__device__ __forceinline__ uint32_t e2m1x4_lut_e4m3x4(uint32_t u16, uint32_t lut_lo,
                                                      uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t s = prmt(u16, 0u, 0x1100u);
    return mag | ((s << 4) & 0x00800080u) | (s & 0x80008000u);
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 e4m3, b=2x4 e4m3.
__device__ __forceinline__ void mma_m16n8k32_e4m3_z(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    const float z = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#else
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

// Positive E4M3 byte (0x00..0x7E) -> exact FP32 on INT32/FP32 pipes (zero HMUL2/HADD2/subnormals).
__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    const float norm = __uint_as_float((u << 20) + 0x3C000000u);
    const float sub = __uint_as_float(0x3C800000u | (u << 20)) - __uint_as_float(0x3C800000u);
    return u >= 8u ? norm : sub;
}

// |t| <= 128*127*120 = 1,950,720 < 2^22: adding 0x4B400000 (1.5*2^23) is bit-exact via IADD3+FADD (no XU I2FP).
__device__ __forceinline__ float s32_to_f32_fast(int32_t t) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(t)) - 12582912.0f;
}

// m*r in [0, 120]: FFMA(m, r, 1.5*2^23) rounds-to-nearest-even into byte 0; prmt packs without XU F2I.
__device__ __forceinline__ uint32_t e2m1_lut_u8x4(float m0, float m1, float m2, float m3,
                                                  float r) {
    const uint32_t u0 = __float_as_uint(fmaf(m0, r, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(m1, r, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(m2, r, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(m3, r, 12582912.0f));
    return prmt(prmt(u0, u1, 0x0040u), prmt(u2, u3, 0x0040u), 0x5410u);
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t max_u8x4(uint32_t x) {
    const uint32_t a = max(x & 0xFFu, (x >> 8) & 0xFFu);
    const uint32_t b = max((x >> 16) & 0xFFu, x >> 24);
    return max(a, b);
}

// 4 packed E2M1 nibbles -> 4 s8 via magnitude prmt LUT + borrow-free two's-complement negate (mag in [0,120]).
__device__ __forceinline__ uint32_t e2m1x4_lut_s8x4(uint32_t u16, uint32_t lut_lo,
                                                    uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t neg = (0x80808080u - mag) ^ 0x80808080u;
    const uint32_t smask = prmt(0x0000FF00u, 0u, (u16 >> 3) & 0x1111u);
    return (mag & ~smask) | (neg & smask);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8_z(int32_t (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

#if SEPPIA_HAS_BLACKWELL_CVT
__device__ __forceinline__ void f16x2_from_e2m1x4(uint32_t w, uint32_t (&h)[4]) {
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
}
#endif

struct Nvfp4Lut {
    uint32_t l0;
    uint32_t l1;
    uint32_t h0;
    uint32_t h1;
};

__device__ __forceinline__ Nvfp4Lut make_nvfp4_lut(float s, float f) {
    const float a = s * f;
    const float b = (1.5f * s) * f;
    const uint32_t w0 = pack_bf16x2(0.0f, 0.5f * a);
    const uint32_t w1 = pack_bf16x2(a, b);
    const uint32_t w2 = pack_bf16x2(2.0f * a, 2.0f * b);
    const uint32_t w3 = pack_bf16x2(4.0f * a, 4.0f * b);
    return Nvfp4Lut{prmt(w0, w1, 0x6420), prmt(w2, w3, 0x6420),
                    prmt(w0, w1, 0x7531), prmt(w2, w3, 0x7531)};
}

// Masking to 0x77777777 prevents prmt sign-extension; sign nibbles XOR bit 15 of BF16 high bytes.
__device__ __forceinline__ void lut_word(uint32_t w, const Nvfp4Lut& t, uint32_t* o) {
    const uint32_t sel = w & 0x77777777u;
    const uint32_t lo03 = prmt(t.l0, t.l1, sel);
    const uint32_t lo47 = prmt(t.l0, t.l1, sel >> 16);
    uint32_t hi03 = prmt(t.h0, t.h1, sel);
    uint32_t hi47 = prmt(t.h0, t.h1, sel >> 16);
    const uint32_t x03 = prmt(w, 0u, 0x1100);
    const uint32_t x47 = prmt(w, 0u, 0x3322);
    hi03 ^= ((x03 << 4) & 0x00800080u) | (x03 & 0x80008000u);
    hi47 ^= ((x47 << 4) & 0x00800080u) | (x47 & 0x80008000u);
    o[0] = prmt(lo03, hi03, 0x5140);
    o[1] = prmt(lo03, hi03, 0x7362);
    o[2] = prmt(lo47, hi47, 0x5140);
    o[3] = prmt(lo47, hi47, 0x7362);
}

template <int k_fmt>
struct FastChunk;

template <>
struct FastChunk<0> {
    uint4 q;
    uint16_t s;
};

template <>
struct FastChunk<1> {
    uint4 q0;
    uint4 q1;
    uint8_t s;
};

template <int k_fmt>
struct FastLayout {
    __host__ __device__ static constexpr int code_bytes(int k) { return k_fmt == 0 ? k / 2 : k; }
    __host__ __device__ static constexpr int scale_bytes(int k) { return k_fmt == 0 ? k / 16 : k / 32; }
};

template <int k_fmt, l2::Evict E>
__device__ __forceinline__ FastChunk<k_fmt> load_fast_chunk(const uint8_t* codes,
                                                            const uint8_t* scales, int c,
                                                            uint64_t pol) {
    FastChunk<k_fmt> ch;
    if constexpr (k_fmt == 0) {
        ch.q = l2::ld_stream_256b<E>(codes + 16 * c, pol);
        ch.s = l2::ld_u16_hinted<E>(scales + 2 * c, pol);
    } else {
        ch.q0 = l2::ld_stream_256b<E>(codes + 32 * c, pol);
        ch.q1 = l2::ld_stream_256b<E>(codes + 32 * c + 16, pol);
        ch.s = l2::ld_u8_hinted<E>(scales + c, pol);
    }
    return ch;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return __uint_as_float(s ? (static_cast<uint32_t>(s) << 23) : 0x00400000u);
}

__device__ __forceinline__ __nv_bfloat162 mxfp8_scale_bf16x2(uint8_t s) {
    return __bfloat162bfloat162(__ushort_as_bfloat16(
        s ? static_cast<uint16_t>(static_cast<uint32_t>(s) << 7) : static_cast<uint16_t>(0x0040u)));
}

template <bool k_apply_factor = true>
__device__ __forceinline__ void decode_fast_chunk(const FastChunk<0>& ch, float factor,
                                                  uint32_t (&o)[16]) {
#if SEPPIA_HAS_BLACKWELL_CVT
    const uint32_t s2 = fp8x::e4m3x2_to_f16x2(ch.s);
    const __half2 sc = *reinterpret_cast<const __half2*>(&s2);
    const __half2 slo = __low2half2(sc);
    const __half2 shi = __high2half2(sc);
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        f16x2_from_e2m1x4(words[w], h);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2 cs = __hmul2(*reinterpret_cast<const __half2*>(&h[b]), w < 2 ? slo : shi);
            const float2 v = __half22float2(cs);
            if constexpr (k_apply_factor) {
                o[4 * w + b] = pack_bf16x2(v.x * factor, v.y * factor);
            } else {
                o[4 * w + b] = pack_bf16x2(v.x, v.y);
            }
        }
    }
#else
    const float f = k_apply_factor ? factor : 1.0f;
    const float2 sf = fp8x::e4m3x2_to_f32x2(ch.s);
    const Nvfp4Lut tlo = make_nvfp4_lut(sf.x, f);
    const Nvfp4Lut thi = make_nvfp4_lut(sf.y, f);
    lut_word(ch.q.x, tlo, o);
    lut_word(ch.q.y, tlo, o + 4);
    lut_word(ch.q.z, thi, o + 8);
    lut_word(ch.q.w, thi, o + 12);
#endif
}

__device__ __forceinline__ uint32_t mxfp8_pair_bf16x2(uint32_t u32, uint32_t sel,
                                                      __nv_bfloat162 sc2) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    const uint32_t b = fp8x::e4m3x2_to_bf16x2((sel == 0x4140u) ? (u32 & 0xFFFFu) : (u32 >> 16));
    const __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    const uint32_t t = prmt(u32, 0u, sel);
    const uint32_t b = ((t << 4) & 0x07F007F0u) | ((t << 8) & 0x80008000u);
    const __nv_bfloat162 up =
        __bfloat162bfloat162(__ushort_as_bfloat16(static_cast<uint16_t>(247u << 7)));
    const __nv_bfloat162 v =
        __hmul2(__hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), up), sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ void decode_fast_chunk(const FastChunk<1>& ch, float,
                                                  uint32_t (&o)[16]) {
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w,
                               ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    const __nv_bfloat162 sc2 = mxfp8_scale_bf16x2(ch.s);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        o[2 * w + 0] = mxfp8_pair_bf16x2(words[w], 0x4140u, sc2);
        o[2 * w + 1] = mxfp8_pair_bf16x2(words[w], 0x4342u, sc2);
    }
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk(const uint16_t* xptr, uint32_t (&x)[16]) {
    const auto* xp = reinterpret_cast<const uint8_t*>(xptr);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint4 q = k_dep ? pdl_load_dep_u4(xp + 16 * v) : load_ro_u4(xp + 16 * v);
        x[4 * v + 0] = q.x;
        x[4 * v + 1] = q.y;
        x[4 * v + 2] = q.z;
        x[4 * v + 3] = q.w;
    }
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk_or_zero(const uint16_t* xrow, int c, uint32_t (&x)[16]) {
    if (xrow != nullptr) {
        load_x_chunk<k_dep>(xrow + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

template <int k_fmt>
__device__ __forceinline__ void mma_fast_chunks(const FastChunk<k_fmt>& r0,
                                                const FastChunk<k_fmt>& r1, float factor,
                                                const uint32_t (&x)[16], float (&d)[4]) {
    if constexpr (k_fmt == 0) {
#if SEPPIA_HAS_BLACKWELL_CVT
        uint32_t a[16];
        uint32_t b[16];
        decode_fast_chunk<false>(r0, 1.0f, a);
        decode_fast_chunk<false>(r1, 1.0f, b);
        float ld[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1]};
            mma_m16n8k16_bf16(ld, am, x[2 * i], x[2 * i + 1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = fmaf(ld[i], factor, d[i]);
#else
        const float2 sf0 = fp8x::e4m3x2_to_f32x2(r0.s);
        const float2 sf1 = fp8x::e4m3x2_to_f32x2(r1.s);
        auto step_word = [&](uint32_t w0, uint32_t w1, const Nvfp4Lut& t0, const Nvfp4Lut& t1,
                             int xbase) {
            uint32_t a[4];
            uint32_t b[4];
            lut_word(w0, t0, a);
            lut_word(w1, t1, b);
            const uint32_t am0[4] = {a[0], b[0], a[1], b[1]};
            mma_m16n8k16_bf16(d, am0, x[xbase + 0], x[xbase + 1]);
            const uint32_t am1[4] = {a[2], b[2], a[3], b[3]};
            mma_m16n8k16_bf16(d, am1, x[xbase + 2], x[xbase + 3]);
        };
        const Nvfp4Lut t0_lo = make_nvfp4_lut(sf0.x, factor);
        const Nvfp4Lut t1_lo = make_nvfp4_lut(sf1.x, factor);
        step_word(r0.q.x, r1.q.x, t0_lo, t1_lo, 0);
        step_word(r0.q.y, r1.q.y, t0_lo, t1_lo, 4);
        const Nvfp4Lut t0_hi = make_nvfp4_lut(sf0.y, factor);
        const Nvfp4Lut t1_hi = make_nvfp4_lut(sf1.y, factor);
        step_word(r0.q.z, r1.q.z, t0_hi, t1_hi, 8);
        step_word(r0.q.w, r1.q.w, t0_hi, t1_hi, 12);
#endif
    } else {
        const uint32_t w0[8] = {r0.q0.x, r0.q0.y, r0.q0.z, r0.q0.w,
                                r0.q1.x, r0.q1.y, r0.q1.z, r0.q1.w};
        const uint32_t w1[8] = {r1.q0.x, r1.q0.y, r1.q0.z, r1.q0.w,
                                r1.q1.x, r1.q1.y, r1.q1.z, r1.q1.w};
        const __nv_bfloat162 sc0 = mxfp8_scale_bf16x2(r0.s);
        const __nv_bfloat162 sc1 = mxfp8_scale_bf16x2(r1.s);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {
                mxfp8_pair_bf16x2(w0[i], 0x4140u, sc0), mxfp8_pair_bf16x2(w1[i], 0x4140u, sc1),
                mxfp8_pair_bf16x2(w0[i], 0x4342u, sc0), mxfp8_pair_bf16x2(w1[i], 0x4342u, sc1),
            };
            mma_m16n8k16_bf16(d, am, x[2 * i], x[2 * i + 1]);
        }
    }
}

__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, lo == e);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, hi == e);
    return static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
}

template <bool k_softcap = true>
__device__ __forceinline__ float swiglu_act(float gate_f32, float up_f32) {
    const float gate = round_bf16(gate_f32);
    const float up = round_bf16(up_f32);
    const float sig = 1.0f / (1.0f + expf(-gate));
    if constexpr (k_softcap) {
        return __fmul_rn(__fmul_rn(tanhf(gate * 0.25f) * 4.0f, sig), tanhf(up * 0.04f) * 25.0f);
    } else {
        return __fmul_rn(__fmul_rn(gate, sig), up);
    }
}

__host__ __device__ constexpr int expert_block_qk(ExpertFormat fmt) noexcept {
    switch (fmt) {
        case ExpertFormat::nvfp4:  return 16;
        case ExpertFormat::mxfp8:  return 32;
        case ExpertFormat::bf16:   return 1;
        case ExpertFormat::fp8:    return 1;
        case ExpertFormat::int8:   return 1;
        case ExpertFormat::q4_0:   return 32;
        case ExpertFormat::q5_0:   return 32;
        case ExpertFormat::q8_0:   return 32;
        case ExpertFormat::q4_k:   return 256;
        case ExpertFormat::q5_k:   return 256;
        case ExpertFormat::q6_k:   return 256;
        case ExpertFormat::iq4_nl: return 32;
        case ExpertFormat::iq4_xs: return 256;
        case ExpertFormat::iq3_s:  return 256;
        case ExpertFormat::iq2_xxs: return 256;
        case ExpertFormat::iq2_xs:  return 256;
        case ExpertFormat::iq2_s:   return 256;
        case ExpertFormat::iq3_xxs: return 256;
        case ExpertFormat::iq1_m:   return 256;
        case ExpertFormat::mxfp4:  return 32;
        case ExpertFormat::exl3:   return 128;
    }
    return 1;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(ExpertFormat fmt,
                                                           int cols) noexcept {
    const auto c = static_cast<std::size_t>(cols);
    switch (fmt) {
        case ExpertFormat::nvfp4:  return c / 2;
        case ExpertFormat::mxfp8:  return c;
        case ExpertFormat::bf16:   return c * 2;
        case ExpertFormat::fp8:    return c;
        case ExpertFormat::int8:   return c;
        case ExpertFormat::q4_0:   return (c / 32) * sizeof(BlockQ4_0);
        case ExpertFormat::q5_0:   return (c / 32) * sizeof(BlockQ5_0);
        case ExpertFormat::q8_0:   return (c / 32) * sizeof(BlockQ8_0);
        case ExpertFormat::q4_k:   return (c / 256) * sizeof(BlockQ4_K);
        case ExpertFormat::q5_k:   return (c / 256) * sizeof(BlockQ5_K);
        case ExpertFormat::q6_k:   return (c / 256) * sizeof(BlockQ6_K);
        case ExpertFormat::iq4_nl: return (c / 32) * sizeof(BlockIQ4_NL);
        case ExpertFormat::iq4_xs: return (c / 256) * sizeof(BlockIQ4_XS);
        case ExpertFormat::iq3_s:  return (c / 256) * sizeof(BlockIQ3_S);
        case ExpertFormat::iq2_xxs: return (c / 256) * sizeof(BlockIQ2_XXS);
        case ExpertFormat::iq2_xs:  return (c / 256) * sizeof(BlockIQ2_XS);
        case ExpertFormat::iq2_s:   return (c / 256) * sizeof(BlockIQ2_S);
        case ExpertFormat::iq3_xxs: return (c / 256) * sizeof(BlockIQ3_XXS);
        case ExpertFormat::iq1_m:   return (c / 256) * sizeof(BlockIQ1_M);
        case ExpertFormat::mxfp4:  return (c / 32) * sizeof(BlockMXFP4);
        case ExpertFormat::exl3:   return 0;
    }
    return 0;
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_row_chunk32(const uint8_t* row_data, const void* scales,
                                                   const float* factors, int expert_idx,
                                                   std::size_t global_row, int k_cols, int chunk32,
                                                   uint32_t (&out_bf16x2)[16]) {
    if constexpr (k_fmt == ExpertFormat::nvfp4) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 16);
        FastChunk<0> ch;
        ch.q = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 16);
        ch.s = load_u16_unaligned(sc_row + static_cast<std::size_t>(chunk32) * 2);
        decode_fast_chunk(ch, factors[expert_idx], out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::mxfp8) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 32);
        FastChunk<1> ch;
        ch.q0 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        ch.q1 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32 + 16);
        ch.s = sc_row[chunk32];
        decode_fast_chunk(ch, 1.0f, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::bf16) {
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 q = src[i];
            out_bf16x2[4 * i + 0] = q.x;
            out_bf16x2[4 * i + 1] = q.y;
            out_bf16x2[4 * i + 2] = q.z;
            out_bf16x2[4 * i + 3] = q.w;
        }
    } else if constexpr (k_fmt == ExpertFormat::fp8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        const uint4 q0 = src[0];
        const uint4 q1 = src[1];
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float2 lo = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
            const float2 hi = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
            out_bf16x2[2 * w + 0] = pack_bf16x2(lo.x * sc, lo.y * sc);
            out_bf16x2[2 * w + 1] = pack_bf16x2(hi.x * sc, hi.y * sc);
        }
    } else if constexpr (k_fmt == ExpertFormat::int8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const uint16_t* hw = reinterpret_cast<const uint16_t*>(
            row_data + static_cast<std::size_t>(chunk32) * 32);
        uint16_t h[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) h[k] = hw[k];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t lo_b = static_cast<uint32_t>(h[i] & 0xFFu) << 24;
            const uint32_t hi_b = static_cast<uint32_t>(h[i] & 0xFF00u) << 16;
            const float lo = __uint_as_float(
                                 static_cast<uint32_t>(static_cast<int32_t>(lo_b) >> 24) + 0x4B000100u) -
                             8388864.0f;
            const float hi = __uint_as_float(
                                 static_cast<uint32_t>(static_cast<int32_t>(hi_b) >> 24) + 0x4B000100u) -
                             8388864.0f;
            out_bf16x2[i] = pack_bf16x2(lo * sc, hi * sc);
        }
    } else if constexpr (k_fmt == ExpertFormat::q8_0) {
        const uint16_t* hw = reinterpret_cast<const uint16_t*>(
            row_data + static_cast<std::size_t>(chunk32) * 34);
        uint16_t h[17];
#pragma unroll
        for (int k = 0; k < 17; ++k) h[k] = hw[k];
        const float d = quant_f16_to_f32(h[0]);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t lo_b = static_cast<uint32_t>(h[1 + i] & 0xFFu) << 24;
            const uint32_t hi_b = static_cast<uint32_t>(h[1 + i] & 0xFF00u) << 16;
            const float lo = __uint_as_float(
                                 static_cast<uint32_t>(static_cast<int32_t>(lo_b) >> 24) + 0x4B000100u) -
                             8388864.0f;
            const float hi = __uint_as_float(
                                 static_cast<uint32_t>(static_cast<int32_t>(hi_b) >> 24) + 0x4B000100u) -
                             8388864.0f;
            out_bf16x2[i] = pack_bf16x2(lo * d, hi * d);
        }
    } else {
        float vals[32];
        auto dq32 = [&](auto tag) {
            using B = decltype(tag);
            dequant_block(load_block_unaligned<B>(row_data, static_cast<std::size_t>(chunk32)), vals);
        };
        if constexpr (k_fmt == ExpertFormat::q4_0) dq32(BlockQ4_0{});
        else if constexpr (k_fmt == ExpertFormat::q5_0) dq32(BlockQ5_0{});
        else if constexpr (k_fmt == ExpertFormat::iq4_nl) dq32(BlockIQ4_NL{});
        else if constexpr (k_fmt == ExpertFormat::mxfp4) dq32(BlockMXFP4{});
        else if constexpr (k_fmt == ExpertFormat::q4_k ||
                           k_fmt == ExpertFormat::q5_k) {
            constexpr bool k_q5 = (k_fmt == ExpertFormat::q5_k);
            const int sb = chunk32 >> 3, sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) *
                                                (k_q5 ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K));
            uint8_t sc = 0, m = 0;
            decode_k4_scale_min(sub, blk + 4, sc, m);
            const float d_sub = quant_f16_to_f32(load_u16_unaligned(blk)) * static_cast<float>(sc);
            const float m_sub = quant_f16_to_f32(load_u16_unaligned(blk + 2)) * static_cast<float>(m);
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + (k_q5 ? 48 : 16) + (sub >> 1) * 32;
            const bool hi_nib = (sub & 1) != 0;
            const uint8_t u_mask = static_cast<uint8_t>(1u << sub);
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int lo = hi_nib ? static_cast<int>(ql[l] >> 4) : static_cast<int>(ql[l] & 0x0Fu);
                const int hi = (k_q5 && (qh[l] & u_mask)) ? 16 : 0;
                vals[l] = d_sub * static_cast<float>(lo + hi) - m_sub;
            }
        } else if constexpr (k_fmt == ExpertFormat::q6_k) {
            const int sb = chunk32 >> 3;
            const int sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
            const int half = sub >> 2;
            const int q_idx = sub & 3;
            const uint16_t* qlw =
                reinterpret_cast<const uint16_t*>(blk + half * 64 + ((q_idx & 1) ? 32 : 0));
            const uint16_t* qhw = reinterpret_cast<const uint16_t*>(blk + 128 + half * 32);
            const uint16_t scw =
                *reinterpret_cast<const uint16_t*>(blk + 192 + half * 8 + q_idx * 2);
            const int8_t sc0 = static_cast<int8_t>(scw & 0xFFu);
            const int8_t sc1 = static_cast<int8_t>(scw >> 8);
            const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208));
            const bool hi_nib = q_idx >= 2;
            const int qh_shift = q_idx * 2;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const uint8_t qlb = static_cast<uint8_t>(qlw[l >> 1] >> (8 * (l & 1)));
                const uint8_t qhb = static_cast<uint8_t>(qhw[l >> 1] >> (8 * (l & 1)));
                const uint8_t lo4 = hi_nib ? static_cast<uint8_t>(qlb >> 4)
                                           : static_cast<uint8_t>(qlb & 0x0Fu);
                const uint8_t hi2 = static_cast<uint8_t>((qhb >> qh_shift) & 3u);
                const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
                vals[l] = d * static_cast<float>((l >> 4) ? sc1 : sc0) * static_cast<float>(q);
            }
        } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            const int sb = chunk32 >> 3;
            const int ib = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
            const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk));
            const uint16_t scales_h = *reinterpret_cast<const uint16_t*>(blk + 2);
            const uint8_t slb = static_cast<uint8_t>(
                (*reinterpret_cast<const uint16_t*>(blk + 4 + ((ib >> 1) & ~1))) >>
                (8 * ((ib >> 1) & 1)));
            const int ls = static_cast<int>(((slb >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint16_t* qw = reinterpret_cast<const uint16_t*>(blk + 8 + ib * 16);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t qb = static_cast<uint8_t>(qw[j >> 1] >> (8 * (j & 1)));
                vals[j] = dl * static_cast<float>(iq4nl_value(qb & 0x0Fu));
                vals[j + 16] = dl * static_cast<float>(iq4nl_value(qb >> 4));
            }
        } else if constexpr (k_fmt == ExpertFormat::iq3_s) {
            const int sb = chunk32 >> 3;
            const int c = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ3_S);
            const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk));
            const int pair = c >> 1;
            const bool hi = (c & 1) != 0;
            const uint16_t scw = *reinterpret_cast<const uint16_t*>(blk + 106 + (pair & ~1));
            const uint8_t sc = static_cast<uint8_t>(scw >> (8 * (pair & 1)));
            const float db = d * (1.0f + 2.0f * static_cast<float>(hi ? (sc >> 4) : (sc & 0x0Fu)));
            const uint16_t* qhw =
                reinterpret_cast<const uint16_t*>(blk + 2 + pair * 16 + (hi ? 8 : 0));
            const uint16_t qhbw = *reinterpret_cast<const uint16_t*>(blk + 66 + pair * 2);
            const uint8_t qhb = static_cast<uint8_t>(qhbw >> (hi ? 8 : 0));
            const uint16_t* sgnw =
                reinterpret_cast<const uint16_t*>(blk + 74 + pair * 8 + (hi ? 4 : 0));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx1 = static_cast<int>(qhw[l] & 0xFFu) | ((qhb << (8 - 2 * l)) & 256);
                const int idx2 = static_cast<int>(qhw[l] >> 8) | ((qhb << (7 - 2 * l)) & 256);
                const uint8_t s = static_cast<uint8_t>(sgnw[l >> 1] >> (8 * (l & 1)));
                const uint32_t g1 = *reinterpret_cast<const uint32_t*>(k_iq3s_grid[idx1]);
                const uint32_t g2 = *reinterpret_cast<const uint32_t*>(k_iq3s_grid[idx2]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p1 = __fmul_rn(db, static_cast<float>((g1 >> (8 * j)) & 0xFFu));
                    const float p2 = __fmul_rn(db, static_cast<float>((g2 >> (8 * j)) & 0xFFu));
                    vals[l * 8 + j] =
                        __int_as_float(__float_as_int(p1) ^
                                       (((s >> j) & 1u) != 0u ? 0x80000000u : 0u));
                    vals[l * 8 + j + 4] =
                        __int_as_float(__float_as_int(p2) ^
                                       (((s >> (j + 4)) & 1u) != 0u ? 0x80000000u : 0u));
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq2_xxs) {
            const int sb = chunk32 >> 3;
            const int c = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ2_XXS);
            const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk));
            const uint16_t* auxw = reinterpret_cast<const uint16_t*>(blk + 6 + c * 8);
            const uint32_t aux1 =
                static_cast<uint32_t>(auxw[0]) | (static_cast<uint32_t>(auxw[1]) << 16);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            const uint16_t* ixw = reinterpret_cast<const uint16_t*>(blk + 2 + c * 8);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = static_cast<int>(ixw[l >> 1] >> (8 * (l & 1))) & 0xFF;
                const uint8_t s = k_iq2xs_ksigns[(aux1 >> (7 * l)) & 127u];
                const uint64_t grow = *reinterpret_cast<const uint64_t*>(k_iq2xxs_grid[idx]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vals[l * 8 + j] =
                        db * static_cast<float>(static_cast<int8_t>((grow >> (8 * j)) & 0xFFu)) *
                        (((s >> j) & 1u) != 0u ? -1.0f : 1.0f);
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq2_xs) {
            const int sb = chunk32 >> 3;
            const int c = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ2_XS);
            const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk));
            const uint16_t scbw = *reinterpret_cast<const uint16_t*>(blk + 66 + (c & ~1));
            const uint8_t scb = static_cast<uint8_t>(scbw >> (8 * (c & 1)));
            const float db0 = d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint16_t q =
                    *reinterpret_cast<const uint16_t*>(blk + 2 + (c * 4 + l) * 2);
                const int idx = static_cast<int>(q & 511u);
                const uint8_t s = k_iq2xs_ksigns[q >> 9];
                const float dl = (l < 2) ? db0 : db1;
                const uint64_t grow = *reinterpret_cast<const uint64_t*>(k_iq2xs_grid[idx]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vals[l * 8 + j] =
                        dl * static_cast<float>(static_cast<int8_t>((grow >> (8 * j)) & 0xFFu)) *
                        (((s >> j) & 1u) != 0u ? -1.0f : 1.0f);
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq2_s) {
            const int sb = chunk32 >> 3;
            const int c = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ2_S);
            const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk));
            const uint8_t scb = static_cast<uint8_t>(
                (*reinterpret_cast<const uint16_t*>(blk + 74 + (c & ~1))) >> (8 * (c & 1)));
            const float db0 = d * (0.5f + static_cast<float>(scb & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
            const uint8_t qhb = static_cast<uint8_t>(
                (*reinterpret_cast<const uint16_t*>(blk + 66 + (c & ~1))) >> (8 * (c & 1)));
            const uint16_t* ixw = reinterpret_cast<const uint16_t*>(blk + 2 + c * 4);
            const uint16_t* sgnw = reinterpret_cast<const uint16_t*>(blk + 34 + c * 4);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = static_cast<int>(ixw[l >> 1] >> (8 * (l & 1))) & 0xFF |
                                ((qhb << (8 - 2 * l)) & 0x300);
                const uint8_t s = static_cast<uint8_t>(sgnw[l >> 1] >> (8 * (l & 1)));
                const float dl = (l < 2) ? db0 : db1;
                const uint64_t grow = *reinterpret_cast<const uint64_t*>(k_iq2s_grid[idx]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vals[l * 8 + j] =
                        dl * static_cast<float>(static_cast<int8_t>((grow >> (8 * j)) & 0xFFu)) *
                        (((s >> j) & 1u) != 0u ? -1.0f : 1.0f);
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq3_xxs) {
            const int sb = chunk32 >> 3;
            const int c = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ3_XXS);
            const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk));
            const uint32_t aux =
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk + 66 + c * 4)) |
                (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk + 68 + c * 4)) << 16);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint16_t* gw = reinterpret_cast<const uint16_t*>(blk + 2 + c * 8);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint8_t s = k_iq2xs_ksigns[(aux >> (7 * l)) & 127u];
                const int g1 = static_cast<int>(gw[l] & 0xFFu);
                const int g2 = static_cast<int>(gw[l] >> 8);
                const uint32_t r1 = *reinterpret_cast<const uint32_t*>(k_iq3xxs_grid[g1]);
                const uint32_t r2 = *reinterpret_cast<const uint32_t*>(k_iq3xxs_grid[g2]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    vals[l * 8 + j] =
                        db * static_cast<float>(static_cast<int8_t>((r1 >> (8 * j)) & 0xFFu)) *
                        (((s >> j) & 1u) != 0u ? -1.0f : 1.0f);
                    vals[l * 8 + j + 4] =
                        db * static_cast<float>(static_cast<int8_t>((r2 >> (8 * j)) & 0xFFu)) *
                        (((s >> (j + 4)) & 1u) != 0u ? -1.0f : 1.0f);
                }
            }
        } else if constexpr (k_fmt == ExpertFormat::iq1_m) {
            const int sb = chunk32 >> 3;
            const int c = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ1_M);
            const uint16_t sc0 = *reinterpret_cast<const uint16_t*>(blk + 48);
            const uint16_t sc1 = *reinterpret_cast<const uint16_t*>(blk + 50);
            const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(blk + 52);
            const uint16_t sc3 = *reinterpret_cast<const uint16_t*>(blk + 54);
            const uint16_t scale_bits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                              ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = quant_f16_to_f32(scale_bits);
            const uint16_t scw = (c < 2) ? sc0 : ((c < 4) ? sc1 : ((c < 6) ? sc2 : sc3));
            const int sh = 6 * (c & 1);
            const float dl1 = d * (2.0f * static_cast<float>((scw >> sh) & 7u) + 1.0f);
            const float dl2 = d * (2.0f * static_cast<float>((scw >> (sh + 3)) & 7u) + 1.0f);
            const uint16_t* qsw = reinterpret_cast<const uint16_t*>(blk + c * 4);
            const uint16_t qhw = *reinterpret_cast<const uint16_t*>(blk + 32 + c * 2);
            const uint8_t qh0 = static_cast<uint8_t>(qhw);
            const uint8_t qh1 = static_cast<uint8_t>(qhw >> 8);
            const int idx0 = static_cast<int>(qsw[0] & 0xFFu) | ((qh0 << 8) & 0x700);
            const int idx1 = static_cast<int>(qsw[0] >> 8) | ((qh0 << 4) & 0x700);
            const int idx2 = static_cast<int>(qsw[1] & 0xFFu) | ((qh1 << 8) & 0x700);
            const int idx3 = static_cast<int>(qsw[1] >> 8) | ((qh1 << 4) & 0x700);
            const float delta0 = (qh0 & 0x08u) != 0u ? -0.125f : 0.125f;
            const float delta1 = (qh0 & 0x80u) != 0u ? -0.125f : 0.125f;
            const float delta2 = (qh1 & 0x08u) != 0u ? -0.125f : 0.125f;
            const float delta3 = (qh1 & 0x80u) != 0u ? -0.125f : 0.125f;
            const uint64_t gr0 = *reinterpret_cast<const uint64_t*>(k_iq1s_grid[idx0]);
            const uint64_t gr1 = *reinterpret_cast<const uint64_t*>(k_iq1s_grid[idx1]);
            const uint64_t gr2 = *reinterpret_cast<const uint64_t*>(k_iq1s_grid[idx2]);
            const uint64_t gr3 = *reinterpret_cast<const uint64_t*>(k_iq1s_grid[idx3]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vals[j] =
                    dl1 * (static_cast<float>(static_cast<int8_t>((gr0 >> (8 * j)) & 0xFFu)) + delta0);
                vals[8 + j] =
                    dl1 * (static_cast<float>(static_cast<int8_t>((gr1 >> (8 * j)) & 0xFFu)) + delta1);
                vals[16 + j] =
                    dl2 * (static_cast<float>(static_cast<int8_t>((gr2 >> (8 * j)) & 0xFFu)) + delta2);
                vals[24 + j] =
                    dl2 * (static_cast<float>(static_cast<int8_t>((gr3 >> (8 * j)) & 0xFFu)) + delta3);
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(vals[2 * i], vals[2 * i + 1]);
        }
    }
}

template <bool k_loop, class Fn>
__device__ __forceinline__ void for_each_unique_slot(const int32_t* __restrict__ idx, int nslots,
                                                     int lo, int hi, Fn&& fn) {
    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
        }
    }
}

template <int kI = k_i>
__device__ __forceinline__ const uint16_t* xrow_for_mask(
    const uint16_t* act, uint64_t mask, int g, int m) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    return kmask != 0u
               ? (act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI)
               : nullptr;
}

template <bool k_dep = false, int kI = k_i>
__device__ __forceinline__ void load_act_chunk_or_zero(const uint16_t* act, uint64_t mask, int g,
                                                       int m, int c, uint32_t (&x)[16]) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    if (kmask != 0u) {
        load_x_chunk<k_dep>(
            act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

__device__ __forceinline__ float dot_bf16x2_16(const uint32_t (&a)[16],
                                               const uint32_t (&b)[16]) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc = fmaf(bf16_lo_to_f32(a[i]), bf16_lo_to_f32(b[i]), acc);
        acc = fmaf(bf16_hi_to_f32(a[i]), bf16_hi_to_f32(b[i]), acc);
    }
    return acc;
}

template <int k_fmt>
struct FastWeights {
    FastChunk<k_fmt> r0;
    FastChunk<k_fmt> r1;
    float factor;
};

template <int k_fmt>
__device__ __forceinline__ void mma_fast_weights(const FastWeights<k_fmt>& fw,
                                                 const uint16_t* xrow, int c, float (&d)[4]) {
    uint32_t x[16];
    load_x_chunk_or_zero(xrow, c, x);
    mma_fast_chunks<k_fmt>(fw.r0, fw.r1, fw.factor, x, d);
}

__device__ __forceinline__ void unpack_e2m1x8_f32(uint32_t w, float (&wf)[8]) {
#if SEPPIA_HAS_BLACKWELL_CVT
    uint32_t h[4];
    f16x2_from_e2m1x4(w, h);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[b]));
        wf[2 * b + 0] = f.x;
        wf[2 * b + 1] = f.y;
    }
#else
    constexpr uint32_t k_lo0 = 0xC0800000u;
    constexpr uint32_t k_lo1 = 0xC0804000u;
    constexpr uint32_t k_hi0 = 0x3F3F3F00u;
    constexpr uint32_t k_hi1 = 0x40404040u;
    const uint32_t sel = w & 0x77777777u;
    const uint32_t sgn = (w >> 3) & 0x11111111u;
    const uint32_t lo03 = prmt(k_lo0, k_lo1, sel);
    const uint32_t lo47 = prmt(k_lo0, k_lo1, sel >> 16);
    const uint32_t hi03 = prmt(k_hi0, k_hi1, sel) | prmt(0x00008000u, 0u, sgn);
    const uint32_t hi47 = prmt(k_hi0, k_hi1, sel >> 16) | prmt(0x00008000u, 0u, sgn >> 16);
    const uint32_t o0 = prmt(lo03, hi03, 0x5140u);
    const uint32_t o1 = prmt(lo03, hi03, 0x7362u);
    const uint32_t o2 = prmt(lo47, hi47, 0x5140u);
    const uint32_t o3 = prmt(lo47, hi47, 0x7362u);
    wf[0] = __uint_as_float(o0 << 16);
    wf[1] = __uint_as_float(o0 & 0xFFFF0000u);
    wf[2] = __uint_as_float(o1 << 16);
    wf[3] = __uint_as_float(o1 & 0xFFFF0000u);
    wf[4] = __uint_as_float(o2 << 16);
    wf[5] = __uint_as_float(o2 & 0xFFFF0000u);
    wf[6] = __uint_as_float(o3 << 16);
    wf[7] = __uint_as_float(o3 & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ float dot_f32x8_bf16u4(const float (&wf)[8], uint4 xv, float acc) {
    acc = fmaf(wf[0], __uint_as_float(xv.x << 16), acc);
    acc = fmaf(wf[1], __uint_as_float(xv.x & 0xFFFF0000u), acc);
    acc = fmaf(wf[2], __uint_as_float(xv.y << 16), acc);
    acc = fmaf(wf[3], __uint_as_float(xv.y & 0xFFFF0000u), acc);
    acc = fmaf(wf[4], __uint_as_float(xv.z << 16), acc);
    acc = fmaf(wf[5], __uint_as_float(xv.z & 0xFFFF0000u), acc);
    acc = fmaf(wf[6], __uint_as_float(xv.w << 16), acc);
    acc = fmaf(wf[7], __uint_as_float(xv.w & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float dot_e2m1x8_bf16u4(uint32_t w, uint4 xv, float acc) {
    float wf[8];
    unpack_e2m1x8_f32(w, wf);
    return dot_f32x8_bf16u4(wf, xv, acc);
}

__device__ __forceinline__ float dot_nvfp4_chunk_const(uint4 q, uint16_t s16,
                                                       const uint16_t* xptr) {
    const float2 sf = fp8x::e4m3x2_to_f32x2(s16);
    float acc0 = dot_e2m1x8_bf16u4(q.x, load_ro_u4(xptr + 0), 0.0f);
    acc0 = dot_e2m1x8_bf16u4(q.y, load_ro_u4(xptr + 8), acc0);
    float acc1 = dot_e2m1x8_bf16u4(q.z, load_ro_u4(xptr + 16), 0.0f);
    acc1 = dot_e2m1x8_bf16u4(q.w, load_ro_u4(xptr + 24), acc1);
    return fmaf(sf.x, acc0, sf.y * acc1);
}

__device__ __forceinline__ void unpack_e4m3x8_f32(uint2 q, float (&wf)[8]) {
    const uint32_t words[2] = {q.x, q.y};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
        const float2 f0 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
        const float2 f1 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
        wf[4 * w + 0] = f0.x;
        wf[4 * w + 1] = f0.y;
        wf[4 * w + 2] = f1.x;
        wf[4 * w + 3] = f1.y;
#else
        const uint32_t b0 = fp8x::e4m3x2_to_bf16x2(words[w] & 0xFFFFu);
        const uint32_t b1 = fp8x::e4m3x2_to_bf16x2(words[w] >> 16);
        wf[4 * w + 0] = __uint_as_float(b0 << 16);
        wf[4 * w + 1] = __uint_as_float(b0 & 0xFFFF0000u);
        wf[4 * w + 2] = __uint_as_float(b1 << 16);
        wf[4 * w + 3] = __uint_as_float(b1 & 0xFFFF0000u);
#endif
    }
}

template <int k_words, l2::Evict E>
__device__ __forceinline__ void load_stream_u32_16(uint32_t* dst, const void* src, int hl,
                                                   uint64_t pol) {
    const auto* s = static_cast<const uint32_t*>(src);
#pragma unroll
    for (int base = 0; base + 16 <= k_words; base += 16) {
        dst[base + hl] = l2::ld_stream_u32<E>(s + base + hl, pol);
    }
    constexpr int k_rem = k_words % 16;
    if constexpr (k_rem > 0) {
        if (hl < k_rem) {
            dst[(k_words - k_rem) + hl] = l2::ld_stream_u32<E>(s + (k_words - k_rem) + hl, pol);
        }
    }
}

__device__ __forceinline__ float dot_mxfp8_u4_bf16(uint4 q, uint8_t s8, const uint16_t* xptr) {
    float wf[8];
    unpack_e4m3x8_f32(make_uint2(q.x, q.y), wf);
    float acc = dot_f32x8_bf16u4(wf, load_ro_u4(xptr), 0.0f);
    unpack_e4m3x8_f32(make_uint2(q.z, q.w), wf);
    acc = dot_f32x8_bf16u4(wf, load_ro_u4(xptr + 8), acc);
    return acc * e8m0_to_f32(s8);
}

__device__ __forceinline__ float2 dot_mxfp8_u4_bf16_2(uint4 q, uint8_t s8, const uint16_t* xptr0,
                                                      const uint16_t* xptr1) {
    float wf[8];
    unpack_e4m3x8_f32(make_uint2(q.x, q.y), wf);
    float a = dot_f32x8_bf16u4(wf, load_ro_u4(xptr0), 0.0f);
    float b = dot_f32x8_bf16u4(wf, load_ro_u4(xptr1), 0.0f);
    unpack_e4m3x8_f32(make_uint2(q.z, q.w), wf);
    a = dot_f32x8_bf16u4(wf, load_ro_u4(xptr0 + 8), a);
    b = dot_f32x8_bf16u4(wf, load_ro_u4(xptr1 + 8), b);
    const float sc = e8m0_to_f32(s8);
    return make_float2(a * sc, b * sc);
}

using l2::dispatch_evict;

template <class Fn>
inline void dispatch_tile_spec(const Shape& shape, const char* err, Fn&& fn) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            fn(MoeDims<2304, 1152, 128>{});
            return;
        case TileSpec::h2048_i512_e256:
            fn(MoeDims<2048, 512, 256>{});
            return;
        case TileSpec::generic:
            SEPPIA_CHECK(false, err);
            return;
    }
}

template <class Fn>
inline void dispatch_expert_format(ExpertFormat fmt, Fn&& fn) {
    switch (fmt) {
        case ExpertFormat::nvfp4:  fn(std::integral_constant<ExpertFormat, ExpertFormat::nvfp4>{}); return;
        case ExpertFormat::mxfp8:  fn(std::integral_constant<ExpertFormat, ExpertFormat::mxfp8>{}); return;
        case ExpertFormat::bf16:   fn(std::integral_constant<ExpertFormat, ExpertFormat::bf16>{}); return;
        case ExpertFormat::fp8:    fn(std::integral_constant<ExpertFormat, ExpertFormat::fp8>{}); return;
        case ExpertFormat::int8:   fn(std::integral_constant<ExpertFormat, ExpertFormat::int8>{}); return;
        case ExpertFormat::q4_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_0>{}); return;
        case ExpertFormat::q5_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q5_0>{}); return;
        case ExpertFormat::q8_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q8_0>{}); return;
        case ExpertFormat::q4_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{}); return;
        case ExpertFormat::q5_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q5_k>{}); return;
        case ExpertFormat::q6_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q6_k>{}); return;
        case ExpertFormat::iq4_nl: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_nl>{}); return;
        case ExpertFormat::iq4_xs: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_xs>{}); return;
        case ExpertFormat::iq3_s:  fn(std::integral_constant<ExpertFormat, ExpertFormat::iq3_s>{}); return;
        case ExpertFormat::iq2_xxs: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_xxs>{}); return;
        case ExpertFormat::iq2_xs:  fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_xs>{}); return;
        case ExpertFormat::iq2_s:   fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_s>{}); return;
        case ExpertFormat::iq3_xxs: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq3_xxs>{}); return;
        case ExpertFormat::iq1_m:   fn(std::integral_constant<ExpertFormat, ExpertFormat::iq1_m>{}); return;
        case ExpertFormat::mxfp4:  fn(std::integral_constant<ExpertFormat, ExpertFormat::mxfp4>{}); return;
        case ExpertFormat::exl3:   break;
    }
    SEPPIA_UNREACHABLE();
}

template <bool kNeed, int kRows, int kBlocks>
struct Q8SumBuf {
    int16_t v[kRows][kBlocks];
};

template <int kRows, int kBlocks>
struct Q8SumBuf<false, kRows, kBlocks> {
    int16_t v[1][1];
};

template <int kThreads, int kMaxRows, int kCols, bool kNeedSum>
__device__ __forceinline__ void quantize_q8_1_coop(
    const uint16_t* __restrict__ src, int rows, int32_t (&q_qs)[kMaxRows][kCols / 32][8],
    float (&q_d)[kMaxRows][kCols / 32], Q8SumBuf<kNeedSum, kMaxRows, kCols / 32>& q_sum) {
    constexpr int k_blocks = kCols / 32;
    constexpr int k_groups = kThreads >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    const int total = rows * k_blocks;
    for (int bi = grp; bi < total; bi += k_groups) {
        const int r = bi / k_blocks;
        const int b = bi - r * k_blocks;
        const uint4 v = load_ro_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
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
        q_qs[r][b][2 * t + 0] = q0;
        q_qs[r][b][2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) q_sum.v[r][b] = static_cast<int16_t>(sq);
        }
        if (t == 0) q_d[r][b] = d;
    }
}

template <ExpertFormat k_fmt>
struct Sb256Lane;

template <>
struct Sb256Lane<ExpertFormat::iq4_xs> {
    int32_t w0[8];
    int32_t w1[8];
    float dl0;
    float dl1;
};

template <>
struct Sb256Lane<ExpertFormat::q4_k> {
    uint4 ql0;
    uint4 ql1;
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Lane<ExpertFormat::q5_k> {
    int32_t w0[8];
    int32_t w1[8];
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Lane<ExpertFormat::q6_k> {
    int32_t w0[8];
    int32_t w1[8];
    float d0_lo;
    float d0_hi;
    float d1_lo;
    float d1_hi;
};

template <ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Lane<k_fmt> load_sb256_lane(const uint8_t* row_ptr, int sb, int g,
                                                            int sb_base_lane, uint64_t pol) {
    Sb256Lane<k_fmt> out{};
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        uint32_t hdr0 = 0u;
        uint32_t hdr1 = 0u;
        if (g == 0) {
            hdr0 = l2::ld_u32_hinted<E>(blk, pol);
            hdr1 = l2::ld_u32_hinted<E>(blk + 4, pol);
        }
        hdr0 = __shfl_sync(0xFFFFFFFFu, hdr0, sb_base_lane);
        hdr1 = __shfl_sync(0xFFFFFFFFu, hdr1, sb_base_lane);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hdr0 & 0xFFFFu));
        const uint32_t sh = hdr0 >> 16;
        const uint32_t sl_b = (hdr1 >> (8 * g)) & 0xFFu;
        const int ls0 = static_cast<int>((sl_b & 0x0Fu) | (((sh >> (4 * g)) & 3u) << 4));
        const int ls1 = static_cast<int>((sl_b >> 4) | (((sh >> (4 * g + 2)) & 3u) << 4));
        out.dl0 = d * static_cast<float>(ls0 - 32);
        out.dl1 = d * static_cast<float>(ls1 - 32);

        const uint8_t* qp = blk + 8 + 32 * g;
        const uint2 a0 = l2::ld_stream_u2<E>(qp + 0, pol);
        const uint2 a1 = l2::ld_stream_u2<E>(qp + 8, pol);
        const uint2 b0 = l2::ld_stream_u2<E>(qp + 16, pol);
        const uint2 b1 = l2::ld_stream_u2<E>(qp + 24, pol);
        const uint32_t qa[4] = {a0.x, a0.y, a1.x, a1.y};
        const uint32_t qb[4] = {b0.x, b0.y, b1.x, b1.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out.w0[j] = iq4nl_decode4_nibbles(qa[j] & 0x0F0F0F0Fu);
            out.w0[j + 4] = iq4nl_decode4_nibbles((qa[j] >> 4) & 0x0F0F0F0Fu);
            out.w1[j] = iq4nl_decode4_nibbles(qb[j] & 0x0F0F0F0Fu);
            out.w1[j + 4] = iq4nl_decode4_nibbles((qb[j] >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ4_K);
        uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
        if (g == 0) hdr = l2::ld_stream_256b<E>(blk, pol);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, sb_base_lane);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, sb_base_lane);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, sb_base_lane);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, sb_base_lane);
        decode_kquant_dm_scales(hdr, g, out.d0, out.d1, out.mn0, out.mn1);
        out.ql0 = l2::ld_stream_256b<E>(blk + 16 + 32 * g, pol);
        out.ql1 = l2::ld_stream_256b<E>(blk + 32 + 32 * g, pol);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ5_K);
        uint4 aux = make_uint4(0u, 0u, 0u, 0u);
        if (g < 3) aux = l2::ld_stream_256b<E>(blk + 16 * g, pol);
        const uint4 hdr = make_uint4(__shfl_sync(0xFFFFFFFFu, aux.x, sb_base_lane),
                                     __shfl_sync(0xFFFFFFFFu, aux.y, sb_base_lane),
                                     __shfl_sync(0xFFFFFFFFu, aux.z, sb_base_lane),
                                     __shfl_sync(0xFFFFFFFFu, aux.w, sb_base_lane));
        const uint4 qh0 = make_uint4(__shfl_sync(0xFFFFFFFFu, aux.x, sb_base_lane + 1),
                                     __shfl_sync(0xFFFFFFFFu, aux.y, sb_base_lane + 1),
                                     __shfl_sync(0xFFFFFFFFu, aux.z, sb_base_lane + 1),
                                     __shfl_sync(0xFFFFFFFFu, aux.w, sb_base_lane + 1));
        const uint4 qh1 = make_uint4(__shfl_sync(0xFFFFFFFFu, aux.x, sb_base_lane + 2),
                                     __shfl_sync(0xFFFFFFFFu, aux.y, sb_base_lane + 2),
                                     __shfl_sync(0xFFFFFFFFu, aux.z, sb_base_lane + 2),
                                     __shfl_sync(0xFFFFFFFFu, aux.w, sb_base_lane + 2));
        decode_kquant_dm_scales(hdr, g, out.d0, out.d1, out.mn0, out.mn1);
        const uint4 ql0 = l2::ld_stream_256b<E>(blk + 48 + 32 * g, pol);
        const uint4 ql1 = l2::ld_stream_256b<E>(blk + 64 + 32 * g, pol);
        const uint32_t qv[8] = {ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w};
        const uint32_t hv[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out.w0[j] = static_cast<int32_t>((qv[j] & 0x0F0F0F0Fu) | q5k_hi_bit(hv[j], 2 * g));
            out.w1[j] =
                static_cast<int32_t>(((qv[j] >> 4) & 0x0F0F0F0Fu) | q5k_hi_bit(hv[j], 2 * g + 1));
        }
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        // BlockQ6_K is 210B (2 mod 4); odd blocks step back 2B and stitch via prmt.
        const bool odd = (sb & 1) != 0;
        const auto* p32 = reinterpret_cast<const uint32_t*>(odd ? (blk - 2) : blk);
        const int half = g >> 1;
        const int hi_nib = g & 1;
        const int ql_base = half * 16;
        const int qh_base = 32 + half * 8;
        auto read_u32 = [&](int idx) -> uint32_t {
            const uint32_t a = l2::ld_stream_u32<E>(p32 + idx, pol);
            if (!odd) return a;
            const uint32_t b = l2::ld_stream_u32<E>(p32 + idx + 1, pol);
            return prmt(a, b, 0x5432u);
        };
        const uint32_t sc_w = read_u32(48 + g);
        const uint32_t d_raw =
            (g == 0) ? (odd ? l2::ld_stream_u32<E>(p32 + 52, pol)
                            : static_cast<uint32_t>(l2::ld_stream_u16<E>(blk + 208, pol)))
                     : 0u;
        const uint32_t d_w = __shfl_sync(0xFFFFFFFFu, d_raw, sb_base_lane);
        const float d =
            quant_f16_to_f32(static_cast<uint16_t>(odd ? (d_w >> 16) : (d_w & 0xFFFFu)));
        out.d0_lo = d * static_cast<float>(static_cast<int8_t>(sc_w & 0xFFu));
        out.d0_hi = d * static_cast<float>(static_cast<int8_t>((sc_w >> 8) & 0xFFu));
        out.d1_lo = d * static_cast<float>(static_cast<int8_t>((sc_w >> 16) & 0xFFu));
        out.d1_hi = d * static_cast<float>(static_cast<int8_t>((sc_w >> 24) & 0xFFu));
        const int q_idx0 = 2 * hi_nib;
        const int q_idx1 = q_idx0 + 1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t qla = read_u32(ql_base + j);
            const uint32_t qlb = read_u32(ql_base + 8 + j);
            const uint32_t qh = read_u32(qh_base + j);
            const uint32_t lo0 = hi_nib ? ((qla >> 4) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu);
            const uint32_t lo1 = hi_nib ? ((qlb >> 4) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
            out.w0[j] = static_cast<int32_t>(q6_sub32_u32(lo0 | q6k_hi2_bits(qh, q_idx0)));
            out.w1[j] = static_cast<int32_t>(q6_sub32_u32(lo1 | q6k_hi2_bits(qh, q_idx1)));
        }
    }
    return out;
}

template <ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_q8(const Sb256Lane<k_fmt>& w, int b0, int b1,
                                              const int32_t (&x_qs)[kBlocks][8],
                                              const float (&x_d)[kBlocks],
                                              const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    int s0 = 0;
    int s1 = 0;
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        (void)x_sum;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0 = __dp4a(w.w0[j], x_qs[b0][j], s0);
            s1 = __dp4a(w.w1[j], x_qs[b1][j], s1);
        }
        return fmaf(w.dl0 * x_d[b0], static_cast<float>(s0),
                    (w.dl1 * x_d[b1]) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const uint32_t qv[8] = {w.ql0.x, w.ql0.y, w.ql0.z, w.ql0.w,
                                w.ql1.x, w.ql1.y, w.ql1.z, w.ql1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), x_qs[b0][j], s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu), x_qs[b1][j], s1);
        }
        const float t0 =
            x_d[b0] * fmaf(w.d0, static_cast<float>(s0), -w.mn0 * static_cast<float>(x_sum[b0]));
        const float t1 =
            x_d[b1] * fmaf(w.d1, static_cast<float>(s1), -w.mn1 * static_cast<float>(x_sum[b1]));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0 = __dp4a(w.w0[j], x_qs[b0][j], s0);
            s1 = __dp4a(w.w1[j], x_qs[b1][j], s1);
        }
        const float t0 =
            x_d[b0] * fmaf(w.d0, static_cast<float>(s0), -w.mn0 * static_cast<float>(x_sum[b0]));
        const float t1 =
            x_d[b1] * fmaf(w.d1, static_cast<float>(s1), -w.mn1 * static_cast<float>(x_sum[b1]));
        return t0 + t1;
    } else {
        (void)x_sum;
        int s0_hi = 0;
        int s1_hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(w.w0[j], x_qs[b0][j], s0);
            s0_hi = __dp4a(w.w0[j + 4], x_qs[b0][j + 4], s0_hi);
            s1 = __dp4a(w.w1[j], x_qs[b1][j], s1);
            s1_hi = __dp4a(w.w1[j + 4], x_qs[b1][j + 4], s1_hi);
        }
        const float t0 = x_d[b0] * fmaf(w.d0_lo, static_cast<float>(s0),
                                        w.d0_hi * static_cast<float>(s0_hi));
        const float t1 = x_d[b1] * fmaf(w.d1_lo, static_cast<float>(s1),
                                        w.d1_hi * static_cast<float>(s1_hi));
        return t0 + t1;
    }
}

template <ExpertFormat k_fmt>
struct Sb256Raw4L;

template <>
struct Sb256Raw4L<ExpertFormat::iq4_xs> {
    uint2 hdr;
    uint2 q[4];
};

template <>
struct Sb256Raw4L<ExpertFormat::q4_k> {
    uint4 hdr;
    uint2 q[4];
};

template <>
struct Sb256Raw4L<ExpertFormat::q5_k> {
    uint4 hdr;
    uint2 qh;
    uint2 q[4];
};

template <>
struct Sb256Raw4L<ExpertFormat::q6_k> {
    uint32_t w[13];
    uint32_t tail;
};

template <ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Raw4L<k_fmt> load_sb256_raw_4l(const uint8_t* row_ptr, int sb,
                                                               int g, uint64_t pol) {
    Sb256Raw4L<k_fmt> raw{};
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        if (g == 0) raw.hdr = l2::ld_stream_u2<E>(blk, pol);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw.q[s] = l2::ld_stream_u2<E>(blk + 8 + 32 * s + 8 * g, pol);
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ4_K);
        if (g == 0) raw.hdr = l2::ld_stream_256b<E>(blk, pol);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw.q[s] = l2::ld_stream_u2<E>(blk + 16 + 32 * s + 8 * g, pol);
        }
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ5_K);
        if (g == 0) raw.hdr = l2::ld_stream_256b<E>(blk, pol);
        raw.qh = l2::ld_stream_u2<E>(blk + 16 + 8 * g, pol);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw.q[s] = l2::ld_stream_u2<E>(blk + 48 + 32 * s + 8 * g, pol);
        }
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        const bool odd = (sb & 1) != 0;
        const auto* p32 = reinterpret_cast<const uint32_t*>(odd ? (blk - 2) : blk);
#pragma unroll
        for (int j = 0; j < 13; ++j) {
            raw.w[j] = l2::ld_stream_u32<E>(p32 + j * 4 + g, pol);
        }
        if (g == 0) {
            raw.tail = odd ? l2::ld_stream_u32<E>(p32 + 52, pol)
                           : static_cast<uint32_t>(l2::ld_stream_u16<E>(blk + 208, pol));
        }
    }
    return raw;
}

template <ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_4l_smem(
    const Sb256Raw4L<k_fmt>& raw, int sb, int g, int sb_base,
    const int32_t (&x_qs)[kBlocks][8], const float (&x_d)[kBlocks],
    const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        (void)x_sum;
        const uint32_t hx = __shfl_sync(0xFFFFFFFFu, raw.hdr.x, sb_base);
        const uint32_t hy = __shfl_sync(0xFFFFFFFFu, raw.hdr.y, sb_base);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hx & 0xFFFFu));
        const uint32_t sh = hx >> 16;
        const int h = (g & 1) * 2;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ib = 2 * s + (g >> 1);
            const int b = sb * 8 + ib;
            const int ls = static_cast<int>(((hy >> (4 * ib)) & 0x0Fu) |
                                            (((sh >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint2 qv = raw.q[s];
            int dp = __dp4a(iq4nl_decode4_nibbles(qv.x & 0x0F0F0F0Fu), x_qs[b][h + 0], 0);
            dp = __dp4a(iq4nl_decode4_nibbles(qv.y & 0x0F0F0F0Fu), x_qs[b][h + 1], dp);
            dp = __dp4a(iq4nl_decode4_nibbles((qv.x >> 4) & 0x0F0F0F0Fu), x_qs[b][h + 4], dp);
            dp = __dp4a(iq4nl_decode4_nibbles((qv.y >> 4) & 0x0F0F0F0Fu), x_qs[b][h + 5], dp);
            acc = fmaf(dl * x_d[b], static_cast<float>(dp), acc);
        }
        return acc;
    } else if constexpr (k_fmt == ExpertFormat::q4_k ||
                         k_fmt == ExpertFormat::q5_k) {
        uint4 hdr = raw.hdr;
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, sb_base);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, sb_base);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, sb_base);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, sb_base);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t sc0 = 0u, sc1 = 0u, m0 = 0u, m1 = 0u;
            if (s < 2) {
                const int sh = 16 * s;
                sc0 = (hdr.y >> sh) & 63u;
                sc1 = (hdr.y >> (sh + 8)) & 63u;
                m0 = (hdr.z >> sh) & 63u;
                m1 = (hdr.z >> (sh + 8)) & 63u;
            } else {
                const int sh = 16 * (s - 2);
                sc0 = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
                sc1 = ((hdr.w >> (sh + 8)) & 0x0Fu) | (((hdr.y >> (sh + 14)) & 3u) << 4);
                m0 = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
                m1 = ((hdr.w >> (sh + 12)) & 0x0Fu) | (((hdr.z >> (sh + 14)) & 3u) << 4);
            }
            const int b0 = sb * 8 + 2 * s;
            const int b1 = b0 + 1;
            const uint2 qv = raw.q[s];
            uint32_t w0_x = qv.x & 0x0F0F0F0Fu;
            uint32_t w0_y = qv.y & 0x0F0F0F0Fu;
            uint32_t w1_x = (qv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t w1_y = (qv.y >> 4) & 0x0F0F0F0Fu;
            if constexpr (k_fmt == ExpertFormat::q5_k) {
                w0_x |= q5k_hi_bit(raw.qh.x, 2 * s);
                w0_y |= q5k_hi_bit(raw.qh.y, 2 * s);
                w1_x |= q5k_hi_bit(raw.qh.x, 2 * s + 1);
                w1_y |= q5k_hi_bit(raw.qh.y, 2 * s + 1);
            }
            int s0 = __dp4a(static_cast<int32_t>(w0_x), x_qs[b0][2 * g + 0], 0);
            s0 = __dp4a(static_cast<int32_t>(w0_y), x_qs[b0][2 * g + 1], s0);
            int s1 = __dp4a(static_cast<int32_t>(w1_x), x_qs[b1][2 * g + 0], 0);
            s1 = __dp4a(static_cast<int32_t>(w1_y), x_qs[b1][2 * g + 1], s1);
            const float d0 = dm.x * static_cast<float>(sc0);
            const float d1 = dm.x * static_cast<float>(sc1);
            const float mn0 = dm.y * static_cast<float>(m0);
            const float mn1 = dm.y * static_cast<float>(m1);
            const float t0 = x_d[b0] * (g == 0 ? fmaf(d0, static_cast<float>(s0),
                                                      -mn0 * static_cast<float>(x_sum[b0]))
                                               : (d0 * static_cast<float>(s0)));
            const float t1 = x_d[b1] * (g == 0 ? fmaf(d1, static_cast<float>(s1),
                                                      -mn1 * static_cast<float>(x_sum[b1]))
                                               : (d1 * static_cast<float>(s1)));
            acc += t0 + t1;
        }
        return acc;
    } else {
        (void)x_sum;
        const bool odd = (sb & 1) != 0;
        const uint32_t tail0 = __shfl_sync(0xFFFFFFFFu, raw.tail, sb_base);
        const float d =
            quant_f16_to_f32(static_cast<uint16_t>(odd ? (tail0 >> 16) : (tail0 & 0xFFFFu)));
        uint32_t aw[13];
#pragma unroll
        for (int j = 0; j < 13; ++j) {
            const uint32_t next_in_j = __shfl_down_sync(0xFFFFFFFFu, raw.w[j], 1);
            const uint32_t next_j0 =
                (j < 12) ? __shfl_sync(0xFFFFFFFFu, raw.w[j + 1], sb_base) : tail0;
            aw[j] = odd ? prmt(raw.w[j], (g == 3) ? next_j0 : next_in_j, 0x5432u) : raw.w[j];
        }
        uint32_t sc_w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) sc_w[k] = __shfl_sync(0xFFFFFFFFu, aw[12], sb_base + k);
        float acc = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t qh_lo = aw[8 + 2 * half];
            const uint32_t qh_hi = aw[9 + 2 * half];
            const uint32_t ql_a0 = aw[4 * half + 0];
            const uint32_t ql_a1 = aw[4 * half + 1];
            const uint32_t ql_b0 = aw[4 * half + 2];
            const uint32_t ql_b1 = aw[4 * half + 3];
#pragma unroll
            for (int q_idx = 0; q_idx < 4; ++q_idx) {
                const int sub = 4 * half + q_idx;
                const int b = sb * 8 + sub;
                const uint32_t ql0 = (q_idx & 1) ? ql_b0 : ql_a0;
                const uint32_t ql1 = (q_idx & 1) ? ql_b1 : ql_a1;
                const uint32_t lo0 = (q_idx >= 2) ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu);
                const uint32_t lo1 = (q_idx >= 2) ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu);
                const int32_t w_lo =
                    static_cast<int32_t>(q6_sub32_u32(lo0 | q6k_hi2_bits(qh_lo, q_idx)));
                const int32_t w_hi =
                    static_cast<int32_t>(q6_sub32_u32(lo1 | q6k_hi2_bits(qh_hi, q_idx)));
                const int dp0 = __dp4a(w_lo, x_qs[b][g], 0);
                const int dp1 = __dp4a(w_hi, x_qs[b][g + 4], 0);
                const uint32_t sw = sc_w[sub >> 1];
                const int sh = (sub & 1) * 16;
                const int sc0 = static_cast<int>(static_cast<int8_t>((sw >> sh) & 0xFFu));
                const int sc1 = static_cast<int>(static_cast<int8_t>((sw >> (sh + 8)) & 0xFFu));
                acc = fmaf(d * x_d[b], static_cast<float>(sc0 * dp0 + sc1 * dp1), acc);
            }
        }
        return acc;
    }
}

struct alignas(16) Q8Block {
    int32_t qs[8];
    float d;
    int32_t sum;
    int32_t pad[2];
};
static_assert(sizeof(Q8Block) == 48 && alignof(Q8Block) == 16);

template <int kCols, bool kNeedSum>
__global__ void __launch_bounds__(64, 8)
quantize_q8_1_global_kernel(const uint16_t* __restrict__ src, int rows, Q8Block* __restrict__ dst) {
    constexpr int k_blocks = kCols / 32;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    pdl_wait();
    for (int b = grp; b < k_blocks; b += 16) {
        const uint4 v = load_ro_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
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
        Q8Block* blk = dst + static_cast<std::size_t>(r) * k_blocks + b;
        blk->qs[2 * t + 0] = q0;
        blk->qs[2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) blk->sum = sq;
        }
        if (t == 0) blk->d = d;
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt>
struct Sb256Raw8L;

template <>
struct Sb256Raw8L<ExpertFormat::q4_k> {
    uint4 hdr;
    uint4 ql;
};

template <>
struct Sb256Raw8L<ExpertFormat::iq4_xs> {
    uint2 hdr;
    uint2 q0;
    uint2 q1;
};

template <>
struct Sb256Raw8L<ExpertFormat::q5_k> {
    uint4 hdr_qh;
    uint4 ql;
};

template <>
struct Sb256Raw8L<ExpertFormat::q6_k> {
    uint32_t ql[4];
    uint32_t qh[2];
    uint32_t sc_d;
};

template <ExpertFormat k_fmt>
struct Sb256Dec8L;

template <>
struct Sb256Dec8L<ExpertFormat::q4_k> {
    uint4 ql;
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Dec8L<ExpertFormat::iq4_xs> {
    int32_t w0[4];
    int32_t w1[4];
    float dl0;
    float dl1;
};

template <>
struct Sb256Dec8L<ExpertFormat::q5_k> {
    int32_t w0[4];
    int32_t w1[4];
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Dec8L<ExpertFormat::q6_k> {
    int32_t w[8];
    uint32_t sc0;
    uint32_t sc1;
    float d;
};

template <ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Raw8L<k_fmt> load_sb256_raw_8l(const uint8_t* row_ptr, int sb,
                                                               int l8, uint64_t pol) {
    Sb256Raw8L<k_fmt> raw{};
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int l16 = (sb << 3) | l8;
        raw.ql = l2::ld_stream_256b<E>(row_ptr + 16 * l16, pol);
        if (l16 < 2) raw.hdr = l2::ld_stream_256b<E>(row_ptr + 256 + 16 * l16, pol);
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        if (l8 == 0) raw.hdr = l2::ld_stream_u2<E>(blk, pol);
        raw.q0 = l2::ld_stream_u2<E>(blk + 8 + 8 * l8, pol);
        raw.q1 = l2::ld_stream_u2<E>(blk + 72 + 8 * l8, pol);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ5_K);
        raw.ql = l2::ld_stream_256b<E>(blk + 48 + 16 * l8, pol);
        if (l8 < 3) raw.hdr_qh = l2::ld_stream_256b<E>(blk + 16 * l8, pol);
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        const bool odd = (sb & 1) != 0;
        const auto* p32 = reinterpret_cast<const uint32_t*>(odd ? (blk - 2) : blk);
        raw.ql[0] = l2::ld_stream_u32<E>(p32 + 0 + l8, pol);
        raw.ql[1] = l2::ld_stream_u32<E>(p32 + 8 + l8, pol);
        raw.ql[2] = l2::ld_stream_u32<E>(p32 + 16 + l8, pol);
        raw.ql[3] = l2::ld_stream_u32<E>(p32 + 24 + l8, pol);
        raw.qh[0] = l2::ld_stream_u32<E>(p32 + 32 + l8, pol);
        raw.qh[1] = l2::ld_stream_u32<E>(p32 + 40 + l8, pol);
        if (l8 < 4) {
            raw.sc_d = l2::ld_stream_u32<E>(p32 + 48 + l8, pol);
        } else if (l8 == 4) {
            raw.sc_d = odd ? l2::ld_stream_u32<E>(p32 + 52, pol)
                           : static_cast<uint32_t>(l2::ld_stream_u16<E>(blk + 208, pol));
        }
    }
    return raw;
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ Sb256Dec8L<k_fmt> decode_sb256_8l(const Sb256Raw8L<k_fmt>& raw, int l8,
                                                             int sb_base, uint32_t hmask) {
    Sb256Dec8L<k_fmt> dec{};
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int hw_base = sb_base & ~15;
        const int sb = (sb_base >> 3) & 1;
        const int hdr_src = hw_base + (sb == 0 ? 0 : 9);
        uint4 hdr;
        hdr.x = __shfl_sync(hmask, raw.ql.x, hdr_src);
        hdr.y = __shfl_sync(hmask, raw.ql.y, hdr_src);
        hdr.z = __shfl_sync(hmask, raw.ql.z, hdr_src);
        hdr.w = __shfl_sync(hmask, raw.ql.w, hdr_src);
        const int ql_src = (sb == 0) ? (hw_base + 1 + l8)
                                     : (l8 < 6 ? (hw_base + 10 + l8) : (hw_base + l8 - 6));
        const uint4 q_a = make_uint4(__shfl_sync(hmask, raw.ql.x, ql_src),
                                     __shfl_sync(hmask, raw.ql.y, ql_src),
                                     __shfl_sync(hmask, raw.ql.z, ql_src),
                                     __shfl_sync(hmask, raw.ql.w, ql_src));
        const uint4 q_b = make_uint4(__shfl_sync(hmask, raw.hdr.x, ql_src),
                                     __shfl_sync(hmask, raw.hdr.y, ql_src),
                                     __shfl_sync(hmask, raw.hdr.z, ql_src),
                                     __shfl_sync(hmask, raw.hdr.w, ql_src));
        const bool from_tail = (sb == 1 && l8 >= 6);
        dec.ql = from_tail ? q_b : q_a;
        const int g = l8 >> 1;
        decode_kquant_dm_scales(hdr, g, dec.d0, dec.d1, dec.mn0, dec.mn1);
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        uint2 hdr = raw.hdr;
        hdr.x = __shfl_sync(hmask, hdr.x, sb_base);
        hdr.y = __shfl_sync(hmask, hdr.y, sb_base);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t sh = hdr.x >> 16;
        const int ib0 = l8 >> 1;
        const int ib1 = ib0 + 4;
        const int ls0 = static_cast<int>(((hdr.y >> (4 * ib0)) & 0x0Fu) |
                                         (((sh >> (2 * ib0)) & 3u) << 4));
        const int ls1 = static_cast<int>(((hdr.y >> (4 * ib1)) & 0x0Fu) |
                                         (((sh >> (2 * ib1)) & 3u) << 4));
        dec.dl0 = d * static_cast<float>(ls0 - 32);
        dec.dl1 = d * static_cast<float>(ls1 - 32);
        dec.w0[0] = iq4nl_decode4_nibbles(raw.q0.x & 0x0F0F0F0Fu);
        dec.w0[1] = iq4nl_decode4_nibbles(raw.q0.y & 0x0F0F0F0Fu);
        dec.w0[2] = iq4nl_decode4_nibbles((raw.q0.x >> 4) & 0x0F0F0F0Fu);
        dec.w0[3] = iq4nl_decode4_nibbles((raw.q0.y >> 4) & 0x0F0F0F0Fu);
        dec.w1[0] = iq4nl_decode4_nibbles(raw.q1.x & 0x0F0F0F0Fu);
        dec.w1[1] = iq4nl_decode4_nibbles(raw.q1.y & 0x0F0F0F0Fu);
        dec.w1[2] = iq4nl_decode4_nibbles((raw.q1.x >> 4) & 0x0F0F0F0Fu);
        dec.w1[3] = iq4nl_decode4_nibbles((raw.q1.y >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint4 hdr = make_uint4(__shfl_sync(hmask, raw.hdr_qh.x, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.y, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.z, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.w, sb_base));
        const int qh_src = sb_base + 1 + (l8 & 1);
        const uint32_t qh[4] = {__shfl_sync(hmask, raw.hdr_qh.x, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.y, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.z, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.w, qh_src)};
        const uint32_t ql[4] = {raw.ql.x, raw.ql.y, raw.ql.z, raw.ql.w};
        const int g = l8 >> 1;
        decode_kquant_dm_scales(hdr, g, dec.d0, dec.d1, dec.mn0, dec.mn1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dec.w0[j] = static_cast<int32_t>((ql[j] & 0x0F0F0F0Fu) | q5k_hi_bit(qh[j], 2 * g));
            dec.w1[j] =
                static_cast<int32_t>(((ql[j] >> 4) & 0x0F0F0F0Fu) | q5k_hi_bit(qh[j], 2 * g + 1));
        }
    } else {
        const bool odd = ((sb_base >> 3) & 1) != 0;
        uint32_t u[6] = {raw.ql[0], raw.ql[1], raw.ql[2], raw.ql[3], raw.qh[0], raw.qh[1]};
        const uint32_t sc0_l0 = __shfl_sync(hmask, raw.sc_d, sb_base);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const uint32_t next_l = __shfl_down_sync(hmask, u[k], 1);
            const uint32_t next_0 = (k < 5) ? __shfl_sync(hmask, u[k + 1], sb_base) : sc0_l0;
            u[k] = odd ? prmt(u[k], (l8 == 7) ? next_0 : next_l, 0x5432u) : u[k];
        }
        const uint32_t sc_next = __shfl_down_sync(hmask, raw.sc_d, 1);
        const uint32_t sc_a = odd ? prmt(raw.sc_d, sc_next, 0x5432u) : raw.sc_d;
        const uint32_t d_w = __shfl_sync(hmask, raw.sc_d, sb_base + 4);
        dec.d = quant_f16_to_f32(static_cast<uint16_t>(odd ? (d_w >> 16) : (d_w & 0xFFFFu)));
        const uint32_t sw0 = __shfl_sync(hmask, sc_a, sb_base + 0);
        const uint32_t sw1 = __shfl_sync(hmask, sc_a, sb_base + 1);
        const uint32_t sw2 = __shfl_sync(hmask, sc_a, sb_base + 2);
        const uint32_t sw3 = __shfl_sync(hmask, sc_a, sb_base + 3);
        const uint32_t sel = (l8 < 4) ? 0x6420u : 0x7531u;
        dec.sc0 = prmt(sw0, sw1, sel);
        dec.sc1 = prmt(sw2, sw3, sel);
        dec.w[0] = static_cast<int32_t>(q6_sub32_u32((u[0] & 0x0F0F0F0Fu) | ((u[4] << 4) & 0x30303030u)));
        dec.w[1] = static_cast<int32_t>(q6_sub32_u32((u[1] & 0x0F0F0F0Fu) | ((u[4] << 2) & 0x30303030u)));
        dec.w[2] = static_cast<int32_t>(q6_sub32_u32(((u[0] >> 4) & 0x0F0F0F0Fu) | (u[4] & 0x30303030u)));
        dec.w[3] = static_cast<int32_t>(q6_sub32_u32(((u[1] >> 4) & 0x0F0F0F0Fu) | ((u[4] >> 2) & 0x30303030u)));
        dec.w[4] = static_cast<int32_t>(q6_sub32_u32((u[2] & 0x0F0F0F0Fu) | ((u[5] << 4) & 0x30303030u)));
        dec.w[5] = static_cast<int32_t>(q6_sub32_u32((u[3] & 0x0F0F0F0Fu) | ((u[5] << 2) & 0x30303030u)));
        dec.w[6] = static_cast<int32_t>(q6_sub32_u32(((u[2] >> 4) & 0x0F0F0F0Fu) | (u[5] & 0x30303030u)));
        dec.w[7] = static_cast<int32_t>(q6_sub32_u32(((u[3] >> 4) & 0x0F0F0F0Fu) | ((u[5] >> 2) & 0x30303030u)));
    }
    return dec;
}

template <ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_8l_smem(
    const Sb256Dec8L<k_fmt>& dec, int sb, int l8, const int32_t (&x_qs)[kBlocks][8],
    const float (&x_d)[kBlocks], const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const int woff = h * 4;
        const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), x_qs[b0][woff + j], s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu), x_qs[b1][woff + j], s1);
        }
        const float t0 = x_d[b0] * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                                  -dec.mn0 * static_cast<float>(x_sum[b0]))
                                           : (dec.d0 * static_cast<float>(s0)));
        const float t1 = x_d[b1] * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                                  -dec.mn1 * static_cast<float>(x_sum[b1]))
                                           : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        (void)x_sum;
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        int s0 = __dp4a(dec.w0[0], x_qs[b0][h + 0], 0);
        s0 = __dp4a(dec.w0[1], x_qs[b0][h + 1], s0);
        s0 = __dp4a(dec.w0[2], x_qs[b0][h + 4], s0);
        s0 = __dp4a(dec.w0[3], x_qs[b0][h + 5], s0);
        int s1 = __dp4a(dec.w1[0], x_qs[b1][h + 0], 0);
        s1 = __dp4a(dec.w1[1], x_qs[b1][h + 1], s1);
        s1 = __dp4a(dec.w1[2], x_qs[b1][h + 4], s1);
        s1 = __dp4a(dec.w1[3], x_qs[b1][h + 5], s1);
        return fmaf(dec.dl0 * x_d[b0], static_cast<float>(s0),
                    (dec.dl1 * x_d[b1]) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const int woff = h * 4;
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(dec.w0[j], x_qs[b0][woff + j], s0);
            s1 = __dp4a(dec.w1[j], x_qs[b1][woff + j], s1);
        }
        const float t0 = x_d[b0] * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                                  -dec.mn0 * static_cast<float>(x_sum[b0]))
                                           : (dec.d0 * static_cast<float>(s0)));
        const float t1 = x_d[b1] * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                                  -dec.mn1 * static_cast<float>(x_sum[b1]))
                                           : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        (void)x_sum;
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int b = sb * 8 + sub;
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const int sc_i = static_cast<int>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            const int dp = __dp4a(dec.w[sub], x_qs[b][l8], 0);
            acc = fmaf(dec.d * x_d[b], static_cast<float>(sc_i * dp), acc);
        }
        return acc;
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ float dot_sb256_8l_global(const Sb256Dec8L<k_fmt>& dec, int sb, int l8,
                                                     const Q8Block* __restrict__ qrow) {
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0 = load_ro_u4(qb0->qs + h * 4);
        const uint4 x1 = load_ro_u4(qb1->qs + h * 4);
        const uint32_t xv0[4] = {x0.x, x0.y, x0.z, x0.w};
        const uint32_t xv1[4] = {x1.x, x1.y, x1.z, x1.w};
        const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), static_cast<int32_t>(xv0[j]), s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu),
                        static_cast<int32_t>(xv1[j]), s1);
        }
        const float xd0 = load_ro_f32(&qb0->d);
        const float xd1 = load_ro_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(load_ro_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(load_ro_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0a = load_ro_u4(qb0->qs + 0);
        const uint4 x0b = load_ro_u4(qb0->qs + 4);
        const uint4 x1a = load_ro_u4(qb1->qs + 0);
        const uint4 x1b = load_ro_u4(qb1->qs + 4);
        int s0 = __dp4a(dec.w0[0], static_cast<int32_t>(h == 0 ? x0a.x : x0a.z), 0);
        s0 = __dp4a(dec.w0[1], static_cast<int32_t>(h == 0 ? x0a.y : x0a.w), s0);
        s0 = __dp4a(dec.w0[2], static_cast<int32_t>(h == 0 ? x0b.x : x0b.z), s0);
        s0 = __dp4a(dec.w0[3], static_cast<int32_t>(h == 0 ? x0b.y : x0b.w), s0);
        int s1 = __dp4a(dec.w1[0], static_cast<int32_t>(h == 0 ? x1a.x : x1a.z), 0);
        s1 = __dp4a(dec.w1[1], static_cast<int32_t>(h == 0 ? x1a.y : x1a.w), s1);
        s1 = __dp4a(dec.w1[2], static_cast<int32_t>(h == 0 ? x1b.x : x1b.z), s1);
        s1 = __dp4a(dec.w1[3], static_cast<int32_t>(h == 0 ? x1b.y : x1b.w), s1);
        return fmaf(dec.dl0 * load_ro_f32(&qb0->d), static_cast<float>(s0),
                    (dec.dl1 * load_ro_f32(&qb1->d)) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0 = load_ro_u4(qb0->qs + h * 4);
        const uint4 x1 = load_ro_u4(qb1->qs + h * 4);
        const int32_t xv0[4] = {static_cast<int32_t>(x0.x), static_cast<int32_t>(x0.y),
                                static_cast<int32_t>(x0.z), static_cast<int32_t>(x0.w)};
        const int32_t xv1[4] = {static_cast<int32_t>(x1.x), static_cast<int32_t>(x1.y),
                                static_cast<int32_t>(x1.z), static_cast<int32_t>(x1.w)};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(dec.w0[j], xv0[j], s0);
            s1 = __dp4a(dec.w1[j], xv1[j], s1);
        }
        const float xd0 = load_ro_f32(&qb0->d);
        const float xd1 = load_ro_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(load_ro_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(load_ro_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const Q8Block* qb = qrow + sb * 8 + sub;
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const int sc_i = static_cast<int>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            const int dp = __dp4a(dec.w[sub], load_ro_i32(qb->qs + l8), 0);
            acc = fmaf(dec.d * load_ro_f32(&qb->d), static_cast<float>(sc_i * dp), acc);
        }
        return acc;
    }
}

__device__ __forceinline__ float dot_q4k_8l_bf16(const Sb256Dec8L<ExpertFormat::q4_k>& dec,
                                                 int sb, int l8, const uint16_t* __restrict__ act_row) {
    const int g = l8 >> 1;
    const int h = l8 & 1;
    const int col0 = sb * 256 + g * 64 + h * 16;
    const int col1 = col0 + 32;
    const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
    const __nv_bfloat162 k128 = __float2bfloat162_rn(128.0f);
    __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 s1 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 sx0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 sx1 = __float2bfloat162_rn(0.0f);
    auto accum_pair = [&](uint32_t qword, uint32_t ax0, uint32_t ax1, uint32_t bx0, uint32_t bx1) {
        const uint32_t lo = qword & 0x0F0F0F0Fu;
        const uint32_t hi = (qword >> 4) & 0x0F0F0F0Fu;
        const uint32_t wl0_u = prmt(lo, 0x00000043u, 0x4140u);
        const uint32_t wl1_u = prmt(lo, 0x00000043u, 0x4342u);
        const uint32_t wh0_u = prmt(hi, 0x00000043u, 0x4140u);
        const uint32_t wh1_u = prmt(hi, 0x00000043u, 0x4342u);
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
        accum_pair(qv[0], x0a.x, x0a.y, x1a.x, x1a.y);
        accum_pair(qv[1], x0a.z, x0a.w, x1a.z, x1a.w);
    }
    {
        const uint4 x0b = load_ro_u4(act_row + col0 + 8);
        const uint4 x1b = load_ro_u4(act_row + col1 + 8);
        accum_pair(qv[2], x0b.x, x0b.y, x1b.x, x1b.y);
        accum_pair(qv[3], x0b.z, x0b.w, x1b.z, x1b.w);
    }
    const float2 fs0 = __bfloat1622float2(s0);
    const float2 fs1 = __bfloat1622float2(s1);
    const float2 fx0 = __bfloat1622float2(sx0);
    const float2 fx1 = __bfloat1622float2(sx1);
    return fmaf(dec.d0, fs0.x + fs0.y, -dec.mn0 * (fx0.x + fx0.y)) +
           fmaf(dec.d1, fs1.x + fs1.y, -dec.mn1 * (fx1.x + fx1.y));
}

constexpr int pick_balanced_grid(int total, int sms) noexcept {
    if (total <= 0 || sms <= 0) return total;
    const int max_resident = sms * 8;
    const int min_grid = (total < sms * 2) ? total : (sms * 2);
    int best_d = (total < max_resident) ? total : max_resident;
    int best_cost = 0x7FFFFFFF;
    for (int k = 1; k * k <= total; ++k) {
        if ((total % k) != 0) continue;
        const int divs[2] = {k, total / k};
        for (int d : divs) {
            if (d < min_grid || d > max_resident) continue;
            const int ctas_per_sm = (d + sms - 1) / sms;
            const int cost = ctas_per_sm * (total / d);
            if (cost < best_cost || (cost == best_cost && d < best_d)) {
                best_cost = cost;
                best_d = d;
            }
        }
    }
    return best_d;
}

static_assert(pick_balanced_grid(1152, 82) == 384);
static_assert(pick_balanced_grid(1152, 128) == 384);
static_assert(pick_balanced_grid(1152, 170) == 1152);
static_assert(pick_balanced_grid(1152, 188) == 1152);

__device__ __forceinline__ float conv4_residual(float4 cw, float v3, float v2, float v1, float v0) {
    constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
    float acc = __fmul_rn(cw.x, v3);
    acc = __fadd_rn(acc, __fmul_rn(cw.y, v2));
    acc = __fadd_rn(acc, __fmul_rn(cw.z, v1));
    acc = __fadd_rn(acc, __fmul_rn(cw.w, v0));
    return __fmul_rn(__fadd_rn(acc, v0), k_inv_sqrt5);
}

__device__ __forceinline__ void decode_tree_ancestors(uint8_t mask, int mm, int& i1, int& i2,
                                                      int& i3) {
    uint32_t anc = static_cast<uint32_t>(mask) & ((1u << mm) - 1u);
    i1 = 2;
    i2 = 1;
    i3 = 0;
    if (anc != 0u) {
        const int p1 = 31 - __clz(anc);
        i1 = 3 + p1;
        anc ^= (1u << p1);
        if (anc != 0u) {
            const int p2 = 31 - __clz(anc);
            i2 = 3 + p2;
            anc ^= (1u << p2);
            i3 = (anc != 0u) ? (3 + (31 - __clz(anc))) : 2;
        } else {
            i2 = 2;
            i3 = 1;
        }
    }
}


template <int kExperts = k_experts>
__device__ __forceinline__ void compact_unique_warp0(const int32_t* __restrict__ idx, int nslots,
                                                     int* uexp, uint64_t* umask, int* nuniq,
                                                     uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    if (nslots <= 32) {
        const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
        if (first_lo) {
            const int u = __popc(b_lo & ((1u << lane) - 1u));
            uexp[u] = lo;
            umask[u] = static_cast<uint64_t>(m_lo);
        }
        if (lane == 0) *nuniq = __popc(b_lo);
        return;
    }
    for (int i = lane; i < kExperts / 4; i += 32) {
        reinterpret_cast<uint32_t*>(first_lo_slot)[i] = 0xFFFFFFFFu;
    }
    hi_for_lo[lane] = 0u;
    __syncwarp();
    if (first_lo) first_lo_slot[lo] = static_cast<uint8_t>(lane);
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    const uint8_t prev = (hi >= 0) ? first_lo_slot[hi] : 0xFFu;
    if (first_hi_local && prev != 0xFFu) hi_for_lo[prev] = m_hi;
    __syncwarp();
    const bool first_hi = first_hi_local && (prev == 0xFFu);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(hi_for_lo[lane]) << 32);
    }
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

template <int kExperts = k_experts>
__device__ __forceinline__ void load_wts_and_compact_warp0(
    const int32_t* __restrict__ idx, const float* __restrict__ wts, int nslots, int* uexp,
    uint64_t* umask, float* swts, int* nuniq, uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    if (lane < nslots) swts[lane] = pdl_load_dep_f32(wts + lane);
    if (lane + 32 < nslots) swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
    compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, nuniq, first_lo_slot, hi_for_lo);
}


}  // namespace seppia::kernels::moe::detail
