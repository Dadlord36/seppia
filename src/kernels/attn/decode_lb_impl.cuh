#pragma once

#include "kernels/attn/kv_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {

struct LbParams : DecodeBaseParams {
    const uint8_t* tree_mask;
    const int8_t* pos_delta;
};

template <int M, class Codec>
struct LbSmem {
    static constexpr int k_rows = k_gqa * M;
    static constexpr int k_nrp = ((k_rows + 7) / 8) * 8;
    static constexpr int k_ntn = k_nrp / 8;

    static constexpr int k_q = 0;
    static constexpr int k_qs = k_q + 4 * M * k_gqa * k_d;
    static constexpr int k_rel = k_qs + 4 * k_gqa * k_d;
    static constexpr int k_rs = k_rel + 4 * M * k_gqa * k_rel_dim;
    static constexpr int k_st = k_rs + 4 * k_gqa * k_rel_dim;
    static constexpr int k_x = k_st + 4 * 3 * 2 * k_d;
    static constexpr int k_w = k_x + 4 * M * 2 * k_d;
    static constexpr int k_dyn = k_w + 4 * 2 * 4 * k_d;
    static constexpr int k_nkf = k_dyn + 4 * M * 2 * 4;
    static constexpr int k_stage_end = k_nkf + 4 * 2 * M * k_d;

    static constexpr int k_red = 0;
    static constexpr int k_red_end = 4 * 4 * k_nrp * k_d;
    static constexpr int k_u_end = ((k_stage_end > k_red_end ? k_stage_end : k_red_end) + 15) & ~15;

    static constexpr int k_qh = k_u_end;
    static constexpr int k_qhs = k_d + 8;
    static constexpr int k_reld = k_qh + 2 * k_nrp * k_qhs;
    static constexpr int k_qsum = k_reld + 4 * k_nrp * k_rel_dim;
    static constexpr int k_sink = k_qsum + 4 * k_nrp;
    static constexpr int k_ml = ((k_sink + 4 * k_rows) + 15) & ~15;
    static constexpr int k_nst = k_ml + 8 * k_nw * k_nrp;
    static constexpr int k_kimg = k_nst + 4 * 3 * 2 * k_d;
    static constexpr int k_vimg = k_kimg + static_cast<int>(Codec::k_key_block_bytes);
    static constexpr int k_end = k_vimg + static_cast<int>(Codec::k_val_block_bytes);
    static constexpr std::size_t k_bytes = static_cast<std::size_t>(k_end);
    static_assert(static_cast<std::size_t>(k_rows) * k_max_splits * sizeof(float) <=
                  static_cast<std::size_t>(k_sink - k_qh));
};

template <int M, class Codec>
constexpr int lb_min_blocks() {
    return (M > 2 || sizeof(typename Codec::BlockRegs) > 100) ? 1 : 2;
}

template <int M, class Codec, l2::Evict Evict, bool Tree>
__global__ void __launch_bounds__(k_nt, lb_min_blocks<M, Codec>()) lb_decode_kernel(const LbParams p) {
    using L = LbSmem<M, Codec>;
    using Regs = typename Codec::BlockRegs;
    constexpr int k_rows = L::k_rows;
    constexpr int k_nrp = L::k_nrp;
    constexpr int k_ntn = L::k_ntn;

    extern __shared__ __align__(16) char smc[];
    auto f32 = [&](int off) { return reinterpret_cast<float*>(smc + off); };

    const int g = blockIdx.y;
    const int rank = blockIdx.x;
    const int cs = gridDim.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int p0 = static_cast<int>(pdl_load_dep_i64(p.pos));
    if (p0 + M > p.cap) return;
    const int nb = (p0 + k_lb_blk - 1) / k_lb_blk;
    const int active_cs = (nb <= 64) ? 1 : min(cs, (nb + 15) / 16);
    if (rank >= active_cs) return;
    const bool owner = (rank == 0);
    const uint64_t pol = l2::policy<Evict>();

    stage_decode_weights<true>(p, g, tid, owner, f32(L::k_qs), f32(L::k_rs), f32(L::k_w));
    pdl_wait_fenced(p.zero_opaque);
    stage_decode_inputs<M, true>(p, k_proj_cols_full, g, tid, owner, f32(L::k_q), f32(L::k_rel),
                                 f32(L::k_sink), f32(L::k_st), f32(L::k_x), f32(L::k_dyn));
    cp_async_wait_all();
    __syncthreads();

    const int stride = active_cs * k_nw;
    int b = rank * k_nw + warp;
    Regs cur, nxt;
    auto* const kc = static_cast<char*>(p.k_cache);
    auto* const vc = static_cast<char*>(p.v_cache);
    auto blk_k = [&](int bi) { return kc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_key_block_bytes; };
    auto blk_v = [&](int bi) { return vc + (static_cast<std::size_t>(bi) * k_hkv + g) * Codec::k_val_block_bytes; };
    if (b < nb) cur.template load<true, Evict>(blk_k(b), blk_v(b), lane, pol);

    const TreePack tree = TreePack::load<M, Tree>(p.tree_mask, p.pos_delta);
    auto tau_of = [&](int t) { return log_scale_tau(p0 + tree.delta<Tree>(t), true); };
    auto* const qh = reinterpret_cast<__half*>(smc + L::k_qh);
    for (int row = warp; row < k_nrp; row += k_nw) {
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row < k_rows) {
            q_post(x, reinterpret_cast<const float4*>(f32(L::k_q) + row * k_d)[lane],
                   reinterpret_cast<const float4*>(f32(L::k_qs) + (row % k_gqa) * k_d)[lane],
                   tau_of(row / k_gqa), true);
        }
        rotate_row(x, lane);
        const float qs = store_f16_row(x, qh + row * L::k_qhs, lane);
        if (lane == 0) f32(L::k_qsum)[row] = qs;
    }
    for (int rr = warp * 2 + (lane >> 4); rr < k_nrp; rr += 2 * k_nw) {
        const int c = lane & 15;
        const int row = min(rr, k_rows - 1);
        const float y = rel_post(f32(L::k_rel)[row * k_rel_dim + c] *
                                     f32(L::k_rs)[(row % k_gqa) * k_rel_dim + c],
                                 tau_of(row / k_gqa), true);
        f32(L::k_reld)[rr * k_rel_dim + c] = rr < k_rows ? y : 0.0f;
    }

    char* const kimg = smc + L::k_kimg;
    char* const vimg = smc + L::k_vimg;
    if (owner) {
        float* nkf = f32(L::k_nkf);
        if constexpr (Tree) {
            owner_conv_tree<M, true>(f32(L::k_st), f32(L::k_x), f32(L::k_w), f32(L::k_dyn), nkf,
                                     tid, tree.mask_bits);
        } else {
            owner_conv<M, true>(f32(L::k_st), f32(L::k_x), f32(L::k_w), f32(L::k_dyn), nkf,
                                f32(L::k_nst), tid);
        }
        __syncthreads();
        for (int pr = warp; pr < 2 * M; pr += k_nw) {
            const int kv = pr / M;
            const int m = pr % M;
            const float4 xv = reinterpret_cast<const float4*>(nkf + pr * k_d)[lane];
            const float f = kv_norm_factor(
                warp_reduce_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w), kv == 1);
            const float y[4] = {round_bf16(xv.x * f), round_bf16(xv.y * f),
                                round_bf16(xv.z * f), round_bf16(xv.w * f)};
            if (kv == 0) {
                Codec::pack_k_warp(y, lane, m, kimg);
            } else {
                Codec::pack_v_warp(y, lane, m, vimg);
            }
        }
    }
    __syncthreads();

    uint32_t qb[k_ntn == 1 ? 8 : 1][2];
    if constexpr (k_ntn == 1) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qb[ks][0] = *reinterpret_cast<const uint32_t*>(qh + gid * L::k_qhs + 16 * ks + 2 * t4);
            qb[ks][1] = *reinterpret_cast<const uint32_t*>(qh + gid * L::k_qhs + 16 * ks + 2 * t4 + 8);
        }
    }
    auto qfrag = [&](int nn, int ks, int h) {
        if constexpr (k_ntn == 1) return qb[ks][h];
        return *reinterpret_cast<const uint32_t*>(qh + (8 * nn + gid) * L::k_qhs + 16 * ks + 2 * t4 + 8 * h);
    };

    LbSoft<k_ntn> st;
    st.init([&](int row) { return koff_of<Codec>(f32(L::k_qsum)[row]); }, lane);

    auto consume = [&](const Regs& r, int kbase, bool own) {
        const bool near = own || (p0 - kbase - (k_lb_blk - 1) < k_rel_extent);
        attend_lb_block<Codec, k_ntn>(
            r, qfrag,
            [&](int key, int row, float sc) {
                const int t = row / k_gqa;
                int d;
                bool ok;
                if constexpr (Tree) {
                    const int dt = tree.delta<Tree>(t);
                    if (own) {
                        const bool valid_key = (key < M);
                        d = valid_key ? (dt - tree.delta<Tree>(key)) : -1;
                        ok = row < k_rows && valid_key &&
                             (((tree.mask(t) >> key) & 1u) != 0u) && d >= 0;
                    } else {
                        d = p0 + dt - (kbase + key);
                        ok = row < k_rows && (kbase + key < p0);
                    }
                } else {
                    d = own ? (t - key) : (p0 + t - (kbase + key));
                    ok = row < k_rows && (own ? (key <= t) : (kbase + key < p0));
                }
                if (near && ok && d < k_rel_extent) {
                    const float* rl = f32(L::k_reld) + row * k_rel_dim;
                    float bsum = 0.0f;
#pragma unroll
                    for (int k = 0; k < k_rel_dim; ++k) {
                        bsum = fmaf(rl[k], __ldg(p.rel_proj + k * k_rel_extent + d), bsum);
                    }
                    sc = fmaf(round_bf16(bsum), k_log2e, sc);
                }
                return ok ? sc : -INFINITY;
            },
            st, lane);
    };

    if (owner && warp == k_nw - 1) {
        Regs own;
        own.template load<false, Evict>(kimg, vimg, lane, pol);
        consume(own, 0, true);
    }

    const int nb_far = (p0 > k_rel_extent + k_lb_blk - 1) ? ((p0 - k_rel_extent) / k_lb_blk) : 0;
#pragma unroll 1
    for (; b < nb_far; b += stride) {
        if (b + stride < nb) {
            nxt.template load<true, Evict>(blk_k(b + stride), blk_v(b + stride), lane, pol);
        }
        attend_lb_block<Codec, k_ntn>(
            cur, qfrag,
            [&](int, int row, float sc) {
                return (k_rows == k_nrp || row < k_rows) ? sc : -INFINITY;
            },
            st, lane);
        cur = nxt;
    }

#pragma unroll 1
    for (; b < nb; b += stride) {
        if (b + stride < nb) {
            nxt.template load<true, Evict>(blk_k(b + stride), blk_v(b + stride), lane, pol);
        }
        consume(cur, b * k_lb_blk, false);
        cur = nxt;
    }

#pragma unroll
    for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[nn][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            st.l[nn][h] = l;
        }
    auto* const ml = reinterpret_cast<float2*>(smc + L::k_ml);
    if (gid == 0) {
#pragma unroll
        for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                ml[warp * k_nrp + 8 * nn + 2 * t4 + h] = make_float2(st.m[nn][h], st.l[nn][h]);
            }
    }
    __syncthreads();

    float bm[k_ntn][2], bl[k_ntn][2];
#pragma unroll
    for (int nn = 0; nn < k_ntn; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = 8 * nn + 2 * t4 + h;
            float mx = k_neg_init;
#pragma unroll
            for (int w = 0; w < k_nw; ++w) mx = fmaxf(mx, ml[w * k_nrp + row].x);
            float l = 0.0f;
#pragma unroll
            for (int w = 0; w < k_nw; ++w) l += ml[w * k_nrp + row].y * ex2_approx_ftz(ml[w * k_nrp + row].x - mx);
            bm[nn][h] = mx;
            bl[nn][h] = l;
            const float f = ex2_approx_ftz(st.m[nn][h] - mx);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                st.acc[dt][nn][h] = voff_add<Codec>(st.acc[dt][nn][h], st.l[nn][h]) * f;
                st.acc[dt][nn][h + 2] = voff_add<Codec>(st.acc[dt][nn][h + 2], st.l[nn][h]) * f;
            }
        }
    }

    float* const red = f32(L::k_red);
    auto red_at = [&](int buf, int nn, int v, int dt) {
        const int row = 8 * nn + 2 * t4 + (v & 1);
        const int dim = 16 * dt + gid + (v >> 1) * 8;
        return red + (buf * k_nrp + row) * k_d + dim;
    };
#pragma unroll
    for (int h = k_nw / 2; h >= 1; h >>= 1) {
        if (warp >= h && warp < 2 * h) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) *red_at(warp - h, nn, v, dt) = st.acc[dt][nn][v];
        }
        __syncthreads();
        if (warp < h) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) st.acc[dt][nn][v] += *red_at(warp, nn, v, dt);
        }
        __syncthreads();
    }

    auto owner_writes = [&]() {
        for (int m = warp; m < M; m += k_nw) {
            const int pos = p0 + m;
            Codec::copy_k_slot(kimg, m, blk_k(pos / k_lb_blk), pos % k_lb_blk, lane);
            Codec::copy_v_slot(vimg, m, blk_v(pos / k_lb_blk), pos % k_lb_blk, lane);
        }
        if constexpr (!Tree) store_conv_state(f32(L::k_nst), p.conv_k, p.conv_v, g, tid);
    };
    auto write_out = [&]() {
        for (int row = warp; row < k_rows; row += k_nw) {
            float x[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] = red[row * k_d + 4 * lane + e];
            const std::size_t h = static_cast<std::size_t>(row / k_gqa) * k_hq + g * k_gqa + (row % k_gqa);
            write_lb_row<Codec>(
                x, p.out + h * k_d,
                [&](int dim) {
                    return __ldcg(p.proj + static_cast<std::size_t>(row / k_gqa) * k_proj_cols_full +
                                  k_off_gate + (g * k_gqa + (row % k_gqa)) * k_d + dim);
                },
                lane);
        }
    };

    if (active_cs == 1) {
        if (warp == 0) {
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = 8 * nn + 2 * t4 + h;
                    if (row < k_rows) {
                        const float sink = f32(L::k_sink)[row] * k_log2e;
                        const float mx = fmaxf(sink, bm[nn][h]);
                        const float f = ex2_approx_ftz(bm[nn][h] - mx);
                        const float inv_l = 1.0f / (ex2_approx_ftz(sink - mx) + bl[nn][h] * f);
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            red[row * k_d + 16 * dt + gid] = st.acc[dt][nn][h] * f * inv_l;
                            red[row * k_d + 16 * dt + gid + 8] = st.acc[dt][nn][h + 2] * f * inv_l;
                        }
                    }
                }
            }
        }
        __syncthreads();
        write_out();
        pdl_launch_dependents();
        owner_writes();
        return;
    }

    float* part = p.part + static_cast<std::size_t>(g * active_cs + rank) * k_rows * k_pstr;
    if (warp == 0) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt)
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int row = 8 * nn + 2 * t4 + (v & 1);
                    const int dim = 16 * dt + gid + (v >> 1) * 8;
                    if (row < k_rows) red[row * k_d + dim] = st.acc[dt][nn][v];
                }
        if (gid == 0) {
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = 8 * nn + 2 * t4 + h;
                    if (row < k_rows) {
                        __stcg(reinterpret_cast<float2*>(part + row * k_pstr + k_d),
                               make_float2(bm[nn][h], bl[nn][h]));
                    }
                }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < k_rows * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        __stcg(reinterpret_cast<float4*>(part + row * k_pstr) + d4,
               reinterpret_cast<const float4*>(red + row * k_d)[d4]);
    }

    __shared__ uint32_t s_last;
    if (!split_barrier_last(p.counters + 1 + g, active_cs, tid, s_last)) {
        if (owner) owner_writes();
        return;
    }

    float* const w_merge = f32(L::k_qh);
    for (int row = tid >> 4; row < k_rows; row += k_nt / 16) {
        const float* const src = p.part + static_cast<std::size_t>(g * active_cs) * k_rows * k_pstr + row * k_pstr;
        merge_split_weights_16(src, k_rows * k_pstr, active_cs, tid & 15, f32(L::k_sink)[row] * k_log2e,
                               w_merge + row * k_max_splits);
    }
    __syncthreads();

    for (int idx = tid; idx < k_rows * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        const float* const wr = w_merge + row * k_max_splits;
        const float* const src = p.part + static_cast<std::size_t>(g * active_cs) * k_rows * k_pstr + row * k_pstr;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int q = 0; q < active_cs; ++q) {
            const float f = wr[q];
            const float4 v = __ldcg(reinterpret_cast<const float4*>(src + q * k_rows * k_pstr) + d4);
            a.x = fmaf(v.x, f, a.x);
            a.y = fmaf(v.y, f, a.y);
            a.z = fmaf(v.z, f, a.z);
            a.w = fmaf(v.w, f, a.w);
        }
        reinterpret_cast<float4*>(red + row * k_d)[d4] = a;
    }
    __syncthreads();
    write_out();
    pdl_launch_dependents();
    if (owner) owner_writes();
}


template <int M, class Codec, l2::Evict Evict, bool Tree>
void launch_lb_impl(const LbParams& p, const gpu::Facts& facts, bool use_pdl, cudaStream_t stream) {
    auto fn = lb_decode_kernel<M, Codec, Evict, Tree>;
    constexpr std::size_t k_smem = LbSmem<M, Codec>::k_bytes;
    static const int per_sm_cached = cached_occupancy_blocks(fn, k_smem, k_nt);
    const int cs = std::max(1, std::min(k_max_splits,
                                        (facts.sms > 0 ? facts.sms : 80) * per_sm_cached / k_hkv));
    cudaLaunchAttribute attrs[2]{};
    const cudaLaunchConfig_t cfg = make_attn_launch_config(k_smem, stream, attrs, cs, false, use_pdl);
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, p));
}

void lb_launch_m1(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream);
void lb_launch_m2(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream);
void lb_launch_m3(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream);
void lb_launch_m4(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream);
void lb_launch_m5(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream);
void lb_launch_m6(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream);
void lb_launch_m7(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream);
void lb_launch_m8(const LbParams& p, kv::Format fmt, bool use_tree, bool use_l2,
                      const gpu::Facts& facts, bool use_pdl, Stream stream);

}  // namespace seppia::kernels::attn::detail
