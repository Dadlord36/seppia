#include "kernels/dense/s8tc_topk_impl.cuh"

namespace seppia::kernels::dense {

bool supports_s8tc_q6k_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= k_s8tc_topk_max_m && top_k >= 1 && top_k <= k_s8tc_topk_max_k &&
           w.format == weights::DenseFormat::q6_k && w.layout == weights::DenseLayout::s8tc_16x32 &&
           w.rows > 0 && w.cols > 0 && (w.cols % 256) == 0 && w.row_map == nullptr;
}

std::size_t s8tc_q6k_topk_scratch_bytes(int m, int cols, int valid_vocab, int top_k) noexcept {
    if (m <= 0 || cols <= 0 || valid_vocab <= 0 || top_k <= 0) return 0;
    const int nblocks = cols >> 5;
    const int chunks = std::min(k_s8tc_topk_max_blocks, (valid_vocab + 15) / 16);
    const std::size_t qs_b =
        math::align_up(static_cast<std::size_t>(m) * nblocks * 8u * sizeof(int32_t), 256u);
    const std::size_t ds_b =
        math::align_up(static_cast<std::size_t>(m) * nblocks * sizeof(float2), 256u);
    const std::size_t sv_b =
        math::align_up(static_cast<std::size_t>(m) * chunks * top_k * sizeof(float), 256u);
    const std::size_t si_b =
        math::align_up(static_cast<std::size_t>(m) * chunks * top_k * sizeof(int32_t), 256u);
    return qs_b + ds_b + sv_b + si_b;
}

void s8tc_q6k_topk(const void* x_bf16, int m, const weights::Dense& w, int valid_vocab, int top_k,
                   int32_t* ids_out, float* vals_out, void* scratch, std::size_t scratch_bytes,
                   const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && w.data && ids_out && scratch && (top_k == 1 || vals_out != nullptr),
                 "dense::s8tc_q6k_topk: null pointer");
    SEPPIA_CHECK(supports_s8tc_q6k_topk(w, m, top_k) && valid_vocab >= top_k &&
                     valid_vocab <= w.rows,
                 "dense::s8tc_q6k_topk: invalid shape or format");
    const std::size_t need = s8tc_q6k_topk_scratch_bytes(m, w.cols, valid_vocab, top_k);
    SEPPIA_CHECK(scratch_bytes >= need, "dense::s8tc_q6k_topk: scratch too small");

    const int nblocks = w.cols >> 5;
    const int sms = facts.sms;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const bool use_wide = (m > 8);
    const int mult_cap = (top_k == 1 || (top_k <= 32 && m <= 64)) ? 4 : 2;
    const int n_blocks = choose_s8tc_topk_blocks(valid_vocab, sms, mult_cap);

    auto* base = static_cast<uint8_t*>(scratch);
    std::size_t off = 0;
    auto take = [&](std::size_t bytes) -> void* {
        void* p = base + off;
        off += math::align_up(bytes, std::size_t{256});
        return p;
    };
    auto* q8_qs = static_cast<int32_t*>(
        take(static_cast<std::size_t>(m) * nblocks * 8u * sizeof(int32_t)));
    auto* q8_ds = static_cast<float2*>(take(static_cast<std::size_t>(m) * nblocks * sizeof(float2)));
    auto* stage_vals = static_cast<float*>(
        take(static_cast<std::size_t>(m) * n_blocks * top_k * sizeof(float)));
    auto* stage_ids = static_cast<int32_t*>(
        take(static_cast<std::size_t>(m) * n_blocks * top_k * sizeof(int32_t)));

    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    if (use_wide) {
        quantize_x_q8_topk_s8tc_kernel<true><<<qgrid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), m, w.cols, nblocks, q8_qs, q8_ds);
    } else {
        quantize_x_q8_topk_s8tc_kernel<false><<<qgrid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), m, w.cols, nblocks, q8_qs, q8_ds);
    }
    CUDA_CHECK(cudaGetLastError());

    const auto* w_tiles = static_cast<const uint8_t*>(w.data);
    if (top_k == 1) {
        if (!use_wide) {
            launch_s8tc_argmax_bt<1>(w_tiles, w.cols, valid_vocab, m, n_blocks, q8_qs, q8_ds,
                                     stage_vals, stage_ids, use_l2, stream);
        } else if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else if (m <= 64) {
            launch_s8tc_topk_wide<8, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else {
            launch_s8tc_topk_wide<8, 2, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        }
        CUDA_CHECK(cudaGetLastError());
        s8tc_argmax_merge_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, ids_out, vals_out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (top_k <= 32) {
        if (!use_wide) {
            launch_s8tc_topk_cfg<1, 32>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks, q8_qs,
                                        q8_ds, stage_vals, stage_ids, use_l2, stream);
        } else if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 64) {
            launch_s8tc_topk_wide<8, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else {
            launch_s8tc_topk_wide<8, 2, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        }
    } else {
        if (!use_wide) {
            launch_s8tc_topk_cfg<1, 64>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks, q8_qs,
                                        q8_ds, stage_vals, stage_ids, use_l2, stream);
        } else if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else {
            launch_s8tc_topk_wide<8, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (top_k <= 32) {
        s8tc_topk32_merge_bitonic_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, top_k, ids_out, vals_out);
    } else {
        s8tc_topk64_merge_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, top_k, ids_out, vals_out);
    }
    CUDA_CHECK(cudaGetLastError());
}


}  // namespace seppia::kernels::dense
