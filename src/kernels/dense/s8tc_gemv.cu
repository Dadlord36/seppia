#include "kernels/dense/s8tc_impl.cuh"

namespace seppia::kernels::dense {

void repack_to_s8tc(const void* src_raw, weights::DenseFormat fmt, int rows, int cols,
                    void* dst_tiles, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(src_raw != nullptr && dst_tiles != nullptr, "dense::repack_to_s8tc: null pointer");
    SEPPIA_CHECK(s8tc_matrix_bytes(fmt, rows, cols) > 0,
                 "dense::repack_to_s8tc: unsupported format or alignment");
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    const auto* raw = static_cast<const uint8_t*>(src_raw);
    dispatch_s8tc_fmt(fmt, "dense::repack_to_s8tc: unsupported format", [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        std::size_t row_bytes = 0;
        if constexpr (k_fmt == weights::DenseFormat::q4_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ4_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q5_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ5_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q8_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ8_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q4_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ4_K);
        } else if constexpr (k_fmt == weights::DenseFormat::q5_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ5_K);
        } else if constexpr (k_fmt == weights::DenseFormat::q6_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ6_K);
        } else if constexpr (k_fmt == weights::DenseFormat::iq4_nl) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockIQ4_NL);
        } else {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockIQ4_XS);
        }
        repack_s8tc_kernel<k_fmt><<<grid, 128, 0, stream>>>(raw, dst_tiles, rows, cols, row_bytes);
    });
    CUDA_CHECK(cudaGetLastError());
}

namespace detail {

void s8tc_dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_dequant_rows: invalid descriptor");
    const int n_blks = w.cols >> 5;
    const int n_tiles = (w.rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    dispatch_s8tc_fmt(w.format, "dense::s8tc_dequant_rows: unsupported format", [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        dequant_s8tc_bf16_kernel<k_fmt><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(w.data), static_cast<__nv_bfloat16*>(out_bf16), w.rows,
            w.cols);
    });
    CUDA_CHECK(cudaGetLastError());
}

void s8tc_dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales,
                           Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_dequant_fp8_rows: invalid descriptor");
    const int n_tiles = (w.rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>(n_tiles));
    dispatch_s8tc_fmt(
        w.format, "dense::s8tc_dequant_fp8_rows: unsupported format", [&](auto fmt_c) {
            constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
            dequant_s8tc_fp8_kernel<k_fmt><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(w.data), static_cast<uint8_t*>(out_fp8), out_scales,
                w.rows, w.cols);
        });
    CUDA_CHECK(cudaGetLastError());
}

void s8tc_gemv_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                  void* out_bf16, float* out_f32, int sms, bool use_l2, Stream stream,
                  float* split_partial, uint32_t* split_done) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_gemv_q8: invalid descriptor");
    dispatch_s8tc_fmt(w.format, "dense::s8tc_gemv_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_gemv_evict<std::decay_t<decltype(fmt_c)>::value>(
            w, m, q8_qs, q8_ds, out_bf16, out_f32, sms, use_l2, split_partial, split_done, stream);
    });
}

}  // namespace detail

}  // namespace seppia::kernels::dense
