#include "kernels/dense/mix_impl.cuh"

namespace seppia::kernels::dense {

__global__ void __launch_bounds__(256)
embed_bf16_generic_kernel(const int64_t* __restrict__ tokens,
                          const __nv_bfloat16* __restrict__ table,
                          const float* __restrict__ norm_w, int hidden,
                          float* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t tok = tokens[row];
    const __nv_bfloat16* src = table + static_cast<std::size_t>(tok) * hidden;
    float* dst = out + static_cast<std::size_t>(row) * hidden;

    float ss = 0.0f;
    for (int i = tid; i < hidden; i += 256) {
        const float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    __shared__ float sm[8];
    const float inv = rsqrtf(block_reduce_sum_256(ss, sm) / static_cast<float>(hidden) + k_eps);
    for (int i = tid; i < hidden; i += 256) {
        dst[i] = __bfloat162float(src[i]) * inv * norm_w[i];
    }
}

void embed(const int64_t* tokens, int m, const void* table_bf16, const float* norm_w, float* out,
           const gpu::Paths& paths, Stream stream, int hidden) {
    SEPPIA_CHECK(m >= 1 && hidden > 0 && tokens && table_bf16 && norm_w && out,
                 "dense::embed: invalid argument");
    const auto* tbl = static_cast<const __nv_bfloat16*>(table_bf16);
    if (hidden != k_h) {
        embed_bf16_generic_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            tokens, tbl, norm_w, hidden, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    auto go = [&](auto bw_c) {
        constexpr int k_bw = decltype(bw_c)::value;
        launch_dense(embed_bf16_kernel<k_bw>, dim3(static_cast<unsigned>(m)), k_bw, 0, 1, false,
                     use_pdl, stream, tokens, tbl, norm_w, out);
    };
    if (m == 1) go(std::integral_constant<int, 512>{});
    else if (m < 4) go(std::integral_constant<int, 256>{});
    else if (m < 8) go(std::integral_constant<int, 128>{});
    else go(std::integral_constant<int, 64>{});
}

void embed(const int64_t* tokens, int m, const weights::Dense& table, const float* norm_w,
           float* out, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && tokens && table.data && table.cols == k_h && norm_w && out,
                 "dense::embed(Dense): invalid argument");
    if (table.format == weights::DenseFormat::bf16) {
        embed(tokens, m, table.data, norm_w, out, paths, stream);
        return;
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    const dim3 grid(static_cast<unsigned>(m));
    dispatch_dense_format(table.format, "dense::embed(Dense): unsupported format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        if constexpr (k_fmt != weights::DenseFormat::bf16) {
            if constexpr (k_fmt == weights::DenseFormat::int4) {
                SEPPIA_CHECK(table.group_elems == 128 && table.scales != nullptr,
                             "dense::embed int4: requires group_elems == 128");
            }
            launch_dense(embed_quant_kernel<k_fmt>, grid, 256, 0, 1, false, use_pdl, stream, tokens,
                         table, norm_w, out);
        }
    });
}


}  // namespace seppia::kernels::dense
