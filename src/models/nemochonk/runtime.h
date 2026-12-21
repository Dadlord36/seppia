#pragma once

#include "core/memory.h"
#include "core/strata.h"
#include "core/string_map.h"
#include "core/stream.h"
#include "kernels/head/head.h"
#include "models/nemochonk/codec.h"
#include "models/nemochonk/topology.h"
#include "text/tokenizer.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::nemochonk {

struct Matrix {
    const uint8_t* packed = nullptr;
    Codec codec = Codec::f32;
    int rows = 0;
    int cols = 0;
    bool fwht = false;
};

struct ScalarRef {
    const float* device = nullptr;
    const float* host = nullptr;
    const __nv_bfloat16* device_bf16 = nullptr;
};

struct GdpState {
    cuda::DeviceBuffer conv;
    cuda::DeviceBuffer ssm;
};

struct DsaState {
    cuda::DeviceBuffer k;
    cuda::DeviceBuffer v;
    cuda::DeviceBuffer idx;
};

struct RuntimeBuffers {
    cuda::DeviceBuffer trunk;
    cuda::DeviceBuffer scalar;
    cuda::DeviceBuffer scalar_bf16;
    cuda::DeviceBuffer e8p;
    cuda::DeviceBuffer dequant;
    cuda::DeviceBuffer blas_workspace;
    cuda::DeviceBuffer activation;
    cuda::DeviceBuffer streams;
    cuda::DeviceBuffer embed;
    cuda::DeviceBuffer normed;
    cuda::DeviceBuffer shortcut;
    cuda::DeviceBuffer mixer;
    cuda::DeviceBuffer ffn_in;
    cuda::DeviceBuffer ffn_out;
    cuda::DeviceBuffer shared_out;
    cuda::DeviceBuffer routed_out;
    cuda::DeviceBuffer gdp_fused;
    cuda::DeviceBuffer gdp_co;
    cuda::DeviceBuffer gdp_beta;
    cuda::DeviceBuffer gdp_decay;
    cuda::DeviceBuffer gdp_out;
    cuda::DeviceBuffer gdp_onorm;
    cuda::DeviceBuffer dsa_q;
    cuda::DeviceBuffer dsa_k;
    cuda::DeviceBuffer dsa_v;
    cuda::DeviceBuffer dsa_o;
    cuda::DeviceBuffer dsa_idx_k;
    cuda::DeviceBuffer dsa_idx_k_norm;
    cuda::DeviceBuffer dsa_idx_qin;
    cuda::DeviceBuffer dsa_idx_q;
    cuda::DeviceBuffer dsa_idx_w;
    cuda::DeviceBuffer dsa_indices;
    cuda::DeviceBuffer router;
    cuda::DeviceBuffer latent;
    cuda::DeviceBuffer hidden;
    cuda::DeviceBuffer expert_out;
    cuda::DeviceBuffer expert_acc;
    cuda::DeviceBuffer zroute;
    cuda::DeviceBuffer znorm;
    cuda::DeviceBuffer shared_inter;
    cuda::DeviceBuffer dense_inter;
    cuda::DeviceBuffer logits;
    cuda::DeviceBuffer expert_slab;
    cuda::DeviceBuffer output;
    cuda::DeviceBuffer argmax;
    cuda::DeviceBuffer head_scratch;
    cuda::DeviceBuffer head_counters;
};

class Engine {
  public:
    Engine(const std::filesystem::path& model_path, int max_ctx_tokens);

    void forward_token(int32_t token);
    int32_t argmax();
    int32_t sample(const seppia::kernels::head::SamplingParams& params,
                   seppia::kernels::head::SamplerRng& rng);
    std::string decode(int32_t token) const;
    const text::Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    int position() const noexcept { return position_; }
    int max_ctx_tokens() const noexcept { return max_ctx_tokens_; }
    uint64_t model_hash() const noexcept;
    std::size_t weight_reserve_bytes() const noexcept;
    Stream stream() const noexcept { return stream_.get(); }
    const float* logits_dev() const noexcept {
        return static_cast<const float*>(buffers_.logits.data());
    }
    void reset();
    void reset_context(int tokens);

  private:
    void load();
    const Matrix& require_matrix(std::string_view name) const;
    const float* scalar(std::string_view name) const;
    const __nv_bfloat16* scalar_bf16(std::string_view name) const;
    const __nv_bfloat16* optional_scalar_bf16(std::string_view name) const;
    const float* host_scalar(std::string_view name) const;
    std::string layer_name(int logical_id, std::string_view suffix) const;

    void ensure(cuda::DeviceBuffer& buffer, std::size_t bytes);
    const __nv_bfloat16* prepare_input(const __nv_bfloat16* input, int count, bool relu2,
                                       bool fwht);
    const __nv_bfloat16* dequantize(const Matrix& matrix);
    void linear(const Matrix& matrix, const __nv_bfloat16* input, void* output, bool output_f32,
                bool relu2 = false, bool fwht_input = false);
    void wide_read(std::string_view read_name, std::string_view norm_name, __nv_bfloat16* out);
    void wide_write(const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                    std::string_view write_name, std::string_view ret_name);
    void rms_norm(const __nv_bfloat16* input, int count, std::string_view norm_name,
                  __nv_bfloat16* out, float eps);
    void layer_norm(const __nv_bfloat16* input, int count, std::string_view norm_name,
                    std::string_view bias_name, __nv_bfloat16* out, float eps);
    void activation_relu2(__nv_bfloat16* values, int count);

    void run_block(const BlockDesc& block);
    void run_mixer(const BlockDesc& block);
    void run_gdp(const BlockDesc& block);
    void run_dsa(const BlockDesc& block);
    void select_dsa_indices(const BlockDesc& block);
    void run_dense(const BlockDesc& block);
    void run_moe(const BlockDesc& block);
    void route(const BlockDesc& block);
    void run_experts(const BlockDesc& block);
    int32_t read_argmax();

    int max_ctx_tokens_ = 0;
    int position_ = 0;
    strata::File file_;
    text::Tokenizer tokenizer_;
    cuda::OwnedStream stream_;
    RuntimeBuffers buffers_;
    std::vector<BlockDesc> blocks_;
    std::vector<GdpState> gdp_states_;
    std::vector<DsaState> dsa_states_;
    StringMap<Matrix> matrices_;
    StringMap<ScalarRef> scalars_;
    StringMap<std::size_t> host_scalar_offsets_;
    std::vector<float> host_scalars_;
    std::vector<float> host_router_;
    std::vector<int32_t> selected_ids_;
    std::vector<float> selected_weights_;
    std::vector<uint16_t> host_dsa_q_;
    std::vector<uint16_t> host_dsa_w_;
    std::vector<uint16_t> host_dsa_idx_;
    std::vector<std::pair<float, int32_t>> host_dsa_scored_;
    std::vector<int32_t> host_dsa_indices_;
    int32_t host_argmax_ = 0;
};

}  // namespace seppia::models::nemochonk
