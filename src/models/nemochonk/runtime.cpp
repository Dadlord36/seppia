#include "models/nemochonk/runtime.h"

#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/norm/norm.h"
#include "models/nemochonk/loader.h"
#include "models/nemochonk/runtime_kernels.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::nemochonk {
namespace {

constexpr int k_hidden = 3072;
constexpr int k_vocab = 262144;
constexpr int k_experts = 512;
constexpr int k_top_k = 10;
constexpr int k_gdp_channels = 16896;
constexpr int k_gdp_fused = 18528;
constexpr int k_gdp_heads = 24;
constexpr int k_gdp_value = 64;
constexpr int k_gdp_key = 128;
constexpr int k_dsa_heads = 16;
constexpr int k_dsa_head_dim = 256;
constexpr int k_dsa_index_dim = 128;
constexpr int k_dsa_topk = 2048;
constexpr float k_rms_eps = 1e-5f;
constexpr float k_dsa_eps = 1e-6f;
constexpr float k_clamp = 16.0f;
constexpr float k_max_forget = 0.1f;
constexpr float k_routed_scale = 3.16f;

__nv_bfloat16* bf16_data(cuda::DeviceBuffer& buffer) {
    return static_cast<__nv_bfloat16*>(buffer.data());
}

const __nv_bfloat16* bf16_data(const cuda::DeviceBuffer& buffer) {
    return static_cast<const __nv_bfloat16*>(buffer.data());
}

float* f32_data(cuda::DeviceBuffer& buffer) { return static_cast<float*>(buffer.data()); }

float host_bf16(uint16_t bits) { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }

}  // namespace

Engine::Engine(const std::filesystem::path& model_path, int max_ctx_tokens)
    : max_ctx_tokens_(max_ctx_tokens),
      file_(model_path),
      tokenizer_(text::Tokenizer::load(model_path)),
      stream_(cuda::OwnedStream::create()),
      blocks_(production_blocks()),
      host_router_(k_experts),
      selected_ids_(k_top_k),
      selected_weights_(k_top_k) {
    if (max_ctx_tokens_ <= 0) throw std::invalid_argument("nemochonk: context must be positive");
    load();
}

void Engine::ensure(cuda::DeviceBuffer& buffer, std::size_t bytes) {
    if (buffer.bytes() < bytes) buffer = cuda::DeviceBuffer(bytes);
}

void Engine::load() {
    const strata::Section& trunk = file_.sections()[1];
    ensure(buffers_.trunk, trunk.byte_length);
    buffers_.trunk.copy_from_host_async(trunk.data, trunk.byte_length, stream_.get());

    const strata::TensorInfo& table = file_.require("sq.e8p_tables");
    ensure(buffers_.e8p, table.byte_length);
    buffers_.e8p.copy_from_host_async(table.data, table.byte_length, stream_.get());
    const std::span<const std::byte> table_bytes(table.data, static_cast<std::size_t>(table.byte_length));

    std::vector<uint16_t> host_bf16_scalars;
    for (const strata::TensorInfo& descriptor : file_.tensors()) {
        if (descriptor.shape.size() != 1) continue;
        const auto codec = codec_from_name(descriptor.format);
        if (!codec) throw std::runtime_error("nemochonk: unsupported scalar codec " + descriptor.format);
        std::vector<float> values = seppia::models::nemochonk::decode(
            std::span<const std::byte>(descriptor.data, static_cast<std::size_t>(descriptor.byte_length)),
            *codec, 1, descriptor.shape[0], table_bytes);
        if (descriptor.fwht128 && *codec != Codec::mxfp4) fwht128(values);
        host_scalar_offsets_.emplace(descriptor.name, host_scalars_.size());
        host_scalars_.insert(host_scalars_.end(), values.begin(), values.end());
        for (const float value : values) host_bf16_scalars.push_back(seppia::f32_to_bf16(value));
    }
    ensure(buffers_.scalar, host_scalars_.size() * sizeof(float));
    buffers_.scalar.copy_from_host_async(host_scalars_.data(), host_scalars_.size() * sizeof(float),
                                         stream_.get());
    ensure(buffers_.scalar_bf16, host_bf16_scalars.size() * sizeof(uint16_t));
    buffers_.scalar_bf16.copy_from_host_async(host_bf16_scalars.data(),
                                               host_bf16_scalars.size() * sizeof(uint16_t), stream_.get());
    for (const auto& [name, offset] : host_scalar_offsets_) {
        scalars_.emplace(name, ScalarRef{static_cast<const float*>(buffers_.scalar.data()) + offset,
                                        host_scalars_.data() + offset,
                                        static_cast<const __nv_bfloat16*>(buffers_.scalar_bf16.data()) + offset});
    }

    for (const strata::TensorInfo& descriptor : file_.tensors()) {
        if (descriptor.shape.size() <= 1) continue;
        const TensorView view = load_tensor(descriptor);
        if (view.rows > std::numeric_limits<int>::max() || view.cols > std::numeric_limits<int>::max()) {
            throw std::runtime_error("nemochonk: matrix dimension exceeds int range");
        }
        const auto* base = static_cast<const uint8_t*>(buffers_.trunk.data());
        Matrix matrix{base + (descriptor.file_offset_bytes - trunk.file_offset_bytes), view.codec,
                      static_cast<int>(view.rows), static_cast<int>(view.cols),
                      descriptor.fwht128 && view.codec != Codec::mxfp4};
        matrices_.emplace(descriptor.name, matrix);
    }

    std::size_t max_dequant_bytes = 0;
    for (const auto& [name, matrix] : matrices_) {
        if (name == "tok_embeddings.weight" || name == "output.weight") continue;
        max_dequant_bytes = std::max(max_dequant_bytes,
                                     static_cast<std::size_t>(matrix.rows) * matrix.cols * sizeof(__nv_bfloat16));
    }
    ensure(buffers_.dequant, max_dequant_bytes);
    ensure(buffers_.blas_workspace, seppia::kernels::blas::k_default_workspace_bytes);
    ensure(buffers_.activation, k_gdp_fused * sizeof(__nv_bfloat16));
    ensure(buffers_.streams, 3 * k_hidden * sizeof(float));
    ensure(buffers_.embed, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.normed, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.shortcut, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.mixer, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.ffn_in, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.ffn_out, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.shared_out, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.routed_out, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.gdp_fused, k_gdp_fused * sizeof(__nv_bfloat16));
    ensure(buffers_.gdp_co, k_gdp_channels * sizeof(__nv_bfloat16));
    ensure(buffers_.gdp_beta, k_gdp_heads * 3 * sizeof(float));
    ensure(buffers_.gdp_decay, k_gdp_heads * sizeof(float));
    ensure(buffers_.gdp_out, k_gdp_heads * k_gdp_value * sizeof(__nv_bfloat16));
    ensure(buffers_.gdp_onorm, k_gdp_heads * k_gdp_value * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_q, k_dsa_heads * k_dsa_head_dim * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_k, k_dsa_head_dim * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_v, k_dsa_head_dim * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_o, k_dsa_heads * k_dsa_head_dim * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_idx_k, k_dsa_index_dim * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_idx_k_norm, k_dsa_index_dim * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_idx_qin, k_hidden * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_idx_q, 4 * k_dsa_index_dim * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_idx_w, 4 * sizeof(__nv_bfloat16));
    ensure(buffers_.dsa_indices, k_dsa_topk * sizeof(int32_t));
    ensure(buffers_.router, k_experts * sizeof(float));
    ensure(buffers_.latent, 768 * sizeof(__nv_bfloat16));
    ensure(buffers_.hidden, 4096 * sizeof(__nv_bfloat16));
    ensure(buffers_.expert_out, 768 * sizeof(__nv_bfloat16));
    ensure(buffers_.expert_acc, 768 * sizeof(float));
    ensure(buffers_.zroute, 768 * sizeof(__nv_bfloat16));
    ensure(buffers_.znorm, 768 * sizeof(__nv_bfloat16));
    ensure(buffers_.shared_inter, 4096 * sizeof(__nv_bfloat16));
    ensure(buffers_.dense_inter, 12288 * sizeof(__nv_bfloat16));
    ensure(buffers_.logits, k_vocab * sizeof(float));
    ensure(buffers_.argmax, sizeof(int32_t));
    const auto head_bytes = seppia::kernels::head::workspace_bytes(1);
    ensure(buffers_.head_scratch, head_bytes.scratch_bytes);
    ensure(buffers_.head_counters, head_bytes.counter_bytes);

    std::size_t max_expert_bytes = 0;
    for (const strata::ExpertInfo& expert : file_.experts()) {
        max_expert_bytes = std::max<std::size_t>(max_expert_bytes, expert.body_bytes);
    }
    ensure(buffers_.expert_slab, max_expert_bytes);

    const Matrix& output = require_matrix("output.weight");
    ensure(buffers_.output, static_cast<std::size_t>(output.rows) * output.cols * sizeof(__nv_bfloat16));
    kernels::dequantize_matrix(output.packed, static_cast<uint8_t>(output.codec), output.rows, output.cols,
                               output.fwht, static_cast<const uint8_t*>(buffers_.e8p.data()), bf16_data(buffers_.output), stream_.get());

    gdp_states_.resize(32);
    for (GdpState& state : gdp_states_) {
        ensure(state.conv, 3 * k_gdp_channels * sizeof(__nv_bfloat16));
        ensure(state.ssm, k_gdp_heads * k_gdp_value * k_gdp_key * sizeof(float));
        state.conv.zero_async(stream_.get());
        state.ssm.zero_async(stream_.get());
    }
    dsa_states_.resize(8);
    for (DsaState& state : dsa_states_) {
        ensure(state.k, static_cast<std::size_t>(max_ctx_tokens_) * k_dsa_head_dim * sizeof(__nv_bfloat16));
        ensure(state.v, static_cast<std::size_t>(max_ctx_tokens_) * k_dsa_head_dim * sizeof(__nv_bfloat16));
        ensure(state.idx, static_cast<std::size_t>(max_ctx_tokens_) * k_dsa_index_dim * sizeof(__nv_bfloat16));
        state.k.zero_async(stream_.get());
        state.v.zero_async(stream_.get());
        state.idx.zero_async(stream_.get());
    }
    cuda::sync_download(stream_.get());
    perf::state().note("nemochonk_host_router",
                       "host router top-k and mapped expert slab fetches are temporary reference paths");
    perf::state().note("nemochonk_pageable_h2d",
                       "mapped pack expert slabs use pageable host-to-device copies");
    if (max_ctx_tokens_ > k_dsa_topk) {
        perf::state().note("nemochonk_host_dsa_topk",
                           "host DSA indexer top-k is required beyond 2048 tokens");
    }
}

uint64_t Engine::model_hash() const noexcept {
    uint64_t hash = math::k_fnv1a64_offset;
    for (const strata::Section& section : file_.sections()) {
        hash = math::fnv1a64(section.sha256.data(), section.sha256.size(), hash);
    }
    return hash;
}

std::size_t Engine::weight_reserve_bytes() const noexcept {
    return buffers_.trunk.bytes() + buffers_.output.bytes() + buffers_.dequant.bytes() +
           buffers_.blas_workspace.bytes() + buffers_.expert_slab.bytes() + buffers_.scalar.bytes() +
           buffers_.scalar_bf16.bytes() + buffers_.e8p.bytes();
}

const Matrix& Engine::require_matrix(std::string_view name) const {
    const auto it = matrices_.find(name);
    if (it == matrices_.end()) throw std::runtime_error("nemochonk: missing matrix " + std::string(name));
    return it->second;
}

const float* Engine::scalar(std::string_view name) const {
    const auto it = scalars_.find(name);
    if (it == scalars_.end()) throw std::runtime_error("nemochonk: missing scalar " + std::string(name));
    return it->second.device;
}

const __nv_bfloat16* Engine::scalar_bf16(std::string_view name) const {
    const auto it = scalars_.find(name);
    if (it == scalars_.end()) throw std::runtime_error("nemochonk: missing scalar " + std::string(name));
    return it->second.device_bf16;
}

const __nv_bfloat16* Engine::optional_scalar_bf16(std::string_view name) const {
    const auto it = scalars_.find(name);
    return it == scalars_.end() ? nullptr : it->second.device_bf16;
}

const float* Engine::host_scalar(std::string_view name) const {
    const auto it = scalars_.find(name);
    return it == scalars_.end() ? nullptr : it->second.host;
}

std::string Engine::layer_name(int logical_id, std::string_view suffix) const {
    return "layers." + std::to_string(logical_id) + "." + std::string(suffix);
}

const __nv_bfloat16* Engine::prepare_input(const __nv_bfloat16* input, int count, bool relu2,
                                            bool fwht) {
    if (!relu2 && !fwht) return input;
    ensure(buffers_.activation, static_cast<std::size_t>(count) * sizeof(__nv_bfloat16));
    auto* output = bf16_data(buffers_.activation);
    CUDA_CHECK(cudaMemcpyAsync(output, input, static_cast<std::size_t>(count) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    if (relu2) kernels::relu2_clamp(output, count, k_clamp, stream_.get());
    if (fwht) kernels::fwht128(output, count, stream_.get());
    return output;
}

const __nv_bfloat16* Engine::dequantize(const Matrix& matrix) {
    if (matrix.codec == Codec::bf16 && !matrix.fwht) {
        return reinterpret_cast<const __nv_bfloat16*>(matrix.packed);
    }
    ensure(buffers_.dequant, static_cast<std::size_t>(matrix.rows) * matrix.cols * sizeof(__nv_bfloat16));
    auto* output = bf16_data(buffers_.dequant);
    kernels::dequantize_matrix(matrix.packed, static_cast<uint8_t>(matrix.codec), matrix.rows, matrix.cols,
                               matrix.fwht, static_cast<const uint8_t*>(buffers_.e8p.data()), output, stream_.get());
    return output;
}

void Engine::linear(const Matrix& matrix, const __nv_bfloat16* input, void* output, bool output_f32,
                    bool relu2, bool fwht_input) {
    const __nv_bfloat16* prepared = prepare_input(input, matrix.cols, relu2, fwht_input);
    const __nv_bfloat16* weight = dequantize(matrix);
    seppia::kernels::blas::bf16_gemm(prepared, matrix.cols, weight, matrix.cols, output, matrix.rows, output_f32,
                             1, matrix.rows, matrix.cols, buffers_.blas_workspace.data(),
                             buffers_.blas_workspace.bytes(), stream_.get(), gpu::PrefillGemmPath::heuristic, 0);
}

void Engine::wide_read(std::string_view read_name, std::string_view norm_name, __nv_bfloat16* out) {
    kernels::wide_read(f32_data(buffers_.streams), scalar(read_name), scalar_bf16(norm_name), out, k_hidden,
                       k_rms_eps, stream_.get());
}

void Engine::wide_write(const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                        std::string_view write_name, std::string_view ret_name) {
    kernels::wide_write(f32_data(buffers_.streams), update, extra_update, scalar(write_name), scalar(ret_name),
                        k_max_forget, k_hidden, stream_.get());
}

void Engine::rms_norm(const __nv_bfloat16* input, int count, std::string_view norm_name,
                      __nv_bfloat16* out, float eps) {
    seppia::kernels::norm::rms_norm(input, optional_scalar_bf16(norm_name), 1, count, eps, out, stream_.get());
}

void Engine::layer_norm(const __nv_bfloat16* input, int count, std::string_view norm_name,
                        std::string_view bias_name, __nv_bfloat16* out, float eps) {
    kernels::layer_norm_float(input, scalar_bf16(norm_name), scalar_bf16(bias_name), count, eps, out,
                              stream_.get());
}

void Engine::activation_relu2(__nv_bfloat16* values, int count) {
    kernels::relu2_clamp(values, count, k_clamp, stream_.get());
}

void Engine::run_mixer(const BlockDesc& block) {
    if (block.mixer == MixerKind::none) return;
    wide_read(layer_name(block.logical_id, "attention_connection.reader.read_logit"),
              layer_name(block.logical_id, "attention_norm.weight"), bf16_data(buffers_.normed));
    if (block.mixer == MixerKind::gdp_p3) {
        run_gdp(block);
    } else {
        run_dsa(block);
    }
    wide_write(bf16_data(buffers_.mixer), nullptr,
               layer_name(block.logical_id, "attention_connection.writer.write_logit"),
               layer_name(block.logical_id, "attention_connection.writer.discount.retention_logit"));
}

void Engine::run_gdp(const BlockDesc& block) {
    GdpState& state = gdp_states_.at(static_cast<std::size_t>(block.mixer_slot));
    const std::string prefix = layer_name(block.logical_id, "attention.");
    linear(require_matrix(prefix + "w_gdp_in.weight"), bf16_data(buffers_.normed),
           bf16_data(buffers_.gdp_fused), false);
    const Matrix& conv = require_matrix(prefix + "w_conv1d.weight");
    const __nv_bfloat16* conv_weight = dequantize(conv);
    kernels::gdp_conv(bf16_data(buffers_.gdp_fused), conv_weight, bf16_data(state.conv),
                      bf16_data(buffers_.gdp_co), k_gdp_channels, stream_.get());
    kernels::gdp_params(bf16_data(buffers_.gdp_fused), scalar(prefix + "decay.A_log"),
                        scalar(prefix + "decay.dt_bias"), f32_data(buffers_.gdp_beta),
                        f32_data(buffers_.gdp_decay), stream_.get());
    kernels::gdp_recurrence(bf16_data(buffers_.gdp_fused), bf16_data(buffers_.gdp_co),
                            bf16_data(buffers_.gdp_co) + k_gdp_heads * k_gdp_key,
                            f32_data(buffers_.gdp_beta), f32_data(buffers_.gdp_decay), f32_data(state.ssm),
                            bf16_data(buffers_.gdp_out), k_dsa_eps, stream_.get());
    kernels::gdp_post(bf16_data(buffers_.gdp_fused), bf16_data(buffers_.gdp_out),
                      scalar_bf16(prefix + "o_norm.weight"), bf16_data(buffers_.gdp_onorm), stream_.get());
    linear(require_matrix(prefix + "wo.weight"), bf16_data(buffers_.gdp_onorm), bf16_data(buffers_.mixer),
           false);
}

void Engine::select_dsa_indices(const BlockDesc& block) {
    DsaState& state = dsa_states_.at(static_cast<std::size_t>(block.mixer_slot));
    const std::string prefix = layer_name(block.logical_id, "attention.");
    layer_norm(bf16_data(buffers_.normed), k_hidden, prefix + "indexer.q_input_norm.weight",
               prefix + "indexer.q_input_norm.bias", bf16_data(buffers_.dsa_idx_qin), k_dsa_eps);
    linear(require_matrix(prefix + "indexer.wq_b.weight"), bf16_data(buffers_.dsa_idx_qin),
           bf16_data(buffers_.dsa_idx_q), false);
    linear(require_matrix(prefix + "indexer.weights_proj.weight"), bf16_data(buffers_.normed),
           bf16_data(buffers_.dsa_idx_w), false);

    const int count = position_ + 1;
    host_dsa_q_.resize(4 * k_dsa_index_dim);
    host_dsa_w_.resize(4);
    host_dsa_idx_.resize(static_cast<std::size_t>(count) * k_dsa_index_dim);
    CUDA_CHECK(cudaMemcpyAsync(host_dsa_q_.data(), bf16_data(buffers_.dsa_idx_q),
                               host_dsa_q_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(host_dsa_w_.data(), bf16_data(buffers_.dsa_idx_w),
                               host_dsa_w_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(host_dsa_idx_.data(), bf16_data(state.idx),
                               host_dsa_idx_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());

    host_dsa_scored_.clear();
    auto& scored = host_dsa_scored_;
    scored.reserve(static_cast<std::size_t>(count));
    for (int key = 0; key < count; ++key) {
        float score = 0.0f;
        for (int head = 0; head < 4; ++head) {
            float product = 0.0f;
            for (int d = 0; d < k_dsa_index_dim; ++d) {
                product += host_bf16(host_dsa_q_[head * k_dsa_index_dim + d]) *
                           host_bf16(host_dsa_idx_[static_cast<std::size_t>(key) * k_dsa_index_dim + d]);
            }
            score += (product > 0.0f ? product : 0.0f) * host_bf16(host_dsa_w_[head]);
        }
        scored.emplace_back(score, key);
    }
    const auto compare = [](const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) return lhs.first > rhs.first;
        return lhs.second < rhs.second;
    };
    std::partial_sort(scored.begin(), scored.begin() + k_dsa_topk, scored.end(), compare);
    host_dsa_indices_.resize(k_dsa_topk);
    for (int i = 0; i < k_dsa_topk; ++i) host_dsa_indices_[i] = scored[i].second;
    std::sort(host_dsa_indices_.begin(), host_dsa_indices_.end());
    ensure(buffers_.dsa_indices, k_dsa_topk * sizeof(int32_t));
    buffers_.dsa_indices.copy_from_host_async(host_dsa_indices_.data(), k_dsa_topk * sizeof(int32_t),
                                              stream_.get());
}

void Engine::run_dsa(const BlockDesc& block) {
    DsaState& state = dsa_states_.at(static_cast<std::size_t>(block.mixer_slot));
    const std::string prefix = layer_name(block.logical_id, "attention.");
    linear(require_matrix(prefix + "wq.weight"), bf16_data(buffers_.normed), bf16_data(buffers_.dsa_q),
           false);
    linear(require_matrix(prefix + "wk.weight"), bf16_data(buffers_.normed), bf16_data(buffers_.dsa_k),
           false);
    linear(require_matrix(prefix + "wv.weight"), bf16_data(buffers_.normed), bf16_data(buffers_.dsa_v),
           false);
    CUDA_CHECK(cudaMemcpyAsync(bf16_data(state.k) + static_cast<std::size_t>(position_) * k_dsa_head_dim,
                               bf16_data(buffers_.dsa_k), k_dsa_head_dim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(bf16_data(state.v) + static_cast<std::size_t>(position_) * k_dsa_head_dim,
                               bf16_data(buffers_.dsa_v), k_dsa_head_dim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream_.get()));

    linear(require_matrix(prefix + "indexer.wk.weight"), bf16_data(buffers_.normed),
           bf16_data(buffers_.dsa_idx_k), false);
    layer_norm(bf16_data(buffers_.dsa_idx_k), k_dsa_index_dim,
               prefix + "indexer.k_norm.weight", prefix + "indexer.k_norm.bias",
               bf16_data(buffers_.dsa_idx_k_norm), k_dsa_eps);
    CUDA_CHECK(cudaMemcpyAsync(bf16_data(state.idx) + static_cast<std::size_t>(position_) * k_dsa_index_dim,
                               bf16_data(buffers_.dsa_idx_k_norm), k_dsa_index_dim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    const int count = position_ + 1;
    const int32_t* indices = nullptr;
    int attention_count = count;
    if (count > k_dsa_topk) {
        select_dsa_indices(block);
        indices = static_cast<const int32_t*>(buffers_.dsa_indices.data());
        attention_count = k_dsa_topk;
    }
    kernels::dsa_attention(bf16_data(buffers_.dsa_q), bf16_data(state.k), bf16_data(state.v), indices,
                           attention_count, bf16_data(buffers_.dsa_o), stream_.get());
    linear(require_matrix(prefix + "wo.weight"), bf16_data(buffers_.dsa_o), bf16_data(buffers_.mixer),
           false);
}

void Engine::run_dense(const BlockDesc& block) {
    const std::string layer_prefix = layer_name(block.logical_id, "");
    const std::string ffn_prefix = layer_name(block.logical_id, "ffn.");
    wide_read(layer_prefix + "ffn_connection.reader.read_logit", layer_prefix + "ffn_norm.weight",
              bf16_data(buffers_.ffn_in));
    linear(require_matrix(ffn_prefix + "ffn.w1.weight"), bf16_data(buffers_.ffn_in),
           bf16_data(buffers_.dense_inter), false);
    activation_relu2(bf16_data(buffers_.dense_inter), 12288);
    const Matrix& w2 = require_matrix(ffn_prefix + "ffn.w2.weight");
    linear(w2, bf16_data(buffers_.dense_inter), bf16_data(buffers_.ffn_out), false, false);
    wide_write(bf16_data(buffers_.ffn_out), nullptr, layer_prefix + "ffn_connection.writer.write_logit",
               layer_prefix + "ffn_connection.writer.discount.retention_logit");
}

void Engine::route(const BlockDesc& block) {
    CUDA_CHECK(cudaMemcpyAsync(host_router_.data(), buffers_.router.data(), k_experts * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
    const float* bias = host_scalar(layer_name(block.logical_id, "router_biases"));
    std::array<float, k_experts> scores{};
    std::array<bool, k_experts> used{};
    for (int e = 0; e < k_experts; ++e) {
        const float b = bias != nullptr ? bias[e] : 0.0f;
        scores[static_cast<std::size_t>(e)] = 1.0f / (1.0f + std::exp(-host_router_[e])) + b;
    }
    float sum = 0.0f;
    for (int k = 0; k < k_top_k; ++k) {
        int best = -1;
        for (int e = 0; e < k_experts; ++e) {
            if (used[static_cast<std::size_t>(e)]) continue;
            const int candidate = static_cast<std::size_t>(e);
            if (best < 0 || scores[candidate] > scores[static_cast<std::size_t>(best)] ||
                (scores[candidate] == scores[static_cast<std::size_t>(best)] && e < best)) {
                best = e;
            }
        }
        used[static_cast<std::size_t>(best)] = true;
        selected_ids_[k] = best;
        selected_weights_[k] = 1.0f / (1.0f + std::exp(-host_router_[best]));
        sum += selected_weights_[k];
    }
    const float scale = sum > 0.0f ? k_routed_scale / (sum + 1e-20f) : 0.0f;
    for (float& weight : selected_weights_) weight *= scale;
}

void Engine::run_experts(const BlockDesc& block) {
    CUDA_CHECK(cudaMemsetAsync(buffers_.expert_acc.data(), 0, 768 * sizeof(float), stream_.get()));
    for (int k = 0; k < k_top_k; ++k) {
        const strata::ExpertInfo& expert =
            file_.experts().at(static_cast<std::size_t>(block.ffn_slot * k_experts + selected_ids_[k]));
        ensure(buffers_.expert_slab, expert.body_bytes);
        buffers_.expert_slab.copy_from_host_async(
            file_.mapped_file()->data() + expert.file_offset_bytes, expert.body_bytes, stream_.get());
        const auto w1_codec = codec_from_wire_id(expert.w1_codec_id);
        const auto w2_codec = codec_from_wire_id(expert.w2_codec_id);
        if (!w1_codec || !w2_codec) throw std::runtime_error("nemochonk: unsupported expert codec");
        Matrix w1{static_cast<const uint8_t*>(buffers_.expert_slab.data()), *w1_codec, 4096, 768, false};
        linear(w1, bf16_data(buffers_.latent), bf16_data(buffers_.hidden), false, false,
               (expert.flags & 1) != 0 && *w1_codec != Codec::mxfp4);
        activation_relu2(bf16_data(buffers_.hidden), 4096);
        Matrix w2{static_cast<const uint8_t*>(buffers_.expert_slab.data()) + expert.w2_offset_bytes,
                  *w2_codec, 768, 4096, false};
        linear(w2, bf16_data(buffers_.hidden), bf16_data(buffers_.expert_out), false, false,
               (expert.flags & 2) != 0 && *w2_codec != Codec::mxfp4);
        kernels::weighted_accumulate(f32_data(buffers_.expert_acc), bf16_data(buffers_.expert_out),
                                     selected_weights_[k], 768, stream_.get());
    }
    seppia::kernels::norm::f32_to_bf16(f32_data(buffers_.expert_acc), bf16_data(buffers_.zroute), 768,
                                       stream_.get());
    rms_norm(bf16_data(buffers_.zroute), 768,
             layer_name(block.logical_id, "routed_expert_norm.weight"), bf16_data(buffers_.znorm),
             k_rms_eps);
    linear(require_matrix(layer_name(block.logical_id, "routed_expert_up_proj.weight")),
           bf16_data(buffers_.znorm), bf16_data(buffers_.routed_out), false);
}

void Engine::run_moe(const BlockDesc& block) {
    const std::string prefix = layer_name(block.logical_id, "");
    wide_read(prefix + "shortcut_moe_reader.read_logit", prefix + "shortcut_moe_pre_norm.weight",
              bf16_data(buffers_.shortcut));
    linear(require_matrix(prefix + "gate.weight"), bf16_data(buffers_.shortcut), buffers_.router.data(),
           true);
    route(block);
    linear(require_matrix(prefix + "routed_expert_down_proj.weight"), bf16_data(buffers_.shortcut),
           bf16_data(buffers_.latent), false);
    run_experts(block);
    run_mixer(block);
    wide_read(prefix + "ffn_connection.reader.read_logit", prefix + "ffn_norm.weight",
              bf16_data(buffers_.ffn_in));
    linear(require_matrix(prefix + "shared_experts.w1.weight"), bf16_data(buffers_.ffn_in),
           bf16_data(buffers_.shared_inter), false);
    activation_relu2(bf16_data(buffers_.shared_inter), 4096);
    const Matrix& w2 = require_matrix(prefix + "shared_experts.w2.weight");
    linear(w2, bf16_data(buffers_.shared_inter), bf16_data(buffers_.shared_out), false, false);
    wide_write(bf16_data(buffers_.routed_out), bf16_data(buffers_.shared_out),
               prefix + "ffn_connection.writer.write_logit",
               prefix + "ffn_connection.writer.discount.retention_logit");
}

void Engine::run_block(const BlockDesc& block) {
    if (block.ffn == FfnKind::shortcut_moe) {
        run_moe(block);
        return;
    }
    run_mixer(block);
    if (block.ffn == FfnKind::dense_relu2) run_dense(block);
}

void Engine::forward_token(int32_t token) {
    if (token < 0 || token >= k_vocab) throw std::out_of_range("nemochonk: token id out of range");
    if (position_ >= max_ctx_tokens_) throw std::runtime_error("nemochonk: context limit exceeded");
    const Matrix& embedding = require_matrix("tok_embeddings.weight");
    kernels::embed_row(embedding.packed, static_cast<uint8_t>(embedding.codec), token, embedding.cols,
                       embedding.rows, embedding.fwht, static_cast<const uint8_t*>(buffers_.e8p.data()),
                       bf16_data(buffers_.embed), stream_.get());
    kernels::embed_wide(bf16_data(buffers_.embed), f32_data(buffers_.streams), k_hidden, stream_.get());
    for (const BlockDesc& block : blocks_) run_block(block);
    wide_read("wide_residual_readout.read_logit", "norm.weight", bf16_data(buffers_.ffn_in));
    Matrix output = require_matrix("output.weight");
    output.packed = static_cast<const uint8_t*>(buffers_.output.data());
    output.codec = Codec::bf16;
    output.fwht = false;
    linear(output, bf16_data(buffers_.ffn_in), buffers_.logits.data(), true);
    ++position_;
}

int32_t Engine::read_argmax() {
    CUDA_CHECK(cudaMemcpyAsync(&host_argmax_, buffers_.argmax.data(), sizeof(host_argmax_),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
    return host_argmax_;
}

int32_t Engine::argmax() {
    const seppia::kernels::head::Workspace workspace{
        buffers_.head_scratch.data(), buffers_.head_scratch.bytes(),
        static_cast<uint32_t*>(buffers_.head_counters.data()), buffers_.head_counters.bytes()};
    seppia::kernels::head::argmax(static_cast<const float*>(buffers_.logits.data()), 1, k_vocab, k_vocab,
                                  static_cast<int32_t*>(buffers_.argmax.data()), workspace, stream_.get());
    return read_argmax();
}

int32_t Engine::sample(const seppia::kernels::head::SamplingParams& params,
                       seppia::kernels::head::SamplerRng& rng) {
    const seppia::kernels::head::Workspace workspace{
        buffers_.head_scratch.data(), buffers_.head_scratch.bytes(),
        static_cast<uint32_t*>(buffers_.head_counters.data()), buffers_.head_counters.bytes()};
    seppia::kernels::head::sample(static_cast<const float*>(buffers_.logits.data()), 1, k_vocab, k_vocab,
                                  params, rng, static_cast<int32_t*>(buffers_.argmax.data()), workspace,
                                  stream_.get());
    return read_argmax();
}

void Engine::reset() {
    position_ = 0;
    for (GdpState& state : gdp_states_) {
        state.conv.zero_async(stream_.get());
        state.ssm.zero_async(stream_.get());
    }
    for (DsaState& state : dsa_states_) {
        state.k.zero_async(stream_.get());
        state.v.zero_async(stream_.get());
        state.idx.zero_async(stream_.get());
    }
    buffers_.streams.zero_async(stream_.get());
    buffers_.logits.zero_async(stream_.get());
    cuda::sync_download(stream_.get());
}

void Engine::reset_context(int tokens) {
    if (tokens <= 0) throw std::invalid_argument("nemochonk: context must be positive");
    cuda::sync_download(stream_.get());
    max_ctx_tokens_ = tokens;
    for (DsaState& state : dsa_states_) {
        ensure(state.k, static_cast<std::size_t>(tokens) * k_dsa_head_dim * sizeof(__nv_bfloat16));
        ensure(state.v, static_cast<std::size_t>(tokens) * k_dsa_head_dim * sizeof(__nv_bfloat16));
        ensure(state.idx, static_cast<std::size_t>(tokens) * k_dsa_index_dim * sizeof(__nv_bfloat16));
    }
    reset();
}

std::string Engine::decode(int32_t token) const {
    return tokenizer_.decode(std::span<const int32_t>(&token, 1));
}

}  // namespace seppia::models::nemochonk
