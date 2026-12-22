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
#include <cstdio>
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
constexpr int k_max_linear_cols = 12288;
constexpr int k_expert_hidden = 4096;
constexpr int k_expert_latent = 768;
constexpr int k_gdp_heads = 24;
constexpr int k_gdp_value = 64;
constexpr int k_gdp_key = 128;
constexpr int k_dsa_heads = 16;
constexpr int k_dsa_head_dim = 256;
constexpr int k_dsa_index_dim = 128;
constexpr int k_dsa_topk = 2048;
constexpr float k_dsa_index_scale = 0.04419417382415922f;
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

bool use_codec_gemv(Codec codec) {
    switch (codec) {
        case Codec::s2_k:
        case Codec::s3_k:
        case Codec::s4_k:
        case Codec::s5_k:
        case Codec::s6_k:
        case Codec::s2_e8p:
        case Codec::s8_k:
        case Codec::mxfp4:
            return true;
        default:
            return false;
    }
}

}  // namespace

Engine::Engine(const std::filesystem::path& model_path, int max_ctx_tokens,
               std::filesystem::path profile_json, bool full_bf16_trunk)
    : max_ctx_tokens_(max_ctx_tokens),
      full_bf16_trunk_enabled_(full_bf16_trunk),
      profiler_(std::move(profile_json)),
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

Engine::~Engine() { write_profile(); }

void Engine::ensure(cuda::DeviceBuffer& buffer, std::size_t bytes) {
    if (buffer.bytes() < bytes) buffer = cuda::DeviceBuffer(bytes);
}

void Engine::load() {
    Profiler::Scope profile_scope(profiler_, "load");
    perf::Range profile_range("nemochonk::load", profiler_.enabled());
    const strata::Section& trunk = file_.sections()[1];
    if (!full_bf16_trunk_enabled_) {
        ensure(buffers_.trunk, trunk.byte_length);
        buffers_.trunk.copy_from_host_async(trunk.data, trunk.byte_length, stream_.get());
        profiler_.add_transfer(TransferKind::h2d, trunk.byte_length);
    }

    const strata::TensorInfo& table = file_.require("sq.e8p_tables");
    ensure(buffers_.e8p, table.byte_length);
    buffers_.e8p.copy_from_host_async(table.data, table.byte_length, stream_.get());
    profiler_.add_transfer(TransferKind::h2d, table.byte_length);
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
    profiler_.add_transfer(TransferKind::h2d, host_scalars_.size() * sizeof(float));
    ensure(buffers_.scalar_bf16, host_bf16_scalars.size() * sizeof(uint16_t));
    buffers_.scalar_bf16.copy_from_host_async(host_bf16_scalars.data(),
                                               host_bf16_scalars.size() * sizeof(uint16_t), stream_.get());
    profiler_.add_transfer(TransferKind::h2d, host_bf16_scalars.size() * sizeof(uint16_t));
    for (const auto& [name, offset] : host_scalar_offsets_) {
        scalars_.emplace(name, ScalarRef{static_cast<const float*>(buffers_.scalar.data()) + offset,
                                        host_scalars_.data() + offset,
                                        static_cast<const __nv_bfloat16*>(buffers_.scalar_bf16.data()) + offset});
    }

    for (const strata::TensorInfo& descriptor : file_.tensors()) {
        if (descriptor.shape.size() <= 1 || descriptor.name.starts_with("sq.")) continue;
        const TensorView view = load_tensor(descriptor);
        if (view.rows > std::numeric_limits<int>::max() || view.cols > std::numeric_limits<int>::max()) {
            throw std::runtime_error("nemochonk: matrix dimension exceeds int range");
        }
        const uint8_t* base = full_bf16_trunk_enabled_
                                  ? reinterpret_cast<const uint8_t*>(trunk.data)
                                  : static_cast<const uint8_t*>(buffers_.trunk.data());
        Matrix matrix{base + (descriptor.file_offset_bytes - trunk.file_offset_bytes), view.codec,
                      static_cast<int>(view.rows), static_cast<int>(view.cols),
                      descriptor.fwht128 && view.codec != Codec::mxfp4};
        matrices_.emplace(descriptor.name, matrix);
    }

    std::size_t max_dequant_bytes = 0;
    for (const auto& [name, matrix] : matrices_) {
        if (name == "tok_embeddings.weight" || name == "output.weight" || use_codec_gemv(matrix.codec)) continue;
        max_dequant_bytes = std::max(max_dequant_bytes,
                                     static_cast<std::size_t>(matrix.rows) * matrix.cols * sizeof(__nv_bfloat16));
    }
    ensure(buffers_.dequant, max_dequant_bytes);
    ensure(buffers_.blas_workspace, seppia::kernels::blas::k_default_workspace_bytes);
    ensure(buffers_.activation, k_gdp_fused * sizeof(__nv_bfloat16));
    ensure(buffers_.activation_f32, k_max_linear_cols * sizeof(float));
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
    ensure(buffers_.latent, k_expert_latent * sizeof(__nv_bfloat16));
    ensure(buffers_.expert_hidden_f32, k_expert_hidden * sizeof(float));
    ensure(buffers_.expert_out_f32, k_expert_latent * sizeof(float));
    ensure(buffers_.expert_acc, k_expert_latent * sizeof(float));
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
    convert_trunk_to_bf16();
    if (full_bf16_trunk_enabled_ && !trunk_bf16_resident_) {
        ensure(buffers_.trunk, trunk.byte_length);
        buffers_.trunk.copy_from_host_async(trunk.data, trunk.byte_length, stream_.get());
        profiler_.add_transfer(TransferKind::h2d, trunk.byte_length);
        const uint8_t* host_base = reinterpret_cast<const uint8_t*>(trunk.data);
        const uint8_t* dev_base = static_cast<const uint8_t*>(buffers_.trunk.data());
        for (auto& [name, matrix] : matrices_) {
            (void)name;
            matrix.packed = dev_base + (matrix.packed - host_base);
        }
    }
    if (!trunk_bf16_resident_) {
        const Matrix& output = require_matrix("output.weight");
        if (!use_codec_gemv(output.codec)) {
            ensure(buffers_.output, static_cast<std::size_t>(output.rows) * output.cols * sizeof(__nv_bfloat16));
            kernels::dequantize_matrix(output.packed, static_cast<uint8_t>(output.codec), output.rows, output.cols,
                                       output.fwht, static_cast<const uint8_t*>(buffers_.e8p.data()),
                                       bf16_data(buffers_.output), stream_.get());
        }
    }
    setup_expert_cache(max_expert_bytes);
    cuda::sync_download(stream_.get());
    perf::state().note("nemochonk_host_router",
                       "host router top-k and mapped expert slab fetches are temporary reference paths");
    perf::state().note("nemochonk_pageable_h2d",
                       "expert cache misses and fallback slabs use mapped pack host-to-device copies");
    if (expert_cache_slots_ == 0) {
        perf::state().note("nemochonk_expert_cache_disabled",
                           "insufficient VRAM for a bounded packed-expert cache; using the reference slab path");
    }
    if (max_ctx_tokens_ > k_dsa_topk) {
        perf::state().note("nemochonk_host_dsa_topk",
                           "host DSA indexer top-k is required beyond 2048 tokens");
    }
}

void Engine::convert_trunk_to_bf16() {
    if (!full_bf16_trunk_enabled_) return;
    std::size_t full_bytes = 0;
    std::size_t staging_bytes = 0;
    std::size_t offset_elems = 0;
    for (auto& [name, matrix] : matrices_) {
        (void)name;
        const std::size_t rows = static_cast<std::size_t>(matrix.rows);
        const std::size_t cols = static_cast<std::size_t>(matrix.cols);
        if (cols == 0 || rows > std::numeric_limits<std::size_t>::max() / cols) {
            perf::state().note("nemochonk_trunk_bf16_fallback", "trunk matrix size overflow; using packed matrices");
            return;
        }
        const std::size_t elements = rows * cols;
        if (offset_elems % 128 != 0) {
            perf::state().note("nemochonk_trunk_bf16_fallback",
                               "trunk matrix is not BF16-aligned; using packed matrices");
            return;
        }
        if (elements > (std::numeric_limits<std::size_t>::max() - full_bytes) / sizeof(__nv_bfloat16)) {
            perf::state().note("nemochonk_trunk_bf16_fallback", "full trunk size overflow; using packed matrices");
            return;
        }
        const auto encoded = encoded_bytes(matrix.rows, matrix.cols, matrix.codec);
        if (!encoded) {
            perf::state().note("nemochonk_trunk_bf16_fallback",
                               "trunk matrix encode size unknown; using packed matrices");
            return;
        }
        staging_bytes = std::max(staging_bytes, static_cast<std::size_t>(*encoded));
        matrix.offset_elems = offset_elems;
        offset_elems += elements;
        full_bytes += elements * sizeof(__nv_bfloat16);
    }
    if (full_bytes == 0) return;

    constexpr std::size_t k_reserve_bytes = std::size_t{512} << 20;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        perf::state().note("nemochonk_trunk_bf16_fallback", "VRAM query failed; using packed matrices");
        return;
    }
    const bool need_overflow = full_bytes > std::numeric_limits<std::size_t>::max() - staging_bytes ||
                               full_bytes + staging_bytes >
                                   std::numeric_limits<std::size_t>::max() - k_reserve_bytes;
    const std::size_t need =
        need_overflow ? std::numeric_limits<std::size_t>::max() : full_bytes + staging_bytes + k_reserve_bytes;
    if (need_overflow || free_bytes <= need) {
        perf::state().note("nemochonk_trunk_bf16_fallback",
                           ("insufficient VRAM for full BF16 trunk (need " + std::to_string(need) + " free " +
                            std::to_string(free_bytes) + "); using packed matrices")
                               .c_str());
        return;
    }
    try {
        buffers_.trunk_bf16 = cuda::DeviceBuffer(full_bytes);
    } catch (...) {
        buffers_.trunk_bf16.reset();
        perf::state().note("nemochonk_trunk_bf16_fallback", "full BF16 trunk allocation failed; using packed matrices");
        return;
    }
    cuda::DeviceBuffer staging;
    try {
        staging = cuda::DeviceBuffer(staging_bytes);
    } catch (...) {
        buffers_.trunk_bf16.reset();
        perf::state().note("nemochonk_trunk_bf16_fallback", "staging allocation failed; using packed matrices");
        return;
    }

    for (const auto& [name, matrix] : matrices_) {
        (void)name;
        const auto encoded = encoded_bytes(matrix.rows, matrix.cols, matrix.codec);
        if (!encoded) throw std::runtime_error("nemochonk: trunk matrix encode size unknown");
        const std::size_t packed_bytes = static_cast<std::size_t>(*encoded);
        staging.copy_from_host_async(matrix.packed, packed_bytes, stream_.get());
        profiler_.add_transfer(TransferKind::h2d, packed_bytes);
        auto* dst = bf16_data(buffers_.trunk_bf16) + matrix.offset_elems;
        kernels::dequantize_matrix(static_cast<const uint8_t*>(staging.data()),
                                   static_cast<uint8_t>(matrix.codec), matrix.rows, matrix.cols, matrix.fwht,
                                   static_cast<const uint8_t*>(buffers_.e8p.data()), dst, stream_.get());
    }
    cuda::sync_download(stream_.get());

    for (auto& [name, matrix] : matrices_) {
        (void)name;
        matrix.packed = reinterpret_cast<const uint8_t*>(bf16_data(buffers_.trunk_bf16) + matrix.offset_elems);
        matrix.codec = Codec::bf16;
        matrix.fwht = false;
    }
    buffers_.trunk.reset();
    trunk_bf16_resident_ = true;
    perf::state().note("nemochonk_trunk_bf16", "full BF16 trunk resident; packed trunk released");
}

uint64_t Engine::model_hash() const noexcept {
    uint64_t hash = math::k_fnv1a64_offset;
    for (const strata::Section& section : file_.sections()) {
        hash = math::fnv1a64(section.sha256.data(), section.sha256.size(), hash);
    }
    return hash;
}

std::size_t Engine::context_growth_reserve_bytes(int cap_tokens) const noexcept {
    if (cap_tokens <= max_ctx_tokens_) return 0;
    const std::size_t tokens = static_cast<std::size_t>(cap_tokens);
    const std::size_t state_bytes = 2 * static_cast<std::size_t>(k_dsa_head_dim) * sizeof(__nv_bfloat16) +
                                    static_cast<std::size_t>(k_dsa_index_dim) * sizeof(__nv_bfloat16);
    return dsa_states_.size() * tokens * state_bytes;
}

MemorySnapshot Engine::memory_snapshot() const {
    MemorySnapshot snapshot;
    snapshot.model_hash = model_hash();
    snapshot.trunk_bytes = buffers_.trunk.bytes();
    snapshot.trunk_bf16_bytes = buffers_.trunk_bf16.bytes();
    snapshot.output_bytes = buffers_.output.bytes();
    snapshot.dequant_bytes = buffers_.dequant.bytes();
    snapshot.expert_slab_bytes = buffers_.expert_slab.bytes();
    snapshot.expert_pool_bytes = buffers_.expert_pool.bytes();
    snapshot.expert_cache_slots = static_cast<std::uint64_t>(expert_cache_slots_);
    snapshot.expert_cache_slots_per_layer = static_cast<std::uint64_t>(expert_cache_slots_per_layer_);
    snapshot.expert_cache_hits = expert_cache_hits_;
    snapshot.expert_cache_misses = expert_cache_misses_;
    snapshot.blas_workspace_bytes = buffers_.blas_workspace.bytes();
    buffers_.for_each([&](const cuda::DeviceBuffer& buffer) { snapshot.major_buffer_bytes += buffer.bytes(); });
    for (const GdpState& state : gdp_states_) {
        snapshot.gdp_state_bytes += state.conv.bytes() + state.ssm.bytes();
    }
    for (const DsaState& state : dsa_states_) {
        snapshot.dsa_state_bytes += state.k.bytes() + state.v.bytes() + state.idx.bytes();
    }
    snapshot.major_buffer_bytes += snapshot.gdp_state_bytes + snapshot.dsa_state_bytes;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes >= free_bytes) {
        snapshot.gpu_free_bytes = free_bytes;
        snapshot.gpu_total_bytes = total_bytes;
        snapshot.gpu_used_bytes = total_bytes - free_bytes;
    } else {
        (void)cudaGetLastError();
    }
    return snapshot;
}

void Engine::record_request(std::uint64_t prefill_tokens, std::uint64_t decode_tokens,
                            double prefill_s, double decode_s) const {
    profiler_.record_request(prefill_tokens, decode_tokens, prefill_s, decode_s);
}

void Engine::record_transfer(TransferKind kind, std::size_t bytes) const {
    profiler_.add_transfer(kind, bytes);
}

void Engine::write_profile() noexcept {
    std::lock_guard<std::mutex> lock(profile_mu_);
    if (profile_written_ || !profiler_.enabled()) return;
    profile_written_ = true;
    try {
        const MemorySnapshot snapshot = memory_snapshot();
        const std::string model_path = file_.path().string();
        profiler_.write_json(snapshot, model_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nemochonk profiler: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "nemochonk profiler: unknown error\n");
    }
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
    Profiler::Scope profile_scope(profiler_, "activation_prepare");
    perf::Range profile_range("nemochonk::activation_prepare", profiler_.enabled());
    if (!relu2 && !fwht) return input;
    ensure(buffers_.activation, static_cast<std::size_t>(count) * sizeof(__nv_bfloat16));
    auto* output = bf16_data(buffers_.activation);
    CUDA_CHECK(cudaMemcpyAsync(output, input, static_cast<std::size_t>(count) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    if (relu2) kernels::relu2_clamp(output, count, k_clamp, stream_.get());
    if (fwht) kernels::fwht128(output, count, stream_.get());
    return output;
}

const float* Engine::prepare_input_f32(const __nv_bfloat16* input, int count, bool relu2, bool fwht) {
    Profiler::Scope profile_scope(profiler_, "activation_prepare");
    perf::Range profile_range("nemochonk::activation_prepare", profiler_.enabled());
    ensure(buffers_.activation_f32, static_cast<std::size_t>(count) * sizeof(float));
    auto* output = f32_data(buffers_.activation_f32);
    kernels::prepare_f32(input, output, count, relu2, fwht, k_clamp, stream_.get());
    return output;
}

const __nv_bfloat16* Engine::dequantize(const Matrix& matrix) {
    Profiler::Scope profile_scope(profiler_, "dequantize");
    perf::Range profile_range("nemochonk::dequantize", profiler_.enabled());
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
    Profiler::Scope profile_scope(profiler_, "linear");
    perf::Range profile_range("nemochonk::linear", profiler_.enabled());
    if (use_codec_gemv(matrix.codec)) {
        const bool fwht = fwht_input || (matrix.fwht && matrix.codec != Codec::mxfp4);
        const float* prepared = prepare_input_f32(input, matrix.cols, relu2, fwht);
        kernels::codec_gemv(matrix.packed, static_cast<uint8_t>(matrix.codec), matrix.rows, matrix.cols,
                            static_cast<const uint8_t*>(buffers_.e8p.data()), prepared, output, output_f32,
                            stream_.get());
        return;
    }
    const __nv_bfloat16* prepared = prepare_input(input, matrix.cols, relu2, fwht_input);
    const __nv_bfloat16* weight = dequantize(matrix);
    seppia::kernels::blas::bf16_gemm(prepared, matrix.cols, weight, matrix.cols, output, matrix.rows, output_f32,
                             1, matrix.rows, matrix.cols, buffers_.blas_workspace.data(),
                             buffers_.blas_workspace.bytes(), stream_.get(), gpu::PrefillGemmPath::heuristic, 0);
}

void Engine::expert_linear(const Matrix& matrix, const float* input, float* output) {
    Profiler::Scope profile_scope(profiler_, "linear");
    perf::Range profile_range("nemochonk::linear", profiler_.enabled());
    kernels::codec_gemv(matrix.packed, static_cast<uint8_t>(matrix.codec), matrix.rows, matrix.cols,
                        static_cast<const uint8_t*>(buffers_.e8p.data()), input, output, true, stream_.get());
}

void Engine::wide_read(std::string_view read_name, std::string_view norm_name, __nv_bfloat16* out) {
    Profiler::Scope profile_scope(profiler_, "wide_read");
    perf::Range profile_range("nemochonk::wide_read", profiler_.enabled());
    kernels::wide_read(f32_data(buffers_.streams), scalar(read_name), scalar_bf16(norm_name), out, k_hidden,
                       k_rms_eps, stream_.get());
}

void Engine::wide_write(const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                        std::string_view write_name, std::string_view ret_name) {
    Profiler::Scope profile_scope(profiler_, "wide_write");
    perf::Range profile_range("nemochonk::wide_write", profiler_.enabled());
    kernels::wide_write(f32_data(buffers_.streams), update, extra_update, scalar(write_name), scalar(ret_name),
                        k_max_forget, k_hidden, stream_.get());
}

void Engine::rms_norm(const __nv_bfloat16* input, int count, std::string_view norm_name,
                      __nv_bfloat16* out, float eps) {
    Profiler::Scope profile_scope(profiler_, "rms_norm");
    perf::Range profile_range("nemochonk::rms_norm", profiler_.enabled());
    seppia::kernels::norm::rms_norm(input, optional_scalar_bf16(norm_name), 1, count, eps, out, stream_.get());
}

void Engine::layer_norm(const __nv_bfloat16* input, int count, std::string_view norm_name,
                        std::string_view bias_name, __nv_bfloat16* out, float eps) {
    Profiler::Scope profile_scope(profiler_, "layer_norm");
    perf::Range profile_range("nemochonk::layer_norm", profiler_.enabled());
    kernels::layer_norm_float(input, scalar_bf16(norm_name), scalar_bf16(bias_name), count, eps, out,
                              stream_.get());
}

void Engine::activation_relu2(__nv_bfloat16* values, int count) {
    Profiler::Scope profile_scope(profiler_, "activation_relu2");
    perf::Range profile_range("nemochonk::activation_relu2", profiler_.enabled());
    kernels::relu2_clamp(values, count, k_clamp, stream_.get());
}

void Engine::run_mixer(const BlockDesc& block) {
    Profiler::Scope profile_scope(profiler_, "mixer");
    perf::Range profile_range("nemochonk::mixer", profiler_.enabled());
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
    Profiler::Scope profile_scope(profiler_, "gdp");
    perf::Range profile_range("nemochonk::gdp", profiler_.enabled());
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
    const __nv_bfloat16* co = bf16_data(buffers_.gdp_co);
    kernels::gdp_recurrence(co, co + k_gdp_heads * k_gdp_key,
                            co + k_gdp_heads * k_gdp_key + k_gdp_heads * 3 * k_gdp_key,
                            f32_data(buffers_.gdp_beta), f32_data(buffers_.gdp_decay), f32_data(state.ssm),
                            bf16_data(buffers_.gdp_out), k_dsa_eps, stream_.get());
    kernels::gdp_post(bf16_data(buffers_.gdp_fused), bf16_data(buffers_.gdp_out),
                      scalar_bf16(prefix + "o_norm.weight"), bf16_data(buffers_.gdp_onorm), stream_.get());
    linear(require_matrix(prefix + "wo.weight"), bf16_data(buffers_.gdp_onorm), bf16_data(buffers_.mixer),
           false);
}

void Engine::select_dsa_indices(const BlockDesc& block) {
    Profiler::Scope profile_scope(profiler_, "dsa_topk");
    perf::Range profile_range("nemochonk::dsa_topk", profiler_.enabled());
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
    profiler_.add_transfer(TransferKind::d2h, host_dsa_q_.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(host_dsa_w_.data(), bf16_data(buffers_.dsa_idx_w),
                               host_dsa_w_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_.get()));
    profiler_.add_transfer(TransferKind::d2h, host_dsa_w_.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(host_dsa_idx_.data(), bf16_data(state.idx),
                               host_dsa_idx_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_.get()));
    profiler_.add_transfer(TransferKind::d2h, host_dsa_idx_.size() * sizeof(uint16_t));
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
            score += (product > 0.0f ? product : 0.0f) * host_bf16(host_dsa_w_[head]) * k_dsa_index_scale;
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
    profiler_.add_transfer(TransferKind::h2d, k_dsa_topk * sizeof(int32_t));
}

void Engine::run_dsa(const BlockDesc& block) {
    Profiler::Scope profile_scope(profiler_, "dsa");
    perf::Range profile_range("nemochonk::dsa", profiler_.enabled());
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
    Profiler::Scope profile_scope(profiler_, "dense_ffn");
    perf::Range profile_range("nemochonk::dense_ffn", profiler_.enabled());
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
    Profiler::Scope profile_scope(profiler_, "router");
    perf::Range profile_range("nemochonk::router", profiler_.enabled());
    CUDA_CHECK(cudaMemcpyAsync(host_router_.data(), buffers_.router.data(), k_experts * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    profiler_.add_transfer(TransferKind::d2h, k_experts * sizeof(float));
    cuda::sync_download(stream_.get());
    const float* bias = host_scalar(layer_name(block.logical_id, "router_biases"));
    std::array<float, k_experts> probabilities{};
    std::array<float, k_experts> scores{};
    std::array<int, k_experts> candidates{};
    for (int e = 0; e < k_experts; ++e) {
        const float b = bias != nullptr ? bias[e] : 0.0f;
        const float probability = 1.0f / (1.0f + std::exp(-host_router_[e]));
        probabilities[static_cast<std::size_t>(e)] = probability;
        scores[static_cast<std::size_t>(e)] = probability + b;
        candidates[static_cast<std::size_t>(e)] = e;
    }
    const auto better = [&](int lhs, int rhs) {
        if (scores[static_cast<std::size_t>(lhs)] != scores[static_cast<std::size_t>(rhs)]) {
            return scores[static_cast<std::size_t>(lhs)] > scores[static_cast<std::size_t>(rhs)];
        }
        return lhs < rhs;
    };
    std::nth_element(candidates.begin(), candidates.begin() + k_top_k, candidates.end(), better);
    std::sort(candidates.begin(), candidates.begin() + k_top_k, better);
    float sum = 0.0f;
    for (int k = 0; k < k_top_k; ++k) {
        const int best = candidates[static_cast<std::size_t>(k)];
        selected_ids_[k] = best;
        selected_weights_[k] = probabilities[static_cast<std::size_t>(best)];
        sum += selected_weights_[k];
    }
    const float scale = sum > 0.0f ? k_routed_scale / (sum + 1e-20f) : 0.0f;
    for (float& weight : selected_weights_) weight *= scale;
}

void Engine::setup_expert_cache(std::size_t max_expert_bytes) {
    expert_stride_bytes_ = max_expert_bytes;
    ensure(buffers_.expert_slab, max_expert_bytes);
    expert_to_slot_.assign(file_.experts().size(), -1);
    if (max_expert_bytes == 0 || file_.experts().empty()) return;
    const std::size_t moe_layers = file_.experts().size() / static_cast<std::size_t>(k_experts);
    if (moe_layers == 0 || file_.experts().size() % static_cast<std::size_t>(k_experts) != 0) return;

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        perf::state().note("nemochonk_expert_cache_disabled", "VRAM query failed; using the reference slab path");
        return;
    }
    constexpr std::size_t k_reserve_bytes = std::size_t{1} << 30;
    constexpr std::size_t k_max_slots_per_layer = static_cast<std::size_t>(k_experts);
    const std::size_t available = free_bytes > k_reserve_bytes ? free_bytes - k_reserve_bytes : 0;
    const std::size_t slots_per_layer =
        std::min(k_max_slots_per_layer, available / max_expert_bytes / moe_layers);
    if (slots_per_layer == 0 ||
        moe_layers > std::numeric_limits<std::size_t>::max() / slots_per_layer) {
        perf::state().note("nemochonk_expert_cache_disabled",
                           "insufficient VRAM for a bounded packed-expert cache; using the reference slab path");
        return;
    }
    const std::size_t total_slots = slots_per_layer * moe_layers;
    if (total_slots > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        total_slots > std::numeric_limits<std::size_t>::max() / max_expert_bytes) {
        perf::state().note("nemochonk_expert_cache_disabled",
                           "expert cache size overflow; using the reference slab path");
        return;
    }
    try {
        buffers_.expert_pool = cuda::DeviceBuffer(total_slots * max_expert_bytes);
    } catch (...) {
        buffers_.expert_pool.reset();
        perf::state().note("nemochonk_expert_cache_disabled",
                           "expert pool allocation failed; using the reference slab path");
        return;
    }
    expert_cache_slots_per_layer_ = static_cast<int>(slots_per_layer);
    expert_cache_slots_ = static_cast<int>(total_slots);
    slot_experts_.assign(total_slots, -1);
    slot_last_used_.assign(total_slots, 0);
    try {
        const auto prior = load_routing_prior(file_);
        if (prior && prior->size() == file_.experts().size()) {
            seed_expert_cache(*prior);
        } else {
            perf::state().note("nemochonk_expert_prior_unavailable",
                               "routing prior is absent; warming the expert cache on demand");
        }
    } catch (...) {
        perf::state().note("nemochonk_expert_prior_invalid", "routing prior is invalid; warming on demand");
    }
    perf::state().note("nemochonk_expert_cache", "bounded per-layer packed-expert residency enabled");
}

void Engine::seed_expert_cache(const std::vector<float>& prior) {
    const int moe_layers = expert_cache_slots_ / expert_cache_slots_per_layer_;
    std::vector<std::pair<float, int32_t>> ranked;
    ranked.reserve(k_experts);
    for (int layer = 0; layer < moe_layers; ++layer) {
        ranked.clear();
        for (int e = 0; e < k_experts; ++e) {
            const std::size_t global = static_cast<std::size_t>(layer * k_experts + e);
            const float value = prior[global];
            ranked.emplace_back(std::isfinite(value) ? value : -std::numeric_limits<float>::infinity(), e);
        }
        const auto better = [](const auto& lhs, const auto& rhs) {
            if (lhs.first != rhs.first) return lhs.first > rhs.first;
            return lhs.second < rhs.second;
        };
        std::partial_sort(ranked.begin(), ranked.begin() + expert_cache_slots_per_layer_, ranked.end(), better);
        for (int i = 0; i < expert_cache_slots_per_layer_; ++i) {
            const std::size_t global =
                static_cast<std::size_t>(layer * k_experts + ranked[static_cast<std::size_t>(i)].second);
            store_expert(global, layer * expert_cache_slots_per_layer_ + i);
        }
        for (int i = 0; i < expert_cache_slots_per_layer_; ++i) {
            slot_last_used_[static_cast<std::size_t>(layer * expert_cache_slots_per_layer_ + i)] =
                expert_clock_ - static_cast<decltype(expert_clock_)>(i);
        }
    }
}

void Engine::store_expert(std::size_t global_expert, int slot) {
    if (global_expert >= file_.experts().size() || slot < 0 || slot >= expert_cache_slots_ ||
        !buffers_.expert_pool) {
        throw std::out_of_range("nemochonk: expert cache slot out of range");
    }
    const strata::ExpertInfo& expert = file_.experts()[global_expert];
    if (expert.body_bytes > expert_stride_bytes_) {
        throw std::logic_error("nemochonk: expert exceeds cache stride");
    }
    const std::size_t offset_bytes = static_cast<std::size_t>(slot) * expert_stride_bytes_;
    buffers_.expert_pool.copy_from_host_async(file_.mapped_file()->data() + expert.file_offset_bytes,
                                               expert.body_bytes, stream_.get(), offset_bytes);
    profiler_.add_transfer(TransferKind::h2d, expert.body_bytes);
    const int previous = slot_experts_[slot];
    if (previous >= 0) expert_to_slot_[static_cast<std::size_t>(previous)] = -1;
    expert_to_slot_[global_expert] = slot;
    slot_experts_[slot] = static_cast<int32_t>(global_expert);
    slot_last_used_[slot] = ++expert_clock_;
}

const uint8_t* Engine::expert_slab_for(std::size_t global_expert, const strata::ExpertInfo& expert) {
    if (expert_cache_slots_ == 0) {
        ++expert_cache_misses_;
        buffers_.expert_slab.copy_from_host_async(file_.mapped_file()->data() + expert.file_offset_bytes,
                                                   expert.body_bytes, stream_.get());
        profiler_.add_transfer(TransferKind::h2d, expert.body_bytes);
        return static_cast<const uint8_t*>(buffers_.expert_slab.data());
    }
    if (global_expert >= expert_to_slot_.size()) {
        throw std::out_of_range("nemochonk: expert cache index out of range");
    }
    const int slot = expert_to_slot_[global_expert];
    if (slot >= 0) {
        ++expert_cache_hits_;
        slot_last_used_[slot] = ++expert_clock_;
        return static_cast<const uint8_t*>(buffers_.expert_pool.data()) +
               static_cast<std::size_t>(slot) * expert_stride_bytes_;
    }
    ++expert_cache_misses_;
    const int layer = static_cast<int>(global_expert / static_cast<std::size_t>(k_experts));
    const int base = layer * expert_cache_slots_per_layer_;
    int victim = base;
    for (int s = base; s < base + expert_cache_slots_per_layer_; ++s) {
        if (slot_experts_[s] < 0) {
            victim = s;
            break;
        }
        if (slot_last_used_[s] < slot_last_used_[victim]) victim = s;
    }
    store_expert(global_expert, victim);
    return static_cast<const uint8_t*>(buffers_.expert_pool.data()) +
           static_cast<std::size_t>(victim) * expert_stride_bytes_;
}

void Engine::run_experts(const BlockDesc& block) {
    Profiler::Scope profile_scope(profiler_, "experts");
    perf::Range profile_range("nemochonk::experts", profiler_.enabled());
    CUDA_CHECK(cudaMemsetAsync(buffers_.expert_acc.data(), 0, k_expert_latent * sizeof(float), stream_.get()));
    for (int k = 0; k < k_top_k; ++k) {
        const strata::ExpertInfo& expert =
            file_.experts().at(static_cast<std::size_t>(block.ffn_slot * k_experts + selected_ids_[k]));
        const std::size_t global_expert = static_cast<std::size_t>(block.ffn_slot * k_experts + selected_ids_[k]);
        const uint8_t* slab = expert_slab_for(global_expert, expert);
        const auto w1_codec = codec_from_wire_id(expert.w1_codec_id);
        const auto w2_codec = codec_from_wire_id(expert.w2_codec_id);
        if (!w1_codec || !w2_codec) throw std::runtime_error("nemochonk: unsupported expert codec");
        const bool fwht_w1 = (expert.flags & 1) != 0 && *w1_codec != Codec::mxfp4;
        const bool fwht_w2 = (expert.flags & 2) != 0 && *w2_codec != Codec::mxfp4;
        Matrix w1{slab, *w1_codec, k_expert_hidden, k_expert_latent, false};
        const float* w1_input = prepare_input_f32(bf16_data(buffers_.latent), k_expert_latent, false, fwht_w1);
        expert_linear(w1, w1_input, f32_data(buffers_.expert_hidden_f32));
        kernels::transform_f32(f32_data(buffers_.expert_hidden_f32), k_expert_hidden, true, fwht_w2,
                               k_clamp, stream_.get());
        Matrix w2{slab + expert.w2_offset_bytes, *w2_codec, k_expert_latent, k_expert_hidden, false};
        expert_linear(w2, f32_data(buffers_.expert_hidden_f32), f32_data(buffers_.expert_out_f32));
        kernels::weighted_accumulate_f32(f32_data(buffers_.expert_acc), f32_data(buffers_.expert_out_f32),
                                         selected_weights_[k], k_expert_latent, stream_.get());
    }
    seppia::kernels::norm::f32_to_bf16(f32_data(buffers_.expert_acc), bf16_data(buffers_.zroute), k_expert_latent,
                                       stream_.get());
    rms_norm(bf16_data(buffers_.zroute), k_expert_latent,
             layer_name(block.logical_id, "routed_expert_norm.weight"), bf16_data(buffers_.znorm),
             k_rms_eps);
    linear(require_matrix(layer_name(block.logical_id, "routed_expert_up_proj.weight")),
           bf16_data(buffers_.znorm), bf16_data(buffers_.routed_out), false);
}

void Engine::run_moe(const BlockDesc& block) {
    Profiler::Scope profile_scope(profiler_, "moe");
    perf::Range profile_range("nemochonk::moe", profiler_.enabled());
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
    Profiler::Scope profile_scope(profiler_, "block");
    const std::string block_name = "nemochonk::block_" + std::to_string(block.logical_id);
    perf::Range block_range(block_name.c_str(), profiler_.enabled());
    if (block.ffn == FfnKind::shortcut_moe) {
        run_moe(block);
        return;
    }
    run_mixer(block);
    if (block.ffn == FfnKind::dense_relu2) run_dense(block);
}

void Engine::forward_token(int32_t token) {
    Profiler::Scope forward_scope(profiler_, "forward_token");
    perf::Range forward_range("nemochonk::forward_token", profiler_.enabled());
    if (token < 0 || token >= k_vocab) throw std::out_of_range("nemochonk: token id out of range");
    if (position_ >= max_ctx_tokens_) throw std::runtime_error("nemochonk: context limit exceeded");
    const Matrix& embedding = require_matrix("tok_embeddings.weight");
    {
        Profiler::Scope embed_scope(profiler_, "embed");
        perf::Range embed_range("nemochonk::embed", profiler_.enabled());
        kernels::embed_row(embedding.packed, static_cast<uint8_t>(embedding.codec), token, embedding.cols,
                           embedding.rows, embedding.fwht, static_cast<const uint8_t*>(buffers_.e8p.data()),
                           bf16_data(buffers_.embed), stream_.get());
        kernels::embed_wide(bf16_data(buffers_.embed), f32_data(buffers_.streams), k_hidden, stream_.get());
    }
    for (const BlockDesc& block : blocks_) run_block(block);
    {
        Profiler::Scope lm_scope(profiler_, "lm_head");
        perf::Range lm_range("nemochonk::lm_head", profiler_.enabled());
        wide_read("wide_residual_readout.read_logit", "norm.weight", bf16_data(buffers_.ffn_in));
        Matrix output = require_matrix("output.weight");
        if (!trunk_bf16_resident_ && !use_codec_gemv(output.codec)) {
            output.packed = static_cast<const uint8_t*>(buffers_.output.data());
            output.codec = Codec::bf16;
            output.fwht = false;
        }
        linear(output, bf16_data(buffers_.ffn_in), buffers_.logits.data(), true);
    }
    ++position_;
}

int32_t Engine::read_argmax() {
    Profiler::Scope profile_scope(profiler_, "argmax_sync");
    perf::Range profile_range("nemochonk::argmax_sync", profiler_.enabled());
    CUDA_CHECK(cudaMemcpyAsync(&host_argmax_, buffers_.argmax.data(), sizeof(host_argmax_),
                               cudaMemcpyDeviceToHost, stream_.get()));
    profiler_.add_transfer(TransferKind::d2h, sizeof(host_argmax_));
    cuda::sync_download(stream_.get());
    return host_argmax_;
}

int32_t Engine::argmax() {
    Profiler::Scope profile_scope(profiler_, "argmax");
    perf::Range profile_range("nemochonk::argmax", profiler_.enabled());
    const seppia::kernels::head::Workspace workspace{
        buffers_.head_scratch.data(), buffers_.head_scratch.bytes(),
        static_cast<uint32_t*>(buffers_.head_counters.data()), buffers_.head_counters.bytes()};
    seppia::kernels::head::argmax(static_cast<const float*>(buffers_.logits.data()), 1, k_vocab, k_vocab,
                                  static_cast<int32_t*>(buffers_.argmax.data()), workspace, stream_.get());
    return read_argmax();
}

int32_t Engine::sample(const seppia::kernels::head::SamplingParams& params,
                       seppia::kernels::head::SamplerRng& rng) {
    Profiler::Scope profile_scope(profiler_, "sample");
    perf::Range profile_range("nemochonk::sample", profiler_.enabled());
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
