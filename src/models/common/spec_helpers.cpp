#include "models/common/spec_helpers.h"

namespace seppia::models {

void bind_penalty_dev(void* base, int vocab, PenaltyBuf& out) noexcept {
    auto* p = static_cast<std::byte*>(base);
    out.vocab = vocab;
    out.counts_dev = reinterpret_cast<uint32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(vocab) * sizeof(uint32_t), k_penalty_align_bytes);
    out.tokens_dev = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_ids_dev = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_vals_dev = reinterpret_cast<float*>(p);
}


void bind_penalty_host(void* base, PenaltyBuf& out) noexcept {
    auto* p = static_cast<std::byte*>(base);
    out.tokens_host = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_ids_host = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_vals_host = reinterpret_cast<float*>(p);
}


void LogitModifier::begin(const PenaltyBuf& buf, const Sampling& sampling,
           std::span<const int32_t> prompt_ids, Stream stream) {
    buf_ = buf;
    params_ = kernels::head::PenaltyParams{sampling.presence_penalty,
                                           sampling.frequency_penalty,
                                           sampling.repeat_penalty};
    has_penalties_ = sampling.has_penalties();
    repeat_last_n_ = sampling.repeat_last_n;
    ring_.clear();
    ring_head_ = 0;
    tokens_host_pos_ = 0;
    num_biases_ = 0;

    if (!sampling.logit_bias.empty()) {
        SEPPIA_CHECK(buf_.bias_ids_host != nullptr && buf_.bias_ids_dev != nullptr &&
                         buf_.bias_vals_host != nullptr && buf_.bias_vals_dev != nullptr,
                     "LogitModifier::begin: penalty bias buffers not bound");
        for (const auto& [id, bias] : sampling.logit_bias) {
            if (num_biases_ >= k_max_logit_bias) break;
            if (id < 0 || id >= buf_.vocab || bias == 0.0f || !std::isfinite(bias)) continue;
            buf_.bias_ids_host[num_biases_] = id;
            buf_.bias_vals_host[num_biases_] = bias;
            ++num_biases_;
        }
        if (num_biases_ > 0) {
            CUDA_CHECK(cudaMemcpyAsync(buf_.bias_ids_dev, buf_.bias_ids_host,
                                       static_cast<std::size_t>(num_biases_) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(buf_.bias_vals_dev, buf_.bias_vals_host,
                                       static_cast<std::size_t>(num_biases_) * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
    }

    if (!has_penalties_) return;
    SEPPIA_CHECK(buf_.counts_dev != nullptr && buf_.tokens_dev != nullptr &&
                     buf_.tokens_host != nullptr && buf_.vocab > 0,
                 "LogitModifier::begin: penalty count buffers not bound");
    CUDA_CHECK(cudaMemsetAsync(buf_.counts_dev, 0,
                               static_cast<std::size_t>(buf_.vocab) * sizeof(uint32_t),
                               stream));
    if (repeat_last_n_ > 0) {
        ring_.reserve(static_cast<std::size_t>(repeat_last_n_));
    }
    if (repeat_last_n_ == -1 && !prompt_ids.empty()) {
        constexpr std::size_t k_half = static_cast<std::size_t>(k_penalty_chunk_tokens) / 2;
        std::size_t off = 0;
        std::size_t chunk_idx = 0;
        while (off < prompt_ids.size()) {
            const std::size_t slot_off = (chunk_idx % 2) * k_half;
            const std::size_t chunk = std::min(prompt_ids.size() - off, k_half);
            if (chunk_idx >= 2 || tokens_host_dirty_) {
                cuda::sync_download(stream);
                tokens_host_dirty_ = false;
            }
            std::memcpy(buf_.tokens_host + slot_off, prompt_ids.data() + off,
                        chunk * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(buf_.tokens_dev + slot_off, buf_.tokens_host + slot_off,
                                       chunk * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       stream));
            kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev + slot_off,
                                               static_cast<int>(chunk), 1, buf_.vocab, stream);
            off += chunk;
            ++chunk_idx;
        }
        tokens_host_dirty_ = chunk_idx > 0;
    }
}


const float* LogitModifier::apply(const float* logits_dev, float* dst_logits_dev,
                   const int32_t* draft_tokens_dev, int rows, int64_t logits_stride_elems,
                   Stream stream) const {
    if (!is_active() || rows <= 0) return logits_dev;
    if (logits_dev != dst_logits_dev) {
        const std::size_t copy_elems =
            rows == 1 ? static_cast<std::size_t>(buf_.vocab)
                      : static_cast<std::size_t>(rows - 1) *
                                static_cast<std::size_t>(logits_stride_elems) +
                            static_cast<std::size_t>(buf_.vocab);
        CUDA_CHECK(cudaMemcpyAsync(dst_logits_dev, logits_dev, copy_elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    if (has_penalties_) {
        kernels::head::apply_penalties(dst_logits_dev, buf_.counts_dev, draft_tokens_dev, rows,
                                       buf_.vocab, logits_stride_elems, params_, stream);
    }
    if (num_biases_ > 0) {
        kernels::head::apply_logit_bias(dst_logits_dev, buf_.bias_ids_dev, buf_.bias_vals_dev,
                                        num_biases_, rows, buf_.vocab, logits_stride_elems,
                                        stream);
    }
    return dst_logits_dev;
}


void LogitModifier::commit(std::span<const int32_t> tokens, Stream stream) {
    if (!has_penalties_ || tokens.empty()) return;
    const int n = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n * 2 <= k_penalty_chunk_tokens, "LogitModifier::commit: batch too large");
    if (tokens_host_dirty_ && tokens_host_pos_ == 0) {
        cuda::sync_download(stream);
        tokens_host_dirty_ = false;
    }
    if (tokens_host_pos_ + n * 2 > k_penalty_chunk_tokens) {
        cuda::sync_download(stream);
        tokens_host_dirty_ = false;
        tokens_host_pos_ = 0;
    }
    int32_t* dst = buf_.tokens_host + tokens_host_pos_;
    std::memcpy(dst, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
    int evicted = 0;
    if (repeat_last_n_ > 0) {
        const auto cap = static_cast<std::size_t>(repeat_last_n_);
        for (const int32_t tok : tokens) {
            if (ring_.size() < cap) {
                ring_.push_back(tok);
            } else {
                dst[n + evicted] = ring_[ring_head_];
                ++evicted;
                ring_[ring_head_] = tok;
                ring_head_ = (ring_head_ + 1) % cap;
            }
        }
    }
    const int total = n + evicted;
    tokens_host_pos_ += total;
    CUDA_CHECK(cudaMemcpyAsync(buf_.tokens_dev, dst,
                               static_cast<std::size_t>(total) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    tokens_host_dirty_ = true;
    kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev, n, 1, buf_.vocab,
                                       stream);
    if (evicted > 0) {
        kernels::head::update_token_counts(buf_.counts_dev, buf_.tokens_dev + n, evicted, -1,
                                           buf_.vocab, stream);
    }
}


bool fill_constrained_bitmasks(TokenConstraint* constraint,
                                      std::span<const int32_t> draft_tokens, uint32_t* host_dst,
                                      int words, int stride_words) {
    if (constraint == nullptr) return false;
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    SEPPIA_CHECK(rows <= 32, "fill_constrained_bitmasks: rows exceed 32");
    const int mark = constraint->checkpoint();
    bool any_masked = false;
    uint32_t unmasked_bits = 0u;
    for (int r = 0; r < rows; ++r) {
        uint32_t* row_dst = host_dst + static_cast<std::size_t>(r) * stride_words;
        if (constraint->is_active() && constraint->fill_bitmask(row_dst, words)) {
            any_masked = true;
        } else {
            unmasked_bits |= (uint32_t{1} << r);
        }
        if (r < static_cast<int>(draft_tokens.size())) {
            constraint->accept(draft_tokens[static_cast<std::size_t>(r)]);
        }
    }
    constraint->rollback_to(mark);
    if (!any_masked) return false;
    for (int r = 0; r < rows; ++r) {
        if ((unmasked_bits & (uint32_t{1} << r)) != 0u) {
            std::memset(host_dst + static_cast<std::size_t>(r) * stride_words, 0xFF,
                        static_cast<std::size_t>(words) * sizeof(uint32_t));
        }
    }
    return true;
}


const float* apply_single_bitmask(const BitmaskBuf& bm, const float* logits_dev,
                                         float* dst_logits_dev, int vocab,
                                         int64_t logits_stride_elems,
                                         TokenConstraint* constraint, Stream stream) {
    if (constraint == nullptr || !constraint->is_active()) return logits_dev;
    if (!constraint->fill_bitmask(bm.host_words, bm.words)) return logits_dev;
    if (logits_dev != dst_logits_dev) {
        CUDA_CHECK(cudaMemcpyAsync(dst_logits_dev, logits_dev,
                                   static_cast<std::size_t>(vocab) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words,
                               static_cast<std::size_t>(bm.words) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(dst_logits_dev, bm.dev_words, 1, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
    return dst_logits_dev;
}


void apply_batch_bitmask(const BitmaskBuf& bm, float* logits_dev, int vocab,
                                int64_t logits_stride_elems,
                                std::span<const int32_t> draft_tokens,
                                TokenConstraint* constraint, Stream stream) {
    if (!fill_constrained_bitmasks(constraint, draft_tokens, bm.host_words, bm.words,
                                   bm.stride_words)) {
        return;
    }
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    const std::size_t bytes = static_cast<std::size_t>(rows) *
                              static_cast<std::size_t>(bm.stride_words) * sizeof(uint32_t);
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words, bytes, cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(logits_dev, bm.dev_words, rows, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
}


int download_draft_tokens(const draft::Proposal& prop, int max_tokens,
                                 int32_t* host_count_pinned, int32_t* host_tokens_pinned,
                                 Stream stream) {
    if (max_tokens <= 0 || prop.tokens_dev == nullptr) return 0;
    if (prop.host_count >= 0) {
        const int k = std::min(prop.host_count, max_tokens);
        if (k > 0) {
            CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                                       static_cast<std::size_t>(k) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
        }
        return k;
    }
    if (prop.count_dev != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(host_count_pinned, prop.count_dev, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(host_tokens_pinned, prop.tokens_dev,
                               static_cast<std::size_t>(max_tokens) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    const int dev_k = prop.count_dev != nullptr ? *host_count_pinned : max_tokens;
    return std::clamp(dev_k, 0, max_tokens);
}

}  // namespace seppia::models
