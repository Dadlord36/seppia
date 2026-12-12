#pragma once

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/head/head.h"
#include "models/common/model.h"
#include "models/common/suffix.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

inline bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

inline kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    p.min_p = s.min_p;
    return p;
}

inline constexpr int k_penalty_chunk_tokens = 16384;
inline constexpr std::size_t k_penalty_align_bytes = 256;

struct PenaltyBuf {
    uint32_t* counts_dev = nullptr;
    int32_t* tokens_dev = nullptr;
    int32_t* bias_ids_dev = nullptr;
    float* bias_vals_dev = nullptr;
    int32_t* tokens_host = nullptr;
    int32_t* bias_ids_host = nullptr;
    float* bias_vals_host = nullptr;
    int vocab = 0;
};

constexpr std::size_t penalty_dev_bytes(int vocab) noexcept {
    if (vocab <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(vocab) * sizeof(uint32_t), k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float),
                          k_penalty_align_bytes);
}

constexpr std::size_t penalty_host_bytes() noexcept {
    return math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float),
                          k_penalty_align_bytes);
}

void bind_penalty_dev(void* base, int vocab, PenaltyBuf& out) noexcept;
void bind_penalty_host(void* base, PenaltyBuf& out) noexcept;
class LogitModifier {
  public:
    void begin(const PenaltyBuf& buf, const Sampling& sampling,
               std::span<const int32_t> prompt_ids, Stream stream);
    bool is_active() const noexcept { return has_penalties_ || num_biases_ > 0; }
    bool has_penalties() const noexcept { return has_penalties_; }

    const float* apply(const float* logits_dev, float* dst_logits_dev,
                       const int32_t* draft_tokens_dev, int rows, int64_t logits_stride_elems,
                       Stream stream) const;
    void commit(std::span<const int32_t> tokens, Stream stream);
  private:
    PenaltyBuf buf_{};
    kernels::head::PenaltyParams params_{};
    bool has_penalties_ = false;
    int repeat_last_n_ = 0;
    int tokens_host_pos_ = 0;
    int num_biases_ = 0;
    bool tokens_host_dirty_ = false;
    std::vector<int32_t> ring_;
    std::size_t ring_head_ = 0;
};

constexpr FinishReason finish_reason_of(bool cancel, bool stop, bool len) noexcept {
    return cancel ? FinishReason::cancelled
           : stop ? FinishReason::stop
           : len  ? FinishReason::length
                  : FinishReason::ctx_limit;
}

inline int clip_constrained_draft(TokenConstraint* constraint,
                                  std::span<const int32_t> draft_tokens) {
    if (constraint == nullptr || draft_tokens.empty()) return static_cast<int>(draft_tokens.size());
    const int mark = constraint->checkpoint();
    int valid = 0;
    for (int32_t tok : draft_tokens) {
        if (!constraint->try_accept(tok)) break;
        ++valid;
    }
    constraint->rollback_to(mark);
    return valid;
}

struct WideVerifyPolicy {
    int max_decode_m = 8;
    int min_wide_draft_tokens = 15;
    int max_wide_draft_tokens = draft::k_suffix_wide_max_tokens;
    bool allow_sampled = true;

    constexpr int bucket_draft_tokens(int draft_tokens) const noexcept {
        if (draft_tokens < min_wide_draft_tokens) return 0;
        const int clamped = std::min(draft_tokens, max_wide_draft_tokens);
        if (clamped >= 127) return 127;
        if (clamped >= 63) return 63;
        if (clamped >= 31) return 31;
        return 15;
    }

    int plan(const draft::Drafter& drafter, std::span<int32_t> draft_out,
             int wide_chunk_cap_tokens, int rem_ctx_tokens, int rem_gen_tokens,
             float temperature, TokenConstraint* constraint,
             int* out_raw_tokens = nullptr) const {
        if (out_raw_tokens != nullptr) *out_raw_tokens = 0;
        if (!allow_sampled && temperature > 0.0f) return 0;
        const int cap = std::min({max_wide_draft_tokens, static_cast<int>(draft_out.size()),
                                  wide_chunk_cap_tokens - 1, rem_ctx_tokens - 1,
                                  rem_gen_tokens - 1});
        const int min_cap = out_raw_tokens != nullptr ? max_decode_m : min_wide_draft_tokens;
        if (cap < min_cap) return 0;
        int raw = drafter.wide_draft_tokens(draft_out.first(static_cast<std::size_t>(cap)),
                                            allow_sampled ? 0.0f : temperature);
        if (constraint != nullptr && constraint->is_active() && raw > 0) {
            raw = clip_constrained_draft(
                constraint,
                std::span<const int32_t>(draft_out.data(), static_cast<std::size_t>(raw)));
        }
        if (out_raw_tokens != nullptr) *out_raw_tokens = raw;
        return bucket_draft_tokens(raw);
    }
};

static_assert(std::is_trivially_copyable_v<WideVerifyPolicy>);
static_assert(!std::is_polymorphic_v<WideVerifyPolicy>);

inline bool match_wide_slice(std::span<const int32_t> target_tokens,
                             std::span<const int32_t> batch_tokens, int off, int& acc_out,
                             int32_t& next_tok_out) noexcept {
    const int k_draft = static_cast<int>(batch_tokens.size()) - 1;
    const int slice_m = static_cast<int>(target_tokens.size());
    for (int j = 0; j < slice_m; ++j) {
        const int r = off + j;
        const int32_t tok = target_tokens[static_cast<std::size_t>(j)];
        if (r < k_draft) {
            if (tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
                acc_out = r + 1;
            } else {
                next_tok_out = tok;
                return true;
            }
        } else {
            next_tok_out = tok;
        }
    }
    return false;
}

struct TreeModeGuard {
    draft::Drafter& drafter;
    ~TreeModeGuard() noexcept { drafter.set_tree_mode(false, 0.0f, 0.95f, 4); }
};

struct BitmaskBuf {
    uint32_t* host_words = nullptr;
    uint32_t* dev_words = nullptr;
    int words = 0;
    int stride_words = 0;
};

bool fill_constrained_bitmasks(TokenConstraint* constraint,
                                      std::span<const int32_t> draft_tokens, uint32_t* host_dst,
                                      int words, int stride_words);
const float* apply_single_bitmask(const BitmaskBuf& bm, const float* logits_dev,
                                         float* dst_logits_dev, int vocab,
                                         int64_t logits_stride_elems,
                                         TokenConstraint* constraint, Stream stream);
void apply_batch_bitmask(const BitmaskBuf& bm, float* logits_dev, int vocab,
                                int64_t logits_stride_elems,
                                std::span<const int32_t> draft_tokens,
                                TokenConstraint* constraint, Stream stream);
int download_draft_tokens(const draft::Proposal& prop, int max_tokens,
                                 int32_t* host_count_pinned, int32_t* host_tokens_pinned,
                                 Stream stream);

template <class Inner, class Base = draft::Drafter>
class SuffixHybridMixin : public Base {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    bool has_taps() const noexcept override { return inner_.has_taps(); }
    std::span<const int> requested_tap_layers() const noexcept override {
        return inner_.requested_tap_layers();
    }
    int max_tokens() const noexcept override { return inner_.max_tokens(); }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override { return inner_.proposal_buffers(); }

    bool supports_tree_mode() const noexcept override { return inner_.supports_tree_mode(); }

    void set_tree_mode(bool enabled, float tree_temp, float depth_decay,
                       int max_width) noexcept override {
        tree_mode_enabled_ = enabled;
        inner_.set_tree_mode(enabled, tree_temp, depth_decay, max_width);
    }

    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override {
        inner_.set_suffix_hint(match_len, tokens);
    }

    int wide_draft_tokens(std::span<int32_t> out_tokens,
                          float temperature) const noexcept override {
        return draft::lookup_wide_suffix(suffix_, aimd_, wide_max_tokens_, out_tokens, temperature);
    }

    void on_wide_round(int proposed_tokens, int accepted_tokens) noexcept override {
        aimd_.on_round(proposed_tokens, accepted_tokens);
    }

    void reset(Stream stream) override {
        inner_.reset(stream);
        suffix_.reset();
        aimd_.reset();
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        if (!tokens.empty()) suffix_.append(start_token_pos, tokens);
        inner_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override {
        if (!accepted_tokens.empty()) suffix_.append(first_accepted_pos, accepted_tokens);
        inner_.finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                            first_accepted_pos, stream);
    }

    void save_checkpoint(Stream stream) override {
        inner_.save_checkpoint(stream);
        suffix_.save_checkpoint();
    }

    void restore_checkpoint(Stream stream) override {
        inner_.restore_checkpoint(stream);
        suffix_.restore_checkpoint();
        aimd_.reset();
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return inner_.checkpoint_read_spans();
    }

    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return inner_.checkpoint_write_spans();
    }

    std::span<const int32_t> context_tokens() const noexcept override {
        return inner_.context_tokens();
    }

    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override {
        return inner_.can_adopt_checkpoint(ctx_tokens);
    }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        if (!inner_.adopt_checkpoint(ctx_tokens, stream)) return false;
        suffix_.reset();
        suffix_.save_checkpoint();
        aimd_.reset();
        return true;
    }

  protected:
    template <class... Args>
    SuffixHybridMixin(std::string_view fp_tag, const draft::Settings& settings, int max_ctx_tokens,
                      int32_t placeholder_id, Args&&... inner_args)
        : inner_(std::forward<Args>(inner_args)...),
          suffix_(std::max(max_ctx_tokens, draft::k_suffix_hist_cap), placeholder_id),
          placeholder_id_(placeholder_id),
          wide_max_tokens_(draft::wide_max_tokens(settings.max_tokens_explicit,
                                                  settings.max_tokens)) {
        if (settings.suffix_corpus_path.has_value()) {
            suffix_.load_corpus(*settings.suffix_corpus_path);
        }
        uint64_t fp = math::fnv1a64(fp_tag);
        fp = math::hash_combine(fp, inner_.fingerprint_hash());
        fp = math::hash_combine(fp, suffix_.corpus_fingerprint());
        fingerprint_hash_ = fp;
    }

    std::optional<draft::SuffixMatch> strong_suffix_match(float temperature) const noexcept {
        if (temperature > 0.0f) return std::nullopt;
        const draft::SuffixMatch m = suffix_.lookup(std::min(inner_.max_tokens(),
                                                             draft::k_suffix_max_tokens));
        if (m.is_strong()) return m;
        return std::nullopt;
    }

    Inner inner_;
    draft::SuffixIndex suffix_;
    draft::SuffixAimd aimd_{};
    int32_t placeholder_id_ = 0;
    int wide_max_tokens_ = draft::k_suffix_wide_max_tokens;
    uint64_t fingerprint_hash_ = 0;
    bool tree_mode_enabled_ = false;
};

}
