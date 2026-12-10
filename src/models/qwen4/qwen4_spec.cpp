#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/perf.h"
#include "models/common/spec_helpers.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

BitmaskBuf bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

int32_t sample_token_host(State& st, int vocab_size, Stream stream, const nn::Sampler& sampler,
                          kernels::head::SamplerRng& rng, const kernels::head::Workspace& hws,
                          const float* logits_dev, const LogitModifier& modifier,
                          TokenConstraint* constraint) {
    const float* modified =
        modifier.apply(logits_dev, st.dev_logits, nullptr, 1, vocab_size, stream);
    const float* masked = apply_single_bitmask(bitmask_buf(st), modified, st.dev_logits,
                                               vocab_size, vocab_size, constraint, stream);
    nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(), stream);
    if (sampler.params.temperature <= 0.0f) {
        sampler.argmax(c, {masked, 1, vocab_size}, st.dev_argmax, vocab_size, hws);
    } else {
        sampler.sample(c, {masked, 1, vocab_size}, rng, st.dev_argmax, vocab_size, hws);
    }
    CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    return *st.host_out_token_pinned;
}

using PhaseClock = std::chrono::steady_clock;

double phase_ms(PhaseClock::time_point from, PhaseClock::time_point to) noexcept {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

struct PhaseReporter {
    perf::RoundPhases& phases;
    ~PhaseReporter() noexcept {
        if (phases.any()) perf::state().set_qwen4_phases(phases);
    }
};

struct RouteDrain {
    RouteRecorder* recorder = nullptr;
    cudaStream_t stream = nullptr;
    ~RouteDrain() {
        if (recorder != nullptr) recorder->drain(stream);
    }
};

// Bandit width control: epsilon-greedy over discrete step-cost arms, EMA reward
// (accepted+1)/round_ms (alpha 0.3); first 3 rounds forced to the base arm.
struct WidthBandit {
    static constexpr float k_arms[5] = {0.05f, 0.10f, 0.15f, 0.25f, 0.40f};
    float ema[5] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    int cur = 2;
    int rounds_done = 0;
    uint64_t rng_state = 0;

    void reset(float base_ratio, uint64_t seed) noexcept {
        float best_dist = 1e30f;
        cur = 2;
        for (int i = 0; i < 5; ++i) {
            const float d = std::fabs(k_arms[i] - base_ratio);
            if (d < best_dist) {
                best_dist = d;
                cur = i;
            }
        }
        for (int i = 0; i < 5; ++i) ema[i] = -1.0f;
        rounds_done = 0;
        rng_state = seed ^ 0x9E3779B97F4A7C15ULL;
    }

    float on_round(float reward) noexcept {
        ema[cur] = ema[cur] < 0.0f ? reward : 0.7f * ema[cur] + 0.3f * reward;
        ++rounds_done;
        if (rounds_done >= 3) {
            rng_state = math::splitmix64(rng_state);
            if (rng_state % 10u == 0u) {
                cur = static_cast<int>((rng_state >> 8) % 5u);
            } else {
                int best = 0;
                for (int i = 1; i < 5; ++i) {
                    if (ema[i] > ema[best]) best = i;
                }
                cur = best;
            }
        }
        return k_arms[cur];
    }
};

// AIMD width control: EMA acceptance ratio >= 0.75 widens (mult x0.9), <= 0.5 narrows
// (x1.1); mid-band follows the (accepted+1)/verify_ms EMA trend (x0.95 up, x1.05 down).
struct WidthAimd {
    float mult = 1.0f;
    float ema_ratio = -1.0f;
    float ema_eff = -1.0f;

    void on_round(int proposed, int accepted, double verify_round_ms) noexcept {
        if (proposed <= 0) return;
        const float prev_eff = ema_eff;
        const float ratio = static_cast<float>(std::clamp(accepted, 0, proposed)) /
                            static_cast<float>(proposed);
        ema_ratio = ema_ratio < 0.0f ? ratio : 0.8f * ema_ratio + 0.2f * ratio;
        if (verify_round_ms > 0.0) {
            const float eff =
                static_cast<float>(accepted + 1) / static_cast<float>(verify_round_ms);
            ema_eff = ema_eff < 0.0f ? eff : 0.8f * ema_eff + 0.2f * eff;
        }
        if (ema_ratio >= 0.75f) {
            mult = std::max(0.5f, mult * 0.9f);
        } else if (ema_ratio <= 0.5f) {
            mult = std::min(2.0f, mult * 1.1f);
        } else if (prev_eff >= 0.0f && ema_eff > prev_eff) {
            mult = std::max(0.5f, mult * 0.95f);
        } else if (prev_eff >= 0.0f && ema_eff < prev_eff) {
            mult = std::min(2.0f, mult * 1.05f);
        }
    }
};

}

std::unique_ptr<RouteRecorder> make_route_recorder(const std::string& path, int layers) {
    constexpr int k_cap_rounds = 1024;
    constexpr int k_pairs = k_max_decode_m * k_top_k;
    const std::size_t top_bytes = static_cast<std::size_t>(k_cap_rounds) *
                                  static_cast<std::size_t>(layers) * k_pairs * sizeof(int32_t);
    const std::size_t mask_bytes = static_cast<std::size_t>(k_cap_rounds) *
                                   static_cast<std::size_t>(layers) * k_pairs;
    auto pinned = cuda::try_map(top_bytes + mask_bytes);
    if (!pinned) {
        perf::state().note("route_recorder_off", "qwen4: route recorder mapped alloc failed");
        return nullptr;
    }
    auto rec = std::make_unique<RouteRecorder>();
    rec->pinned = std::move(*pinned);
    rec->top_ring = reinterpret_cast<int32_t*>(rec->pinned.data());
    rec->mask_ring = reinterpret_cast<uint8_t*>(rec->pinned.data()) + top_bytes;
    rec->mask_offset_bytes = top_bytes;
    rec->cap_rounds = k_cap_rounds;
    rec->layers = layers;
    rec->pairs = k_pairs;
    rec->path = path;
    std::memset(rec->pinned.data(), 0, top_bytes + mask_bytes);
    return rec;
}

void RouteRecorder::record(cudaStream_t stream, int layer_idx, const int32_t* top_idx, int pairs_n,
                           const kernels::moe::cache::Table& cache) {
    const std::size_t slot = meta.size();
    if (slot >= static_cast<std::size_t>(cap_rounds) || layer_idx < 0 || layer_idx >= layers) {
        return;
    }
    const int n = std::min(pairs_n, pairs);
    auto* top_dst = top_ring + (slot * static_cast<std::size_t>(layers) + layer_idx) * pairs;
    auto* mask_dst = reinterpret_cast<uint8_t*>(pinned.device_ptr()) + mask_offset_bytes +
                     (slot * static_cast<std::size_t>(layers) + layer_idx) * pairs;
    kernels::moe::cache::route_hit_mask(cache, top_idx, n, mask_dst, stream);
    CUDA_CHECK(cudaMemcpyAsync(top_dst, top_idx, static_cast<std::size_t>(n) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
}

void RouteRecorder::drain(cudaStream_t stream) {
    if (meta.empty()) return;
    cuda::sync_download(stream);
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (out) {
        const int32_t header[5] = {0x514f5254, request_id, static_cast<int32_t>(meta.size()), layers,
                                   pairs};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        const std::size_t layer_pairs = static_cast<std::size_t>(layers) * pairs;
        const std::vector<int32_t> zero_top(layer_pairs, 0);
        const std::vector<uint8_t> zero_mask(layer_pairs, 0);
        for (std::size_t r = 0; r < meta.size(); ++r) {
            const RoundMeta& m = meta[r];
            const int32_t rec[15] = {m.request_id, m.pos, m.width, m.k_draft, m.accepted, m.next_tok,
                                     m.wide,     m.anchor, m.draft[0], m.draft[1], m.draft[2],
                                     m.draft[3], m.draft[4], m.draft[5], m.draft[6]};
            out.write(reinterpret_cast<const char*>(rec), sizeof(rec));
            const bool have_ring = r < static_cast<std::size_t>(cap_rounds);
            out.write(reinterpret_cast<const char*>(have_ring ? top_ring + r * layer_pairs
                                                              : zero_top.data()),
                      layer_pairs * sizeof(int32_t));
            out.write(reinterpret_cast<const char*>(have_ring ? mask_ring + r * layer_pairs
                                                              : zero_mask.data()),
                      layer_pairs);
        }
    }
    meta.clear();
    ++request_id;
}

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    for (int i = 0; i < m; ++i) {
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
        state_->host_tokens_pinned[i] = tokens[static_cast<std::size_t>(i)];
    }
    state_->host_pos_pinned[0] = static_cast<int64_t>(position);
    state_->host_pos_pinned[1] = static_cast<int64_t>(position) + state_->rope_pos_delta;
    state_->last_set_m = m;
    state_->cur_pos = position;

    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned, 2 * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream_.get()));
}

const float* Qwen4Runtime::run_step(int m) { return run_decode_impl(m, true, false); }

const float* Qwen4Runtime::run_step_eager(int m) { return run_decode_impl(m, false, false); }

void Qwen4Runtime::run_greedy_step1() {
    const float* logits = run_decode_impl(1, true, false);
    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                              state_->decode_scratch.capacity_bytes(), stream_.get());
    nn::Sampler sampler{};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    sampler.argmax(c, {logits, 1, model_.vocab_size}, state_->dev_argmax, model_.vocab_size, hws);
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    if (position < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->token_history.push_back(token);
    state_->cur_pos = position + 1;
    return logits;
}

Qwen4Runtime::WideVerifyOut Qwen4Runtime::verify_wide_round(
    std::span<const int32_t> batch_tokens, int round_pos, bool need_dflash_taps,
    const nn::Sampler& sampler, const kernels::head::Workspace& hws, const LogitModifier& modifier,
    TokenConstraint* constraint, draft::Drafter& drafter) {
    const int m = static_cast<int>(batch_tokens.size());
    const int k_draft = m - 1;
    copy_wide_checkpoint(true);
    const WidePassOut wp = run_wide_layers(batch_tokens, round_pos, 0, need_dflash_taps, true);

    WideVerifyOut out{0, 0, wp.taps_ptr};
    const nn::LmHead lm_head = make_lm_head();
    const int c_mark = constraint != nullptr ? constraint->checkpoint() : 0;
    bool mismatch = false;
    for (int off = 0; off < m && !mismatch; off += k_max_decode_m) {
        const int slice_m = std::min(k_max_decode_m, m - off);
        nn::Ctx lm_ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                       state_->decode_scratch.capacity_bytes(), stream_.get());
        const nn::Tensor<const __nv_bfloat16> h_slice{
            wp.final_h.data + static_cast<std::size_t>(off) * model_.hidden, slice_m,
            model_.hidden};
        lm_head.forward(lm_ctx, h_slice, {state_->dev_logits, slice_m, model_.vocab_size});
        const float* slice_logits = modifier.apply(state_->dev_logits, state_->dev_logits, nullptr,
                                                   slice_m, model_.vocab_size, stream_.get());
        if (constraint != nullptr) {
            const std::span<const int32_t> slice_draft =
                slice_m > 1 ? batch_tokens.subspan(static_cast<std::size_t>(off + 1),
                                                   static_cast<std::size_t>(slice_m - 1))
                            : std::span<const int32_t>{};
            apply_batch_bitmask(bitmask_buf(*state_), state_->dev_logits, model_.vocab_size,
                                model_.vocab_size, slice_draft, constraint, stream_.get());
            slice_logits = state_->dev_logits;
        }
        sampler.argmax(lm_ctx, {slice_logits, slice_m, model_.vocab_size}, state_->dev_argmax,
                       model_.vocab_size, hws);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_tokens_pinned, state_->dev_argmax,
                                   static_cast<std::size_t>(slice_m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());

        for (int j = 0; j < slice_m; ++j) {
            const int r = off + j;
            const int32_t target_tok = state_->host_draft_tokens_pinned[j];
            if (r < k_draft) {
                if (target_tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
                    out.accepted = r + 1;
                } else {
                    out.next_tok = target_tok;
                    mismatch = true;
                    break;
                }
            } else {
                out.next_tok = target_tok;
            }
        }
        if (!mismatch && constraint != nullptr && off + slice_m < m) {
            for (int j = 0; j < slice_m; ++j) {
                constraint->accept(batch_tokens[static_cast<std::size_t>(off + j + 1)]);
            }
        }
    }
    if (constraint != nullptr) constraint->rollback_to(c_mark);
    drafter.on_wide_round(k_draft, out.accepted);
    return out;
}

const uint16_t* Qwen4Runtime::replay_wide_accepted(std::span<const int32_t> tokens, int round_pos,
                                                   bool need_dflash_taps,
                                                   const uint16_t* decode_taps_dev) {
    copy_wide_checkpoint(false);
    const int n = static_cast<int>(tokens.size());
    if (n <= k_max_decode_m) {
        set_inputs(tokens, round_pos);
        (void)run_decode_impl(n, true, false);
        return decode_taps_dev;
    }
    return run_wide_layers(tokens, round_pos, 1, need_dflash_taps, false).taps_ptr;
}

void Qwen4Runtime::rollback_recurrent_to(int accepted_idx) {
    SEPPIA_CHECK(accepted_idx >= 0 && accepted_idx < k_max_decode_m - 1,
                 "qwen4: invalid rollback snapshot index");
    kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions,
                                           state_->rollback_regions_count,
                                           state_->rollback_total_ctas, accepted_idx, stream_.get());
}

SpecStats Qwen4Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0ULL};
    LogitModifier modifier;
    modifier.begin(state_->penalty_buf, sampling, prompt_ids, stream_.get());

    TokenConstraint* constraint = sampling.constraint.get();
    perf::RoundPhases phases{};
    const PhaseReporter phase_reporter{phases};
    const RouteDrain route_drain{route_recorder_.get(), stream_.get()};
    auto select_token = [&](const float* logits_dev, int gen_idx) -> int32_t {
        if (static_cast<std::size_t>(gen_idx) < sampling.forced.size()) {
            return sampling.forced[static_cast<std::size_t>(gen_idx)];
        }
        return sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                                 logits_dev, modifier, constraint);
    };

    const float* logits = first_logits_dev;
    int pos = start_pos;
    stats.finish = FinishReason::length;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const auto sample_t0 = PhaseClock::now();
        const int32_t tok = select_token(logits, step);
        const auto sample_t1 = PhaseClock::now();
        phases.sample_ms += phase_ms(sample_t0, sample_t1);
        phases.plain_steps += 1;
        phases.width_hist[0] += 1;
        if (constraint != nullptr) constraint->accept(tok);
        modifier.commit(std::span<const int32_t>(&tok, 1), stream_.get());
        ++stats.generated_tokens;
        ++stats.rounds;

        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            if (!on_tokens(emitted)) {
                stats.finish = FinishReason::cancelled;
                break;
            }
        }
        if (is_stop_token(tok, stop_ids)) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (step + 1 >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        logits = decode_logits(tok, pos);
        if (route_recorder_ != nullptr) {
            RouteRecorder::RoundMeta rm{};
            rm.request_id = route_recorder_->request_id;
            rm.pos = pos;
            rm.width = 1;
            rm.anchor = tok;
            route_recorder_->meta.push_back(rm);
        }
        ++pos;
        phases.host_gap_ms += phase_ms(sample_t1, PhaseClock::now());
    }

    stats.round_phases = phases;
    return stats;
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    if (!sampling.forced.empty() || state_->gdn_conv_snap.empty()) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel, prompt_ids);
    }

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0ULL};
    LogitModifier modifier;
    modifier.begin(state_->penalty_buf, sampling, prompt_ids, stream_.get());
    const kernels::head::VerifyScratch vsc{state_->verify_probs, state_->verify_resid, nullptr,
                                           nullptr};

    TokenConstraint* constraint = sampling.constraint.get();
    perf::RoundPhases phases{};
    const PhaseReporter phase_reporter{phases};
    const RouteDrain route_drain{route_recorder_.get(), stream_.get()};
    const auto anchor_t0 = PhaseClock::now();
    int32_t anchor =
        sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                          first_logits_dev, modifier, constraint);
    phases.sample_ms += phase_ms(anchor_t0, PhaseClock::now());
    if (constraint != nullptr) constraint->accept(anchor);
    modifier.commit(std::span<const int32_t>(&anchor, 1), stream_.get());
    ++stats.generated_tokens;
    if (on_tokens) {
        const std::array<int32_t, 1> emitted{anchor};
        if (!on_tokens(emitted)) {
            stats.finish = FinishReason::cancelled;
            stats.round_phases = phases;
            return stats;
        }
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        stats.round_phases = phases;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        stats.round_phases = phases;
        return stats;
    }

    int pos = start_pos;
    if (pos >= state_->max_ctx) {
        stats.finish = FinishReason::ctx_limit;
        stats.round_phases = phases;
        return stats;
    }

    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
    const uint16_t* const taps_dev =
        wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                      : (drafter.has_taps() ? state_->dev_taps : nullptr);

    const int wide_chunk_cap = prefill_chunk_cap();
    const bool can_wide_verify = (sampler.params.temperature <= 0.0f) && !modifier.has_penalties() &&
                                 (wide_ckpt_bytes() <= state_->snap_scratch_bytes) &&
                                 (wide_chunk_cap > k_max_decode_m);
    const bool need_dflash_taps = drafter.has_taps() && num_taps_ > 0;

    WidthAimd width_aimd{};
    WidthBandit width_bandit{};
    const bool aimd_on = drafter.adaptive_width_enabled();
    const bool bandit_on = drafter.width_bandit_enabled();
    if (bandit_on) {
        width_bandit.reset(drafter.configured_step_cost_ratio(), rng.seed);
        drafter.set_step_cost_ratio(WidthBandit::k_arms[width_bandit.cur]);
    } else if (aimd_on) {
        drafter.set_step_cost_ratio(1.0f);
    }
    drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    draft::Proposal prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), stream_.get());
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> batch_tokens{};
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> committed{};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        const int round_pos = pos;

        int wide_k = 0;
        if (can_wide_verify) {
            const auto wide_t0 = PhaseClock::now();
            const int wide_cap = std::min({draft::k_suffix_wide_max_tokens, wide_chunk_cap - 1,
                                           rem_ctx - 1, rem_gen - 1});
            if (wide_cap >= k_max_decode_m) {
                wide_k = drafter.wide_draft_tokens(
                    std::span<int32_t>(batch_tokens.data() + 1, static_cast<std::size_t>(wide_cap)),
                    sampler.params.temperature);
                if (constraint != nullptr && wide_k > 0) {
                    wide_k = clip_constrained_draft(
                        constraint, std::span<const int32_t>(batch_tokens.data() + 1,
                                                             static_cast<std::size_t>(wide_k)));
                }
            }
            phases.draft_ms += phase_ms(wide_t0, PhaseClock::now());
        }

        const bool is_wide = wide_k >= k_max_decode_m;
        int k_draft = 0;
        int accepted = 0;
        int32_t next_tok = 0;
        const uint16_t* round_taps_ptr = taps_dev;
        PhaseClock::time_point accept_t1{};
        double round_verify_ms = 0.0;
        double round_draft_ms = 0.0;
        double round_rollback_ms = 0.0;

        if (is_wide) {
            k_draft = wide_k;
            batch_tokens[0] = anchor;
            const auto verify_t0 = PhaseClock::now();
            const WideVerifyOut wv = verify_wide_round(
                std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(k_draft + 1)),
                round_pos, need_dflash_taps, sampler, hws, modifier, constraint, drafter);
            accept_t1 = PhaseClock::now();
            phases.verify_ms += phase_ms(verify_t0, accept_t1);
            phases.wide_rounds += 1;
            phases.wide_proposed_tokens += wide_k;
            accepted = wv.accepted;
            next_tok = wv.next_tok;
            round_taps_ptr = wv.taps_ptr;
        } else {
            const int max_k =
                std::min({prop.max_tokens, k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
            const auto draft_t0 = PhaseClock::now();
            k_draft = download_draft_tokens(prop, max_k, state_->host_draft_count_pinned,
                                            state_->host_draft_tokens_pinned, stream_.get());

            if (constraint != nullptr && k_draft > 0) {
                k_draft = clip_constrained_draft(
                    constraint, std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                         static_cast<std::size_t>(k_draft)));
            }
            round_draft_ms = phase_ms(draft_t0, PhaseClock::now());
            phases.draft_ms += round_draft_ms;

            if (k_draft == 0) {
                const auto fb_t0 = PhaseClock::now();
                const float* logits = decode_logits(anchor, round_pos);
                pos = round_pos + 1;
                const int32_t single_tok =
                    sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                                      logits, modifier, constraint);
                const auto fb_t1 = PhaseClock::now();
                phases.verify_ms += phase_ms(fb_t0, fb_t1);
                phases.width_hist[0] += 1;
                if (route_recorder_ != nullptr) {
                    RouteRecorder::RoundMeta rm{};
                    rm.request_id = route_recorder_->request_id;
                    rm.pos = round_pos;
                    rm.width = 1;
                    rm.anchor = anchor;
                    rm.next_tok = single_tok;
                    route_recorder_->meta.push_back(rm);
                }
                if (constraint != nullptr) constraint->accept(single_tok);
                modifier.commit(std::span<const int32_t>(&single_tok, 1), stream_.get());
                ++stats.generated_tokens;
                ++stats.rounds;
                bool hit_cancel = false;
                if (on_tokens) {
                    const std::array<int32_t, 1> emitted{single_tok};
                    if (!on_tokens(emitted)) hit_cancel = true;
                }
                const bool hit_stop = is_stop_token(single_tok, stop_ids);
                const bool hit_len = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx = pos >= state_->max_ctx;
                if (hit_cancel || hit_stop || hit_len || hit_ctx || cancel.is_requested()) {
                    drafter.finish_round({}, nullptr, taps_dev, round_pos + 1, stream_.get());
                    stats.finish =
                        finish_reason_of(hit_cancel || cancel.is_requested(), hit_stop, hit_len);
                    break;
                }
                const std::array<int32_t, 1> verified{single_tok};
                anchor = single_tok;
                phases.host_gap_ms += phase_ms(fb_t1, PhaseClock::now());
                prop = drafter.advance(verified, nullptr, taps_dev, round_pos + 1,
                                       sampler.params.temperature, next_draft_seed(),
                                       stream_.get());
                continue;
            }

            const int m = k_draft + 1;
            batch_tokens[0] = anchor;
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    state_->host_draft_tokens_pinned[i];
            }

            const auto verify_t0 = PhaseClock::now();
            set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                       round_pos);
            const float* logits = run_decode_impl(m, true, true);
            logits = modifier.apply(logits, state_->dev_logits, state_->dev_tokens + 1, m,
                                    model_.vocab_size, stream_.get());
            if (constraint != nullptr) {
                apply_batch_bitmask(bitmask_buf(*state_), state_->dev_logits, model_.vocab_size,
                                    model_.vocab_size,
                                    std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                             static_cast<std::size_t>(k_draft)),
                                    constraint, stream_.get());
            }

            draft::Proposal clipped = prop;
            clipped.max_tokens = k_draft;
            clipped.host_count = k_draft;
            clipped.count_dev = nullptr;
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            sampler.verify(c, {logits, m, model_.vocab_size}, clipped, rng, state_->dev_accept,
                           model_.vocab_size, vsc, hws);
            CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       stream_.get()));
            cuda::sync_download(stream_.get());
            accept_t1 = PhaseClock::now();
            round_verify_ms = phase_ms(verify_t0, accept_t1);
            phases.verify_ms += round_verify_ms;
            phases.width_hist[m - 1] += 1;

            accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
            next_tok = state_->host_accept_pinned->next;
        }

        for (int i = 0; i < accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = batch_tokens[static_cast<std::size_t>(i + 1)];
        }
        committed[static_cast<std::size_t>(accepted)] = next_tok;

        const int round_len = accepted + 1;
        bool hit_stop = false;
        int emit_n = 0;
        for (int i = 0; i < round_len; ++i) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        stats.rounds += 1;
        stats.accepted_tokens += accepted;
        stats.generated_tokens += emit_n;

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
        const bool pre_terminal = cancel.is_requested() || hit_stop || hit_len || hit_ctx;
        // keep_acc is invariant to the on_tokens result: a callback cancel truncates at
        // emit_n-1 == accepted when no stop/len truncation already applied, so rollback
        // can launch before the callback and overlap its host time.
        const int keep_acc = pre_terminal ? std::max(0, emit_n - 1) : accepted;

        if (keep_acc < k_draft) {
            const auto rollback_t0 = PhaseClock::now();
            if (is_wide) {
                round_taps_ptr = replay_wide_accepted(
                    std::span<const int32_t>(batch_tokens.data(),
                                             static_cast<std::size_t>(keep_acc + 1)),
                    round_pos, need_dflash_taps, taps_dev);
                round_rollback_ms = phase_ms(rollback_t0, PhaseClock::now());
                phases.replay_ms += round_rollback_ms;
                phases.replay_rounds += 1;
                phases.replay_tokens += keep_acc + 1;
            } else {
                rollback_recurrent_to(keep_acc);
                round_rollback_ms = phase_ms(rollback_t0, PhaseClock::now());
                phases.rollback_ms += round_rollback_ms;
            }
        }
        bool hit_cancel = cancel.is_requested();
        if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
            hit_cancel = true;
        }
        const bool terminal = pre_terminal || hit_cancel;
        if (route_recorder_ != nullptr) {
            RouteRecorder::RoundMeta rm{};
            rm.request_id = route_recorder_->request_id;
            rm.pos = round_pos;
            rm.width = is_wide ? 0 : k_draft + 1;
            rm.k_draft = k_draft;
            rm.accepted = accepted;
            rm.next_tok = next_tok;
            rm.wide = is_wide ? 1 : 0;
            rm.anchor = anchor;
            for (int i = 0; i < std::min(k_draft, k_max_decode_m - 1); ++i) {
                rm.draft[i] = batch_tokens[static_cast<std::size_t>(i + 1)];
            }
            route_recorder_->meta.push_back(rm);
        }
        for (int i = 0; i <= keep_acc; ++i) {
            state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
        }
        pos = round_pos + keep_acc + 1;
        state_->cur_pos = pos;

        if (terminal) {
            phases.host_gap_ms += phase_ms(accept_t1, PhaseClock::now());
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, round_taps_ptr, round_pos + 1, stream_.get());
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
            break;
        }

        if (constraint != nullptr) {
            for (int i = 0; i < round_len; ++i) {
                constraint->accept(committed[static_cast<std::size_t>(i)]);
            }
        }
        modifier.commit(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            stream_.get());
        anchor = next_tok;
        phases.host_gap_ms += phase_ms(accept_t1, PhaseClock::now());
        if (!is_wide && bandit_on) {
            if (k_draft > 0) {
                const double round_ms = round_draft_ms + round_verify_ms + round_rollback_ms;
                const float reward =
                    round_ms > 0.0 ? static_cast<float>(accepted + 1) /
                                         static_cast<float>(round_ms)
                                   : 0.0f;
                drafter.set_step_cost_ratio(width_bandit.on_round(reward));
            }
        } else if (aimd_on && !is_wide) {
            width_aimd.on_round(k_draft, accepted, round_verify_ms);
            drafter.set_step_cost_ratio(width_aimd.mult);
        }
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, round_taps_ptr, round_pos + 1, sampler.params.temperature, next_draft_seed(),
            stream_.get());
    }

    stats.round_phases = phases;
    return stats;
}

}  // namespace seppia::models::qwen4
