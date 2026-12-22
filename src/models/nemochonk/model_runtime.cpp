#include "models/nemochonk/model_runtime.h"

#include "core/cuda_check.h"
#include "models/common/registry.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::nemochonk {
namespace {

int initial_context(const RuntimeConfig& cfg, const edit::Plan& edit_plan) {
    if (cfg.max_ctx_tokens <= 0) throw std::invalid_argument("nemochonk: context must be positive");
    if (edit_plan.is_active()) throw std::invalid_argument("nemochonk: edit plans are not supported");
    if (!cfg.loras.empty()) throw std::invalid_argument("nemochonk: LoRA is not supported");
    if (cfg.ple_path.has_value()) throw std::invalid_argument("nemochonk: PLE is not supported");
    if (cfg.vision_path.has_value() && !cfg.vision_disabled) {
        throw std::invalid_argument("nemochonk: vision is not supported");
    }
    if (cfg.enable_spec) throw std::invalid_argument("nemochonk: speculative decoding is not supported");
    const ModelConfig model = cfg.model.hidden > 0 ? cfg.model : ModelConfig::nemochonk_nano_95b_a7b();
    if (model.hidden != 3072 || model.vocab_size != 262144) {
        throw std::invalid_argument("nemochonk: unsupported model shape");
    }
    return std::min(cfg.max_ctx_tokens, 2048);
}

bool is_stop_token(int32_t token, std::span<const int32_t> stop_ids) {
    return std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end();
}

}  // namespace

NemoChonkRuntime::NemoChonkRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::nemochonk_nano_95b_a7b()),
      edit_plan_(std::move(edit_plan)),
      policy_(cfg.policy),
      engine_(cfg.model_path, initial_context(cfg, edit_plan_), cfg.profile_json) {}

void NemoChonkRuntime::bind_drafter(draft::Drafter* drafter) {
    if (drafter != nullptr) throw std::invalid_argument("nemochonk: drafters are not supported");
}

void NemoChonkRuntime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    const int cap_tokens = cfg_.cap_ctx_tokens > 0 ? cfg_.cap_ctx_tokens : engine_.max_ctx_tokens();
    if (fitted_ctx_tokens <= 0 || fitted_ctx_tokens > cap_tokens) {
        throw std::invalid_argument("nemochonk: fitted context exceeds the configured cap");
    }
    engine_.reset_context(fitted_ctx_tokens);
    pending_tokens_.clear();
    pending_position_ = 0;
}

void NemoChonkRuntime::reset_state() {
    engine_.reset();
    pending_tokens_.clear();
    pending_position_ = 0;
}

void NemoChonkRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    if (position != engine_.position()) {
        throw std::invalid_argument("nemochonk: input position does not match runtime state");
    }
    pending_tokens_.assign(tokens.begin(), tokens.end());
    pending_position_ = position;
}

const float* NemoChonkRuntime::run_step(int m) {
    if (m <= 0 || pending_tokens_.size() != static_cast<std::size_t>(m) ||
        pending_position_ != engine_.position()) {
        throw std::invalid_argument("nemochonk: invalid single-token step inputs");
    }
    for (const int32_t token : pending_tokens_) engine_.forward_token(token);
    pending_tokens_.clear();
    return engine_.logits_dev();
}

void NemoChonkRuntime::run_greedy_step1() { (void)engine_.argmax(); }

const float* NemoChonkRuntime::decode_logits(int32_t token, int position) {
    if (position != engine_.position()) {
        throw std::invalid_argument("nemochonk: decode position does not match runtime state");
    }
    const auto profile_start = std::chrono::steady_clock::now();
    engine_.forward_token(token);
    engine_.record_request(0, 1, 0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - profile_start).count());
    return engine_.logits_dev();
}

PrefillResult NemoChonkRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    if (drafter != nullptr) throw std::invalid_argument("nemochonk: drafters are not supported");
    if (!req.images.empty()) throw std::invalid_argument("nemochonk: vision inputs are not supported");
    if (req.tokens.empty()) throw std::invalid_argument("nemochonk: prefill prompt is empty");
    if (req.start_pos != engine_.position()) {
        throw std::invalid_argument("nemochonk: prefill position does not match runtime state");
    }
    const int total = static_cast<int>(req.tokens.size());
    if (req.start_pos < 0 || total > engine_.max_ctx_tokens() - req.start_pos) {
        throw std::invalid_argument("nemochonk: prefill exceeds max_ctx_tokens");
    }

    const auto profile_start = std::chrono::steady_clock::now();
    int done = 0;
    while (done < total) {
        if (req.cancel.is_requested()) return PrefillResult{nullptr, done, true};
        engine_.forward_token(req.tokens[static_cast<std::size_t>(done)]);
        ++done;
        if (req.on_progress) req.on_progress(done);
    }
    engine_.record_request(req.tokens.size(), 0,
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - profile_start).count(),
                           0.0);
    return PrefillResult{engine_.logits_dev(), done, false};
}

SpecStats NemoChonkRuntime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    (void)prompt_ids;
    if (first_logits_dev == nullptr || first_logits_dev != engine_.logits_dev()) {
        throw std::invalid_argument("nemochonk: logits do not belong to the current runtime state");
    }
    if (start_pos != engine_.position()) {
        throw std::invalid_argument("nemochonk: decode position does not match runtime state");
    }
    if (sampling.constraint != nullptr || sampling.has_logit_modifiers()) {
        throw std::invalid_argument("nemochonk: constraints and logit modifiers are not supported");
    }

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }

    const auto profile_start = std::chrono::steady_clock::now();
    seppia::kernels::head::SamplingParams params;
    params.temperature = sampling.temperature;
    params.top_k = sampling.top_k.value_or(0);
    params.top_p = sampling.top_p;
    params.min_p = sampling.min_p;
    seppia::kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    stats.finish = FinishReason::length;
    int pos = start_pos;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }

        int32_t token = 0;
        if (static_cast<std::size_t>(step) < sampling.forced.size()) {
            token = sampling.forced[static_cast<std::size_t>(step)];
        } else if (!sampling.forced.empty()) {
            stats.finish = FinishReason::length;
            break;
        } else {
            rng.counter = static_cast<uint64_t>(step);
            token = engine_.sample(params, rng);
        }
        if (token < 0 || token >= vocab_size()) throw std::out_of_range("nemochonk: token id out of range");

        ++stats.generated_tokens;
        ++stats.rounds;
        if (on_tokens && !on_tokens(std::span<const int32_t>(&token, 1))) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (is_stop_token(token, stop_ids)) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (step + 1 >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= max_ctx_tokens()) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        engine_.forward_token(token);
        ++pos;
    }
    const std::uint64_t decode_tokens = stats.generated_tokens > 0 ? stats.generated_tokens - 1 : 0;
    engine_.record_request(0, decode_tokens, 0.0,
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - profile_start).count());
    return stats;
}

SpecStats NemoChonkRuntime::run_spec_decode(
    const float*, int, int, const Sampling&, std::span<const int32_t>, draft::Drafter&,
    const std::function<bool(std::span<const int32_t>)>&, CancelToken, std::span<const int32_t>) {
    throw std::logic_error("nemochonk: speculative decoding is not supported");
}

void NemoChonkRuntime::restore_device_checkpoint() {
    throw std::logic_error("nemochonk: device checkpoints are not supported");
}

void NemoChonkRuntime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    if (logits_dev == nullptr || out_host.size() < static_cast<std::size_t>(vocab_size())) {
        throw std::invalid_argument("nemochonk: invalid logits host buffer");
    }
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(vocab_size()) * sizeof(float),
                               cudaMemcpyDeviceToHost, engine_.stream()));
    engine_.record_transfer(TransferKind::d2h, static_cast<std::size_t>(vocab_size()) * sizeof(float));
    cuda::sync_download(engine_.stream());
}

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<NemoChonkRuntime>(cfg, std::move(edit_plan));
}

void register_family() { register_factory(ArchFamily::nemochonk, &make_runtime); }

}  // namespace seppia::models::nemochonk
