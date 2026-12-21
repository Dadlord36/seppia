#include "seppia/engine.h"

#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/session.h"
#include "engine/options.h"
#include "image/image.h"
#include "models/common/dflash2.h"
#include "models/common/model.h"
#include "models/common/registry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia {
namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{320} << 20;

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int64_t ns_since_epoch(std::chrono::steady_clock::time_point t) noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

constexpr double k_ns_to_s = 1e-9;



void validate_prompt_images(const Prompt& prompt, bool has_vision, int tile_px) {
    if (!prompt.images.empty() && !has_vision) {
        throw std::invalid_argument("LiveEngine::generate: prompt has images but vision is disabled");
    }
    const int64_t n = static_cast<int64_t>(prompt.ids.size());
    int64_t end = 0;
    int64_t total_img_tokens = 0;
    for (const PromptImage& img : prompt.images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 ||
            img.rgb->size() != static_cast<std::size_t>(img.height_px) *
                                   static_cast<std::size_t>(img.width_px) * 3) {
            throw std::invalid_argument("LiveEngine::generate: invalid prompt image dimensions");
        }
        const int tokens = image::tokens(img.height_px, img.width_px, tile_px);
        if (img.token_pos < end || static_cast<int64_t>(img.token_pos) + tokens > n) {
            throw std::invalid_argument("LiveEngine::generate: prompt images overlap or out of bounds");
        }
        end = static_cast<int64_t>(img.token_pos) + tokens;
        total_img_tokens += tokens;
    }

    int64_t negative_count = 0;
    for (int32_t id : prompt.ids) {
        if (id < 0) ++negative_count;
    }
    bool covered = negative_count == total_img_tokens;
    for (const PromptImage& img : prompt.images) {
        const int tokens = image::tokens(img.height_px, img.width_px, tile_px);
        for (int k = 0; covered && k < tokens; ++k) {
            covered = prompt.ids[static_cast<std::size_t>(img.token_pos + k)] < 0;
        }
    }
    if (!covered) {
        throw std::invalid_argument(
            "LiveEngine::generate: negative token ids do not match prompt image spans");
    }
}

std::string derive_model_id(std::string_view family, edit::Kind edit_kind) {
    const std::string base = family == "qwen4" ? "qwen4-35b-a3b"
                             : family == "nemochonk" ? "nemochonk-nano-95b-a7b"
                                                     : "inkling-2-mini";
    if (edit_kind == edit::Kind::ablation || edit_kind == edit::Kind::combined) {
        return base + "-abliterated";
    }
    return base;
}

class LiveEngine final : public Engine {
  public:
    explicit LiveEngine(const Options& options) : device_index_(options.device_index) {
        const auto t_start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaSetDevice(device_index_));

        const gpu::Facts facts = gpu::read(device_index_);
        const ResolvedOptions resolved = resolve_options(options, facts, free_vram_bytes());

#ifdef NDEBUG
        (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

        register_builtin_models();
        const models::DetectedModel detected = models::detect_model(resolved.options.model_path);
        const bool enable_spec = detected.family != models::ArchFamily::nemochonk &&
                                 resolved.profile.drafter != draft::Kind::none;
        models::RuntimeConfig cfg = make_runtime_config(
            resolved, facts, resolved.options.use_pruned_unembed, enable_spec);
        cfg.model = detected.config;
        edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr, cfg.model);
        runtime_ = models::open_model(cfg, std::move(edit_plan));

        const draft::SharedWeights shared_weights = runtime_->shared_drafter_weights();
        draft::Settings draft_settings = resolved.options.drafter;
        if (draft_settings.step_cost_ratio < 0.0f && runtime_->experts_are_iq()) {
            draft_settings.step_cost_ratio = 0.095f;
        }
        const std::optional<draft::Kind> requested = resolved.options.overrides.drafter;
        const bool wants_dflash2 =
            !requested || *requested == draft::Kind::dflash2 || *requested == draft::Kind::hybrid;
        if (!draft_settings.weights_path.has_value() && wants_dflash2) {
            draft_settings.weights_path = find_dflash2(resolved.options.model_path);
        }
        const bool has_dflash2_path = draft_settings.weights_path.has_value() &&
                                      dflash2::is_dflash2_checkpoint(*draft_settings.weights_path);
        const bool has_native_mtp = runtime_->has_native_mtp();
        draft::Kind drafter_kind = resolved.profile.drafter;
        if (!requested && has_dflash2_path && drafter_kind != draft::Kind::none) {
            drafter_kind = draft::Kind::hybrid;
        }
        if (runtime_->family_name() != "inkling2" && !requested) {
            if (has_dflash2_path) {
                drafter_kind = draft::Kind::hybrid;
            } else if (has_native_mtp) {
                drafter_kind = draft::Kind::mtp;
            } else if (drafter_kind == draft::Kind::dspark ||
                       drafter_kind == draft::Kind::hybrid ||
                       drafter_kind == draft::Kind::mtp) {
                drafter_kind = draft::Kind::none;
            }
        }
        if (runtime_->family_name() == "nemochonk" && requested &&
            *requested != draft::Kind::none) {
            throw std::invalid_argument("nemochonk: drafters are not supported");
        }
        if (runtime_->family_name() == "nemochonk" && !requested) drafter_kind = draft::Kind::none;
        if (draft_settings.suffix_corpus_path.has_value() &&
            (drafter_kind == draft::Kind::dflash2 || drafter_kind == draft::Kind::dspark ||
             drafter_kind == draft::Kind::mtp)) {
            drafter_kind = draft::Kind::hybrid;
        }
        if (shared_weights.embed.data == nullptr &&
            (drafter_kind == draft::Kind::dspark || drafter_kind == draft::Kind::dflash2 ||
             drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::hybrid)) {
            drafter_kind = draft::Kind::none;
        }
        if (resolved.options.overrides.draft.has_value()) {
            draft_settings.weight_format = *resolved.options.overrides.draft;
        } else if (drafter_kind == draft::Kind::dflash2 ||
                   (drafter_kind == draft::Kind::hybrid && has_dflash2_path)) {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::bf16)
                    ? weights::DenseFormat::bf16
                    : weights::DenseFormat::int8;
        } else {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::int8)
                    ? weights::DenseFormat::int8
                    : weights::DenseFormat::bf16;
        }
        const bool use_native_mtp =
            has_native_mtp &&
            (drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::dspark ||
             (drafter_kind == draft::Kind::hybrid && !has_dflash2_path));
        const std::size_t fit_margin_bytes =
            k_auto_fit_margin_bytes + runtime_->finalize_reserve_bytes();
        const int draft_ctx =
            fit_ctx_or_throw(resolved, fit_margin_bytes, "open_engine", runtime_->config(),
                             runtime_->kv_format());
        if (drafter_kind != draft::Kind::none) {
            log::progress("load", "done=0 total=0 label=" +
                                      std::string(draft::name_of(drafter_kind)) + " drafter");
        }
        if (use_native_mtp) {
            drafter_ = runtime_->make_native_drafter(drafter_kind, draft_settings, draft_ctx);
        } else {
            drafter_ = draft::make(drafter_kind, draft_settings, facts,
                                   resolved.options.use_cuda_graphs, resolved.options.model_path,
                                   &shared_weights, draft_ctx, runtime_->stream());
        }
        runtime_->bind_drafter(drafter_.get());

        log::progress("load", "done=0 total=0 label=warmup");
        const int fitted_ctx =
            drafter_ ? std::min(draft_ctx,
                                fit_ctx_or_throw(resolved, fit_margin_bytes, "open_engine",
                                                 runtime_->config(), runtime_->kv_format()))
                     : draft_ctx;
        runtime_->finalize_ctx_and_graphs(fitted_ctx);

        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        gpu::Precision precision = resolved.profile.precision;
        if (!resolved_policy.w13_expert.empty()) precision.w13_expert = resolved_policy.w13_expert[0];
        if (!resolved_policy.w2_expert.empty()) precision.w2_expert = resolved_policy.w2_expert[0];
        const bool is_exl3_model = (precision.w13_expert == weights::ExpertFormat::exl3) ||
                                   (resolved_policy.head == weights::DenseFormat::exl3);
        if (is_exl3_model && !resolved_policy.wproj.empty()) {
            precision.dense = resolved_policy.wproj[0];
        }
        precision.kv = runtime_->kv_format();
        kv_format_ = precision.kv;

        tier::Fingerprint fp{};
        fp.model_hash = runtime_->model_hash();
        fp.policy_hash = weights::hash(resolved_policy);
        fp.edit_hash = runtime_->edit_plan().hash;
        fp.drafter_hash = drafter_ ? drafter_->fingerprint_hash() : 0;
        fp.kv_format = kv_format_;
        fingerprint_ = fp;

        std::size_t drafter_ckpt_bytes = 0;
        if (drafter_) {
            for (const ConstDeviceSpan& sp : drafter_->checkpoint_read_spans()) {
                drafter_ckpt_bytes += sp.packed_bytes();
            }
        }
        const std::size_t full_snapshot_bytes =
            runtime_->checkpoint_bytes() + runtime_->full_rows_bytes(runtime_->max_ctx_tokens()) +
            drafter_ckpt_bytes;
        store_ = tier::make(resolved.options.tier, fp, full_snapshot_bytes);
        session_ = std::make_unique<Session>(*runtime_, drafter_.get(), store_.get(),
                                             resolved.options.tier.min_park_tokens);

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        model_id_ = derive_model_id(runtime_->family_name(), runtime_->edit_plan().kind);

        LiveStats st{};
        st.model_id = model_id_;
        st.gpu_name = std::string(facts.name.data());
        st.gpu_cc = facts.cc();
        st.gpu_sms = facts.sms;
        st.vram_used_bytes = total_bytes - free_bytes;
        st.vram_total_bytes = total_bytes;
        st.ready_s = seconds_since(t_start);
        st.precision_name = gpu::describe(precision);
        if (resolved_policy.head == weights::DenseFormat::exl3) {
            st.precision_name.append(" head=exl3");
        }
        st.dense_summary = weights::summarize(resolved_policy);
        st.kv_format = kv_format_;
        st.kv_bytes = kv::total_bytes(kv_format_, runtime_->max_ctx_tokens(), runtime_->config());
        st.max_ctx_tokens = runtime_->max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        st.drafter = drafter_ ? drafter_->kind() : draft::Kind::none;
        if (drafter_) st.drafter_label = std::string(drafter_->display_name());
        st.drafter_min_confidence = resolved.options.drafter.min_confidence;
        st.edit_kind = runtime_->edit_plan().kind;
        st.has_vision = runtime_->has_vision();
        st.parking = store_ ? store_->stats() : tier::Stats{};

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
    }

    ~LiveEngine() noexcept override {
        (void)cudaSetDevice(device_index_);
        if (runtime_) cuda::drain_teardown(runtime_->stream());
    }

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return runtime_->max_ctx_tokens(); }
    bool has_vision() const noexcept override { return runtime_->has_vision(); }
    int vision_tile_px() const noexcept override { return runtime_->vision_tile_px(); }

    LiveStats live_stats() const override {
        LiveStats out;
        {
            std::lock_guard lock(stats_mu_);
            out = cached_stats_;
        }
        if (store_) out.parking = store_->stats();
        {
            LiveProgress& pg = out.progress;
            pg.phase = static_cast<ProgressPhase>(
                live_phase_.load(std::memory_order_acquire));
            pg.prompt_tokens = live_prompt_tokens_.load(std::memory_order_relaxed);
            pg.reused_tokens = live_reused_tokens_.load(std::memory_order_relaxed);
            pg.prefill_done_tokens = live_prefill_done_tokens_.load(std::memory_order_relaxed);
            pg.prefill_total_tokens = live_prefill_total_tokens_.load(std::memory_order_relaxed);
            pg.generated_tokens = live_generated_tokens_.load(std::memory_order_relaxed);
            pg.ctx_used_tokens = live_ctx_used_tokens_.load(std::memory_order_relaxed);
            const int64_t started_ns = progress_started_ns_.load(std::memory_order_relaxed);
            if (pg.phase != ProgressPhase::idle && started_ns > 0) {
                const int64_t now_ns =
                    ns_since_epoch(std::chrono::steady_clock::now());
                pg.elapsed_s = static_cast<double>(now_ns - started_ns) * k_ns_to_s;
                if (pg.phase == ProgressPhase::prefill) {
                    pg.prefill_s = pg.elapsed_s;
                } else {
                    pg.ttft_s =
                        static_cast<double>(ttft_ns_.load(std::memory_order_relaxed)) *
                        k_ns_to_s;
                    pg.prefill_s = pg.ttft_s;
                    pg.decode_s =
                        static_cast<double>(now_ns -
                                            decode_started_ns_.load(std::memory_order_relaxed)) *
                        k_ns_to_s;
                }
                if (pg.ctx_used_tokens > 0) out.used_ctx_tokens = pg.ctx_used_tokens;
            }
        }
        return out;
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel,
                           const std::function<void(int)>& on_prefill) override {
        if (prompt.ids.empty()) {
            throw std::invalid_argument("LiveEngine::generate: prompt is empty");
        }
        if (max_new_tokens < 0) {
            throw std::invalid_argument("LiveEngine::generate: max_new_tokens must be non-negative");
        }
        validate_prompt_images(prompt, runtime_->has_vision(), runtime_->vision_tile_px());
        CUDA_CHECK(cudaSetDevice(device_index_));

        const int prompt_tokens = static_cast<int>(prompt.ids.size());
        const int max_ctx = runtime_->max_ctx_tokens();
        if (prompt_tokens >= max_ctx) {
            throw std::invalid_argument("LiveEngine::generate: prompt of " +
                                        std::to_string(prompt_tokens) +
                                        " tokens does not fit max_ctx " + std::to_string(max_ctx));
        }

        int budget = max_new_tokens;
        if (!sampling.forced.empty()) {
            budget = std::min(budget, static_cast<int>(sampling.forced.size()));
        }

        int verify_reserve = 0;
        if (drafter_ != nullptr && !runtime_->verify_widths().empty()) {
            verify_reserve = *std::max_element(runtime_->verify_widths().begin(),
                                               runtime_->verify_widths().end());
        }
        const bool use_spec = drafter_ != nullptr && (prompt_tokens + verify_reserve < max_ctx);
        const int ctx_budget = max_ctx - prompt_tokens - (use_spec ? verify_reserve : 0);
        const bool hit_ctx_cap = budget > ctx_budget;
        if (hit_ctx_cap) budget = std::max(0, ctx_budget);

        GenerateStats stats{};
        stats.prompt_tokens = prompt_tokens;
        const auto t_req = std::chrono::steady_clock::now();
        begin_progress(prompt_tokens);

        try {
            bool prefill_reported = false;
            const Session::PrefillOutcome pre = session_->prepare_and_prefill(
                prompt, cancel, [&](int reused, int done, int total) {
                    prefill_reported = true;
                    note_prefill_progress(reused, done, total);
                });
            if (!prefill_reported) {
                note_prefill_progress(pre.reused_tokens, 0,
                                      prompt_tokens - pre.reused_tokens);
            }
            stats.reuse = pre.reuse;
            stats.reused_tokens = pre.reused_tokens;
            if (on_prefill) {
                on_prefill(pre.cancelled ? 0 : pre.reused_tokens);
            }

            if (pre.cancelled) {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = FinishReason::cancelled;
                session_->forget_state();
                finalize_request_metrics(stats);
                return stats;
            }

            if (budget == 0) {
                cuda::sync_download(runtime_->stream());
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
                finalize_request_metrics(stats);
                return stats;
            }

            bool saw_first = false;
            auto decode_t0 = t_req;
            std::vector<int32_t> generated;
            generated.reserve(static_cast<std::size_t>(budget));
            auto emit_cb = [&](std::span<const int32_t> chunk) -> bool {
                const bool is_first = !saw_first && !chunk.empty();
                std::chrono::steady_clock::time_point t_first{};
                if (is_first) {
                    t_first = std::chrono::steady_clock::now();
                    stats.ttft_s = std::chrono::duration<double>(t_first - t_req).count();
                    stats.prefill_s = stats.ttft_s;
                    decode_t0 = t_first;
                    saw_first = true;
                }
                generated.insert(generated.end(), chunk.begin(), chunk.end());
                note_generated_progress(static_cast<int>(generated.size()), is_first, t_first);
                const bool keep_going = on_tokens ? on_tokens(chunk) : true;
                if (is_first && keep_going && budget > 1) {
                    session_->park_checkpoint_async();
                }
                return keep_going;
            };

            const models::SpecStats dec =
                use_spec
                    ? runtime_->run_spec_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                stop_ids, *drafter_, emit_cb, cancel, prompt.ids)
                    : runtime_->run_plain_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                 stop_ids, emit_cb, cancel, prompt.ids);
            cuda::sync_download(runtime_->stream());

            if (saw_first) {
                stats.decode_s = dec.generated_tokens > 1 ? seconds_since(decode_t0) : 0.0;
            } else {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.decode_s = 0.0;
            }
            stats.generated_tokens = dec.generated_tokens;
            stats.spec_rounds = dec.rounds;
            stats.spec_accepted_tokens = dec.accepted_tokens;
            stats.finish = (hit_ctx_cap && dec.finish == FinishReason::length)
                               ? FinishReason::ctx_limit
                               : dec.finish;

            const std::size_t materialized = generated.empty() ? 0 : generated.size() - 1;
            const bool drafter_synced =
                drafter_ == nullptr || use_spec || materialized == 0;
            session_->note_decoded(std::span<const int32_t>(generated.data(), materialized),
                                   drafter_synced);
            finalize_request_metrics(stats);
            return stats;
        } catch (...) {
            finish_progress();
            session_->forget_state();
            refresh_vram_cache();
            throw;
        }
    }

    WarmStats warm_prefix(std::span<const int32_t> prefix) override {
        if (prefix.empty()) throw std::invalid_argument("LiveEngine::warm_prefix: prefix is empty");
        if (static_cast<int>(prefix.size()) >= runtime_->max_ctx_tokens()) {
            throw std::invalid_argument("LiveEngine::warm_prefix: prefix of " + std::to_string(prefix.size()) +
                                        " tokens does not fit max_ctx " +
                                        std::to_string(runtime_->max_ctx_tokens()));
        }
        if (store_ == nullptr) {
            throw std::runtime_error("LiveEngine::warm_prefix: KV parking is disabled (pass --kv-disk)");
        }
        CUDA_CHECK(cudaSetDevice(device_index_));
        const auto t0 = std::chrono::steady_clock::now();
        try {
            const Session::PrefillOutcome pre = session_->prepare_and_prefill(Prompt{prefix, {}}, {});
            cuda::sync_download(runtime_->stream());
            WarmStats out;
            out.prefix_tokens = static_cast<int>(prefix.size());
            out.reused_tokens = pre.reused_tokens;
            out.reuse = pre.reuse;
            out.prefill_s = seconds_since(t0);
            out.parked = session_->park_checkpoint(true);
            out.fingerprint = fingerprint_;
            out.parking = store_->stats();
            refresh_vram_cache();
            return out;
        } catch (...) {
            session_->forget_state();
            refresh_vram_cache();
            throw;
        }
    }

  private:
    void begin_progress(int prompt_tokens) {
        const int64_t now_ns = ns_since_epoch(std::chrono::steady_clock::now());
        progress_started_ns_.store(now_ns, std::memory_order_relaxed);
        decode_started_ns_.store(now_ns, std::memory_order_relaxed);
        ttft_ns_.store(0, std::memory_order_relaxed);
        live_prompt_tokens_.store(prompt_tokens, std::memory_order_relaxed);
        live_reused_tokens_.store(0, std::memory_order_relaxed);
        live_prefill_done_tokens_.store(0, std::memory_order_relaxed);
        live_prefill_total_tokens_.store(0, std::memory_order_relaxed);
        live_generated_tokens_.store(0, std::memory_order_relaxed);
        live_ctx_used_tokens_.store(0, std::memory_order_relaxed);
        live_phase_.store(static_cast<int>(ProgressPhase::prefill),
                          std::memory_order_release);
    }

    void note_prefill_progress(int reused_tokens, int done_tokens, int total_tokens) {
        live_reused_tokens_.store(reused_tokens, std::memory_order_relaxed);
        live_prefill_done_tokens_.store(done_tokens, std::memory_order_relaxed);
        live_prefill_total_tokens_.store(total_tokens, std::memory_order_relaxed);
        live_ctx_used_tokens_.store(reused_tokens + done_tokens,
                                     std::memory_order_relaxed);
    }

    void note_generated_progress(int generated_tokens, bool first_token,
                                 std::chrono::steady_clock::time_point first_at) {
        live_generated_tokens_.store(generated_tokens, std::memory_order_relaxed);
        live_ctx_used_tokens_.store(
            live_prompt_tokens_.load(std::memory_order_relaxed) + generated_tokens,
            std::memory_order_relaxed);
        if (first_token) {
            const int64_t first_ns = ns_since_epoch(first_at);
            decode_started_ns_.store(first_ns, std::memory_order_relaxed);
            ttft_ns_.store(first_ns - progress_started_ns_.load(std::memory_order_relaxed),
                           std::memory_order_relaxed);
            live_phase_.store(static_cast<int>(ProgressPhase::decode),
                              std::memory_order_release);
        }
    }

    void finish_progress() {
        live_phase_.store(static_cast<int>(ProgressPhase::idle),
                          std::memory_order_release);
    }

    void refresh_vram_cache() noexcept {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return;
        std::lock_guard lock(stats_mu_);
        cached_stats_.vram_used_bytes = total_bytes - free_bytes;
        cached_stats_.vram_total_bytes = total_bytes;
        if (session_) cached_stats_.used_ctx_tokens = session_->used_ctx_tokens();
        if (store_) cached_stats_.parking = store_->stats();
    }

    void finalize_request_metrics(const GenerateStats& stats) {
        finish_progress();
        perf::state().emit(perf::Summary{
            .kv_format = kv::name_of(kv_format_),
            .reuse_mode = name_of(stats.reuse),
            .prompt_tokens = stats.prompt_tokens,
            .reused_tokens = stats.reused_tokens,
            .generated_tokens = stats.generated_tokens,
            .spec_rounds = stats.spec_rounds,
            .spec_accepted_tokens = stats.spec_accepted_tokens,
            .prefill_s = stats.prefill_s,
            .decode_s = stats.decode_s,
            .ttft_s = stats.ttft_s,
        });

        refresh_vram_cache();
        std::lock_guard lock(stats_mu_);
        cached_stats_.last_request = stats;
    }

    int device_index_ = 0;
    std::string model_id_;
    kv::Format kv_format_ = kv::Format::int8;
    tier::Fingerprint fingerprint_{};
    std::unique_ptr<models::ModelRuntime> runtime_;
    std::unique_ptr<draft::Drafter> drafter_;
    std::unique_ptr<tier::Store> store_;
    std::unique_ptr<Session> session_;

    mutable std::mutex stats_mu_;
    LiveStats cached_stats_{};
    std::atomic<int> live_phase_{static_cast<int>(ProgressPhase::idle)};
    std::atomic<int> live_prompt_tokens_{0};
    std::atomic<int> live_reused_tokens_{0};
    std::atomic<int> live_prefill_done_tokens_{0};
    std::atomic<int> live_prefill_total_tokens_{0};
    std::atomic<int> live_generated_tokens_{0};
    std::atomic<int> live_ctx_used_tokens_{0};
    std::atomic<int64_t> progress_started_ns_{0};
    std::atomic<int64_t> decode_started_ns_{0};
    std::atomic<int64_t> ttft_ns_{0};
};

}  // namespace

std::optional<std::filesystem::path> find_dflash2(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path abs = fs::absolute(model_path, ec).lexically_normal();
    fs::path dir = fs::is_directory(abs, ec) ? abs : abs.parent_path();
    if (dir.filename().empty()) dir = dir.parent_path();
    const std::string stem = parse::ascii_lower(os::path_utf8(dir.filename()));
    const std::array<std::pair<fs::path, std::string>, 4> wanted{{
        {dir, "dflash2"},
        {dir.parent_path(), stem + "-dflash2"},
        {dir.parent_path(), stem + "_dflash2"},
        {dir.parent_path(), "dflash2"},
    }};
    for (const auto& [root, name] : wanted) {
        if (root.empty()) continue;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_directory(ec)) continue;
            if (parse::ascii_lower(os::path_utf8(it->path().filename())) != name) continue;
            if (dflash2::is_dflash2_checkpoint(it->path())) return it->path();
        }
        ec.clear();
    }
    return std::nullopt;
}

std::unique_ptr<Engine> open_engine(const Options& options) {
    return std::make_unique<LiveEngine>(options);
}

}  // namespace seppia
