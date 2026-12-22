#pragma once

#include "models/common/model.h"
#include "models/nemochonk/runtime.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace seppia::models::nemochonk {

class NemoChonkRuntime final : public ModelRuntime {
  public:
    NemoChonkRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~NemoChonkRuntime() override = default;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return engine_.stream(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return engine_.model_hash(); }
    std::string_view family_name() const noexcept override { return "nemochonk"; }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return engine_.max_ctx_tokens(); }
    kv::Format kv_format() const noexcept override { return kv::Format::bf16; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return {}; }

    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter* drafter) override;
    std::size_t finalize_reserve_bytes() const noexcept override {
        const int cap_tokens = cfg_.cap_ctx_tokens > 0 ? cfg_.cap_ctx_tokens : engine_.max_ctx_tokens();
        return engine_.context_growth_reserve_bytes(cap_tokens);
    }
    void finalize_ctx_and_graphs(int fitted_ctx_tokens) override;
    void reset_state() override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override { return run_step(m); }
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel,
                               std::span<const int32_t> prompt_ids = {}) override;
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel,
                              std::span<const int32_t> prompt_ids = {}) override;

    bool supports_device_checkpoint() const noexcept override { return false; }
    std::size_t checkpoint_bytes() const noexcept override { return 0; }
    std::size_t full_rows_bytes(int tokens) const noexcept override {
        (void)tokens;
        return 0;
    }
    void save_device_checkpoint() override {}
    void restore_device_checkpoint() override;
    bool can_adopt_device_checkpoint(std::span<const int32_t> metadata,
                                     std::span<const int32_t> tokens) const override {
        (void)metadata;
        (void)tokens;
        return false;
    }
    bool adopt_device_checkpoint(std::span<const int32_t> metadata,
                                 std::span<const int32_t> tokens) override {
        (void)metadata;
        (void)tokens;
        return false;
    }
    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const override {
        (void)tokens;
        return {};
    }
    std::vector<DeviceSpan> park_write_spans(int tokens) override {
        (void)tokens;
        return {};
    }
    const float* checkpoint_logits_dev() const noexcept override { return nullptr; }
    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;

  private:
    RuntimeConfig cfg_{};
    ModelConfig model_{};
    edit::Plan edit_plan_{};
    weights::Policy policy_{};
    Engine engine_;
    std::vector<int32_t> pending_tokens_;
    int pending_position_ = 0;
};

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
void register_family();

}  // namespace seppia::models::nemochonk
