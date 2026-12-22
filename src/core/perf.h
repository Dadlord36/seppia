#pragma once

#include <cstddef>
#include <mutex>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define SEPPIA_HAS_NVTX 1
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace seppia::perf {

struct Gate {
    bool seen = false;
    bool off = false;
    bool warn_off = false;
    std::string reason;

    void hit(bool active, std::string_view off_reason = {}, bool is_warn = true) {
        seen = true;
        if (!active && (!off || (is_warn && !warn_off))) {
            off = true;
            warn_off = is_warn;
            reason = off_reason.empty() ? std::string("unknown") : std::string(off_reason);
        }
    }

    void hit(bool active, const char* off_reason, bool is_warn = true) {
        hit(active, off_reason ? std::string_view(off_reason) : std::string_view{}, is_warn);
    }
};

using Sink = std::function<void(const struct Summary&)>;

void set_sink(Sink sink);
void set_console_echo(bool enabled);

struct RoundPhases {
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
    double replay_ms = 0.0;
    double host_gap_ms = 0.0;
    double sample_ms = 0.0;
    int width_hist[8]{};
    int wide_rounds = 0;
    int wide_proposed_tokens = 0;
    int replay_rounds = 0;
    int replay_tokens = 0;
    int plain_steps = 0;

    bool any() const noexcept {
        return draft_ms > 0.0 || verify_ms > 0.0 || rollback_ms > 0.0 || replay_ms > 0.0 ||
               host_gap_ms > 0.0 || sample_ms > 0.0 || wide_rounds > 0 || wide_proposed_tokens > 0 ||
               replay_rounds > 0 || replay_tokens > 0 || plain_steps > 0;
    }
};

struct Summary {
    std::string_view kv_format = "unknown";
    std::string_view reuse_mode = "none";
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int generated_tokens = 0;
    int spec_rounds = 0;
    int spec_accepted_tokens = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double ttft_s = 0.0;
    RoundPhases qwen4{};
};

struct State {
    Gate decode_graph;
    Gate spec_graph;
    Gate l2_hints;
    Gate prefill_gemm_pin;
    Gate sliding_l2_split;
    Gate moe_mma;
    mutable std::mutex notes_mu;
    std::unordered_map<std::string, std::pair<std::size_t, std::string>> notes;
    mutable RoundPhases qwen4_pending{};

    void reset();
    void note(const char* tag, const char* reason);
    void set_qwen4_phases(const RoundPhases& phases) noexcept { qwen4_pending = phases; }
    void emit(const Summary& summary) const;
};

State& state();

struct Range {
    explicit Range(const char* name, bool active = true) noexcept : active_(active) {
#ifdef SEPPIA_HAS_NVTX
        if (active_) nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    ~Range() noexcept {
#ifdef SEPPIA_HAS_NVTX
        if (active_) nvtxRangePop();
#endif
    }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;

  private:
    bool active_ = true;
};

}  // namespace seppia::perf
