#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace seppia::models::nemochonk {

enum class TransferKind : std::uint8_t { h2d, d2h };

struct RequestTotals {
    std::uint64_t prefill_requests = 0;
    std::uint64_t prefill_tokens = 0;
    std::uint64_t decode_requests = 0;
    std::uint64_t decode_tokens = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
};

struct MemorySnapshot {
    std::uint64_t model_hash = 0;
    std::uint64_t gpu_free_bytes = 0;
    std::uint64_t gpu_total_bytes = 0;
    std::uint64_t gpu_used_bytes = 0;
    std::size_t major_buffer_bytes = 0;
    std::size_t trunk_bytes = 0;
    std::size_t trunk_bf16_bytes = 0;
    std::size_t output_bytes = 0;
    std::size_t dequant_bytes = 0;
    std::size_t expert_slab_bytes = 0;
    std::size_t expert_pool_bytes = 0;
    std::uint64_t expert_cache_slots = 0;
    std::uint64_t expert_cache_slots_per_layer = 0;
    std::uint64_t expert_cache_hits = 0;
    std::uint64_t expert_cache_misses = 0;
    std::size_t blas_workspace_bytes = 0;
    std::size_t gdp_state_bytes = 0;
    std::size_t dsa_state_bytes = 0;
};

class Profiler {
  public:
    explicit Profiler(std::filesystem::path output);

    bool enabled() const noexcept { return !output_.empty(); }

    class Scope {
      public:
        Scope(Profiler& profiler, std::string_view name);
        ~Scope();
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

      private:
        Profiler* profiler_ = nullptr;
        std::string_view name_;
        std::chrono::steady_clock::time_point start_{};
        bool active_ = false;
    };

    void add_stage(std::string_view name, double seconds) noexcept;
    void record_request(std::uint64_t prefill_tokens, std::uint64_t decode_tokens,
                        double prefill_s, double decode_s) noexcept;
    void add_transfer(TransferKind kind, std::size_t bytes) noexcept;
    void write_json(const MemorySnapshot& memory, std::string_view model_path) const;

  private:
    struct StageStats {
        std::uint64_t calls = 0;
        double total_s = 0.0;
        double max_s = 0.0;
    };

    struct TransferStats {
        std::uint64_t calls = 0;
        std::uint64_t bytes = 0;
    };

    std::filesystem::path output_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, StageStats> stages_;
    RequestTotals requests_;
    TransferStats h2d_{};
    TransferStats d2h_{};
};

}  // namespace seppia::models::nemochonk
