#include "models/nemochonk/profiler.h"

#include "core/perf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

using Json = nlohmann::json;

double elapsed_since(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double rate(std::uint64_t tokens, double seconds) {
    return tokens > 0 && seconds > 0.0 && std::isfinite(seconds)
               ? static_cast<double>(tokens) / seconds
               : 0.0;
}

double ratio(double value, double target) {
    return target > 0.0 && std::isfinite(value) ? value / target : 0.0;
}

Json gate_json(const seppia::perf::Gate& gate) {
    return Json{{"seen", gate.seen}, {"off", gate.off}, {"warn_off", gate.warn_off}, {"reason", gate.reason}};
}

}  // namespace

Profiler::Profiler(std::filesystem::path output) : output_(std::move(output)) {}

Profiler::Scope::Scope(Profiler& profiler, std::string_view name)
    : profiler_(&profiler), name_(name), active_(profiler.enabled()) {
    if (active_) start_ = std::chrono::steady_clock::now();
}

Profiler::Scope::~Scope() {
    if (active_) profiler_->add_stage(name_, elapsed_since(start_));
}

void Profiler::add_stage(std::string_view name, double seconds) noexcept {
    if (!enabled() || name.empty() || seconds < 0.0 || !std::isfinite(seconds)) return;
    try {
        std::lock_guard<std::mutex> lock(mu_);
        auto& stats = stages_[std::string(name)];
        ++stats.calls;
        stats.total_s += seconds;
        stats.max_s = std::max(stats.max_s, seconds);
    } catch (...) {
    }
}

void Profiler::record_request(std::uint64_t prefill_tokens, std::uint64_t decode_tokens,
                              double prefill_s, double decode_s) noexcept {
    if (!enabled()) return;
    try {
        std::lock_guard<std::mutex> lock(mu_);
        if (prefill_tokens > 0 || prefill_s > 0.0) {
            ++requests_.prefill_requests;
            requests_.prefill_tokens += prefill_tokens;
            requests_.prefill_s += prefill_s;
        }
        if (decode_tokens > 0 || decode_s > 0.0) {
            ++requests_.decode_requests;
            requests_.decode_tokens += decode_tokens;
            requests_.decode_s += decode_s;
        }
    } catch (...) {
    }
}

void Profiler::add_transfer(TransferKind kind, std::size_t bytes) noexcept {
    if (!enabled()) return;
    try {
        std::lock_guard<std::mutex> lock(mu_);
        auto& stats = kind == TransferKind::h2d ? h2d_ : d2h_;
        ++stats.calls;
        stats.bytes += bytes;
    } catch (...) {
    }
}

void Profiler::write_json(const MemorySnapshot& memory, std::string_view model_path) const {
    RequestTotals requests;
    std::unordered_map<std::string, StageStats> stages;
    TransferStats h2d;
    TransferStats d2h;
    {
        std::lock_guard<std::mutex> lock(mu_);
        requests = requests_;
        stages = stages_;
        h2d = h2d_;
        d2h = d2h_;
    }

    const double prefill_rate = rate(requests.prefill_tokens, requests.prefill_s);
    const double decode_rate = rate(requests.decode_tokens, requests.decode_s);
    constexpr double k_prefill_target = 2800.0;
    constexpr double k_decode_target = 60.0;

    Json doc;
    doc["schema"] = 1;
    doc["model"]["path"] = std::string(model_path);
    doc["model"]["hash"] = memory.model_hash;
    doc["run"]["prefill_requests"] = requests.prefill_requests;
    doc["run"]["prefill_tokens"] = requests.prefill_tokens;
    doc["run"]["prefill_s"] = requests.prefill_s;
    doc["run"]["prefill_tok_s"] = prefill_rate;
    doc["run"]["decode_requests"] = requests.decode_requests;
    doc["run"]["decode_tokens"] = requests.decode_tokens;
    doc["run"]["decode_s"] = requests.decode_s;
    doc["run"]["decode_tok_s"] = decode_rate;
    doc["targets"]["prefill_tok_s"] = k_prefill_target;
    doc["targets"]["decode_tok_s"] = k_decode_target;
    doc["target_ratios"]["prefill"] = ratio(prefill_rate, k_prefill_target);
    doc["target_ratios"]["decode"] = ratio(decode_rate, k_decode_target);
    doc["target_met"]["prefill"] = prefill_rate >= k_prefill_target;
    doc["target_met"]["decode"] = decode_rate >= k_decode_target;

    std::vector<std::pair<std::string, StageStats>> sorted(stages.begin(), stages.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.second.total_s != rhs.second.total_s) return lhs.second.total_s > rhs.second.total_s;
        return lhs.first < rhs.first;
    });
    Json stage_rows = Json::array();
    for (const auto& [name, stats] : sorted) {
        Json row;
        row["name"] = name;
        row["calls"] = stats.calls;
        row["total_s"] = stats.total_s;
        row["mean_ms"] = stats.calls > 0 ? 1000.0 * stats.total_s / static_cast<double>(stats.calls) : 0.0;
        row["max_ms"] = 1000.0 * stats.max_s;
        stage_rows.push_back(std::move(row));
    }
    doc["stages"] = std::move(stage_rows);

    doc["transfers"]["h2d"]["calls"] = h2d.calls;
    doc["transfers"]["h2d"]["bytes"] = h2d.bytes;
    doc["transfers"]["d2h"]["calls"] = d2h.calls;
    doc["transfers"]["d2h"]["bytes"] = d2h.bytes;

    doc["memory"]["gpu_free_bytes"] = memory.gpu_free_bytes;
    doc["memory"]["gpu_total_bytes"] = memory.gpu_total_bytes;
    doc["memory"]["gpu_used_bytes"] = memory.gpu_used_bytes;
    doc["memory"]["major_buffer_bytes"] = memory.major_buffer_bytes;
    doc["memory"]["components"]["trunk_bytes"] = memory.trunk_bytes;
    doc["memory"]["components"]["trunk_bf16_bytes"] = memory.trunk_bf16_bytes;
    doc["memory"]["components"]["output_bytes"] = memory.output_bytes;
    doc["memory"]["components"]["dequant_bytes"] = memory.dequant_bytes;
    doc["memory"]["components"]["expert_slab_bytes"] = memory.expert_slab_bytes;
    doc["memory"]["components"]["expert_pool_bytes"] = memory.expert_pool_bytes;
    doc["memory"]["components"]["blas_workspace_bytes"] = memory.blas_workspace_bytes;
    doc["memory"]["components"]["gdp_state_bytes"] = memory.gdp_state_bytes;
    doc["memory"]["components"]["dsa_state_bytes"] = memory.dsa_state_bytes;

    const std::uint64_t expert_queries = memory.expert_cache_hits + memory.expert_cache_misses;
    doc["expert_cache"]["slots"] = memory.expert_cache_slots;
    doc["expert_cache"]["slots_per_layer"] = memory.expert_cache_slots_per_layer;
    doc["expert_cache"]["hits"] = memory.expert_cache_hits;
    doc["expert_cache"]["misses"] = memory.expert_cache_misses;
    doc["expert_cache"]["hit_rate"] = expert_queries > 0
                                          ? static_cast<double>(memory.expert_cache_hits) /
                                                static_cast<double>(expert_queries)
                                          : 0.0;

    doc["gates"]["decode_graph"] = gate_json(seppia::perf::state().decode_graph);
    doc["gates"]["spec_graph"] = gate_json(seppia::perf::state().spec_graph);
    doc["gates"]["l2_hints"] = gate_json(seppia::perf::state().l2_hints);
    doc["gates"]["prefill_gemm_pin"] = gate_json(seppia::perf::state().prefill_gemm_pin);
    doc["gates"]["sliding_l2_split"] = gate_json(seppia::perf::state().sliding_l2_split);
    doc["gates"]["moe_mma"] = gate_json(seppia::perf::state().moe_mma);

    Json notes = Json::array();
    {
        std::lock_guard<std::mutex> lock(seppia::perf::state().notes_mu);
        for (const auto& [tag, info] : seppia::perf::state().notes) {
            notes.push_back(Json{{"tag", tag}, {"count", info.first}, {"reason", info.second}});
        }
    }
    doc["notes"] = std::move(notes);

    if (!output_.parent_path().empty()) std::filesystem::create_directories(output_.parent_path());
    std::ofstream out(output_, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("nemochonk profiler: cannot open output JSON");
    out << doc.dump(2) << '\n';
    if (!out) throw std::runtime_error("nemochonk profiler: failed to write output JSON");
}

}  // namespace seppia::models::nemochonk
