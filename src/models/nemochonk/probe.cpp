#include "models/nemochonk/probe.h"
#include "models/nemochonk/prompt_format.h"

#include "core/strata.h"
#include "models/common/probe_view.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::models::nemochonk {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("nemochonk") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::nemochonk_nano_95b_a7b(); }

int manifest_int(const nlohmann::json& root, std::initializer_list<const char*> keys, int fallback) {
    for (const char* key : keys) {
        const auto it = root.find(key);
        if (it != root.end() && it->is_number_integer()) return it->get<int>();
    }
    return fallback;
}

float manifest_float(const nlohmann::json& root, std::initializer_list<const char*> keys, float fallback) {
    for (const char* key : keys) {
        const auto it = root.find(key);
        if (it != root.end() && it->is_number()) return it->get<float>();
    }
    return fallback;
}

int shape_dimension(const strata::TensorInfo& tensor, std::size_t index, int fallback) {
    if (index >= tensor.shape.size()) return fallback;
    const int64_t value = tensor.shape[index];
    if (value <= 0 || value > std::numeric_limits<int>::max()) {
        throw std::out_of_range("nemochonk tensor dimension exceeds config range");
    }
    return static_cast<int>(value);
}

void parse_strata(const strata::File& file, const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    cfg.num_layers = manifest_int(root, {"n_megatron_blocks", "num_megatron_blocks"}, cfg.num_layers);
    cfg.num_visits = manifest_int(root, {"n_logical_sublayers", "num_logical_sublayers"}, cfg.num_visits);
    cfg.full_visits = manifest_int(root, {"n_dsa_layers", "num_dsa_layers"}, cfg.full_visits);
    cfg.q_heads = manifest_int(root, {"dsa_q_heads", "num_attention_heads"}, cfg.q_heads);
    cfg.kv_heads = manifest_int(root, {"dsa_kv_heads", "num_key_value_heads"}, cfg.kv_heads);
    cfg.head_dim = manifest_int(root, {"dsa_head_dim", "head_dim"}, cfg.head_dim);
    cfg.experts = manifest_int(root, {"num_experts_per_layer", "num_experts", "n_experts"}, cfg.experts);
    cfg.top_k = manifest_int(root, {"experts_top_k", "num_experts_per_tok"}, cfg.top_k);
    cfg.rms_norm_eps = manifest_float(root, {"rms_eps", "rms_norm_eps"}, cfg.rms_norm_eps);

    const int vocab_size = manifest_int(root, {"vocab_size"}, 0);
    if (vocab_size > 0) cfg.vocab_size = vocab_size;
    if (const strata::TensorInfo* embedding = file.find("tok_embeddings.weight");
        embedding != nullptr && embedding->shape.size() >= 2) {
        if (vocab_size == 0) cfg.vocab_size = shape_dimension(*embedding, 0, cfg.vocab_size);
        cfg.hidden = shape_dimension(*embedding, 1, cfg.hidden);
    }
    if (const strata::TensorInfo* output = file.find("output.weight");
        output != nullptr && vocab_size == 0 && cfg.vocab_size == 0 && output->shape.size() >= 2) {
        cfg.vocab_size = shape_dimension(*output, 0, cfg.vocab_size);
    }
    if (const strata::TensorInfo* norm = file.find("norm.weight");
        norm != nullptr && !norm->shape.empty() && cfg.hidden == 0) {
        cfg.hidden = shape_dimension(*norm, 0, cfg.hidden);
    }
    cfg.vocab_padded = cfg.vocab_size;

    const int expert_hidden = manifest_int(root, {"expert_hidden_dim", "moe_intermediate_size"}, 0);
    if (expert_hidden > 0) {
        cfg.inter_size = expert_hidden;
        cfg.shared_inter_size = expert_hidden;
    } else if (const strata::TensorInfo* shared = file.find("layers.0.shared_experts.w1.weight");
               shared != nullptr && !shared->shape.empty()) {
        cfg.inter_size = shape_dimension(*shared, 0, cfg.inter_size);
        cfg.shared_inter_size = cfg.inter_size;
    }
    cfg.rope_kind = RopeKind::none;
    cfg.has_vision = file.profile() == 3;
    cfg.has_mtp = root.contains("dmtp5") ||
                  (root.contains("architecture") && root["architecture"].is_string() &&
                   root["architecture"].get<std::string>().find("dmtp5") != std::string::npos);
}

}  // namespace

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::nemochonk,
        .name = "nemochonk",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = nullptr,
        .parse_gguf = nullptr,
        .parse_strata = &parse_strata,
        .chat_dialect = &chat_dialect,
    };
    return k_family;
}

}  // namespace seppia::models::nemochonk
