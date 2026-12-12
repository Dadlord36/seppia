#pragma once

#include "core/checkpoint.h"
#include "lora/lora.h"
#include "seppia/model_config.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::qwen4 {

bool has_exl3_module(const checkpoint::Bundle& bundle, std::string_view stem);
bool has_hf_linear(const checkpoint::Bundle& bundle, std::string_view weight_name);

struct LoraMap {
    const checkpoint::Bundle* bundle = nullptr;
    bool is_gguf = false;
    std::string hf_prefix;
    std::string embed_name;
    std::string head_name;
    int num_layers = 0;
    int full_iv = 0;
    int q_rows = 0;
    int kv_rows = 0;
    int gdn_qkv_dim = 0;
    int gdn_val_dim = 0;
    int gdn_v_heads = 0;
    int idx_q_rows = 0;
    int hc_lowrank = 0;
};

bool parse_layer_key(std::string_view key, int num_layers, int& out_layer,
                     std::string_view& out_part) noexcept;
std::optional<lora::Alias> resolve_lora_alias(const void* ctx, std::string_view raw_key);
std::vector<lora::Linear> collect_dense_linears(const LoraMap& m, const ModelConfig& model,
                                                bool is_embed_host);

}  // namespace seppia::models::qwen4
