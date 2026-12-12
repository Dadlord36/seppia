#include "models/qwen4/placement.h"
#include "models/qwen4/mtp.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/load_alias.h"

#include "core/cuda_check.h"
#include "core/uploader.h"
#include "core/check.h"
#include "core/log.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/cache.h"
#include "lora/lora.h"
#include "models/common/stage.h"
#include "models/common/weight_helpers.h"
#include "models/common/nvfp4_reorder.h"
#include "seppia/kv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>


namespace seppia::models::qwen4 {

bool has_exl3_module(const checkpoint::Bundle& bundle, std::string_view stem) {
    const std::string s(stem);
    return bundle.contains(s + ".trellis") && bundle.contains(s + ".suh") &&
           bundle.contains(s + ".svh");
}


bool has_hf_linear(const checkpoint::Bundle& bundle, std::string_view weight_name) {
    if (bundle.contains(weight_name)) return true;
    return has_exl3_module(bundle, lora::strip_weight_suffix(weight_name));
}


bool parse_layer_key(std::string_view key, int num_layers, int& out_layer,
                     std::string_view& out_part) noexcept {
    std::string_view rest;
    if (key.starts_with("blk.")) {
        rest = key.substr(4);
    } else if (key.starts_with("layers.")) {
        rest = key.substr(7);
    } else {
        return false;
    }
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) return false;
    int il = 0;
    for (std::size_t i = 0; i < dot; ++i) {
        const char ch = rest[i];
        if (ch < '0' || ch > '9') return false;
        il = il * 10 + (ch - '0');
        if (il >= num_layers) return false;
    }
    out_layer = il;
    out_part = rest.substr(dot + 1);
    return true;
}

std::optional<lora::Alias> resolve_lora_alias(const void* ctx, std::string_view raw_key) {
    const auto& m = *static_cast<const LoraMap*>(ctx);
    const std::string_view key = lora::strip_weight_suffix(raw_key);

    if (key == "lm_head" || key == "output") return lora::Alias{m.head_name, 0, false};
    if (key == "embed_tokens" || key == "token_embd") return lora::Alias{m.embed_name, 0, false};
    if (key == "output_hc_up" || key == "hyper_connection_mixer.input_mix_weight_up") {
        return lora::Alias{m.is_gguf ? std::string("output_hc_up.weight")
                                     : (m.hf_prefix + "hyper_connection_mixer.input_mix_weight_up.weight"),
                           0, false};
    }
    if (key == "output_hc_down" || key == "hyper_connection_mixer.input_mix_weight_down") {
        return lora::Alias{m.is_gguf ? std::string("output_hc_down.weight")
                                     : (m.hf_prefix + "hyper_connection_mixer.input_mix_weight_down.weight"),
                           0, false};
    }

    int il = 0;
    std::string_view part;
    if (!parse_layer_key(key, m.num_layers, il, part)) return std::nullopt;
    const std::string gp = "blk." + std::to_string(il) + ".";
    const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
    auto target = [&](std::string_view g, std::string_view h) -> std::string {
        return m.is_gguf ? (gp + std::string(g)) : (hp + std::string(h));
    };

    if (is_full_attn(il, m.full_iv)) {
        const bool fused_qkv = m.is_gguf && m.bundle->contains(gp + "attn_qkv.weight");
        if (part == "attn_q" || part == "self_attn.q_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_q.weight", "self_attn.q_proj.weight"),
                               0, false};
        }
        if (part == "attn_k" || part == "self_attn.k_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_k.weight", "self_attn.k_proj.weight"),
                               fused_qkv ? m.q_rows : 0, false};
        }
        if (part == "attn_v" || part == "self_attn.v_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_v.weight", "self_attn.v_proj.weight"),
                               fused_qkv ? (m.q_rows + m.kv_rows) : 0, false};
        }
        if (part == "attn_output" || part == "self_attn.o_proj") {
            return lora::Alias{target("attn_output.weight", "self_attn.o_proj.weight"), 0, false};
        }
        if (part == "indexer.q_proj" || part == "self_attn.indexer.q_proj") {
            return lora::Alias{target("indexer.q_proj.weight", "self_attn.indexer.index_qk_proj.weight"),
                               0, false};
        }
        if (part == "indexer.k_proj" || part == "self_attn.indexer.k_proj") {
            return lora::Alias{target("indexer.k_proj.weight", "self_attn.indexer.index_qk_proj.weight"),
                               m.is_gguf ? 0 : m.idx_q_rows, false};
        }
    } else {
        const bool fused_qkv_z = m.is_gguf && m.bundle->contains(gp + "attn_qkv_gate.weight");
        const bool fused_ba = m.is_gguf && m.bundle->contains(gp + "ssm_beta_alpha.weight");
        if (part == "attn_qkv" || part == "linear_attn.in_proj_qkv") {
            return lora::Alias{fused_qkv_z ? (gp + "attn_qkv_gate.weight")
                                           : target("attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
                               0, false};
        }
        if (part == "attn_gate" || part == "linear_attn.in_proj_z") {
            return lora::Alias{fused_qkv_z ? (gp + "attn_qkv_gate.weight")
                                           : target("attn_gate.weight", "linear_attn.in_proj_z.weight"),
                               fused_qkv_z ? m.gdn_qkv_dim : 0, false};
        }
        if (part == "linear_attn.in_proj_qkvz" && fused_qkv_z) {
            return lora::Alias{gp + "attn_qkv_gate.weight", 0, false};
        }
        if (part == "ssm_beta" || part == "linear_attn.in_proj_b") {
            return lora::Alias{fused_ba ? (gp + "ssm_beta_alpha.weight")
                                        : target("ssm_beta.weight", "linear_attn.in_proj_b.weight"),
                               0, false};
        }
        if (part == "ssm_alpha" || part == "linear_attn.in_proj_a") {
            return lora::Alias{fused_ba ? (gp + "ssm_beta_alpha.weight")
                                        : target("ssm_alpha.weight", "linear_attn.in_proj_a.weight"),
                               fused_ba ? m.gdn_v_heads : 0, false};
        }
        if (part == "ssm_out" || part == "linear_attn.out_proj") {
            return lora::Alias{target("ssm_out.weight", "linear_attn.out_proj.weight"), 0, false};
        }
    }

    if (part == "ffn_gate_shexp" || part == "mlp.shared_expert.gate_proj" ||
        part == "mlp.gate_proj") {
        return lora::Alias{target("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                           0, false};
    }
    if (part == "ffn_up_shexp" || part == "mlp.shared_expert.up_proj" || part == "mlp.up_proj") {
        return lora::Alias{target("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                           0, false};
    }
    if (part == "ffn_down_shexp" || part == "mlp.shared_expert.down_proj" ||
        part == "mlp.down_proj") {
        return lora::Alias{target("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
                           0, false};
    }
    if (part == "ffn_gate_inp_shexp" || part == "mlp.shared_expert_gate") {
        return lora::Alias{target("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
                           0, false};
    }
    auto map_hc = [&](std::string_view g_pfx, std::string_view h_pfx) -> std::optional<lora::Alias> {
        const std::string fused_name = gp + std::string(g_pfx) + "_down_inject.weight";
        const bool fused_di = m.is_gguf && m.bundle->contains(fused_name);
        if (part == std::string(g_pfx) + "_up" ||
            part == std::string(h_pfx) + ".input_mix_weight_up") {
            return lora::Alias{target(std::string(g_pfx) + "_up.weight",
                                      std::string(h_pfx) + ".input_mix_weight_up.weight"),
                               0, false};
        }
        if (part == std::string(g_pfx) + "_down" ||
            part == std::string(h_pfx) + ".input_mix_weight_down") {
            return lora::Alias{fused_di ? fused_name
                                        : target(std::string(g_pfx) + "_down.weight",
                                                 std::string(h_pfx) + ".input_mix_weight_down.weight"),
                               0, false};
        }
        if (part == std::string(g_pfx) + "_inject" ||
            part == std::string(h_pfx) + ".block_inject_weight") {
            return lora::Alias{fused_di ? fused_name
                                        : target(std::string(g_pfx) + "_inject.weight",
                                                 std::string(h_pfx) + ".block_inject_weight.weight"),
                               fused_di ? m.hc_lowrank : 0, false};
        }
        return std::nullopt;
    };
    if (auto a = map_hc("hc_attn", "attn_hyper_connection")) return a;
    if (auto a = map_hc("hc_ffn", "mlp_hyper_connection")) return a;
    return std::nullopt;
}

std::vector<lora::Linear> collect_dense_linears(const LoraMap& m, const ModelConfig& model,
                                                bool is_embed_host) {
    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int head_dim = model.head_dim;
    const int idx_kv_heads = model.indexer_kv_heads > 0 ? model.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int ple_embed_dim = model.ple_embed_dim > 0 ? model.ple_embed_dim : k_ple_embed_dim;

    std::vector<lora::Linear> out;
    out.reserve(static_cast<std::size_t>(m.num_layers) * 16 + 8);
    if (!is_embed_host || m.head_name == m.embed_name) {
        out.push_back({m.embed_name, vocab, hidden});
    }
    if (m.head_name != m.embed_name) {
        out.push_back({m.head_name, vocab, hidden});
    }
    if (m.is_gguf) {
        out.push_back({"output_hc_up.weight", hc_dim, m.hc_lowrank});
        out.push_back({"output_hc_down.weight", m.hc_lowrank, hc_dim});
    } else {
        out.push_back({m.hf_prefix + "hyper_connection_mixer.input_mix_weight_up.weight", hc_dim,
                       m.hc_lowrank});
        out.push_back({m.hf_prefix + "hyper_connection_mixer.input_mix_weight_down.weight",
                       m.hc_lowrank, hc_dim});
    }

    for (int il = 0; il < m.num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
        auto add_hc = [&](std::string_view g_pfx, std::string_view h_pfx) {
            if (m.is_gguf) {
                const std::string p = gp + std::string(g_pfx);
                out.push_back({p + "_up.weight", hc_dim, m.hc_lowrank});
                if (m.bundle->contains(p + "_down_inject.weight")) {
                    out.push_back({p + "_down_inject.weight", m.hc_lowrank + hc_count, hc_dim});
                } else {
                    out.push_back({p + "_down.weight", m.hc_lowrank, hc_dim});
                    out.push_back({p + "_inject.weight", hc_count, hc_dim});
                }
            } else {
                const std::string p = hp + std::string(h_pfx) + ".";
                out.push_back({p + "input_mix_weight_up.weight", hc_dim, m.hc_lowrank});
                out.push_back({p + "input_mix_weight_down.weight", m.hc_lowrank, hc_dim});
                out.push_back({p + "block_inject_weight.weight", hc_count, hc_dim});
            }
        };
        add_hc("hc_attn", "attn_hyper_connection");
        add_hc("hc_ffn", "mlp_hyper_connection");

        if (is_full_attn(il, m.full_iv)) {
            if (m.is_gguf) {
                if (m.bundle->contains(gp + "attn_qkv.weight")) {
                    out.push_back({gp + "attn_qkv.weight", m.q_rows + 2 * m.kv_rows, hidden});
                } else {
                    out.push_back({gp + "attn_q.weight", m.q_rows, hidden});
                    out.push_back({gp + "attn_k.weight", m.kv_rows, hidden});
                    out.push_back({gp + "attn_v.weight", m.kv_rows, hidden});
                }
                out.push_back({gp + "attn_output.weight", hidden, q_heads * head_dim});
                out.push_back({gp + "indexer.q_proj.weight", m.idx_q_rows, hidden});
                out.push_back({gp + "indexer.k_proj.weight", idx_kv_heads * idx_hd, hidden});
            } else {
                const std::string ap = hp + "self_attn.";
                out.push_back({ap + "q_proj.weight", m.q_rows, hidden});
                out.push_back({ap + "k_proj.weight", m.kv_rows, hidden});
                out.push_back({ap + "v_proj.weight", m.kv_rows, hidden});
                out.push_back({ap + "o_proj.weight", hidden, q_heads * head_dim});
                out.push_back({ap + "indexer.index_qk_proj.weight",
                               m.idx_q_rows + idx_kv_heads * idx_hd, hidden});
            }
        } else {
            if (m.is_gguf) {
                if (m.bundle->contains(gp + "attn_qkv_gate.weight")) {
                    out.push_back({gp + "attn_qkv_gate.weight", m.gdn_qkv_dim + m.gdn_val_dim, hidden});
                } else {
                    out.push_back({gp + "attn_qkv.weight", m.gdn_qkv_dim, hidden});
                    out.push_back({gp + "attn_gate.weight", m.gdn_val_dim, hidden});
                }
                if (m.bundle->contains(gp + "ssm_beta_alpha.weight")) {
                    out.push_back({gp + "ssm_beta_alpha.weight", 2 * m.gdn_v_heads, hidden});
                } else {
                    out.push_back({gp + "ssm_beta.weight", m.gdn_v_heads, hidden});
                    out.push_back({gp + "ssm_alpha.weight", m.gdn_v_heads, hidden});
                }
                out.push_back({gp + "ssm_out.weight", hidden, m.gdn_val_dim});
            } else {
                const std::string lp = hp + "linear_attn.";
                out.push_back({lp + "in_proj_qkv.weight", m.gdn_qkv_dim, hidden});
                out.push_back({lp + "in_proj_z.weight", m.gdn_val_dim, hidden});
                out.push_back({lp + "in_proj_b.weight", m.gdn_v_heads, hidden});
                out.push_back({lp + "in_proj_a.weight", m.gdn_v_heads, hidden});
                out.push_back({lp + "out_proj.weight", hidden, m.gdn_val_dim});
            }
        }

        if (il == model.ple_layer_idx) {
            if (m.is_gguf && m.bundle->contains(gp + "ple_key.weight")) {
                out.push_back({gp + "ple_key.weight", hc_dim, ple_embed_dim});
                out.push_back({gp + "ple_value.weight", hidden, ple_embed_dim});
            } else if (!m.is_gguf && has_hf_linear(*m.bundle, hp + "ple.key_proj.weight")) {
                out.push_back({hp + "ple.key_proj.weight", hc_dim, ple_embed_dim});
                out.push_back({hp + "ple.value_proj.weight", hidden, ple_embed_dim});
            }
        }

        if (m.is_gguf) {
            out.push_back({gp + "ffn_gate_shexp.weight", sh_inter, hidden});
            out.push_back({gp + "ffn_up_shexp.weight", sh_inter, hidden});
            out.push_back({gp + "ffn_down_shexp.weight", hidden, sh_inter});
            out.push_back({gp + "ffn_gate_inp_shexp.weight", 1, hidden});
        } else {
            const std::string mp = hp + "mlp.";
            out.push_back({mp + "shared_expert.gate_proj.weight", sh_inter, hidden});
            out.push_back({mp + "shared_expert.up_proj.weight", sh_inter, hidden});
            out.push_back({mp + "shared_expert.down_proj.weight", hidden, sh_inter});
            out.push_back({mp + "shared_expert_gate.weight", 1, hidden});
        }
    }
    return out;
}

}  // namespace seppia::models::qwen4
