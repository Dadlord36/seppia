#include "models/qwen4/internal.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/log.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/small_gemm.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "models/common/weight_helpers.h"
#include "nn/moe.h"
#include "kernels/rope/rope.h"
#include "models/common/suffix.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <initializer_list>
#include <optional>
#include <vector>

#include "models/qwen4/forward_helpers.h"

namespace seppia::models::qwen4 {

void Qwen4Runtime::seal_step_all_layers(int m, cudaStream_t stream) const {
    if (!kv::is_sealed(state_->kv_fmt) || state_->num_full <= 0) return;
    kernels::attn::GqaSealStep st{};
    st.format = state_->kv_fmt;
    st.pos = state_->dev_pos;
    st.m = m;
    st.layers = state_->num_full;
    for (int f = 0; f < state_->num_full; ++f) {
        st.k_cache[f] = state_->kv_k[f];
        st.v_cache[f] = state_->kv_v[f];
        st.aux_cache[f] = state_->kv_aux[f];
        st.k_win[f] = state_->kv_k_win[f];
        st.v_win[f] = state_->kv_v_win[f];
    }
    st.shape = kernels::attn::GqaShape{
        .q_heads = model_.q_heads,
        .kv_heads = model_.kv_heads,
        .head_dim = model_.head_dim,
    };
    kernels::attn::gqa_seal_step(st, stream);
}

void Qwen4Runtime::emit_decode_full(nn::Ctx& c, int m, bool deferred_commit, bool sparse_qsa,
                                    HeadMode head_mode, int pruned_top_k,
                                    const kernels::TreeSpec* tree_spec_dev) const {
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const bool is_tree = (tree_spec_dev != nullptr);

    DeferredStash def{};
    const DeferredStash* def_ptr = nullptr;
    if (deferred_commit && state_->spec_deferred_ready) {
        def.gdn_qkv = state_->gdn_qkv_stash.data();
        def.gdn_conv_in = state_->gdn_conv_in_stash.data();
        def.gdn_ba = state_->gdn_ba_stash.data();
        def.gdn_ba_split_stride = k_max_decode_m;
        def.ple_conv_in = state_->ple_conv_in_stash;
        def.qsa_k_idx = state_->qsa_k_idx_stash.data();
        def.tree_spec = tree_spec_dev;
        def_ptr = &def;
    }

    const int32_t* const tok_dev = is_tree ? tree_spec_dev->tokens : state_->dev_tokens;

    nn::Tensor<__nv_bfloat16> hc_state{state_->dev_hc_mid, m, hc_dim};
    seg_mark(*state_, k_seg_per_layer * k_seg_layers + (SEG_EMBED - SEG_EMBED), c.stream, false);
    {
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, m, hidden};
        } else {
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            emb_out = emb(c, tok_dev, m);
        }
        if (!c.is_measuring()) {
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, m, hidden, hc_count,
                                          c.stream);
        }
    }

    seg_mark(*state_, k_seg_per_layer * k_seg_layers + (SEG_EMBED - SEG_EMBED), c.stream, true);
    auto hc_norm = c.alloc<__nv_bfloat16>(m, hc_dim);
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, true),
                  next_layer_wants_hc_q8(il, model_.num_layers, true, m), 0, state_->dev_pos,
                  nullptr, false, sparse_qsa, def_ptr, state_->dev_taps, tok_dev);
    }
    seg_mark(*state_, k_seg_per_layer * k_seg_layers + (SEG_HEAD - SEG_EMBED), c.stream, false);
    if (!c.is_measuring()) {
        seal_step_all_layers(m, c.stream);
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (last_slot >= 0) ? state_->dev_taps : nullptr;
    bool dummy_q8 = false;
    auto final_h = run_hc_mix(c, weights_->hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, hc_q8_valid, false, head_taps, num_taps_, last_slot,
                              dummy_q8);
    if (head_mode == HeadMode::pruned_argmax && state_->pruned_unembed.ready &&
        m <= kernels::head::pruned::k_max_rows) {
        if (!c.is_measuring()) {
            kernels::head::pruned::argmax(
                final_h.data, m, state_->pruned_unembed.weights, state_->pruned_unembed.index,
                state_->dev_argmax, state_->pruned_unembed.ws, c.stream, nullptr, 0.0f);
        }
    } else if (head_mode == HeadMode::pruned_argmax &&
               kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m, 1)) {
        auto sc = c.scope();
        auto ws = c.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
            m, weights_->lm_head.cols, model_.vocab_size, 1));
        if (!c.is_measuring()) {
            kernels::dense::s8tc_q6k_topk(final_h.data, m, weights_->lm_head, model_.vocab_size, 1,
                                          state_->dev_argmax, nullptr, ws.data, ws.bytes,
                                          cfg_.facts, cfg_.profile.precision.paths, c.stream);
        }
    } else if (head_mode == HeadMode::pruned_topk && state_->pruned_unembed.ready &&
               m <= kernels::head::pruned::k_max_rows && pruned_top_k >= 1 &&
               pruned_top_k <= kernels::head::pruned::k_max_top_k) {
        if (!c.is_measuring()) {
            kernels::head::pruned::topk(final_h.data, m, pruned_top_k,
                                        state_->pruned_unembed.weights,
                                        state_->pruned_unembed.index, state_->dev_topk_ids,
                                        state_->dev_topk_vals, state_->pruned_unembed.ws, c.stream,
                                        nullptr, false);
        }
    } else if (head_mode == HeadMode::pruned_topk &&
               kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m, pruned_top_k)) {
        auto sc = c.scope();
        auto ws = c.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
            m, weights_->lm_head.cols, model_.vocab_size, pruned_top_k));
        if (!c.is_measuring()) {
            kernels::dense::s8tc_q6k_topk(final_h.data, m, weights_->lm_head, model_.vocab_size,
                                          pruned_top_k, state_->dev_topk_ids, state_->dev_topk_vals,
                                          ws.data, ws.bytes, cfg_.facts,
                                          cfg_.profile.precision.paths, c.stream);
        }
    } else {
        make_lm_head().forward(c, final_h, {state_->dev_logits, m, model_.vocab_size});
    }
    seg_mark(*state_, k_seg_per_layer * k_seg_layers + (SEG_HEAD - SEG_EMBED), c.stream, true);
}

const float* Qwen4Runtime::run_decode_impl(int m, bool allow_graph, bool record_snapshots,
                                           HeadMode head_mode, int pruned_top_k,
                                           const kernels::TreeSpec* tree_spec_dev) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4: decode width out of range");
    struct SegActiveGuard {
        State* st;
        explicit SegActiveGuard(State& s) : st(&s) { st->seg_active = st->seg_on; }
        ~SegActiveGuard() { st->seg_active = false; }
    };
    SegActiveGuard seg_guard{*state_};
    state_->seg_accumulate();
    ensure_kv_capacity(state_->cur_pos + m);

    const bool is_tree = (tree_spec_dev != nullptr);
    if (is_tree && tree_spec_dev != bound_tree_spec_dev_) {
        graphs_.clear();
        bound_tree_spec_dev_ = tree_spec_dev;
    }

    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (!is_tree) {
        const std::span<const int32_t> tok_span(state_->last_set_tokens.data(),
                                                static_cast<std::size_t>(m));
        stage_embed_if_host(tok_span);
        if (ple_uva) {
            upload_ple_prev_from_history();
        } else if (state_->has_ple) {
            stage_ple_from_history(tok_span);
            state_->ple_ready_event.wait(stream_.get());
        }
    } else if (ple_uva) {
        upload_ple_prev_from_history();
    }

    const bool use_graph = allow_graph && graphs_enabled_;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int top_blocks = idx_budget / idx_ratio;
    const bool sparse_qsa = top_blocks > 0 && ((state_->cur_pos + m) / idx_ratio) > top_blocks;

    if (use_graph) {
        const GraphKey key{m, record_snapshots, sparse_qsa, head_mode,
                           head_mode == HeadMode::pruned_topk ? pruned_top_k : 0, is_tree};
        const auto r = model::capture_or_replay(graphs_, key, stream_.get(), [&] {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_full(c, m, record_snapshots, sparse_qsa, head_mode, pruned_top_k,
                             tree_spec_dev);
        });
        if (r.status == model::GraphReplay::fallback) {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_full(c, m, record_snapshots, sparse_qsa, head_mode, pruned_top_k,
                             tree_spec_dev);
        }
        const bool ok = (r.status != model::GraphReplay::fallback);
        const char* err = r.error ? r.error : "capture_fallback";
        if (record_snapshots) {
            perf::state().spec_graph.hit(ok, err);
        } else {
            perf::state().decode_graph.hit(ok, err);
        }
    } else {
        if (!graphs_enabled_) {
            if (record_snapshots) {
                perf::state().spec_graph.hit(false, "disabled by config", false);
            } else {
                perf::state().decode_graph.hit(false, "disabled by config", false);
            }
        }
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        emit_decode_full(c, m, record_snapshots, sparse_qsa, head_mode, pruned_top_k,
                         tree_spec_dev);
    }

    if (state_->has_ple && !ple_uva && !is_tree) {
        state_->ple_consumed_event.record(stream_.get());
        state_->ple_dev_in_use = true;
    }

    return state_->dev_logits;
}

void Qwen4Runtime::upload_ple_prev_from_history() {
    const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
    if (n_prev <= 0) return;
    const int slot = state_->ple_prev_ring_slot;
    state_->ple_prev_ring_slot = (slot + 1) & 63;
    int32_t* host_prev = state_->host_ple_prev_ring + static_cast<std::size_t>(slot) * k_max_ple_ngram;
    const int hist_len = static_cast<int>(state_->token_history.size());
    for (int i = 0; i < n_prev; ++i) {
        const int h_idx = hist_len - (n_prev - i);
        host_prev[i] = (h_idx >= 0 && h_idx < hist_len)
                           ? state_->token_history[static_cast<std::size_t>(h_idx)]
                           : -1;
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_ple_prev, host_prev,
                               static_cast<std::size_t>(n_prev) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
}

void Qwen4Runtime::stage_ple_from_history(std::span<const int32_t> tokens) {
    const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
    const int hist_len = static_cast<int>(state_->token_history.size());
    const int take = std::min(n_prev, hist_len);
    const std::span<const int32_t> prev_span(
        take > 0 ? (state_->token_history.data() + (hist_len - take)) : nullptr,
        static_cast<std::size_t>(take));
    stage_ple_async(tokens, prev_span);
}

void Qwen4Runtime::commit_qsa_deferred(int keep_tokens, int round_pos, bool compact_tree,
                                       Stream s) {
    if (state_->num_full <= 0 || keep_tokens <= 0) return;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int rotary_dim = model_.effective_rotary_dim();
    const int full_iv =
        model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    if (compact_tree && keep_tokens > 1 && state_->dev_qsa_k_idx_ptrs != nullptr) {
        kernels_q4::compact_batch_rows_u16(state_->dev_qsa_k_idx_ptrs, state_->num_full,
                                           idx_kv_heads * idx_hd, state_->dev_tree_commit, s);
    }
    kernels::attn::QsaIndexAppendBatch batch{};
    batch.layers = state_->num_full;
    batch.norm_eps = model_.rms_norm_eps;
    batch.rotary_dim = rotary_dim;
    batch.rope_theta = model_.rope_theta;
    batch.head_dim = idx_hd;
    batch.compress_ratio = idx_ratio;
    batch.tokens = keep_tokens;
    batch.pos0 = round_pos;
    batch.pos_dev = nullptr;
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        if (!lw.full_attn) continue;
        const int f = full_attn_index(il, full_iv);
        batch.k_raw[f] = state_->qsa_k_idx_stash[static_cast<std::size_t>(f)];
        batch.k_norm_weight[f] = lw.qsa.idx_k_norm;
        batch.k_raw_tail[f] = state_->qsa_k_tail[f];
        batch.k_pool_fp8[f] = state_->qsa_k_pool[f];
    }
    kernels::attn::qsa_index_append_batch(batch, s);
}

void Qwen4Runtime::commit_decode_deferred(int linear_count,
                                          const kernels::TreeCommit* commit_dev,
                                          Stream commit_stream, int round_pos) {
    if (commit_dev == nullptr && linear_count <= 0) return;
    Stream s = commit_stream ? commit_stream : stream_.get();
    if (state_->num_gdn > 0) {
        kernels::gdn::HeadMap hm = kernels::gdn::HeadMap::grouped;
        for (int il = 0; il < model_.num_layers; ++il) {
            const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
            if (!lw.full_attn) {
                hm = lw.gdn.head_map;
                break;
            }
        }
        const kernels::gdn::Shape shape{
            .k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads,
            .v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads,
            .head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim,
            .conv_k = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k,
            .rms_eps = model_.rms_norm_eps,
            .head_map = hm,
        };
        kernels::gdn::commit_all_layers(shape, state_->dev_gdn_commit_descs, state_->num_gdn,
                                        commit_dev, linear_count, s);
    }
    if (state_->has_ple && state_->ple_conv_in_stash != nullptr) {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        kernels_q4::ple_dilated_conv1d_commit(state_->ple_conv_in_stash, state_->ple_conv, hc_dim,
                                              commit_dev, linear_count, s);
    }
    if (commit_dev == nullptr && linear_count > 0 && round_pos >= 0) {
        commit_qsa_deferred(linear_count, round_pos, false, s);
    }
}

void Qwen4Runtime::commit_decode_tree(int keep_tokens, int round_pos, bool need_dflash_taps,
                                      Stream commit_stream, bool taps_already_compacted) {
    if (keep_tokens <= 0) return;
    Stream s = commit_stream ? commit_stream : stream_.get();
    commit_decode_deferred(0, state_->dev_tree_commit, s);
    if (state_->num_full > 0 && keep_tokens > 1) {
        kernels::attn::GqaCompactKv ckv{};
        ckv.format = state_->kv_fmt;
        ckv.pos0 = round_pos;
        ckv.pos_dev = nullptr;
        ckv.layers = state_->num_full;
        for (int f = 0; f < state_->num_full; ++f) {
            ckv.k_cache[f] = state_->kv_k[f];
            ckv.v_cache[f] = state_->kv_v[f];
        }
        ckv.shape = kernels::attn::GqaShape{
            .q_heads = model_.q_heads,
            .kv_heads = model_.kv_heads,
            .head_dim = model_.head_dim,
        };
        kernels::attn::gqa_compact_kv(ckv, state_->dev_tree_commit, s);
    }
    if (!taps_already_compacted && need_dflash_taps && state_->dev_taps != nullptr &&
        keep_tokens > 1) {
        kernels_q4::compact_rows_u16(state_->dev_taps, num_taps_ * model_.hidden,
                                     state_->dev_tree_commit, s);
    }
    commit_qsa_deferred(keep_tokens, round_pos, true, s);
}

void Qwen4Runtime::commit_wide_deferred(const WideDeferredStash& ws, int keep_tokens,
                                        int round_pos) {
    if (keep_tokens <= 0) return;
    const int full_iv =
        model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    if (state_->num_gdn > 0) {
        const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
        const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
        const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
        kernels::gdn::HeadMap hm = kernels::gdn::HeadMap::grouped;
        int out_idx = 0;
        for (int il = 0; il < model_.num_layers; ++il) {
            const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
            if (lw.full_attn) continue;
            hm = lw.gdn.head_map;
            const auto gi = static_cast<std::size_t>(gdn_index(il, full_iv));
            const bool merged_ba = (lw.gdn.ba.data != nullptr);
            kernels::gdn::CommitLayerDesc d{};
            d.qkv_conv = ws.gdn_qkv[gi];
            d.conv_in = ws.gdn_conv_in[gi];
            d.b = ws.gdn_ba[gi];
            d.a = merged_ba ? (ws.gdn_ba[gi] + v_heads)
                            : (ws.gdn_ba[gi] + static_cast<std::size_t>(ws.total_tokens) * v_heads);
            d.a_log = lw.gdn.a_log;
            d.dt_bias = lw.gdn.dt_bias;
            d.conv_state = state_->gdn_conv[gi];
            d.rec_state = state_->gdn_rec[gi];
            d.qkv_stride = qkv_dim;
            d.ba_stride = merged_ba ? (2 * v_heads) : v_heads;
            d.a_is_neg_exp = lw.gdn.a_is_neg_exp;
            state_->host_wide_commit_descs_pinned[out_idx++] = d;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_wide_commit_descs, state_->host_wide_commit_descs_pinned,
            static_cast<std::size_t>(state_->num_gdn) * sizeof(kernels::gdn::CommitLayerDesc),
            cudaMemcpyHostToDevice, stream_.get()));
        const kernels::gdn::Shape shape{
            .k_heads = k_heads,
            .v_heads = v_heads,
            .head_dim = head_dim,
            .conv_k = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k,
            .rms_eps = model_.rms_norm_eps,
            .head_map = hm,
        };
        kernels::gdn::commit_all_layers(shape, state_->dev_wide_commit_descs, state_->num_gdn,
                                        nullptr, keep_tokens, stream_.get());
    }
    if (state_->has_ple && ws.ple_conv_in != nullptr) {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        kernels_q4::ple_dilated_conv1d_commit(ws.ple_conv_in, state_->ple_conv, hc_dim, nullptr,
                                              keep_tokens, stream_.get());
    }
    if (keep_tokens < ws.total_tokens && state_->num_full > 0 &&
        state_->wide_qsa_tail_ckpt != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->qsa_tail_arena.data(), state_->wide_qsa_tail_ckpt,
                                   state_->qsa_tail_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
        const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
        const int idx_ratio =
            model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
        const int rotary_dim = model_.effective_rotary_dim();
        for (int il = 0; il < model_.num_layers; ++il) {
            const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
            if (!lw.full_attn) continue;
            const int f = full_attn_index(il, full_iv);
            kernels::attn::QsaIndexAppend app{};
            app.k_raw = ws.qsa_k_idx[static_cast<std::size_t>(f)];
            app.k_norm_weight = lw.qsa.idx_k_norm;
            app.norm_eps = model_.rms_norm_eps;
            app.rotary_dim = rotary_dim;
            app.rope_theta = model_.rope_theta;
            app.head_dim = idx_hd;
            app.compress_ratio = idx_ratio;
            app.tokens = keep_tokens;
            app.pos0 = round_pos;
            app.pos_dev = nullptr;
            app.k_raw_tail = state_->qsa_k_tail[f];
            app.k_pool_fp8 = state_->qsa_k_pool[f];
            kernels::attn::qsa_index_append(app, stream_.get());
        }
    }
}

Qwen4Runtime::WidePassOut Qwen4Runtime::run_wide_layers(std::span<const int32_t> tokens, int pos0,
                                                        int pinned_slot, bool record_taps,
                                                        bool need_final_h) {
    const int n = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n > 0 && n <= draft::k_suffix_wide_max_tokens + 1 && n <= prefill_chunk_cap(),
                 "qwen4::run_wide_layers: width out of range");
    SEPPIA_CHECK(pos0 >= 0 && pos0 + n <= state_->max_ctx,
                 "qwen4::run_wide_layers: position exceeds max_ctx_tokens");
    SEPPIA_CHECK(pinned_slot == 0 || pinned_slot == 1, "qwen4::run_wide_layers: invalid slot");

    ensure_kv_capacity(pos0 + n);

    if (state_->num_full > 0 && state_->wide_qsa_tail_ckpt != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state_->wide_qsa_tail_ckpt, state_->qsa_tail_arena.data(),
                                   state_->qsa_tail_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }

    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;
    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (ple_uva) {
        upload_ple_prev_from_history();
    } else if (state_->has_ple && ple_layer == 0) {
        stage_ple_from_history(tokens);
    }

    nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                              state_->prefill_scratch.capacity_bytes(), stream_.get());
    auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
    auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
    auto taps = record_taps ? c.alloc<uint16_t>(n, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
    auto ple_tok_dev = (ple_uva || !weights_->embed_on_host) ? c.alloc<int32_t>(n, 1)
                                                             : nn::Tensor<int32_t>{};

    WideDeferredStash ws{};
    ws.total_tokens = n;
    ws.gdn_qkv.resize(static_cast<std::size_t>(state_->num_gdn));
    ws.gdn_conv_in.resize(static_cast<std::size_t>(state_->num_gdn));
    ws.gdn_ba.resize(static_cast<std::size_t>(state_->num_gdn));
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        ws.gdn_qkv[gi] = c.alloc<__nv_bfloat16>(n, qkv_dim).data;
        ws.gdn_conv_in[gi] = c.alloc<__nv_bfloat16>(n, qkv_dim).data;
        ws.gdn_ba[gi] = c.alloc<__nv_bfloat16>(n, 2 * v_heads).data;
    }
    if (state_->has_ple) {
        ws.ple_conv_in = c.alloc<__nv_bfloat16>(n, hc_dim).data;
    }
    for (int f = 0; f < state_->num_full; ++f) {
        ws.qsa_k_idx[static_cast<std::size_t>(f)] =
            c.alloc<__nv_bfloat16>(n, idx_kv_heads * idx_hd).data;
    }

    DeferredStash def{};
    def.gdn_qkv = ws.gdn_qkv.data();
    def.gdn_conv_in = ws.gdn_conv_in.data();
    def.gdn_ba = ws.gdn_ba.data();
    def.gdn_ba_split_stride = n;
    def.ple_conv_in = ws.ple_conv_in;
    def.qsa_k_idx = ws.qsa_k_idx.data();
    def.tree_spec = nullptr;

    if (ple_tok_dev.data != nullptr) {
        int32_t* const pinned_dst = state_->host_wide_tokens_pinned[pinned_slot];
        std::memcpy(pinned_dst, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(ple_tok_dev.data, pinned_dst,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, c.stream));
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const bool wide_bucket = (n == 16 || n == 32 || n == 64 || n == 128);
    const bool crosses_budget = (pos0 < idx_budget) && (pos0 + n > idx_budget);
    const bool sparse_wide = (pos0 >= idx_budget) && ((idx_budget / idx_ratio) > 0);
    const bool sparse_ws_ok =
        !sparse_wide ||
        kernels::attn::qsa_index_select_scratch_bytes(n, state_->max_qsa_blocks) <=
            (std::size_t{32} << 20);
    const bool can_graph_wide = graphs_enabled_ && wide_bucket && !crosses_budget && sparse_ws_ok &&
                                !weights_->embed_on_host && (!state_->has_ple || ple_uva) &&
                                !kv::is_sealed(state_->kv_fmt);

    nn::Tensor<__nv_bfloat16> final_h{};
    auto run_body = [&](nn::Ctx& body_c, const int64_t* pos_dev_arg) {
        {
            auto sc = body_c.scope();
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            nn::Tensor<__nv_bfloat16> emb_out{};
            if (weights_->embed_on_host) {
                emb_out = emb.forward_host(body_c, tokens);
            } else {
                emb_out = emb(body_c, ple_tok_dev.data, n);
            }
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                          body_c.stream);
        }

        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            if (il == ple_layer && !ple_uva) {
                if (ple_layer > 0) stage_ple_from_history(tokens);
                state_->ple_ready_event.wait(stream_.get());
            }
            run_layer(body_c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false,
                      pos_dev_arg ? 0 : pos0, pos_dev_arg, nullptr, true, sparse_wide, &def,
                      record_taps ? taps.data : nullptr, ple_uva ? ple_tok_dev.data : nullptr);
            if (state_->has_ple && !ple_uva && il == ple_layer) {
                state_->ple_consumed_event.record(stream_.get());
                state_->ple_dev_in_use = true;
            }
        }

        if (need_final_h || (record_taps && last_slot >= 0)) {
            bool dummy_q8 = false;
            uint16_t* const head_taps = (record_taps && last_slot >= 0) ? taps.data : nullptr;
            final_h = run_hc_mix(body_c, weights_->hc_head, hc_state, {}, nullptr, false, false,
                                 head_taps, num_taps_, last_slot, dummy_q8);
        }
    };

    if (can_graph_wide) {
        state_->host_pos_pinned[0] = static_cast<int64_t>(pos0);
        state_->host_pos_pinned[1] = static_cast<int64_t>(pos0) + state_->rope_pos_delta;
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned, 2 * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        const WideGraphKey wkey{n, sparse_wide, record_taps, need_final_h};
        model::GraphCacheEntry<WideGraphKey, WideGraphPayload>* entry = nullptr;
        const auto r = model::capture_or_replay(
            wide_graphs_, wkey, stream_.get(),
            [&] {
                auto sc = c.scope();
                run_body(c, state_->dev_pos);
            },
            [&] { return WideGraphPayload{final_h.data}; }, &entry);
        if (r.status == model::GraphReplay::fallback) {
            run_body(c, nullptr);
        } else if (entry != nullptr && need_final_h) {
            final_h = nn::Tensor<__nv_bfloat16>{entry->payload.final_h, n, hidden};
        }
    } else {
        run_body(c, nullptr);
    }

    const uint16_t* const tap_ptr =
        record_taps
            ? taps.data
            : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state.data) : nullptr);
    return WidePassOut{need_final_h ? final_h : nn::Tensor<__nv_bfloat16>{}, tap_ptr,
                       std::move(ws)};
}


}  // namespace seppia::models::qwen4
