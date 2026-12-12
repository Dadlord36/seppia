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

void State::PlePretouchWorker::submit(const PleHostTable* tbl, std::span<const int32_t> ids) {
    if (tbl == nullptr || ids.empty()) return;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (err) std::rethrow_exception(std::exchange(err, nullptr));
        if (stop) return;
        if (!thread.joinable()) {
            thread = std::thread([this] {
                std::vector<int32_t> local_rows;
                for (;;) {
                    const PleHostTable* cur_tbl = nullptr;
                    uint64_t seq = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop || pending_seq != done_seq; });
                        if (stop) return;
                        seq = pending_seq;
                        cur_tbl = table;
                        local_rows.swap(rows);
                    }
                    std::exception_ptr step_err;
                    try {
                        if (cur_tbl != nullptr && !local_rows.empty()) {
                            cur_tbl->gather_rows_raw(local_rows, nullptr);
                        }
                    } catch (...) {
                        step_err = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (step_err && !err) err = step_err;
                        done_seq = seq;
                    }
                }
            });
        }
        table = tbl;
        rows.assign(ids.begin(), ids.end());
        ++pending_seq;
    }
    cv.notify_one();
}

void State::PlePretouchWorker::shutdown() noexcept {
    {
        std::lock_guard<std::mutex> lock(mu);
        stop = true;
    }
    cv.notify_one();
    if (thread.joinable()) thread.join();
}

void Qwen4Runtime::stage_ple_async(std::span<const int32_t> tokens,
                                   std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    const PleParams& pp = weights_->ple_table.params();
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    state_->ple_row_ids.resize(n_rows);
    hash_tokens(pp, tokens, prev_tokens, state_->ple_row_ids);

    const std::size_t slot = static_cast<std::size_t>(state_->ple_ring_slot);
    state_->ple_ring_slot ^= 1;
    if (state_->ple_host_in_flight[slot]) {
        state_->ple_host_done[slot].sync();
        state_->ple_host_in_flight[slot] = false;
    }
    std::byte* host_dst = state_->ple_host_ring[slot].data();
    weights_->ple_table.gather_rows_raw(state_->ple_row_ids, host_dst);

    if (state_->ple_dev_in_use) {
        state_->ple_consumed_event.wait(state_->ple_copy_stream.get());
        state_->ple_dev_in_use = false;
    }
    const std::size_t copy_bytes = n_rows * state_->ple_row_bytes;
    state_->ple_dev_raw.copy_from_host_async(host_dst, copy_bytes, state_->ple_copy_stream.get());
    state_->ple_ready_event.record(state_->ple_copy_stream.get());
    state_->ple_host_done[slot].record(state_->ple_copy_stream.get());
    state_->ple_host_in_flight[slot] = true;
}

void Qwen4Runtime::pretouch_ple_async(std::span<const int32_t> tokens,
                                      std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty() ||
        weights_->ple_table.io_mode() == PleIoMode::direct) {
        return;
    }
    if (!state_->ple_pretouch_checked) {
        state_->ple_pretouch_enabled = env::flag("SEPPIA_PLE_PRETOUCH").value_or(true);
        state_->ple_pretouch_checked = true;
    }
    if (!state_->ple_pretouch_enabled) return;
    const PleParams& pp = weights_->ple_table.params();
    const std::size_t n_rows = tokens.size() * static_cast<std::size_t>(pp.n_heads);
    state_->ple_pretouch_ids.resize(n_rows);
    hash_tokens(pp, tokens, prev_tokens, state_->ple_pretouch_ids);
    state_->ple_pretouch.submit(&weights_->ple_table, state_->ple_pretouch_ids);
}

void Qwen4Runtime::stage_embed_if_host(std::span<const int32_t> tokens) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= k_max_decode_m, "qwen4: host embed stage exceeds k_max_decode_m");
    const std::size_t rb = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(id >= 0 && id < model_.vocab_size, "qwen4: token id out of range");
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_embed_stage + static_cast<std::size_t>(i) * model_.hidden,
            base + static_cast<std::size_t>(id) * rb, rb, cudaMemcpyHostToDevice, stream_.get()));
    }
}

void Qwen4Runtime::sync_pending_draft_prompt() noexcept {
    if (!state_ || !state_->prefill_draft_pending) return;
    state_->prefill_draft_event.wait(stream_.get());
    state_->prefill_draft_pending = false;
}

PrefillResult Qwen4Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    sync_pending_draft_prompt();
    const int total = static_cast<int>(req.tokens.size());
    SEPPIA_CHECK(total > 0, "qwen4::prefill: empty prompt");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                 "qwen4::prefill: prompt exceeds max_ctx_tokens");

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    const bool record_taps =
        req.record_taps && active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0;

    const int chunk_cap = prefill_chunk_cap();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;

    if (req.start_pos < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(req.start_pos));
    }

    const bool has_images = !req.images.empty();
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;
    std::vector<int32_t> mrope_thw;
    struct EncodedImage {
        int begin = 0;
        int end = 0;
        cuda::DeviceBuffer emb;
    };
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3);
        int p = 0;
        std::size_t img_idx = 0;
        for (int c_pos = 0; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, vk::k_tile_px);
                const int nx = math::ceil_div(im.width_px, vk::k_tile_px);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    SEPPIA_CHECK(vision_ != nullptr,
                                 "qwen4::prefill: prompt contains images but vision is disabled");
                    encoded_imgs.push_back(EncodedImage{
                        c_pos,
                        c_pos + n_im,
                        vision_->encode(im.rgb->data(), im.height_px, im.width_px),
                    });
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3;
                mrope_thw[off + 0] = p;
                mrope_thw[off + 1] = p;
                mrope_thw[off + 2] = p;
                ++p;
                ++c_pos;
            }
        }
        state_->rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        state_->rope_pos_delta = 0;
    }

    std::vector<int32_t> all_sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, all_sanitized, img_pad_id);
    }

    int done = 0;
    log::progress("prefill", "done=0 total=" + std::to_string(total));
    while (done < total) {
        if (req.cancel.is_requested()) {
            return PrefillResult{nullptr, done, true};
        }
        const int n = std::min(chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        ensure_kv_capacity(pos0 + n);
        const std::span<const int32_t> chunk_toks =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n));
        const std::span<const int32_t> safe_toks =
            all_sanitized.empty()
                ? chunk_toks
                : std::span<const int32_t>(all_sanitized.data() + done, static_cast<std::size_t>(n));

        const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
        auto stage_chunk_ple = [&] {
            stage_ple_from_history(chunk_toks);
            if (done + n < total) {
                const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
                const int next_n = std::min(chunk_cap, total - (done + n));
                const std::span<const int32_t> next_toks = req.tokens.subspan(
                    static_cast<std::size_t>(done + n), static_cast<std::size_t>(next_n));
                const int next_prev = std::min(n_prev, n);
                const std::span<const int32_t> next_prev_span(
                    next_prev > 0 ? (chunk_toks.data() + (n - next_prev)) : nullptr,
                    static_cast<std::size_t>(next_prev));
                pretouch_ple_async(next_toks, next_prev_span);
            }
        };
        if (ple_uva) {
            upload_ple_prev_from_history();
        } else if (state_->has_ple && ple_layer == 0) {
            stage_chunk_ple();
        }

        nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                                  state_->prefill_scratch.capacity_bytes(), stream_.get());
        auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
        auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
        auto taps =
            record_taps ? c.alloc<uint16_t>(n, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
        auto mrope_dev = has_images ? c.alloc<int32_t>(n, 3) : nn::Tensor<int32_t>{};
        if (has_images) {
            CUDA_CHECK(cudaMemcpyAsync(
                mrope_dev.data, mrope_thw.data() + static_cast<std::size_t>(pos0) * 3,
                static_cast<std::size_t>(n) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                c.stream));
        }
        auto ple_tok_dev = ple_uva ? c.alloc<int32_t>(n, 1) : nn::Tensor<int32_t>{};
        const bool use_pinned_toks = (n <= draft::k_suffix_wide_max_tokens + 1) &&
                                     (state_->host_wide_tokens_pinned[0] != nullptr);
        if (ple_uva) {
            if (use_pinned_toks) {
                std::memcpy(state_->host_wide_tokens_pinned[0], chunk_toks.data(),
                            static_cast<std::size_t>(n) * sizeof(int32_t));
                CUDA_CHECK(cudaMemcpyAsync(ple_tok_dev.data, state_->host_wide_tokens_pinned[0],
                                           static_cast<std::size_t>(n) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, c.stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(ple_tok_dev.data, chunk_toks.data(),
                                           static_cast<std::size_t>(n) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, c.stream));
            }
        }
        {
            auto sc = c.scope();
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            nn::Tensor<__nv_bfloat16> emb_out{};
            if (weights_->embed_on_host) {
                emb_out = emb.forward_host(c, safe_toks);
            } else if (ple_uva && all_sanitized.empty()) {
                emb_out = emb(c, ple_tok_dev.data, n);
            } else {
                auto tok_dev = c.alloc<int32_t>(n, 1);
                if (use_pinned_toks) {
                    std::memcpy(state_->host_wide_tokens_pinned[1], safe_toks.data(),
                                static_cast<std::size_t>(n) * sizeof(int32_t));
                    CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, state_->host_wide_tokens_pinned[1],
                                               static_cast<std::size_t>(n) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, c.stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                               static_cast<std::size_t>(n) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, c.stream));
                }
                emb_out = emb(c, tok_dev.data, n);
            }
            for (const EncodedImage& ei : encoded_imgs) {
                const int ov_lo = std::max(pos0, ei.begin);
                const int ov_hi = std::min(pos0 + n, ei.end);
                if (ov_lo < ov_hi) {
                    const std::size_t row_bytes =
                        static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                    const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                      static_cast<std::size_t>(ov_lo - ei.begin) * row_bytes;
                    auto* dst = reinterpret_cast<std::byte*>(emb_out.data) +
                                static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst, src,
                                               static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
            }
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                          c.stream);
        }

        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            if (il == ple_layer && !ple_uva) {
                if (ple_layer > 0) stage_chunk_ple();
                state_->ple_ready_event.wait(stream_.get());
            }
            run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false, pos0, nullptr,
                      has_images ? mrope_dev.data : nullptr, true, false, nullptr,
                      record_taps ? taps.data : nullptr,
                      ple_uva ? ple_tok_dev.data : nullptr);
            if (state_->has_ple && !ple_uva && il == ple_layer) {
                state_->ple_consumed_event.record(stream_.get());
                state_->ple_dev_in_use = true;
            }
        }

        const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
        if (record_taps && last_slot >= 0) {
            bool dummy_q8 = false;
            (void)run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false, taps.data,
                             num_taps_, last_slot, dummy_q8);
        }

        if (done + n == total) {
            auto last_hc = c.alloc<__nv_bfloat16>(1, hc_dim);
            kernels_q4::select_row_bf16(hc_state.data, n - 1, hc_dim, last_hc.data, c.stream);
            bool dummy_q8 = false;
            auto final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                      nullptr, 0, -1, dummy_q8);
            make_lm_head().forward(c, final_h, {state_->dev_logits, 1, model_.vocab_size});
        }

        if (active_drafter != nullptr) {
            const uint16_t* tap_ptr =
                record_taps
                    ? taps.data
                    : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state.data) : nullptr);
            if (done + n == total && state_->aux_stream && !has_images) {
                state_->fork_event.record(c.stream);
                state_->fork_event.wait(state_->aux_stream.get());
                active_drafter->note_prompt(safe_toks, tap_ptr, pos0, state_->aux_stream.get());
                state_->prefill_draft_event.record(state_->aux_stream.get());
                state_->prefill_draft_pending = true;
            } else {
                active_drafter->note_prompt(safe_toks, tap_ptr, pos0, c.stream);
            }
        }

        state_->token_history.insert(state_->token_history.end(), chunk_toks.begin(),
                                     chunk_toks.end());
        done += n;
        state_->cur_pos = pos0 + n;
        log::progress("prefill",
                      "done=" + std::to_string(done) + " total=" + std::to_string(total));
        if (req.on_progress) req.on_progress(done);
    }

    if (has_images) {
        cuda::sync_setup(stream_.get());
        encoded_imgs.clear();
    }

    return PrefillResult{state_->dev_logits, done, false};
}


}  // namespace seppia::models::qwen4
