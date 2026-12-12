#include "engine/validate.h"

#include "core/cuda_check.h"
#include "engine/session.h"
#include "engine/options.h"
#include "models/common/model.h"
#include "models/common/registry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace seppia::validate {
namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{512} << 20;

}  // namespace

StageMetrics compare_full_logits(std::span<const float> ref, std::span<const float> cand) {
    if (ref.size() != cand.size() || ref.empty()) {
        throw std::runtime_error("logit vector size mismatch");
    }
    double max_r = -INFINITY;
    double max_c = -INFINITY;
    std::size_t arg_r = 0;
    std::size_t arg_c = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double vr = static_cast<double>(ref[i]);
        const double vc = static_cast<double>(cand[i]);
        if (vr > max_r) {
            max_r = vr;
            arg_r = i;
        }
        if (vc > max_c) {
            max_c = vc;
            arg_c = i;
        }
    }
    double sum_r = 0.0;
    double sum_c = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        sum_r += std::exp(static_cast<double>(ref[i]) - max_r);
        sum_c += std::exp(static_cast<double>(cand[i]) - max_c);
    }
    const double lse_r = max_r + std::log(sum_r);
    const double lse_c = max_c + std::log(sum_c);

    StageMetrics st;
    double sq_err = 0.0;
    double dot = 0.0;
    double nr = 0.0;
    double nc = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double vr = static_cast<double>(ref[i]);
        const double vc = static_cast<double>(cand[i]);
        const double lp = vr - lse_r;
        const double lq = vc - lse_c;
        st.kl += std::exp(lp) * (lp - lq);
        const double d = vc - vr;
        sq_err += d * d;
        st.max_diff = std::max(st.max_diff, std::fabs(d));
        dot += vr * vc;
        nr += vr * vr;
        nc += vc * vc;
    }
    st.kl = std::max(0.0, st.kl);
    st.rmse = std::sqrt(sq_err / static_cast<double>(ref.size()));
    st.cosine = (nr > 0.0 && nc > 0.0) ? (dot / std::sqrt(nr * nc)) : 0.0;
    st.top1 = arg_r == arg_c;
    return st;
}

LogitsSession::LogitsSession(const Options& options) {
    CUDA_CHECK(cudaSetDevice(options.device_index));

    const gpu::Facts facts = gpu::read(options.device_index);
    const ResolvedOptions resolved = resolve_options(options, facts, free_vram_bytes());

#ifdef NDEBUG
    (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

    register_builtin_models();
    models::RuntimeConfig cfg = make_runtime_config(resolved, facts, false, false);
    cfg.model = models::detect_model(cfg.model_path).config;
    edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr, cfg.model);
    runtime_ = models::open_model(cfg, std::move(edit_plan));
    runtime_->finalize_ctx_and_graphs(fit_ctx_or_throw(
        resolved, k_auto_fit_margin_bytes, "validate::LogitsSession", runtime_->config(),
        runtime_->kv_format()));
}

LogitsSession::~LogitsSession() noexcept {
    if (runtime_) cuda::drain_teardown(runtime_->stream());
}

int LogitsSession::max_ctx_tokens() const noexcept { return runtime_->max_ctx_tokens(); }
int LogitsSession::vocab_size() const noexcept { return runtime_->vocab_size(); }

std::vector<float> LogitsSession::prefill_logits(std::span<const int32_t> ids) {
    if (ids.empty()) {
        throw std::invalid_argument("validate::LogitsSession::prefill_logits: empty prompt");
    }
    if (static_cast<int>(ids.size()) > runtime_->max_ctx_tokens()) {
        throw std::invalid_argument(
            "validate::LogitsSession::prefill_logits: prompt exceeds max_ctx_tokens");
    }
    runtime_->reset_state();
    const models::PrefillRequest req{
        .tokens = ids,
        .images = {},
        .start_pos = 0,
        .record_taps = false,
        .cancel = {},
    };
    const models::PrefillResult res = runtime_->prefill(req, nullptr);
    std::vector<float> out(static_cast<std::size_t>(runtime_->vocab_size()));
    runtime_->copy_logits_to_host(res.last_logits_dev, out);
    return out;
}

std::vector<float> LogitsSession::decode_logits(int32_t token, int pos) {
    if (pos < 0 || pos >= runtime_->max_ctx_tokens()) {
        throw std::invalid_argument("validate::LogitsSession::decode_logits: pos out of range");
    }
    const float* logits_dev = runtime_->decode_logits(token, pos);
    std::vector<float> out(static_cast<std::size_t>(runtime_->vocab_size()));
    runtime_->copy_logits_to_host(logits_dev, out);
    return out;
}

}  // namespace seppia::validate
