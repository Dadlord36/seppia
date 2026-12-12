#pragma once
#include "models/common/weight_helpers.h"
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


namespace seppia::models::qwen4 {
namespace {

bool prepare_shared_x(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                      std::initializer_list<const weights::Dense*> ws) {
    if (c.is_measuring() || x.rows <= 0 || x.rows > kernels::dense::k_max_decode_m) return false;
    int n_dp4a = 0;
    bool needs_sum = false;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || !kernels::dense::can_prepare_q8_1(*w, x.rows)) continue;
        ++n_dp4a;
        needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
    }
    if (n_dp4a < 2) return false;
    kernels::dense::prepare_q8_1(x.data, x.rows, x.cols, needs_sum, c.stream);
    return true;
}

bool any_dp4a_weight(int tokens, std::initializer_list<const weights::Dense*> ws) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && kernels::dense::can_prepare_q8_1(*w, tokens)) return true;
    }
    return false;
}

bool can_prefill_quant_dense(const weights::Dense& w, int m) noexcept {
    if (m < 64 || w.rows < 64 || w.cols < 256 || (w.cols % 16) != 0) {
        return false;
    }
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            return (w.cols % 32) == 0;
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            return (w.cols % 256) == 0;
        case weights::DenseFormat::exl3:
            return (w.rows % 128) == 0 && (w.cols % 128) == 0 &&
                   (w.exl3_bits == 4 || w.exl3_bits == 8) &&
                   w.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        default:
            return false;
    }
}

bool hc_down_is_dp4a(const HcWeights& hc, int tokens) noexcept {
    const weights::Dense& w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    return kernels::dense::can_prepare_q8_1(w, tokens);
}

bool can_prefill_int8_sm86(const weights::Dense& w, int m) noexcept {
    return m >= 256 && w.rows >= 512 && w.cols >= 2048 && can_prefill_quant_dense(w, m);
}

static_assert(draft::k_suffix_wide_max_tokens + 1 < kv::k_seal_distance_tokens);

}  // namespace

}  // namespace seppia::models::qwen4
