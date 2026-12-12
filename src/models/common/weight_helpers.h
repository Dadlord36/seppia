#pragma once

#include "core/bump.h"
#include "core/gguf.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::model {

inline constexpr std::size_t k_align_bytes = 256;

constexpr std::optional<weights::DenseFormat> storage_to_dense(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16: return weights::DenseFormat::bf16;
        case weights::Storage::q4_0: return weights::DenseFormat::q4_0;
        case weights::Storage::q4_k: return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k: return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k: return weights::DenseFormat::q6_k;
        case weights::Storage::q8_0: return weights::DenseFormat::q8_0;
        case weights::Storage::iq4_xs: return weights::DenseFormat::iq4_xs;
        case weights::Storage::iq4_nl: return weights::DenseFormat::iq4_nl;
        case weights::Storage::mxfp4: return weights::DenseFormat::mxfp4;
        case weights::Storage::q5_0: return weights::DenseFormat::q5_0;
        default: return std::nullopt;
    }
}

constexpr std::optional<weights::ExpertFormat> storage_to_expert(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16: return weights::ExpertFormat::bf16;
        case weights::Storage::q4_0: return weights::ExpertFormat::q4_0;
        case weights::Storage::q4_k: return weights::ExpertFormat::q4_k;
        case weights::Storage::q5_k: return weights::ExpertFormat::q5_k;
        case weights::Storage::q6_k: return weights::ExpertFormat::q6_k;
        case weights::Storage::q8_0: return weights::ExpertFormat::q8_0;
        case weights::Storage::iq4_xs: return weights::ExpertFormat::iq4_xs;
        case weights::Storage::iq3_s:  return weights::ExpertFormat::iq3_s;
        case weights::Storage::iq2_xxs: return weights::ExpertFormat::iq2_xxs;
        case weights::Storage::iq2_xs:  return weights::ExpertFormat::iq2_xs;
        case weights::Storage::iq2_s:   return weights::ExpertFormat::iq2_s;
        case weights::Storage::iq3_xxs: return weights::ExpertFormat::iq3_xxs;
        case weights::Storage::iq1_m:   return weights::ExpertFormat::iq1_m;
        case weights::Storage::iq4_nl: return weights::ExpertFormat::iq4_nl;
        case weights::Storage::mxfp4: return weights::ExpertFormat::mxfp4;
        case weights::Storage::q5_0: return weights::ExpertFormat::q5_0;
        default: return std::nullopt;
    }
}

inline std::vector<uint64_t> gguf_u64_array(const gguf::File& file, std::string_view key) {
    std::vector<uint64_t> out;
    const gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) return out;
    if (const auto* v = std::get_if<std::vector<uint64_t>>(&arr->data)) {
        out = *v;
    } else if (const auto* v = std::get_if<std::vector<int64_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int64_t x : *v) out.push_back(static_cast<uint64_t>(x));
    } else if (const auto* v = std::get_if<std::vector<uint32_t>>(&arr->data)) {
        out.assign(v->begin(), v->end());
    } else if (const auto* v = std::get_if<std::vector<int32_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int32_t x : *v) out.push_back(static_cast<uint64_t>(x));
    }
    return out;
}

inline std::size_t bump_offset(Bump& b, std::size_t bytes,
                               std::size_t align_bytes = k_align_bytes) {
    const std::size_t off = math::align_up(b.offset, align_bytes);
    b.offset = off;
    (void)b.alloc<std::byte>(bytes, align_bytes);
    return off;
}

inline std::optional<weights::Dense> slice_dense_rows(const weights::Dense& w, int row_off,
                                                      int row_cnt) noexcept {
    if (w.data == nullptr || w.row_map != nullptr || row_off < 0 || row_cnt <= 0 ||
        row_off + row_cnt > w.rows) {
        return std::nullopt;
    }
    const auto* base = static_cast<const std::byte*>(w.data);
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        if (w.strip_map != nullptr || (row_off % 16) != 0 || (row_cnt % 16) != 0 ||
            w.scales != nullptr || w.zeros != nullptr ||
            kernels::dense::s8tc_matrix_bytes(w.format, row_cnt, w.cols) == 0) {
            return std::nullopt;
        }
        const std::size_t off_bytes = kernels::dense::s8tc_matrix_bytes(w.format, row_off, w.cols);
        if (off_bytes == 0 && row_off > 0) return std::nullopt;
        weights::Dense out = w;
        out.rows = row_cnt;
        out.data = base + off_bytes;
        return out;
    }
    if (w.layout != weights::DenseLayout::row_major || w.group_elems != 0 ||
        w.strip_map != nullptr) {
        return std::nullopt;
    }
    std::size_t row_bytes = 0;
    std::size_t scale_row_bytes = 0;
    switch (w.format) {
        case weights::DenseFormat::bf16:
            if (w.scales != nullptr || w.zeros != nullptr) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols) * sizeof(uint16_t);
            break;
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::int8:
            if (w.scales == nullptr || w.zeros != nullptr) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols);
            scale_row_bytes = sizeof(float);
            break;
        case weights::DenseFormat::q8_0:
            if (w.zeros != nullptr || (w.cols % 32) != 0) return std::nullopt;
            if (w.scales != nullptr) {
                row_bytes = static_cast<std::size_t>(w.cols);
                scale_row_bytes = static_cast<std::size_t>(w.cols / 32) * sizeof(uint16_t);
            } else {
                row_bytes = static_cast<std::size_t>(w.cols / 32) * 34u;
            }
            break;
        case weights::DenseFormat::q4_k:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 144u;
            break;
        case weights::DenseFormat::q5_k:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 176u;
            break;
        case weights::DenseFormat::q6_k:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 210u;
            break;
        case weights::DenseFormat::iq4_xs:
            if (w.scales != nullptr || (w.cols % 256) != 0) return std::nullopt;
            row_bytes = static_cast<std::size_t>(w.cols / 256) * 136u;
            break;
        default:
            return std::nullopt;
    }
    const std::size_t byte_off = static_cast<std::size_t>(row_off) * row_bytes;
    if ((reinterpret_cast<std::uintptr_t>(base + byte_off) & 3u) != 0u) return std::nullopt;
    weights::Dense out = w;
    out.rows = row_cnt;
    out.data = base + byte_off;
    if (scale_row_bytes > 0) {
        out.scales = static_cast<const std::byte*>(w.scales) +
                     static_cast<std::size_t>(row_off) * scale_row_bytes;
    }
    return out;
}

}
