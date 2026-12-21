#include "models/nemochonk/loader.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace seppia::models::nemochonk {
namespace {

std::pair<int64_t, int64_t> matrix_shape(const strata::TensorInfo& descriptor) {
    if (descriptor.shape.empty()) throw std::invalid_argument("empty NemoChonk tensor shape");
    int64_t rows = 1;
    for (std::size_t i = 0; i + 1 < descriptor.shape.size(); ++i) {
        const int64_t dim = descriptor.shape[i];
        if (dim <= 0 || rows > std::numeric_limits<int64_t>::max() / dim) {
            throw std::invalid_argument("NemoChonk tensor row count overflow");
        }
        rows *= dim;
    }
    return {rows, descriptor.shape.back()};
}

}  // namespace

std::span<const std::byte> TensorView::bytes() const {
    if (descriptor == nullptr) return {};
    if (descriptor->data == nullptr && descriptor->byte_length != 0) {
        throw std::logic_error("NemoChonk tensor has no data pointer");
    }
    if (descriptor->data == nullptr) return {};
    if (descriptor->byte_length > std::numeric_limits<std::size_t>::max()) {
        throw std::out_of_range("NemoChonk tensor byte length exceeds address space");
    }
    return {descriptor->data, static_cast<std::size_t>(descriptor->byte_length)};
}

TensorView load_tensor(const strata::TensorInfo& descriptor) {
    const auto codec = codec_from_name(descriptor.format);
    if (!codec) throw std::invalid_argument("unsupported NemoChonk tensor codec: " + descriptor.format);
    if (wire_id(*codec) != descriptor.codec_id) throw std::invalid_argument("NemoChonk tensor codec ID mismatch");
    const auto [rows, cols] = matrix_shape(descriptor);
    const auto expected = encoded_bytes(rows, cols, *codec);
    if (!expected || *expected != descriptor.byte_length) {
        throw std::invalid_argument("NemoChonk tensor shape/codec byte mismatch: " + descriptor.name);
    }
    TensorView view;
    view.descriptor = &descriptor;
    view.codec = *codec;
    view.rows = rows;
    view.cols = cols;
    return view;
}

std::vector<TensorView> load_trunk(const strata::File& file) {
    std::vector<TensorView> views;
    views.reserve(file.tensors().size());
    for (const strata::TensorInfo& descriptor : file.tensors()) views.push_back(load_tensor(descriptor));
    return views;
}

ExpertView load_expert(const strata::ExpertInfo& descriptor) {
    const auto w1 = codec_from_wire_id(descriptor.w1_codec_id);
    const auto w2 = codec_from_wire_id(descriptor.w2_codec_id);
    if (!w1 || !w2) throw std::invalid_argument("unsupported NemoChonk expert codec");
    return ExpertView{&descriptor, *w1, *w2};
}

std::vector<ExpertView> load_experts(const strata::File& file) {
    std::vector<ExpertView> views;
    views.reserve(file.experts().size());
    for (const strata::ExpertInfo& descriptor : file.experts()) views.push_back(load_expert(descriptor));
    return views;
}

}  // namespace seppia::models::nemochonk
