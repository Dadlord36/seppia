#include "models/nemochonk/loader.h"

#include <nlohmann/json.hpp>

#include <cstring>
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

const nlohmann::json* prior_descriptor(const nlohmann::json& manifest) {
    for (const char* key : {"section2_layout", "section2_preknowing", "section2_tensors"}) {
        const auto it = manifest.find(key);
        if (it == manifest.end()) continue;
        if (it->is_object()) {
            if (const auto prior = it->find("strp_prior_f32"); prior != it->end() && prior->is_object()) {
                return &*prior;
            }
        } else if (it->is_array()) {
            for (const auto& item : *it) {
                if (!item.is_object()) continue;
                const auto name = item.find("name");
                if (name != item.end() && name->is_string() &&
                    name->get<std::string>() == "strp_prior_f32") {
                    return &item;
                }
            }
        }
    }
    return nullptr;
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

std::optional<std::vector<float>> load_routing_prior(const strata::File& file) {
    const nlohmann::json manifest = nlohmann::json::parse(file.manifest_text());
    const nlohmann::json* descriptor = prior_descriptor(manifest);
    if (descriptor == nullptr) return std::nullopt;
    const uint64_t offset = descriptor->at("offset").get<uint64_t>();
    const uint64_t bytes = descriptor->at("bytes").get<uint64_t>();
    const strata::Section& section = file.sections()[2];
    if (section.data == nullptr || offset > section.byte_length || bytes > section.byte_length - offset) {
        throw std::invalid_argument("NemoChonk routing prior exceeds Section 2");
    }
    if (file.experts().size() > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::out_of_range("NemoChonk routing prior size overflow");
    }
    const std::size_t expected = file.experts().size() * sizeof(float);
    if (bytes != expected) throw std::invalid_argument("NemoChonk routing prior byte length mismatch");
    std::vector<float> values(file.experts().size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::memcpy(values.data() + i, section.data + static_cast<std::size_t>(offset) + i * sizeof(float),
                    sizeof(float));
    }
    return values;
}

}  // namespace seppia::models::nemochonk
