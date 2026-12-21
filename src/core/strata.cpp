#include "core/strata.h"

#include "core/parse.h"

#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace seppia::strata {
namespace {

constexpr uint64_t k_max_manifest_bytes = 256ULL << 20;

[[noreturn]] void fail(const std::filesystem::path& path, std::string_view what) {
    throw std::runtime_error("strata " + os::path_utf8(path) + ": " + std::string(what));
}

uint16_t load_u16(const std::byte* p) {
    uint16_t value = 0;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

uint32_t load_u32(const std::byte* p) {
    uint32_t value = 0;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

uint64_t load_u64(const std::byte* p) {
    uint64_t value = 0;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

const nlohmann::json* json_member(const nlohmann::json& object,
                                  std::initializer_list<const char*> keys) noexcept {
    for (const char* key : keys) {
        const auto it = object.find(key);
        if (it != object.end()) return &*it;
    }
    return nullptr;
}

uint64_t json_number(const nlohmann::json& value, const std::filesystem::path& path,
                     std::string_view what) {
    if (value.is_number_unsigned()) return value.get<uint64_t>();
    if (value.is_number_integer()) {
        const int64_t signed_value = value.get<int64_t>();
        if (signed_value < 0) fail(path, std::string(what) + " is negative");
        return static_cast<uint64_t>(signed_value);
    }
    fail(path, std::string(what) + " is not an integer");
}

uint64_t json_required_number(const nlohmann::json& object,
                              std::initializer_list<const char*> keys,
                              const std::filesystem::path& path, std::string_view what) {
    const nlohmann::json* value = json_member(object, keys);
    if (value == nullptr) fail(path, std::string(what) + " is missing");
    return json_number(*value, path, what);
}

std::string json_required_string(const nlohmann::json& object,
                                 std::initializer_list<const char*> keys,
                                 const std::filesystem::path& path, std::string_view what) {
    const nlohmann::json* value = json_member(object, keys);
    if (value == nullptr || !value->is_string()) fail(path, std::string(what) + " is missing or invalid");
    return value->get<std::string>();
}

uint8_t codec_from_name(std::string_view name) {
    const std::string lower = parse::ascii_lower(name);
    if (lower == "s1_5") return 1;
    if (lower == "s2_k") return 2;
    if (lower == "s3_k") return 3;
    if (lower == "s4_k") return 4;
    if (lower == "s5_k") return 5;
    if (lower == "s6_k") return 6;
    if (lower == "s2_e8p") return 7;
    if (lower == "s8_k") return 8;
    if (lower == "mxfp4") return 9;
    if (lower == "bf16") return 16;
    if (lower == "f32") return 17;
    if (lower == "i32") return 18;
    if (lower == "i16") return 19;
    if (lower == "u16" || lower == "f16") return 20;
    if (lower == "u8" || lower == "i8") return 21;
    return 0;
}

void check_region(uint64_t offset_bytes, uint64_t byte_length, uint64_t region_bytes,
                  const std::filesystem::path& path, std::string_view what) {
    if (offset_bytes > region_bytes || byte_length > region_bytes - offset_bytes) {
        fail(path, std::string(what) + " exceeds its section");
    }
}

std::string decompress_section(const std::byte* data, uint64_t byte_length,
                               const std::filesystem::path& path) {
    if (byte_length == 0 || byte_length > std::numeric_limits<std::size_t>::max()) {
        fail(path, "invalid Section 0 size");
    }
    const std::byte* src = data;
    std::size_t remaining = static_cast<std::size_t>(byte_length);
    while (remaining >= 8 && (load_u32(src) & 0xfffffff0U) == 0x184d2a50U) {
        const uint64_t frame_bytes = 8ULL + load_u32(src + 4);
        if (frame_bytes > remaining) fail(path, "truncated skippable Zstandard frame");
        src += static_cast<std::size_t>(frame_bytes);
        remaining -= static_cast<std::size_t>(frame_bytes);
    }
    if (remaining == 0) fail(path, "Section 0 has no Zstandard manifest frame");

    const std::size_t compressed_bytes = ZSTD_findFrameCompressedSize(src, remaining);
    if (ZSTD_isError(compressed_bytes)) {
        fail(path, std::string("Zstandard frame error: ") + ZSTD_getErrorName(compressed_bytes));
    }
    unsigned long long output_bound = ZSTD_getFrameContentSize(src, compressed_bytes);
    if (output_bound == ZSTD_CONTENTSIZE_UNKNOWN || output_bound == ZSTD_CONTENTSIZE_ERROR) {
        output_bound = ZSTD_decompressBound(src, compressed_bytes);
        if (output_bound == ZSTD_CONTENTSIZE_ERROR) fail(path, "cannot bound Zstandard manifest");
    }
    if (output_bound > k_max_manifest_bytes ||
        output_bound > std::numeric_limits<std::size_t>::max()) {
        fail(path, "Zstandard manifest exceeds the byte limit");
    }

    std::string output(static_cast<std::size_t>(output_bound), '\0');
    const std::size_t decoded_bytes = ZSTD_decompress(output.data(), output.size(), src, compressed_bytes);
    if (ZSTD_isError(decoded_bytes)) {
        fail(path, std::string("Zstandard decompression error: ") + ZSTD_getErrorName(decoded_bytes));
    }
    output.resize(decoded_bytes);
    if (output.empty()) fail(path, "empty Section 0 manifest");
    return output;
}

}  // namespace

File::File(const std::filesystem::path& path) : mapped_(path) { read(); }

void File::read_header() {
    if (mapped_.size() < k_header_bytes) fail(path(), "file is shorter than the header");
    if (mapped_.size() % k_page_align_bytes != 0) fail(path(), "file is not 16 KiB aligned");
    if (std::memcmp(mapped_.data(), "STRATA\0\1", 8) != 0) fail(path(), "invalid magic");

    flags_ = load_u32(mapped_.data() + 8);
    profile_ = load_u16(mapped_.data() + 12);
    const uint16_t num_sections = load_u16(mapped_.data() + 14);
    tile_layout_id_ = load_u16(mapped_.data() + 16);
    part_index_ = load_u16(mapped_.data() + 18);
    part_count_ = load_u16(mapped_.data() + 20);
    if (num_sections != k_section_count) fail(path(), "expected six sections");
    if (tile_layout_id_ >= 4096) fail(path(), "invalid tile layout");
    if (part_index_ > 1 || part_count_ > 1 || (part_count_ == 0 && part_index_ != 0)) {
        fail(path(), "multi-part packs are not supported");
    }

    const uint64_t file_size = static_cast<uint64_t>(mapped_.size());
    for (std::size_t i = 0; i < k_section_count; ++i) {
        const std::byte* entry = mapped_.data() + 0x20 + i * 64;
        Section& section = sections_[i];
        section.file_offset_bytes = load_u64(entry);
        section.byte_length = load_u64(entry + 8);
        std::memcpy(section.sha256.data(), entry + 16, section.sha256.size());
        section.id = load_u32(entry + 48);
        section.flags = load_u32(entry + 52);
        section.reserved = load_u64(entry + 56);
        if (section.id != i) fail(path(), "section table id mismatch");
        if (section.byte_length == 0) continue;
        if (section.file_offset_bytes < k_header_bytes ||
            section.file_offset_bytes % k_page_align_bytes != 0 ||
            section.byte_length % k_page_align_bytes != 0) {
            fail(path(), "section is not 16 KiB aligned");
        }
        if (section.file_offset_bytes > file_size ||
            section.byte_length > file_size - section.file_offset_bytes) {
            fail(path(), "section exceeds the file");
        }
        section.data = mapped_.data() + static_cast<std::size_t>(section.file_offset_bytes);
    }

    for (std::size_t i = 0; i < k_section_count; ++i) {
        for (std::size_t j = i + 1; j < k_section_count; ++j) {
            const Section& a = sections_[i];
            const Section& b = sections_[j];
            if (a.byte_length == 0 || b.byte_length == 0) continue;
            const uint64_t begin = std::max(a.file_offset_bytes, b.file_offset_bytes);
            const uint64_t end = std::min(a.file_offset_bytes + a.byte_length,
                                          b.file_offset_bytes + b.byte_length);
            if (begin < end) fail(path(), "sections overlap");
        }
    }
    if (sections_[0].byte_length == 0) fail(path(), "Section 0 manifest is missing");
}

void File::read_manifest() {
    manifest_text_ = decompress_section(sections_[0].data, sections_[0].byte_length, path());
}

void File::read() {
    read_header();
    read_manifest();
    nlohmann::json manifest;
    try {
        manifest = nlohmann::json::parse(manifest_text_);
    } catch (const nlohmann::json::exception& e) {
        fail(path(), std::string("invalid Section 0 JSON: ") + e.what());
    }
    if (!manifest.is_object()) fail(path(), "Section 0 manifest is not an object");
    read_tensors(manifest);
    read_experts(manifest);
}

void File::read_tensors(const nlohmann::json& manifest) {
    const nlohmann::json* list = json_member(manifest, {"trunk_tensors"});
    if (list == nullptr) return;
    if (!list->is_array()) fail(path(), "trunk_tensors is not an array");

    const Section& section = sections_[1];
    for (const nlohmann::json& item : *list) {
        if (!item.is_object()) fail(path(), "trunk tensor is not an object");
        TensorInfo tensor;
        tensor.name = json_required_string(item, {"name"}, path(), "tensor name");
        tensor.format = json_required_string(item, {"format", "dtype", "codec"}, path(), "tensor format");
        tensor.codec_id = codec_from_name(tensor.format);
        if (const nlohmann::json* id = json_member(item, {"code_id"})) {
            const uint64_t raw_id = json_number(*id, path(), "tensor code_id");
            if (raw_id > 255 || (tensor.codec_id != 0 && tensor.codec_id != raw_id)) {
                fail(path(), "tensor codec mismatch");
            }
            tensor.codec_id = static_cast<uint8_t>(raw_id);
        }
        if (tensor.codec_id == 0) fail(path(), "unknown tensor codec for " + tensor.name);

        const nlohmann::json* shape = json_member(item, {"shape"});
        if (shape == nullptr || !shape->is_array() || shape->empty()) {
            fail(path(), "tensor shape is missing or empty for " + tensor.name);
        }
        for (const nlohmann::json& dim : *shape) {
            const uint64_t value = json_number(dim, path(), "tensor dimension");
            if (value == 0 || value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                fail(path(), "invalid tensor dimension for " + tensor.name);
            }
            tensor.shape.push_back(static_cast<int64_t>(value));
        }

        const uint64_t offset_bytes = json_required_number(item, {"offset"}, path(), "tensor offset");
        const uint64_t byte_length = json_required_number(item, {"bytes", "byte_length"}, path(),
                                                           "tensor byte length");
        if (byte_length == 0) fail(path(), "empty tensor " + tensor.name);
        if (offset_bytes % k_tensor_align_bytes != 0) {
            fail(path(), "tensor offset is not 256 B aligned for " + tensor.name);
        }
        check_region(offset_bytes, byte_length, section.byte_length, path(), "tensor " + tensor.name);
        tensor.file_offset_bytes = section.file_offset_bytes + offset_bytes;
        tensor.byte_length = byte_length;
        tensor.data = mapped_.data() + static_cast<std::size_t>(tensor.file_offset_bytes);
        if (const nlohmann::json* fwht = json_member(item, {"fwht128"})) {
            if (!fwht->is_boolean()) fail(path(), "tensor fwht128 is not boolean for " + tensor.name);
            tensor.fwht128 = fwht->get<bool>();
        }
        if (index_.contains(tensor.name)) fail(path(), "duplicate tensor " + tensor.name);
        index_.emplace(tensor.name, tensors_.size());
        tensors_.push_back(std::move(tensor));
    }
}

void File::read_experts(const nlohmann::json& manifest) {
    const nlohmann::json* expert_count_value =
        json_member(manifest, {"num_experts_per_layer", "num_experts", "n_experts"});
    const Section& directory = sections_[3];
    if (directory.byte_length == 0) {
        if (expert_count_value != nullptr) fail(path(), "expert directory is missing");
        return;
    }
    if (expert_count_value == nullptr) fail(path(), "expert count is missing");
    const uint64_t experts_per_layer = json_number(*expert_count_value, path(), "experts per layer");
    if (experts_per_layer == 0) fail(path(), "expert count is zero");

    std::optional<uint64_t> declared_moe_layers;
    if (const nlohmann::json* count = json_member(manifest, {"num_moe_layers", "n_moe_layers"})) {
        declared_moe_layers = json_number(*count, path(), "MoE layer count");
    }
    uint64_t moe_layers = 0;
    if (const nlohmann::json* ids = json_member(manifest, {"moe_layer_ids"})) {
        if (!ids->is_array()) fail(path(), "moe_layer_ids is not an array");
        moe_layers = static_cast<uint64_t>(ids->size());
        for (const nlohmann::json& id : *ids) (void)json_number(id, path(), "MoE layer id");
        if (declared_moe_layers && *declared_moe_layers != moe_layers) {
            fail(path(), "MoE layer count does not match moe_layer_ids");
        }
    } else if (declared_moe_layers) {
        moe_layers = *declared_moe_layers;
    } else {
        moe_layers = 1;
    }
    if (moe_layers == 0) fail(path(), "MoE layer count is zero");
    if (moe_layers > std::numeric_limits<uint64_t>::max() / experts_per_layer) {
        fail(path(), "expert count overflows");
    }
    const uint64_t expert_count = moe_layers * experts_per_layer;
    if (expert_count > directory.byte_length / 32 ||
        expert_count > std::numeric_limits<std::size_t>::max()) {
        fail(path(), "expert directory is too small");
    }
    if (sections_[4].byte_length == 0) fail(path(), "expert slab section is missing");

    experts_.reserve(static_cast<std::size_t>(expert_count));
    const Section& slabs = sections_[4];
    for (uint64_t i = 0; i < expert_count; ++i) {
        const std::byte* record = directory.data + static_cast<std::size_t>(i * 32);
        ExpertInfo expert;
        expert.expert_id = load_u16(record);
        expert.w1_codec_id = static_cast<uint8_t>(record[2]);
        expert.w2_codec_id = static_cast<uint8_t>(record[3]);
        expert.cluster_id = load_u16(record + 4);
        expert.flags = load_u16(record + 6);
        const uint64_t body_offset_bytes = load_u64(record + 8);
        expert.body_bytes = load_u32(record + 16);
        expert.w2_offset_bytes = load_u32(record + 20);
        expert.aux0 = load_u32(record + 24);
        expert.aux1 = load_u32(record + 28);
        if (expert.expert_id >= experts_per_layer) fail(path(), "expert id is out of range");
        if (expert.body_bytes == 0 || body_offset_bytes % k_page_align_bytes != 0 ||
            expert.body_bytes % k_page_align_bytes != 0) {
            fail(path(), "expert slab is not 16 KiB aligned");
        }
        check_region(body_offset_bytes, expert.body_bytes, slabs.byte_length, path(), "expert slab");
        if (expert.w2_offset_bytes >= expert.body_bytes ||
            expert.w2_offset_bytes % k_tensor_align_bytes != 0) {
            fail(path(), "expert w2 offset is invalid");
        }
        expert.file_offset_bytes = slabs.file_offset_bytes + body_offset_bytes;
        expert.data = mapped_.data() + static_cast<std::size_t>(expert.file_offset_bytes);
        experts_.push_back(expert);
    }
}

const TensorInfo* File::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& File::require(std::string_view name) const {
    if (const TensorInfo* tensor = find(name)) return *tensor;
    throw std::runtime_error("strata " + os::path_utf8(path()) + ": missing tensor " + std::string(name));
}

}  // namespace seppia::strata
