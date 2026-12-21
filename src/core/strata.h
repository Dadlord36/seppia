#pragma once

#include "core/os.h"
#include "core/string_map.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::strata {

inline constexpr std::size_t k_page_align_bytes = 16384;
inline constexpr std::size_t k_tensor_align_bytes = 256;
inline constexpr std::size_t k_header_bytes = k_page_align_bytes;
inline constexpr std::size_t k_section_count = 6;

struct Section {
    uint64_t file_offset_bytes = 0;
    uint64_t byte_length = 0;
    std::array<std::byte, 32> sha256{};
    uint32_t id = 0;
    uint32_t flags = 0;
    uint64_t reserved = 0;
    const std::byte* data = nullptr;
};

struct TensorInfo {
    std::string name;
    std::string format;
    uint8_t codec_id = 0;
    std::vector<int64_t> shape;
    const std::byte* data = nullptr;
    uint64_t file_offset_bytes = 0;
    uint64_t byte_length = 0;
    bool fwht128 = false;
};

struct ExpertInfo {
    uint16_t expert_id = 0;
    uint8_t w1_codec_id = 0;
    uint8_t w2_codec_id = 0;
    uint16_t cluster_id = 0;
    uint16_t flags = 0;
    const std::byte* data = nullptr;
    uint64_t file_offset_bytes = 0;
    uint32_t body_bytes = 0;
    uint32_t w2_offset_bytes = 0;
    uint32_t aux0 = 0;
    uint32_t aux1 = 0;
};

class File {
  public:
    explicit File(const std::filesystem::path& path);
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    File(File&&) noexcept = default;
    File& operator=(File&&) noexcept = default;

    const std::filesystem::path& path() const noexcept { return mapped_.path(); }
    const os::MappedFile* mapped_file() const noexcept { return &mapped_; }
    std::size_t file_size() const noexcept { return mapped_.size(); }
    uint32_t flags() const noexcept { return flags_; }
    uint16_t profile() const noexcept { return profile_; }
    uint16_t tile_layout_id() const noexcept { return tile_layout_id_; }
    uint16_t part_index() const noexcept { return part_index_; }
    uint16_t part_count() const noexcept { return part_count_; }
    const std::array<Section, k_section_count>& sections() const noexcept { return sections_; }
    std::string_view manifest_text() const noexcept { return manifest_text_; }
    const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
    const TensorInfo* find(std::string_view name) const noexcept;
    const TensorInfo& require(std::string_view name) const;
    bool contains(std::string_view name) const noexcept { return find(name) != nullptr; }
    const std::vector<ExpertInfo>& experts() const noexcept { return experts_; }

  private:
    void read();
    void read_header();
    void read_manifest();
    void read_tensors(const nlohmann::json& manifest);
    void read_experts(const nlohmann::json& manifest);

    os::MappedFile mapped_;
    uint32_t flags_ = 0;
    uint16_t profile_ = 0;
    uint16_t tile_layout_id_ = 0;
    uint16_t part_index_ = 0;
    uint16_t part_count_ = 0;
    std::array<Section, k_section_count> sections_{};
    std::string manifest_text_;
    std::vector<TensorInfo> tensors_;
    StringMap<std::size_t> index_;
    std::vector<ExpertInfo> experts_;
};

}  // namespace seppia::strata
