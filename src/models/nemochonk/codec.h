#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::nemochonk {

enum class Codec : uint8_t {
    f32,
    bf16,
    f16,
    u8,
    i8,
    i16,
    u16,
    i32,
    s2_k,
    s3_k,
    s4_k,
    s5_k,
    s6_k,
    s2_e8p,
    s8_k,
    mxfp4,
};

std::optional<Codec> codec_from_name(std::string_view name);
std::optional<Codec> codec_from_wire_id(uint8_t id) noexcept;
uint8_t wire_id(Codec codec) noexcept;
std::optional<uint64_t> encoded_bytes(int64_t rows, int64_t cols, Codec codec) noexcept;

std::vector<float> decode(std::span<const std::byte> encoded, Codec codec, int64_t rows, int64_t cols,
                          std::span<const std::byte> e8p_table = {});
void fwht128(std::span<float> values);
double dot(std::span<const float> lhs, std::span<const float> rhs);

}  // namespace seppia::models::nemochonk
