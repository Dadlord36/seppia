#include "models/nemochonk/codec.h"

#include "core/convert.h"
#include "core/parse.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace seppia::models::nemochonk {
namespace {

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

uint8_t byte_at(const std::byte* p, std::size_t index) { return std::to_integer<uint8_t>(p[index]); }

std::optional<uint64_t> element_count(int64_t rows, int64_t cols) noexcept {
    if (rows <= 0 || cols <= 0) return std::nullopt;
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t c = static_cast<uint64_t>(cols);
    if (r > std::numeric_limits<uint64_t>::max() / c) return std::nullopt;
    return r * c;
}

uint64_t superblock_bytes(Codec codec) noexcept {
    switch (codec) {
        case Codec::s2_k:
        case Codec::s2_e8p: return 70;
        case Codec::s3_k: return 102;
        case Codec::s4_k: return 134;
        case Codec::s5_k: return 166;
        case Codec::s6_k: return 198;
        case Codec::s8_k: return 262;
        default: return 0;
    }
}

float e2m1_value(uint32_t nibble) noexcept {
    const uint32_t exponent = (nibble >> 1) & 3U;
    const uint32_t mantissa = nibble & 1U;
    const float magnitude = exponent != 0
                                ? (1.0f + 0.5f * static_cast<float>(mantissa)) *
                                      static_cast<float>(1U << (exponent - 1U))
                                : 0.5f * static_cast<float>(mantissa);
    return (nibble & 8U) != 0 ? -magnitude : magnitude;
}

float ue8m0_scale(uint8_t encoded) noexcept {
    return encoded == 255 ? 0.0f : std::ldexp(1.0f, static_cast<int>(encoded) - 127);
}

float sk_scale(const std::byte* superblock, std::size_t element) noexcept {
    const float d = f16_to_f32(load_u16(superblock));
    return d * (static_cast<float>(byte_at(superblock, 2 + (element >> 6))) / 255.0f);
}

float sk_value(Codec codec, const std::byte* superblock, std::size_t element,
               std::span<const std::byte> e8p_table) {
    const auto byte = [&](std::size_t offset) { return byte_at(superblock, offset); };
    switch (codec) {
        case Codec::s8_k:
            return static_cast<float>(std::bit_cast<int8_t>(byte(6 + element)));
        case Codec::s6_k: {
            const uint32_t low = (byte(6 + (element >> 1)) >> (4 * (element & 1))) & 0xFU;
            const uint32_t high = (byte(134 + (element >> 2)) >> (2 * (element & 3))) & 0x3U;
            return static_cast<float>(low | (high << 4)) - 31.5f;
        }
        case Codec::s4_k: {
            const uint32_t value = (byte(6 + (element >> 1)) >> (4 * (element & 1))) & 0xFU;
            return static_cast<float>(value) - 7.5f;
        }
        case Codec::s5_k: {
            const uint32_t low = (byte(6 + (element >> 1)) >> (4 * (element & 1))) & 0xFU;
            const uint32_t high = (byte(134 + (element >> 3)) >> (element & 7)) & 0x1U;
            return static_cast<float>(low | (high << 4)) - 15.5f;
        }
        case Codec::s3_k: {
            const uint32_t low = (byte(6 + (element >> 2)) >> (2 * (element & 3))) & 0x3U;
            const uint32_t high = (byte(70 + (element >> 3)) >> (element & 7)) & 0x1U;
            return static_cast<float>(low | (high << 2)) - 3.5f;
        }
        case Codec::s2_k: {
            const uint32_t value = (byte(6 + (element >> 2)) >> (2 * (element & 3))) & 0x3U;
            return static_cast<float>(value) - 1.5f;
        }
        case Codec::s2_e8p: {
            const std::size_t group = element >> 3;
            const std::size_t lane = element & 7;
            const uint8_t index = byte(6 + 2 * group);
            const uint8_t signs = byte(7 + 2 * group);
            const float magnitude = static_cast<float>(byte_at(e8p_table.data(), index * 8 + lane));
            if (magnitude == 0.0f) return 0.0f;
            return ((signs >> lane) & 1U) != 0 ? -magnitude : magnitude;
        }
        default: throw std::invalid_argument("invalid S_K codec");
    }
}

void decode_superblocks(std::span<const std::byte> encoded, Codec codec, std::size_t count,
                        std::span<const std::byte> e8p_table, std::span<float> output) {
    const std::size_t block_bytes = static_cast<std::size_t>(superblock_bytes(codec));
    for (std::size_t block = 0; block < count / 256; ++block) {
        const std::byte* superblock = encoded.data() + block * block_bytes;
        for (std::size_t element = 0; element < 256; ++element) {
            output[block * 256 + element] =
                sk_scale(superblock, element) * sk_value(codec, superblock, element, e8p_table);
        }
    }
}

void decode_mxfp4(std::span<const std::byte> encoded, std::size_t count, std::span<float> output) {
    const std::byte* scales = encoded.data() + count / 2;
    for (std::size_t block = 0; block < count / 32; ++block) {
        const float scale = ue8m0_scale(byte_at(scales, block));
        for (std::size_t lane = 0; lane < 16; ++lane) {
            const uint8_t packed = byte_at(encoded.data(), block * 16 + lane);
            output[block * 32 + 2 * lane] = e2m1_value(packed & 0xFU) * scale;
            output[block * 32 + 2 * lane + 1] = e2m1_value(packed >> 4) * scale;
        }
    }
}

void decode_raw(std::span<const std::byte> encoded, Codec codec, std::size_t count,
                std::span<float> output) {
    for (std::size_t i = 0; i < count; ++i) {
        switch (codec) {
            case Codec::f32: output[i] = std::bit_cast<float>(load_u32(encoded.data() + i * 4)); break;
            case Codec::bf16: output[i] = bf16_to_f32(load_u16(encoded.data() + i * 2)); break;
            case Codec::f16: output[i] = f16_to_f32(load_u16(encoded.data() + i * 2)); break;
            case Codec::u8: output[i] = static_cast<float>(byte_at(encoded.data(), i)); break;
            case Codec::i8:
                output[i] = static_cast<float>(std::bit_cast<int8_t>(byte_at(encoded.data(), i)));
                break;
            case Codec::i16:
                output[i] = static_cast<float>(std::bit_cast<int16_t>(load_u16(encoded.data() + i * 2)));
                break;
            case Codec::u16: output[i] = static_cast<float>(load_u16(encoded.data() + i * 2)); break;
            case Codec::i32:
                output[i] = static_cast<float>(std::bit_cast<int32_t>(load_u32(encoded.data() + i * 4)));
                break;
            default: throw std::invalid_argument("invalid raw codec");
        }
    }
}

}  // namespace

std::optional<Codec> codec_from_name(std::string_view name) {
    const std::string lower = parse::ascii_lower(name);
    if (lower == "f32") return Codec::f32;
    if (lower == "bf16") return Codec::bf16;
    if (lower == "f16") return Codec::f16;
    if (lower == "u8") return Codec::u8;
    if (lower == "i8") return Codec::i8;
    if (lower == "i16") return Codec::i16;
    if (lower == "u16") return Codec::u16;
    if (lower == "i32") return Codec::i32;
    if (lower == "s2_k") return Codec::s2_k;
    if (lower == "s3_k") return Codec::s3_k;
    if (lower == "s4_k") return Codec::s4_k;
    if (lower == "s5_k") return Codec::s5_k;
    if (lower == "s6_k") return Codec::s6_k;
    if (lower == "s2_e8p") return Codec::s2_e8p;
    if (lower == "s8_k") return Codec::s8_k;
    if (lower == "mxfp4") return Codec::mxfp4;
    return std::nullopt;
}

std::optional<Codec> codec_from_wire_id(uint8_t id) noexcept {
    switch (id) {
        case 2: return Codec::s2_k;
        case 3: return Codec::s3_k;
        case 4: return Codec::s4_k;
        case 5: return Codec::s5_k;
        case 6: return Codec::s6_k;
        case 7: return Codec::s2_e8p;
        case 8: return Codec::s8_k;
        case 9: return Codec::mxfp4;
        case 16: return Codec::bf16;
        case 17: return Codec::f32;
        case 18: return Codec::i32;
        case 19: return Codec::i16;
        default: return std::nullopt;
    }
}

uint8_t wire_id(Codec codec) noexcept {
    switch (codec) {
        case Codec::f32: return 17;
        case Codec::bf16: return 16;
        case Codec::f16:
        case Codec::u16: return 20;
        case Codec::u8:
        case Codec::i8: return 21;
        case Codec::i16: return 19;
        case Codec::i32: return 18;
        case Codec::s2_k: return 2;
        case Codec::s3_k: return 3;
        case Codec::s4_k: return 4;
        case Codec::s5_k: return 5;
        case Codec::s6_k: return 6;
        case Codec::s2_e8p: return 7;
        case Codec::s8_k: return 8;
        case Codec::mxfp4: return 9;
    }
    return 0;
}

std::optional<uint64_t> encoded_bytes(int64_t rows, int64_t cols, Codec codec) noexcept {
    const auto count = element_count(rows, cols);
    if (!count) return std::nullopt;
    const auto multiply = [&](uint64_t factor) -> std::optional<uint64_t> {
        if (*count > std::numeric_limits<uint64_t>::max() / factor) return std::nullopt;
        return *count * factor;
    };
    switch (codec) {
        case Codec::f32:
        case Codec::i32: return multiply(4);
        case Codec::bf16:
        case Codec::f16:
        case Codec::i16:
        case Codec::u16: return multiply(2);
        case Codec::u8:
        case Codec::i8: return count;
        case Codec::mxfp4: {
            if (cols % 32 != 0 || *count % 32 != 0) return std::nullopt;
            const uint64_t weights = *count / 2;
            const uint64_t scales = *count / 32;
            if (weights > std::numeric_limits<uint64_t>::max() - scales) return std::nullopt;
            return weights + scales;
        }
        default: break;
    }
    const uint64_t block_bytes = superblock_bytes(codec);
    if (block_bytes == 0 || *count % 256 != 0) return std::nullopt;
    const uint64_t blocks = *count / 256;
    if (blocks > std::numeric_limits<uint64_t>::max() / block_bytes) return std::nullopt;
    return blocks * block_bytes;
}

std::vector<float> decode(std::span<const std::byte> encoded, Codec codec, int64_t rows, int64_t cols,
                          std::span<const std::byte> e8p_table) {
    const auto expected = encoded_bytes(rows, cols, codec);
    if (!expected || *expected > std::numeric_limits<std::size_t>::max() || *expected != encoded.size()) {
        throw std::invalid_argument("NemoChonk codec byte length mismatch");
    }
    const auto count = element_count(rows, cols);
    if (!count || *count > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("NemoChonk codec element count overflow");
    }
    if (codec == Codec::s2_e8p && e8p_table.size() != 256 * 8) {
        throw std::invalid_argument("S2_E8P requires a 256x8 magnitude table");
    }

    const std::size_t elements = static_cast<std::size_t>(*count);
    std::vector<float> output(elements);
    if (codec == Codec::mxfp4) {
        decode_mxfp4(encoded, elements, output);
    } else if (superblock_bytes(codec) != 0) {
        decode_superblocks(encoded, codec, elements, e8p_table, output);
    } else {
        decode_raw(encoded, codec, elements, output);
    }
    return output;
}

void fwht128(std::span<float> values) {
    if (values.size() % 128 != 0) throw std::invalid_argument("FWHT128 requires 128-value blocks");
    const float inverse = 1.0f / std::sqrt(128.0f);
    for (std::size_t base = 0; base < values.size(); base += 128) {
        for (std::size_t width = 1; width < 128; width *= 2) {
            for (std::size_t i = base; i < base + 128; i += 2 * width) {
                for (std::size_t j = i; j < i + width; ++j) {
                    const float a = values[j];
                    const float b = values[j + width];
                    values[j] = a + b;
                    values[j + width] = a - b;
                }
            }
        }
        for (std::size_t i = base; i < base + 128; ++i) values[i] *= inverse;
    }
}

double dot(std::span<const float> lhs, std::span<const float> rhs) {
    if (lhs.size() != rhs.size()) throw std::invalid_argument("dot dimension mismatch");
    double result = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        result += static_cast<double>(lhs[i]) * static_cast<double>(rhs[i]);
    }
    return result;
}

}  // namespace seppia::models::nemochonk
