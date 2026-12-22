#include "core/convert.h"
#include "models/nemochonk/codec.h"
#include "models/nemochonk/loader.h"
#include "models/nemochonk/topology.h"
#include "strata_writer.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::nemochonk;

std::vector<std::byte> bytes_of(const void* data, std::size_t size) {
    std::vector<std::byte> out(size);
    if (size > 0) std::memcpy(out.data(), data, size);
    return out;
}

std::vector<std::byte> make_superblock(Codec codec) {
    const auto size = encoded_bytes(1, 256, codec);
    SEPPIA_TEST_CHECK(size.has_value());
    std::vector<std::byte> out(static_cast<std::size_t>(*size), std::byte{0});
    out[0] = std::byte{0x00};
    out[1] = std::byte{0x3c};
    for (std::size_t i = 2; i < 6; ++i) out[i] = std::byte{0xff};
    return out;
}

void expect_vector(const std::vector<float>& actual, const std::vector<float>& expected) {
    SEPPIA_TEST_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) SEPPIA_TEST_NEAR(actual[i], expected[i], 1e-6);
}

void test_raw_codecs() {
    const std::array<float, 2> f32_values = {1.0f, -2.5f};
    expect_vector(decode(bytes_of(f32_values.data(), sizeof(f32_values)), Codec::f32, 1, 2),
                  std::vector<float>(f32_values.begin(), f32_values.end()));

    const std::array<uint16_t, 2> bf16_values = {0x3f80, 0xc020};
    expect_vector(decode(bytes_of(bf16_values.data(), sizeof(bf16_values)), Codec::bf16, 1, 2),
                  std::vector<float>{1.0f, -2.5f});
    const std::array<uint16_t, 2> f16_values = {0x3c00, 0xc100};
    expect_vector(decode(bytes_of(f16_values.data(), sizeof(f16_values)), Codec::f16, 1, 2),
                  std::vector<float>{1.0f, -2.5f});

    const std::array<uint8_t, 2> u8_values = {0, 255};
    expect_vector(decode(bytes_of(u8_values.data(), sizeof(u8_values)), Codec::u8, 1, 2),
                  std::vector<float>{0.0f, 255.0f});
    const std::array<uint8_t, 2> i8_values = {0x80, 0x7f};
    expect_vector(decode(bytes_of(i8_values.data(), sizeof(i8_values)), Codec::i8, 1, 2),
                  std::vector<float>{-128.0f, 127.0f});
    const std::array<uint16_t, 2> i16_values = {0x8000, 0x7fff};
    expect_vector(decode(bytes_of(i16_values.data(), sizeof(i16_values)), Codec::i16, 1, 2),
                  std::vector<float>{-32768.0f, 32767.0f});
    const std::array<uint16_t, 2> u16_values = {0, 0xffff};
    expect_vector(decode(bytes_of(u16_values.data(), sizeof(u16_values)), Codec::u16, 1, 2),
                  std::vector<float>{0.0f, 65535.0f});
    const std::array<uint32_t, 2> i32_values = {0x80000000U, 0x7fffffffU};
    expect_vector(decode(bytes_of(i32_values.data(), sizeof(i32_values)), Codec::i32, 1, 2),
                  std::vector<float>{-2147483648.0f, 2147483648.0f});
}

void test_superblock_codecs() {
    auto s8 = make_superblock(Codec::s8_k);
    std::vector<float> s8_expected(256);
    for (std::size_t i = 0; i < 256; ++i) {
        const uint8_t raw = static_cast<uint8_t>(i);
        s8[6 + i] = static_cast<std::byte>(raw);
        s8_expected[i] = static_cast<float>(std::bit_cast<int8_t>(raw));
    }
    expect_vector(decode(s8, Codec::s8_k, 1, 256), s8_expected);

    auto s3 = make_superblock(Codec::s3_k);
    s3[6] = std::byte{0xe4};
    s3[70] = std::byte{0x01};
    std::vector<float> s3_expected(256, -3.5f);
    s3_expected[0] = 0.5f;
    s3_expected[1] = -2.5f;
    s3_expected[2] = -1.5f;
    s3_expected[3] = -0.5f;
    expect_vector(decode(s3, Codec::s3_k, 1, 256), s3_expected);

    auto s2 = make_superblock(Codec::s2_k);
    s2[6] = std::byte{0xe4};
    std::vector<float> s2_expected(256, -1.5f);
    s2_expected[0] = -1.5f;
    s2_expected[1] = -0.5f;
    s2_expected[2] = 0.5f;
    s2_expected[3] = 1.5f;
    expect_vector(decode(s2, Codec::s2_k, 1, 256), s2_expected);

    auto s4 = make_superblock(Codec::s4_k);
    s4[6] = std::byte{0x21};
    std::vector<float> s4_expected(256, -7.5f);
    s4_expected[0] = -6.5f;
    s4_expected[1] = -5.5f;
    expect_vector(decode(s4, Codec::s4_k, 1, 256), s4_expected);

    auto s5 = make_superblock(Codec::s5_k);
    s5[6] = std::byte{0x21};
    s5[134] = std::byte{0x01};
    std::vector<float> s5_expected(256, -15.5f);
    s5_expected[0] = 1.5f;
    s5_expected[1] = -13.5f;
    expect_vector(decode(s5, Codec::s5_k, 1, 256), s5_expected);

    auto s6 = make_superblock(Codec::s6_k);
    s6[6] = std::byte{0x21};
    s6[134] = std::byte{0x01};
    std::vector<float> s6_expected(256, -31.5f);
    s6_expected[0] = -14.5f;
    s6_expected[1] = -29.5f;
    expect_vector(decode(s6, Codec::s6_k, 1, 256), s6_expected);

    std::vector<std::byte> table(256 * 8, std::byte{0});
    constexpr std::array<uint8_t, 8> magnitudes = {1, 2, 3, 4, 0, 1, 1, 1};
    for (std::size_t i = 0; i < magnitudes.size(); ++i) table[8 + i] = static_cast<std::byte>(magnitudes[i]);
    auto e8p = make_superblock(Codec::s2_e8p);
    e8p[6] = std::byte{1};
    e8p[7] = std::byte{0x05};
    std::vector<float> e8p_expected(256, 0.0f);
    e8p_expected[0] = -1.0f;
    e8p_expected[1] = 2.0f;
    e8p_expected[2] = -3.0f;
    e8p_expected[3] = 4.0f;
    e8p_expected[5] = 1.0f;
    e8p_expected[6] = 1.0f;
    e8p_expected[7] = 1.0f;
    expect_vector(decode(e8p, Codec::s2_e8p, 1, 256, table), e8p_expected);

    std::vector<std::byte> mxfp4(17, std::byte{0});
    mxfp4[0] = std::byte{0x21};
    mxfp4[16] = std::byte{128};
    std::vector<float> mxfp4_expected(32, 0.0f);
    mxfp4_expected[0] = 1.0f;
    mxfp4_expected[1] = 2.0f;
    expect_vector(decode(mxfp4, Codec::mxfp4, 1, 32), mxfp4_expected);
}

void test_math_and_topology() {
    std::vector<float> values(128, 1.0f);
    fwht128(values);
    SEPPIA_TEST_NEAR(values[0], std::sqrt(128.0f), 1e-5);
    for (std::size_t i = 1; i < values.size(); ++i) SEPPIA_TEST_NEAR(values[i], 0.0f, 1e-5);
    const std::array<float, 2> a = {1.0f, 2.0f};
    const std::array<float, 2> b = {3.0f, 4.0f};
    SEPPIA_TEST_NEAR(dot(a, b), 11.0, 1e-12);
    SEPPIA_TEST_THROWS(fwht128(std::span<float>(values.data(), 127)), std::invalid_argument);

    const auto blocks = production_blocks();
    const TopologyCounts counts = count_blocks(blocks);
    SEPPIA_TEST_EQ(counts.blocks, 44);
    SEPPIA_TEST_EQ(counts.gdp, 32);
    SEPPIA_TEST_EQ(counts.dsa, 8);
    SEPPIA_TEST_EQ(counts.dense, 4);
    SEPPIA_TEST_EQ(counts.moe, 28);
    SEPPIA_TEST_EQ(blocks.front().logical_id, 0);
    SEPPIA_TEST_CHECK(blocks.front().mixer == MixerKind::gdp_p3 && blocks.front().ffn == FfnKind::none);
    SEPPIA_TEST_EQ(blocks[1].logical_id, 1);
    SEPPIA_TEST_CHECK(blocks[1].ffn == FfnKind::dense_relu2 && blocks[1].ffn_slot == 0);
    SEPPIA_TEST_EQ(blocks[5].logical_id, 5);
    SEPPIA_TEST_CHECK(blocks[5].mixer == MixerKind::nope_dsa_mqa && blocks[5].mixer_slot == 0);
    SEPPIA_TEST_CHECK(blocks[5].ffn == FfnKind::shortcut_moe && blocks[5].ffn_slot == 0);
    SEPPIA_TEST_EQ(blocks.back().logical_id, 71);
    SEPPIA_TEST_CHECK(blocks.back().ffn == FfnKind::dense_relu2);
    SEPPIA_TEST_THROWS(make_blocks(std::array<int, 1>{999}), std::invalid_argument);
    SEPPIA_TEST_THROWS(make_blocks(std::array<int, 2>{0, 0}), std::invalid_argument);
}

void test_loader() {
    test::TempDir tmp("seppia_nemochonk_loader");
    const auto path = tmp.child("tiny.strata");
    test::write_synthetic_strata(path);
    const strata::File file(path);
    const auto trunk = load_trunk(file);
    SEPPIA_TEST_EQ(trunk.size(), std::size_t{2});
    SEPPIA_TEST_EQ(trunk[0].rows, 4);
    SEPPIA_TEST_EQ(trunk[0].cols, 2);
    SEPPIA_TEST_CHECK(trunk[0].codec == Codec::f32);
    SEPPIA_TEST_EQ(trunk[0].bytes().size(), std::size_t{32});
    SEPPIA_TEST_EQ(trunk[1].rows, 1);
    SEPPIA_TEST_EQ(trunk[1].cols, 2);
    const auto experts = load_experts(file);
    SEPPIA_TEST_EQ(experts.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(experts[0].w1 == Codec::f32 && experts[0].w2 == Codec::f32);
    SEPPIA_TEST_CHECK(!load_routing_prior(file).has_value());
}

void test_real_golden(const char* path) {
    using Json = nlohmann::json;
    strata::File file(path);
    SEPPIA_TEST_EQ(load_trunk(file).size(), std::size_t{805});
    const auto experts = load_experts(file);
    SEPPIA_TEST_EQ(experts.size(), std::size_t{14336});
    const auto prior = load_routing_prior(file);
    SEPPIA_TEST_CHECK(prior.has_value());
    SEPPIA_TEST_EQ(prior->size(), experts.size());
    for (const ExpertView& view : experts) {
        const strata::ExpertInfo& descriptor = *view.descriptor;
        const auto w1_bytes = encoded_bytes(4096, 768, view.w1);
        const auto w2_bytes = encoded_bytes(768, 4096, view.w2);
        SEPPIA_TEST_CHECK(w1_bytes.has_value() && w2_bytes.has_value());
        SEPPIA_TEST_CHECK(descriptor.w2_offset_bytes >= *w1_bytes);
        SEPPIA_TEST_CHECK(descriptor.w2_offset_bytes <= descriptor.body_bytes &&
                          *w2_bytes <= descriptor.body_bytes - descriptor.w2_offset_bytes);
    }
    const auto table = load_tensor(file.require("sq.e8p_tables")).bytes();
    SEPPIA_TEST_EQ(table.size(), std::size_t{2048});

    const strata::Section& section = file.sections()[5];
    SEPPIA_TEST_CHECK(section.data != nullptr && section.byte_length >= 4);
    uint32_t json_bytes = 0;
    std::memcpy(&json_bytes, section.data, sizeof(json_bytes));
    SEPPIA_TEST_CHECK(json_bytes > 0 && json_bytes <= section.byte_length - 4);
    const std::string_view json_text(reinterpret_cast<const char*>(section.data + 4), json_bytes);
    const Json header = Json::parse(json_text);
    const uint64_t x_offset = header.at("x_offset").get<uint64_t>();
    const std::byte* blob = section.data + 4 + json_bytes;
    const uint64_t blob_bytes = section.byte_length - 4 - json_bytes;
    SEPPIA_TEST_CHECK(x_offset <= blob_bytes);

    const auto& records = header.at("records");
    SEPPIA_TEST_EQ(records.size(), std::size_t{4});
    for (const Json& record : records) {
        const auto codec = codec_from_wire_id(static_cast<uint8_t>(record.at("code_id").get<int>()));
        SEPPIA_TEST_CHECK(codec.has_value());
        const uint64_t count = record.at("n_elems").get<uint64_t>();
        const uint64_t encoded_offset = record.at("enc_offset").get<uint64_t>();
        const uint64_t encoded_size = record.at("enc_bytes").get<uint64_t>();
        const uint64_t decoded_offset = record.at("dec_f16_offset").get<uint64_t>();
        SEPPIA_TEST_CHECK(count > 0 && count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
        SEPPIA_TEST_CHECK(encoded_offset <= blob_bytes && encoded_size <= blob_bytes - encoded_offset);
        SEPPIA_TEST_CHECK(decoded_offset <= blob_bytes && count <= (blob_bytes - decoded_offset) / 2);
        SEPPIA_TEST_CHECK(x_offset <= blob_bytes && count <= (blob_bytes - x_offset) / 4);

        const auto decoded = decode(std::span<const std::byte>(blob + encoded_offset,
                                                               static_cast<std::size_t>(encoded_size)),
                                    *codec, 1, static_cast<int64_t>(count), table);
        for (std::size_t i = 0; i < decoded.size(); ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, blob + decoded_offset + i * 2, sizeof(bits));
            const float reference = f16_to_f32(bits);
            SEPPIA_TEST_NEAR(decoded[i], reference, 1e-3 * std::abs(reference) + 1e-7);
        }

        std::vector<float> x(decoded.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, blob + x_offset + i * 4, sizeof(bits));
            x[i] = std::bit_cast<float>(bits);
        }
        std::vector<float> transformed = x;
        fwht128(transformed);
        double magnitude = 0.0;
        double transformed_magnitude = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            magnitude += std::abs(static_cast<double>(decoded[i]) * x[i]);
            transformed_magnitude += std::abs(static_cast<double>(decoded[i]) * transformed[i]);
        }
        SEPPIA_TEST_NEAR(dot(decoded, x), record.at("dot_f32").get<double>(), 1e-4 * magnitude + 1e-6);
        SEPPIA_TEST_NEAR(dot(decoded, transformed), record.at("dot_fwht128").get<double>(),
                         1e-4 * transformed_magnitude + 1e-6);
    }
}

}  // namespace

int main(int argc, char** argv) {
    return seppia::test::run("model_nemochonk", [&] {
        test_raw_codecs();
        test_superblock_codecs();
        test_math_and_topology();
        test_loader();
        if (argc > 1) test_real_golden(argv[1]);
    });
}
