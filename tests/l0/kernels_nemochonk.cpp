#include "l0_common.h"

#include "models/nemochonk/codec.h"
#include "models/nemochonk/runtime_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace nc = seppia::models::nemochonk;

namespace {

std::vector<uint8_t> bytes_of(const std::vector<std::byte>& input) {
    std::vector<uint8_t> out(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) out[i] = std::to_integer<uint8_t>(input[i]);
    return out;
}

std::vector<std::byte> make_s8() {
    std::vector<std::byte> raw(4 * 262, std::byte{0});
    for (int block = 0; block < 4; ++block) {
        auto* sb = raw.data() + block * 262;
        sb[0] = std::byte{0x00};
        sb[1] = std::byte{0x3c};
        for (int group = 0; group < 4; ++group) sb[2 + group] = std::byte{0xff};
        for (int i = 0; i < 256; ++i) {
            const int value = static_cast<int>(i % 17) - 8;
            sb[6 + i] = static_cast<std::byte>(static_cast<uint8_t>(value));
        }
    }
    return raw;
}

std::vector<std::byte> make_mxfp4() {
    std::vector<std::byte> raw(512 + 32, std::byte{0x21});
    for (int i = 512; i < 544; ++i) raw[static_cast<std::size_t>(i)] = std::byte{127};
    return raw;
}

void check_gemv(const GpuContext& ctx, nc::Codec codec, const std::vector<std::byte>& raw) {
    constexpr int rows = 2;
    constexpr int cols = 512;
    const auto weights = nc::decode(raw, codec, rows, cols);
    std::vector<uint16_t> input_bits(cols);
    for (int i = 0; i < cols; ++i) {
        input_bits[static_cast<std::size_t>(i)] = f32_to_bf16(static_cast<float>(i % 13 - 6) * 0.01f);
    }
    DeviceArray<uint8_t> d_raw(bytes_of(raw));
    DeviceArray<uint16_t> d_input(input_bits);
    DeviceArray<float> d_prepared(cols);
    DeviceArray<float> d_output(rows);
    const auto* input = reinterpret_cast<const __nv_bfloat16*>(d_input.get());
    nc::kernels::prepare_f32(input, d_prepared.get(), cols, false, false, 16.0f, ctx.stream.get());
    nc::kernels::codec_gemv(d_raw.get(), static_cast<uint8_t>(codec), rows, cols, nullptr,
                            d_prepared.get(), d_output.get(), true, ctx.stream.get());
    ctx.sync();
    const auto got = d_output.download();
    const auto prepared = d_prepared.download();
    for (int row = 0; row < rows; ++row) {
        double expected = 0.0;
        for (int col = 0; col < cols; ++col) {
            expected += static_cast<double>(weights[static_cast<std::size_t>(row) * cols + col]) * prepared[col];
        }
        SEPPIA_TEST_NEAR(got[static_cast<std::size_t>(row)], expected, 1e-4 * std::max(1.0, std::abs(expected)));
    }
}

void check_prepare_and_transform(const GpuContext& ctx) {
    constexpr int count = 256;
    std::vector<uint16_t> input_bits(count);
    std::vector<float> expected(count);
    std::vector<float> transform_input(count);
    for (int i = 0; i < count; ++i) {
        const float value = static_cast<float>(i % 19 - 9) * 0.2f;
        input_bits[static_cast<std::size_t>(i)] = f32_to_bf16(value);
        const float x = bf16_to_f32(input_bits[static_cast<std::size_t>(i)]);
        transform_input[static_cast<std::size_t>(i)] = x;
        const float c = 16.0f * std::tanh(x / 16.0f);
        const float r = c > 0.0f ? c : 0.0f;
        expected[static_cast<std::size_t>(i)] = r * r;
    }
    nc::fwht128(expected);
    DeviceArray<uint16_t> d_input(input_bits);
    DeviceArray<float> d_output(count);
    const auto* input = reinterpret_cast<const __nv_bfloat16*>(d_input.get());
    nc::kernels::prepare_f32(input, d_output.get(), count, true, true, 16.0f, ctx.stream.get());
    ctx.sync();
    const auto got = d_output.download();
    for (int i = 0; i < count; ++i) SEPPIA_TEST_NEAR(got[static_cast<std::size_t>(i)], expected[i], 2e-5);

    DeviceArray<float> d_values(transform_input);
    nc::kernels::transform_f32(d_values.get(), count, true, true, 16.0f, ctx.stream.get());
    ctx.sync();
    const auto transformed = d_values.download();
    for (int i = 0; i < count; ++i) SEPPIA_TEST_NEAR(transformed[i], expected[i], 2e-5);
}

void check_accumulate(const GpuContext& ctx) {
    DeviceArray<float> dst(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    DeviceArray<float> src(std::vector<float>{0.5f, -1.0f, 2.0f, 4.0f});
    nc::kernels::weighted_accumulate_f32(dst.get(), src.get(), 0.25f, 4, ctx.stream.get());
    ctx.sync();
    const auto got = dst.download();
    SEPPIA_TEST_NEAR(got[0], 1.125, 1e-6);
    SEPPIA_TEST_NEAR(got[1], 1.75, 1e-6);
    SEPPIA_TEST_NEAR(got[2], 3.5, 1e-6);
    SEPPIA_TEST_NEAR(got[3], 5.0, 1e-6);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_nemochonk", [] {
        const GpuContext ctx;
        check_gemv(ctx, nc::Codec::s8_k, make_s8());
        check_gemv(ctx, nc::Codec::mxfp4, make_mxfp4());
        check_prepare_and_transform(ctx);
        check_accumulate(ctx);
    });
}
