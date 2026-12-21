#include "test_support.h"

#include <zstd.h>

#include <array>
#include <cstddef>

namespace {

void test_decompress() {
    constexpr std::array<unsigned char, 19> compressed = {
        0x28, 0xb5, 0x2f, 0xfd, 0x60, 0x00, 0x03, 0x4d, 0x00,
        0x00, 0x10, 0x78, 0x78, 0x01, 0x00, 0xfb, 0x2b, 0x80, 0x05,
    };
    std::array<char, 1024> output{};

    const unsigned long long content_size =
        ZSTD_getFrameContentSize(compressed.data(), compressed.size());
    SEPPIA_TEST_EQ(content_size, 1024ULL);

    const std::size_t decompressed =
        ZSTD_decompress(output.data(), output.size(), compressed.data(), compressed.size());
    SEPPIA_TEST_EQ(decompressed, output.size());
    SEPPIA_TEST_EQ(ZSTD_isError(decompressed), 0U);
    for (const char byte : output) SEPPIA_TEST_EQ(byte, 'x');
}

}  // namespace

int main() {
    return seppia::test::run("core_zstd", test_decompress);
}
