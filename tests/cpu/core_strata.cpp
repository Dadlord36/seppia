#include "core/strata.h"
#include "strata_writer.h"
#include "test_support.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace {

using namespace seppia;

void test_synthetic_pack() {
    test::TempDir tmp("seppia_strata");
    const auto path = tmp.child("tiny.strata");
    test::write_synthetic_strata(path);

    strata::File file(path);
    SEPPIA_TEST_EQ(file.file_size(), std::size_t{98304});
    SEPPIA_TEST_EQ(file.profile(), 0);
    SEPPIA_TEST_EQ(file.sections().size(), strata::k_section_count);
    SEPPIA_TEST_EQ(file.sections()[0].byte_length, std::uint64_t{16384});
    SEPPIA_TEST_CHECK(file.manifest_text().find("nemochonk_test") != std::string_view::npos);

    SEPPIA_TEST_EQ(file.tensors().size(), std::size_t{2});
    const strata::TensorInfo& embedding = file.require("tok_embeddings.weight");
    SEPPIA_TEST_EQ(embedding.shape.size(), std::size_t{2});
    SEPPIA_TEST_EQ(embedding.shape[0], 4);
    SEPPIA_TEST_EQ(embedding.shape[1], 2);
    SEPPIA_TEST_EQ(embedding.codec_id, 17);
    SEPPIA_TEST_EQ(embedding.file_offset_bytes, std::uint64_t{32768});
    SEPPIA_TEST_EQ(embedding.byte_length, std::uint64_t{32});
    SEPPIA_TEST_CHECK(embedding.data != nullptr);
    SEPPIA_TEST_CHECK(file.find("missing") == nullptr);
    SEPPIA_TEST_THROWS(file.require("missing"), std::runtime_error);

    SEPPIA_TEST_EQ(file.experts().size(), std::size_t{2});
    const strata::ExpertInfo& expert = file.experts()[1];
    SEPPIA_TEST_EQ(expert.expert_id, 1);
    SEPPIA_TEST_EQ(expert.w1_codec_id, 17);
    SEPPIA_TEST_EQ(expert.w2_codec_id, 17);
    SEPPIA_TEST_EQ(expert.body_bytes, 16384U);
    SEPPIA_TEST_EQ(expert.w2_offset_bytes, 256U);
    SEPPIA_TEST_EQ(expert.file_offset_bytes, std::uint64_t{81920});
    SEPPIA_TEST_CHECK(expert.data != nullptr);
}

void test_rejects_invalid_section() {
    test::TempDir tmp("seppia_strata_bad");
    const auto path = tmp.child("bad.strata");
    test::write_synthetic_strata(path);
    {
        std::fstream out(path, std::ios::in | std::ios::out | std::ios::binary);
        out.seekp(0x20 + 64 + 8);
        const std::uint64_t zero = 0;
        out.write(reinterpret_cast<const char*>(&zero), sizeof(zero));
    }
    SEPPIA_TEST_THROWS(strata::File{path}, std::runtime_error);
}

}  // namespace

int main() {
    return seppia::test::run("core_strata", [] {
        test_synthetic_pack();
        test_rejects_invalid_section();
    });
}
