#include "models/nemochonk/profiler.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <string>

namespace {

using Json = nlohmann::json;
using namespace seppia::models::nemochonk;

void test_profiler_json() {
    seppia::test::TempDir tmp("seppia_nemochonk_profiler");
    const auto path = tmp.child("profile.json");
    Profiler profiler(path);
    {
        Profiler::Scope scope(profiler, "gemm");
    }
    profiler.add_stage("router", 0.25);
    profiler.record_request(17, 7, 2.0, 1.0);
    profiler.add_transfer(TransferKind::h2d, 1024);
    profiler.add_transfer(TransferKind::d2h, 2048);

    MemorySnapshot memory;
    memory.model_hash = 42;
    memory.gpu_free_bytes = 100;
    memory.gpu_total_bytes = 1000;
    memory.gpu_used_bytes = 900;
    memory.major_buffer_bytes = 500;
    memory.trunk_bytes = 200;
    memory.trunk_bf16_bytes = 400;
    memory.output_bytes = 100;
    memory.dequant_bytes = 50;
    memory.expert_slab_bytes = 25;
    memory.expert_pool_bytes = 50;
    memory.expert_cache_slots = 8;
    memory.expert_cache_slots_per_layer = 2;
    memory.expert_cache_hits = 3;
    memory.expert_cache_misses = 1;
    memory.blas_workspace_bytes = 25;
    memory.gdp_state_bytes = 50;
    memory.dsa_state_bytes = 50;
    profiler.write_json(memory, "tiny.strata");

    std::ifstream in(path, std::ios::binary);
    Json doc;
    in >> doc;
    SEPPIA_TEST_EQ(doc["schema"].get<int>(), 1);
    SEPPIA_TEST_EQ(doc["model"]["path"].get<std::string>(), "tiny.strata");
    SEPPIA_TEST_EQ(doc["model"]["hash"].get<std::uint64_t>(), std::uint64_t{42});
    SEPPIA_TEST_EQ(doc["run"]["prefill_tokens"].get<std::uint64_t>(), std::uint64_t{17});
    SEPPIA_TEST_EQ(doc["run"]["decode_tokens"].get<std::uint64_t>(), std::uint64_t{7});
    SEPPIA_TEST_NEAR(doc["run"]["prefill_tok_s"].get<double>(), 8.5, 1e-9);
    SEPPIA_TEST_NEAR(doc["run"]["decode_tok_s"].get<double>(), 7.0, 1e-9);
    SEPPIA_TEST_EQ(doc["transfers"]["h2d"]["bytes"].get<std::uint64_t>(), std::uint64_t{1024});
    SEPPIA_TEST_EQ(doc["transfers"]["d2h"]["bytes"].get<std::uint64_t>(), std::uint64_t{2048});
    SEPPIA_TEST_EQ(doc["memory"]["gpu_used_bytes"].get<std::uint64_t>(), std::uint64_t{900});
    SEPPIA_TEST_EQ(doc["memory"]["components"]["trunk_bytes"].get<std::uint64_t>(), std::uint64_t{200});
    SEPPIA_TEST_EQ(doc["memory"]["components"]["trunk_bf16_bytes"].get<std::uint64_t>(), std::uint64_t{400});
    SEPPIA_TEST_EQ(doc["memory"]["components"]["dsa_state_bytes"].get<std::uint64_t>(), std::uint64_t{50});
    SEPPIA_TEST_EQ(doc["memory"]["components"]["expert_pool_bytes"].get<std::uint64_t>(), std::uint64_t{50});
    SEPPIA_TEST_EQ(doc["expert_cache"]["slots"].get<std::uint64_t>(), std::uint64_t{8});
    SEPPIA_TEST_EQ(doc["expert_cache"]["slots_per_layer"].get<std::uint64_t>(), std::uint64_t{2});
    SEPPIA_TEST_EQ(doc["expert_cache"]["hits"].get<std::uint64_t>(), std::uint64_t{3});
    SEPPIA_TEST_EQ(doc["expert_cache"]["misses"].get<std::uint64_t>(), std::uint64_t{1});
    SEPPIA_TEST_NEAR(doc["expert_cache"]["hit_rate"].get<double>(), 0.75, 1e-9);

    bool found_router = false;
    for (const auto& row : doc["stages"]) {
        if (row["name"].get<std::string>() == "router") {
            found_router = true;
            SEPPIA_TEST_NEAR(row["total_s"].get<double>(), 0.25, 1e-9);
            SEPPIA_TEST_EQ(row["calls"].get<std::uint64_t>(), std::uint64_t{1});
        }
    }
    SEPPIA_TEST_CHECK(found_router);
}

}  // namespace

int main() {
    return seppia::test::run("nemochonk_profiler", [] { test_profiler_json(); });
}
