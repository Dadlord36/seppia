#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace seppia::models::nemochonk {

enum class MixerKind : uint8_t { none, gdp_p3, nope_dsa_mqa };
enum class FfnKind : uint8_t { none, dense_relu2, shortcut_moe };

struct BlockDesc {
    int logical_id = 0;
    MixerKind mixer = MixerKind::none;
    FfnKind ffn = FfnKind::none;
    int mixer_slot = -1;
    int ffn_slot = -1;
};

struct TopologyCounts {
    int blocks = 0;
    int gdp = 0;
    int dsa = 0;
    int dense = 0;
    int moe = 0;
};

std::vector<BlockDesc> make_blocks(std::span<const int> logical_ids);
std::vector<BlockDesc> production_blocks();
TopologyCounts count_blocks(std::span<const BlockDesc> blocks);

}  // namespace seppia::models::nemochonk
