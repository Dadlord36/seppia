#include "models/nemochonk/topology.h"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace seppia::models::nemochonk {
namespace {

bool is_dense(int id) noexcept { return id == 1 || id == 3 || id == 69 || id == 71; }

bool is_dsa(int id) noexcept {
    return id == 5 || id == 12 || id == 21 || id == 30 || id == 39 || id == 48 || id == 57 || id == 64;
}

bool is_m_only(int id) noexcept {
    return id == 0 || id == 2 || id == 4 || id == 11 || id == 20 || id == 29 || id == 38 || id == 47 ||
           id == 56 || id == 63 || id == 68 || id == 70;
}

bool is_gdp_moe(int id) noexcept {
    return id == 7 || id == 9 || id == 14 || id == 16 || id == 18 || id == 23 || id == 25 || id == 27 ||
           id == 32 || id == 34 || id == 36 || id == 41 || id == 43 || id == 45 || id == 50 || id == 52 ||
           id == 54 || id == 59 || id == 61 || id == 66;
}

bool known_id(int id) noexcept { return is_dense(id) || is_dsa(id) || is_m_only(id) || is_gdp_moe(id); }

}  // namespace

std::vector<BlockDesc> make_blocks(std::span<const int> logical_ids) {
    std::vector<BlockDesc> blocks;
    blocks.reserve(logical_ids.size());
    int gdp_slot = 0;
    int dsa_slot = 0;
    int dense_slot = 0;
    int moe_slot = 0;
    std::array<bool, 72> seen{};
    for (const int id : logical_ids) {
        if (!known_id(id) || seen[static_cast<std::size_t>(id)]) {
            throw std::invalid_argument("unknown or duplicate NemoChonk logical layer id");
        }
        seen[static_cast<std::size_t>(id)] = true;
        BlockDesc block;
        block.logical_id = id;
        if (is_dense(id)) {
            block.ffn = FfnKind::dense_relu2;
            block.ffn_slot = dense_slot++;
        } else if (is_m_only(id)) {
            block.mixer = MixerKind::gdp_p3;
            block.mixer_slot = gdp_slot++;
        } else if (is_dsa(id)) {
            block.mixer = MixerKind::nope_dsa_mqa;
            block.mixer_slot = dsa_slot++;
            block.ffn = FfnKind::shortcut_moe;
            block.ffn_slot = moe_slot++;
        } else {
            block.mixer = MixerKind::gdp_p3;
            block.mixer_slot = gdp_slot++;
            block.ffn = FfnKind::shortcut_moe;
            block.ffn_slot = moe_slot++;
        }
        blocks.push_back(block);
    }
    return blocks;
}

std::vector<BlockDesc> production_blocks() {
    constexpr std::array<int, 44> logical_ids = {
        0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
        36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69, 70, 71,
    };
    return make_blocks(logical_ids);
}

TopologyCounts count_blocks(std::span<const BlockDesc> blocks) {
    TopologyCounts counts;
    counts.blocks = static_cast<int>(blocks.size());
    for (const BlockDesc& block : blocks) {
        if (block.mixer == MixerKind::gdp_p3) ++counts.gdp;
        if (block.mixer == MixerKind::nope_dsa_mqa) ++counts.dsa;
        if (block.ffn == FfnKind::dense_relu2) ++counts.dense;
        if (block.ffn == FfnKind::shortcut_moe) ++counts.moe;
    }
    return counts;
}

}  // namespace seppia::models::nemochonk
