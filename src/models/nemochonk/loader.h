#pragma once

#include "core/strata.h"
#include "models/nemochonk/codec.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::nemochonk {

struct TensorView {
    const strata::TensorInfo* descriptor = nullptr;
    Codec codec = Codec::f32;
    int64_t rows = 0;
    int64_t cols = 0;

    std::span<const std::byte> bytes() const;
};

struct ExpertView {
    const strata::ExpertInfo* descriptor = nullptr;
    Codec w1 = Codec::f32;
    Codec w2 = Codec::f32;
};

TensorView load_tensor(const strata::TensorInfo& descriptor);
std::vector<TensorView> load_trunk(const strata::File& file);
ExpertView load_expert(const strata::ExpertInfo& descriptor);
std::vector<ExpertView> load_experts(const strata::File& file);
std::optional<std::vector<float>> load_routing_prior(const strata::File& file);

}  // namespace seppia::models::nemochonk
