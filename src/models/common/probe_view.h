#pragma once

#include <nlohmann/json.hpp>

namespace seppia::models {

struct JsonProbeView {
    const nlohmann::json& root;
    const nlohmann::json& text;
};

}  // namespace seppia::models
