#pragma once

#include "text/chat.h"

#include <string_view>

namespace seppia::models::nemochonk {

inline constexpr std::string_view k_bos_token = "<s>";
inline constexpr std::string_view k_eos_token = "</s>";
inline constexpr std::string_view k_inst_open = "[INST]";
inline constexpr std::string_view k_inst_close = "[/INST]";
inline constexpr std::string_view k_think_open = "[THINK]";
inline constexpr std::string_view k_think_close = "[/THINK]";
inline constexpr std::string_view k_image_placeholder = "[IMG]";

const text::ChatDialect& chat_dialect() noexcept;

}  // namespace seppia::models::nemochonk
