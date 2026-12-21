#include "models/nemochonk/prompt_format.h"

namespace seppia::models::nemochonk {

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "nemochonk",
        .framing = text::ChatFraming::inline_tags,
        .effort_policy = text::EffortPolicy::passthrough,
        .strip_generation_tags = false,
        .require_template = true,
        .add_generation_prompt = false,
        .normalize_content_parts = false,
        .trim_stream_text = false,
        .probe_token = k_inst_open,
        .probe_token_alt = {},
        .turn_open = {},
        .turn_close = {},
        .text_channel = k_inst_open,
        .thinking_channel = {},
        .tool_json_channel = {},
        .tool_text_channel = {},
        .tool_error_channel = {},
        .think_open = k_think_open,
        .think_close = k_think_close,
        .tool_open = {},
        .tool_close = {},
        .required_stops = {k_eos_token},
        .optional_stops = {},
        .grammar_hard_stops = {k_eos_token},
        .image_placeholder = k_image_placeholder,
        .fallback_image_placeholder_id = -1,
    };
    return k_dialect;
}

}  // namespace seppia::models::nemochonk
