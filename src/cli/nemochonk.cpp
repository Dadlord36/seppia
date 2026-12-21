#include "cli/args.h"
#include "core/parse.h"
#include "models/nemochonk/runtime.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli {
namespace {

struct NemoFlags {
    std::string model;
    std::string prompt = "Hello";
    std::string ids;
    int tokens = 8;
    int ctx = 2048;
};

std::vector<int32_t> parse_ids(std::string_view text) {
    std::vector<int32_t> out;
    for (const std::string_view item : parse::split(text, ',')) {
        const std::string_view trimmed = parse::trim_ascii(item);
        if (!trimmed.empty()) out.push_back(parse::number<int32_t>("--ids", trimmed, trimmed));
    }
    return out;
}

}  // namespace

int nemo_chonk(int argc, char** argv) {
    NemoFlags flags;
    ArgParser parser("seppia nemo-chonk", "Run native NemoChonk .strata inference");
    parser.positional("MODEL", "path to a .strata model pack", &flags.model, true);
    parser.option("--prompt", "TEXT", "prompt text used when --ids is absent", &flags.prompt);
    parser.option("--ids", "IDS", "comma-separated prompt token IDs", &flags.ids);
    parser.option("--tokens", "N", "number of tokens to generate", &flags.tokens);
    parser.option("--ctx", "N", "maximum context tokens", &flags.ctx);
    try {
        parser.parse(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia nemo-chonk: error: %s\n", e.what());
        return 2;
    }
    if (flags.tokens < 0) {
        std::fprintf(stderr, "seppia nemo-chonk: error: --tokens must be non-negative\n");
        return 2;
    }

    try {
        models::nemochonk::Engine engine(flags.model, flags.ctx);
        std::vector<int32_t> prompt = flags.ids.empty()
                                          ? engine.tokenizer().encode(flags.prompt, true)
                                          : parse_ids(flags.ids);
        if (prompt.empty()) throw std::invalid_argument("prompt is empty");
        const std::size_t context_tokens = static_cast<std::size_t>(flags.ctx);
        const std::size_t generated_forwards =
            flags.tokens == 0 ? 0 : static_cast<std::size_t>(flags.tokens - 1);
        if (prompt.size() > context_tokens || generated_forwards > context_tokens - prompt.size()) {
            throw std::invalid_argument("prompt and generation do not fit in --ctx");
        }
        for (const int32_t token : prompt) engine.forward_token(token);
        for (int i = 0; i < flags.tokens; ++i) {
            const int32_t next = engine.argmax();
            const std::string text = engine.decode(next);
            std::fputs(text.c_str(), stdout);
            std::fflush(stdout);
            if (i + 1 < flags.tokens) engine.forward_token(next);
        }
        std::fputc('\n', stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia nemo-chonk: error: %s\n", e.what());
        return 1;
    }
}

}  // namespace seppia::cli
