#include "models/nemochonk/prompt_format.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace seppia;
using namespace seppia::text;

constexpr std::string_view k_nemochonk_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

Json added_token(int id, std::string_view content) {
    return Json{{"id", id},
                {"content", std::string(content)},
                {"single_word", false},
                {"lstrip", false},
                {"rstrip", false},
                {"normalized", false},
                {"special", true}};
}

Json make_tokenizer_json() {
    Json vocab = Json::object();
    int next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        vocab[unicode::codepoint_to_utf8(visible ? b : next++)] = b;
    }

    Json added = Json::array();
    int id = 256;
    for (const std::string_view content : {std::string_view("<s>"), std::string_view("</s>"),
                                           std::string_view("[INST]"), std::string_view("[/INST]"),
                                           std::string_view("[THINK]"), std::string_view("[/THINK]"),
                                           std::string_view("[IMG]")}) {
        added.push_back(added_token(id++, content));
    }

    Json split = {{"type", "Split"},
                  {"pattern", {{"Regex", std::string(k_nemochonk_pattern)}}},
                  {"behavior", "Isolated"},
                  {"invert", false}};
    Json bytes = {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}};
    Json root;
    root["normalizer"] = nullptr;
    root["pre_tokenizer"]["type"] = "Sequence";
    root["pre_tokenizer"]["pretokenizers"] = Json::array({split, bytes});
    root["decoder"]["type"] = "ByteLevel";
    root["added_tokens"] = std::move(added);
    root["model"]["type"] = "BPE";
    root["model"]["ignore_merges"] = false;
    root["model"]["byte_fallback"] = false;
    root["model"]["dropout"] = nullptr;
    root["model"]["continuing_subword_prefix"] = nullptr;
    root["model"]["end_of_word_suffix"] = nullptr;
    root["model"]["vocab"] = std::move(vocab);
    for (const Json& token : root["added_tokens"]) {
        root["model"]["vocab"][token.at("content").get<std::string>()] = token.at("id").get<int>();
    }
    root["model"]["merges"] = Json::array();
    return root;
}

void write_sidecar(const std::filesystem::path& root) {
    const auto dir = root / "tokenizer";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "tokenizer.json") << make_tokenizer_json().dump();
    std::ofstream(dir / "chat_template.jinja")
        << "{{ bos_token }}{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}{{ eos_token }}";
}

void test_sidecar_and_chat() {
    test::TempDir tmp("seppia_nemochonk_text");
    write_sidecar(tmp.path());
    const auto pack = tmp.child("tiny.strata");
    std::ofstream(pack, std::ios::binary).put('\0');

    const Tokenizer from_pack = Tokenizer::load(pack);
    const Tokenizer from_dir = Tokenizer::load(tmp.path());
    SEPPIA_TEST_EQ(from_pack.vocab_size(), std::size_t{263});
    SEPPIA_TEST_EQ(from_dir.vocab_size(), from_pack.vocab_size());
    SEPPIA_TEST_CHECK(from_pack.split_rule() == Tokenizer::SplitRule::nemochonk);
    SEPPIA_TEST_EQ(from_pack.bos_token_id().value(), 256);
    SEPPIA_TEST_EQ(from_pack.eos_token_id().value(), 257);
    SEPPIA_TEST_EQ(from_pack.token_id(models::nemochonk::k_inst_open).value(), 258);
    SEPPIA_TEST_EQ(from_pack.token_id(models::nemochonk::k_think_close).value(), 261);

    const ChatFormat fmt = ChatFormat::load(pack, models::nemochonk::chat_dialect());
    SEPPIA_TEST_EQ(fmt.dialect().name, std::string_view("nemochonk"));
    const nlohmann::ordered_json messages = {{{"role", "user"}, {"content", "Hello"}}};
    ChatOptions options;
    options.enable_thinking = true;
    const RenderedPrompt rendered = fmt.render(messages, nullptr, options);
    SEPPIA_TEST_EQ(rendered.text, std::string("<s>[INST]Hello[/INST]</s>"));

    std::vector<int32_t> ids;
    const auto add_special = [&](std::string_view token) { ids.push_back(*fmt.tokenizer().token_id(token)); };
    const auto add_text = [&](std::string_view text) {
        const auto encoded = fmt.tokenizer().encode(text, false);
        ids.insert(ids.end(), encoded.begin(), encoded.end());
    };
    add_special(models::nemochonk::k_inst_open);
    add_text("Hello");
    add_special(models::nemochonk::k_think_open);
    add_text("reason");
    add_special(models::nemochonk::k_think_close);
    add_text("world");
    add_special(models::nemochonk::k_inst_close);
    add_special(models::nemochonk::k_eos_token);
    const Completion completion = fmt.parse(std::span<const int32_t>(ids));
    SEPPIA_TEST_EQ(completion.content, std::string("Helloworld"));
    SEPPIA_TEST_EQ(completion.reasoning_content, std::string("reason"));
    SEPPIA_TEST_EQ(completion.finish_reason.value(), std::string("stop"));
}

void expect_ids(const Tokenizer& tokenizer, std::string_view text, std::initializer_list<int32_t> expected) {
    const std::vector<int32_t> want(expected);
    SEPPIA_TEST_CHECK(tokenizer.encode(text, false) == want);
}

void test_requested_sidecar(const char* path) {
    const Tokenizer tokenizer = Tokenizer::load(path);
    SEPPIA_TEST_EQ(tokenizer.vocab_size(), std::size_t{262144});
    SEPPIA_TEST_CHECK(tokenizer.split_rule() == Tokenizer::SplitRule::nemochonk);
    SEPPIA_TEST_EQ(tokenizer.bos_token_id().value(), 1);
    SEPPIA_TEST_EQ(tokenizer.eos_token_id().value(), 2);
    expect_ids(tokenizer, "1234", {1049, 16557});
    expect_ids(tokenizer, "12345", {1690, 20500});
    expect_ids(tokenizer, "123456", {9768, 17635});
    expect_ids(tokenizer, "1234567", {1049, 16557, 28299});
    expect_ids(tokenizer, "Hello world", {21424, 7451});
    expect_ids(tokenizer, "I'm", {1073, 6466});
    expect_ids(tokenizer, "abc123xyz", {36296, 9768, 64926});
    const ChatFormat fmt = ChatFormat::load(path, models::nemochonk::chat_dialect());
    SEPPIA_TEST_EQ(fmt.dialect().name, std::string_view("nemochonk"));
    const nlohmann::ordered_json messages = {{{"role", "user"}, {"content", "Hello"}}};
    ChatOptions options;
    options.enable_thinking = true;
    const RenderedPrompt rendered = fmt.render(messages, nullptr, options);
    SEPPIA_TEST_CHECK(rendered.text.starts_with("<s>"));
    SEPPIA_TEST_CHECK(rendered.text.find("[INST]Hello[/INST]") != std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
    return seppia::test::run("text_nemochonk", [&] {
        test_sidecar_and_chat();
        if (argc > 1) test_requested_sidecar(argv[1]);
    });
}
