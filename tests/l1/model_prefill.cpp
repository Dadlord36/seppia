#include "l1_common.h"

#include "engine/cuda/validate.h"
#include "models/common/registry.h"
#include "text/chat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

// Chunk invariance is a numerics-stability property, not bit-exactness: prefill
// wgemm tiling depends on the chunk token count, so logits differ by FP
// reassociation noise across chunk sizes. Measured on a ~2300-token real-text
// prompt (validate --record/--compare-logits): IQ3_S chunk512-vs-2048 KL mean
// 0.0147 (max 0.053), Q6_K_XL 0.0177, top-1 agreement 9/9 stages. Thresholds
// below keep >=3x margin over those measurements and >=3x under the validate
// golden gate (KL 0.25).
constexpr double kMaxChunkKlMean = 0.05;
constexpr double kMinChunkTop1Rate = 0.99;
constexpr int kDecodeSteps = 16;

int32_t argmax_token(const std::vector<float>& logits) {
    return static_cast<int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
}

struct StageRun {
    std::vector<std::vector<float>> stages;
    std::vector<int32_t> greedy_tokens;
};

StageRun run_stages(const std::filesystem::path& model_path, const std::vector<int32_t>& prompt,
                    int chunk_tokens, const std::vector<int32_t>* teacher_tokens) {
    Options opt = make_base_options(model_path, 4096, true, false);
    opt.overrides.prefill_chunk_tokens = chunk_tokens;
    validate::LogitsSession session(opt);

    StageRun run;
    run.stages.push_back(session.prefill_logits(prompt));
    for (int s = 0; s < kDecodeSteps; ++s) {
        const int32_t tok = teacher_tokens != nullptr
                                ? (*teacher_tokens)[static_cast<std::size_t>(s)]
                                : argmax_token(run.stages.back());
        run.greedy_tokens.push_back(tok);
        run.stages.push_back(session.decode_logits(
            tok, static_cast<int>(prompt.size()) + s));
    }
    return run;
}

void sensitivity_self_check(int vocab) {
    std::vector<float> ref(static_cast<std::size_t>(vocab), -10.0f);
    std::vector<float> cand = ref;
    ref[42] = 10.0f;
    cand[42] = -10.0f;
    cand[43] = 10.0f;
    const validate::StageMetrics divergent = validate::compare_full_logits(ref, cand);
    SEPPIA_TEST_CHECK(divergent.kl > kMaxChunkKlMean);
    SEPPIA_TEST_CHECK(!divergent.top1);
    const validate::StageMetrics identical = validate::compare_full_logits(ref, ref);
    SEPPIA_TEST_CHECK(identical.kl == 0.0);
    SEPPIA_TEST_CHECK(identical.top1);
}

std::vector<int32_t> make_probe_prompt(const std::filesystem::path& model_path) {
    // Real text, not random token ids: on random-token prompts the argmax
    // margins are at FP-noise scale, so even teacher-forced top-1 agreement
    // across chunk sizes is a coin flip (measured 13/17 for IQ3_S) while KL
    // stays at reassociation-noise level. Ordinary prose keeps margins robust.
    static const char* kParagraphs =
        "The history of the steam engine stretches back into the first century, "
        "when Hero of Alexandria described a simple turbine driven by steam. "
        "Centuries later, engineers in Britain began building practical engines "
        "to pump water out of mines, and by the eighteenth century the designs "
        "of Newcomen and Watt had transformed industry. Factories no longer "
        "needed to sit beside fast rivers, because power could be generated "
        "wherever coal was cheap. Railways followed soon after, and the steam "
        "locomotive stitched distant cities into a single economic network. "
        "Each improvement raised efficiency a little further: higher boiler "
        "pressures, better valves, and compound cylinders that extracted more "
        "work from every shovelful of coal fed into the furnace.\n\n"
        "Photosynthesis is the process by which green plants convert sunlight, "
        "water, and carbon dioxide into sugars and oxygen. Chlorophyll in the "
        "leaves absorbs light most strongly in the blue and red parts of the "
        "spectrum, which is why plants appear green to our eyes. The oxygen "
        "released during photosynthesis comes from water molecules that are "
        "split apart in the first stage of the process. Over billions of years, "
        "photosynthetic organisms transformed the atmosphere of the Earth, "
        "making aerobic respiration possible and paving the way for complex "
        "life. Nearly all energy flowing through ecosystems today originates, "
        "directly or indirectly, from this single biochemical pathway.\n\n"
        "A healthy diet contains a variety of foods that together supply the "
        "energy and nutrients the body needs. Carbohydrates provide the primary "
        "fuel for most cells, while proteins supply the building blocks for "
        "tissue repair and enzyme production. Fats are essential for absorbing "
        "certain vitamins and for maintaining cell membranes. Micronutrients "
        "such as iron, calcium, and vitamin C are required in smaller amounts "
        "but are no less important; deficiencies can lead to anemia, weak "
        "bones, or a compromised immune system. Nutrition scientists generally "
        "recommend emphasizing whole grains, vegetables, fruits, legumes, and "
        "lean protein sources, while limiting highly processed foods that are "
        "rich in salt, sugar, and saturated fat.\n\n";
    std::string text;
    for (int i = 0; i < 2; ++i) text += kParagraphs;
    const text::ChatFormat fmt = models::load_chat_format(model_path);
    std::vector<int32_t> ids = fmt.tokenizer().encode(text, false);
    if (ids.size() > 2000) ids.resize(2000);
    return ids;
}

}  // namespace

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;

    return seppia::test::run("model_prefill", [&] {
        const std::vector<int32_t> prompt = make_probe_prompt(*model_path);
        SEPPIA_TEST_CHECK(prompt.size() > 512 && prompt.size() <= 2048);

        const StageRun ref_run = run_stages(*model_path, prompt, 2048, nullptr);
        sensitivity_self_check(static_cast<int>(ref_run.stages[0].size()));
        const StageRun cand_run =
            run_stages(*model_path, prompt, 512, &ref_run.greedy_tokens);

        SEPPIA_TEST_EQ(cand_run.stages.size(), ref_run.stages.size());
        double sum_kl = 0.0;
        double max_kl = 0.0;
        int top1 = 0;
        for (std::size_t i = 0; i < ref_run.stages.size(); ++i) {
            const validate::StageMetrics m =
                validate::compare_full_logits(ref_run.stages[i], cand_run.stages[i]);
            sum_kl += m.kl;
            max_kl = std::max(max_kl, m.kl);
            top1 += m.top1 ? 1 : 0;
        }
        const double mean_kl = sum_kl / static_cast<double>(ref_run.stages.size());
        const double top1_rate =
            static_cast<double>(top1) / static_cast<double>(ref_run.stages.size());
        std::printf("model_prefill chunk 512 vs 2048: %zu stages, KL mean %.3e max %.3e, "
                    "top1 %d/%zu (%.3f)\n",
                    ref_run.stages.size(), mean_kl, max_kl, top1, ref_run.stages.size(),
                    top1_rate);
        std::fflush(stdout);
        SEPPIA_TEST_CHECK(mean_kl < kMaxChunkKlMean);
        SEPPIA_TEST_CHECK(top1_rate >= kMinChunkTop1Rate);
        std::printf("PASS model_prefill: chunk 512 vs 2048 KL/top1 within thresholds\n");
    });
}
