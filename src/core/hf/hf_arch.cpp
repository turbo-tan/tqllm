#include "hf_arch.hpp"

namespace tqllm {

namespace {
constexpr HfArch kArches[] = {
    {"MiniMaxM3SparseForConditionalGeneration", "minimax-m3", hf_map_minimax_m3},
    {"DSparkMiniMaxDraftModel", "minimax-m3", hf_map_minimax_m3_dspark},
    {"DeepseekV41ForCausalLM", "deepseek41", hf_map_ds41},
    {"Qwen4ExpForConditionalGeneration", "qwen4exp", hf_map_qwen4_exp},
    {"Qwen4MoeForConditionalGeneration", "qwen4exp", hf_map_qwen4_exp},
    {"Qwen3_5ForConditionalGeneration", "qwen35", hf_map_qwen35},
    {"Inkling2LoopForConditionalGeneration", "inkling2-loop", hf_map_inkling2_loop},
    {"NanbeigeForCausalLM", "nanbeige", hf_map_nanbeige},
    {"NemoChonkMistral", "nemochonk", hf_map_nemochonk},
    {"MistralLarge5ForCausalLM", "nemochonk", hf_map_nemochonk},
    {"MuseGlimmerForConditionalGeneration", "muse-glimmer", hf_map_muse_glimmer},
    {"DFlash2DraftModel", "dflash", hf_map_dflash2},
};
}  // namespace

const HfArch * hf_arch(const std::string & hf_name) {
    for (const HfArch & a : kArches)
        if (hf_name == a.hf) return &a;
    return nullptr;
}

}  // namespace tqllm
