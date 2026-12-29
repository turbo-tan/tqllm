#include "hf_arch.hpp"
#include "hf_folder.hpp"
#include "fitq_file.hpp"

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

GgufFile hf_open(const std::string & path) {
    if (fitq::is_fitq_source(path)) {
        const fitq::File source(path);
        const HfFolder h(source.path().parent_path().string(), &source);
        GgufFile f;
        f.path = h.dir().string();
        fitq_map_qwen4_exp(source, h, f);
        return f;
    }
    const HfFolder h(path);
    const HfArch * a = hf_arch(h.architecture());
    if (!a) throw std::runtime_error("hf: no tensor map for architecture '" + h.architecture() + "' (" + path + ")");
    GgufFile f;
    f.path = path;
    f.kv["general.architecture"].str = a->arch;
    a->map(h, f);
    return f;
}

}  // namespace tqllm
