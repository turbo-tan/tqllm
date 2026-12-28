// The engines a CUDA build serves, in match order (first match wins). Flash-Next (.tqfn) registers itself from
// src/models/qwen/qwen4exp/tqserve_flashnext.cpp, which only tqserve links. A build for fewer models (-DTQLLM_MODELS=...)
// still recognises the others by architecture and says why they cannot load.
#include "device_free_cuda.hpp"
#include "builtin_models.hpp"
#include "device_caps.hpp"
#include "gemma4_engine.hpp"
#include "hf_folder.hpp"
#include "split_launch.hpp"

#include <initializer_list>

namespace tqllm {
namespace {
// a GGUF file or a Hugging Face checkpoint folder (src/core/hf) is dispatched by its architecture
bool gguf_like(const std::filesystem::path & p) { return p.extension() == ".gguf" || hf_folder(p.string()); }

// models this build does not contain (-DTQLLM_MODELS): the option's name for each, and its architectures
struct LeftOut {
    std::string name;
    std::vector<std::string> archs;
};
std::vector<LeftOut> & left_out_models() {
    static std::vector<LeftOut> v;
    return v;
}
[[maybe_unused]] void left_out(const char * name, std::initializer_list<const char *> archs) {
    left_out_models().push_back({name, {archs.begin(), archs.end()}});
}
const LeftOut * find_left_out(const std::filesystem::path & p) {
    if (left_out_models().empty()) return nullptr;
    const std::string arch = p.extension() == ".gguf" ? gguf_architecture(p.string()) : hf_folder_arch(p.string());
    for (const auto & m : left_out_models())
        for (const auto & a : m.archs)
            if (a == arch) return &m;
    return nullptr;
}
void register_left_out() {
    register_engine({"left-out", [](const std::filesystem::path & p) { return find_left_out(p) != nullptr; },
                     [](const std::string & m, const std::string &, uint32_t, int, const EngineOptions &) -> std::unique_ptr<Engine> {
                         const std::string name = find_left_out(m)->name;
                         const bool moe = name == "flashnext" || name == "glm";
                         throw std::runtime_error("this build leaves out " + name + ": configure with -DTQLLM_MODELS=" + name + " or all" +
                                                  (moe ? " (and -DTQLLM_MOE_ENGINES=ON)" : ""));
                     },
                     false});
}
}  // namespace

void register_builtin_engines() {
    on_vram_ceiling() = &detail::VramStart::before_first_allocation;
#if TQLLM_MODEL_NEMOCHONK
    register_nemochonk();
#else
    left_out("nemochonk", {"nemochonk"});
#endif
#if TQLLM_MODEL_DS41
    register_ds41();
#else
    left_out("ds41", {"deepseek41"});
#endif
#if TQLLM_MODEL_INKLING2
    register_engine({"inkling2", [](const std::filesystem::path & p) {  // the checkpoint folder, or llama.cpp's inkling2_loop GGUF
                         return hf_folder_arch(p.string()) == "inkling2-loop" || (p.extension() == ".gguf" && gguf_architecture(p.string()) == "inkling2_loop");
                     },
                     [](const std::string & m, const std::string &, uint32_t c, int slots, const EngineOptions & o) {
                         tqllm::require_mma("Inkling-2-Mini (CUDA engine)");
                         return make_inkling2_engine(m, c, o.native_mtp, o.exact, o.draft_model, o.expert_kernels, slots, o.turn_fast,
                                                     o.self_spec, o.self_draft_adapter);  // --mtp: the DSpark head in mtp.safetensors; -md: a DFlash2 folder
                     },
                     true});  // exact: spec == plain, verify blocks == single steps
#else
    left_out("inkling2", {"inkling2-loop", "inkling2_loop"});
#endif
#if TQLLM_MODEL_NANBEIGE
    register_engine({"nanbeige", [](const std::filesystem::path & p) { return hf_folder_arch(p.string()) == "nanbeige"; },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions &) {
                         one_slot(slots, "Nanbeige4");
                         return make_nanbeige_engine(m, t, c);
                     },
                     false});  // exact: the gate against the CPU reference is pending
#else
    left_out("nanbeige", {"nanbeige"});
#endif
#if TQLLM_MODEL_MUSE
    register_engine({"muse", [](const std::filesystem::path & p) {
                         return (p.extension() == ".gguf" && is_muse_gguf(p.string())) ||
                                hf_folder_arch(p.string()) == "muse-glimmer";
                     },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         if (slots < 1)
                             throw std::invalid_argument("Muse: --np must be >= 1");
                         if (o.split_layers && o.split_tp)
                             throw std::invalid_argument("Muse: --split layer and --split tp are mutually exclusive");
                         if (slots > 1 && o.split_tp)
                             throw std::invalid_argument("Muse: --split tp currently supports --np 1");
                         if (o.split_experts || (o.tp_world > 1 && !o.split_layers && !o.split_tp))
                             throw std::invalid_argument("Muse uses --split tp or --split layer for multiple GPUs");
                         if (o.tp_explicit && (o.split_layers || o.split_tp))
                             throw std::invalid_argument("Muse --split tp/layer runs in-process across local GPUs (omit --tp-rank/--tp-world)");
                         const std::string kv_fmt =
                             (!o.kv.empty() || !o.cache_k.empty() || !o.cache_v.empty()) ? o.kv_format() : std::string{};
                         const int embed_host = o.embed_host ? 1 : (o.embed_host_set ? 0 : (o.fit ? -1 : 0));
                         // On by default for one conversation on one card; a resumed prompt can round differently, so not with strict.
                         const bool keep_chat = slots == 1 && !o.split_layers && !o.split_tp && !o.exact_strict;
                         return make_muse_engine(m, t, c, o.draft_model, kv_fmt, o.split_layers, o.split_at, o.split_tp, slots, embed_host,
                                                 {std::max(0, o.qsa_from), o.tree, o.prompt_cache_or(keep_chat), o.image_bytes, o.exact, o.exact_strict,
                                                  o.prefill_int8, o.prefill_fp8});
                     },
                     true});  // exact: --exact on/strict disables auto INT8/MXFP8/dyn-A4/f16-acc prefill GEMMs and warns/refuses auto Q4 KV
#else
    left_out("muse", {"muse-glimmer", "muse-spark"});
#endif
#if TQLLM_MODEL_GLM
    register_engine({"minimax", [](const std::filesystem::path & p) { return gguf_like(p) && is_minimax_gguf(p.string()); },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         tqllm::require_mma("MiniMax-M3.1-Flash (CUDA engine)");
                         one_slot(slots, "MiniMax-M3.1-Flash");
                         TpConfig tp;
                         tp.rank = o.tp_rank; tp.world = o.tp_world; tp.peer = o.tp_peer; tp.port = o.tp_port;
                         if (tp.world > 1 && tp.rank != 0) throw std::invalid_argument("tqserve is rank 0; rank 1 runs glm-gpu --tp-rank 1");
                         return make_minimax_engine(m, c, o.draft_model, t, tp, o.hot_map, o.draft_vocab);  // -md: the DSpark draft GGUF
                     },
                     false});
    register_engine({"glm5next", [](const std::filesystem::path & p) { return gguf_like(p) && is_glm5next_gguf(p.string()); },
                     [](const std::string & m, const std::string &, uint32_t c, int slots, const EngineOptions & o) {
                         TpConfig tp;
                         tp.rank = o.tp_rank; tp.world = o.tp_world; tp.peer = o.tp_peer; tp.port = o.tp_port;
                         if (tp.world > 1 && tp.rank != 0) throw std::invalid_argument("tqserve is rank 0; rank 1 runs glm-gpu --tp-rank 1");
                         return make_glm5next_engine(m, c, o.draft_model, slots, tp);  // -md: a DFlash2 GGUF; --np: batched slots
                     },
                     false});
#else
    left_out("glm", {"minimax-m3", "glm5-next", "glm5next"});
#endif
#if TQLLM_MODEL_NEMOTRON
    register_engine({"nemotron-h", [](const std::filesystem::path & p) {
                         return p.extension() == ".gguf" && is_nemotron_h_gguf(p.string());
                     },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         return make_nemotron_h_engine(m, t, c, slots, o);
                     },
                     false});
#else
    left_out("nemotron", {"nemotron_h", "nemotron_h_moe"});
#endif
#if TQLLM_MODEL_GEMMA4
    register_engine({"gemma4", [](const std::filesystem::path & p) {
                         return p.extension() == ".gguf" && is_gemma4_gguf(p.string());
                     },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         return make_gemma4_engine(m, t, c, slots, o);
                     },
                     true});
#else
    left_out("gemma4", {"gemma4"});
#endif
#if !TQLLM_MODEL_FLASHNEXT
    left_out("flashnext", {"qwen4exp"});
#endif
    register_left_out();
    register_qwen35();  // last: its entries take any other GGUF file or folder
}
}  // namespace tqllm
