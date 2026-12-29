#include "layer_split.hpp"
#include "tqllm/options.hpp"

#include "env_flags.hpp"
#include "flags_gen.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include "platform/os_file.hpp"

namespace tqllm {
namespace {
std::string codec(const std::string & t) {  // llama.cpp cache type names accepted as well
    if (t == "q8_0") return "q8";
    if (t == "q4_0") return "q4";
    if (t == "tq3_0") return "tq3";
    if (t == "f16") return "bf16";
    return t;
}
}  // namespace

std::string EngineOptions::kv_format() const {
    if (!kv.empty()) return kv == "q8" ? "q8/q8" : kv;  // q8: the rotated int8 codec on K and V (QSA rows, tree verify)
    if (cache_k.empty() && cache_v.empty()) return "bf16";
    const std::string k = cache_k.empty() ? "tq3" : codec(cache_k);
    const std::string v = cache_v.empty() ? k : codec(cache_v);
    return k == "bf16" && v == "bf16" ? "bf16" : k + "/" + v;
}

std::vector<std::string> exact_conflicts(const EngineOptions & o, bool flashnext, bool no_exact_path,
                                         const char * (*env)(const char *), int, bool native_qsa) {
    std::vector<std::string> out;
    if (!o.exact) return out;
    if (o.prefill_int8 == 1) out.push_back("--prefill-int8 on: int8 prefill GEMMs (KLD 0.003-0.007 vs FP16 prefill)");
    if (o.dense_quant != "off") out.push_back("--dense-quant " + o.dense_quant + ": load-time dense weight quantization");
    if (o.gdn_state_f16) out.push_back("--gdn-state f16: FP16 Gated DeltaNet state (KLD +0.0006 vs FP32)");
    if (o.prefill_fp8 == 1) out.push_back("--prefill-fp8 on: FP8 prefill GEMMs (KLD 0.003-0.005 vs FP16 prefill)");
    if (const std::string kv = o.kv_format(); kv != "bf16") out.push_back("KV " + kv + " (-ctk / -ctv / --kv): a lossy KV cache");
    if (o.kv_compact > 0) out.push_back("--kv-compact " + std::to_string(o.kv_compact) + ": lossy KV compaction");
    if (o.qsa_from > 0 && !native_qsa) out.push_back("--qsa-from " + std::to_string(o.qsa_from) + ": sparse QSA attention");
    if (o.turn_fast) out.push_back("--turn-chunks fast: resumed turns can differ in their last bits from cold reads");
    if (o.draft_history == 1) out.push_back("--draft-history on: drafts copied from earlier requests can vary the output across runs");
    if (flashnext) {
        // the engine's own parsing: an invalid or negative value leaves the approximation off; only MXFP8 also takes on / true / yes
        for (const char * v : {"TQFN_PREFILL_INT8", "TQFN_PREFILL_MXFP8", "TQFN_DENSE_INT8", "TQFN_CPU_MISS"}) {
            const char * raw = env(v);
            if (parse_env_int(raw, 0) > 0 || (std::strcmp(v, "TQFN_PREFILL_MXFP8") == 0 && parse_env_bool(raw, false)))
                out.push_back(std::string(v) + " set: an approximation");
        }
        if (const char * s = env("TQFN_KV"); s && *s && std::strcmp(s, "bf16") != 0 && std::strcmp(s, "f16") != 0)
            out.push_back(std::string("TQFN_KV=") + s + ": a lossy KV cache");
    }
    if (no_exact_path) out.push_back("this engine has no exact path yet: it runs its approximate path");
    for (const auto & p : o.inexact_patches) out.push_back("--plugin patch " + p + ": not byte-identical to the built-in kernel");
    return out;
}
bool tail_prefill_reuse(const EngineOptions & o) { return !o.exact || o.prompt_cache; }
void warn_exact_conflicts(const std::vector<std::string> & conflicts, std::ostream & err) {
    for (const auto & c : conflicts) err << "tqserve: WARN --exact on with " << c << " (the asked option wins)\n";
}
std::string exact_strict_error(const std::string & target, const std::vector<std::string> & conflicts) {
    if (conflicts.empty()) return {};
    std::string msg = "--exact strict refused to load " + target + ":";
    for (const auto & c : conflicts) msg += "\n  - " + c;
    msg += "\nRemove the conflicting options or use --exact on (warn) / --exact off.";
    return msg;
}

bool parse_engine_option(int argc, char ** argv, int & i, EngineOptions & o) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        return argv[++i];
    };
    auto count = [&](int lo) {
        const int n = std::stoi(value());
        if (n < lo) throw std::invalid_argument(a + " must be >= " + std::to_string(lo));
        return n;
    };
    if (a == "-ctk" || a == "--cache-type-k") o.cache_k = value();
    else if (a == "-ctv" || a == "--cache-type-v") o.cache_v = value();
    else if (a == "--kv") o.kv = value();
    else if (a == "--exact") {
        const std::string v = value();
        if (v != "on" && v != "off" && v != "strict") throw std::invalid_argument("--exact must be on, off, or strict");
        o.exact = (v != "off");
        o.exact_strict = (v == "strict");
    }
    else if (a == "--dense-bits") {
        const std::string v = value();
        if (v != "8" && v != "6" && v != "4") throw std::invalid_argument("--dense-bits must be 8, 6, or 4");
        o.dense_bits = std::stoi(v);
    }
    else if (a == "--dense-quant") {
        const std::string v = value();
        if (v != "off" && v != "q8_0" && v != "fp8" && v != "nvfp4" && v != "auto")
            throw std::invalid_argument("--dense-quant must be off, q8_0, fp8, nvfp4, or auto");
        o.dense_quant = v;
    }
    else if (a == "--expert-kernels") {
        const std::string v = value();
        if (v != "auto" && v != "tensor" && v != "warp") throw std::invalid_argument("--expert-kernels must be auto, tensor or warp");
        o.expert_kernels = v == "auto" ? -1 : v == "tensor" ? 1 : 0;
    }
    else if (a == "--qsa-from") {
        const std::string v = value();
        o.qsa_from = v == "off" ? 0 : std::stoi(v);
        if (o.qsa_from != 0 && o.qsa_from < 4096) throw std::invalid_argument("--qsa-from must be off or >= 4096");
    }
    else if (a == "--kv-store") o.kv_store = value();
    else if (a == "--kv-unified" || a == "-kvu") o.kv_unified = true;
    else if (a == "--kv-host") o.kv_host = count(0);
    else if (a == "--kv-compact") o.kv_compact = count(0);
    else if (a == "--kv-stage") {
        const std::string v = value();
        if (v != "on" && v != "off") throw std::invalid_argument("--kv-stage must be on or off");
        o.kv_stage = v == "on";
    }
    else if (a == "--kv-compact-at") {
        const std::string v = value();
        if (v != "idle" && v != "turn") throw std::invalid_argument("--kv-compact-at must be idle or turn");
        o.kv_compact_turn = v == "turn";
    }
    else if (a == "--prefill-chunk") o.prefill_chunk = count(256);
    else if (a == "--prefill-sub") o.prefill_sub = count(16);
    else if (a == "--prefill-stage") o.prefill_stage = count(1);
    else if (a == "--prefill-reserve-mb") o.prefill_reserve_mb = count(0);
    else if (a == "--prefill-arena-mb") o.prefill_arena_mb = count(0);
    else if (a == "--dense-cache-mb") o.dense_cache_mb = count(0);
    else if (a == "--prefill-borrow") {
        const std::string v = value();
        if (v != "all" && v != "auto" && (v.empty() || v.find_first_not_of("0123456789") != std::string::npos))
            throw std::invalid_argument("--prefill-borrow must be all, auto or a bank count");
        o.prefill_borrow = v;
    }
    else if (a == "--embed-host" || a == "--head-host") {  // memory placement the fit otherwise picks only when short
        const std::string v = value();
        if (v != "on" && v != "off") throw std::invalid_argument(a + " must be on or off");
        if (a == "--embed-host") {
            o.embed_host = (v == "on");
            o.embed_host_set = true;
        } else {
            o.head_host = (v == "on");
        }
    }
    else if (a == "--gdn-state") {
        const std::string v = value();
        if (v != "f32" && v != "f16") throw std::invalid_argument("--gdn-state must be f32 or f16");
        o.gdn_state_f16 = v == "f16";
    }
    else if (a == "--prefill-int8") {
        const std::string v = value();
        if (v != "on" && v != "off") throw std::invalid_argument("--prefill-int8 must be on or off");
        o.prefill_int8 = v == "on" ? 1 : 0;
    }
    else if (a == "--prefill-fp8") {
        const std::string v = value();
        if (v != "on" && v != "off") throw std::invalid_argument("--prefill-fp8 must be on or off");
        o.prefill_fp8 = v == "on" ? 1 : 0;
    }
    else if (a == "--nemochonk-chunk") o.nemo_chunk = count(0);
    else if (a == "--nemochonk-super-max") o.nemo_super_max = count(0);
    else if (a == "--prompt-cache") {
        const std::string v = value();
        if (v != "on" && v != "off") throw std::invalid_argument("--prompt-cache must be on or off");
        o.prompt_cache = v == "on"; o.prompt_cache_set = true;
    }
    else if (a == "--draft-history") {
        const std::string v = value();
        if (v != "on" && v != "off") throw std::invalid_argument("--draft-history must be on or off");
        o.draft_history = v == "on";
    }
    else if (a == "--turn-chunks") {
        const std::string v = value();
        if (v != "exact" && v != "fast") throw std::invalid_argument("--turn-chunks must be exact or fast");
        o.turn_fast = v == "fast";
    }
    else if (a == "--prompt-park") o.prompt_park = std::stoi(value());
    else if (a == "--rope-scaling") o.rope.type = value();
    else if (a == "--rope-scale") o.rope.factor = std::stof(value());
    else if (a == "--yarn-orig-ctx") o.rope.orig_ctx = std::stol(value());
    else if (a == "--yarn-ext-factor") o.rope.ext_factor = std::stof(value());
    else if (a == "--yarn-attn-factor") o.rope.attn_factor = std::stof(value());
    else if (a == "--yarn-beta-fast") o.rope.beta_fast = std::stof(value());
    else if (a == "--yarn-beta-slow") o.rope.beta_slow = std::stof(value());
    else if (a == "-md" || a == "--model-draft") o.draft_model = value();
    else if (a == "--tp-rank") { o.tp_rank = count(0); if (o.tp_world < 2) o.tp_world = 2; o.tp_explicit = true; }  // two ranks unless --tp-world says more
    else if (a == "--tp-world") { o.tp_world = count(2); o.tp_explicit = true; }
    else if (a == "--tp-peer") { o.tp_peer = value(); o.tp_explicit = true; }
    else if (a == "--split") {
        const std::string v = value();
        if (v == "layer") o.split_layers = true;
        else if (v == "tp") o.split_tp = true;
        else if (v == "experts") o.split_experts = true;
        else throw std::invalid_argument("--split: layer, tp, or experts");
    }
    else if (a == "--split-at") o.split_at = parse_split_at(value());
    else if (a == "--tp-port") { o.tp_port = std::stoi(value()); o.tp_explicit = true; }
    else if (a == "--plugin") o.plugins.push_back(value());
    else if (a == "--hot-map") o.hot_map = value();
    else if (a == "--ablate") {
        o.ablate = value();
        if (o.ablate.empty()) throw std::invalid_argument("--ablate needs a TQAB file");
    }
    else if (a == "--draft-vocab") o.draft_vocab = value();
    else if (a == "--lora") o.lora.push_back(value()), o.lora_scaled.push_back(std::nanf(""));
    else if (a == "--lora-scaled") {
        const std::string f = value();
        o.lora.push_back(f), o.lora_scaled.push_back(std::stof(value()));
    }
    else if (a == "--lora-scale") o.lora_scale = std::stof(value());
    else if (a == "--lora-init-without-apply") o.lora_init_without_apply = true;
    else if (a == "--mtp") {
        o.native_mtp = true;
        if (o.no_mtp) throw std::invalid_argument("--mtp and --no-mtp are exclusive");
    }
    else if (a == "--no-mtp") {
        o.no_mtp = true;
        if (o.native_mtp) throw std::invalid_argument("--mtp and --no-mtp are exclusive");
    }
    else if (a == "--loop-adapter") {
        o.loop_adapter = value();
        if (o.loop_adapter.empty()) throw std::invalid_argument("--loop-adapter needs a file or directory");
    }
    else if (a == "--loop-passes") o.loop_passes = count(1);
    else if (a == "--loop-cd-omega") {
        o.loop_cd_omega = std::stof(value());
        if (o.loop_cd_omega < 0.f) throw std::invalid_argument("--loop-cd-omega must be >= 0");
    }
    else if (a == "--self-spec") o.self_spec = true;
    else if (a == "--self-draft-adapter") {
        o.self_draft_adapter = value();
        if (o.self_draft_adapter.empty()) throw std::invalid_argument("--self-draft-adapter needs a file or directory");
        o.self_spec = true;
    }
    else if (a == "--draft-window") o.draft_window = count(0);
    else if (a == "--draft-retrieve") o.draft_retrieve = count(0);
    else if (a == "--no-tree") o.tree = false;
    else if (a == "--lookup") o.lookup = count(0);
    else if (a == "--lookup-first") o.lookup_first = count(0);
    else if (a == "-ub" || a == "--ubatch-size") o.ubatch = count(1);
    else if (a == "--gemm-rows") o.gemm_rows = count(0);
    else if (a == "-ncmoe" || a == "--n-cpu-moe") o.n_cpu_moe = count(0);
    else if (a == "--moe-host-mb") { const std::string v = value(); o.moe_host_mb = v == "auto" ? -1 : std::stol(v); if (o.moe_host_mb < -1) throw std::invalid_argument("--moe-host-mb must be auto or >= 0"); }
    else if (a == "--moe-cache-mb") { const std::string v = value(); o.moe_cache_mb = v == "auto" ? -1 : std::stol(v); if (o.moe_cache_mb < -1) throw std::invalid_argument("--moe-cache-mb must be auto or >= 0"); }
    else if (a == "--moe-profile") o.moe_profile = value();
    else if (a == "-fit" || a == "--fit") {
        const std::string v = value();
        if (v != "on" && v != "off") throw std::invalid_argument("--fit must be on or off");
        o.fit = v == "on";
    } else if (a == "-fitt" || a == "--fit-target") o.fit_target_mb = count(0);
    else if (a == "--vram-budget") o.vram_budget_mb = count(256);
    else if (a == "-fitc" || a == "--fit-ctx") o.fit_min_ctx = uint32_t(count(256));
    else if (a == "-fitl" || a == "--fit-lossy") {
        const std::string v = value();
        if (v != "on" && v != "off") throw std::invalid_argument("--fit-lossy must be on or off");
        o.fit_lossy = v == "on";
        o.reduced_context_consented = o.fit_lossy;
    }
    else if (a == "--allow-reduced-context") {
        o.reduced_context_consented = true;
    }
    else if (a == "--slot-reserve") o.slot_reserve_mb = count(0);
    else if (a == "--graph-cache") o.graph_cache = count(1);
    else if (a == "--graph-keep-mb") o.graph_keep_mb = count(0);
    else return false;
    return true;
}

const char * engine_options_usage() {
    return "  engine: [--exact on|off|strict (on: reference precision, warn on conflicts; strict: refuse conflicts and lossy fit steps)] [--dense-bits 8|6|4 (--exact off: dense weights; 4 = faster, larger KLD)] [--dense-quant off|q8_0|fp8|nvfp4|auto (opt-in load-time dense BF16/F16 quantization)] [-ctk K] [-ctv V] (KV codecs; llama.cpp names q8_0 / q4_0 / tq3_0 too) | [--kv FORMAT] (--list-kv) [--kv-store flat] [--kv-unified] [--kv-host N [--kv-stage on|off] [--kv-compact R [--kv-compact-at idle|turn]]] [--embed-host on|off] [--head-host on|off] [--prompt-cache on|off (Flash-Next: on where memory fits)] [--draft-history on|off (Flash-Next: drafts copy earlier requests' text; on = faster repeats, default off with --exact on)] [--turn-chunks exact|fast (Flash-Next chat prompts: fast = plain chunks, a resumed turn may differ in its last bits)] [--prefill-fp8 on|off] [--prefill-int8 on|off]\n [--gdn-state f32|f16]"
           "          [--qsa-from N|off (QSA models: sparse attention past N keys; Qwen4: past 2048 keys unless given; Qwen3.8 27B: Metal the file's, else 49152, CUDA off unless given)]\n"
           "          [--plugin PATH (repeatable: weight-format plugin, CUDA builds)]\n"
           "          [--rope-scaling none|linear|yarn --rope-scale F [--yarn-orig-ctx N]] (context past training, llama.cpp names)\n"
           "          [--lora FILE | --lora-scaled FILE S (repeatable: runtime LoRA adapters, ids 0, 1, ...)] [--lora-scale S (1)] [--lora-init-without-apply] (a request's \"lora\": [{\"id\": 0, \"scale\": 1}] overrides)\n"
           "          [-md DRAFTER.gguf] [--draft-vocab FILE] [--draft-window N] [--draft-retrieve C] [--no-tree] [--lookup L [--lookup-first K]] [-ub N] [-ncmoe N (first N layers\' MoE experts in host memory)] [--moe-host-mb M|auto [--moe-profile FILE] (least-routed experts in host memory, default auto: only what does not fit) [--moe-cache-mb C|auto (VRAM cache of recently used host experts, default auto)]]\n"
           "          Flash-Next prefill: [--prefill-chunk N (16384)] [--prefill-sub N (2048)] [--prefill-stage N (192)] [--prefill-reserve-mb N (1000)]\n"
           "          [--prefill-arena-mb N (3800)] [--dense-cache-mb N (600)] [--prefill-borrow auto|all|N (auto)]\n"
           "          Flash-Next: [--ablate FILE (directional ablation from a TQAB file; docs/reference/options.md)]\n"
           "          NemoChonk: [--nemochonk-chunk N] [--nemochonk-super-max N]\n"
           "          Looped models: [--loop-adapter FILE [--loop-passes N] [--loop-cd-omega F]] [--self-spec [--self-draft-adapter FILE]]\n"
           "          [-fit on|off (on)] [-fitt MiB free after loading (768; 256 under WSL)] [--vram-budget MiB GPU memory per card the engines plan inside (the whole card)] [-fitc smallest context the fit may set (4096)] [--mtp (draft with the model's own MTP head; text-only, greedy or sampled, --np 1) (not with -md)] [--no-mtp (disable native MTP where it defaults on, e.g. NemoChonk)] [-fitl on|off (on: pick KV / context / prefill buffers to fit and announce them; off: refuse instead)] [--allow-reduced-context] [--gemm-rows N (prefill FP16 weight blocks of N rows; 0 whole matrices)]\n"
           "          [--slot-reserve MiB free per parallel slot (128)] [--graph-cache captured CUDA graphs kept (256)] [--graph-keep-mb MiB: a graph miss also evicts while less is free (384)]\n";
}

void check_env_flags(const char * tool) {
    int retired = 0;
    char ** environment = os::environment();
    for (char ** e = environment; e && *e; ++e) {
        if (std::strncmp(*e, "TQLLM_", 6) != 0) continue;
        const std::string name(*e, std::strcspn(*e, "="));
        const auto * f = flags::find(name.c_str());
        if (!f) {
            std::fprintf(stderr, "%s: warning: unknown variable %s (docs/FLAGS.md)\n", tool, name.c_str());
        } else if (f->kind == flags::Kind::Retired) {
            std::fprintf(stderr, "%s: %s was removed; %s\n", tool, name.c_str(), f->replaced_by);
            ++retired;
        }
    }
    if (retired) std::exit(2);
}
Drafters drafters(const EngineOptions & o) {
    if (o.native_mtp && o.no_mtp)
        throw std::runtime_error("--mtp and --no-mtp are exclusive");
    if (!o.draft_model.empty() && o.native_mtp)
        throw std::runtime_error("-md (DFlash2) and --mtp (MTP head) are exclusive: pick one drafter");
    return {!o.draft_model.empty(), o.native_mtp};
}
}  // namespace tqllm
