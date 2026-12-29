#pragma once
// Engine options, fixed when a Model is built. Every tool parses them with parse_engine_option (llama.cpp names
// where llama.cpp has the option); tqserve's memory fit fills the placement fields itself.
#include <cstdint>
#include <cstdlib>
#include <iosfwd>
#include <string>
#include <vector>

#include "tqllm/rope_scaling.hpp"

namespace tqllm {
// --exact on (default): every step at the reference precision (FP16 / BF16 activations and KV, no int8 / FP8 GEMMs, no
// CPU-served experts) unless memory forces a smaller KV, which is logged. --exact strict refuses to load whenever an
// engine has no exact path, an approximation is requested, or memory fit would force a lossy change. With the prompt
// cache (Flash-Next default where memory fits) a long prompt's prefill is split at its reuse point, first read
// included. --exact off lets each engine take its measured approximations (docs/reference/options.md, "Exact and speed")
struct EngineOptions {
    std::string cache_k, cache_v;  // -ctk / -ctv KV codecs (tq3, q8, q4, tcq3 / tq3, tq2s, tcq2, q8, q4); only one set:
                                   // V = K, or K = tq3. --kv FORMAT names a whole-cache format (tqserve --list-kv)
    std::string kv;
    bool exact = true;         // --exact on|off|strict (true for on and strict)
    bool exact_strict = false; // --exact strict: refuse approximations, inexact engines, and lossy fit steps at load
    int dense_bits = 8;  // --dense-bits 8|4: with --exact off, the bits of the dense projections and LM head where an engine
                         // quantizes them (Inkling-2-Mini on Metal); 4 trades quality (KLD gate) for decode speed
    std::string dense_quant = "off";  // --dense-quant off|q8_0|fp8|auto: opt-in load-time quantization of BF16/F16 dense projections & LM head
    int expert_kernels = -1;  // --expert-kernels auto|tensor|warp: the routed-expert kernel family (Inkling-2-Mini CUDA). The two
                              // round differently, so the family changes the greedy text; auto (-1) picks it by a fixed rule
                              // (device, residency), never by timing, so a launch gives the same text on every start
    int qsa_from = -1;  // --qsa-from N|off: QSA sparse attention for rows past N keys when the model file carries QSA indexers
                        // (-1: Metal the file's qsa.sparse_from, else 49152; CUDA dense, QSA is opt-in there; 0 / off: always dense). The value changes the text.
    std::string kv_store = "flat";  // --kv-store POLICY: where KV rows live (src/kv/kv_store.hpp; flat, paged, tiered)
    RopeScaling rope;   // --rope-scaling none|linear|yarn --rope-scale F --yarn-orig-ctx N ... (llama.cpp names)
    int kv_compact = 0;    // --kv-compact R: TqCache compaction (opt-in): while the server is idle, old evicted 8K blocks become
                           // stand-ins R times smaller that the GPU reads directly (approximate; staged + tq3 KV only)
    bool kv_compact_turn = false;  // --kv-compact-at idle|turn: turn compacts after each request's prefill, fitted on its
                                   // queries (the question), at the cost of that time before the first token
    bool kv_compact_idle = true;  // set by the server, no flag: false with --peer, where conversation states move between
                                  // boxes and a restored one must not meet another conversation's stand-ins
    int prefill_int8 = -1;  // --prefill-int8 on|off: prefill GEMMs in int8 (per-row x per-token scales) default on RTX 30 / 40 / 50, opt-in elsewhere (sm_80+)
    int prefill_fp8 = -1;  // --prefill-fp8 on|off: prefill GEMMs in FP8 (E4M3, per-row x per-token scales); default on GB10 (validated), opt-in on other sm_89+ GPUs
    int nemo_chunk = 0;      // --nemochonk-chunk N: NemoChonk prefill chunk rows (0: default 512 if hidden > 4096 else 1024; 32..8192)
    int nemo_super_max = 0;  // --nemochonk-super-max N: NemoChonk super-window token cap (0: default 32768; 64..131072)
    bool prompt_cache = false;  // --prompt-cache on|off: each slot keeps its conversation's cache and prefills only the
                                // part of a new prompt past the shared prefix (on with --kv-compact)
    bool prompt_cache_set = false;  // --prompt-cache given: without it an engine may choose by memory fit (Flash-Next on unified
                                    // memory with --exact off, decode_rules.hpp prompt_cache_by_fit)
    bool prompt_cache_or(bool by_default) const { return prompt_cache_set ? prompt_cache : by_default; }
    int draft_history = -1;  // --draft-history on|off: drafts may copy text from earlier requests (a repeated or similar
                             // prompt decodes about 2x faster); -1: on with --exact off, off with --exact on, where the
                             // same request then always gives the same text whatever ran before it
    bool turn_fast = false;  // --turn-chunks fast: chat prompts prefill in plain chunks (cut only at the kept message start),
                             // not restarted at every message start: as fast as one message, but a resumed turn can differ in its
                             // last bits from a cold read of the same prompt (exact, the default: the same bits)
    int prompt_park = -1;       // --prompt-park N: kept conversation states parked outside the slots (host memory), so a
                                // follow-up resumes after its slot served others; -1: from memory, 0: off
    bool kv_stage = true;  // --kv-stage on|off: with --kv-host, old positions move to host and are staged back per layer at
                           // link speed (one slot, compressed KV); off: the newest positions stay in host memory
    long kv_host = -1;  // --kv-host N: last N positions of each sequence's KV in host memory (read over PCIe); -1: the fit
                        // decides (0 when the context fits, else the fewest that do)
    std::string draft_model;   // -md / --model-draft: DFlash2 drafter GGUF (the MTP head is then not loaded)
    bool draft_keep_mtp = false;  // --drafter auto: load the MTP head beside the DFlash2 drafter; greedy requests draft
                                  // with DFlash2, sampled ones with MTP (3090 16-prompt suite 12-16: 313 vs 242 tok/s)
    int tp_rank = 0, tp_world = 1, tp_port = 29600;  // --tp-rank R [--tp-world N (2)] --tp-peer IP [--tp-port P]: one process per GPU
    bool tp_explicit = false;  // true when any --tp-* flag was explicitly passed
    std::string tp_peer;       // rank 0's address on the linked network (rank 1 runs `glm-gpu MODEL --tokens 1 --tp-rank 1 ...`)
    bool split_layers = false; // --split layer (with --tp-rank): each rank (GPU) holds a contiguous range of layers, the hidden
                               // rows go rank to rank (exact; capacity: two GPUs hold one model). docs/steering plans multi-gpu
    bool split_tp = false;     // --split tp: in-process 2-GPU tensor parallelism across local GPUs (Muse Glimmer)
    bool split_experts = false; // --split experts (with --tp-rank, Flash-Next): while rank 1 has no request of its own it computes
                                // the experts e % 2 == 1 of rank 0's decode forwards (exact: same kernels, combine in one-box order)
    std::vector<uint32_t> split_at;  // --split-at A[,B,...]: first layer of rank 1 (2, ...); empty: sized by each GPU's free memory
    std::vector<std::string> plugins;          // --plugin PATH (repeatable): weight-format plugins, CUDA builds (docs/guides/plugins.md)
    std::vector<std::string> inexact_patches;  // set by the plugin loader: applied patches not byte-identical to the built-in
    std::string hot_map;       // --hot-map FILE: MiniMax routing counts; the busiest experts are preloaded, the rest stay on disk
    std::string ablate;        // --ablate FILE: Flash-Next directional ablation from a TQAB file (docs/reference/options.md); empty: off
    bool native_mtp = false;   // --mtp: draft with the model's own MTP (nextn) head, no -md (text-only, greedy, --np 1; depth 4 by default)
    bool no_mtp = false;       // --no-mtp: opt out of native MTP drafting on engines that enable it by default (e.g. NemoChonk)
    std::string loop_adapter;  // --loop-adapter FILE: recurrent core loop adapter (.safetensors + .json sidecar)
    int loop_passes = 0;       // --loop-passes N: recurrent core passes (0: adapter JSON default, >= 1: explicit override)
    float loop_cd_omega = -1.f; // --loop-cd-omega F: think-gated LoopCD-Hidden weight (< 0: adapter JSON default, 0: off)
    bool self_spec = false;    // --self-spec: self-speculation (1-loop draft + copy router -> batched T-loop verify)
    std::string self_draft_adapter; // --self-draft-adapter FILE: optional 1-loop LoRA draft adapter (Inkling-2-Mini)
    // runtime LoRA adapters (llama.cpp names): --lora FILE / --lora-scaled FILE S (repeatable; ids 0, 1, ... in order),
    // --lora-scale S (the scale of --lora adapters, 1), --lora-init-without-apply (every adapter starts at scale 0). A
    // request's "lora": [{"id": 0, "scale": 1.0}] sets the scales for that request (unlisted adapters 0).
    std::vector<std::string> lora;
    std::vector<float> lora_scaled;  // per adapter: its --lora-scaled S, or NaN for --lora (lora_scale applies)
    float lora_scale = 1.f;
    bool lora_init_without_apply = false;
    float lora_init(size_t i) const {  // the scale adapter i starts with
        if (lora_init_without_apply) return 0.f;
        return i < lora_scaled.size() && lora_scaled[i] == lora_scaled[i] ? lora_scaled[i] : lora_scale;
    }
    std::string draft_vocab;   // --draft-vocab FILE: token ids of the drafter / MTP head vocabulary subset
    int draft_window = -1;     // --draft-window N: drafter attention window over the context (-1: the GGUF value, 0: whole context)
    int draft_retrieve = 0;    // --draft-retrieve C: C x 16 positions of the drafter window are far chunks it retrieves (one slot)
    bool tree = true;          // --no-tree: chain verify instead of tree verify with a drafter
    int lookup = 0;            // --lookup L: prompt-lookup chain of up to L tokens beside the draft tree (copy tasks)
    int lookup_first = 0;      // --lookup-first K: a lookup match of >= K tokens takes the whole verify block
    int ubatch = 0;            // -ub / --ubatch-size: prefill buffer columns (0: engine default)
    // Flash-Next layer-major prefill (.tqfn); -1 = the engine default
    int prefill_chunk = -1;       // --prefill-chunk N: prompt tokens per prefill chunk (default: the manifest's chunk=)
    int prefill_sub = -1;         // --prefill-sub N: tokens per dense sub-chunk inside a chunk (2048)
    int prefill_stage = -1;       // --prefill-stage N: experts per staging bank half for streamed experts (192)
    long prefill_reserve_mb = -1; // --prefill-reserve-mb N: extra memory freed (expert banks borrowed) per long prompt (3400)
    long prefill_arena_mb = -1;   // --prefill-arena-mb N: prefill scratch arena (3800)
    long dense_cache_mb = -1;     // --dense-cache-mb N: FP16 dense weight images reused by a chunk's sub-chunks (600; 0 off)
    std::string prefill_borrow;   // --prefill-borrow auto|all|N: expert banks released for a long prompt (auto: the fewest the plan needs)
    // memory placement; the fit (Model) sets them when the device is short
    bool embed_host = false;      // token embeddings in host memory
    bool embed_host_set = false;  // --embed-host was passed explicitly (on or off)
    bool head_host = false;       // int8 LM head in host memory
    bool kv_unified = false;      // --kv-unified / -kvu: share total context budget across --np slots instead of splitting context / np
    bool has_mmproj = false;      // set by tqserve when --mmproj / embedded vision is active (warns when user DFlash2 refuses images)
    size_t image_bytes = 0;       // set by tqserve: device memory the encoder's largest image works in (0: no images, or not known)
    bool gdn_state_f16 = false;  // --gdn-state f16: Gated DeltaNet recurrent state stored as FP16 (half the bytes, not exact)
    int gemm_rows = 0;         // prefill FP16 weight blocks of this many rows (0: whole matrices)
    int n_cpu_moe = 0;         // -ncmoe N: MoE expert weights of the first N layers in pinned host memory
                               //   (llama.cpp --n-cpu-moe parity; read over PCIe by the decode kernels)
    long moe_host_mb = -1;     // --moe-host-mb M: the least-routed experts (by --moe-profile) in pinned host memory, about M MiB
                               //   (auto, -1, the default: what the file needs beyond the free device memory, 0 when it fits);
                               //   every layer keeps its hot experts in VRAM (output identical to all-VRAM)
    long moe_cache_mb = -1;    // --moe-cache-mb C: VRAM cache of recently used host experts (decode), about C MiB, exact;
                               //   auto (-1): 12 % of the host experts (256..1536 MiB), the host share raised by the same
    std::string moe_profile;   // --moe-profile FILE: routing counts (default MODEL.experts); TQLLM_MOE_PROFILE=FILE writes one
    // memory fit (llama.cpp names): -fit on|off, -fitt MiB free after loading, -fitc smallest context it may set
    bool fit = true;
    long fit_target_mb = -1;  // -1: 768, or 256 under WSL (WDDM; measured 2026-10-08, results/20261008_kv_host_tail)
    long vram_budget_mb = 0;  // --vram-budget MiB: GPU memory per card the engines plan inside (0: the whole card)
    uint32_t fit_min_ctx = 4096;
    bool fit_lossy = true;  // -fitl off: refuse a load that needs another KV codec / context / prefill split (default: apply and announce)
    bool reduced_context_consented = false;  // --allow-reduced-context (or explicit -fitl on): explicit consent to serve shorter context
    // parallel slots (tqserve --np): --slot-reserve MiB free per slot after loading, else the load refuses the --np and
    // names the largest that fits; --graph-cache N captured CUDA graphs kept (~12 MB each, least recently used evicted)
    long slot_reserve_mb = -1;  // -1: by drafter (fit_slot_reserve_mb: 128 with -md / --mtp, else 32)
    int graph_cache = 256;
    long graph_keep_mb = 384;  // a graph miss also evicts while less than this is free; the fit sets 0 under WSL

    std::string kv_format() const;  // the KV format name these options select ("bf16" when none)
};

// The one drafter a run loads: DFlash2 with -md, the model's MTP head with --mtp, neither without them. Throws for -md
// with --mtp: the unused drafter is never loaded or run.
struct Drafters { bool dflash = false, mtp = false; };
Drafters drafters(const EngineOptions & o);

// --exact on conflicts: the approximations a run asked for explicitly (empty: none). flashnext: a .tqfn / qwen4exp model
// (its TQFN_* approximations count); no_exact_path: an engine without an exact path (MiniMax, GLM, ...); slots: --np;
// native_qsa: an engine whose architecture uses QSA natively (Qwen4 / Flash-Next), where --qsa-from N makes attention denser.
std::vector<std::string> exact_conflicts(const EngineOptions & o, bool flashnext, bool no_exact_path,
                                         const char * (*env)(const char *) = [](const char * n) -> const char * { return std::getenv(n); },
                                         int slots = 1, bool native_qsa = false);
// Metal: may a prompt that extends the previous request's text prefill only its tail (a thinking budget's second phase)?
// The reused rows were built by decode steps, not by a prefill, so the text can differ from a fresh prefill: not under
// --exact on unless --prompt-cache on asks for it
bool tail_prefill_reuse(const EngineOptions & o);
// one "tqserve: WARN --exact on with ..." line per conflict
void warn_exact_conflicts(const std::vector<std::string> & conflicts, std::ostream & err);
// error message for --exact strict when conflicts is non-empty (empty when conflicts is empty)
std::string exact_strict_error(const std::string & target, const std::vector<std::string> & conflicts);

// Why --kv-unified cannot run on this engine, or empty: an engine says itself whether its slots can share one context budget
// (EngineEntry::shared_context).
inline std::string kv_unified_error(const std::string & engine, bool shared_context, bool kv_unified) {
    if (!kv_unified || shared_context) return {};
    return "--kv-unified: the " + engine + " engine cannot share one context between users yet; leave it out (each user gets --context / --np)";
}

// Why the --lora files cannot be used, or empty. `loaded` counts every adapter of the engine: a tqSense file brings its own
// (the causal modes) and they come before the files, so more adapters than files is fine.
inline std::string lora_error(int loaded, size_t files) {
    return size_t(loaded) >= files ? std::string() : "--lora: this model's engine does not support runtime LoRA adapters";
}

// Parses the engine option at argv[i] (moving i past its value); false when argv[i] is not one.
bool parse_engine_option(int argc, char ** argv, int & i, EngineOptions & o);
const char * engine_options_usage();

// Stops the tool when a removed TQLLM_* variable is set (config/flags.yaml kind retired names the replacement) and
// warns about unknown TQLLM_* names.
void check_env_flags(const char * tool);
}  // namespace tqllm
