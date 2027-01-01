#pragma once
// Flash-Next engine runtime: CUDA error checks, scratch arena, prefill tuning and the shared per-process state.
#include <unordered_map>
#include <memory>
namespace tqllm { class ExpertParallel; }
namespace tqllm { class TpComm; }
#include "core/tp_comm_rules.hpp"
#include "debug.hpp"
#include "core/env_flags.hpp"
#include "cuda_recover.hpp"
#include "graph_capture.hpp"
#include "dev_alloc.cuh"
#include "tq3_expert_cache.hpp"
#include "packed_experts.hpp"
#include "prefill_plan.hpp"
#include "kv_store.hpp"
#include "kv_format.hpp"
#include "decode_rules.hpp"
#include "memory_plan.hpp"
#include "layer_split.hpp"
#include "qwen4exp.hpp"
#include "dequant.hpp"
#include "moe_kernels.cuh"
#include "qwen4exp_kernels.cuh"
#include "gsq_activation.cuh"
#include "quant_kernels.cuh"
#include "vision_kernels.cuh"
#include "device_free_cuda.hpp"
#include "host_staging.hpp"
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <future>
#include <thread>
#include <atomic>
#include <random>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <pthread.h>
#include <mutex>
#include <condition_variable>
#include <cuda_profiler_api.h>
// Expert slots per trunk layer: TQFN_LAYER_SLOTS=c0,c1,... or, by default, EXPERTS.slots beside the packed experts (one
// line of comma-separated counts from docs/steering/tqllm/flashnext/tools/alloc.py, fitted on a routing trace of other
// prompts). Counts fitted for another --slots are scaled to keep the same total; without either, every layer gets --slots.
// A manifest's layer_slots= line (the same counts) is used when there is no experts file beside it.
inline void apply_layer_slots(tqllm::MixedExpertCache & cache, const std::string & experts_path, int slots,
                              const std::string & manifest_slots = "", int min_slots = 0) {
    std::string text, from;
    if (const std::string v = tqllm::env_string("TQFN_LAYER_SLOTS"); !v.empty()) { text = v; from = "TQFN_LAYER_SLOTS"; }
    else if (!manifest_slots.empty()) { text = manifest_slots; from = "manifest layer_slots"; }
    else if (!experts_path.empty()) {
        std::ifstream f(experts_path + ".slots");
        if (f && std::getline(f, text)) from = experts_path + ".slots";
    }
    if (text.empty()) { text = tqllm::flashnext::flashnext_layer_profile(cache.layers(), cache.experts()); from = "the Flash-Next routing profile"; }
    if (text.empty()) return;
    std::vector<int> caps; size_t at = 0;
    while (at <= text.size()) { const size_t e = std::min(text.find(',', at), text.size()); caps.push_back(std::stoi(text.substr(at, e - at))); at = e + 1; }
    std::vector<bool> owned(caps.size(), true);  // --split layer: only this rank's layers hold banks
    if (int(caps.size()) == cache.layers()) {
        int n = 0; for (int l = 0; l < cache.layers(); ++l) n += cache.has_layout(l);
        if (n > 0) for (int l = 0; l < cache.layers(); ++l) owned[size_t(l)] = cache.has_layout(l);  // none yet: before the first banks
    }
    caps = tqllm::flashnext::scale_owned_layer_slots(caps, owned, slots, cache.experts(), min_slots);
    cache.set_layer_slots(caps);
    std::printf("DECODE per-layer expert slots %d..%d from %s\n", *std::min_element(caps.begin(), caps.end()), cache.slots(), from.c_str());
}

using namespace tqllm;
inline void ck(cudaError_t rc, const char * file = __builtin_FILE(), int line = __builtin_LINE()) {
    if (rc == cudaSuccess) return;
    if (rc != cudaErrorMemoryAllocation) dump_expert_links(cudaGetErrorString(rc));
    const char * base = std::strrchr(file, '/');
    const std::string site = std::string(base ? base + 1 : file) + ":" + std::to_string(line);
    if (rc == cudaErrorMemoryAllocation) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
            (void) cudaGetLastError();
            fr = tot = 0;
        }
        throw std::runtime_error(tqllm::format_card_oom_error(fr, tot, site.c_str()));
    }
    throw std::runtime_error(std::string(cudaGetErrorString(rc)) + " (" + site + ")");
}
inline void require(bool ok, const std::string & why) { if (!ok) throw std::runtime_error(why); }
inline bool exact_f32() { return false; }  // the fp32 reference path is for tests only
inline bool bf16_act() { return false; }  // FP16 activations
inline void round_bf16_device(float * p, size_t count) {
    std::vector<float> v(count); ck(cudaMemcpy(v.data(), p, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (auto & x : v) { uint32_t u; std::memcpy(&u, &x, 4); u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u; std::memcpy(&x, &u, 4); }
    ck(cudaMemcpy(p, v.data(), count * sizeof(float), cudaMemcpyHostToDevice));
}

inline bool round32_gpu_side(const std::string &) { return false; }  // the Q8-rounding diagnostic (KLD hunt 10-08) is closed

inline void cpu_q8_round(std::vector<float> & values) {
    require(values.size() % 32 == 0, "Q8 diagnostic needs complete blocks");
    for (size_t b = 0; b < values.size(); b += 32) {
        float maximum = 0.f;
        for (size_t j = 0; j < 32; ++j) maximum = std::max(maximum, std::abs(values[b + j]));
        const float scale = maximum / 127.f, inverse = scale ? 1.f / scale : 0.f;
        const float stored_scale = __half2float(__float2half_rn(scale));
        for (size_t j = 0; j < 32; ++j) values[b + j] = std::round(values[b + j] * inverse) * stored_scale;
    }
}
inline void cpu_q8k_round(std::vector<float> & values) {
    require(values.size() % 256 == 0, "Q8_K diagnostic needs complete blocks");
    for (size_t b = 0; b < values.size(); b += 256) {
        float extremum = 0.f;
        for (size_t j = 0; j < 256; ++j)
            if (std::abs(values[b + j]) > std::abs(extremum)) extremum = values[b + j];
        if (!extremum) continue;
        const float inverse = -127.f / extremum, scale = 1.f / inverse;
        for (size_t j = 0; j < 256; ++j)
            values[b + j] = std::min(127.f, std::round(inverse * values[b + j])) * scale;
    }
}
// Decode scratch arena: while active (and not suspended by PersistentAlloc), Device temporaries are bump-allocated from
// one buffer that is reset per decode step, so a token makes no allocation calls. State that outlives a step must be
// allocated under PersistentAlloc.
struct ScratchArena { char * base = nullptr; size_t size = 0, used = 0, high = 0; };
inline const bool kPrefillLog = tqllm::debug_cstr("fn_prefill_log") != nullptr;  // prefill profile (syncs)
inline ScratchArena * g_arena = nullptr; inline int g_persistent = 0;
// device buffers taken with cudaMalloc inside a graph capture (the arena was full): freed after the capture, so an exec that
// keeps them must not be cached (decode_rules.hpp capture_cacheable)
inline size_t g_capture_mallocs = 0;
struct PersistentAlloc { PersistentAlloc() { ++g_persistent; } ~PersistentAlloc() { --g_persistent; } };
// A second stream for decode work that reads only inputs already made on the calling thread's stream (shared expert, GDN
// gate / alpha / beta projections): fork() makes it wait for everything queued so far, join() makes the calling stream
// wait for what it queued. Inside a captured layer this becomes a parallel graph branch. The kernels and their inputs
// are the ones the serial order runs, so the results are the same; only scratch from the bump arena may be written there
// (nothing is freed or reused before the join). tl_side: the current layer takes these branches (decode_rules side_branches).
// While a branch is open, pool frees (Device past a full arena) wait for the join: a buffer freed on the calling stream is
// handed straight to the next allocation there, while the branch may still read or write it (#190: a dedup map built in
// memory the shared expert's scratch had held was overwritten by its float output -> slot ~1e9 -> illegal address).
inline thread_local std::vector<void *> * tl_branch_frees = nullptr;
struct SideBranch {
    cudaStream_t s = nullptr; cudaEvent_t fork_e = nullptr, join_e = nullptr, mark_e = nullptr, alloc_e = nullptr; bool open = false;
    std::vector<void *> frees;  // pool buffers freed while open: released after the join
    static SideBranch & instance() noexcept {
        thread_local SideBranch b;
        return b;
    }
    // TQLLM_DEBUG=side_delay:MS: the branch's work starts MS later, before and after its mark, so that a missing wait shows as other output
    void hold_back() {
        static int ms = tqllm::debug_int("side_delay");
        if (ms > 0) ck(cudaLaunchHostFunc(s, [](void * t) { std::this_thread::sleep_for(std::chrono::milliseconds(*static_cast<int *>(t))); }, &ms));
    }
    static SideBranch & get() {
        SideBranch & b = instance();
        if (!b.s) { ck(cudaStreamCreateWithFlags(&b.s, cudaStreamNonBlocking));
                    ck(cudaEventCreateWithFlags(&b.fork_e, cudaEventDisableTiming)); ck(cudaEventCreateWithFlags(&b.join_e, cudaEventDisableTiming));
                    ck(cudaEventCreateWithFlags(&b.mark_e, cudaEventDisableTiming)); ck(cudaEventCreateWithFlags(&b.alloc_e, cudaEventDisableTiming)); }
        return b;
    }
    // End an unjoined forked capture on the calling thread's branch stream and reset open state.
    static void abort_capture() noexcept {
        SideBranch & b = instance();
        if (b.s) tqllm::abort_stream_capture(b.s);
        b.open = false;
        tl_branch_frees = nullptr;
    }
    // Free any pool buffers deferred during an aborted branch capture (call once capture is closed).
    static void release_aborted_frees() noexcept {
        SideBranch & b = instance();
        for (void * q : b.frees) (void) cudaFreeAsync(q, cudaStreamPerThread);
        b.frees.clear();
    }
    // An eager error between fork() and join(): waits for the branch's work and closes it. A capture is ended by abort_capture instead.
    static void drain() noexcept {
        SideBranch & b = instance();
        if (!b.open) return;
        for (cudaStream_t q : {cudaStreamPerThread, b.s}) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(q, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return;
        }
        (void) cudaStreamSynchronize(b.s);
        b.open = false; tl_branch_frees = nullptr;
        release_aborted_frees();
    }
    // The calling stream took memory from the pool while the branch is open: that memory is valid behind this point of the calling
    // stream only (it may still be written by work queued there), so the branch waits for the point. upload() needs the same.
    void after_alloc() { ck(cudaEventRecord(alloc_e, cudaStreamPerThread)); ck(cudaStreamWaitEvent(s, alloc_e, 0)); }
    cudaStream_t fork() { ck(cudaEventRecord(fork_e, cudaStreamPerThread)); ck(cudaStreamWaitEvent(s, fork_e, 0)); open = true; tl_branch_frees = &frees; hold_back(); return s; }
    // a point of the branch the calling stream waits for before the join (work forked first, read before the rest is done)
    void mark() { ck(cudaEventRecord(mark_e, s)); hold_back(); }
    void wait_mark() { ck(cudaStreamWaitEvent(cudaStreamPerThread, mark_e, 0)); }
    void join() {
        if (!open) return;
        ck(cudaEventRecord(join_e, s)); ck(cudaStreamWaitEvent(cudaStreamPerThread, join_e, 0)); open = false; tl_branch_frees = nullptr;
        for (void * q : frees) cudaFreeAsync(q, cudaStreamPerThread);  // ordered after the branch's work
        frees.clear();
    }
};
// Host bytes to the device on the calling thread's stream. The call may return before a small copy has landed: the calling stream
// is ordered behind it, an open side branch is not, and a weight uploaded on its first use there was read before it arrived (NaN
// from the shared expert in ~3 % of the first steps on a GB10). So the branch waits for this point of the calling stream.
// With TQLLM_DEBUG=side_delay:MS the bytes land late while a branch is open, so that a missing wait shows every time.
inline void upload(void * dst, const void * src, size_t bytes) {
    SideBranch * const b = tl_branch_frees ? &SideBranch::instance() : nullptr;
    static int late = 4 * tqllm::debug_int("side_delay");
    if (b && late > 0 && bytes) {
        void * tmp = nullptr; ck(cudaMallocAsync(&tmp, bytes, cudaStreamPerThread));
        ck(cudaMemcpy(tmp, src, bytes, cudaMemcpyHostToDevice)); ck(cudaMemsetAsync(dst, 0, bytes, cudaStreamPerThread));
        ck(cudaStreamSynchronize(cudaStreamPerThread));
        ck(cudaLaunchHostFunc(cudaStreamPerThread, [](void * t) { std::this_thread::sleep_for(std::chrono::milliseconds(*static_cast<int *>(t))); }, &late));
        ck(cudaMemcpyAsync(dst, tmp, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread)); ck(cudaFreeAsync(tmp, cudaStreamPerThread));
    } else ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    if (b) b->after_alloc();
}
struct SideBranchAbortGuard {
    bool ok = false;
    ~SideBranchAbortGuard() noexcept { if (!ok) SideBranch::abort_capture(); }
};
// In every function that forks, before its buffers: a throw between fork() and join() leaves no open branch behind.
struct SideBranchScope { ~SideBranchScope() { SideBranch::drain(); } };
inline thread_local bool tl_side = false;
// --dense-cache-mb: one layer's fp16 dense weight images, dequantised once and reused by every
// 256-token sub-chunk of that layer (the pool is a prefill borrow: counted in the bank eviction, freed with the prefill buffers)
struct DenseHalfCache {
    char * base = nullptr; size_t cap = 0, used = 0, high = 0; int layer = -2; std::unordered_map<const void *, __half *> map;
    bool one_pass = false;  // set by prefill_layer / the MTP K/V prefill: no copy is read twice, the call's scratch holds it
    int one_pass_max = 0;   // policy limit from prefill_one_pass_max (0: sub)
    size_t seen = 0;        // the largest layer's fp16 copies so far (kept across releases)
    size_t req = 0;         // this prefill's pool size when the plan sets one (a resident prompt), else the cap
    void release() {
        if (base && kPrefillLog) std::fprintf(stderr, "tqllm: dense fp16 pool high-water %.0f of %.0f MB\n", high / 1048576.0, cap / 1048576.0);
        if (base) cudaFree(base);
        const size_t s = std::max(seen, high); *this = DenseHalfCache{}; seen = s;
    }
};
// layer-major prefill tuning (tqserve parameters --prefill-*, --dense-cache-mb; set before the engine starts)
struct FnTune { int chunk = 16384, sub = 2048, stage = 192, dense_min = 256, borrow_count = 0; long reserve_mb = 1000, arena_mb = 3800, dense_cache_mb = 600;
                tqllm::BorrowMode borrow = tqllm::BorrowMode::Auto;
                bool dense_cache_set = false, chunk_set = false, stage_set = false, sub_set = false, reserve_set = false; };  // set: given on the command line
// one engine's run-time choices: tqserve options (tune, exact) and what the load decided (the rest); Checkpoint::run
struct FnConfig {
    FnTune tune;
    bool exact = false;  // --exact on: no CPU miss pool (CPU-served experts make greedy text vary run to run)
    bool exact_strict = false;  // --exact strict: keep BF16 KV (MXFP8 prefill/head GEMMs already need --exact off, #517)
    int prefill_mxfp8_override = -1;  // TQFN_PREFILL_MXFP8: -1 auto/plan, 0 off, 1 force on
    bool tree = true;    // --no-tree: chain verify instead of tree verify with DFlash2
    bool gdn_state_f16 = false;  // --gdn-state f16: opt-in FP16 GDN recurrent state storage
    // slots=auto on a card with < 16 GB free after the dense weights (12 / 16 GB cards): CPU expert pool, small MTP bank and
    // banks sized up to a 512 MB keep (fn_engine_load); TQFN_* variables still override each part
    bool small_card = false;
    bool one_stream = false;     // EXL3 weights: their kernels share one scratch, so a layer's work stays on one stream
    int kv_host_keep = -1;       // < 0: baseline default_kv_host_keep; >= 0: memory-plan device K/V window
    bool parallel = false;  // --np > 1: several requests share the card (a small card then runs no CPU expert pool)
    bool trunk_cpu_fmt = true;   // owned trunk layers have expert formats supported by CpuMissPool
    bool trunk_cpu_auto = true;  // owned trunk layers auto-enable CpuMissPool when TQFN_CPU_MISS is unset
    // expert slots hold lane-contiguous tiles: only with a packed experts file (cold GGUF uploads stay untiled); --pack-experts
    // writes tiled blocks unless TQFN_TILED=0
    bool tile_experts = false;
    float draft_tau = 0.f;  // one sequence: stop MTP drafting below this draft probability (0: fixed drafts)
    int predict_n = 4;      // next-layer prediction (prefetch) for verify blocks of up to this many tokens
    bool prompt_cache = false;  // --prompt-cache on: a slot keeps its sequence and reuses a shared prompt prefix
    bool prompt_cache_set = false;  // --prompt-cache given (else prompt_cache_by_fit may turn it on at start-up)
    int prompt_park = -1;       // --prompt-park N: kept states parked outside the slots (0: off; -1: 4 x slots), at most 4 GB
    int qsa_from = 0;           // --qsa-from N: sparse attention past N keys (0: model top_k 2048)
    uint32_t im_start = ~0u;    // the chat template's message-start token: with the prompt cache, chat prompts prefill in turn chunks
    int draft_history = -1;     // --draft-history on|off (-1: on with --exact off); decode_rules.hpp keep_copy_history
    bool turn_fast = false;     // --turn-chunks fast: turn prompts in plain chunks, cut only at the kept message start (turn_fast_piece_end)
    bool kv_unified = false;    // --kv-unified / -kvu: slots share one context token budget instead of reserving context per slot
    bool has_mmproj = false;    // vision encoder active (--mmproj): warns if explicit DFlash2 disables image requests
    std::string ablate;         // --ablate FILE: directional ablation directions and weights (TQAB, fn_ablate.hpp); empty: off
    std::string draft_model, draft_vocab;  // --model-draft / --draft-vocab CLI overrides when opening a GGUF directly
    bool draft_keep_mtp = false;  // --drafter auto: the MTP head stays loaded beside DFlash2 (EngineOptions::draft_keep_mtp)
    std::string kv;             // --kv FORMAT: attention KV format (empty: TQFN_KV env / auto)
    std::string loop_adapter;   // --loop-adapter PATH: looped-model adapter (.safetensors or .json)
    int loop_passes = 0;        // --loop-passes T: override loop pass count (0 = checkpoint/adapter default)
    float loop_cd_omega = -1.f; // --loop-cd-omega W: override LoopCD-Hidden weight (< 0 = adapter default)
    bool self_spec = false;     // --self-spec: 1-loop self-speculative decode verified at target T
    bool native_mtp = false;    // --mtp: enable checkpoint's built-in MTP head (FITQ only)
    int think_start = -1, think_end = -1;  // <think> / </think> token IDs resolved from tokenizer
    bool unified_memory = false;  // the GPU shares system memory (GB10): set at load
    // --split experts: the link to the other rank (rank 0 serves, rank 1 computes its experts of rank 0's decode forwards)
    std::shared_ptr<tqllm::TpComm> ep;
    std::shared_ptr<tqllm::ExpertParallel> experts;  // the shared expert work over `ep` (src/experts/expert_parallel.hpp)
    // --split layer: one rank per GPU runs the trunk layers [lr.lo, lr.hi); the residual rows cross the boundary and the
    // last rank broadcasts the trunk output, so every rank runs the head, MTP and sampling (identical host decisions)
    std::shared_ptr<tqllm::TpComm> split;
    std::vector<uint32_t> split_at;          // --split-at (empty: by each rank's free memory)
    std::vector<tqllm::LayerRange> ranges;   // every rank's trunk layers
    tqllm::LayerRange lr;                    // this rank's
    // the per-layer token embedding rows are read only on the rank that runs the PLE layer
    template <class Config> bool owns_ple(const Config & c) const { return !split || c.ple_layers.empty() || lr.owns(uint32_t(c.ple_layers[0])); }
    // --split layer with one sequence (--np 1): the head, the MTP layer and the DFlash2 drafter run on the last rank only; it
    // hands the others the draft block and the picked tokens, so the trunk output never travels back (decode_rules.hpp
    // head_rank_ops); --np > 1 keeps every rank running them on the broadcast rows
    bool head_only = false, last_rank = true;  // last_rank: this rank is the split's last (or there is no split)
    bool head_here() const { return !head_only || last_rank; }
};
// one engine's mutable state shared by its sequences (one stream): Checkpoint::rt
struct FnRuntime {
    // attention KV positions per sequence: 2048 = the QSA indexer budget (dense attention is exact below it); the server raises
    // it for long contexts (dense attention over every position, see TQFN_SERVE_ENGINE)
    int kv_capacity = 2048;
    int kv_capacity_full = 0;  // the slot context's K/V capacity (kv_capacity follows each request)
    // K/V rows per buffer the running prompt's plan keeps on the device (memory_plan.hpp kv_plan_device_rows; #241);
    // 0: the decode share kv_device_rows. Set per multi-chunk prompt, back to 0 before its decode.
    size_t kv_plan_rows = 0;
    const tqllm::KvFormat * kv_fmt = nullptr;  // null: TQFN_KV env / bf16
    int kv_host_mode = -1;     // -1: auto/env, 0: off, 1: on
    bool cpu_owned = false;    // the CPU expert pool computes the owned experts (decode_rules.hpp cpu_owned); set by the decode pool
    bool profile_decode_req = false;  // TQLLM_DEBUG=profile_decode: the profiled request is in its decode
    double qsa_ms = 0;         // prefill profile (kPrefillLog)
    int qsa_block = 2048;      // queries per QSA selection block (prefill): the plan lowers it (1024, 512) before halving the chunk
    bool rows_to_all = false;  // head_only: this forward's trunk output goes to every rank anyway (Engine::verify)
    int block_seqs = 1;        // sequences in the decode block being run (batched np > 1 verify): predicts() scales its row limit
    int trace_waves = 0, trace_min_slots = 1 << 30;  // TQLLM_DEBUG=steptrace: decode layers on the waves path / fewest bank slots this step
    int trace_plain = 0;       // TQLLM_DEBUG=steptrace: graph-path layer calls this step that ran plain (graph warm-up)
    int sub_req = 0;           // the request's dense sub-chunk cap: follows the block (the arena's users scale with it), 0 = --prefill-sub
    int prefill_stage = 0;     // the request's staging slices (experts per half), 0 = the engine's --prefill-stage / small-card clamp
    int prefill_epoch = 0;     // bumped when a prefill releases decode scratch: graph capture warms up again
    int bank_epoch = 0;        // bumped when expert bank slots/pointers change (regrow, shrink, borrow)
    uint64_t kv_epoch = 0;     // bumped when a reused prefix, host KV, or gather cache needs device K/V row caches invalidated
    std::unique_ptr<tqllm_cuda::QsaBatchScratch> qsa_batch;  // QSA selection scratch, sized by qsa_block
    float * accept_gathered = nullptr;
    size_t accept_gathered_cap = 0;
    float * accept_replay = nullptr;
    size_t accept_replay_cap = 0;
    FnRuntime() = default;
    FnRuntime(const FnRuntime &) = delete;
    FnRuntime & operator=(const FnRuntime &) = delete;
    ~FnRuntime() {
        if (accept_gathered) cudaFree(accept_gathered);
        if (accept_replay) cudaFree(accept_replay);
    }
    // release_prefill trims the memory pool only when free device memory is below this (the refill and the MTP bank need
    // it); the trim costs 60-100 ms of idle GPU, so a request whose refill fits without it skips it
    size_t trim_below = SIZE_MAX;
    DenseHalfCache dhc;
    bool fp8_allow_alloc = true;  // disabled during start-up warm-up so slots=auto keeps clean start-up VRAM
    bool fp8_planned = false;
    tqllm::flashnext::Fp8PrefillPlan fp8_plan{};
    // pilot hot / cold split (hot_map=) and TQLLM_DEBUG=keep_map (expert pruning: per trunk layer [experts] device mask,
    // 0 kept, -inf pruned); null when off
    const std::vector<int32_t> * hot_map = nullptr;
    MixedExpertCache * cold_cache = nullptr;
    const float * keep_mask = nullptr;
    // experts read from the GGUF on demand (no pinned pack): writes n experts of a layer in the bank layout, one block of
    // `block` bytes each, to host memory (layer-major prefill streams the routed experts its bank does not hold through it)
    std::function<void(int layer, const int * ids, size_t n, char * dst, size_t block)> expert_blocks;
};
inline size_t dense_half_pool_bytes(const FnTune & tune) { return size_t(std::max(0L, tune.dense_cache_mb)) << 20; }
// hands back the arena temporaries of a scope (anything allocated before it stays valid)
struct ArenaMark { size_t at = g_arena ? g_arena->used : 0; ~ArenaMark() { if (g_arena) g_arena->used = at; } };
// Temporaries the arena had no room for, served by the pool: bytes alive, the most since reset(), and that of the last prompt
// read. A plan counts the arena only, so tests/qwen4exp_first_prompt.cpp holds this against what a card keeps spare.
struct ArenaOverflow {
    std::atomic<size_t> live{0}, high{0}, last_prompt{0};
    void add(size_t n) { const size_t now = live += n; for (size_t h = high; h < now && !high.compare_exchange_weak(h, now);) {} }
    void reset() { high = live.load(); }
};
inline ArenaOverflow g_arena_overflow;
template<class T> struct Device {
    T * p = nullptr; size_t count; bool owned = true, plain = false; size_t overflow = 0;
    struct View {};
    Device(View, T * q, size_t n) : p(q), count(n), owned(false) {}  // non-owning view of persistent memory
    explicit Device(size_t n) : count(n) {
        const size_t bytes = (std::max<size_t>(n, 1) * sizeof(T) + 255) / 256 * 256;
        if (g_arena && !g_persistent) {
            if (g_arena->used + bytes <= g_arena->size) {
                p = reinterpret_cast<T *>(g_arena->base + g_arena->used); g_arena->used += bytes; owned = false;
                g_arena->high = std::max(g_arena->high, g_arena->used); return;
            }
            // the arena is sized by a measured rule; past it the pool serves the request (same values, another address)
            static bool warned = false;
            if (!warned) { warned = true; std::fprintf(stderr, "tqllm: scratch arena full (%zu of %zu MB): allocating from the pool\n", g_arena->used >> 20, g_arena->size >> 20); }
        }
        // during a CUDA graph capture (decode graphs) a pool allocation would become graph-owned memory, remapped at every
        // launch: state allocated lazily there (raw keys, carries) is taken outside the graph instead
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed; ck(cudaThreadExchangeStreamCaptureMode(&mode));
            const cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&p), bytes);
            ck(cudaThreadExchangeStreamCaptureMode(&mode));
            if (e != cudaSuccess) { cudaGetLastError(); throw std::runtime_error(std::string(cudaGetErrorString(e)) + ": device buffer of " + std::to_string(bytes >> 20) + " MiB in a graph capture"); }
            ++g_capture_mallocs; plain = true; return;
        }
        if (bytes >= (size_t(1) << 20)) {  // TQLLM_DEBUG=seqmem: every pool allocation of 1 MiB or more (who holds a sequence's memory)
            static const bool log = tqllm::debug_on("seqmem");
            if (log) std::fprintf(stderr, "SEQMEM %s %zu KiB (%zu x %zu B)\n", g_persistent ? "persistent" : "temporary", bytes >> 10, n, sizeof(T));
        }
        cudaError_t e = cudaMallocAsync(reinterpret_cast<void **>(&p), bytes, nullptr);
        if (e == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(nullptr, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                (void) cudaDeviceSynchronize();
                (void) tqllm::trim_device_pool();
                e = cudaMallocAsync(reinterpret_cast<void **>(&p), bytes, nullptr);
            }
        }
        if (e == cudaSuccess && tl_branch_frees) SideBranch::instance().after_alloc();
        if (e == cudaSuccess && g_arena && !g_persistent) {
            overflow = bytes; g_arena_overflow.add(bytes);
        }
        if (e != cudaSuccess) {
            cudaGetLastError(); size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
            throw std::runtime_error(std::string(cudaGetErrorString(e)) + ": device buffer of " + std::to_string(bytes >> 20) + " MiB (" +
                                     (g_persistent ? "persistent" : "temporary") + "), " + std::to_string(fr >> 20) + " MiB free");
        }
    }
    // owning: no copies (a copy freed its buffer twice / left the other dangling); moves hand the buffer over
    Device(const Device &) = delete; Device & operator=(const Device &) = delete;
    Device(Device && o) noexcept : p(o.p), count(o.count), owned(o.owned), plain(o.plain), overflow(o.overflow) { o.p = nullptr; o.owned = false; o.overflow = 0; }
    ~Device() {
        if (!owned) return;
        if (overflow) g_arena_overflow.live -= overflow;
        // a free inside a CUDA graph capture (a buffer replaced by a larger one in a captured step) is invalid for pool
        // memory and synchronizes for cudaMalloc memory: both wait until the capture is closed
        static std::vector<std::pair<void *, bool>> later;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) { later.emplace_back(p, plain); return; }
        for (auto [q, sync] : later) { if (sync) cudaFree(q); else cudaFreeAsync(q, nullptr); }
        later.clear();
        if (!plain && tl_branch_frees) { tl_branch_frees->push_back(p); return; }
        if (plain) cudaFree(p); else cudaFreeAsync(p, nullptr);
    }
    void put(const std::vector<T> & v) {
        require(v.size() == count, "device upload size differs");
        upload(p, v.data(), count * sizeof(T));
    }
    std::vector<T> get() const {
        std::vector<T> values(count); ck(cudaMemcpy(values.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost)); return values;
    }
};
// y[tokens][rows] = W x[tokens] in as few launches as the format allows. TQT's expert view reads the weights once per row of x in
// matvec_f32; on inputs rotated here once it reads them once per 8 rows (the same bits, tests/tqt_format.cu).
inline void matvec_f32_rows(const Mat & m, const __half * x, float * y, int tokens, cudaStream_t s) {
    if (tokens > 1 && m.fmt->has_matvec_f32_rot()) {
        Device<__half> xr(size_t(m.cols) * tokens);
        m.fmt->rot128_rows(x, xr.p, tokens, m.cols, s);
        m.fmt->matvec_f32_rot(m, xr.p, y, tokens, s);
        return;
    }
    const int step = std::min(tokens, m.fmt->max_exact_cols()); require(step > 0, "invalid native matvec width");
    for (int base = 0; base < tokens; base += step)
        m.fmt->matvec_f32(m, x + size_t(base) * m.cols, y + size_t(base) * m.rows, std::min(step, tokens - base), s);
}
// a device copy of v, handed over only once uploaded: a put inside a graph capture throws and leaves nothing behind for a
// cache to keep (Checkpoint::dense_device; tests/graph_capture_alloc.cpp)
template<class T> std::unique_ptr<Device<T>> device_copy(const std::vector<T> & v) {
    auto d = std::make_unique<Device<T>>(v.size()); d->put(v); return d;
}
inline void validate_round(const Device<__half> & actual, std::vector<float> expected, bool q8k, const std::string & name) {
    if (q8k) cpu_q8k_round(expected); else cpu_q8_round(expected);
    const auto output = actual.get();
    require(output.size() == expected.size(), "rounding validation shape differs");
    for (size_t j = 0; j < output.size(); ++j) {
        const __half h = __float2half_rn(expected[j]);
        if (__half2float(output[j]) != __half2float(h))
            throw std::runtime_error("GSQ device rounding differs: " + name + " index=" + std::to_string(j) +
                                     " cpu=" + std::to_string(__half2float(h)) +
                                     " gpu=" + std::to_string(__half2float(output[j])));
    }
}
