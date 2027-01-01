#pragma once
// Internal per-architecture decode engine behind tqllm::Model.
#include <functional>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "tqllm/model.hpp"
#include "graph_plan.hpp"
#include "../core/state_blob.hpp"
#include "../core/mongrelkv.hpp"

namespace tqllm {

// Host byte channel between the ranks of a layer split (src/engine/lockstep.hpp drives it).
struct ByteChannel {
    virtual ~ByteChannel() = default;
    virtual void send(const void * p, size_t n) = 0;
    virtual void recv(void * p, size_t n) = 0;
    virtual bool alive() const noexcept { return true; }
    virtual void shutdown() noexcept {}
    virtual void mark_clean_stop() noexcept {}
};

// What a loaded engine reports about its memory, in bytes; 0: does not apply or unknown. The context fit (--fit) reads it.
struct EngineMemory {
    size_t kv_token = 0;         // K/V of one position, all slots
    size_t kv_host = 0;          // K/V in host memory (the --kv-host tail)
    size_t kv_device = 0;        // K/V in device memory (pool pages incl. granule rounding)
    size_t kv_round = 0;         // most device memory a host tail rounds up (mapping granules)
    size_t placed_head = 0;      // device bytes this load moved to host memory: LM head
    size_t placed_embed = 0;     // and token embeddings
    size_t placeable_head = 0;   // device bytes the int8 LM head would free in host memory (0: on host already)
    size_t placeable_embed = 0;  // and the token embeddings
    size_t dropped_tier = 0;     // host RAM planned for MoE experts that this load gave up: no device memory left for its overhead
};

// Optional abilities: an engine that has one inherits it and returns itself from the matching Engine function.
// Kept conversation states as blobs that only the same kind of engine reads (src/kv/conversation_state.hpp).
struct ConversationStates {
    // a slot's prompt-cache snapshot (the positions a next turn reuses); nullptr: nothing kept
    virtual std::unique_ptr<StateBlob> export_state(int slot) = 0;
    // that blob into an idle slot, so a request whose prompt starts with its tokens resumes there; "" when imported, else why not
    virtual std::string import_state(int slot, const StateBlob & blob) = 0;
    // Another box asks for the kept state that serves `prompt` best (an idle slot's or a parked one): a copy, this box keeps
    // its own until release_state; nullptr: none, or another entity's
    virtual std::unique_ptr<StateBlob> export_state_for(const std::vector<uint32_t> & prompt, const std::string & entity) = 0;
    // a state fetched from another box into this one's park (a request whose prompt starts with it resumes from there)
    virtual std::string adopt_state(StateBlob blob) = 0;
    // the fetching box confirmed the transfer: drop this box's parked copy of the conversation
    virtual void release_state(uint64_t conv) = 0;

protected:
    ~ConversationStates() = default;
};

// tqSense readouts: next-token log-probs at chosen prompt positions from one prefill, the head only at those rows.
struct Readouts {
    // for the next spec_begin; ids[i]: the candidates read at pos[i]. false: this load cannot (nothing is set)
    virtual bool set_readouts(const std::vector<uint32_t> & pos, const std::vector<std::vector<uint32_t>> & ids) = 0;
    // after that spec_begin: out[i][j] = log-softmax over the full vocabulary at pos[i], read at ids[i][j]
    virtual bool readout_logprobs(std::vector<std::vector<double>> & out) = 0;

protected:
    ~Readouts() = default;
};

// A prompt read in pieces, so that the server can run other requests' steps in between.
struct ChunkedPrefill {
    virtual void spec_prefill_begin(const std::vector<uint32_t> & prompt, uint32_t count, int drafts) = 0;  // as spec_begin
    virtual bool spec_prefill_step() = 0;  // reads one piece; false: the prompt is read and the first token is there

protected:
    ~ChunkedPrefill() = default;
};

// Runtime LoRA adapters (--lora).
struct LoraAdapters {
    virtual int lora_count() const = 0;  // adapters loaded
    // the scale of each for the active slot's next request (after select_slot; scales.size() == lora_count())
    virtual void set_lora(const std::vector<float> & scales) = 0;

protected:
    ~LoraAdapters() = default;
};

// A base matrix (GGUF tensor name) as the engine holds it on the device, for a reader that shares it (tqSense embeddings).
struct WeightViews {
    virtual bool weight_view(const std::string & name, WeightView & out) const = 0;

protected:
    ~WeightViews() = default;
};

// Device memory for work beside the engine between requests (the vision encoder's per-image buffers), from an engine that
// keeps expert banks.
struct MemoryLoans {
    // releases the least recently used banks until `bytes` are free; how many it released (0: enough was free, or no bank)
    virtual int lend_device_memory(size_t bytes) = 0;
    // rebuilds them with the experts they held; must not throw
    virtual void return_device_memory() noexcept = 0;

protected:
    ~MemoryLoans() = default;
};

// Optional fail-closed MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) hydration into an idle slot.
struct MongrelKvInjector {
    // Two-phase atomic hydration: returns "" on success, else a fail-closed reason without mutating live KV/recurrent state.
    virtual std::string inject_mongrel_kv(int slot, const MongrelKvVerifiedPage & page) = 0;
    // Prefill `tokens` and export a canonical MongrelKV binary page into `out_bytes`: "" on success, else error.
    virtual std::string export_mongrel_kv(int slot, const std::vector<uint32_t> & tokens,
                                          const MongrelKvExportOptions & opts, std::vector<uint8_t> & out_bytes) {
        (void) slot; (void) tokens; (void) opts; (void) out_bytes;
        return "mongrel_kv_unsupported_architecture: page export is not implemented for this engine";
    }
    // Release any injected prefix boundary / sparse-SWA mask and scrub slot isolation after request completion or abort.
    virtual void clear_mongrel_kv(int slot) noexcept = 0;
    // Record the active tenant/cache isolation salt for `slot` (used by prompt-park isolation).
    virtual void set_cache_salt(int slot, const std::string & salt) { (void) slot; (void) salt; }
    // Dynamically discovered capabilities (format + attention/recurrent layer indices) for /props.
    virtual MongrelKvCapabilities mongrel_kv_capabilities() const { return {}; }
    // Read-only GPU hydrated source cache counters (hits, misses, evictions, live entries/bytes).
    virtual MongrelKvGpuCacheStats mongrel_kv_gpu_cache_stats() const { return {}; }
    // Override per-engine GPU cache capacity/headroom limits (deterministic eviction/headroom tests).
    virtual void set_mongrel_kv_gpu_cache_limits(const MongrelKvGpuCacheLimits & limits) { (void) limits; }
    // One-shot test fault hook: 1 = fail next upload after partial device mutation (F2 rollback),
    // 2 = fail next GPU-cache hit (hit-failure eviction & fallback). Zero disables.
    virtual void inject_mongrel_kv_test_fault(int mode) { (void) mode; }

protected:
    ~MongrelKvInjector() = default;
};

struct Engine {
    virtual ~Engine() = default;
    virtual bool available() const noexcept { return true; }
    // set by an engine that is one rank of --split layer: Model wraps it in a LockstepEngine over this channel
    std::shared_ptr<ByteChannel> lockstep_channel; int lockstep_rank = 0;
    std::string note;  // what the load chose instead of the defaults or the asked mode (empty: none); Model::fit_note, /health
    LoadTimings load_timings{};
    virtual bool prompt_cache_enabled() const { return false; }
    // step / verify / commit / logits: the token-by-token path. Speculative-only engines (Metal) decode through
    // spec_begin / spec_advance and keep these defaults.
    // One token at `pos`. With `sample`, runs the LM head and returns the greedy next token (one host sync);
    // otherwise returns 0 without syncing. `capture` (validation only) receives the last-token hidden state after
    // every layer, [layers][hidden], the last entry after the final norm.
    virtual uint32_t step(uint32_t, uint32_t, bool, float *) { throw std::runtime_error("this engine decodes through spec_begin / spec_advance"); }
    // Speculative verify: runs `n` tokens (n <= 8) at positions pos, pos+1, ... in one pass and writes, for each, the
    // greedy next token to `next` (host). KV is written for all n; the recurrent state after each token is kept.
    // commit(k) then keeps the state after the first k tokens (1 <= k <= n); rejected KV entries are overwritten later.
    virtual void verify(const uint32_t *, int, uint32_t, uint32_t *) { throw std::runtime_error("this engine decodes through spec_begin / spec_advance"); }
    virtual void commit(int) { throw std::runtime_error("this engine decodes through spec_begin / spec_advance"); }
    // Greedy generation with MTP self-speculation (D draft tokens per step, D <= 7). Output equals the greedy decode
    // of the verify path. stats (optional): [0] = steps, [1] = drafted, [2] = accepted drafts, [3] = decode microseconds.
    virtual std::vector<uint32_t> generate_spec(const std::vector<uint32_t> & prompt, uint32_t count, int drafts, uint64_t * stats) {
        try {
            spec_begin(prompt, count, drafts);  // throws in an engine without it
            while (spec_advance()) {}
            return spec_finish(stats);
        } catch (...) {  // free the slot, as the server does; the active one of several is not known here
            if (slots() == 1) try { spec_abort(0); } catch (...) {}
            throw;
        }
    }
    // Sampling for generate_spec (temperature 0 = greedy): top-k <= 16 of the exact head logits, top-p, seed.
    // presence: subtracted from the logit of every candidate seen in the last kPresenceLastN output tokens
    // (OpenAI presence_penalty; breaks the phrase-level loops of long sampled thinking)
    // ignore_eos (OpenAI / vLLM / llama.cpp request field): decode to max_tokens through end-of-sequence tokens, for
    // fixed-length benchmarks. Engines that have no stop of their own ignore it.
    virtual void set_ignore_eos(bool) {}
    // a grammar on the active slot's next request (tqllm/token_constraint.hpp), greedy or sampled; null ends the last one
    virtual bool supports_constraint() const { return false; }
    virtual void set_constraint(std::shared_ptr<const TokenConstraint> c) {
        if (c) throw std::runtime_error("this engine has no grammar support");
    }
    // called on the engine thread as soon as the next spec_begin has picked the first output token (before its
    // remaining prefill work, e.g. the MTP catch-up), so a stream can send it; empty: none
    virtual void set_first_token_hook(std::function<void()>) {}
    // thinking budget (one request in two phases): 1 = phase 1, a continuation may follow; 2 = phase 2, its prompt is phase
    // 1's prompt + emitted text + the closing tag; 0 = neither, and a held phase 1 state is released
    virtual void set_continuation(int) {}
    // repeat (LM Studio / llama.cpp repeat_penalty, 1 = off) and frequency penalty for the active slot's next request, after
    // set_sampling; sampling only (temperature > 0). Engines without them keep the default no-op.
    virtual void set_penalties(float repeat, float frequency) { (void) repeat, (void) frequency; }
    virtual void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence = 0.f) {
        if (temperature > 0.f) throw std::runtime_error("sampling not supported for this model");
        (void) top_p, (void) top_k, (void) seed, (void) presence;
    }
    // Multi-slot serving: each slot holds one sequence (KV, recurrent state, drafter K/V, sampling). select_slot makes
    // a slot active for the calls that follow; spec_begin prefills it, spec_advance runs one draft + verify step
    // (false once done) and spec_finish returns the generated ids. generate_spec = begin + advance* + finish.
    virtual int slots() const { return 1; }
    // tensor-parallel followers (ranks > 0) mirror rank 0's forwards until stop_followers() on rank 0
    virtual void follow() { throw std::runtime_error("this engine has no tensor-parallel follower"); }
    virtual void stop_followers() {}
    virtual bool has_drafter() const { return false; }
    virtual bool native_mtp() const { return false; }  // --mtp drafts with the model's own nextn head
    virtual std::string kernels() const { return {}; }  // the kernel families the load picked (/health), or empty
    // spec_begin with depth 0 lets the engine choose each step's drafts from its own acceptance and step time; serving
    // then passes 0 unless --draft-max fixes the depth
    virtual bool adaptive_depth() const { return false; }
    virtual bool incremental() const { return false; }  // spec_begin / spec_advance work (chunked prefill), drafter or not
    virtual void select_slot(int s) {
        if (s != 0) throw std::runtime_error("this model has a single slot");
    }
    virtual void spec_begin(const std::vector<uint32_t> &, uint32_t, int) {
        throw std::runtime_error("incremental speculative decoding not supported for this model");
    }
    virtual bool spec_advance() { return false; }
    // a request in slot s failed (no spec_finish will follow): the slot stops counting as running; engines with
    // per-slot state drop it, since a failed step may have left it half written
    virtual void spec_abort(int s) { (void) s; }
    // Image embeddings for the next spec_begin on the active slot: prompt tokens [at, at + nx * ny) are the image's
    // placeholders; emb: device FP32 [nx * ny][hidden], row-major over the nx x ny grid, complete when called.
    // Engines copy emb synchronously before returning, so callers may release emb immediately afterward.
    // An empty list clears pending images without touching the cached prompt.
    using PromptImage = Model::PromptImage;
    virtual void set_prompt_images(const std::vector<PromptImage> & images) {
        if (!images.empty()) throw std::runtime_error("this model does not take images");
    }
    // Batched step over n slots (each begun with spec_begin): one verify pass for all of them; done[i] = finished.
    virtual void spec_step(const int *, int, bool *) {
        throw std::runtime_error("batched speculative decoding not supported for this model");
    }
    virtual std::vector<uint32_t> spec_finish(uint64_t *) { return {}; }
    // the current slot's answer ends at the tokens it has (a cancelled request): spec_finish then returns without decoding
    // to max_tokens. Engines without it decode the rest, as before.
    virtual void spec_stop() {}
    // slot s's answer was ended by the engine before end-of-sequence or max_tokens (out of K / V pages): "length", not "stop"
    virtual bool spec_cut(int) const { return false; }
    // slot's ids so far (streaming), by reference: valid until the slot's next step / begin
    virtual const std::vector<uint32_t> & spec_tokens(int) const { static const std::vector<uint32_t> none; return none; }
    // live speculative decoding counters (drafted, accepted) for slot s during active decode
    virtual void spec_live_stats(int, uint64_t & drafted, uint64_t & accepted) const { drafted = 0; accepted = 0; }
    // prompt tokens slot s would reuse from its previous request (0: none); the scheduler routes a request to the free
    // slot with the longest reuse
    virtual uint32_t prefix_reuse(int, const std::vector<uint32_t> &) const { return 0; }
    virtual uint32_t prefix_reuse(int s, const std::vector<uint32_t> & p, const std::vector<PromptImage> & images) const {
        return images.empty() ? prefix_reuse(s, p) : 0;
    }
    // prompt tokens the last spec_begin / spec_prefill_begin really took from a kept state; -1: not reported. prefix_reuse
    // is the forecast: an engine that can still read the whole prompt again after it (no memory to grow the kept K/V)
    // reports here.
    virtual int64_t prompt_reused() const { return -1; }
    // The active slot (after select_slot) lends a copy of its kept prompt state that covers most of `prompt` to the park,
    // where every slot can resume from it and it stays for the next (tqserve share_source). false: nothing kept, or no park.
    virtual bool share_kept(const std::vector<uint32_t> & prompt) { (void) prompt; return false; }
    virtual bool share_kept(const std::vector<uint32_t> & prompt, const std::vector<PromptImage> & images) {
        return images.empty() ? share_kept(prompt) : false;
    }
    // While idle: true when background engine work (incremental full-bank expert preloading, K/V compaction) is waiting.
    // Two rules. The caller holds what guards drain_idle(): tqserve's generation lock, or it is the scheduler's thread; the
    // answer may read state that a slice writes. And an engine whose next slice cannot get on (no memory to take a loan back)
    // answers false until that changes: the caller runs slices for as long as this is true.
    virtual bool idle_pending() const { return false; }
    // While idle: issue one bounded slice of background work (expert refills, incremental preload, one K/V block to compact).
    virtual void drain_idle() {}
    // True when drain_idle() runs a cross-rank collective so a follower exception must close the split link
    // instead of being treated as a recoverable rank-local error.
    virtual bool drain_idle_collective() const noexcept { return false; }
    // While idle: `prefix` is what the slot's next prompt is expected to begin with (its last prompt plus the reply as the
    // client returns it). An engine that kept the last prompt's state may prefill the rest of the prefix now, so a next
    // prompt that does begin with it starts sooner; any other next prompt is served as if this was never called.
    // true: prefilled.
    virtual bool prefill_ahead(int, const std::vector<uint32_t> &) { return false; }
    // DFlash drafter training data: prefill `tokens` from position 0 and return the drafter's target features
    // [P][nf * hidden] (raw BF16 bits) of every position; returns nf (0: no drafter loaded)
    virtual int drafter_features(const std::vector<uint32_t> &, std::vector<uint16_t> &) { return 0; }
    // Chunked prefill of tokens at positions [pos, pos + n) with no LM head (KV and recurrent state only); false: unsupported.
    virtual bool prefill_state(const std::vector<uint32_t> &, uint32_t) { return false; }
    virtual ConversationStates * conversation_states() { return nullptr; }  // nullptr: not supported
    virtual MongrelKvInjector * mongrel_kv_injector() { return nullptr; }   // nullptr: unsupported architecture
    virtual const float * logits() const { return nullptr; }  // device, [vocab] FP32, valid after a sampling step
    virtual const float * verify_logits() const { return nullptr; }  // device, [n][vocab] FP32 of the last verify
    virtual void set_full_logits(bool) {}  // verify computes every logit (int8 head) instead of the two-stage top-16
    // the full-vocabulary logits (FP32) the last spec_begin picked its first token from, copied to the host; false when the
    // engine does not have them (a shortlist head, or a drafter / MTP head ran after them). Engine thread, right after
    // spec_begin (a later step overwrites them).
    virtual bool first_logits(std::vector<float> & out) const { (void) out; return false; }
    // Read-only CUDA graph runner counters (warmups, captures, replays, evictions, invalidations);
    // returns false for engines that do not use GraphRunner.
    virtual bool graph_stats(GraphStats & out) const { (void) out; return false; }
    // Run one-token steps without CUDA graphs (tests compare both ways); false: the engine has no such switch.
    virtual bool set_step_graphs(bool on) { (void) on; return false; }
    virtual Readouts * readouts() { return nullptr; }  // nullptr: not supported
    virtual ChunkedPrefill * chunked_prefill() { return nullptr; }  // nullptr: spec_begin reads the whole prompt
    virtual MemoryLoans * memory_loans() { return nullptr; }  // nullptr: nothing to lend
    virtual LoraAdapters * lora() { return nullptr; }         // nullptr: no runtime LoRA
    virtual const WeightViews * weight_views() const { return nullptr; }
    virtual void synchronize() = 0;
    virtual std::vector<Model::RankDevice> rank_devices() const { return {}; }
    virtual uint32_t layers() const = 0;
    virtual uint32_t hidden() const = 0;
    virtual uint32_t vocab() const = 0;
    virtual uint32_t eos() const = 0;
    virtual uint32_t context() const = 0;
    virtual EngineMemory memory_report() const { return {}; }
};

// Qwen3.5 dense hybrid (Gated DeltaNet + gated attention), BF16 weights read from safetensors in `dir`.
// `slots` sequences share the weights; each gets `context` positions.
// GLM-5.3-Flash (GGUF arch glm5-next / glm5next), src/models/glm/glm5next/glm5next.cpp; split GGUFs open from any shard
bool is_glm5next_gguf(const std::string & path);
bool is_minimax_gguf(const std::string & path);
bool is_nemotron_h_gguf(const std::string & path);
// Nemotron-H / Nemotron-H MoE (Mamba-2 + MoE + NoPE GQA + Dense MLP), src/models/nemotron/nemotron_h
std::unique_ptr<Engine> make_nemotron_h_engine(const std::string & path, const std::string & tokenizer, uint32_t context,
                                               int slots = 1, const EngineOptions & options = {});
// Inkling-2-Mini (HF folder, Inkling2LoopForConditionalGeneration), src/models/inkling2/loop; MTP from mtp.safetensors
std::unique_ptr<Engine> make_inkling2_engine(const std::string & dir, uint32_t context, bool mtp, bool exact = true, const std::string & draft_model = {},
                                            int expert_kernels = -1, int slots = 1, bool turn_fast = false,
                                            bool self_spec = false, const std::string & self_draft_adapter = {});
// Nanbeige4.x (HF folder, NanbeigeForCausalLM), src/models/nanbeige/nanbeige4; BF16, one slot
std::unique_ptr<Engine> make_nanbeige_engine(const std::string & path, const std::string & tokenizer, uint32_t context);
// Muse family (GGUF arch muse-glimmer / muse-spark), src/models/muse/glimmer; BF16/FP16/TQT/FQ4/NVFP4 dense path, --np slots
// embed_host: -1 = auto (RAM when VRAM is short on discrete cards), 0 = GPU VRAM, 1 = mapped host RAM
bool is_muse_gguf(const std::string & path);
struct MuseLoadOptions {
    int qsa_from = 0;           // --qsa-from N: muse_qsa.hpp
    bool tree = true;           // --no-tree: false
    bool prompt_cache = false;  // --prompt-cache
    size_t image_bytes = 0;     // --mmproj: working memory of the largest image (EngineOptions::image_bytes)
    bool exact = true;          // --exact on|strict: true, --exact off: false
    bool exact_strict = false;  // --exact strict: refuse automatic lossy KV downgrade
    int prefill_int8 = -1;      // --prefill-int8 auto|off|on (-1/0/1)
    int prefill_fp8 = -1;       // --prefill-fp8 auto|off|on (-1/0/1)
};
std::unique_ptr<Engine> make_muse_engine(const std::string & path, const std::string & tokenizer, uint32_t context,
                                         const std::string & draft = {}, const std::string & kv_format = {},
                                         bool split_layers = false, const std::vector<uint32_t> & split_at = {},
                                         bool split_tp = false, int slots = 1, int embed_host = -1,
                                         const MuseLoadOptions & load = {});
// tensor parallelism over linked boxes: world ranks, rank 0 at peer:port (rank 0 listens there for the others)
struct TpConfig { int rank = 0, world = 1; std::string peer; int port = 29600; };
// draft: a DFlash2 GGUF (-md); slots: --np; tp: tensor parallel over boxes (rank 0 serves, rank 1 runs glm-gpu --tp-rank 1)
std::unique_ptr<Engine> make_glm5next_engine(const std::string & path, uint32_t context, const std::string & draft = {}, int slots = 1,
                                             const TpConfig & tp = {});
std::unique_ptr<Engine> make_minimax_engine(const std::string & path, uint32_t context, const std::string & draft = "",
                                            const std::string & tokenizer = "", const TpConfig & tp = {},
                                            const std::string & hot_map = "",  // routing counts: preload the hot experts
                                            const std::string & draft_vocab = "");  // --draft-vocab: the DSpark head over a token subset
class TpComm;
// --split layer: one rank of a layer split (one process per GPU, NCCL between them); loads and runs only its own layers.
// The backend wraps it in a LockstepEngine (src/engine/lockstep.hpp): rank 0 serves, the others run follow().
std::unique_ptr<Engine> make_qwen35_split_engine(const std::string & path, const std::string & tokenizer, uint32_t context,
                                                 int slots, const EngineOptions & options, std::shared_ptr<TpComm> tp);
// what --split layer sizes the ranks by: each layer's device bytes at this context (weights, K/V or recurrent state) and
// the bytes every rank holds besides its layers (embedding, head, drafter, buffers)
void qwen35_split_costs(const std::string & path, uint32_t context, int slots, const EngineOptions & options,
                        std::vector<uint64_t> & cost, uint64_t & fixed);
std::unique_ptr<Engine> make_qwen35_engine(const std::string & dir, const std::string & tokenizer, uint32_t context,
                                           int slots = 1, const EngineOptions & options = {});

} // namespace tqllm
