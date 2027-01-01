#pragma once
#include <functional>
#include "tqllm/options.hpp"
#include "tqllm/token_constraint.hpp"
#include "tqllm/tokenizer.hpp"
#include "tqllm/weight_view.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
namespace tqllm {
struct StateBlob;  // src/kv/conversation_state.hpp
struct MongrelKvVerifiedPage;  // src/core/mongrelkv.hpp
struct MongrelKvExportOptions;  // src/core/mongrelkv.hpp
struct WeightInfo { std::string name; uint8_t dtype; std::vector<uint64_t> shape; uint64_t offset; uint64_t bytes; };
struct LoadTimings {
    bool populated = false;
    double gguf_open_ms = 0.0;
    double file_read_ms = 0.0;
    double repack_ms = 0.0;
    double h2d_upload_ms = 0.0;
    double host_tier_init_ms = 0.0;
    double graph_setup_ms = 0.0;
    double total_load_ms = 0.0;
};
class Model {
public:
    // `slots` > 1: independent sequences sharing the weights (qwen35 GGUF + DFlash drafter), `context` positions each.
    Model(const std::string & weights, const std::string & tokenizer, uint32_t context, int slots = 1,
          const EngineOptions & options = {});
    ~Model();
    Model(Model &&) noexcept;
    Model & operator=(Model &&) noexcept;
    Model(const Model &) = delete;
    Model & operator=(const Model &) = delete;
    std::vector<uint32_t> generate(const std::vector<uint32_t> & prompt, uint32_t count);
    // Validation hook: runs the prompt and captures, for its last token, the hidden state after every layer
    // ([layers][hidden]; the last entry has the final norm applied, matching Hugging Face) and the logits.
    void capture(const std::vector<uint32_t> & prompt, std::vector<float> & hidden, std::vector<float> & logits);
    // One token at position `pos`; returns the greedy next token when `sample`, else 0 (no host sync).
    uint32_t forward(uint32_t token, uint32_t pos, bool sample);
    // Speculative decoding primitives (see Engine::verify / commit).
    void verify(const std::vector<uint32_t> & tokens, uint32_t pos, std::vector<uint32_t> & next);
    void commit(int accepted);
    // Device pointer to the last verify's logits, [n][vocab] FP32 (complete only after set_full_logits(true))
    const float * verify_logits() const;
    // Full int8-head logits; default off = empirical 4-bit shortlist + int8 candidate re-score.
    // Set before the first forward/verify call on a fresh model (captured graphs retain their head path).
    void set_full_logits(bool on);
    // The full-vocabulary logits the last spec_begin picked the active slot's first token from (logprobs); false when the
    // engine cannot give them. Call right after spec_begin.
    bool first_logits(std::vector<float> & out) const;
    // tqSense readouts (Engine::set_readouts / readout_logprobs): set before spec_begin, read right after it
    bool set_readouts(const std::vector<uint32_t> & pos, const std::vector<std::vector<uint32_t>> & ids);
    bool readout_logprobs(std::vector<std::vector<double>> & out);
    // A base matrix (GGUF tensor name) as the engine holds it on the device, read in place by another component (the tqSense
    // embedding mode); false when the engine keeps it in another form. Valid while the model lives.
    bool weight_view(const std::string & name, WeightView & out) const;
    // Greedy generation with MTP self-speculation; stats (optional, 5 values): steps, drafted, accepted, decode us, prefill us.
    std::vector<uint32_t> generate_spec(const std::vector<uint32_t> & prompt, uint32_t count, int draft,
                                        uint64_t * stats = nullptr);
    // Sampling for generate_spec: temperature 0 = greedy; top_k <= 16, top_p, seed.
    void set_sampling(float temperature, float top_p = 1.f, int top_k = 0, uint64_t seed = 0, float presence = 0.f);
    void set_penalties(float repeat = 1.f, float frequency = 0.f);  // after set_sampling: repeat (1 = off) / frequency penalty
    // Runtime LoRA (EngineOptions::lora): adapters loaded, and the active slot's scales for its next request (one per adapter)
    int lora_count() const;
    void set_lora(const std::vector<float> & scales);
    // after set_sampling: the active slot's next reply only takes tokens the constraint allows (tqllm/grammar.hpp); null: none
    bool supports_constraint() const;
    void set_constraint(std::shared_ptr<const TokenConstraint> constraint);
    void set_ignore_eos(bool on);  // decode to max_tokens through end-of-sequence tokens (fixed-length benchmarks)
    void set_first_token_hook(std::function<void()> hook);  // the next spec_begin calls it once its first token is picked
    void set_continuation(int phase);  // thinking budget: 1 phase 1, 2 phase 2 (continues phase 1), 0 neither (Engine::set_continuation)
    // Multi-slot: select_slot makes a slot active for the calls that follow (set_sampling included).
    int slots() const;
    uint32_t context() const;  // positions per slot (the memory fit may have halved the requested context)
    bool has_drafter() const;  // a DFlash2 drafter is loaded (-md)
    bool native_mtp() const;   // --mtp: the model's own MTP head drafts
    bool adaptive_depth() const;   // depth 0 to spec_begin: the engine picks each step's drafts
    std::string fit_note() const;  // what the memory fit chose instead of the defaults (KV, context, buffers), or empty
    std::string kernels() const;   // the kernel families the load picked (Inkling-2-Mini CUDA: experts / dense), or empty
    LoadTimings load_timings() const;
    bool prompt_cache_enabled() const;
    bool incremental() const;  // spec_begin / spec_advance / spec_finish available (chunked prefill), with or without a drafter
    bool has_chunked_prefill() const;
    bool available() const noexcept;  // false if the engine has lost its layer-split transport
    void select_slot(int slot);
    // Image embeddings for the next spec_begin on the active slot: prompt tokens [at, at + nx * ny) are placeholders;
    // emb: device FP32 [nx * ny][hidden_size()], complete when called (vision models, mmproj encoders).
    // Engines copy emb synchronously before returning, so callers may release emb immediately afterward.
    struct PromptImage {
        uint32_t at;
        int nx, ny;
        const float * emb;
        uint64_t key = 0;
    };
    void set_prompt_images(const std::vector<PromptImage> & images);
    // Device memory for the vision encoder before a request (Engine::lend_device_memory): expert banks released until
    // `bytes` are free (returns how many; 0 when enough was free), and rebuilt by return_device_memory (never throws).
    int lend_device_memory(size_t bytes);
    void return_device_memory() noexcept;
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int draft);
    void spec_prefill_begin(const std::vector<uint32_t> & prompt, uint32_t count, int draft);
    bool spec_prefill_step();
    bool spec_advance();  // one draft + verify step; false once done
    // Batched step: one verify pass over all listed slots (weights read once); done[i] = slot slots[i] finished.
    void spec_step(const std::vector<int> & slots, std::vector<char> & done);
    void spec_abort(int slot);  // a failed request: free the slot (Engine::spec_abort)
    std::vector<uint32_t> spec_finish(uint64_t * stats = nullptr);
    void spec_stop();  // the selected slot's answer ends at the tokens it has (a cancelled request; Engine::spec_stop)
    bool spec_cut(int slot) const;  // the engine ended this slot's answer early (out of K / V pages): finish_reason "length"
    // ids generated so far by a begun slot (streaming); a reference into the engine, valid until its next step / begin
    const std::vector<uint32_t> & spec_tokens(int slot = 0) const;
    // live speculative decoding counters (drafted, accepted) for a begun slot during decode
    void spec_live_stats(int slot, uint64_t & drafted, uint64_t & accepted) const;
    uint32_t prefix_reuse(int slot, const std::vector<uint32_t> & prompt) const;  // prompt tokens the slot would reuse
    uint32_t prefix_reuse(int slot, const std::vector<uint32_t> & prompt, const std::vector<PromptImage> & images) const;
    // prompt tokens the last begun request really reused; `forecast` (its prefix_reuse) when the engine does not report it
    uint32_t prompt_reused(uint32_t forecast) const;
    bool share_kept(int slot, const std::vector<uint32_t> & prompt);  // slot's kept prompt state lent to the park (Engine::share_kept)
    bool share_kept(int slot, const std::vector<uint32_t> & prompt, const std::vector<PromptImage> & images);
    // the slot's kept conversation state as a blob (nullptr: none / unsupported); import into an idle slot ("" or why not)
    std::unique_ptr<StateBlob> export_state(int slot);
    std::string import_state(int slot, const StateBlob & blob);
    // across boxes (engine thread only): the best kept state for a prompt as a copy; a fetched one into the park; drop after an ack
    std::unique_ptr<StateBlob> export_state_for(const std::vector<uint32_t> & prompt, const std::string & entity);
    std::string adopt_state(StateBlob blob);
    void release_state(uint64_t conv);
    // Mindfall MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) atomic injection into slot: "" on success, else fail-closed reason.
    struct MongrelKvCaps {
        bool supported = false;
        bool hybrid = false;
        std::string format;
        std::vector<uint32_t> attn_layers;
        std::vector<uint32_t> recr_layers;
    };
    bool supports_mongrel_kv() const;
    MongrelKvCaps mongrel_kv_capabilities() const;
    std::string inject_mongrel_kv(int slot, const MongrelKvVerifiedPage & page);
    std::string export_mongrel_kv(int slot, const std::vector<uint32_t> & tokens,
                                  const MongrelKvExportOptions & opts, std::vector<uint8_t> & out_bytes);
    void clear_mongrel_kv(int slot) noexcept;
    void set_cache_salt(int slot, const std::string & salt);
    // while idle: true when background engine work (expert preload / refills, --kv-compact) is waiting
    bool idle_pending() const;
    // while idle: run one bounded slice of background work (called when idle so request latency stays bounded)
    void drain_idle();
    // while idle: prefill what the slot's next prompt is expected to begin with (Engine::prefill_ahead); true: prefilled
    bool prefill_ahead(int slot, const std::vector<uint32_t> & prefix);
    // Drafter target features [P][nf * hidden] (BF16 bits) of every position of `tokens` (prefilled from 0); returns nf.
    int drafter_features(const std::vector<uint32_t> & tokens, std::vector<uint16_t> & feats);
    // Prefill tokens at positions [pos, pos + n) without the LM head (KV and recurrent state only); false: unsupported.
    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos);
    void synchronize();
    // --split layer, ranks > 0: make rank 0's engine calls until it stops (no HTTP server on these ranks)
    void follow();
    struct RankDevice {
        int rank = 0;
        std::string host;
        std::string bus;   // PCI bus ID (e.g. "0000:0B:00.0")
        std::string name;  // device name reported by the rank
        std::optional<uint32_t> layer_start, layer_end;
        uint64_t total_bytes = 0;
    };
    // multi-GPU ranks participating in this model (empty for single-GPU loads)
    std::vector<RankDevice> rank_devices() const;
    uint32_t layers() const;
    uint32_t hidden_size() const;
    uint32_t vocab_size() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
