#pragma once
// Flash-Next behind the tqllm Engine interface (tqserve). The model is a manifest file NAME.tqfn of key=value lines:
//   gguf=<shard> (one line per shard, in order), mtp=<MTP gguf>, experts=<packed experts>, draft_vocab=<file>,
//   optional overrides: slots=N|auto (default auto: sized from the device), budget_gb (fixed slots only), drafts=3,
//   chunk (--prefill-chunk wins), gsq_rco=1, layer_slots=<per-layer routing plan, scaled to the slots>
// Pilot only: hot_map=<int32 map>, cold_slots=16, cold_host_mb=3072, cold_readers=0; no packed bank or pruning.
// One slot, greedy MTP speculative decoding (exact: tokens identical to plain greedy). A fresh DecodeModel per request
// resets the recurrent, PLE, attention and MTP state (--prompt-cache on: kept, see SlotState::snap_); the
// expert caches persist across requests.
#include "fn_model.hpp"
#include "bank_owner.hpp"
#include "conversation_state.hpp"
#include <array>
#include "dflash2_drafter.hpp"
#include "engine.hpp"
#include "decode_rules.hpp"
#include "memory_plan.hpp"
#include "reply_step.hpp"
#include "cold_expert_store.hpp"
#include "cold_expert_memo.hpp"
#include "expert_read_pool.hpp"
#include "expert_fetch_queue.hpp"
#include "fn_host_tier.hpp"
#include "host_staging.hpp"
#if TQLLM_ENABLE_MONGRELKV
#include "mongrelkv_cache.hpp"
#endif
#include "core/pinned_host.hpp"
#include <atomic>
#include <list>
#include <thread>

namespace tqllm::flashnext {
using ColdFetchQueue=ExpertFetchQueue<std::array<ExpertPayload,3>>;
struct FnServe {
    std::vector<std::string> ggufs; std::string mtp, experts, draft_vocab, hot_map_path, cold_store_path;
    std::string dflash;  // manifest dflash=: the DFlash2 drafter GGUF (one sequence drafts with it; several use MTP)
    std::unique_ptr<tqllm::Dflash2Drafter> drafter; std::unique_ptr<Device<__nv_bfloat16>> dfl_feat; size_t dfl_feat_rows = 0;
    int * dfl_h_ids = nullptr; size_t dfl_h_ids_cap = 0;
    int * dfl_d_ids = nullptr; size_t dfl_d_ids_cap = 0;
    cudaEvent_t dfl_ids_h2d_done = nullptr, dfl_ids_kern_done = nullptr;
    void release_dfl_ids() noexcept {
        if (dfl_ids_kern_done) { (void) cudaEventSynchronize(dfl_ids_kern_done); (void) cudaEventDestroy(dfl_ids_kern_done); dfl_ids_kern_done = nullptr; }
        if (dfl_ids_h2d_done) { (void) cudaEventSynchronize(dfl_ids_h2d_done); (void) cudaEventDestroy(dfl_ids_h2d_done); dfl_ids_h2d_done = nullptr; }
        if (dfl_d_ids) { (void) cudaFree(dfl_d_ids); dfl_d_ids = nullptr; dfl_d_ids_cap = 0; }
        if (dfl_h_ids) { (void) cudaFreeHost(dfl_h_ids); dfl_h_ids = nullptr; dfl_h_ids_cap = 0; }
    }
#if TQLLM_ENABLE_MONGRELKV
    struct MkQsaGpuSlab {
        uint32_t layer_id = 0;
        size_t k_bytes = 0;
        size_t v_bytes = 0;
        std::unique_ptr<Device<uint16_t>> k;
        std::unique_ptr<Device<uint16_t>> v;
        bool has_indexer = false;
        int normalized_blocks = 0;
        bool pass_pooled = false;
        bool pass_normalized = false;
        std::vector<float> idx_raw_host;
        std::vector<float> idx_pooled_host;
    };
    struct MkGdnGpuSlab {
        uint32_t layer_id = 0;
        size_t state_bytes = 0;
        size_t conv_bytes = 0;
        std::unique_ptr<Device<float>> state;
        std::unique_ptr<Device<float>> conv;
    };
    struct MkGpuCacheEntry {
        tqllm::MongrelKvGpuCacheKey key;
        int n_pos = 0;
        std::vector<uint32_t> tok_hist;
        std::vector<MkQsaGpuSlab> qsa;
        std::vector<MkGdnGpuSlab> gdn;
        bool has_ple = false;
        uint32_t ple_index = 0;
        size_t ple_bytes = 0;
        std::unique_ptr<Device<float>> ple_conv;
        size_t total_device_bytes = 0;
    };
    tqllm::StripedCopy mk_upload_;
    std::list<MkGpuCacheEntry> mk_gpu_cache_;
    size_t mk_gpu_cache_bytes_ = 0;
    tqllm::MongrelKvGpuCacheLimits mk_gpu_cache_limits_{
        tqllm::kMongrelKvGpuCacheMaxEntries, tqllm::kMongrelKvGpuCacheMaxBytes, tqllm::kMongrelKvGpuCacheMinFreeBytes};
    tqllm::MongrelKvGpuCacheStats mk_gpu_cache_stats_{};
    int mk_test_fault_ = 0;
#endif
    struct LastPlanDiag {
        bool planned = false;
        bool from_budget = false;
        size_t room = 0;
        size_t have = 0;
        int chunk = 0;
        int block = 0;
        size_t raw_plan_need = 0;
        size_t ledger_plan_need = 0;
        size_t sized_context_bytes = 0;
        int trunk_kv_cap = 0;
        int mtp_kv_cap = 0;
        int mtp_kv_alloc_rows = 0;
        int mtp_qsa_cap = 0;
        size_t prompt_emb_floats = 0;
    };
    LastPlanDiag last_plan_diag_{};
    ~FnServe() {
#if TQLLM_ENABLE_MONGRELKV
        mk_gpu_cache_.clear();
        mk_gpu_cache_bytes_ = 0;
        mk_upload_.reset();
#endif
        release_dfl_ids();
    }
    std::string layer_slots;  // manifest layer_slots=: per-layer expert slots when no experts file carries a .slots plan
    std::string loop_adapter; int loop_passes = 0; float loop_cd_omega = -1.f; bool self_spec = false;
    std::unique_ptr<ColdExpertStore> cold_store;
    bool cold_fast = false, cold_reclaim_hot = false, cold_mmap = false, cold_streaming = false;
    int cold_overlap = 0;
    int cold_readers = 0,cold_prefetch_k=0;
    std::unique_ptr<ColdFetchQueue> cold_fetch_queue;
    std::unique_ptr<ExpertReadPool> cold_read_pool;
    std::vector<int32_t> hot_map; int cold_slots = 16, hot_slots = 0;
    std::unique_ptr<MixedExpertCache> cold_cache;
    ColdExpertMemo cold_host{size_t(3) << 30};
    int slots = 176, drafts = 3, chunk = 8; double budget_gb = 18; bool gsq_rco = true, slots_auto = false;
    std::vector<std::string> arg_store; std::vector<char *> argv;
    std::unique_ptr<Fixtures> fixtures; std::unique_ptr<Checkpoint> cp;
    std::unique_ptr<MixedExpertCache> cache, mtp_cache; PackedExperts packed; char * mtp_packed = nullptr; size_t mtp_block = 0;
    bool expert_banks_tiled_in_place = false;
    ScratchArena arena; size_t arena_prefill = 0, arena_decode = 0; int kv_capacity_full = 0;
    tqllm::flashnext::MemShape mem_shape;  // the attention shape, for a request's K/V bytes at its start (several sequences)
    tqllm::flashnext::MemRun mem_run;      // start-up run parameters kept for unified shrink checks (memory_plan.hpp)
    size_t seq_fixed = 0;  // several sequences: fixed non-KV state measured beside probe K/V at load (extra_sequence_fixed_bytes)
    size_t state_full = 0; int state_tokens = 0;  // one sequence's full-context state (context_keep) and its token count
    size_t plan_budget = 0;  // free + bank bytes after the warm-up (pool trimmed, 256 MB steps): a prompt length always plans the same chunk / block
    size_t mtp_bank_bytes = 0;  // the MTP expert bank's device bytes at start (the plan's catch-up term and a multi-chunk prompt's room)
    float * res_host = nullptr; size_t res_host_cap = 0;  // pinned prompt residuals of a multi-chunk prefill (one prefill at a time)
    // experts read from the GGUF on demand: the pinned host tier under the banks (decode_rules.hpp host_tier_blocks)
    std::unique_ptr<tqllm::flashnext::TierLoader> tier_loader; std::unique_ptr<tqllm::HostExpertTier> tier; char * tier_mem = nullptr;
    uint64_t tier_rows_per_token = 0, tier_kv_per_token = 0, tier_ring_half = 0;  // ring: one half of the prefill stream ring at full size  // a prompt's host bytes per token (decode_rules.hpp prompt_host_bytes)
    tqllm::ChunkLimit tier_limit; uint64_t tier_need = 0; int tier_fixed = 0;  // what the system refused so far; the running request's need; the chunks of the tier's own size
    bool tier_idle_attached = false;  // true after an idle attach climbed toward the pin cap, cleared on detach / give-back
    std::vector<char> tier_owned;  // layers held by the host tier on this rank
    std::unique_ptr<tqllm::PinnedGiver> tier_giver; std::atomic<std::thread::id> tier_thread{};  // the thread in the engine now (ep_lock): only it takes chunks from the tier
    static uint64_t host_available();  // host RAM available now
    bool tier_settled(uint64_t need);  // fit_tier(need, false) would change nothing; `need` is then the running request's
    uint64_t fit_tier(uint64_t need, bool attach = false);  // the tier's elastic chunks to the RAM available (host_expert_tier.hpp fit_tier_chunks); returns what is available then
};
class FlashNextEngine final : public tqllm::Engine, public tqllm::ConversationStates, public tqllm::MemoryLoans, public tqllm::MongrelKvInjector {
    FnServe f_; uint32_t context_;
    const char * vision_mode_error() const;
    const char * vision_model_error() const;
    std::vector<tqllm::flashnext::CopyHistoryEntry> copy_history_;  // the last requests' prompt + output, latest last (copy drafts)
    // one sequence per slot (KV, recurrent and MTP state, sampling); weights, expert caches and scratch are shared
    struct SlotState {
        std::unique_ptr<DecodeModel> model_; std::unique_ptr<Device<float>> prompt_res_;
        std::unique_ptr<tqllm::BankLedger> ledger_;  // this request's borrowed expert banks
        std::shared_ptr<tqllm::BorrowedExperts> borrowed_;
        tqllm::ExpertCacheStats stats_at_decode_{}, mtp_stats_at_decode_{};  // TQLLM_DEBUG=mem: cache counters when the decode of this request began
        ExpertCacheStats cold_at_decode_{};
        ColdExpertStore::Stats cold_store_at_decode_{};
        ColdFetchQueue::Stats cold_fetch_at_decode_{};
        size_t plan_catchup_bytes_ = 0;             // the plan's catch-up peak: what an overlapped refill must leave free
        size_t refill_wait_free_ = 0;               // free bytes when refill stalled on pending MTP (retry once free grows)
        bool refilled_ = false;                     // this request's prefill borrowed banks and the refill brought them back
        uint64_t last_step_misses_ = 0;             // expert misses on the previous decode step (gates single-card overlap drip)
        tqllm::flashnext::DrafterPick pick_{};                      // one sequence with a DFlash2 drafter: which drafter drafts (decode_rules)
        tqllm::flashnext::DflashCutState dcut_{};                   // cost-aware adaptive verify cutoff for DFlash2
        tqllm::flashnext::LiveDraftWindow live_drafts_{};           // trims verify block width when cache misses spike
        // per request: offered_ drafts, taken_[m] the steps that kept m tokens (LEDGER decode steps)
        std::vector<int> ctx_; tqllm::flashnext::CopyIndex ctx_index_; size_t plen_ = 0; uint64_t copied_ = 0; float copy_rate_ = 1.f; bool allow_wide_copy_ = true;  // prompt + output so far (copy drafts), steps that verified a copy
        std::vector<int> out_; mutable std::vector<uint32_t> out_view_; int generate_ = 0, d1_ = 0; bool done_ = true; uint64_t steps_ = 0, toks_ = 0, offered_ = 0; std::array<uint64_t, 17> taken_{}; uint64_t prefill_us_ = 0, decode_us_ = 0;
        std::chrono::steady_clock::time_point t_begin_, t_decode_;
        float temp_ = 0.f, top_p_ = 1.f; int top_k_ = 0; std::mt19937_64 rng_{1};
        // presence penalty (OpenAI presence_penalty, sampling only): subtracted from the logit of every token in the
        // penalty window of the output (TQFN_PRESENCE_LASTN, default 64; 0 = the whole output, as vLLM / OpenAI);
        // pen_seen_ marks the tokens of out_[0, pen_upto_) for the whole-output window
        float presence_ = 0.f; std::vector<uint8_t> pen_seen_; size_t pen_upto_ = 0; uint64_t loop_breaks_ = 0; bool loop_breaks_reported_ = false;  // TQFN_LOOP_BREAK interventions (this request)
        // a grammar on the reply (Engine::set_constraint): con_next_ waits for spec_begin, which takes it (a start without one
        // has none); con_from_ as the reply starts, con_ after out_[0, con_upto_)
        std::shared_ptr<const tqllm::TokenConstraint> con_next_, con_from_; std::unique_ptr<tqllm::TokenConstraint> con_; size_t con_upto_ = 0;
        std::string con_error_;  // a batched step could not go on under the grammar: spec_finish throws it
        // sampled requests: Gumbel noise keyed by (seed_, output index) for the target's draw and the coupled draft pick;
        // loose_draws_ numbers the draws made without an output index (their own keys, above every output index)
        uint64_t seed_ = 0x9e3779b97f4a7c15ull; uint32_t loose_draws_ = 0;
        // --prompt-cache on: the model stays after its request; snap_ = a prompt position (kTail before the end of the
        // prompt in seq_) whose recurrent conv / state and PLE history rows were copied during the prefill, so a prompt
        // that starts with seq_[0, snap_] prefills only from snap_ (an agent's next turn: earlier turns + new message)
        // live_ (one slot): the position the finished request's own state ended at (seq_ = prompt ++ output); a next turn
        // that repeats seq_[0, live_] reads only its new part, without a restore (reusable_from)
        // snap_rows_: the step size that read [snap_, end) when the snapshot was taken (0: the chunk); a restore reads alike
        // chat_: the last prompt was a chat prompt (turn chunks): its state is kept at its last message start only, never at
        // live_ (decode steps read the reply, a cold read reads it as a chunk)
        std::vector<int> seq_; int snap_ = 0, live_ = 0, snap_rows_ = 0; bool chat_ = false;
        std::vector<tqllm::ImageSpanKey> imgs_;
        bool serving_ = false;  // a request is in this slot (spec_begin .. spec_finish / spec_abort): --split experts rank 1 is not idle
        uint64_t last_used_ = 0;
        // thinking budget phase 1 (set_continuation(1)): its own state ends at held_ (held_seq_ = prompt ++ output), kept
        // for phase 2 with the prompt cache on or off (continuation_reuse); phase 2's start or set_continuation(0) ends it
        std::vector<int> held_seq_; int held_ = 0;
        std::vector<std::unique_ptr<Device<float>>> snap_state_, snap_conv_, snap_ple_;
        // prefill_ahead (one slot, turn chunks): the state at the generation prompt stays as alt_ while the snapshot moves
        // to the end of the answer as the client is expected to send it back; a next prompt that differs there (the client
        // sent the reasoning back, or the same prompt again) resumes from alt_
        std::vector<int> alt_seq_; int alt_snap_ = 0; bool stash_ = false;
        std::vector<tqllm::ImageSpanKey> alt_imgs_;
        std::vector<std::unique_ptr<Device<float>>> alt_state_, alt_conv_, alt_ple_;
        // the bytes a kept state holds on the device (TQLLM_DEBUG=mem request start), and the snapshot dropped
        static size_t kept_bytes(const std::vector<std::unique_ptr<Device<float>>> & v) {
            size_t b = 0; for (const auto & d : v) if (d) b += d->count * sizeof(float); return b;
        }
        void drop_snapshot() { snap_state_.clear(); snap_conv_.clear(); snap_ple_.clear(); }
        void swap_alt() { std::swap(seq_, alt_seq_); std::swap(imgs_, alt_imgs_); std::swap(snap_, alt_snap_); snap_state_.swap(alt_state_); snap_conv_.swap(alt_conv_); snap_ple_.swap(alt_ple_); }
        void drop_alt() { alt_seq_.clear(); alt_imgs_.clear(); alt_snap_ = 0; alt_state_.clear(); alt_conv_.clear(); alt_ple_.clear(); }
        // turn chunks: the state at the last chunk-grid boundary inside the kept message (turn_grid_kept_at), so the same
        // message with more text in it resumes there instead of reading afresh; valid while the K/V below it is unchanged
        std::vector<int> grid_seq_; int grid_snap_ = 0;
        std::vector<tqllm::ImageSpanKey> grid_imgs_;
        std::vector<std::unique_ptr<Device<float>>> grid_state_, grid_conv_, grid_ple_;
        void swap_grid() { std::swap(seq_, grid_seq_); std::swap(imgs_, grid_imgs_); std::swap(snap_, grid_snap_); snap_state_.swap(grid_state_); snap_conv_.swap(grid_conv_); snap_ple_.swap(grid_ple_); }
        void drop_grid() { grid_seq_.clear(); grid_imgs_.clear(); grid_snap_ = 0; grid_state_.clear(); grid_conv_.clear(); grid_ple_.clear(); }
        // and at the message's last selection-block boundary inside a grid chunk (turn_block_kept_at), taken mid-chunk
        std::vector<int> block_seq_; int block_snap_ = 0;
        std::vector<tqllm::ImageSpanKey> block_imgs_;
        std::vector<std::unique_ptr<Device<float>>> block_state_, block_conv_, block_ple_;
        void swap_block() { std::swap(seq_, block_seq_); std::swap(imgs_, block_imgs_); std::swap(snap_, block_snap_); snap_state_.swap(block_state_); snap_conv_.swap(block_conv_); snap_ple_.swap(block_ple_); }
        void drop_block() { block_seq_.clear(); block_imgs_.clear(); block_snap_ = 0; block_state_.clear(); block_conv_.clear(); block_ple_.clear(); }
        uint64_t conv_ = 0;  // the conversation this slot's kept state belongs to (0: none)
        // Every rank keeps the geometry; the trunk input and MTP ranks also keep the host embedding rows.
        struct PendingImages { std::vector<tqllm::ImageSpanKey> spans; std::vector<float> emb; };
        PendingImages img_pending_;
        int req_drafts_ = 0;
        bool mk_no_spec_ = false;
        int mk_mtp_floor_ = 0;
        std::string cache_salt_;
        tqllm::MongrelKvSpecGuard mk_guard_;
        std::vector<uint32_t> mk_tok_hist_;
    };
    // prompts that are not chat prompts keep their state kTail before the end. Such a reused prompt is not byte-identical
    // to an uncached one at any tail (10de944a: 256, both chunks layer-major, still differed): the prefill kernels are not
    // chunk-size invariant. Chat prompts prefill in turn chunks instead (decode_rules.hpp turn_starts) and are exact.
    static constexpr int kTail = 64;
    bool caching() const { return tqllm::flashnext::prompt_cache_keeps(f_.cp->run.prompt_cache, slots_.size()); }
    // turn chunks: the prompt cache is on and the chat template's message-start token is known
    bool turns() const { return caching() && f_.cp->run.im_start != ~0u; }
    // conversations moving between slots, the park and other boxes: any slot count (with one slot, clients that take turns
    // on it keep their conversations in the park; it was several slots only, and every turn of two alternating clients read
    // its whole prompt again: Qwen4-35B-A3B, 21K / 29K-token agents on one slot, 8.8-12 s per turn)
    bool sharing() const { return caching(); }
    static int reuse(const SlotState & s, const std::vector<uint32_t> & prompt,
                     const std::vector<tqllm::ImageSpanKey> & cur_imgs = {}) {  // prompt tokens [0, live_ or snap_) are reusable
        return s.model_ ? std::max(reusable_from(s.seq_, s.imgs_, s.live_, s.snap_, prompt, cur_imgs),
                                   reusable_prefix(s.alt_seq_, s.alt_imgs_, s.alt_snap_, prompt, cur_imgs))
                        : 0;
    }
    // an image prompt's embedding rows and M-RoPE table into its fresh sequence (fn_engine_prefill.cpp)
    void attach_images(DecodeModel & m, SlotState::PendingImages & images, const std::vector<uint32_t> & prompt);
    void take_snapshot(SlotState & s);   // copy the recurrent and PLE state at the current position
    // the same into the grid (which 0, turn_grid_kept_at) or block (1, turn_block_kept_at) state: every layer (-1) or one
    void take_kept(SlotState & s, int which, int layer);
    // --prompt-cache: the kept sequence's K/V capacity grown to `rows` with its state (kept_sequence_rows); false when the
    // memory does not hold it (the state may be partly grown then: the caller drops it)
    // lend: a long prompt follows (its plan borrows banks): what is short comes from whole banks lent to that prompt
    // (banks(): refilled with the others after it) instead of banks rebuilt smaller first (RTX 3090 split, 64K after
    // 32K: 8 banks rebuilt in 1.3 s, then 12 lent to the prompt anyway)
    bool grow_kept(DecodeModel & m, size_t rows, bool lend = false, size_t mtp_rows = 0);
    bool grow_reply(SlotState & sl);  // TQFN_KV_GROW_REPLY: map the reply's next rows before a step needs them
    // every loan, shrink and regrow of the trunk's expert banks goes through it: it marks the recorded graphs stale
    tqllm::BankOwner & banks();
    std::unique_ptr<tqllm::BankOwner> banks_;
    bool banks_lent() const { return banks_ && !banks_->lent().empty(); }
    // the vision encoder's buffers before a request: least recently used banks lent (banks()) until `bytes` are free;
    // return_device_memory refills them at once. One that is not returned is refilled by the next prefill (adopted by its
    // plan, or by refill_borrowed), as grow_kept's are.
    tqllm::MemoryLoans * memory_loans() override { return this; }
    int lend_device_memory(size_t bytes) override;
    void return_device_memory() noexcept override;
    void restore_snapshot(SlotState & s, int p);  // back to position p (= snap_): recurrent / PLE state copied back, K/V and history cut
    // TQLLM_DEBUG=pc_verify: after a restore, prefill [0, p) into a fresh sequence (64-token steps) and print how far each
    // restored state buffer is from it (relative rms; a wrong buffer is ~1, rounding ~1e-3)
    void pc_verify(const std::vector<int> & ids, int p);
    // the slot's kept state (snap_) as a conversation state blob, and back into an idle slot (fn_state_io.cpp)
    std::string state_layout(int p) const;
    size_t export_bytes(const SlotState & s) const;
    std::unique_ptr<StateBlob> export_from(SlotState & s, bool consume_slot = false);
    // rows: the K/V capacity of the imported sequence (0: the kept position plus room for a next turn, cached_sequence_rows);
    // not the slot context: a full context's K/V for one imported state took ~3 GB on a 24 GB card
    std::string import_into(SlotState & s, const StateBlob & b, size_t rows = 0, tqllm::StateBlob * consume_blob = nullptr);
    // kept states parked outside the slots (ConversationStateStore "local", the prompt park's rules + a byte budget): a slot
    // a new conversation takes parks its kept state; a follow-up resumes from the park in whichever slot it gets
    std::unique_ptr<tqllm::ConversationStateStore> park_; uint64_t conv_clock_ = 0; uint64_t use_clock_ = 0;
    void park_init();
    size_t park_budget(size_t reclaim_bytes = 0) const;
    int park_best(const std::vector<uint32_t> & prompt, const std::vector<tqllm::ImageSpanKey> & cur_imgs, const std::string & entity, uint64_t * conv) const;
    void park_swap(const std::vector<uint32_t> & prompt, const std::vector<tqllm::ImageSpanKey> & cur_imgs, uint32_t count);  // spec_begin, before the slot's own reuse is decided
    bool park_out(SlotState & sl, bool consume_slot = false);  // a slot's kept state into the park (true if saved), optionally releasing host state
    bool park_out(bool consume_slot = false) { return park_out(S(), consume_slot); }
    // Park or release idle done_ slots LRU-first while short_now(fr) > 0; returns updated device_free_bytes().
    size_t reclaim_idle_cached_slots(size_t fr, const std::function<size_t(size_t)> & short_now);
    size_t mk_gpu_cache_bytes() const noexcept;
    size_t reclaim_mk_gpu_cache(size_t target_bytes = SIZE_MAX);
    void reclaim_mk_gpu_cache_for_plan(size_t plan_need, size_t headroom, size_t extra_free);
    void park_note(const char * what, tqllm::ConversationStateStore::Put put) const;
public:
    FnServe::LastPlanDiag last_plan_diag() const noexcept { return f_.last_plan_diag_; }
    size_t plan_budget() const noexcept { return f_.plan_budget; }
    void make_prefill_room(size_t short_bytes);
    tqllm::ConversationStates * conversation_states() override { return this; }
    tqllm::MongrelKvInjector * mongrel_kv_injector() override;
    tqllm::MongrelKvCapabilities mongrel_kv_capabilities() const override;
    tqllm::MongrelKvGpuCacheStats mongrel_kv_gpu_cache_stats() const override;
    void set_mongrel_kv_gpu_cache_limits(const tqllm::MongrelKvGpuCacheLimits & limits) override;
    void inject_mongrel_kv_test_fault(int mode) override;
    std::string inject_mongrel_kv(int slot, const tqllm::MongrelKvVerifiedPage & page) override;
    void clear_mongrel_kv(int slot) noexcept override;
    void set_cache_salt(int slot, const std::string & salt) override;
    int prepare_mk_begin(bool has_imgs);
    void bound_mk_mtp_cap(size_t suffix_len, size_t reply_reserve, int drafts);
    void record_mtp_diag();
    void assign_mk_ids(const std::vector<uint32_t> & prompt, std::vector<int> & ids) const;
    std::unique_ptr<StateBlob> export_state(int slot) override;
    std::string import_state(int slot, const StateBlob & blob) override;
    std::unique_ptr<StateBlob> export_state_for(const std::vector<uint32_t> & prompt, const std::string & entity) override;
    std::string adopt_state(StateBlob blob) override;
    void release_state(uint64_t conv) override;
private:
    std::vector<SlotState> slots_; int cur_ = 0;
    // --split experts, rank 1: every serving call holds the box lock, so the helper computes rank 0's forwards only between
    // them and only while no request of this box's own is in a slot (src/experts/expert_parallel.hpp)
    tqllm::ExpertParallel * ep_helper() const { return f_.cp && f_.cp->run.experts && f_.cp->run.experts->rank() == 1 ? f_.cp->run.experts.get() : nullptr; }
    // every serving call starts here. The calls do not overlap, but each may come from another thread (one per request with one
    // slot, the idle prefill's own): the tier gives its chunks to the thread of the call that runs
    std::unique_lock<std::recursive_mutex> ep_lock() {
        auto * e = ep_helper(); auto lk = e ? e->lock() : std::unique_lock<std::recursive_mutex>();
        f_.tier_thread = std::this_thread::get_id(); return lk;
    }
    void ep_note_state() noexcept { try { if (auto * e = ep_helper()) e->note_idle(); } catch (...) {} }  // under ep_lock: idle again -> lease to rank 0
    std::function<void()> first_token_hook_;  // set_first_token_hook
    tqllm::Dflash2Drafter::EmbedFn dfl_embed();
    tqllm::Dflash2Drafter::HeadFn dfl_head();
    void trace_step(int slots, int drafts, const std::vector<std::pair<size_t, std::vector<int>>> & per_slot, const std::vector<int> & slot_ids);
    uint64_t batched_steps_ = 0, serial_steps_ = 0;  // spec_step: one verify pass for all slots / one slot at a time (TQLLM_DEBUG=mem)
    bool gpu_embd_released_ = false;  // set when GPU token_embd was released under VRAM pressure so regrow_banks can reload it
    size_t release_gpu_embd_if_loaded(const char * why) {
        const size_t rel = f_.cp ? f_.cp->release_gpu_embd() : 0;
        if (!rel) return 0;
        gpu_embd_released_ = true;
        ++f_.cp->rt.bank_epoch;
        if (f_.drafter) f_.drafter->invalidate_graphs();
        ck(tqllm::trim_device_pool());
        std::fprintf(stderr, "tqllm: released GPU token_embd (%.0f MB)%s%s\n",
                     rel / 1048576.0, (why && *why) ? ": " : "", why ? why : "");
        return rel;
    }
    SlotState & S() { return slots_[size_t(cur_)]; }
    uint32_t slot_context() const { return context_; }  // Model passes the per-slot context (tqserve: --context / --np)
    // the shared caches copy misses on the active slot's stream
    std::unique_ptr<Device<float>> verify_logits_;
    void bind() { if (S().model_ && S().model_->miss_stream) { f_.cache->set_miss_stream(S().model_->miss_stream); if (f_.mtp_cache) f_.mtp_cache->set_miss_stream(S().model_->miss_stream); } }
    static constexpr int kEndOfTurn = 248046;
    static bool is_eos(int t) { return t == kEndOfTurn || t == 248044; }
    // the path to commit; its tokens join the slot's reply (reply_step.hpp)
    static tqllm::spec::SpecWalk<int> keep_rows(SlotState & sl, const tqllm::spec::SpecBlock<int> & block, const std::vector<int> & v) {
        return tqllm::flashnext::keep_rows(sl.out_, sl.generate_, block, v, is_eos);
    }
    // T > 0: sample each verify position from the target's own distribution; a draft is accepted only if it equals that
    // sample, so the output follows the target exactly (greedy drafts just lower the acceptance)
    // pos0 >= 0: row i is the draw of output index pos0 + i (its noise is the coupled draft pick's, gumbel.hpp); pos0 < 0: draws
    // with keys of their own (tree nodes, batched slots: exact samples, not coupled to a drafter)
    // drafts (one chain: row i follows drafts[0, i)): rows after the first draft that is not the draw are not drawn (-1)
    // block: the n verify-row inputs (block[0] = the last output token, then the drafts) so row i's presence-penalty window
    // also holds drafts 1..i; nullptr = the rows follow the output directly (first token)
    // parents / depths: the block is a draft tree. Row i then draws output index pos0 + depths[i], as it would without a
    // drafter, and only the rows on the drawn path are filled (the others stay -1)
    std::vector<int> pick(const float * rows, int n, const int * block = nullptr, int64_t pos0 = -1, const std::vector<int> * drafts = nullptr,
                          const int * parents = nullptr, const int * depths = nullptr, std::vector<uint8_t> * loop_broke = nullptr);
    void report_loop_breaks(SlotState & sl) {
        if (sl.loop_breaks_ && !sl.loop_breaks_reported_) {
            sl.loop_breaks_reported_ = true;
            std::fprintf(stderr, "tqllm: loop guard (TQFN_LOOP_BREAK): %llu tokens steered out of a repeated block\n",
                         (unsigned long long) sl.loop_breaks_);
        }
    }
    // the slot's grammar after its output so far; null without one
    const tqllm::TokenConstraint * constraint_now();
    // greedy rows under a grammar: a token it forbids becomes the best allowed one of that row
    void constrain_greedy(std::vector<int> & v, const float * rows, const int * block, const int * parents);
    // sampled request: the next draft launch for output index `pos` picks by the target's noise (DecodeModel::set_draft_noise)
    void draft_noise(uint32_t pos) {
        S().model_->set_draft_noise(S().temp_ > 0.f, S().seed_, pos, S().temp_, tqllm::flashnext::coupled_draft_log_cut(S().top_k_, S().top_p_));
    }
    // Guarded single-layer bank refill shared by return_device_memory() and BankLedger ops.refill.
    bool refill_layer_bank(int l, const std::vector<int> & top, size_t tail_count, bool split,
                           bool full_res_needs_model_slots, bool log_slow = false);
    void move_kv_to_host_and_regrow(bool make_gathers);
    uint64_t idle_tier_need() const;
    bool tier_can_attach_idle() const;
    bool attach_idle_tier(int max_attach);
public:
    FlashNextEngine(const std::string & manifest, uint32_t context, int nslots, const FnConfig & options);
    // TQLLM_DEBUG=mem: where the device memory is (MiB); "other" = KV, QSA keys, recurrent state, CUDA context
    void ledger(const char * at) const;
    void stop_followers() override { if (f_.cp && f_.cp->run.experts) f_.cp->run.experts->stop_peer(); }
    ~FlashNextEngine() override { if (auto * e = ep_helper()) e->close(); slots_.clear(); tqllm::reclaim_host_caches(); }
    // borrowed banks back, filled with the prompt's most-routed experts (Strata does the same)
    // after release_prefill (buffers freed, pool trimmed): the ledger rebuilds the borrowed banks; a bank that no longer
    // fits refills on its first use in decode
    void refill_borrowed(bool before_catchup = false, bool try_lent = true);
    // the MTP bank rebuilt whole when a long prompt cleared it for its room (true when it was rebuilt)
    bool restore_mtp_bank();
    void arena_resize(size_t bytes);
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int drafts) override;
    void warm_decode_graphs();  // fn_engine_load.cpp: a short chat's decode graphs, captured at load on the kept model
    void spec_begin_impl(const std::vector<uint32_t> & prompt, uint32_t count, tqllm::TpComm * two_rank_single_slot, bool & agreed_failure);
    // a prefill that threw: its buffers go and the banks it borrowed come back (else every later long prompt plans with
    // the banks missing and fails the same way)
    bool abort_prefill(tqllm::TpComm * agreed_split);
    size_t in_hand_ = 0;    // the prompt is planned again on this much free memory (PlanShort); 0: on the fixed room
    bool refused_ = false;  // spec_begin_impl refused the request at admission: it took nothing, no abort_prefill
    bool spec_advance() override;
    void remember_copy(SlotState & sl);
    void spec_abort(int s) override {  // a failed request: the slot no longer counts as running, its state is dropped
        if (s < 0 || size_t(s) >= slots_.size()) return;
        const auto lk = ep_lock();
        auto & sl = slots_[size_t(s)];
        sl.done_ = true; sl.serving_ = false; sl.last_used_ = ++use_clock_; ep_note_state();
        if (sl.model_) {
            try { if (sl.model_->mtp_pending) (void) sl.model_->mtp_batch_end(); } catch (...) {}
            (void) cudaDeviceSynchronize();
            (void) cudaGetLastError();
            sl.model_.reset();
        }
        sl.snap_ = sl.live_ = 0; sl.drop_alt(); sl.drop_grid(); sl.drop_block();
        sl.img_pending_ = {}; sl.imgs_.clear(); sl.seq_.clear(); sl.held_seq_.clear(); sl.held_ = 0;
        sl.ctx_.clear(); sl.ctx_index_.reset();
        sl.mk_no_spec_ = false;
        sl.mk_mtp_floor_ = 0;
        sl.mk_guard_.disarm(); sl.mk_tok_hist_.clear();
    }
    // without the prompt cache a finished request's model goes, unless it is small enough to keep for the next one
    bool keep_uncached_model(const SlotState & sl) const {
        return slots_.size() == 1 && !f_.cp->run.small_card && sl.model_ && !sl.model_->any_host_kv() && sl.model_->kv_capacity <= 32768;
    }
    // thinking budget phases (Engine::set_continuation): phase 1's finish keeps its state for phase 2 (held_); any other
    // phase releases what an earlier phase 1 held in an idle slot (a phase 1 that had no phase 2)
    int continuation_ = 0;
    int64_t reused_ = -1;  // prompt_reused()
    void set_continuation(int phase) override {
        const auto lk = ep_lock();
        continuation_ = phase;
        if (phase == 2) return;
        for (auto & sl : slots_) {
            if (sl.serving_ || !sl.held_) continue;
            sl.held_seq_.clear(); sl.held_ = 0;
            if (!caching() && !keep_uncached_model(sl)) { cudaDeviceSynchronize(); sl.model_.reset(); }
        }
    }
    void set_prompt_images(const std::vector<PromptImage> & images) override;
    // a cancelled request: the answer ends at the tokens it has; the next spec_advance (spec_finish's loop) takes the
    // usual end-of-answer path (done_, the kept state, the MTP rows) without decoding on to max_tokens
    void spec_stop() override {
        const auto lk = ep_lock();
        if (S().model_ && !S().done_) S().generate_ = std::min(S().generate_, int(S().out_.size()));
    }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        const auto lk = ep_lock();
        struct Done { FlashNextEngine & e; SlotState & sl; ~Done() { sl.serving_ = false; sl.last_used_ = ++e.use_clock_; e.ep_note_state(); } } done{*this, S()};
        bind();
        if (!S().con_error_.empty()) throw tqllm::ConstraintError(std::exchange(S().con_error_, {}));
        while (spec_advance()) {}
        report_loop_breaks(S());
        if (S().model_ && S().model_->mtp_pending) S().d1_ = S().model_->mtp_batch_end();
        record_mtp_diag();
        // steps, drafted, accepted drafts, decode us, prefill us (tqserve timings)
        if (stats) reply_timings(stats, S());
        std::vector<uint32_t> r(S().out_.begin(), S().out_.end());
        if (tqllm::debug_on("mem")) {  // the decode phase's expert cache traffic (the warm-prompt decode question of 10-17)
            const auto s = f_.cache->stats(), & b = S().stats_at_decode_;
            const auto m = f_.mtp_cache ? f_.mtp_cache->stats() : decltype(s){};
            const auto & mb = S().mtp_stats_at_decode_;
            std::fprintf(stderr, "LEDGER decode of %zu tokens: expert hits %llu misses %llu evictions %llu bank builds %llu drops %llu (budget %llu, oom %llu) (%.1f %% hit) transfer %.2f GB, banks %.0f MB | MTP hits %llu misses %llu transfer %.2f GB, bank %.0f MB\n", r.size(),
                         (unsigned long long) (s.hits - b.hits), (unsigned long long) (s.misses - b.misses), (unsigned long long) (s.evictions - b.evictions), (unsigned long long) (s.bank_builds - b.bank_builds), (unsigned long long) (s.bank_drops - b.bank_drops), (unsigned long long) (s.drops_budget - b.drops_budget), (unsigned long long) (s.drops_oom - b.drops_oom),
                         100.0 * double(s.hits - b.hits) / std::max<double>(1, double(s.hits - b.hits + s.misses - b.misses)),
                         double(s.transfer_bytes - b.transfer_bytes) / 1e9, s.device_bytes / 1048576.0,
                         (unsigned long long) (m.hits - mb.hits), (unsigned long long) (m.misses - mb.misses), double(m.transfer_bytes - mb.transfer_bytes) / 1e9, m.device_bytes / 1048576.0);
            std::fprintf(stderr, "LEDGER decode copies: demand %llu DMAs %.2f GB, prefetch %.2f GB | copied again after eviction %llu (%llu within 8 layer calls) %.2f GB, prefetched and evicted unused %llu\n",
                         (unsigned long long) (s.miss_copies - b.miss_copies), double(s.miss_copy_bytes - b.miss_copy_bytes) / 1e9, double(s.pf_copy_bytes - b.pf_copy_bytes) / 1e9,
                         (unsigned long long) (s.refetch - b.refetch), (unsigned long long) (s.refetch_soon - b.refetch_soon), double(s.refetch_bytes - b.refetch_bytes) / 1e9,
                         (unsigned long long) (s.pf_evicted_unused - b.pf_evicted_unused));
            {   const double toks = std::max<double>(1, double(S().toks_));
                std::fprintf(stderr, "LEDGER decode link: %.2f MB per token (demand %.2f, guesses %.2f) | guesses queued %llu copied %llu expired %llu promoted %llu shared %llu refused %llu | pickups %llu (%llu late) | most guess copies ahead of a demand %llu\n",
                             double(s.transfer_bytes - b.transfer_bytes) / 1e6 / toks, double(s.miss_copy_bytes - b.miss_copy_bytes) / 1e6 / toks, double(s.pf_copy_bytes - b.pf_copy_bytes) / 1e6 / toks,
                             (unsigned long long) (s.pf_queued - b.pf_queued), (unsigned long long) (s.pf_started - b.pf_started), (unsigned long long) (s.pf_expired - b.pf_expired),
                             (unsigned long long) (s.pf_promoted - b.pf_promoted), (unsigned long long) (s.pf_shared - b.pf_shared), (unsigned long long) (s.pf_refused - b.pf_refused),
                             (unsigned long long) (s.pickups - b.pickups), (unsigned long long) (s.late_pickups - b.late_pickups), (unsigned long long) s.demand_behind_max); }
            { unsigned long long d[3] = {0, 0, 0}; tqllm_cuda::moe_dedup_stats(d);
              if (d[0]) std::fprintf(stderr, "LEDGER device maps since start: %llu layer calls, %.1f groups and %.1f distinct experts per call\n",
                                     d[0], double(d[1]) / double(d[0]), double(d[2]) / double(d[0])); }
            std::string kept; for (size_t m = 1; m < S().taken_.size(); ++m) if (S().taken_[m]) kept += " " + std::to_string(m) + ":" + std::to_string(S().taken_[m]);
            std::fprintf(stderr, "LEDGER decode steps: %llu steps, %.2f tokens per step, %.1f ms per step, %llu drafts offered, %llu steps verified a copy | steps by tokens kept:%s\n",
                         (unsigned long long) S().steps_, double(S().toks_) / std::max<double>(1, double(S().steps_)),
                         S().decode_us_ / 1e3 / std::max<double>(1, double(S().steps_)), (unsigned long long) S().offered_, (unsigned long long) S().copied_, kept.c_str());
            std::fprintf(stderr, "LEDGER slot steps since start: batched %llu, one slot at a time %llu | decode arena high %.0f of %.0f MB | host blocked since start: ids D2H %.0f ms, cache prepare %.0f ms, prefetch issue %.0f ms\n", (unsigned long long) batched_steps_, (unsigned long long) serial_steps_,
                         f_.arena.high / 1048576.0, f_.arena.size / 1048576.0, g_host_ms[0], g_host_ms[1], g_host_ms[2]);
            if (f_.tier) { const auto & ts = f_.tier->stats(); const auto ti = f_.tier->index_stats();
                std::fprintf(stderr, "LEDGER host tier since start: %d of %d blocks held, hits %llu, drive reads %llu (%.0f ms), prompt stream reads %llu, demoted %llu, released %llu, evicted %llu, fences %llu, refused %llu\n",
                             f_.tier->resident(), f_.tier->blocks(), (unsigned long long) ti.hits, (unsigned long long) ts.loads, ts.load_ms,
                             (unsigned long long) ts.stream_reads, (unsigned long long) ts.demotes, (unsigned long long) ti.released,
                             (unsigned long long) ti.evictions, (unsigned long long) ti.fences, (unsigned long long) ti.refused); }
            std::fprintf(stderr, "LEDGER decode rounds %llu | since start: prefetched %llu used %llu, pf pending %llu running %llu waited-unread %llu skipped %llu\n",
                         (unsigned long long) S().steps_, (unsigned long long) f_.cache->prefetched(), (unsigned long long) f_.cache->prefetch_used(),
                         (unsigned long long) s.pf_pending, (unsigned long long) s.pf_running, (unsigned long long) s.pf_waited_unread, (unsigned long long) s.pf_skipped);
        }
        // thinking budget phase 1: its state (its prompt, kept by spec_begin, ++ output; the last token not yet read) stays
        // for phase 2
        // (held_seq_ is set only when this slot's request began as phase 1: continuation_ is engine-wide and another
        // slot's request may have changed it since)
        if (S().model_ && !S().out_.empty() && !S().held_seq_.empty() && S().held_seq_.size() == S().plen_) {
            S().held_seq_.insert(S().held_seq_.end(), S().out_.begin(), S().out_.end());
            S().held_ = S().model_->position + 1 == int(S().held_seq_.size()) ? S().model_->position : 0;
        }
        if (!S().held_) S().held_seq_.clear();
        if (S().mk_guard_.active()) {
            S().live_ = S().snap_ = 0;
            S().seq_.clear();
            S().imgs_.clear();
            S().ctx_.clear();
            S().ctx_index_.reset();
            S().drop_snapshot(); S().drop_alt(); S().drop_grid(); S().drop_block();
            (void) cudaDeviceSynchronize();
            S().model_.reset();
            S().mk_no_spec_ = false;
            S().mk_mtp_floor_ = 0;
            S().mk_guard_.disarm();
            S().mk_tok_hist_.clear();
        } else if (!caching()) {
            S().live_ = S().snap_ = 0;
            S().seq_.clear();
            S().imgs_.clear();
            if (!S().held_ && !keep_uncached_model(S())) S().model_.reset();
        }
        else if (slots_.size() == 1 && S().model_ && !S().out_.empty()) {  // the reply's state stays for the next turn
            S().seq_.insert(S().seq_.end(), S().out_.begin(), S().out_.end());
            S().live_ = !S().chat_ && S().model_->position + 1 == int(S().seq_.size()) ? S().model_->position : 0;
        }
        S().prompt_res_.reset();
        return r;
    }
    // out_ holds int ids: an append-only uint32 mirror per slot (only new ids converted; rebuilt after a reset)
    const std::vector<uint32_t> & spec_tokens(int s) const override {
        const auto & o = slots_[size_t(s)].out_; auto & v = slots_[size_t(s)].out_view_;
        if (v.size() > o.size() || (!v.empty() && v.back() != uint32_t(o[v.size() - 1]))) v.clear();
        for (size_t i = v.size(); i < o.size(); ++i) v.push_back(uint32_t(o[i]));
        return v;
    }
    int slots() const override { return int(slots_.size()); }
    void set_first_token_hook(std::function<void()> hook) override { first_token_hook_ = std::move(hook); }
    // one slot, turn chunks: while idle, prefill the answer's message as the client will send it back (tqserve renders
    // `prefix`, the next prompt up to the next message start) from the state kept at the generation prompt; the next
    // request then resumes at that message start and reads only its new message. Exact: the answer's message is a chunk
    // of its own in a cold read too.
    bool idle_pending() const override;
    void drain_idle() override;
    bool prefill_ahead(int s, const std::vector<uint32_t> & prefix) override;
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & prompt) const override {
        return prefix_reuse(s, prompt, {});
    }
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & prompt, const std::vector<PromptImage> & images) const override {
        if (!caching() || s < 0 || s >= int(slots_.size()) || slots_[size_t(s)].mk_guard_.active()) return 0;
        const auto cur_imgs = tqllm::make_image_span_keys(images);
        return uint32_t(std::max(reuse(slots_[size_t(s)], prompt, cur_imgs), park_best(prompt, cur_imgs, slots_[size_t(s)].cache_salt_, nullptr)));  // a parked state resumes only under matching salt
    }
    int64_t prompt_reused() const override { return reused_; }
    void select_slot(int s) override { require(s >= 0 && s < int(slots_.size()), "Flash-Next slot out of range"); cur_ = s; }
    // one step for every listed slot: each drafts with its own MTP state, one verify pass covers all of them
    // (TQFN_SLOT_BATCH=0, a single active slot, more than 64 rows or more experts than cache slots: one slot at a time)
    void spec_step(const int * ids, int n, bool * done) override;
    bool incremental() const override { return true; }
    bool has_drafter() const override { return f_.cp->has_mtp || f_.drafter != nullptr; }
    // MTP drafts this request (--drafter auto: a sampled one); set_sampling runs first, so tqserve's MTP depth applies
    bool native_mtp() const override {
        const auto & sl = slots_[size_t(cur_)];
        if (sl.mk_guard_.active()) {
            return f_.cp->has_mtp && f_.mtp_cache != nullptr && f_.drafts > 0 &&
                   !f_.cp->run.self_spec && !f_.cp->run.split && slots_.size() == 1;
        }
        return f_.cp->has_mtp && (!f_.drafter || tqllm::flashnext::request_uses_mtp(true, bool(f_.mtp_cache), sl.temp_));
    }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence = 0.f) override {
        S().presence_ = presence > 0.f ? presence : 0.f;
        S().temp_ = temperature; S().top_p_ = top_p > 0.f && top_p <= 1.f ? top_p : 1.f; S().top_k_ = top_k; S().seed_ = seed ? seed : 0x9e3779b97f4a7c15ull; S().loose_draws_ = 0; S().rng_.seed(seed ? seed : 0x9e3779b97f4a7c15ull);
    }
    bool supports_constraint() const override { return !f_.cp->run.split; }
    void set_constraint(std::shared_ptr<const tqllm::TokenConstraint> c) override {
        require(!c || supports_constraint(), "Flash-Next: no grammar with --split");
        S().con_next_ = std::move(c);
    }
    uint32_t step(uint32_t, uint32_t, bool, float *) override { throw std::runtime_error("Flash-Next serves through spec_begin / spec_advance"); }
    // teacher-forced scoring (tqkld): n tokens at positions pos.. through the trunk, every position's logits kept on the
    // device; pos 0 starts a fresh sequence. Serving decodes through spec_begin / spec_advance, never through this.
    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override;
    void commit(int) override {}
    const float * verify_logits() const override { return verify_logits_ ? verify_logits_->p : nullptr; }
    const float * logits() const override { return nullptr; }
    void synchronize() override { ck(cudaDeviceSynchronize()); }
    std::vector<tqllm::Model::RankDevice> rank_devices() const override {
        if (f_.cp->run.split) return f_.cp->run.split->ranks();
        if (f_.cp->run.ep) return f_.cp->run.ep->ranks();
        return {};
    }
    uint32_t layers() const override { return uint32_t(f_.cp->config.layers); }
    uint32_t hidden() const override { return uint32_t(f_.cp->config.hidden); }
    uint32_t vocab() const override { return uint32_t(f_.cp->head_resident().m.rows); }
    uint32_t eos() const override { return 248046; }
    uint32_t context() const override { return context_; }
};
void trim_default_mempool();
}  // namespace tqllm::flashnext
