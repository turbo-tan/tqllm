#pragma once

#include "expert_route_history.hpp"
#include "host_expert_tier.hpp"
#include "os_file.hpp"
#include "expert_bank_plan.hpp"
#include "sized_slots.hpp"
#include "weight_format.hpp"
#include "gguf_mapped.hpp"
#include <algorithm>
#include <array>
#include <functional>
#include <future>
#include <memory>
#include <cstdio>
#include <utility>
#include <vector>

namespace tqllm {

// drip_refill's experts per queued layer per call: the budget split over the layers, at least one. Size_t throughout: the
// drain (a budget of SIZE_MAX / 4) truncated to an int quota of 0 at the 32K prompt's 8 layers x 1.9 MB, so rank 0 issued
// none of its 3632 queued experts before the first token and dripped them into decode instead.
inline size_t drip_quota(size_t budget, size_t per_layer, size_t layers) {
    return per_layer && layers ? std::max<size_t>(1, budget / (per_layer * layers)) : 0;
}

struct ExpertCacheStats {
    uint64_t hits = 0, misses = 0, evictions = 0, transfer_bytes = 0;
    size_t device_bytes = 0;
    // prefetch overlap (split mode): prepares whose bank still had copies queued, of those the ones whose copies were
    // still running on the GPU (event not complete), and prepares that waited for copies of experts they do not read
    uint64_t pf_pending = 0, pf_running = 0, pf_waited_unread = 0, pf_skipped = 0;  // pf_skipped: no device room for the staging
    uint64_t bank_builds = 0, bank_drops = 0;  // whole layer banks created / dropped (evicted or released)
    uint64_t drops_budget = 0, drops_oom = 0;   // of the drops: over the cache budget / a failed device allocation
    // the same expert copied again after its eviction (any distance / within 8 calls of its layer), its bytes, and
    // prefetched experts evicted before any use
    uint64_t refetch = 0, refetch_soon = 0, refetch_bytes = 0, pf_evicted_unused = 0;
    uint64_t miss_copies = 0, miss_copy_bytes = 0, pf_copy_bytes = 0;  // H2D DMAs of demand misses (pieces), prefetch bytes
    uint64_t demote_copies = 0, demote_bytes = 0, demote_skipped = 0;  // actual D2H demotions to host tier vs skipped (already in tier)
    uint64_t zero_copy_items = 0;  // miss pieces read from pinned host memory by kernels (zero-copy)
    // TQueue link (PCIe GPUs): guesses queued / copied into the park / dropped before their copy started / turned into a
    // demand while queued (one copy) / demanded while their copy was on the link (shared); parked experts picked up by a
    // layer (of those after their layer had passed once); guesses the park had no space for; the most guess copies a
    // demand batch was ever issued behind
    uint64_t pf_queued = 0, pf_started = 0, pf_expired = 0, pf_promoted = 0, pf_shared = 0, pickups = 0, late_pickups = 0, pf_refused = 0;
    uint64_t demand_behind_max = 0;
    uint64_t loader_miss_lots = 0;  // pipelined loader batches successfully submitted
};

// One stream owns preparation and projections. Views are valid until the next prepare/clear.
// The source returns immutable raw TQ3_4S gate/up/down slices, not a materialized expert set.
class Tq3ExpertCache {
    struct State;
    std::unique_ptr<State> state_;
public:
    using Source = std::function<std::array<GgufBytes, 3>(int layer, int expert)>;
    Tq3ExpertCache(int layers, int experts, int hidden, int ff, int slots, size_t budget_bytes,
                   Source, cudaStream_t);
    ~Tq3ExpertCache();
    Tq3ExpertCache(const Tq3ExpertCache &) = delete;
    Tq3ExpertCache & operator=(const Tq3ExpertCache &) = delete;
    // Duplicate assignments preserve order. All unique assignments must fit simultaneously.
    std::vector<int> prepare(int layer, const std::vector<int> & expert_ids);
    Mat gate() const;
    Mat up() const;
    Mat down() const;
    ExpertCacheStats stats() const;
    void clear();
};

struct ExpertPayload {
    uint32_t type; GgufBytes bytes;
    // Optional lifetime token for a source with evictable host buffers. prepare() retains it through repacking.
    std::shared_ptr<const void> owner = {};
    bool row_layout = false;  // data already matches the bank, without an auxiliary plane
    // Optional page-cache-bypassing file handle + byte offset (O_DIRECT / FADV_DONTNEED inside parallel worker threads).
    const os::ReadFile * direct_file = nullptr;
    uint64_t direct_offset = 0;
};
// Per-layer stacked banks retain their native quantized layout. The byte budget includes loader staging.
// Prints every expert cache's last link entries (queued / started / done / demand / pickup, with addresses) to stderr,
// once per process: call it on the first GPU error, which usually surfaces far from the copy that caused it.
void dump_expert_links(const char * why);
class HostExpertTier;
class MixedExpertCache {
    struct State;
    std::unique_ptr<State> state_;
    void prefetch_impl(int layer, const std::vector<int> & expert_ids, cudaStream_t copy_stream, bool after_release);
    std::vector<int> prepare_impl(int layer, const std::vector<int> & expert_ids, int temporary_slots,
                                  bool prefill_lot, bool protect_scan, bool demand_accounting = true,
                                  int verify_tokens = 1, bool defer_heat = false,
                                  size_t hot_stream_cap = kMaxHotStream);
    int drip_from_loader(size_t budget, bool ram_only);
public:
    using Source = std::function<std::array<ExpertPayload, 3>(int layer, int expert)>;
    MixedExpertCache(int layers, int experts, int hidden, int ff, int slots, size_t budget_bytes, Source, cudaStream_t);
    ~MixedExpertCache();
    MixedExpertCache(const MixedExpertCache &) = delete;
    MixedExpertCache & operator=(const MixedExpertCache &) = delete;
    using BatchSource = std::function<std::vector<std::array<ExpertPayload,3>>(int layer,const std::vector<int> &)>;
    void set_batch_source(BatchSource);
    // Ordered read futures; known staged banks start copying each record before later reads finish.
    using AsyncBatchSource = std::function<std::vector<std::shared_future<std::array<ExpertPayload,3>>>(int,const std::vector<int> &)>;
    void set_async_batch_source(AsyncBatchSource);
    // Opt in for the DS41 raw GGUF source: overlap CPU load_into() with H2D on the bound miss stream.
    void set_loader_miss_pipeline(bool enabled);
    // Opt in for 16-row x 4-block lane-contiguous tiled bank layout on loader/GPU-repack paths.
    void set_tiled_experts(bool enabled);
    // Rearranges the bank of `layer`, which has a slot for every expert, into tiles in place. From then on every load of this
    // cache writes tiles too, so a bank that a long prompt borrowed comes back as the kernels read it. A layer with a
    // prepacked source needs `retile_source`, which rewrites that source as tiles (called on an idle device); without it this
    // throws. Returns the projections that were tiled and those in a format without tiles.
    std::pair<int, int> tile_resident_bank(int layer, const std::function<void()> & retile_source = {});
    // Opt in for dual-timescale scan-resistant victim policy (ARC-Heat, expert_heat_policy.hpp).
    void set_adaptive_heat(bool enabled);
    // Padded slots (GgufTensor::slot_bytes): `layouts` names what each expert of the projection stores. The bank and
    // scratch matrices then carry the layout of every slot (Mat::slot_layouts). Set before the layer's first bank.
    void set_expert_layouts(int layer, int projection, std::shared_ptr<const std::vector<uint8_t>> layouts);
    // Padded slots of their own size (sized_slots.hpp) instead of the widest expert's: with set_expert_layouts, before the
    // layer's first bank. More experts at once than SizedSlots::at_once() may then not fit together although the bank has
    // the slots: a caller that prepares such a set asks fit_prefix first and splits the set.
    void set_sized_slots(int layer, std::shared_ptr<const SizedSlots> slots);
    // Compact host blocks for sized layers: projections packed back-to-back at each expert's own SizedSlots sizes
    // instead of the widest slot stride. When a HostExpertTier is attached, layers automatically follow
    // `tier->layer_has_compact_blocks(layer)` unless overridden per layer.
    void set_compact_host_blocks(bool enabled);
    void set_compact_host_blocks(int layer, bool enabled);
    // How many of ids[first ..] (at most `count`) one prepare can hold together, whatever the bank holds now: top-k or
    // more. Uniform slots: `count`. `slots`: of a bank of that size (a temporary one) instead of the layer's.
    size_t fit_prefix(int layer, const std::vector<int> & ids, size_t first, size_t count, int slots = 0);
    // Whether one prepare can hold `ids` together by size, whatever the bank holds now; how many there may be is slots().
    // `slots` as above. sure_slots: any this many always can (uniform slots: slots()), so fewer need no question. A layer
    // without a bank gets its size planned here (plan_slots), so ask this before slots(), which knows the target only.
    bool fits_together(int layer, const std::vector<int> & ids, int slots = 0);
    int sure_slots(int layer);
    // For a step that is still to be chosen: the experts every layer is sure to hold at once (least_bank_slots). Plans nothing.
    int least_slots() const;
    // `ids` (most important first) without the ones that find no slot beside the earlier ones; empty_only: in the bank's
    // empty slots, nothing evicted. Uniform slots: `ids`.
    std::vector<int> fit_subset(int layer, const std::vector<int> & ids, bool empty_only = false);
    std::vector<float> begin_prefill_window(int layer, const std::vector<int> & tail_counts,
                                            const std::vector<int> & total_counts, int cap, bool borrowed,
                                            bool incremental = false);
    // Align HostTier prefill admission tags with the actual planned lot split so non-borrowed VRAM
    // targets never reserve phantom primary blocks and borrowed hot lots stay prioritized.
    void refine_prefill_admit_mask(int layer, const std::vector<int> & tail_counts,
                                   const std::vector<int> & total_counts, const std::vector<float> & proj,
                                   const std::vector<uint8_t> & skip_mask, bool borrowed,
                                   bool incremental = false);
    static constexpr size_t kMaxHotStream = 24;
    std::vector<int> prepare_prefill_lot(int layer, const std::vector<int> & expert_ids,
                                         int temporary_slots, bool protect_scan,
                                         size_t hot_stream_cap = kMaxHotStream);
    std::vector<int> prepare(int layer, const std::vector<int> & expert_ids, int temporary_slots = 0);
    // Multi-token speculative verify prepare: scales ARC-Heat adaptation by 1/n_tokens so speculative
    // misses do not collapse long-term heat or evict hot VRAM residents. When `defer_heat` is true,
    // heat/age/frequency updates are deferred to commit_verify_heat() so rejected draft tokens do not
    // pollute resident cache priority.
    std::vector<int> prepare_verify(int layer, const std::vector<int> & expert_ids, int n_tokens,
                                    bool defer_heat = false);
    // Apply committed-prefix heat/age/frequency updates for the `n_committed` tokens accepted after verify.
    // Calling with n_committed == 0 discards any deferred verify-miss state without updating heat or ages.
    void commit_verify_heat(int layer, const int * committed_ids, size_t count, int n_committed);
    void commit_verify_heat(int layer, const std::vector<int> & committed_ids, int n_committed) {
        commit_verify_heat(layer, committed_ids.data(), committed_ids.size(), n_committed);
    }
    // Account for decode/verify misses executed on the CPU host-tier lane and return expert IDs that warrant
    // synchronous VRAM promotion: empty-slot fills (up to available empty slots, or `max_empty_sync` when >= 0),
    // or on a full bank at most `max_promote` candidates strictly hotter than the coldest resident with hysteresis.
    // Returned IDs are NOT accounted here so the caller can hand them to prepare()/prepare_verify().
    // `gpu_hit_count`: number of unique GPU-resident experts this step will prepare alongside returned promotions
    // (0 means no GPU prepare() runs unless promotions are returned).
    // `require_in_tier`: restrict full-bank replacements to experts currently resident in HostExpertTier RAM.
    // `require_empty_in_tier`: also restrict empty-slot fills to RAM-resident experts (avoids NVMe stalls on
    // partial-RAM HostTier while keeping non-RAM misses on the async CPU lane).
    // When `async_promote` is non-null and the bank is full on a split host-tier GPU, hot replacement candidates
    // are placed into `*async_promote` (and accounted here) so the caller can execute them on the CPU/scratch
    // lane immediately and call `promote_async()` / `promote_async_batch()` at the step boundary.
    // When `max_empty_sync >= 0`, caps synchronous empty-slot promotions per call (prioritizing highest-reuse
    // misses in `cpu_miss_ids`) and routes surplus RAM-resident empty-slot fills into `*async_promote` when
    // `max_promote > 0` and async promotion is available (setting `*async_promote_empty_only = true` so execution
    // skips rather than evicting if slots fill before flush), pacing cold-start PCIe bursts alongside the CPU lane.
    std::vector<int> plan_cpu_lane_promotions(int layer, const std::vector<int> & cpu_miss_ids,
                                              int n_tokens, bool defer_heat, int gpu_hit_count,
                                              int max_promote = 1, bool require_in_tier = false,
                                              std::vector<int> * async_promote = nullptr,
                                              float * async_promote_gain = nullptr,
                                              bool require_empty_in_tier = false,
                                              int max_empty_sync = -1,
                                              bool * async_promote_empty_only = nullptr);
    // Deterministic placement: async copies count as landed only after the epoch that issued them
    // (one det_tick per routed-MoE call), then the host waits for them, so residency never depends on DMA timing.
    // `tier_lag` overrides the foreground tier_poll epoch lag (0 = default std::max(1, layers)); s.drip keeps full-pass lag.
    void set_deterministic(bool on, uint64_t tier_lag = 0) noexcept;
    void det_tick();
    // True when `layer` can run non-blocking background VRAM promotions on the cache's low-priority drip stream.
    bool can_promote_async(int layer) const;
    struct AsyncPromoteItem {
        int layer = -1;
        int expert_id = -1;
        bool defer_heat = false;
        bool empty_only = false;  // fill an empty fitting slot only; skip instead of evicting residents
    };
    // Queue non-blocking background D2H+H2D VRAM promotions for RAM-resident `expert_ids` on `layer` after
    // compute on `stream` finishes. Keeps at most one async promotion in flight across the cache; returns count issued.
    int promote_async(int layer, const std::vector<int> & expert_ids, bool defer_heat = false);
    // Queue a paced batch of background D2H+H2D VRAM promotions across one or more layers in a single drip flight
    // (bounded by `max_bytes` when non-zero; always admits at least one valid item). Records per-layer `bank.ready`
    // events and a single `drip_done` / `tier_epoch(drip, full-pass lag)` at completion.
    int promote_async_batch(const std::vector<AsyncPromoteItem> & items, size_t max_bytes = 0);
    // Non-throwing drain of the background drip/async-promotion stream (for engine error cleanup & stream drains).
    bool quiesce_drip_noexcept() noexcept;
    // Async CPU-lane fetch: pins RAM-resident hits immediately in `out.ptrs` and kicks off background
    // storage reads for disk misses (with 1-shot frequency bypass into temporary scratch when enabled).
    // Caller must call finish_cpu_lane_fetch(out) (or abort_cpu_lane_fetch(out) on error) and
    // release_host_tier_pins() before leaving scope.
    void begin_cpu_lane_fetch(int layer, const std::vector<int> & expert_ids, HostExpertTier::CpuLaneFetch & out,
                              bool is_decode = false);
    bool take_ready_cpu_lane_misses(HostExpertTier::CpuLaneFetch & out, std::vector<size_t> & ready_u);
    void finish_cpu_lane_fetch(HostExpertTier::CpuLaneFetch & out);
    void abort_cpu_lane_fetch(HostExpertTier::CpuLaneFetch & out) noexcept;
    void release_host_tier_pins();
    // Long-lived external pins for concurrent CPU-lane prefill (immune to unpin_all() across interleaved GPU lots).
    void pin_host_tier_ram_hits_ext(int layer, const std::vector<int> & expert_ids,
                                    std::vector<const char *> & out_ptrs, std::vector<int> & out_blocks);
    void unpin_host_tier_ext(int layer, const std::vector<int> & blocks);
    // Async NVMe read-into staging through HostExpertTier, synchronized with prior bank D2H demotions and epochs.
    void begin_host_tier_read_into(int layer, const std::vector<int> & expert_ids,
                                   char * stage_buf, size_t stage_stride, bool admit_free,
                                   HostExpertTier::ReadIntoJob & out,
                                   int * cold_evict_budget = nullptr,
                                   const std::vector<uint8_t> * admit_mask = nullptr);
    // On throw, `out.ext_blocks` has already been unpinned and cleared; callers must not unpin again on error.
    void finish_host_tier_read_into(HostExpertTier::ReadIntoJob & out);
    void abort_host_tier_read_into(HostExpertTier::ReadIntoJob & out) noexcept;
    // Synchronize and retire all queued HostExpertTier epoch events in FIFO order without advancing det_epoch.
    void sync_host_tier_epochs();
    // Shared double-buffered transient GPU scratch bank for co-executing RAM-hit misses on GPU in parallel
    // with the CPU lane without evicting or demoting hot VRAM bank residents.
    struct TransientScratchBatch {
        Mat gate{}, up{}, down{};
        int slot_base = 0;
        int count = 0;
        int group = 0;
    };
    size_t init_transient_scratch(int num_slots, size_t max_slot_bytes);
    void attach_external_transient_scratch(void * dev_ptr, size_t bytes, int num_slots);
    void detach_external_transient_scratch() noexcept;
    int transient_scratch_slots() const;
    void * transient_scratch_data() const noexcept;
    size_t transient_scratch_bytes() const noexcept;
    TransientScratchBatch stage_transient_scratch(int layer, const std::vector<int> & expert_ids,
                                                  const std::vector<const char *> & ptrs, int group,
                                                  const uint8_t * ptr_row_major = nullptr);
    void wait_transient_scratch(int group);
    void release_transient_scratch(int group);
    // Order miss uploads before subsequent work on the compute stream.
    std::vector<int> prepare_for_compute(int layer, const std::vector<int> & expert_ids, int temporary_slots = 0);
    // Optional source of experts already in the bank row layout: one contiguous block per expert,
    // [gate data][gate aux][up data][up aux][down data][down aux]. Misses then skip the loader repack.
    using Prepacked = std::function<const char *(int layer, int expert)>;
    // registered: the blocks live in page-locked (cudaHostRegister) memory and are DMA-ed directly, no staging copy.
    void set_prepacked(Prepacked, bool registered = false);
    // experts read from the GGUF on demand: misses come out of (and evicted experts go back to) a pinned host RAM tier
    // Demand-only users disable speculative staging and use DMA. prepare() requires a bound miss stream in this mode.
    void set_host_tier(HostExpertTier * tier, bool prefetch = true, bool copy_back = true,
                       bool scan_bypass = false, bool decode_exclusive = false);
    // Opt in when HostExpertTier stores MXFP4 down projections (p == 2) in column-major layout for sparse CPU
    // execution: GPU H2D/D2H transfers transpose down transparently on the copy stream (~15 us/expert).
    void set_host_tier_down_col_major(bool enabled);
    HostExpertTier * host_tier() const;
    bool scan_bypass() const;
    bool decode_exclusive() const;
    // copies on another stream read tier blocks up to `done`: the tier reuses a block only after it (prefill staging)
    void tier_after(cudaEvent_t done);
    // `other` reads tier blocks next: it waits for the miss stream's copies so far (an evicted expert's device-to-host copy)
    void tier_before(cudaStream_t other);
    // Speculative upload of a later layer's likely experts on a copy stream (registered prepacked source only).
    // Slots are claimed immediately; the next prepare() of that layer waits for the copies on its own stream.
    void prefetch(int layer, const std::vector<int> & expert_ids, cudaStream_t copy_stream);
    // ids from this index on (in the next prefetch calls) are admitted only over stale or rarely used victims (TQFN_PF_RANKED)
    void set_prefetch_strict(int from);
    // guess copies on the link at once (default kGuessLinkDepth, expert_prediction.hpp); tests pin it
    void set_guess_link_depth(int depth);
    // Same, for the layer about to run: the copies wait only for the bank's last release (its previous use), not for
    // work enqueued since, so they overlap the layer's attention. Returns false when the bank cannot take it yet.
    bool prefetch_released(int layer, const std::vector<int> & expert_ids, cudaStream_t copy_stream);
    // A bank lent to a prompt and rebuilt with few of the experts it held: the rest wait in a refill queue (most used
    // first) and drip_refill loads them into the bank's empty slots, never over a held expert, from the registered
    // prepacked pack on its own low-priority stream: at most `budget` bytes per call, one expert per layer in turn, and
    // nothing while the previous call's copies still fly. A bank's next prepare waits for its copies. Returns the experts
    // issued. release_bank / clear drop a layer's queue. Without a pack, drip_refill drops the queue unless
    // set_loader_drip(true) (DS41): then the queue keeps the caller's order and loads through the miss path, as guesses a
    // routed expert outlives.
    // `ram_only`: when a HostExpertTier is active, skip queued experts not currently resident in host RAM so
    // background refill never issues storage reads or contends with active decode NVMe fetches.
    void queue_refill(int layer, const std::vector<int> & expert_ids);
    int drip_refill(size_t budget, bool ram_only = false);
    bool refill_queued() const;
    void set_loader_drip(bool on);
    // sm_70 one card: a prepare waits for the drip batch in flight only when it reads an expert the batch writes (and
    // never evicts one), instead of every prepare of a bank the batch touches waiting on the bank's ready event
    void set_drip_slot_waits(bool on);
    // Enable split uploads and return the cache-owned upload stream (borrowed; null when unbound).
    // Hits (last_missed() == 0 per assignment) can run while misses land.
    cudaStream_t set_miss_stream(cudaStream_t);
    // A sequence's stream that ends: unbinds only when `mine` is the stream bound last (np > 1: another sequence's
    // binding stays, so its misses keep the copy engine). Destructor-safe: never throws after a CUDA fault.
    void release_miss_stream(cudaStream_t mine) noexcept;
    void set_staged_misses(bool enabled);
    // prepare() can enqueue misses on a separate stream (including loader-repacked misses). Call wait_misses()
    // before consuming missed slots.
    bool split() const;
    // Split uploads for registered prepacked or staged bank-layout sources.
    bool split_bank_layout_misses() const;
    const std::vector<uint8_t> & last_missed() const;
    void wait_misses();
    uint64_t prefetched() const;
    uint64_t prefetch_used() const;  // prefetched slots a later prepare actually hit
    void dump_link(std::FILE * out, const char * why) const;  // the link's last entries (TQTrace)
    Mat gate() const;
    Mat up() const;
    Mat down() const;
    ExpertCacheStats stats() const;
    size_t peak_device_bytes() const;
    void clear();

    // Device-side bookkeeping hand-over (decode keeps the slot tables on the GPU). The tables are exported once the
    // banks exist and imported back before the host path is used again.
    struct BankLayout {
        char * dst[6] = {}; size_t piece[6] = {}; const char * src0 = nullptr; size_t block = 0;  // gate/up/down data+aux
        bool host_tier = false;  // the experts stream from a host tier (per-expert blocks, stage_source) instead of src0
        bool streamable() const { return src0 || host_tier; }
    };
    struct BankState { std::vector<int> ids; std::vector<uint64_t> ages; std::vector<uint64_t> freq; };
    struct RouteState {
        std::vector<int> slots;
        std::vector<uint64_t> ages;
        std::vector<ExpertRouteHistory> history;
        size_t expert_bytes;
        bool by_heat;
        uint64_t clock;
    };
    RouteState route_state(int layer) const;  // host metadata only; does not wait or mutate the bank
    int slots() const;           // the largest layer's slots
    int slots(int layer) const;
    void set_layer_slots(const std::vector<int> & per_layer);  // before the first prepare; same total bytes is the caller's choice
    void set_layer_ff(const std::vector<int> & per_layer);     // optional per-layer intermediate size (before first bank/probe)
    // the slots set so far become each layer's target; a bank built while the free memory cannot hold the target gets the
    // largest count that fits, not below floor[layer]
    void set_layer_tiers(const std::vector<int> & floor, size_t keep_bytes = size_t(256) << 20);  // keep: left free beside the banks
    // While set (> 0), a new bank drops another one rather than leave less than this free. For steps that build banks beside
    // buffers still to come: a bank otherwise takes memory until an allocation fails. 0 (default) ends it.
    void set_build_keep(size_t bytes) noexcept;
    // after a long prompt's prefill: every bank grows by the same number of slots into the device memory beyond keep_free
    // (at most max_slots, at most every expert), keeps the experts it held and fills its new slots with the layer's most
    // routed experts (this prompt's prefill counts included); the targets stay (a refill after the next prompt rebuilds to
    // them, so decode's own buffers have room before the banks grow again). Returns the banks grown.
    int grow_into(size_t keep_free, int max_slots);
    size_t device_staging_bytes() const;  // device staging held (only an unregistered prepacked pack needs it)
    int plan_slots(int layer);  // the slots the layer's next bank gets (sized to the free memory when it has none)
    void unplan_slots(int layer) noexcept;  // clears a deferred plan_slots() and restores target cap if unbuilt
    // Clears CUDA error, releases any partial bank, and unplans slots; if device sync fails while a
    // partial bank is present, leaves it untouched instead of freeing in-flight device memory.
    void rollback_refill(int layer) noexcept;
    // Capacity for a borrowed layer's temporary prefill bank, without changing its decode target.
    int temporary_bank_slots(int layer, int max_slots) const;
    // rebuilds banks below their target at the target, same experts (copied on the device), while free memory and the cache
    // budget hold it (+ keep_free); the targets first go back to set_layer_tiers' plan (shrink_to_free lowers them for one request)
    bool needs_regrow() const;
    bool needs_regrow(size_t keep_free, const std::vector<int> & skip_layers = {}) const;
    // the same with `releasable` bytes counted as free: what the caller can give back before it regrows. Asked without them,
    // a caller that releases only when a regrow is needed never releases, and the banks stay small
    bool needs_regrow(size_t keep_free, const std::vector<int> & skip_layers, size_t releasable) const;
    int regrow(size_t keep_free);
    int regrow(size_t keep_free, const std::vector<int> & skip_layers);
    // The engine loads missing experts itself between requests (NemoChonk's preload): regrow only gives the slots back,
    // so a request does not wait for whole layers.
    void set_background_fill(bool on);
    int shrink_to_free(size_t need, int floor_slots, bool preserve_full = false);  // gives back slots until need bytes are free; banks rebuilt with their most-used experts
    int shrink_to_free(size_t need, const std::vector<int> & floor_slots, bool preserve_full = false);
    void cap_unbuilt_layers(const std::vector<int> & caps);  // lowers layer_cap/layer_target for not-yet-built banks without altering layer_plan
    int experts() const; int layers() const;
    bool bank_ready(int layer) const;
    uint64_t bank_gen(int layer) const;
    bool has_layout(int layer) const;  // a bank existed once or was probed: bank_layout / bank_mat / transient scratch answer without one
    // Records a layer's per-slot layout metadata without allocating a VRAM bank or reading from disk so borrowed or
    // cold layers can stream directly through transient GPU scratch (warms format scratch for uniform-slot formats
    // such as X3, and throws if the active GPU does not support the format). Returns false if a real bank build is needed.
    bool probe_layer_layout(int layer, const std::array<uint32_t, 3> & types, const std::array<size_t, 3> & raw_bytes);
    // Frees least-recently-used banks (never `protect`) until `want` bytes of device memory are free, after all queued work.
    // Returns the evicted layers; prepare() recreates a bank on its next use.
    std::vector<int> evict_until_free(size_t want, int protect = -1);
    std::vector<int> banks_lru() const;  // layers with a bank, least recently used first
    size_t bank_bytes(int layer) const;  // device bytes of that layer's bank (0: none)
    void release_bank(int layer);        // frees the bank now (after all queued work); prepare() recreates it on use
    void reset_usage();                  // forgets the expert frequencies (victim policy), keeps the banks
    void reserve_staging(int min_cap = 0);  // staging for a whole bank (at least min_cap experts), so no prepare grows it mid-request
    bool resident(int layer, int expert) const;  // in the layer's bank now (no side effects)
    bool has_empty_slots(int layer) const;       // bank exists and has at least one unoccupied slot (no side effects)
    std::vector<int> resident_experts(int layer) const;
    std::vector<int> hot_resident_experts(int layer) const;  // resident experts ordered hottest first
    // every expert of the layer sits in its bank with no copy pending: slot_of[expert] = its slot (no side effects)
    bool full_bank(int layer, std::vector<int> & slot_of) const;
    LayerBankBytes layer_bank_bytes(int layer) const;       // what a bank of any slot count takes; no layout yet: nothing
    BankLayout bank_layout(int layer) const;                // piece sizes; src0 set when a prepacked source exists
    BankState bank_state(int layer) const;                  // waits for pending host-side copies first
    void bank_import(int layer, const BankState &);
    uint64_t clock() const; void set_clock(uint64_t);
    Mat bank_mat(int layer, int projection) const;          // gate 0, up 1, down 2
    void add_device_counters(uint64_t hits, uint64_t misses, uint64_t prefetched, uint64_t bytes);
};

// Expert slots per layer: the fitted caps of this model (`env`, or a "<experts>.slots" file beside its packed experts,
// read by layer_slots_text and scaled to `slots` per layer by parse_layer_slots). Applied before the first bank; prints
// what it applied; a no-op when neither exists.
void apply_layer_slots(MixedExpertCache & cache, const std::string & experts_path, int slots,
                       const char * env = "TQFN_LAYER_SLOTS");

// Single source of truth for a projection's per-slot byte layout in MixedExpertCache (slot formats, 1-zero-row
// load_into probe, and optional host-only zero-matrix load() probe matching MixedExpertCache::create()).
// Returns true and sets out_mat/out_stride/out_aux_stride (with device pointers cleared); does not allocate GPU memory.
inline bool probe_expert_bank_projection(uint32_t type, int rows, int cols, size_t raw_bytes,
                                         bool allow_slot_layout, bool allow_full_load,
                                         Mat & out_mat, size_t & out_stride, size_t & out_aux_stride,
                                         bool * out_is_slot = nullptr) {
    if (out_is_slot) *out_is_slot = false;
    const auto * format = expert_weight_format(type);
    if (!format || format->basis() != Basis::Plain || rows <= 0 || cols <= 0 || raw_bytes == 0) return false;
    size_t slot = 0;
    if (format->expert_slot_layout(type, rows, cols, raw_bytes, slot)) {
        if (!allow_slot_layout || !slot || slot > UINT32_MAX) return false;
        out_mat = {nullptr, type, rows, cols, nullptr, format, nullptr, uint32_t(slot)};
        out_stride = slot;
        out_aux_stride = 0;
        if (out_is_slot) *out_is_slot = true;
        return true;
    }
    if (format->has_load_into() && (raw_bytes % size_t(rows)) == 0) {
        const size_t w_rb = format->row_bytes(cols), a_rb = format->aux_row_bytes(cols);
        if (w_rb) {
            std::vector<char> one_raw(raw_bytes / size_t(rows), 0), one_w(w_rb, 0), one_a(a_rb, 0);
            Mat pm{};
            if (format->load_into(one_raw.data(), one_raw.size(), 1, cols,
                                  one_w.data(), w_rb, a_rb ? one_a.data() : nullptr, a_rb, pm) &&
                pm.fmt && pm.fmt->basis() == Basis::Plain &&
                pm.fmt->row_bytes(cols) == w_rb && pm.fmt->aux_row_bytes(cols) == a_rb) {
                pm.p = nullptr; pm.aux = nullptr; pm.rows = rows; pm.cols = cols;
                out_mat = pm;
                out_stride = w_rb * size_t(rows);
                out_aux_stride = a_rb * size_t(rows);
                return true;
            }
        }
    }
    if (!allow_full_load) return false;
    std::vector<char> zeros(raw_bytes, 0);
    std::vector<std::vector<char>> held;
    std::vector<std::pair<const void *, size_t>> allocs;
    held.reserve(4);
    Upload keep = [&](const void * data, size_t bytes) -> const void * {
        if (!bytes) { held.emplace_back(); allocs.emplace_back(nullptr, 0); return nullptr; }
        if (!data) return nullptr;
        const auto * src = static_cast<const char *>(data);
        held.emplace_back(src, src + bytes);
        allocs.emplace_back(held.back().data(), bytes);
        return held.back().data();
    };
    Mat m = format->load(zeros, rows, cols, keep, nullptr);
    if (!m.fmt || m.fmt->basis() != Basis::Plain || !m.fmt->row_bytes(cols)) return false;
    const size_t stride = m.fmt->row_bytes(cols) * size_t(rows);
    const size_t aux_stride = m.fmt->aux_row_bytes(cols) * size_t(rows);
    auto matches = [&](const void * ptr, size_t bytes) {
        return ptr && std::any_of(allocs.begin(), allocs.end(), [&](const auto & a) { return a.first == ptr && a.second == bytes; });
    };
    if (!stride || !matches(m.p, stride) || (aux_stride && !matches(m.aux, aux_stride))) return false;
    m.p = nullptr; m.aux = nullptr;
    out_mat = m;
    out_stride = stride;
    out_aux_stride = aux_stride;
    return true;
}
} // namespace tqllm
