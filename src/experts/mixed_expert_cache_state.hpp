#pragma once
#include "tq3_expert_cache.hpp"
#include "cpu_pool.hpp"
#include "cuda_compat.hpp"
#include "expert_bank_plan.hpp"
#include "expert_heat_policy.hpp"
#include "moe_kernels.cuh"
#include "quant_kernels.cuh"
#include "udq_gpu_repack.cuh"
#include "debug.hpp"
#include "device_free_cuda.hpp"
#include "tqueue.hpp"
#include "expert_prediction.hpp"
#include "host_expert_tier.hpp"
#include "pinned_host_cuda.hpp"
#include <deque>
#include <cstdio>
#include <algorithm>
#include <limits>
#include <map>
#include <cstring>
#include <set>
#include <tuple>
#include <cstdlib>
#include <unordered_map>
#include <stdexcept>
#include <atomic>
#include <exception>
#include <system_error>
#include <thread>
#include <mutex>

namespace tqllm {
inline std::mutex & link_traces_mu() { static std::mutex m; return m; }
inline std::vector<const TQTrace *> & link_traces() { static std::vector<const TQTrace *> v; return v; }
inline void checked(cudaError_t s, int line = __builtin_LINE()) {
    if (s == cudaSuccess) return;
    if (s != cudaErrorMemoryAllocation) dump_expert_links(cudaGetErrorString(s));
    throw std::runtime_error(std::string(cudaGetErrorString(s)) + " (mixed_expert_cache:" + std::to_string(line) + ")");
}
constexpr int kLinkDepth = kGuessLinkDepth;
constexpr int kPfBatch = kGuessParkSpaces;
constexpr float kHeatDecay = 0.9f;
inline bool host_coherent() {  // GB10-class: the GPU reads pageable host memory through the host page tables (C2C)
    static const bool v = [] { int dev = 0, on = 0; cudaGetDevice(&dev);
        return cudaDeviceGetAttribute(&on, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) == cudaSuccess && on; }();
    return v;
}
struct MixedExpertCache::State {
    struct Allocation { void * p; size_t bytes; };
    struct Bank {
        State & owner;
        int layer;
        std::vector<Allocation> memory;
        std::array<Mat, 3> matrices{};
        std::array<uint32_t, 3> types{};
        std::array<size_t, 3> raw_stride{}, stride{}, aux_stride{};
        int cap;
        std::vector<int> ids;
        std::vector<uint64_t> ages;
        uint64_t touched = 0;
        cudaEvent_t ready = nullptr; bool pending = false; uint64_t ready_epoch = 0;  // ready_epoch: det_epoch at record
        bool miss_d2h_pending = false;
        cudaEvent_t released = nullptr, prev_released = nullptr; bool used = false, prev_used = false;
        bool synced = false, temporary = false;
        std::vector<uint8_t> speculative, inflight, dripping, in_use, scan_transient;  // prefetch / drip / last-compute / transient-scan slot masks
        std::vector<uint64_t> pf_age;      // clock of the slot's last prefetch fill (TQFN_VALUE_VICTIM)
        std::array<std::vector<uint8_t>, 3> slot_layouts;  // State::view: what each padded slot holds
        // Slots of their own size (set_sized_slots): the table, largest first, and each slot's offset per projection. stride
        // stays the widest slot: a host tier block, a staging slice and a scratch slot keep that size and its layout.
        std::shared_ptr<const SizedSlots> sized;
        std::vector<SizedSlots::Size> table;
        std::array<std::vector<uint64_t>, 3> offsets;
        size_t at(int p, int slot) const { return sized ? size_t(offsets[size_t(p)][size_t(slot)]) : size_t(slot) * stride[size_t(p)]; }
        // what a copy of expert `id` moves
        size_t held_bytes(int p, int id) const { return sized ? size_t(sized->of(id)[size_t(p)]) : stride[size_t(p)]; }
        bool fits(int slot, int id) const { return !sized || SizedSlots::fits(table[size_t(slot)], sized->of(id)); }
        // An empty slot for `id`, the smallest that holds it; `skip` names slots to leave alone. -1: none.
        template <class Skip> int smallest_empty(int id, Skip && skip) const {
            for (int j = cap - 1; j >= 0; --j) if (ids[size_t(j)] < 0 && !dripping[size_t(j)] && !skip(j) && fits(j, id)) return j;
            return -1;
        }
        // Slots for `want` beside each other in the slots `closed` leaves open (sized banks)
        std::vector<int> place(const std::vector<int> & want, const std::vector<uint8_t> & closed) const { return sized->place(table, want, {}, closed); }
        std::vector<uint8_t> occupied() const {
            std::vector<uint8_t> v(static_cast<size_t>(cap));
            for (size_t j = 0; j < v.size(); ++j) v[j] = ids[j] >= 0 || dripping[j];
            return v;
        }
        Bank(State & s, int l, int c) : owner(s), layer(l), cap(c), ids(c, -1), ages(c), speculative(c, 0), inflight(c, 0), dripping(c, 0), in_use(c, 0), scan_transient(c, 0), pf_age(c, 0) {
            if (layer >= 0 && size_t(layer) < owner.layer_gen.size()) ++owner.layer_gen[size_t(layer)];
        }
        ~Bank() {
            if (ready) cudaEventDestroy(ready);
            if (released) cudaEventDestroy(released);
            if (prev_released) cudaEventDestroy(prev_released);
            if (layer >= 0 && size_t(layer) < owner.layer_gen.size()) ++owner.layer_gen[size_t(layer)];
            owner.free(memory, synced);
        }
    };
    int layers, experts, hidden, ff, capacity, active = -1;
    std::vector<uint64_t> layer_gen;
    std::vector<int> layer_ff;   // optional per-layer intermediate size; empty -> ff for every layer
    int ff_of(int layer) const noexcept {
        return (layer >= 0 && size_t(layer) < layer_ff.size()) ? layer_ff[size_t(layer)] : ff;
    }
    std::vector<int> layer_cap;  // per-layer slots (TQFN_LAYER_SLOTS); empty: capacity for every layer
    int cap_of(int layer) const { return layer_cap.empty() ? capacity : layer_cap[size_t(layer)]; }
    // Two slot tiers (set_layer_tiers): a layer's bank is built at its target when the free memory holds it, else at the
    // largest count that fits but never below its floor, instead of evicting other layers' whole banks (a long prompt's
    // attention state left two layers without room: each step their bank evicted another layer's, 67 -> 4.9 tok/s).
    std::vector<int> layer_target, layer_floor; size_t tier_keep = size_t(256) << 20;
    size_t build_keep = 0;  // set_build_keep: what a new bank leaves free while other banks can make room
    std::vector<int> layer_plan;  // the targets set_layer_tiers set (shrink_to_free lowers layer_target for one request's state)
    std::vector<char> planned;  // plan_slots sized the layer's next bank: prepare builds it at that size (no second decision)
    size_t slot_bytes(int layer) const {
        const auto it = saved_piece.find(layer);
        if (it != saved_piece.end()) { size_t b = 0; for (size_t x : it->second) b += x; return b; }
        if (const auto own = sized(layer)) return size_t(own->widest()[0]) + own->widest()[1] + own->widest()[2];
        return 0;
    }
    size_t bank_span_bytes(int layer, int cap) const {
        if (cap <= 0) return 0;
        const auto it = saved_piece.find(layer);
        if (it == saved_piece.end()) return bank_cost(layer).at(cap);
        size_t span = 0;
        for (size_t i = 0; i < it->second.size(); ++i) span += expert_bank_piece_span(piece_bytes(layer, i, cap));
        return span + (sized(layer) ? offset_table_bytes(cap) : 0);
    }
    bool background_fill = false;  // set_background_fill
    int regrow_target(int l) const noexcept {
        return !layer_plan.empty() ? layer_plan[size_t(l)]
             : (!layer_target.empty() ? layer_target[size_t(l)] : capacity);
    }
    bool missing_bank_fits(int l, int target, size_t keep_free, size_t fr) const noexcept {
        if (target <= 0) return false;
        const size_t need = bank_cost(l).at(target);
        const size_t span = bank_span_bytes(l, target);
        const size_t vram_need = std::max(need, span);
        return need > 0 && live <= budget && need <= budget - live &&
               fr >= keep_free && (fr - keep_free) >= vram_need;
    }
    bool grow_bank_fits(int l, int old_cap, int target, size_t keep_free, size_t fr) const noexcept {
        if (target <= old_cap) return false;
        const LayerBankBytes cost = bank_cost(l);
        const size_t now = cost.at(old_cap), then = cost.at(target), grow_bytes = then > now ? then - now : 0;
        const size_t old_span = bank_span_bytes(l, old_cap);
        const size_t new_span = bank_span_bytes(l, target);
        const size_t grow_span = new_span > old_span ? (new_span - old_span) : 0;
        const size_t vram_need = std::max(grow_bytes, grow_span);
        return grow_bytes > 0 && live <= budget && grow_bytes <= budget - live &&
               fr >= keep_free && (fr - keep_free) >= vram_need;
    }
    std::vector<std::shared_ptr<const SizedSlots>> sized_slots;  // per layer; null: every slot has the same size
    std::vector<std::pair<int, std::vector<int>>> sized_room;    // per layer: SizedSlots::room of a bank of `first` slots
    bool compact_host_blocks = false;
    std::vector<int8_t> compact_host_layers;  // -1: unset (inherit tier/global), 0: non-compact, 1: compact
    std::shared_ptr<const SizedSlots> sized(int layer) const {
        return size_t(layer) < sized_slots.size() ? sized_slots[size_t(layer)] : nullptr;
    }
    bool compact_host_block(int layer) const noexcept {
        if (layer < 0 || sized(layer) == nullptr) return false;
        if (size_t(layer) < compact_host_layers.size() && compact_host_layers[size_t(layer)] >= 0)
            return compact_host_layers[size_t(layer)] != 0;
        if (tier && tier->has_layer(layer)) return tier->layer_has_compact_blocks(layer);
        return compact_host_blocks;
    }
    bool compact_host_block(const Bank & bank) const noexcept {
        return bank.sized != nullptr && compact_host_block(bank.layer);
    }
    LayerBankBytes bank_cost(int layer) const { return {slot_bytes(layer), sized(layer)}; }
    // bytes of one of the six pieces (saved_piece) in a bank of `cap` slots
    size_t piece_bytes(int layer, size_t piece, int cap) const {
        const size_t slot = saved_piece.at(layer)[piece];
        const auto own = sized(layer);
        if (!own || !slot) return slot * size_t(cap);
        size_t b = 0; for (const auto & s : own->table(cap)) b += s[piece / 2];
        return b;
    }
    // what create() allocates for a layer whose layout is known
    static size_t offset_table_bytes(int cap) { return 3 * ((size_t(cap) * sizeof(uint64_t) + 255) / 256 * 256); }
    void choose_cap(int layer) {
        if (layer_target.empty() || layer_cap.empty()) return;
        const int target = layer_target[size_t(layer)];
        const int floor = std::min(layer_floor[size_t(layer)], target);
        const LayerBankBytes own = bank_cost(layer);
        if (!own.banked()) { layer_cap[size_t(layer)] = target; return; }
        // Water-fill only when full_bank (target >= experts) is achievable so full layers get device maps and zero evictions;
        // on partial small cards (target < experts), share free memory evenly so borrowed layers avoid starving down to low slots.
        const bool water_fill = target >= experts;
        std::vector<LayerBankBytes> open{own};  // this layer and every other one without a bank
        size_t rem_half_floor = 0;
        for (int l = 0; l < layers; ++l) if (l != layer && !banks.count(l) && saved_piece.count(l)) {
            open.push_back(bank_cost(l));
            const int lt = l < int(layer_target.size()) ? layer_target[size_t(l)] : target;
            const int lf = std::min(l < int(layer_floor.size()) ? layer_floor[size_t(l)] : floor, lt);
            rem_half_floor += open.back().at(std::max(lf, lt / 2));
        }
        const size_t pending = open.size();
        const auto each = [&](int slots) { size_t b = 0; for (const auto & o : open) b += o.at(slots); return b; };
        // each bank's up to six allocations carry upload()'s 64 KB tail + 4 KB alignment beside the slots
        const size_t margin = tier_keep + pending * kExpertBankMaxPadding;
        size_t fr = tqllm::device_free_bytes();
        size_t avail = fr > margin ? fr - margin : 0;
        if (avail < (water_fill ? own.at(target) + rem_half_floor : each(target))) {
            int cur_dev = 0;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) { (void)cudaGetLastError(); cur_dev = 0; }
            cudaMemPool_t pool; uint64_t res = 0, used = 0;
            if (cudaDeviceGetDefaultMemPool(&pool, cur_dev) == cudaSuccess &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &res) == cudaSuccess &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess && res > used) {
                cudaMemPoolTrimTo(pool, 0);
                fr = tqllm::device_free_bytes();
                avail = fr > margin ? fr - margin : 0;
            }
        }
        layer_cap[size_t(layer)] = shared_bank_slots(own, open, rem_half_floor, avail, floor, target, water_fill);
    }
    // A set larger than top-k, some of it resident: when the missing ones find no slots beside the residents, the residents
    // that are in the way leave (and load again, into the slots the arrangement gives them). Returns the ones that left;
    // throws when no arrangement of the bank holds the whole set.
    std::vector<int> unseat(int layer, Bank & b, const std::vector<int> & needed) {
        std::vector<int> left;
        if (!b.sized || int(needed.size()) <= b.sized->at_once()) return left;
        std::vector<int> at(needed.size()), missing_ids; std::vector<uint8_t> closed(size_t(b.cap), 0);
        for (size_t i = 0; i < needed.size(); ++i) {
            const auto it = std::find(b.ids.begin(), b.ids.end(), needed[i]);
            at[i] = it == b.ids.end() ? -1 : int(it - b.ids.begin());
            if (at[i] < 0) missing_ids.push_back(needed[i]); else closed[size_t(at[i])] = 1;
        }
        const auto short_of = [](const std::vector<int> & v) { return std::any_of(v.begin(), v.end(), [](int j) { return j < 0; }); };
        if (!short_of(b.place(missing_ids, closed))) return left;
        const auto to = b.sized->place(b.table, needed, at);
        if (short_of(to)) throw std::invalid_argument("mixed cache: active set exceeds slots");
        for (size_t i = 0; i < needed.size(); ++i) {
            if (at[i] < 0 || to[i] == at[i]) continue;
            const size_t j = size_t(at[i]);
            if (tier && !b.temporary) tier->restore_if_held(layer, needed[i]);
            note_evict(layer, b, int(j)); ++counters.evictions;
            b.ids[j] = -1; b.speculative[j] = 0; b.scan_transient[j] = 0;
            left.push_back(needed[i]);
        }
        return left;
    }
    // Padded slots (set_expert_layouts): each expert's layout per layer and projection; null: uniform slots.
    using Layouts = std::shared_ptr<const std::vector<uint8_t>>;
    std::vector<std::array<Layouts, 3>> expert_layouts;
    const std::vector<uint8_t> * layouts_of(int layer, int p) const {
        return size_t(layer) < expert_layouts.size() ? expert_layouts[size_t(layer)][size_t(p)].get() : nullptr;
    }
    // The bank's matrix for a launch. What the padded slots hold is derived from `ids` here, on every call, so it is the
    // same table the caller's slot numbers came from; the kernels check it against the slots.
    Mat view(Bank & b, int p) const {
        Mat m = b.matrices[size_t(p)];
        const auto * of = layouts_of(b.layer, p);
        if (!of || !b.stride[size_t(p)]) return m;
        auto & held = b.slot_layouts[size_t(p)];
        held.resize(size_t(b.cap));
        for (int j = 0; j < b.cap; ++j) held[size_t(j)] = b.ids[size_t(j)] >= 0 ? (*of)[size_t(b.ids[size_t(j)])] : 0;
        m.slot_layouts = held.data();
        return m;
    }
    size_t budget, live = 0, peak = 0;
    Source source;
    BatchSource batch_source;
    AsyncBatchSource async_batch_source;
    cudaStream_t stream;
    ExpertCacheStats counters;
    std::map<int, std::unique_ptr<Bank>> banks;
    std::vector<uint64_t> frequency;
    uint64_t clock = 0;
    // PCIe victim score: per-layer use count decayed by kHeatDecay per call of that layer (distinct experts per call)
    std::vector<float> heat; std::vector<uint32_t> heat_at, layer_uses;
    float heat_of(int layer, int id) const {
        const size_t k = size_t(layer) * experts + id; const uint32_t dt = layer_uses[size_t(layer)] - heat_at[k];
        return dt >= 256 ? 0.f : heat[k] * heat_pow[dt];
    }
    // Translate an evicted VRAM resident's L1 warmth into a HostTier frequency floor so warm decode
    // residents preserve priority on demotion while cold scan-slot residents never evict warm RAM blocks.
    uint16_t demote_freq_hint(int layer, int id) const {
        if (layer < 0 || layer >= layers || id < 0 || id >= experts) return 0;
        const float h = heat_of(layer, id);
        const float b = (adaptive_heat && policy.layers > 0) ? policy.blended(layer, id) : h;
        const float w = std::max(h, b);
        if (w < 0.5f) return 0;
        return uint16_t(std::clamp(int(w * 2.0f + 0.5f), 1, 8));
    }
    std::array<float, 256> heat_pow{};
    bool adaptive_heat = false, has_prefill_lots = false; ExpertHeatPolicy policy;
    std::vector<std::vector<int>> verify_misses;  // deferred-verify misses per layer awaiting commit_verify_heat()
    std::vector<uint32_t> evicted_at, layer_calls;  // refetch accounting: the layer's call count at an expert's eviction (0: never)
    void note_evict(int layer, Bank & b, int slot) {
        const int old = b.ids[size_t(slot)]; if (old < 0) return;
        if (evicted_at.empty()) { evicted_at.assign(size_t(layers) * experts, 0); layer_calls.assign(size_t(layers), 0); }
        evicted_at[size_t(layer) * experts + old] = layer_calls[size_t(layer)] + 1;
        if (b.speculative[size_t(slot)]) ++counters.pf_evicted_unused;
    }
    void note_fetch(int layer, int id, size_t bytes) {
        if (evicted_at.empty()) return;
        const uint32_t at = evicted_at[size_t(layer) * experts + id]; if (!at) return;
        ++counters.refetch; counters.refetch_bytes += bytes;
        if (layer_calls[size_t(layer)] + 1 - at <= 8) ++counters.refetch_soon;
    }
    // Misses repack into this pinned buffer and copy straight into their slots (double-buffered for loader repacks).
    char * staging = nullptr; size_t staging_bytes = 0;
    char * staging_alt = nullptr; size_t staging_alt_bytes = 0;
    cudaEvent_t staging_ready = nullptr, staging_alt_ready = nullptr, staging_join = nullptr;
    // Shared double-buffered transient GPU scratch bank (reusable across layers without evicting VRAM banks).
    char * scratch_dev = nullptr; size_t scratch_bytes = 0; int scratch_slots = 0; bool scratch_external = false;
    cudaEvent_t scratch_ready[2]{}, scratch_done[2]{};
    bool scratch_done_valid[2]{};
    std::array<size_t, 3> scratch_last_stride{}, scratch_last_aux{};
    bool scratch_has_layout = false;
    std::array<std::vector<uint8_t>, 3> scratch_layouts;  // padded slots: what each scratch slot holds
    bool staged_misses = false;
    bool pipeline_loader_misses = false, repack_pool_unavailable = false, tiled_experts = false;
    static void tile_buf_if(bool on, const WeightFormat * wf, char * dst, size_t bytes, int rows, int cols) {
        if (!on || (rows & 15) || (cols & 127)) return;
        const int bpb = tqllm_cuda::tiled_block_bytes(wf->expert_kernel_id());
        if (bpb <= 0) return;
        std::vector<char> tmp(dst, dst + bytes);
        tqllm_cuda::tile_expert_rows(tmp.data(), dst, rows, cols, bpb);
    }
    bool loader_drip = false;  // set_loader_drip: drip_refill also serves a GGUF loader source (DS41)
    std::unique_ptr<CpuPool> repack_pool;  // persistent workers for loader repacks (no per-wave thread spawn)
    CpuPool * start_repack_pool() {
        if (!repack_pool && !repack_pool_unavailable) {
            try {
                const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
                repack_pool = std::make_unique<CpuPool>(int(std::min(16u, std::max(1u, hw / 2))));
            } catch (const std::system_error & e) {
                std::fprintf(stderr, "mixed cache: repack workers could not start, using serial loader: %s\n", e.what());
                pipeline_loader_misses = false;
                repack_pool_unavailable = true;
            }
        }
        return repack_pool.get();
    }
    void swap_staging() {
        std::swap(staging, staging_alt);
        std::swap(staging_bytes, staging_alt_bytes);
        std::swap(staging_ready, staging_alt_ready);
    }
    tqllm_cuda::UdqGpuRepackBuffer raw_repack;
    char * device_staging = nullptr; size_t device_staging_bytes = 0;  // prepacked misses: one upload per prepare, then device-side scatter
    cudaStream_t miss_stream = nullptr; cudaEvent_t miss_done = nullptr; bool miss_pending = false;
    // TQueue: the cache owns its demand-miss stream (high priority; a caller's stream only switches split mode on, so the
    // trunk and MTP caches no longer share one request's stream) and the event that orders a prefetch after the compute stream
    cudaStream_t own_miss = nullptr; cudaEvent_t order_ev = nullptr; cudaStream_t bound = nullptr;  // the caller's stream bound last
    std::vector<uint8_t> missed;
    std::vector<uint32_t> mark; std::vector<int> where; uint32_t gen = 0;  // prepare(): flat per-expert bookkeeping
    char * pf_staging = nullptr; size_t pf_bytes = 0;            // prefetch: one DMA per expert, then one scatter launch
    int pf_strict_from = 1 << 30;  // set_prefetch_strict: caller index from which prefetches are admitted strictly
    Prepacked prepacked; bool registered = false; uint64_t prefetch_count = 0, prefetch_used = 0;
    std::map<int, std::deque<int>> refill_queue;  // queue_refill / drip_refill
    cudaStream_t drip = nullptr; cudaEvent_t drip_done = nullptr; bool drip_flying = false; uint64_t drip_epoch = 0;
    // det (turned on by det_tick): an async copy (bank ready, drip flight, tier epoch) counts as landed only once the logical epoch
    // that issued it has ended (det_tick, one per routed-MoE call), and then the host waits for it. Without this the
    // residency the next placement reads depends on whether a DMA happened to finish, i.e. on wall-clock timing.
    bool det = false; uint64_t det_epoch = 1; uint64_t det_tier_lag = 0;
    // true when the copy recorded on `ev` in epoch `rec_epoch` counts as complete now (blocks in det mode once `lag`
    // epochs have ended since the record; a larger lag gives the copy stream time to pass it, so the wait is free)
    bool copy_landed(cudaEvent_t ev, uint64_t rec_epoch, uint64_t lag = 1) const {
        if (det) {
            if (det_epoch < rec_epoch || det_epoch - rec_epoch < lag) return false;
            checked(cudaEventSynchronize(ev));
            return true;
        }
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaErrorNotReady) return false;
        checked(q);
        return true;
    }
    // set_drip_slot_waits: the drip marks the slots it writes instead of the bank's ready event; a prepare waits for the
    // batch only when it reads one of them, and never picks one as a victim while the batch flies
    bool drip_slots = false; std::vector<std::pair<int, int>> drip_marked;
    void drip_unmark() noexcept {
        for (const auto & [l, j] : drip_marked) { const auto b = banks.find(l); if (b != banks.end() && size_t(j) < b->second->dripping.size()) b->second->dripping[size_t(j)] = 0; }
        drip_marked.clear();
    }
    // the compute stream (and the miss stream) wait for the drip batch in flight; its slots read as plain residents after
    void drip_join() {
        if (!drip_flying) return;
        checked(cudaStreamWaitEvent(stream, drip_done, 0));
        if (stream != cudaStreamPerThread) checked(cudaStreamWaitEvent(cudaStreamPerThread, drip_done, 0));
        if (miss_stream) checked(cudaStreamWaitEvent(miss_stream, drip_done, 0));
        if (own_miss && own_miss != miss_stream) checked(cudaStreamWaitEvent(own_miss, drip_done, 0));
        checked(raw_repack.wait_event(drip_done));
        ++counters.pf_pending; drip_unmark();
    }
    // paths that rebuild or rewrite banks without prepare()'s wait on a bank's ready event wait for the drip first
    void drip_quiesce() { if (drip_flying) { checked(cudaStreamSynchronize(drip)); drip_flying = false; } drip_unmark(); }
    cudaError_t unbind_miss_stream() noexcept {
        cudaError_t err = cudaSuccess;
        auto record = [&](cudaError_t e) { if (err == cudaSuccess && e != cudaSuccess) err = e; };
        if (drip_flying && drip) record(cudaStreamSynchronize(drip));
        drip_flying = false;
        drip_unmark();
        if (own_miss) record(cudaStreamSynchronize(own_miss));
        record(raw_repack.sync_split());
        miss_stream = nullptr;
        bound = nullptr;
        return err;
    }
    // experts read from the GGUF on demand: the host RAM tier is the prepacked source (host_expert_tier.hpp). Its blocks
    // are reused once the copy stream has passed the epoch that last read/wrote them (tier_evs), or after a fence.
    struct TierEpochEv { uint64_t mark; cudaEvent_t ev; uint64_t epoch; uint64_t lag; };
    HostExpertTier * tier = nullptr;
    std::deque<TierEpochEv> tier_evs;
    std::vector<cudaEvent_t> tier_spare_evs;
    bool tier_prefetch = true, tier_copy_back = true, tier_scan_bypass = false, tier_decode_exclusive = false;
    bool tier_down_col_major = false;
    char * down_trans_dev = nullptr;
    size_t down_trans_bytes = 0;
    cudaEvent_t down_trans_ev = nullptr;
    bool down_trans_used = false;
    struct DownTransJob {
        const char * src_w = nullptr;
        const char * src_aux = nullptr;
        char * dst_w = nullptr;
        char * dst_aux = nullptr;
        size_t w_bytes = 0, aux_bytes = 0;
    };
    bool layer_down_col_major_layout(int layer, size_t down_stride, size_t down_aux, uint32_t down_type) const noexcept {
        return tier_down_col_major && down_stride > 0 && down_aux > 0 && down_type == GGML_MXFP4 &&
               (hidden & 31) == 0 && (ff_of(layer) & 31) == 0;
    }
    bool layer_down_col_major(const Bank & b) const noexcept {
        return layer_down_col_major_layout(b.layer, b.stride[2], b.aux_stride[2], b.types[2]);
    }
    bool ensure_down_trans_buf(size_t need, bool allow_fail = false) {
        if (need <= down_trans_bytes && down_trans_dev && down_trans_ev) return true;
        if (down_trans_used && down_trans_ev) {
            checked(cudaEventSynchronize(down_trans_ev));
            down_trans_used = false;
        }
        if (need > down_trans_bytes) {
            void * p = nullptr;
            const cudaError_t e = cudaMalloc(&p, need);
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                if (allow_fail) return false;
                checked(e);
            }
            if (down_trans_dev) cudaFree(down_trans_dev);
            down_trans_dev = static_cast<char *>(p);
            down_trans_bytes = need;
        }
        if (!down_trans_ev) {
            const cudaError_t e = cudaEventCreateWithFlags(&down_trans_ev, cudaEventDisableTiming);
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                if (allow_fail) return false;
                checked(e);
            }
        }
        return true;
    }
    void run_col_down_batch(int layer, const std::vector<DownTransJob> & jobs, cudaStream_t st, bool h2d) {
        if (jobs.empty()) return;
        const int f = ff_of(layer);
        size_t max_need = 0;
        for (const auto & j : jobs) max_need = std::max(max_need, j.w_bytes + j.aux_bytes);
        ensure_down_trans_buf(max_need);
        if (down_trans_used) checked(cudaStreamWaitEvent(st, down_trans_ev, 0));
        struct RecordGuard {
            State & self;
            cudaStream_t s;
            bool enqueued = false;
            ~RecordGuard() noexcept {
                if (enqueued && self.down_trans_ev && cudaEventRecord(self.down_trans_ev, s) == cudaSuccess)
                    self.down_trans_used = true;
            }
        } rec{*this, st, false};
        for (const auto & j : jobs) {
            if (h2d) {
                checked(cudaMemcpyAsync(down_trans_dev, j.src_w, j.w_bytes, cudaMemcpyHostToDevice, st));
                rec.enqueued = true;
                checked(cudaMemcpyAsync(down_trans_dev + j.w_bytes, j.src_aux, j.aux_bytes, cudaMemcpyHostToDevice, st));
                tqllm_cuda::mxfp4_col_to_row(down_trans_dev, down_trans_dev + j.w_bytes, j.dst_w, j.dst_aux,
                                             hidden, f, st);
            } else {
                tqllm_cuda::mxfp4_row_to_col(j.src_w, j.src_aux, down_trans_dev, down_trans_dev + j.w_bytes,
                                             hidden, f, st);
                rec.enqueued = true;
                checked(cudaMemcpyAsync(j.dst_w, down_trans_dev, j.w_bytes, cudaMemcpyDeviceToHost, st));
                checked(cudaMemcpyAsync(j.dst_aux, down_trans_dev + j.w_bytes, j.aux_bytes, cudaMemcpyDeviceToHost, st));
            }
        }
        checked(cudaEventRecord(down_trans_ev, st));
        down_trans_used = true;
        rec.enqueued = false;
    }
    void h2d_col_down_batch(int layer, const std::vector<DownTransJob> & jobs, cudaStream_t st) {
        run_col_down_batch(layer, jobs, st, /*h2d=*/true);
    }
    void d2h_col_down_batch(int layer, const std::vector<DownTransJob> & jobs, cudaStream_t st) {
        run_col_down_batch(layer, jobs, st, /*h2d=*/false);
    }
    static DownTransJob make_bank_down_d2h_job(const Bank & b, int slot, char * home, size_t down_po) noexcept {
        const char * dw = static_cast<const char *>(b.matrices[2].p) + b.at(2, slot);
        const char * da = static_cast<const char *>(b.matrices[2].aux) + size_t(slot) * b.aux_stride[2];
        return {dw, da, home + down_po, home + down_po + b.stride[2], b.stride[2], b.aux_stride[2]};
    }
    static DownTransJob make_bank_down_h2d_job(const Bank & b, int slot, const char * src, size_t down_po) noexcept {
        char * dw = static_cast<char *>(const_cast<void *>(b.matrices[2].p)) + b.at(2, slot);
        char * da = static_cast<char *>(const_cast<void *>(b.matrices[2].aux)) + size_t(slot) * b.aux_stride[2];
        return {src + down_po, src + down_po + b.stride[2], dw, da, b.stride[2], b.aux_stride[2]};
    }
    void reset_transient_scratch(bool free_owned, bool throwing) {
        if (throwing) {
            if (miss_stream) checked(cudaStreamSynchronize(miss_stream));
            checked(cudaStreamSynchronize(stream));
        } else {
            if (miss_stream) (void) cudaStreamSynchronize(miss_stream);
            (void) cudaStreamSynchronize(stream);
        }
        scratch_done_valid[0] = scratch_done_valid[1] = false;
        scratch_has_layout = false;
        // Do NOT clear down_trans_used here: s.drip may still own down_trans_dev across a scratch switch.
        if (scratch_external) {
            scratch_dev = nullptr;
            scratch_bytes = 0;
            scratch_slots = 0;
            scratch_external = false;
        } else if (free_owned && scratch_dev) {
            cudaFree(scratch_dev);
            scratch_dev = nullptr;
            scratch_bytes = 0;
            scratch_slots = 0;
        }
    }
    std::vector<std::vector<uint8_t>> prefill_admit_mask;  // per-layer HostTier admission tags from begin_prefill_window
    std::vector<int> prefill_admit_rem;                    // per-layer cold-evict admission budget during prefill
    void populate_prefill_admit_mask(int layer, const std::vector<int> & tc, const std::vector<int> & tot,
                                     const std::vector<float> & proj, int cap, bool borrowed, bool incremental,
                                     const std::vector<uint8_t> * skip_mask);
    std::function<void()> tier_fence;
    uint64_t default_tier_lag() const noexcept { return det_tier_lag > 0 ? det_tier_lag : uint64_t(std::max(1, layers)); }
    void tier_poll() {
        if (!tier) return;
        while (!tier_evs.empty()) {
            // Tier epochs only gate host-block reuse (completion is conservative). In det mode each entry stores its
            // own epoch lag (default_tier_lag() for foreground miss_stream work; full-pass std::max(1, layers) for s.drip).
            if (!copy_landed(tier_evs.front().ev, tier_evs.front().epoch, tier_evs.front().lag)) break;
            tier->complete(tier_evs.front().mark + 1);
            tier_spare_evs.push_back(tier_evs.front().ev);
            tier_evs.pop_front();
        }
    }
    void tier_clear_evs() {
        while (!tier_evs.empty()) {
            tier_spare_evs.push_back(tier_evs.front().ev);
            tier_evs.pop_front();
        }
    }
    void tier_sync_evs(size_t keep = 0) {
        if (!tier) return;
        while (tier_evs.size() > keep) {
            checked(cudaEventSynchronize(tier_evs.front().ev));
            tier->complete(tier_evs.front().mark + 1);
            tier_spare_evs.push_back(tier_evs.front().ev);
            tier_evs.pop_front();
        }
    }
    // every cache call opens an epoch and tracks completion on its copy stream with a bounded event ring;
    // never drops cross-stream events (syncs and retires the oldest event if the ring saturates at 128).
    void tier_epoch(cudaStream_t copy_stream = nullptr, uint64_t lag_override = 0) {
        if (!tier) return;
        tier_poll();
        tier_sync_evs(127);
        const uint64_t closed = tier->mark();
        cudaEvent_t ev = nullptr;
        if (!tier_spare_evs.empty()) { ev = tier_spare_evs.back(); tier_spare_evs.pop_back(); }
        else checked(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        cudaStream_t rec_s = copy_stream ? copy_stream : (miss_stream ? miss_stream : stream);
        const cudaError_t rec = cudaEventRecord(ev, rec_s);
        if (rec != cudaSuccess) { tier_spare_evs.push_back(ev); checked(rec); }
        const uint64_t lag = lag_override > 0 ? lag_override : default_tier_lag();
        tier_evs.push_back({closed, ev, det_epoch, lag});
    }
    bool async_promote_capable() const {
        return tier && registered && miss_stream;
    }
    // Non-blocking reap of a bank's `ready` event: returns true when the bank is not pending (or just completed),
    // returns false only on cudaErrorNotReady, and throws on real CUDA errors via checked().
    bool reap_ready(Bank & bank) const {
        if (!bank.pending) return true;
        if (!bank.ready) {
            bank.pending = false;
            std::fill(bank.inflight.begin(), bank.inflight.end(), 0);
            return true;
        }
        if (!copy_landed(bank.ready, bank.ready_epoch)) return false;
        bank.pending = false;
        std::fill(bank.inflight.begin(), bank.inflight.end(), 0);
        return true;
    }
    // Guarantee any in-flight async promotion / drip or miss-stream D2H copy on `layer` has landed in host RAM
    // before the CPU reads it.
    void sync_layer_ready_host(int layer) {
        const auto it = banks.find(layer);
        if (it == banks.end()) return;
        auto & bank = *it->second;
        if (bank.ready) {
            const cudaError_t q = cudaEventQuery(bank.ready);
            if (q == cudaErrorNotReady) checked(cudaEventSynchronize(bank.ready));
            else checked(q);
            if (bank.pending) {
                bank.pending = false;
                std::fill(bank.inflight.begin(), bank.inflight.end(), 0);
            }
        }
        if (bank.miss_d2h_pending) {
            if (miss_done) {
                const cudaError_t q = cudaEventQuery(miss_done);
                if (q == cudaErrorNotReady) checked(cudaEventSynchronize(miss_done));
                else checked(q);
            } else {
                checked(cudaStreamSynchronize(miss_stream ? miss_stream : stream));
            }
            bank.miss_d2h_pending = false;
        }
    }
    // TQueue consumer (PCIe GPUs, split mode): every host-to-device expert copy goes on own_miss. Guesses queue, at most
    // kLinkDepth fly, and they land in park spaces (pf_staging, kPfBatch spaces of space_bytes), never in a cache slot;
    // prepare() issues its demand batch behind the flying guesses only and picks parked experts up device-to-device.
    TQueue queue{kLinkDepth}; std::unique_ptr<TPark> park; size_t space_bytes = 0; TQTrace trace;
    struct Flight { TQKey key; cudaEvent_t done; };
    std::deque<Flight> flights; std::vector<cudaEvent_t> spare_events;
    void reap() {
        while (!flights.empty()) {
            const cudaError_t q = cudaEventQuery(flights.front().done);
            if (q == cudaErrorNotReady) break;
            checked(q);
            trace.note(TQTrace::Done, flights.front().key, -1, nullptr, nullptr, 0);
            queue.complete(); spare_events.push_back(flights.front().done); flights.pop_front();
        }
    }
    void validate_prepacked(const Bank & bank, const char * packed_src) const {
        if (!packed_src) return;
        const int f = ff_of(bank.layer);
        size_t poff = 0;
        for (int p = 0; p < 3; ++p) {
            if (!bank.stride[p]) continue;
            const int cols = p == 2 ? f : hidden, rows = p == 2 ? hidden : f;
            size_t slot = 0;
            // Named padded slots: a copy-back may still be writing the host block, and the kernels check the slot itself.
            if (bank.matrices[p].fmt && !layouts_of(bank.layer, p) &&
                bank.matrices[p].fmt->expert_slot_layout(bank.types[p], rows, cols, bank.stride[p], slot))
                bank.matrices[p].fmt->validate_expert_slot(packed_src + poff, bank.stride[p], rows, cols);
            poff += bank.stride[p] + bank.aux_stride[p];
        }
    }
    // starts queued guesses while the link has room
    void pump() {
        if (!park || !own_miss) return;
        reap();
        while (const auto st = queue.start()) {
            const auto it = banks.find(st->key.layer);
            const size_t total = it == banks.end() ? 0 : expert_bytes(*it->second);
            const char * src = total && total <= space_bytes ? prepacked(st->key.layer, st->key.expert) : nullptr;
            if (src) {
                try { validate_prepacked(*it->second, src); }
                catch (...) { queue.abandon(st->key); throw; }
            }
            const int space = src ? park->park(st->key, st->priority) : -1;
            if (space < 0) { queue.abandon(st->key); ++counters.pf_refused; trace.note(TQTrace::Refused, st->key, -1, nullptr, src, total); continue; }
            char * dst = pf_staging + size_t(space) * space_bytes;
            cudaEvent_t done = nullptr;
            try {
                if (spare_events.empty()) checked(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
                else { done = spare_events.back(); spare_events.pop_back(); }
                checked(cudaMemcpyAsync(dst, src, total, cudaMemcpyHostToDevice, own_miss));
                checked(cudaEventRecord(done, own_miss));
            } catch (...) { queue.abandon(st->key); (void) park->pickup(st->key); if (done) spare_events.push_back(done); throw; }
            flights.push_back({st->key, done});
            trace.note(TQTrace::Started, st->key, space, dst, src, total);
            counters.pf_copy_bytes += total; counters.transfer_bytes += total; ++prefetch_count;
        }
    }
    // each layer's matrix descriptors (pointers cleared) and row-layout pieces, kept from its first bank: a layer whose bank
    // was evicted still has a layout (bank_layout / bank_mat), so prefill can run its experts from staging
    std::map<int, std::array<Mat, 3>> saved_mat; std::map<int, std::array<size_t, 6>> saved_piece;
    std::map<int, std::array<uint32_t, 3>> saved_type; std::map<int, int> saved_cap;
    ~State() {
        cudaDeviceSynchronize();
        if (miss_done) cudaEventDestroy(miss_done);
        for (const auto & e : tier_evs) cudaEventDestroy(e.ev);
        for (cudaEvent_t e : tier_spare_evs) cudaEventDestroy(e);
        if (order_ev) cudaEventDestroy(order_ev);
        for (const auto & f : flights) cudaEventDestroy(f.done);
        for (cudaEvent_t e : spare_events) cudaEventDestroy(e);
        {
            std::lock_guard<std::mutex> lock(link_traces_mu());
            auto & traces = link_traces();
            traces.erase(std::remove(traces.begin(), traces.end(), &trace), traces.end());
        }
        if (own_miss) cudaStreamDestroy(own_miss);
        if (drip_done) cudaEventDestroy(drip_done);
        if (drip) cudaStreamDestroy(drip);
        for (auto & [l, b] : banks) b->synced = true;
        banks.clear();
        if (staging_join) cudaEventDestroy(staging_join);
        if (staging_ready) cudaEventDestroy(staging_ready);
        if (staging_alt_ready) cudaEventDestroy(staging_alt_ready);
        for (int g = 0; g < 2; ++g) {
            if (scratch_ready[g]) cudaEventDestroy(scratch_ready[g]);
            if (scratch_done[g]) cudaEventDestroy(scratch_done[g]);
        }
        if (scratch_dev && !scratch_external) cudaFree(scratch_dev);
        if (down_trans_ev) cudaEventDestroy(down_trans_ev);
        if (down_trans_dev) cudaFree(down_trans_dev);
        if (staging_alt) cudaFreeHost(staging_alt);
        if (staging) cudaFreeHost(staging);
        if (device_staging) cudaFree(device_staging);
        if (pf_staging) cudaFree(pf_staging);
    }
    State(int l, int e, int h, int f, int c, size_t b, Source s, cudaStream_t st)
        : layers(l), experts(e), hidden(h), ff(f), capacity(c), budget(b), source(std::move(s)), stream(st) {
        if (l <= 0 || e <= 0 || h <= 0 || f <= 0 || c <= 0 || c > e || !b || !source ||
            int64_t(c) * std::max(h, f) > std::numeric_limits<int>::max() ||
            uint64_t(l) * e > std::numeric_limits<size_t>::max() / sizeof(uint64_t))
            throw std::invalid_argument("mixed cache: invalid dimensions or source");
        frequency.resize(size_t(l) * e); heat.assign(size_t(l) * e, 0.f); heat_at.assign(size_t(l) * e, 0u); layer_uses.assign(size_t(l), 0u);
        layer_gen.assign(size_t(l), 1u); verify_misses.resize(size_t(l));
        heat_pow[0] = 1.f; for (size_t k = 1; k < heat_pow.size(); ++k) heat_pow[k] = heat_pow[k - 1] * kHeatDecay;
        mark.assign(size_t(e), 0u); where.assign(size_t(e), -1);
        tier_fence = [this] {
            if (miss_stream) {  // every copy from or to the tier runs on it, on GB10 too
                checked(cudaStreamSynchronize(miss_stream));
                if (drip_flying && drip) checked(cudaStreamSynchronize(drip));
            } else {
                checked(cudaDeviceSynchronize());
            }
            tier_poll();
        };
        {
            std::lock_guard<std::mutex> lock(link_traces_mu());
            link_traces().push_back(&trace);
        }
    }
    // Grows the prefetch staging; false (the old buffer still valid) when the device has no room: prefetches are only
    // speculative, so the caller skips them. Banks size it when created, before a prefill borrow and refill can take the room.
    bool grow_pf(size_t need) {
        if (pf_bytes >= need) return true;
        char * p = nullptr;
        if (cudaMalloc(reinterpret_cast<void **>(&p), need) != cudaSuccess) { cudaGetLastError(); return false; }
        checked(cudaDeviceSynchronize());  // a copy may still read the old buffer
        if (pf_staging) cudaFree(pf_staging);
        pf_staging = p; pf_bytes = need;
        if (!host_coherent()) {  // the park moved: its tickets are gone, the flying copies ended with the sync above
            for (const auto & f : flights) { queue.complete(); spare_events.push_back(f.done); }
            flights.clear(); park = std::make_unique<TPark>(kPfBatch); space_bytes = need / kPfBatch;
            trace.note(TQTrace::Reset, {}, -1, p, nullptr, need);
        }
        return true;
    }
    static size_t expert_bytes(const Bank & b) { size_t t = 0; for (int p = 0; p < 3; ++p) t += b.stride[p] + b.aux_stride[p]; return t; }
    void wait_misses_impl() {
        if (miss_pending) {
            checked(cudaStreamWaitEvent(stream, miss_done, 0));
            if (stream != cudaStreamPerThread) checked(cudaStreamWaitEvent(cudaStreamPerThread, miss_done, 0));
            miss_pending = false;
        }
    }
    bool tier_copies_back() const { return tier && tier_copy_back && (!tier_prefetch || !host_coherent()); }
    void restore_bank_host_tier(int layer, const Bank & bank) {
        if (!tier || bank.temporary) return;
        for (int id : bank.ids) if (id >= 0) tier->restore_if_held(layer, id);
    }
    void demote_bank(int layer, const Bank & bank, bool oom_drop = false) {
        if (bank.temporary || !tier_copies_back()) return;
        // The bank is about to be freed. Drain compute and prior copies before reading it, and finish the
        // demotions before its device storage is released.
        checked(cudaDeviceSynchronize());
        tier->complete(tier->mark() + 1);
        const bool col_down = layer_down_col_major(bank);
        if (col_down && !ensure_down_trans_buf(bank.stride[2] + bank.aux_stride[2], /*allow_fail=*/oom_drop)) {
            restore_bank_host_tier(layer, bank);
            return;
        }
        std::vector<int> demoted;
        demoted.reserve(bank.cap);
        try {
            for (int j = 0; j < bank.cap; ++j) {
                const int id = bank.ids[j];
                if (id < 0 || bank.scan_transient[size_t(j)]) continue;
                char * home = tier->demote(layer, id, tier_fence, demote_freq_hint(layer, id));
                if (!home) continue;
                demoted.push_back(id);
                for (int p = 0; p < 3; ++p) {
                    const auto & mat = bank.matrices[p];
                    const size_t data = bank.stride[p], aux = bank.aux_stride[p];
                    if (!data) continue;
                    const char * src_w = static_cast<const char *>(mat.p) + bank.at(p, j);
                    const char * src_a = aux ? (static_cast<const char *>(mat.aux) + size_t(j) * aux) : nullptr;
                    if (p == 2 && col_down) {
                        d2h_col_down_batch(layer, {{src_w, src_a, home, home + data, data, aux}}, stream);
                        home += data + aux;
                        continue;
                    }
                    checked(cudaMemcpyAsync(home, src_w, bank.held_bytes(p, id), cudaMemcpyDeviceToHost, stream));
                    home += data;
                    if (aux) {
                        checked(cudaMemcpyAsync(home, src_a, aux, cudaMemcpyDeviceToHost, stream));
                        home += aux;
                    }
                }
            }
            checked(cudaStreamSynchronize(stream));
            tier->complete(tier->mark() + 1);
        } catch (...) {
            cudaStreamSynchronize(stream);
            for (int id : demoted) tier->discard(layer, id);
            tier->unpin_all();
            throw;
        }
        tier->unpin_all();
    }
    void free(std::vector<Allocation> & memory, bool already_synced = false) {
        if (!already_synced) cudaDeviceSynchronize();  // a miss or prefetch copy may still write the bank, not only the compute stream
        for (const auto & a : memory) { cudaFree(a.p); live -= a.bytes; }
        memory.clear(); counters.device_bytes = live;
    }
    const void * upload(const void * host, size_t bytes, std::vector<Allocation> & owned, int protect,
                        size_t padding = kExpertBankTail) {
        if (!bytes || bytes > budget) throw std::invalid_argument("mixed cache: upload exceeds budget");
        // over budget or out of device memory, the victim is the most recently used other bank: layers run in a fixed
        // cycle, so the least recently used one is the next needed (every layer then evicted the next: all misses)
        while (live > budget - bytes) {
            auto victim = banks.end();
            for (auto it = banks.begin(); it != banks.end(); ++it)
                if (it->first != protect && (victim == banks.end() || it->second->touched > victim->second->touched)) victim = it;
            if (victim == banks.end()) throw std::invalid_argument("mixed cache: bank plus loader staging exceeds budget");
            if (tier && !tier_prefetch) {
                if (tier_copies_back() && !victim->second->temporary) demote_bank(victim->first, *victim->second);
                else restore_bank_host_tier(victim->first, *victim->second);
            }
            for (int id : victim->second->ids) if (id >= 0) ++counters.evictions;
            ++counters.bank_drops; ++counters.drops_budget; banks.erase(victim);
        }
        void * p = nullptr;
        // + a tail: the MMQ kernels read the last row up to a multiple of 512 columns (ggml pads quantized matrices so).
        // The device can be fuller than at start-up (a long context's attention state): a failed allocation evicts a bank
        // the same way and tries again, so the bank count follows the free memory instead of failing the request
        const auto take = [&] {
            const bool other = std::any_of(banks.begin(), banks.end(), [&](const auto & b) { return b.first != protect; });
            if (build_keep && bank_makes_room(tqllm::device_free_bytes(), bytes + padding, build_keep, other)) return cudaErrorMemoryAllocation;
            return cudaMalloc(&p, bytes + padding);
        };
        cudaError_t e = take();
        while (e == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            auto victim = banks.end();
            for (auto it = banks.begin(); it != banks.end(); ++it)
                if (it->first != protect && (victim == banks.end() || it->second->touched > victim->second->touched)) victim = it;
            if (victim == banks.end()) break;
            for (int id : victim->second->ids) if (id >= 0) ++counters.evictions;
            if (active == victim->first) active = -1;
            if (tqllm::debug_on("mem") && counters.drops_oom < 8) {
                size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
                std::fprintf(stderr, "CACHE oom: %.1f MB for layer %d do not fit with %.0f MB free, dropping layer %d's bank\n",
                             bytes / 1048576.0, protect, fr / 1048576.0, victim->first);
            }
            if (tier && !tier_prefetch) {
                if (tier_copies_back() && !victim->second->temporary) demote_bank(victim->first, *victim->second, /*oom_drop=*/true);
                else restore_bank_host_tier(victim->first, *victim->second);
            }
            ++counters.bank_drops; ++counters.drops_oom; banks.erase(victim);
            e = take();
        }
        if (e != cudaSuccess) {
            cudaGetLastError(); size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
            throw std::runtime_error(std::string(cudaGetErrorString(e)) + ": expert bank upload of " + std::to_string(bytes >> 20) +
                                     " MiB for layer " + std::to_string(protect) + " (cache " + std::to_string(live >> 20) + " of " +
                                     std::to_string(budget >> 20) + " MiB), " + std::to_string(fr >> 20) + " MiB free");
        }
        owned.push_back({p, bytes}); live += bytes; peak = std::max(peak, live); counters.device_bytes = live;
        if (host) { checked(cudaMemcpyAsync(p, host, bytes, cudaMemcpyHostToDevice, stream)); counters.transfer_bytes += bytes; }
        return p;
    }
    void validate(const ExpertPayload & p, int layer, int projection, const Bank * bank = nullptr) const {
        const auto invalid = [] { throw std::invalid_argument("mixed cache: source shape, type or byte count differs"); };
        if (projection == 0 && !p.bytes.data && p.bytes.size == 0) {
            // Optional empty gate projection for 2-matrix MoE (e.g. squared-ReLU NemoChonk: up + down only).
            const auto saved = saved_piece.find(layer);
            if ((bank && bank->stride[0] != 0) || (!bank && saved != saved_piece.end() && saved->second[0] != 0))
                invalid();
            return;
        }
        uint64_t block = 0, bytes = 0;
        const int f = ff_of(layer);
        const int cols = projection == 2 ? f : hidden, rows = projection == 2 ? hidden : f;
        const auto * format = expert_weight_format(p.type);
        if (!format || format->basis() != Basis::Plain || !p.bytes.data || (bank && p.type != bank->types[projection]))
            invalid();
        size_t slot = 0;
        if (format->expert_slot_layout(p.type, rows, cols, p.bytes.size, slot)) {
            const auto saved = saved_piece.find(layer);
            if ((bank && slot != bank->stride[projection]) ||
                (!bank && saved != saved_piece.end() &&
                 (slot != saved->second[2 * projection] || p.type != saved_type.at(layer)[projection])))
                invalid();
            format->check_expert_support();
            format->validate_expert_slot(p.bytes.data, p.bytes.size, rows, cols);
        } else if (!gguf_block_layout(p.type, block, bytes) || cols % block ||
                   p.bytes.size != uint64_t(cols) * rows / block * bytes) {
            invalid();
        } else {
            const auto saved = saved_piece.find(layer);
            if (!bank && saved != saved_piece.end() &&
                (saved->second[2 * projection] == 0 || p.type != saved_type.at(layer)[projection]))
                invalid();
        }
    }
    // Probe a single projection's runtime layout without loading full-matrix weights.
    // When `allow_slot_layout` is true, also accepts uniform-slot formats (e.g. X3) via `expert_slot_layout()`.
    bool probe_one_projection(int layer, int p, uint32_t type, size_t raw_bytes, bool allow_slot_layout,
                              Mat & out_mat, size_t & out_stride, size_t & out_aux_stride) const {
        const int f = ff_of(layer);
        const int cols = p == 2 ? f : hidden;
        const int rows = p == 2 ? hidden : f;
        const auto * format = expert_weight_format(type);
        if (!format || format->basis() != Basis::Plain || rows <= 0 || cols <= 0 || raw_bytes == 0)
            return false;
        size_t slot = 0;
        if (format->expert_slot_layout(type, rows, cols, raw_bytes, slot)) {
            if (!allow_slot_layout || !slot || slot > UINT32_MAX) return false;
            format->check_expert_support();
            format->warm_expert_bank(rows, cols, slot);
            out_mat = {nullptr, type, rows, cols, nullptr, format, nullptr, uint32_t(slot)};
            out_stride = slot;
            out_aux_stride = 0;
            return true;
        }
        if (!format->has_load_into() || (raw_bytes % size_t(rows)) != 0) return false;
        const size_t w_rb = format->row_bytes(cols);
        const size_t a_rb = format->aux_row_bytes(cols);
        if (!w_rb) return false;
        std::vector<char> one_raw(raw_bytes / size_t(rows), 0);
        std::vector<char> one_w(w_rb, 0);
        std::vector<char> one_a(a_rb, 0);
        Mat pm{};
        if (!format->load_into(one_raw.data(), one_raw.size(), 1, cols,
                               one_w.data(), w_rb, a_rb ? one_a.data() : nullptr, a_rb, pm) ||
            !pm.fmt || pm.fmt->basis() != Basis::Plain ||
            pm.fmt->row_bytes(cols) != w_rb || pm.fmt->aux_row_bytes(cols) != a_rb)
            return false;
        pm.fmt->check_expert_support();
        pm.p = nullptr;
        pm.aux = nullptr;
        pm.rows = rows;
        pm.cols = cols;
        out_mat = pm;
        out_stride = w_rb * size_t(rows);
        out_aux_stride = a_rb * size_t(rows);
        return true;
    }
    // The layer's bank rebuilt at cap_of(layer) slots, the experts `keep` (resident in it; ascending id into slots 0.., the
    // order a prepare on an empty bank gives) copied on the device: no host read or PCIe upload. False, bank unchanged,
    // when the device (beyond keep_free) or the budget cannot hold the old and the new bank at once (callers then release
    // and refill).
    bool rebuild_in_place(int layer, std::vector<int> keep, size_t keep_free) {
        const auto it = banks.find(layer);
        if (it == banks.end() || !saved_cap.count(layer)) return false;
        Bank & old = *it->second; const int cap = cap_of(layer);
        std::sort(keep.begin(), keep.end()); keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
        const bool own_size = old.sized != nullptr;
        if (own_size) {  // not every set of `cap` experts fits a bank of `cap` slots: the most used ones choose first
            const uint64_t * fq = frequency.data() + size_t(layer) * experts;
            std::stable_sort(keep.begin(), keep.end(), [fq](int a, int b) { return fq[a] > fq[b]; });
        } else if (int(keep.size()) > cap) keep.resize(size_t(cap));
        std::vector<int> from; from.reserve(keep.size());
        for (int id : keep) { int j = 0; while (j < old.cap && old.ids[size_t(j)] != id) ++j; if (j == old.cap) return false; from.push_back(j); }
        const size_t bytes = bank_cost(layer).at(cap), need = bank_span_bytes(layer, cap);
        wait_misses_impl(); checked(cudaDeviceSynchronize());  // no kernel or copy may still use the old bank
        const size_t fr = driver_free_bytes();
        if (live + bytes > budget || fr < need + keep_free) return false;
        auto bank = create(layer, std::array<ExpertPayload, 3>{}, cap);
        if (own_size) {
            const auto to = bank->place(keep, {});
            std::vector<tqllm_cuda::ScatterItem> items;
            for (size_t k = 0; k < keep.size(); ++k) {
                const int j = from[k], n = to[k];
                if (n < 0) { if (tier && !old.temporary) tier->restore_if_held(layer, keep[k]); continue; }
                for (int p = 0; p < 3; ++p)
                    if (old.stride[p])
                        items.push_back({static_cast<const char *>(old.matrices[p].p) + old.at(p, j),
                                         static_cast<char *>(const_cast<void *>(bank->matrices[p].p)) + bank->at(p, n), old.held_bytes(p, keep[k])});
                bank->ids[size_t(n)] = keep[k]; bank->ages[size_t(n)] = old.ages[size_t(j)];
                bank->scan_transient[size_t(n)] = old.scan_transient[size_t(j)];
            }
            if (!items.empty()) tqllm_cuda::scatter_copy(items.data(), int(items.size()), stream);
            keep.clear();
        }
        const size_t held = size_t(std::count_if(old.ids.begin(), old.ids.end(), [](int id) { return id >= 0; }));
        if (!own_size && cap >= old.cap && keep.size() == held) {
            // a bank that grows and keeps every expert it held: its slots copied as they are (six copies, not six per
            // expert: a regrow after a 128K prompt spent ~10 ms per bank on per-expert copies); the new slots start empty
            for (int p = 0; p < 3; ++p) {
                if (!old.stride[p]) continue;
                checked(cudaMemcpyAsync(const_cast<void *>(bank->matrices[p].p), old.matrices[p].p, size_t(old.cap) * old.stride[p], cudaMemcpyDeviceToDevice, stream));
                if (old.aux_stride[p])
                    checked(cudaMemcpyAsync(const_cast<void *>(bank->matrices[p].aux), old.matrices[p].aux, size_t(old.cap) * old.aux_stride[p], cudaMemcpyDeviceToDevice, stream));
            }
            std::copy(old.ids.begin(), old.ids.end(), bank->ids.begin()); std::copy(old.ages.begin(), old.ages.end(), bank->ages.begin());
            keep.clear();
        }
        for (size_t k = 0; k < keep.size();) {
            size_t run = 1;
            while (k + run < keep.size() && size_t(from[k + run]) == size_t(from[k]) + run) ++run;
            const size_t j = size_t(from[k]);
            for (int p = 0; p < 3; ++p) {
                if (!old.stride[p]) continue;
                checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(bank->matrices[p].p)) + k * bank->stride[p],
                                        static_cast<const char *>(old.matrices[p].p) + j * old.stride[p], run * old.stride[p], cudaMemcpyDeviceToDevice, stream));
                if (old.aux_stride[p])
                    checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(bank->matrices[p].aux)) + k * bank->aux_stride[p],
                                            static_cast<const char *>(old.matrices[p].aux) + j * old.aux_stride[p], run * old.aux_stride[p], cudaMemcpyDeviceToDevice, stream));
            }
            for (size_t r = 0; r < run; ++r) {
                bank->ids[k + r] = keep[k + r];
                bank->ages[k + r] = old.ages[j + r];
                bank->scan_transient[k + r] = old.scan_transient[j + r];
            }
            k += run;
        }
        checked(cudaStreamSynchronize(stream));
        bank->touched = old.touched;
        ++counters.bank_drops; ++counters.bank_builds;
        old.synced = true;
        it->second = std::move(bank);  // the old bank's memory is freed here
        return true;
    }
    // The first bank of a layer with slots of their own size: its layout comes from the format, one slot of the widest
    // expert, and the table must agree with what the experts store (set_expert_layouts).
    bool describe_sized_types(int layer, const std::array<uint32_t, 3> & types,
                              const std::array<size_t, 3> & raw_bytes, bool throw_on_err) {
        const auto own = sized(layer);
        if (!own) return false;
        if (const auto c = saved_cap.find(layer); c != saved_cap.end() && c->second > 0) return true;
        auto fail = [&]() -> bool {
            if (throw_on_err) throw std::invalid_argument("mixed cache: slot sizes differ from the experts' layouts");
            return false;
        };
        std::array<Mat, 3> mat{}; std::array<size_t, 6> piece{}; std::array<uint32_t, 3> type{};
        const int f = ff_of(layer);
        for (int p = 0; p < 3; ++p) {
            const size_t widest = own->widest()[size_t(p)];
            if (!raw_bytes[size_t(p)]) { if (widest) return fail(); continue; }
            const int cols = p == 2 ? f : hidden, rows = p == 2 ? hidden : f;
            const auto * format = expert_weight_format(types[size_t(p)]); const auto * of = layouts_of(layer, p);
            size_t slot = 0;
            if (!format || !format->expert_slot_layout(types[size_t(p)], rows, cols, raw_bytes[size_t(p)], slot) ||
                slot != widest || slot > UINT32_MAX) return fail();
            for (int e = 0; e < experts; ++e)
                if (own->of(e)[size_t(p)] != (of ? format->expert_layout_bytes(rows, cols, (*of)[size_t(e)]) : slot)) return fail();
            format->check_expert_support();
            format->warm_expert_bank(rows, cols, slot);
            type[size_t(p)] = types[size_t(p)]; piece[size_t(2 * p)] = slot;
            mat[size_t(p)] = {nullptr, types[size_t(p)], rows, cols, nullptr, format, nullptr, uint32_t(slot)};
        }
        saved_mat[layer] = mat; saved_piece[layer] = piece; saved_type[layer] = type; saved_cap[layer] = 1;
        return true;
    }
    void describe_sized(int layer, const std::array<ExpertPayload, 3> & sample) {
        std::array<uint32_t, 3> types{}; std::array<size_t, 3> raw_bytes{};
        for (int p = 0; p < 3; ++p) {
            types[size_t(p)] = sample[p].type;
            raw_bytes[size_t(p)] = sample[p].bytes.data ? sample[p].bytes.size : 0u;
        }
        (void) describe_sized_types(layer, types, raw_bytes, /*throw_on_err=*/true);
    }
    std::unique_ptr<Bank> create(int layer, const std::array<ExpertPayload, 3> & sample, int capacity) {
        auto bank = std::make_unique<Bank>(*this, layer, capacity);
        bank->sized = sized(layer);
        if (bank->sized) {
            if (!saved_cap.count(layer)) describe_sized(layer, sample);
            bank->table = bank->sized->table(capacity);
            for (size_t p = 0; p < 3; ++p) {
                uint64_t at = 0;
                for (const auto & slot : bank->table) { bank->offsets[p].push_back(at); at += slot[p]; }
            }
        }
        // a layer whose bank existed before: its per-slot layout is known, so the bank is just device memory at any slot
        // count (no zero payload repacked on the CPU and uploaded: a slot tier refill at a new size took 4.8 s instead of
        // 0.76 s); every slot starts empty and is written before it is read
        if (const auto c = saved_cap.find(layer); c != saved_cap.end() && c->second > 0) {
            const auto & sm = saved_mat.at(layer); const auto & sp = saved_piece.at(layer); const auto & st = saved_type.at(layer);
            // one allocation carved into the six pieces, each followed by the same 64 KB tail upload() leaves: every
            // cudaMalloc / cudaFree costs ~1 ms (implicit sync), six per bank made a 32K refill's bank rebuilds ~0.2 s
            const size_t bytes = bank_cost(layer).at(capacity), total = bank_span_bytes(layer, capacity);
            char * base = static_cast<char *>(const_cast<void *>(upload(nullptr, bytes, bank->memory, layer, total - bytes)));
            for (int p = 0; p < 3; ++p) {
                bank->types[p] = st[size_t(p)]; bank->raw_stride[p] = sample[p].bytes.size;
                bank->stride[p] = sp[size_t(2 * p)]; bank->aux_stride[p] = sp[size_t(2 * p + 1)];
                if (!bank->stride[p]) { bank->matrices[p] = {}; continue; }
                Mat m = sm[size_t(p)]; m.rows = m.rows / c->second * capacity;
                m.p = base; base += expert_bank_piece_span(piece_bytes(layer, size_t(2 * p), capacity));
                m.aux = nullptr; if (bank->aux_stride[p]) { m.aux = base; base += expert_bank_piece_span(bank->aux_stride[p] * size_t(capacity)); }
                bank->matrices[p] = m;
            }
            if (bank->sized) {  // the offsets the kernels read, behind the pieces of the same allocation
                for (int p = 0; p < 3; ++p) {
                    if (!bank->stride[p] || !layouts_of(layer, p)) continue;  // one width in this projection: slot * stride
                    const auto & host = bank->offsets[size_t(p)];
                    char * dev = base + size_t(p) * (offset_table_bytes(capacity) / 3);
                    checked(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                    bank->matrices[p].meta = dev; bank->matrices[p].slot_offsets = host.data();
                }
                checked(cudaStreamSynchronize(stream));  // a kernel on any stream may read them
            }
            if (layer_down_col_major(*bank)) {
                (void) ensure_down_trans_buf(bank->stride[2] + bank->aux_stride[2], /*allow_fail=*/true);
            }
            return bank;
        }
        // Fast path for formats with load_into(): probe runtime format/layout on 1 single zero row
        // (avoiding a multi-hundred-MB zero vector, CPU zero-repack, pageable PCIe zero-upload, and dead
        // dense *_tune() launches), then allocate each projection's planes in one coalesced device buffer.
        std::array<Mat, 3> probed_mat{};
        std::array<size_t, 6> probed_piece{};
        bool all_fast_bank = true;
        for (int p = 0; p < 3 && all_fast_bank; ++p) {
            if (p == 0 && !sample[0].bytes.data && sample[0].bytes.size == 0) continue;
            if (sample[p].bytes.size > budget / capacity) throw std::invalid_argument("mixed cache: raw bank exceeds budget");
            Mat pm{};
            size_t st = 0, ax = 0;
            if (!probe_one_projection(layer, p, sample[p].type, sample[p].bytes.size, /*allow_slot_layout=*/false, pm, st, ax) ||
                (st + ax) > budget / size_t(capacity)) {
                all_fast_bank = false;
                break;
            }
            pm.rows = capacity * pm.rows;
            probed_mat[size_t(p)] = pm;
            probed_piece[size_t(2 * p)] = st;
            probed_piece[size_t(2 * p + 1)] = ax;
        }
        if (all_fast_bank) {
            for (int p = 0; p < 3; ++p) {
                const size_t st = probed_piece[size_t(2 * p)];
                const size_t ax = probed_piece[size_t(2 * p + 1)];
                if (!st) {
                    bank->types[p] = 0; bank->raw_stride[p] = 0; bank->stride[p] = 0; bank->aux_stride[p] = 0;
                    bank->matrices[p] = {};
                    continue;
                }
                const size_t st_b = st * size_t(capacity);
                const size_t ax_b = ax * size_t(capacity);
                const size_t span = expert_bank_piece_span(st_b) + (ax_b ? expert_bank_piece_span(ax_b) : 0);
                char * base = static_cast<char *>(const_cast<void *>(
                    upload(nullptr, st_b + ax_b, bank->memory, layer, span - (st_b + ax_b))));
                bank->types[p] = sample[p].type;
                bank->raw_stride[p] = sample[p].bytes.size;
                bank->stride[p] = st;
                bank->aux_stride[p] = ax;
                Mat m = probed_mat[size_t(p)];
                m.p = base;
                m.aux = ax_b ? (base + expert_bank_piece_span(st_b)) : nullptr;
                bank->matrices[p] = m;
            }
        } else {
            const int f = ff_of(layer);
            for (int p = 0; p < 3; ++p) {
                if (p == 0 && !sample[0].bytes.data && sample[0].bytes.size == 0) {
                    bank->types[0] = 0; bank->raw_stride[0] = 0; bank->stride[0] = 0; bank->aux_stride[0] = 0;
                    bank->matrices[0] = {};
                    continue;
                }
                const int cols = p == 2 ? f : hidden, rows = p == 2 ? hidden : f;
                if (sample[p].bytes.size > budget / capacity) throw std::invalid_argument("mixed cache: raw bank exceeds budget");
                bank->types[p] = sample[p].type; bank->raw_stride[p] = sample[p].bytes.size;
                const auto * format = expert_weight_format(sample[p].type);
                size_t slot = 0;
                if (format->expert_slot_layout(sample[p].type, rows, cols, sample[p].bytes.size, slot)) {
                    format->check_expert_support();
                    format->warm_expert_bank(rows, cols, slot);
                    if (!slot || slot > budget / capacity || slot > UINT32_MAX)
                        throw std::invalid_argument("mixed cache: expert bank stride exceeds budget or layout limit");
                    bank->stride[p] = slot;
                    bank->matrices[p] = {upload(nullptr, slot * capacity, bank->memory, layer),
                                         sample[p].type, capacity * rows, cols, nullptr, format, nullptr, uint32_t(slot)};
                    if (tqllm::debug_on("mem"))
                        std::fprintf(stderr, "CACHE layer %d projection %d: %s (%u), %d slots x %zu bytes\n",
                                     layer, p, format->name(), sample[p].type, capacity, slot);
                    continue;
                }
                std::vector<char> zeros(sample[p].bytes.size * capacity, 0);
                Upload put = [&](const void * data, size_t bytes) { return upload(data, bytes, bank->memory, layer); };
                auto m = format->load(zeros, capacity * rows, cols, put, stream);
                if (!m.fmt || m.fmt->basis() != Basis::Plain || !m.fmt->row_bytes(cols))  // no grouped kernel: callers slice rows
                    throw std::invalid_argument("mixed cache: native grouped row layout unavailable");
                bank->stride[p] = m.fmt->row_bytes(cols) * rows;
                bank->aux_stride[p] = m.fmt->aux_row_bytes(cols) * rows;
                auto allocation_matches = [&](const void * ptr, size_t bytes) {
                    return std::any_of(bank->memory.begin(), bank->memory.end(), [&](const Allocation & a) { return a.p == ptr && a.bytes == bytes; });
                };
                if (!allocation_matches(m.p, bank->stride[p] * capacity) ||
                    (bank->aux_stride[p] && !allocation_matches(m.aux, bank->aux_stride[p] * capacity)))
                    throw std::invalid_argument("mixed cache: loader upload differs from native row layout");
                bank->matrices[p] = m;
            }
            checked(cudaStreamSynchronize(stream));
        }
        auto & sm = saved_mat[layer]; auto & sp = saved_piece[layer];
        for (int p = 0; p < 3; ++p) {
            sm[p] = bank->matrices[p]; sm[p].p = nullptr; sm[p].aux = nullptr;
            sp[2 * p] = bank->stride[p]; sp[2 * p + 1] = bank->aux_stride[p];
        }
        saved_type[layer] = bank->types; saved_cap[layer] = capacity;
        if (layer_down_col_major(*bank)) {
            (void) ensure_down_trans_buf(bank->stride[2] + bank->aux_stride[2], /*allow_fail=*/true);
        }
        return bank;
    }
};
// Victim policy (found by trace replay): a slot's value is its expert's use count decayed by time since last use, plus
// one while it was prefetched in the last 50 clock ticks; the lowest value is evicted, for demand misses and prefetches
// alike. Placement only: the model's output does not change.
constexpr double kValueDecay = 0.05;
// PCIe cards (the 3090): the lowest decayed use count instead, ties to the least recently used. The lifetime count above
// kept experts hot in earlier requests resident (replay of json / chat2 / 32K decode routing, each after other rows:
// 13-48 % more bank misses than LRU at 169 slots; decayed 0.9 per layer call: 7-30 % fewer than the lifetime rule).
template <class B> inline double slot_value(const B & bank, int j, uint64_t freq, uint64_t clock) {
    return double(freq) / (1.0 + kValueDecay * double(clock - bank.ages[j])) + (clock - bank.pf_age[j] < 50 && bank.pf_age[j] ? 1.0 : 0.0);
}
// fn(device address, offset in the host block, bytes) for each piece of expert `id` in `slot`; returns the bytes.
template <class Bank, class F>
inline size_t for_each_bank_plane(const Bank & bank, int slot, int id, F && fn, bool skip_down = false) {
    if (!bank.fits(slot, id)) throw std::logic_error("mixed cache: expert " + std::to_string(id) + " does not fit slot " + std::to_string(slot));
    const bool compact = bank.owner.compact_host_block(bank);
    size_t off = 0, unused = 0;  // off: in the host block (compact back-to-back or widest-stride)
    for (int p = 0; p < 3; ++p) {
        if (!bank.stride[p]) continue;
        if (skip_down && p == 2) {
            off += (compact ? bank.held_bytes(p, id) : bank.stride[p]) + bank.aux_stride[p];
            continue;
        }
        const auto & d = bank.matrices[p];
        const size_t bytes = bank.held_bytes(p, id);
        fn(static_cast<char *>(const_cast<void *>(d.p)) + bank.at(p, slot), off, bytes);
        if (compact) {
            off += bytes;
        } else {
            unused += bank.stride[p] - bytes;
            off += bank.stride[p];
        }
        if (bank.aux_stride[p]) {
            fn(static_cast<char *>(const_cast<void *>(d.aux)) + size_t(slot) * bank.aux_stride[p], off, bank.aux_stride[p]);
            off += bank.aux_stride[p];
        }
    }
    return off - unused;
}
template <class Bank>
inline size_t bank_down_plane_offset(const Bank & bank) noexcept {
    return bank.stride[0] + bank.aux_stride[0] + bank.stride[1] + bank.aux_stride[1];
}
}  // namespace tqllm
