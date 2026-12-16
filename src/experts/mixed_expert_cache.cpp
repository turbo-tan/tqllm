#include "tq3_expert_cache.hpp"
#include "cuda_compat.hpp"
#include "expert_bank_plan.hpp"
#include "moe_kernels.cuh"
#include "debug.hpp"
#include "device_free_cuda.hpp"
#include "tqueue.hpp"
#include "expert_prediction.hpp"
#include "host_expert_tier.hpp"
#include "quant_kernels.cuh"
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
#include <thread>
#include <mutex>

namespace tqllm {
namespace {
std::vector<const TQTrace *> & link_traces() { static std::vector<const TQTrace *> v; return v; }
void checked(cudaError_t s, int line = __builtin_LINE()) {
    if (s == cudaSuccess) return;
    if (s != cudaErrorMemoryAllocation) dump_expert_links(cudaGetErrorString(s));  // refusals for memory are routine
    throw std::runtime_error(std::string(cudaGetErrorString(s)) + " (mixed_expert_cache.cpp:" + std::to_string(line) + ")");
}
void maybe_tile_staged_expert(const Mat & m, int rows, int cols, size_t stride_bytes) {
    const int bpb = tqllm_cuda::is_tiled_experts() ? tqllm_cuda::tiled_block_bytes(m.fmt->expert_kernel_id()) : 0;
    if (bpb > 0 && rows % 16 == 0 && (cols / 32) % 4 == 0 && stride_bytes == size_t(rows) * (cols / 32) * size_t(bpb)) {
        thread_local std::vector<char> tmp;
        tmp.resize(stride_bytes);
        tqllm_cuda::tile_expert_rows(static_cast<const char *>(m.p), tmp.data(), rows, cols, bpb);
        std::memcpy(const_cast<void *>(m.p), tmp.data(), stride_bytes);
    }
}
}
void dump_expert_links(const char * why) {
    static bool dumped = false;
    if (dumped) return;
    dumped = true;
    for (const TQTrace * t : link_traces()) if (t->noted()) t->dump(stderr, why);
}
// guess copies on the link at once: a demand batch waits behind at most this many (expert_prediction.hpp holds the
// measurement); experts per staged prefetch batch: the staging buffer is reused in copy-stream order
constexpr int kLinkDepth = kGuessLinkDepth;
constexpr int kPfBatch = kGuessParkSpaces;
constexpr float kHeatDecay = 0.9f;
static bool host_coherent() {  // GB10-class: the GPU reads pageable host memory through the host page tables (C2C)
    static const bool v = [] { int dev = 0, on = 0; cudaGetDevice(&dev);
        return cudaDeviceGetAttribute(&on, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) == cudaSuccess && on; }();
    return v;
}
struct MixedExpertCache::State {
    struct Allocation { void * p; size_t bytes; };
    struct Bank {
        State & owner;
        std::vector<Allocation> memory;
        std::array<Mat, 3> matrices{};
        std::array<uint32_t, 3> types{};
        std::array<size_t, 3> raw_stride{}, stride{}, aux_stride{};
        int cap;
        std::vector<int> ids;
        std::vector<uint64_t> ages;
        uint64_t touched = 0;
        cudaEvent_t ready = nullptr; bool pending = false;
        cudaEvent_t released = nullptr; bool used = false;  // compute stream passed the bank's last routed matvec
        std::vector<uint8_t> speculative;  // slot filled by prefetch and not yet used by a prepare
        std::vector<uint8_t> inflight;     // slot written by the bank's pending prefetch (ready not yet waited for)
        std::vector<uint64_t> pf_age;      // clock of the slot's last prefetch fill (TQFN_VALUE_VICTIM)
        std::vector<uint8_t> dripping;     // set_drip_slot_waits: slot written by the drip batch in flight (drip_done)
        Bank(State & s, int c) : owner(s), cap(c), ids(c, -1), ages(c), speculative(c, 0), inflight(c, 0), pf_age(c, 0), dripping(c, 0) {}
        ~Bank() { if (ready) cudaEventDestroy(ready); if (released) cudaEventDestroy(released); owner.free(memory); }
    };
    int layers, experts, hidden, ff, capacity, active = -1;
    std::vector<int> layer_cap;  // per-layer slots (TQFN_LAYER_SLOTS); empty: capacity for every layer
    int cap_of(int layer) const { return layer_cap.empty() ? capacity : layer_cap[size_t(layer)]; }
    // Two slot tiers (set_layer_tiers): a layer's bank is built at its target when the free memory holds it, else at the
    // largest count that fits but never below its floor, instead of evicting other layers' whole banks (a long prompt's
    // attention state left two layers without room: each step their bank evicted another layer's, 67 -> 4.9 tok/s).
    std::vector<int> layer_target, layer_floor; size_t tier_keep = size_t(256) << 20;
    std::vector<int> layer_plan;  // the targets set_layer_tiers set (shrink_to_free lowers layer_target for one request's state)
    std::vector<char> planned;  // plan_slots sized the layer's next bank: prepare builds it at that size (no second decision)
    size_t slot_bytes(int layer) const {
        const auto it = saved_piece.find(layer); if (it == saved_piece.end()) return 0;
        size_t b = 0; for (size_t x : it->second) b += x; return b;
    }
    void choose_cap(int layer) {
        if (layer_target.empty() || layer_cap.empty()) return;
        const int target = layer_target[size_t(layer)], floor = layer_floor[size_t(layer)];
        const size_t per = slot_bytes(layer);
        if (!per) { layer_cap[size_t(layer)] = target; return; }
        // Water-fill only when full_bank (target >= experts) is achievable so full layers get device maps and zero evictions;
        // on partial small cards (target < experts), share free memory evenly so borrowed layers avoid starving down to low slots.
        const bool water_fill = target >= experts;
        size_t share = per, pending = 1, rem_half_floor = 0;
        for (int l = 0; l < layers; ++l) if (l != layer && !banks.count(l) && saved_piece.count(l)) {
            const size_t lb = slot_bytes(l);
            const int lf = l < int(layer_floor.size()) ? layer_floor[size_t(l)] : floor;
            const int lt = l < int(layer_target.size()) ? layer_target[size_t(l)] : target;
            share += lb; ++pending;
            rem_half_floor += lb * size_t(std::max(lf, lt / 2));
        }
        // each bank's up to six allocations carry upload()'s 64 KB tail beside the slots
        const size_t margin = tier_keep + pending * 6 * (size_t(64) << 10);
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        size_t avail = fr > margin ? fr - margin : 0;
        if (avail < (water_fill ? size_t(target) * per + rem_half_floor : size_t(target) * share)) {
            cudaMemPool_t pool; uint64_t res = 0, used = 0;
            if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &res) == cudaSuccess &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess && res > used) {
                cudaMemPoolTrimTo(pool, 0);
                cudaMemGetInfo(&fr, &tot);
                avail = fr > margin ? fr - margin : 0;
            }
        }
        if (water_fill && avail >= size_t(target) * per + rem_half_floor) {
            layer_cap[size_t(layer)] = target;
        } else {
            const size_t fit = share ? avail / share : 0;
            layer_cap[size_t(layer)] = int(std::clamp<size_t>(fit, size_t(floor), size_t(target)));
        }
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
    std::array<float, 256> heat_pow{};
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
    // Misses repack into this pinned buffer and copy straight into their slots (one sync per prepare).
    char * staging = nullptr; size_t staging_bytes = 0;
    char * staging_alt = nullptr; size_t staging_alt_bytes = 0;
    cudaEvent_t staging_ready = nullptr, staging_alt_ready = nullptr;
    bool staged_misses = false;
    char * device_staging = nullptr;  // prepacked misses: one upload per prepare, then device-side scatter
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
    cudaStream_t drip = nullptr; cudaEvent_t drip_done = nullptr; bool drip_flying = false;
    // set_drip_slot_waits: the drip marks the slots it writes instead of the bank's ready event; a prepare waits for the
    // batch only when it reads one of them, and never picks one as a victim while the batch flies
    bool drip_slots = false; std::vector<std::pair<int, int>> drip_marked;
    void drip_unmark() {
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
        ++counters.pf_pending; drip_unmark();
    }
    // paths that rebuild or rewrite banks without prepare()'s wait on a bank's ready event wait for the drip first
    void drip_quiesce() { if (drip_flying) { checked(cudaStreamSynchronize(drip)); drip_flying = false; } drip_unmark(); }
    // experts read from the GGUF on demand: the host RAM tier is the prepacked source (host_expert_tier.hpp). Its blocks
    // are reused once the miss stream has passed the epoch that last read them (tier_ev), or after a device sync (fence).
    HostExpertTier * tier = nullptr; cudaEvent_t tier_ev = nullptr; uint64_t tier_ev_mark = 0; bool tier_ev_pending = false;
    std::function<void()> tier_fence = [] { checked(cudaDeviceSynchronize()); };
    // every cache call opens an epoch; one event at a time tracks how far the copy stream got
    void tier_epoch() {
        if (!tier) return;
        if (tier_ev_pending) {
            const cudaError_t q = cudaEventQuery(tier_ev);
            if (q != cudaErrorNotReady) { checked(q); tier->complete(tier_ev_mark + 1); tier_ev_pending = false; }
        }
        const uint64_t closed = tier->mark();
        if (tier_ev_pending) return;
        if (!tier_ev) checked(cudaEventCreateWithFlags(&tier_ev, cudaEventDisableTiming));
        tier_ev_mark = closed;
        checked(cudaEventRecord(tier_ev, miss_stream ? miss_stream : stream)); tier_ev_pending = true;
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
        size_t poff = 0;
        for (int p = 0; p < 3; ++p) {
            const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
            size_t slot = 0;
            if (bank.matrices[p].fmt &&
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
        if (tier_ev) cudaEventDestroy(tier_ev);
        if (order_ev) cudaEventDestroy(order_ev);
        for (const auto & f : flights) cudaEventDestroy(f.done);
        for (cudaEvent_t e : spare_events) cudaEventDestroy(e);
        auto & traces = link_traces(); traces.erase(std::remove(traces.begin(), traces.end(), &trace), traces.end());
        if (own_miss) cudaStreamDestroy(own_miss);
        if (drip_done) cudaEventDestroy(drip_done);
        if (drip) cudaStreamDestroy(drip);
        banks.clear();
        if (staging_ready) cudaEventDestroy(staging_ready);
        if (staging_alt_ready) cudaEventDestroy(staging_alt_ready);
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
        heat_pow[0] = 1.f; for (size_t k = 1; k < heat_pow.size(); ++k) heat_pow[k] = heat_pow[k - 1] * kHeatDecay;
        mark.assign(size_t(e), 0u); where.assign(size_t(e), -1);
        link_traces().push_back(&trace);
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
    void free(std::vector<Allocation> & memory) {
        cudaDeviceSynchronize();  // a miss or prefetch copy may still write the bank, not only the compute stream
        for (const auto & a : memory) { cudaFree(a.p); live -= a.bytes; }
        memory.clear(); counters.device_bytes = live;
    }
    const void * upload(const void * host, size_t bytes, std::vector<Allocation> & owned, int protect) {
        if (!bytes || bytes > budget) throw std::invalid_argument("mixed cache: upload exceeds budget");
        // over budget or out of device memory, the victim is the most recently used other bank: layers run in a fixed
        // cycle, so the least recently used one is the next needed (every layer then evicted the next: all misses)
        while (live > budget - bytes) {
            auto victim = banks.end();
            for (auto it = banks.begin(); it != banks.end(); ++it)
                if (it->first != protect && (victim == banks.end() || it->second->touched > victim->second->touched)) victim = it;
            if (victim == banks.end()) throw std::invalid_argument("mixed cache: bank plus loader staging exceeds budget");
            for (int id : victim->second->ids) if (id >= 0) ++counters.evictions;
            ++counters.bank_drops; ++counters.drops_budget; banks.erase(victim);
        }
        void * p = nullptr;
        // + a tail: the MMQ kernels read the last row up to a multiple of 512 columns (ggml pads quantized matrices so).
        // The device can be fuller than at start-up (a long context's attention state): a failed allocation evicts a bank
        // the same way and tries again, so the bank count follows the free memory instead of failing the request
        cudaError_t e = cudaMalloc(&p, bytes + (size_t(64) << 10));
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
                std::fprintf(stderr, "CACHE oom: %.1f MB for layer %d failed with %.0f MB free, dropping layer %d's bank\n",
                             bytes / 1048576.0, protect, fr / 1048576.0, victim->first);
            }
            ++counters.bank_drops; ++counters.drops_oom; banks.erase(victim);
            e = cudaMalloc(&p, bytes + (size_t(64) << 10));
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
        uint64_t block = 0, bytes = 0;
        const int cols = projection == 2 ? ff : hidden, rows = projection == 2 ? hidden : ff;
        const auto * format = expert_weight_format(p.type);
        const auto invalid = [] { throw std::invalid_argument("mixed cache: source shape, type or byte count differs"); };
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
                   p.bytes.size != uint64_t(cols) * rows / block * bytes)
            invalid();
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
        if (int(keep.size()) > cap) keep.resize(size_t(cap));
        std::vector<int> from; from.reserve(keep.size());
        for (int id : keep) { int j = 0; while (j < old.cap && old.ids[size_t(j)] != id) ++j; if (j == old.cap) return false; from.push_back(j); }
        const size_t need = slot_bytes(layer) * size_t(cap) + 6 * (size_t(64) << 10);
        wait_misses_impl(); checked(cudaDeviceSynchronize());  // no kernel or copy may still use the old bank
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        if (live + need > budget || fr < need + keep_free) return false;
        auto bank = create(layer, std::array<ExpertPayload, 3>{}, cap);
        const size_t held = size_t(std::count_if(old.ids.begin(), old.ids.end(), [](int id) { return id >= 0; }));
        if (cap >= old.cap && keep.size() == held) {
            // a bank that grows and keeps every expert it held: its slots copied as they are (six copies, not six per
            // expert: a regrow after a 128K prompt spent ~10 ms per bank on per-expert copies); the new slots start empty
            for (int p = 0; p < 3; ++p) {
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
                checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(bank->matrices[p].p)) + k * bank->stride[p],
                                        static_cast<const char *>(old.matrices[p].p) + j * old.stride[p], run * old.stride[p], cudaMemcpyDeviceToDevice, stream));
                if (old.aux_stride[p])
                    checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(bank->matrices[p].aux)) + k * bank->aux_stride[p],
                                            static_cast<const char *>(old.matrices[p].aux) + j * old.aux_stride[p], run * old.aux_stride[p], cudaMemcpyDeviceToDevice, stream));
            }
            for (size_t r = 0; r < run; ++r) { bank->ids[k + r] = keep[k + r]; bank->ages[k + r] = old.ages[j + r]; }
            k += run;
        }
        checked(cudaStreamSynchronize(stream));
        bank->touched = old.touched;
        ++counters.bank_drops; ++counters.bank_builds;
        it->second = std::move(bank);  // the old bank's memory is freed here
        return true;
    }
    std::unique_ptr<Bank> create(int layer, const std::array<ExpertPayload, 3> & sample, int capacity) {
        auto bank = std::make_unique<Bank>(*this, capacity);
        // a layer whose bank existed before: its per-slot layout is known, so the bank is just device memory at any slot
        // count (no zero payload repacked on the CPU and uploaded: a slot tier refill at a new size took 4.8 s instead of
        // 0.76 s); every slot starts empty and is written before it is read
        if (const auto c = saved_cap.find(layer); c != saved_cap.end() && c->second > 0) {
            const int saved = c->second;
            const auto & sm = saved_mat.at(layer); const auto & sp = saved_piece.at(layer); const auto & st = saved_type.at(layer);
            // one allocation carved into the six pieces, each followed by the same 64 KB tail upload() leaves: every
            // cudaMalloc / cudaFree costs ~1 ms (implicit sync), six per bank made a 32K refill's bank rebuilds ~0.2 s
            const auto span = [](size_t b) { return (b + (size_t(64) << 10) + 4095) / 4096 * 4096; };
            size_t total = 0;
            for (int p = 0; p < 3; ++p) total += span(sp[size_t(2 * p)] * size_t(capacity)) + (sp[size_t(2 * p + 1)] ? span(sp[size_t(2 * p + 1)] * size_t(capacity)) : 0);
            char * base = static_cast<char *>(const_cast<void *>(upload(nullptr, total, bank->memory, layer)));
            for (int p = 0; p < 3; ++p) {
                bank->types[p] = st[size_t(p)]; bank->raw_stride[p] = sample[p].bytes.size;
                bank->stride[p] = sp[size_t(2 * p)]; bank->aux_stride[p] = sp[size_t(2 * p + 1)];
                Mat m = sm[size_t(p)]; m.rows = m.rows / saved * capacity;
                m.p = base; base += span(bank->stride[p] * size_t(capacity));
                m.aux = nullptr; if (bank->aux_stride[p]) { m.aux = base; base += span(bank->aux_stride[p] * size_t(capacity)); }
                bank->matrices[p] = m;
            }
            return bank;
        }
        for (int p = 0; p < 3; ++p) {
            const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
            if (sample[p].bytes.size > budget / capacity) throw std::invalid_argument("mixed cache: raw bank exceeds budget");
            bank->types[p] = sample[p].type; bank->raw_stride[p] = sample[p].bytes.size;
            const auto * format = expert_weight_format(sample[p].type);
            size_t slot = 0;
            if (format->expert_slot_layout(sample[p].type, rows, cols, sample[p].bytes.size, slot)) {
                format->check_expert_support();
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
        auto & sm = saved_mat[layer]; auto & sp = saved_piece[layer];
        for (int p = 0; p < 3; ++p) { sm[p] = bank->matrices[p]; sm[p].p = nullptr; sm[p].aux = nullptr; sp[2 * p] = bank->stride[p]; sp[2 * p + 1] = bank->aux_stride[p]; }
        saved_type[layer] = bank->types; saved_cap[layer] = capacity;
        return bank;
    }
};
MixedExpertCache::MixedExpertCache(int l, int e, int h, int f, int c, size_t b, Source s, cudaStream_t st)
    : state_(std::make_unique<State>(l, e, h, f, c, b, std::move(s), st)) {}
MixedExpertCache::~MixedExpertCache() = default;
// Victim policy (found by trace replay): a slot's value is its expert's use count decayed by time since last use, plus
// one while it was prefetched in the last 50 clock ticks; the lowest value is evicted, for demand misses and prefetches
// alike. Placement only: the model's output does not change.
constexpr double kValueDecay = 0.05;
// PCIe cards (the 3090): the lowest decayed use count instead, ties to the least recently used. The lifetime count above
// kept experts hot in earlier requests resident (replay of json / chat2 / 32K decode routing, each after other rows:
// 13-48 % more bank misses than LRU at 169 slots; decayed 0.9 per layer call: 7-30 % fewer than the lifetime rule).
template <class B> static double slot_value(const B & bank, int j, uint64_t freq, uint64_t clock) {
    return double(freq) / (1.0 + kValueDecay * double(clock - bank.ages[j])) + (clock - bank.pf_age[j] < 50 && bank.pf_age[j] ? 1.0 : 0.0);
}
std::vector<int> MixedExpertCache::prepare(int layer, const std::vector<int> & ids, int temporary_slots) {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers || ids.empty()) throw std::invalid_argument("mixed cache: invalid layer or empty assignments");
    if (temporary_slots < 0 || temporary_slots > s.experts) throw std::invalid_argument("mixed cache: invalid temporary bank capacity");
    if (!s.layer_calls.empty()) ++s.layer_calls[size_t(layer)];
    ++s.layer_uses[size_t(layer)];
    // flat bookkeeping (no set / map per call): generation stamp = membership, where[] = slot of a needed expert
    if (++s.gen == 0) { std::fill(s.mark.begin(), s.mark.end(), 0u); s.gen = 1; }
    std::vector<int> needed; needed.reserve(ids.size());
    for (int id : ids) {
        if (id < 0 || id >= s.experts) throw std::invalid_argument("mixed cache: expert out of range: layer=" + std::to_string(layer) + " id=" + std::to_string(id) + " experts=" + std::to_string(s.experts) + " n=" + std::to_string(ids.size()));
        if (s.mark[id] != s.gen) { s.mark[id] = s.gen; s.where[id] = -1; needed.push_back(id); }
    }
    std::sort(needed.begin(), needed.end());  // same order as the former std::set: same slot assignment
    auto is_needed = [&](int e) { return e >= 0 && s.mark[e] == s.gen; };
    const auto it = s.banks.find(layer);
    State::Bank * bank = it == s.banks.end() ? nullptr : it->second.get();
    if (!bank && !temporary_slots && !(layer < int(s.planned.size()) && s.planned[size_t(layer)])) s.choose_cap(layer);
    if (layer < int(s.planned.size())) s.planned[size_t(layer)] = 0;
    const int capacity = bank ? bank->cap : (temporary_slots ? temporary_slots : s.cap_of(layer));
    if (needed.size() > size_t(capacity)) throw std::invalid_argument("mixed cache: active set exceeds slots");
    if (s.miss_stream && s.active >= 0) {
        auto & prev = *s.banks.at(s.active);
        if (!prev.released) checked(cudaEventCreateWithFlags(&prev.released, cudaEventDisableTiming));
        checked(cudaEventRecord(prev.released, s.stream)); prev.used = true;
    }
    if (s.miss_pending) s.wait_misses_impl();
    if (bank && s.drip_slots && !s.drip_marked.empty()) {
        bool reads = false;
        for (int j = 0; j < bank->cap && !reads; ++j) reads = bank->dripping[size_t(j)] && is_needed(bank->ids[size_t(j)]);
        if (reads) s.drip_join();
    }
    if (bank && bank->pending) {
        ++s.counters.pf_pending;
        const bool running = bank->ready && cudaEventQuery(bank->ready) == cudaErrorNotReady;
        if (running) ++s.counters.pf_running;
        if (running) {  // the bank-wide wait below also covers copies of experts this call does not read
            for (int j = 0; j < bank->cap; ++j) if (bank->inflight[j] && !is_needed(bank->ids[j])) { ++s.counters.pf_waited_unread; break; }
        }
    }
    if (bank && bank->pending) {
        checked(cudaStreamWaitEvent(s.stream, bank->ready, 0));
        if (s.stream != cudaStreamPerThread) checked(cudaStreamWaitEvent(cudaStreamPerThread, bank->ready, 0));
        bank->pending = false; std::fill(bank->inflight.begin(), bank->inflight.end(), 0);
    }
    if (bank) for (int j = 0; j < bank->cap; ++j) if (is_needed(bank->ids[j])) {
        s.where[bank->ids[j]] = j;
        if (bank->speculative[j]) { ++s.prefetch_used; bank->speculative[j] = 0; }
    }
    struct Incoming {
        int id = -1;
        std::array<ExpertPayload, 3> payload{};
        const char * prepacked = nullptr;
    };
    std::vector<Incoming> incoming;
    std::vector<int> missing;
    for(int id:needed)if(s.where[id]<0)missing.push_back(id);
    struct UnpinTier { HostExpertTier * t; ~UnpinTier() { if (t) t->unpin_all(); } } unpin_tier{s.tier};
    if (s.tier) {  // every miss in the host tier (the ones it lacks read from the drive now), pinned until this call is done
        s.tier_epoch();
        if (!missing.empty()) s.tier->ensure(layer, missing, s.tier_fence);
    }
    const bool stream_payloads = s.async_batch_source && bank && !missing.empty();
    std::vector<std::shared_future<std::array<ExpertPayload,3>>> pending;
    if (stream_payloads) {
        if (!s.staged_misses || s.prepacked) throw std::invalid_argument("mixed cache: async source requires row-layout staged misses");
        pending = s.async_batch_source(layer, missing);
        if (pending.size() != missing.size()) throw std::invalid_argument("mixed cache: async source count mismatch");
        for (auto & future : pending) if (!future.valid()) throw std::invalid_argument("mixed cache: invalid async source future");
        for (int id : missing) incoming.push_back({id, {}, nullptr});
    } else if(s.batch_source && !missing.empty()) {
        auto payloads=s.batch_source(layer,missing);
        if(payloads.size()!=missing.size())throw std::invalid_argument("mixed cache: batch source count mismatch");
        for(size_t i=0;i<missing.size();++i) {
            for(int p=0;p<3;++p)s.validate(payloads[i][p],layer,p,bank);
            const char * pp = s.prepacked ? s.prepacked(layer, missing[i]) : nullptr;
            incoming.push_back({missing[i], std::move(payloads[i]), pp});
        }
    } else for(size_t i=0;i<missing.size();++i) {
        const int id=missing[i];
        const char * pp = s.prepacked ? s.prepacked(layer, id) : nullptr;
        if ((bank || i > 0) && pp != nullptr && !s.staged_misses) {
            incoming.push_back({id, {}, pp});
            continue;
        }
        auto payload=s.source(layer,id);
        for(int p=0;p<3;++p)s.validate(payload[p],layer,p,bank);
        incoming.push_back({id, std::move(payload), pp});
    }
    if (!bank) {
        const auto & first = incoming.front().payload;
        for (const auto & item : incoming) {
            const auto & payload = item.payload;
            if (!payload[0].bytes.data) continue;
            for (int p = 0; p < 3; ++p) {
                if (payload[p].type != first[p].type) throw std::invalid_argument("mixed cache: types vary within a layer projection");
                size_t slot = 0;
                if (first[p].bytes.size != payload[p].bytes.size &&
                    expert_weight_format(first[p].type)->expert_slot_layout(first[p].type, p == 2 ? s.hidden : s.ff,
                        p == 2 ? s.ff : s.hidden, first[p].bytes.size, slot))
                    throw std::invalid_argument("mixed cache: slot size varies within a layer projection");
            }
        }
        s.active = -1;
        auto created = s.create(layer, first, capacity); bank = created.get(); s.banks.emplace(layer, std::move(created)); ++s.counters.bank_builds;
        if (s.prepacked && s.registered) s.grow_pf(kPfBatch * State::expert_bytes(*bank));
    }
    for (const auto & item : incoming) s.validate_prepacked(*bank, item.prepacked);
    s.active = -1;
    if (s.staged_misses && !incoming.empty()) {
        if (!stream_payloads) for (const auto & item : incoming) for (int p=0;p<3;++p)
            if (!item.payload[p].row_layout || bank->aux_stride[p] || item.payload[p].bytes.size != bank->stride[p])
                throw std::invalid_argument("mixed cache: staged misses require bank-layout data without aux");
        std::swap(s.staging, s.staging_alt); std::swap(s.staging_bytes, s.staging_alt_bytes);
        std::swap(s.staging_ready, s.staging_alt_ready);
        if (s.staging_ready) checked(cudaEventSynchronize(s.staging_ready));
    }
    const bool split = s.miss_stream && ((s.registered && s.prepacked) || s.staged_misses);
    size_t need = 0;
    for (size_t k = 0; k < incoming.size(); ++k) {
        const bool direct_reg = !stream_payloads && s.prepacked && s.registered && split && !host_coherent() &&
                                incoming[k].prepacked != nullptr;
        if (!direct_reg) for (int p = 0; p < 3; ++p) need += bank->stride[p] + bank->aux_stride[p];
    }
    if (need > s.staging_bytes) {
        checked(cudaStreamSynchronize(s.stream)); if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
        if (s.staging) cudaFreeHost(s.staging);
        if (s.device_staging) { cudaFree(s.device_staging); s.device_staging = nullptr; }
        checked(cudaMallocHost(reinterpret_cast<void **>(&s.staging), need)); s.staging_bytes = need;
        if (tqllm::debug_on("mem")) std::fprintf(stderr, "STAGING grow layer %d: %zu experts, %.1f MB pinned%s\n", layer, incoming.size(), need / 1048576.0, s.prepacked ? " + device" : "");
        // device staging serves only an unregistered prepacked pack (one upload + scatter); a registered pack's misses go
        // straight into the slots (split: copy engine; else: kernel reads of pinned memory). 10-28: 0.65-1.4 GB of a 128K
        // decode's VRAM held unused
        if (s.prepacked && !s.registered) checked(cudaMalloc(reinterpret_cast<void **>(&s.device_staging), need));
    }
    struct Scatter { char * dst; size_t src, bytes; };
    std::vector<Scatter> scatter; std::vector<tqllm_cuda::ScatterItem> direct;
    // Host staging is rewritten below; registered prepacked misses never touch it (stream order guards device_staging).
    bool host_idle = false;
    auto idle_host = [&] { if (!host_idle) { if (!s.staged_misses) checked(cudaStreamSynchronize(s.stream)); host_idle = true; } };
    // Split mode: registered misses go to the miss stream once the compute stream has released this bank.
    cudaStream_t up = split ? s.miss_stream : s.stream;
    if (split && !incoming.empty() && bank->used) checked(cudaStreamWaitEvent(up, bank->released, 0));
    if (split && !incoming.empty() && bank->ready) checked(cudaStreamWaitEvent(up, bank->ready, 0));  // a victim may be an in-flight prefetch
    bool dma_issued = false;
    size_t offset = 0;
    size_t read_at = 0;
    std::vector<void *> batch_dst; std::vector<const void *> batch_src; std::vector<size_t> batch_bytes;
    std::vector<void *> back_dst; std::vector<const void *> back_src; std::vector<size_t> back_bytes;  // evicted experts back to the host tier
    // (id, target) of every miss queued into the batch below: bank->ids / s.where are committed immediately, as for every
    // other miss path (victim selection within this call relies on bank->ids[target] reading as occupied right away, and
    // MixedExpertCache::resident() scans bank->ids directly - deferring the commit until the copy succeeds let two misses
    // in the same call double-book a slot, caught by test-mixed-expert-cache). If the batch fails, every (id, target) here
    // is rolled back to -1 in the catch block below (10-29 review: without the rollback, a failed copy left the slot
    // reading as a permanent hit on stale bytes - the slot is never re-copied once it reads resident).
    // misses whose copy is deferred past the loop (batched DMA, zero-copy kernel reads, staged scatter): a later miss of the
    // same call that throws must take their residency back, or they read as hits on bytes never copied (GB10 takes the
    // zero-copy path, the 3090 the batched one)
    std::vector<std::pair<int, int>> batch_commit;
    std::vector<tqllm_cuda::ScatterItem> picked;  // parked experts: device-to-device into their slots, on the link stream
    auto flush_batch = [&] {
        if (!back_dst.empty()) {  // device to host first: the copies below overwrite those slots (same stream)
            checked(tqllm_cuda::memcpy_batch_async(back_dst.data(), back_src.data(), back_bytes.data(), back_dst.size(), up, true));
            back_dst.clear(); back_src.clear(); back_bytes.clear();
        }
        if (batch_dst.empty()) return;
        if (s.park) { s.reap(); s.counters.demand_behind_max = std::max<uint64_t>(s.counters.demand_behind_max, s.flights.size()); }
        checked(tqllm_cuda::memcpy_batch_async(batch_dst.data(), batch_src.data(), batch_bytes.data(), batch_dst.size(), up, true));
        batch_dst.clear(); batch_src.clear(); batch_bytes.clear();
    };
    // Misses that need the loader (a format conversion) are converted on worker threads first, each into its own slice of
    // the staging buffer, in the order the loop below uploads them: one thread faulting in and repacking one expert after
    // another was the whole miss cost (GLM-5.3 on a GB10: ~0.3 GB/s).
    struct Repacked { std::array<const void *, 3> p{}, aux{}; };
    std::vector<Repacked> repacked;
    size_t per_expert = 0;
    if (!incoming.empty()) for (int p = 0; p < 3; ++p) per_expert += bank->stride[p] + bank->aux_stride[p];
    bool all_loader = !stream_payloads && !s.staged_misses && incoming.size() > 1;
    if (all_loader && s.prepacked) for (const auto & item : incoming) if (item.prepacked) { all_loader = false; break; }
    if (all_loader) {
        idle_host();
        repacked.resize(incoming.size());
        std::atomic<size_t> next{0}; std::exception_ptr error; std::mutex error_mutex;
        auto work = [&] {
            for (size_t k; (k = next++) < incoming.size();) {
                try {
                    size_t at = k * per_expert;
                    const size_t end = at + per_expert;
                    for (int p = 0; p < 3; ++p) {
                        const int cols = p == 2 ? s.ff : s.hidden, rows = p == 2 ? s.hidden : s.ff;
                        Upload stage = [&](const void * data, size_t bytes) {
                            if (at + bytes > end) throw std::invalid_argument("mixed cache: repacked expert larger than its slot");
                            std::memcpy(s.staging + at, data, bytes); const void * where = s.staging + at; at += bytes; return where;
                        };
                        const auto & payload = incoming[k].payload[p];
                        const auto m = expert_weight_format(payload.type)->load(
                            std::vector<char>(payload.bytes.data, payload.bytes.data + payload.bytes.size), rows, cols, stage, nullptr);
                        if (m.fmt != bank->matrices[p].fmt || m.type != bank->matrices[p].type)
                            throw std::invalid_argument("mixed cache: per-expert runtime format changed");
                        maybe_tile_staged_expert(m, rows, cols, bank->stride[p]);
                        repacked[k].p[size_t(p)] = m.p; repacked[k].aux[size_t(p)] = m.aux;
                    }
                } catch (...) { std::lock_guard<std::mutex> lock(error_mutex); if (!error) error = std::current_exception(); }
            }
        };
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const size_t workers = std::min<size_t>(incoming.size(), std::min(16u, std::max(1u, hw / 2)));
        std::vector<std::thread> pool;
        for (size_t t = 1; t < workers; ++t) pool.emplace_back(work);
        work();
        for (auto & t : pool) t.join();
        if (error) std::rethrow_exception(error);
    }
    try {
    for (size_t inc_idx = 0; inc_idx < incoming.size(); ++inc_idx) {
        auto & item = incoming[inc_idx];
        const int id = item.id;
        auto & payload = item.payload;
        if (stream_payloads) {
            payload = pending[read_at].get(); pending[read_at++] = {};
            for (int p=0; p<3; ++p) {
                s.validate(payload[p],layer,p,bank);
                if (!payload[p].row_layout || bank->aux_stride[p] || payload[p].bytes.size != bank->stride[p])
                    throw std::invalid_argument("mixed cache: async source differs from bank row layout");
            }
        }
        int target = -1;
        double vt = 0;  // value of the current target (computed when it changes, not on every slot)
        const bool by_heat = !host_coherent();
        bool skipped_drip = false;
        for (int j = 0; j < bank->cap; ++j) {
            const int old = bank->ids[j]; if (is_needed(old)) continue;
            if (bank->dripping[size_t(j)]) { skipped_drip = true; continue; }  // the drip batch still writes it
            if (old < 0) { target = j; break; }
            if (by_heat) {
                const double vj = s.heat_of(layer, old);
                if (target < 0 || vj < vt || (vj == vt && bank->ages[j] < bank->ages[target])) { target = j; vt = vj; }
                continue;
            }
            const double vj = slot_value(*bank, j, s.frequency[size_t(layer) * s.experts + old], s.clock);
            if (target < 0 || vj < vt || (vj == vt && s.clock - bank->ages[j] < s.clock - bank->ages[target])) { target = j; vt = vj; }
        }
        if (target < 0 && skipped_drip) {  // every free victim is being dripped: wait for the batch, then take the stalest
            s.drip_join();
            for (int j = 0; j < bank->cap; ++j) {
                const int old = bank->ids[j]; if (is_needed(old)) continue;
                if (old < 0) { target = j; break; }
                if (target < 0 || bank->ages[j] < bank->ages[target]) target = j;
            }
        }
        if (target < 0) throw std::logic_error("mixed cache: no unpinned slot");
        bank->inflight[target] = 0;
        if (bank->ids[target] >= 0) ++s.counters.evictions;
        // a parked expert is in VRAM already: a hit with a device-to-device move, not a fetch
        const int pick_space = s.park && split && s.registered && !host_coherent() && State::expert_bytes(*bank) <= s.space_bytes
                             ? s.park->pickup({layer, id}) : -1;
        if (s.tier && split && bank->ids[target] >= 0 && !host_coherent())
            if (char * home = s.tier->demote(layer, bank->ids[target], s.tier_fence)) {
                size_t off = 0;
                for (int p = 0; p < 3; ++p) {
                    const auto & d = bank->matrices[p];
                    back_dst.push_back(home + off); back_src.push_back(static_cast<const char *>(d.p) + size_t(target) * bank->stride[p]);
                    back_bytes.push_back(bank->stride[p]); off += bank->stride[p];
                    if (bank->aux_stride[p]) {
                        back_dst.push_back(home + off); back_src.push_back(static_cast<const char *>(d.aux) + size_t(target) * bank->aux_stride[p]);
                        back_bytes.push_back(bank->aux_stride[p]); off += bank->aux_stride[p];
                    }
                }
                dma_issued = true;
            }
        s.note_evict(layer, *bank, target);
        if (pick_space < 0) s.note_fetch(layer, id, State::expert_bytes(*bank));
        bank->ids[target] = -1; bank->speculative[target] = 0;
        const char * packed_src = item.prepacked;  // resolved and validated once before sizing and upload
        // a host tier lends its blocks to the copy path only (the loader would upload an untiled layout into tiled banks)
        if (s.tier && !packed_src && pick_space < 0) throw std::runtime_error("mixed cache: no host tier block for a miss (tier too small)");
        if ((packed_src || pick_space >= 0) && s.registered && split && !host_coherent()) {
            // F25: on a PCIe GPU split-mode misses go by the copy engine straight into the slot on the miss stream: zero-copy kernels
            // beside the compute stream faulted / hung the 3090's front end in long decodes, and in compute-stream order they cost ~10 %
            // decode. GB10 (C2C, coherent host memory) never faulted and reads host memory faster by kernel: it keeps zero-copy.
            // queued here, submitted as one cudaMemcpyBatchAsync after the loop (same stream position: nothing else is
            // enqueued on `up` in between); perf test 10-29 on the 3090: 1.6 -> 0.45 us of host per copy, 24.0 -> 26.1 GB/s
            size_t off = 0;
            const TQKey key{layer, id};
            const bool flying = s.queue.in_flight(key);
            const int space = pick_space;
            if (space >= 0) {  // a guess brought it: no second copy over the link (its copy is ahead on this stream)
                if (flying) (void) s.queue.demand(key);
                const char * from = s.pf_staging + size_t(space) * s.space_bytes;
                for (int p = 0; p < 3; ++p) {
                    const auto & d = bank->matrices[p];
                    picked.push_back({from + off, static_cast<char *>(const_cast<void *>(d.p)) + size_t(target) * bank->stride[p], bank->stride[p]});
                    off += bank->stride[p];
                    if (bank->aux_stride[p]) {
                        picked.push_back({from + off, static_cast<char *>(const_cast<void *>(d.aux)) + size_t(target) * bank->aux_stride[p], bank->aux_stride[p]});
                        off += bank->aux_stride[p];
                    }
                }
                ++s.counters.pickups; ++s.prefetch_used;
                if (s.tier) s.tier->release(layer, id);
                s.trace.note(TQTrace::Pickup, key, space, picked[picked.size() - 1].dst, from, off);
                batch_commit.push_back({id, target});
            } else {
            (void) s.queue.demand(key);
            s.trace.note(TQTrace::Demand, key, -1, static_cast<char *>(const_cast<void *>(bank->matrices[0].p)) + size_t(target) * bank->stride[0], packed_src, State::expert_bytes(*bank));
            for (int p = 0; p < 3; ++p) {
                const auto & d = bank->matrices[p];
                batch_dst.push_back(static_cast<char *>(const_cast<void *>(d.p)) + size_t(target) * bank->stride[p]);
                batch_src.push_back(packed_src + off); batch_bytes.push_back(bank->stride[p]);
                off += bank->stride[p]; ++s.counters.miss_copies;
                if (bank->aux_stride[p]) {
                    batch_dst.push_back(static_cast<char *>(const_cast<void *>(d.aux)) + size_t(target) * bank->aux_stride[p]);
                    batch_src.push_back(packed_src + off); batch_bytes.push_back(bank->aux_stride[p]);
                    off += bank->aux_stride[p]; ++s.counters.miss_copies;
                }
            }
            s.counters.transfer_bytes += off; s.counters.miss_copy_bytes += off; dma_issued = true;
            batch_commit.push_back({id, target});
            if (s.tier) s.tier->release(layer, id);  // exclusive: the bank holds it now (the block frees after this copy)
            }
        } else if (packed_src && s.registered) {
            // Kernel reads straight from pinned host memory: demand misses skip the H2D DMA queue behind prefetches.
            size_t off = 0;
            for (int p = 0; p < 3; ++p) {
                const auto & d = bank->matrices[p];
                direct.push_back({packed_src + off, static_cast<char *>(const_cast<void *>(d.p)) + size_t(target) * bank->stride[p], bank->stride[p]});
                off += bank->stride[p];
                if (bank->aux_stride[p]) {
                    direct.push_back({packed_src + off, static_cast<char *>(const_cast<void *>(d.aux)) + size_t(target) * bank->aux_stride[p], bank->aux_stride[p]});
                    off += bank->aux_stride[p];
                }
            }
            s.counters.transfer_bytes += off;
            batch_commit.push_back({id, target});
        } else if (packed_src) {
            size_t total = 0; for (int p = 0; p < 3; ++p) total += bank->stride[p] + bank->aux_stride[p];
            if (s.registered) checked(cudaMemcpyAsync(s.device_staging + offset, packed_src, total, cudaMemcpyHostToDevice, up));
            else { idle_host(); std::memcpy(s.staging + offset, packed_src, total); }
            for (int p = 0; p < 3; ++p) {
                const auto & destination = bank->matrices[p];
                scatter.push_back({static_cast<char *>(const_cast<void *>(destination.p)) + size_t(target) * bank->stride[p], offset, bank->stride[p]});
                offset += bank->stride[p];
                if (bank->aux_stride[p]) {
                    scatter.push_back({static_cast<char *>(const_cast<void *>(destination.aux)) + size_t(target) * bank->aux_stride[p], offset, bank->aux_stride[p]});
                    offset += bank->aux_stride[p];
                }
            }
            s.counters.transfer_bytes += total;
            batch_commit.push_back({id, target});
        } else
        for (int p = 0; p < 3 && (idle_host(), true); ++p) {
            const int cols = p == 2 ? s.ff : s.hidden, rows = p == 2 ? s.hidden : s.ff;
            // Repack straight into pinned staging; the loader's row data and aux land there back to back.
            std::vector<std::pair<const void *, size_t>> pieces;
            Upload stage = [&](const void * data, size_t bytes) {
                if (offset + bytes > s.staging_bytes) throw std::invalid_argument("mixed cache: staging overflow");
                std::memcpy(s.staging + offset, data, bytes); const void * at = s.staging + offset;
                offset += bytes; pieces.push_back({at, bytes}); return at;
            };
            if (!repacked.empty()) {
                const auto & r = repacked[inc_idx];
                const auto & destination = bank->matrices[p];
                checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(destination.p)) + size_t(target) * bank->stride[p],
                                        r.p[size_t(p)], bank->stride[p], cudaMemcpyHostToDevice, s.stream));
                s.counters.transfer_bytes += bank->stride[p];
                if (bank->aux_stride[p]) {
                    checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(destination.aux)) + size_t(target) * bank->aux_stride[p],
                                            r.aux[size_t(p)], bank->aux_stride[p], cudaMemcpyHostToDevice, s.stream));
                    s.counters.transfer_bytes += bank->aux_stride[p];
                }
                offset += bank->stride[p] + bank->aux_stride[p];
                continue;
            }
            if (s.staged_misses) {
                const auto & destination = bank->matrices[p];
                std::memcpy(s.staging + offset, payload[p].bytes.data, bank->stride[p]);
                checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(destination.p)) + size_t(target) * bank->stride[p],
                        s.staging + offset, bank->stride[p], cudaMemcpyHostToDevice, up));
                offset += bank->stride[p]; s.counters.transfer_bytes += bank->stride[p]; dma_issued = true;
                continue;
            }
            const auto m = expert_weight_format(payload[p].type)->load(
                std::vector<char>(payload[p].bytes.data, payload[p].bytes.data + payload[p].bytes.size), rows, cols, stage, nullptr);
            const auto & destination = bank->matrices[p];
            if (m.fmt != destination.fmt || m.type != destination.type) throw std::invalid_argument("mixed cache: per-expert runtime format changed");
            maybe_tile_staged_expert(m, rows, cols, bank->stride[p]);
            checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(destination.p)) + size_t(target) * bank->stride[p],
                                    m.p, bank->stride[p], cudaMemcpyHostToDevice, s.stream));
            s.counters.transfer_bytes += bank->stride[p];
            if (bank->aux_stride[p]) {
                checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(destination.aux)) + size_t(target) * bank->aux_stride[p],
                                        m.aux, bank->aux_stride[p], cudaMemcpyHostToDevice, s.stream));
                s.counters.transfer_bytes += bank->aux_stride[p];
            }
        }
        bank->ids[target] = id; bank->ages[target] = ++s.clock; bank->pf_age[target] = 0; s.where[id] = target;
        if (pick_space >= 0) ++s.counters.hits; else ++s.counters.misses;
        if (stream_payloads) payload = {}; // pinned staging owns the bytes until its completion event
    }
    flush_batch();
    } catch (...) {
        for (auto [id, target] : batch_commit) { if (bank->ids[target] == id) bank->ids[target] = -1; if (s.where[id] == target) s.where[id] = -1; }
        // A later read may fail after earlier records started DMA. Drain before staging can be reused.
        try { flush_batch(); } catch (...) {}
        if (dma_issued) checked(cudaStreamSynchronize(up));
        throw;
    }
    if (!scatter.empty()) {
        if (!s.registered) checked(cudaMemcpyAsync(s.device_staging, s.staging, offset, cudaMemcpyHostToDevice, s.stream));
        std::vector<tqllm_cuda::ScatterItem> items; items.reserve(scatter.size());
        for (const auto & c : scatter) items.push_back({s.device_staging + c.src, c.dst, c.bytes});
        tqllm_cuda::scatter_copy(items.data(), int(items.size()), s.registered ? up : s.stream);
    }
    constexpr int kZeroCopyParts = 2;  // blocks per item for kernel reads of pinned memory
    // Zero-copy misses: on the miss stream on GB10 (never faulted, fastest there); otherwise only without split mode.
    // Zero-copy kernel reads of pinned host memory only where the GPU reads host memory coherently (GB10): on PCIe GPUs
    // they fault the card's front end under load (F25, G2: Xid 31/32 in this and other processes), so misses without a
    // miss stream take the copy engine too
    if (!direct.empty() && host_coherent()) {
        s.counters.zero_copy_items += direct.size();
        tqllm_cuda::scatter_copy(direct.data(), int(direct.size()), split ? up : s.stream, kZeroCopyParts);
    } else
        for (const auto & d : direct) { checked(cudaMemcpyAsync(d.dst, d.src, d.bytes, cudaMemcpyHostToDevice, split ? up : s.stream)); ++s.counters.miss_copies; }
    if (!picked.empty()) tqllm_cuda::scatter_copy(picked.data(), int(picked.size()), up);
    if (s.staged_misses && dma_issued) {
        if (!s.staging_ready) checked(cudaEventCreateWithFlags(&s.staging_ready, cudaEventDisableTiming));
        checked(cudaEventRecord(s.staging_ready, up));
    }
    if (split && (!scatter.empty() || !direct.empty() || dma_issued || !picked.empty())) {
        if (!s.miss_done) checked(cudaEventCreateWithFlags(&s.miss_done, cudaEventDisableTiming));
        checked(cudaEventRecord(s.miss_done, up)); s.miss_pending = true;
    }
    // Not split: the copies above ran on the cache's own stream. A caller reading on cudaStreamPerThread (the other stream
    // every wait in this file covers) is not ordered behind them unless it waits here.
    if (!split && s.stream != cudaStreamPerThread && (!scatter.empty() || !direct.empty() || dma_issued || !picked.empty())) {
        if (!s.miss_done) checked(cudaEventCreateWithFlags(&s.miss_done, cudaEventDisableTiming));
        checked(cudaEventRecord(s.miss_done, s.stream)); checked(cudaStreamWaitEvent(cudaStreamPerThread, s.miss_done, 0));
    }
    if (s.park) {  // this layer runs now: its queued guesses are useless, its parked ones become dead letters
        s.queue.layer_ran(layer); s.park->set_running(layer); s.park->layer_passed(layer);
        if (split) s.pump();
    }
    s.missed.assign(ids.size(), 0);
    for (const auto & in : incoming) s.mark[in.id] = s.gen + 0x80000000u;  // tag misses for the per-assignment mask
    for (size_t a = 0; a < ids.size(); ++a) s.missed[a] = s.mark[ids[a]] == s.gen + 0x80000000u ? 1 : 0;
    for (const auto & in : incoming) s.mark[in.id] = s.gen;
    s.counters.hits += needed.size() - incoming.size();
    std::vector<int> physical; physical.reserve(ids.size());
    for (int id : ids) { physical.push_back(s.where[id]); ++s.frequency[size_t(layer) * s.experts + id]; bank->ages[s.where[id]] = ++s.clock; }
    for (int id : needed) {
        const size_t k = size_t(layer) * s.experts + id;
        s.heat[k] = s.heat_of(layer, id) + 1.f; s.heat_at[k] = s.layer_uses[size_t(layer)];
    }
    bank->touched = ++s.clock; s.active = layer; return physical;
}
bool MixedExpertCache::prefetch_released(int layer, const std::vector<int> & ids, cudaStream_t copy) {
    auto & s = *state_;
    if (!s.prepacked || !s.registered || layer < 0 || layer >= s.layers || layer == s.active) return false;
    auto it = s.banks.find(layer);
    if (it == s.banks.end() || !it->second->used) return false;
    prefetch_impl(layer, ids, copy, true); return true;
}
void MixedExpertCache::prefetch(int layer, const std::vector<int> & ids, cudaStream_t copy) { prefetch_impl(layer, ids, copy, false); }
void MixedExpertCache::prefetch_impl(int layer, const std::vector<int> & ids, cudaStream_t copy, bool after_release) {
    auto & s = *state_;
    if (!s.prepacked || !s.registered || layer < 0 || layer >= s.layers) return;
    auto it = s.banks.find(layer); if (it == s.banks.end()) return;  // bank shape comes from a real prepare first
    auto * bank = it->second.get();
    if (!host_coherent()) {
        // PCIe: guesses go through the queue into the park (TQueue consumer); `copy` is not used, the link is the cache's own
        if (!s.miss_stream || !s.park || State::expert_bytes(*bank) > s.space_bytes) { ++s.counters.pf_skipped; return; }
        for (size_t q = 0; q < ids.size(); ++q) {
            const int id = ids[q]; if (id < 0 || id >= s.experts) continue;
            const TQKey key{layer, id};
            if (s.park->holds(key) || std::find(bank->ids.begin(), bank->ids.end(), id) != bank->ids.end()) continue;
            const auto before = s.queue.stats().pushed;
            s.queue.push(key, after_release ? 0 : int(q) >= s.pf_strict_from ? 2 : 1);  // released: the next token's own experts
            if (s.queue.stats().pushed != before) s.trace.note(TQTrace::Queued, key, -1, nullptr, nullptr, 0);
        }
        s.pump(); return;
    }
    if (s.tier) return;  // a host tier lends blocks to the TQueue link only
    // Keep the caller's rank order; entries from strict_from on (ranks 4-6) are only admitted over a stale or rarely
    // used victim (policy found by trace replay).
    std::vector<int> wanted; wanted.reserve(ids.size());
    {
        std::set<int> seen, resident(bank->ids.begin(), bank->ids.end());
        for (size_t q = 0; q < ids.size(); ++q) {
            const int id = ids[q];
            if (resident.count(id) || !seen.insert(id).second) continue;
            wanted.push_back(int(q) >= s.pf_strict_from ? -2 - id : id);  // negative: strict admission
        }
    }
    if (wanted.empty()) return;
    for (int wid : wanted) {
        const int id = wid < -1 ? -2 - wid : wid;
        if (id < 0 || id >= s.experts) continue;
        if (const char * src = s.prepacked(layer, id)) s.validate_prepacked(*bank, src);
    }
    std::set<int> keep(ids.begin(), ids.end());
    if (after_release) checked(cudaStreamWaitEvent(copy, bank->released, 0));  // last reader: the bank's previous use
    else {
        // The compute stream may still read this bank (previous token): order the copies after it.
        if (!s.order_ev) checked(cudaEventCreateWithFlags(&s.order_ev, cudaEventDisableTiming));
        checked(cudaEventRecord(s.order_ev, s.stream)); checked(cudaStreamWaitEvent(copy, s.order_ev, 0));
    }
    if (s.miss_pending) checked(cudaStreamWaitEvent(copy, s.miss_done, 0));  // demand misses keep the link first
    const size_t total = State::expert_bytes(*bank);
    constexpr int kCap = kPfBatch;
    if (!s.grow_pf(kCap * total)) { ++s.counters.pf_skipped; return; }
    std::vector<tqllm_cuda::ScatterItem> items; int staged = 0;
    auto flush = [&] {
        if (!items.empty()) tqllm_cuda::scatter_copy(items.data(), int(items.size()), copy);
        items.clear(); staged = 0;
    };
    for (int wid : wanted) {
        const bool strict = wid < -1; const int id = strict ? -2 - wid : wid;
        if (id < 0 || id >= s.experts) continue;
        int target = -1;
        for (int j = 0; j < bank->cap; ++j) {
            const int old = bank->ids[j]; if (keep.count(old) || bank->dripping[size_t(j)]) continue;
            if (target < 0 || old < 0) { target = j; if (old < 0) break; continue; }
            const double vj = slot_value(*bank, j, s.frequency[size_t(layer) * s.experts + old], s.clock);
            const double vt = slot_value(*bank, target, s.frequency[size_t(layer) * s.experts + bank->ids[target]], s.clock);
            if (vj < vt || (vj == vt && s.clock - bank->ages[j] < s.clock - bank->ages[target])) target = j;
        }
        if (target < 0) break;
        if (strict && bank->ids[target] >= 0) {
            const uint64_t age = s.clock - bank->ages[target], f = s.frequency[size_t(layer) * s.experts + bank->ids[target]];
            constexpr double decay = kValueDecay, mage = 8.0, mval = 2.0;  // a victim younger than mage with value >= mval stays
            constexpr uint64_t mf = 4;                                       // ... and so does one used >= mf times within 2 x mage
            const double val = double(f) / (1.0 + decay * double(age));
            if ((double(age) < mage && val >= mval) || (f >= mf && double(age) < 2 * mage)) continue;  // fresh or hot victim: skip
        }
        const char * src = s.prepacked(layer, id);
        if (!src) continue;
        if (bank->ids[target] >= 0) ++s.counters.evictions;
        s.note_evict(layer, *bank, target); s.note_fetch(layer, id, total);
        size_t off = 0;
        {
            if (staged == kCap) flush();
            char * stage = s.pf_staging + size_t(staged) * total;
            checked(cudaMemcpyAsync(stage, src, total, cudaMemcpyHostToDevice, copy));  // the expert's packed block in one DMA
            s.counters.pf_copy_bytes += total;
            for (int p = 0; p < 3; ++p) {
                const auto & d = bank->matrices[p];
                items.push_back({stage + off, static_cast<char *>(const_cast<void *>(d.p)) + size_t(target) * bank->stride[p], bank->stride[p]});
                off += bank->stride[p];
                if (bank->aux_stride[p]) {
                    items.push_back({stage + off, static_cast<char *>(const_cast<void *>(d.aux)) + size_t(target) * bank->aux_stride[p], bank->aux_stride[p]});
                    off += bank->aux_stride[p];
                }
            }
            ++staged;
        }
        s.counters.transfer_bytes += off; ++s.prefetch_count;
        bank->ids[target] = id; bank->ages[target] = ++s.clock; bank->speculative[target] = 1; bank->inflight[target] = 1; bank->pf_age[target] = s.clock;
        ++s.frequency[size_t(layer) * s.experts + id];
        keep.insert(id);
    }
    flush();
    if (!bank->ready) checked(cudaEventCreateWithFlags(&bank->ready, cudaEventDisableTiming));
    checked(cudaEventRecord(bank->ready, copy)); bank->pending = true;
}
void MixedExpertCache::queue_refill(int layer, const std::vector<int> & ids) {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers) return;
    std::vector<int> v;
    for (int id : ids) if (id >= 0 && id < s.experts) v.push_back(id);
    if (!s.drip_slots) {
        const uint64_t * f = s.frequency.data() + size_t(layer) * s.experts;
        std::stable_sort(v.begin(), v.end(), [f](int a, int b) { return f[a] > f[b]; });
    }
    if (v.empty()) s.refill_queue.erase(layer); else s.refill_queue[layer].assign(v.begin(), v.end());
}
bool MixedExpertCache::refill_queued() const { return !state_->refill_queue.empty(); }
int MixedExpertCache::drip_refill(size_t budget) {
    auto & s = *state_;
    if (s.refill_queue.empty()) return 0;
    if (!s.prepacked || !s.registered || s.tier) { s.refill_queue.clear(); return 0; }  // pageable or tiered source: misses only
    if (s.drip_flying) {
        const cudaError_t q = cudaEventQuery(s.drip_done);
        if (q == cudaErrorNotReady) return 0;
        checked(q); s.drip_flying = false;
    }
    s.drip_unmark();
    if (!s.drip) {
        int least = 0, greatest = 0; checked(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        checked(cudaStreamCreateWithPriority(&s.drip, cudaStreamNonBlocking, least));
        checked(cudaEventCreateWithFlags(&s.drip_done, cudaEventDisableTiming));
    }
    if (s.miss_pending && s.miss_done) checked(cudaStreamWaitEvent(s.drip, s.miss_done, 0));
    // the layers in the order they run: each bank's copies go together and its ready event follows them, so a layer's
    // next prepare waits for its own copies only (an event after the whole batch held the first layer for all of it)
    size_t per_layer = 0;
    for (const auto & [layer, q] : s.refill_queue) {
        const auto b = s.banks.find(layer);
        if (b != s.banks.end()) per_layer = std::max(per_layer, State::expert_bytes(*b->second));
    }
    const size_t quota = drip_quota(budget, per_layer, s.refill_queue.size());
    size_t used = 0; int issued = 0; bool recorded = false;
    struct DripFinish {
        State & s; int & issued; bool & recorded;
        ~DripFinish() { if (issued && !recorded) { (void) cudaEventRecord(s.drip_done, s.drip); s.drip_flying = true; } }
    } drip_finish{s, issued, recorded};
    std::vector<void *> batch_dst;
    std::vector<const void *> batch_src;
    std::vector<size_t> batch_bytes;
    struct Planned { int slot, id; const char * src; };
    std::vector<Planned> planned;
    for (auto it = s.refill_queue.begin(); it != s.refill_queue.end() && used < budget;) {
        const int layer = it->first; auto & q = it->second;
        const auto b = s.banks.find(layer);
        State::Bank * bank = b == s.banks.end() ? nullptr : b->second.get();
        planned.clear();
        size_t qi = 0;
        bool exhausted = false;
        if (bank) {
            size_t plan_used = used;
            const size_t exp_bytes = State::expert_bytes(*bank);
            int next_slot = 0;
            while (planned.size() < quota && plan_used < budget) {
                int slot = -1;
                while (next_slot < bank->cap) {
                    if (bank->ids[size_t(next_slot)] < 0) { slot = next_slot++; break; }
                    ++next_slot;
                }
                while (qi < q.size() &&
                       (std::find(bank->ids.begin(), bank->ids.end(), q[qi]) != bank->ids.end() ||
                        std::any_of(planned.begin(), planned.end(), [&](const Planned & p) { return p.id == q[qi]; })))
                    ++qi;
                const char * src = slot >= 0 && qi < q.size() ? s.prepacked(layer, q[qi]) : nullptr;
                if (!src) { exhausted = true; break; }  // no empty slot or nothing left
                s.validate_prepacked(*bank, src);
                planned.push_back({slot, q[qi], src});
                plan_used += exp_bytes;
                ++qi;
            }
        }
        if (exhausted) q.clear();
        else if (qi > 0) q.erase(q.begin(), q.begin() + ptrdiff_t(qi));
        int here = 0;
        batch_dst.clear(); batch_src.clear(); batch_bytes.clear();
        for (const auto & item : planned) {
            const int slot = item.slot, id = item.id;
            const char * src = item.src;
            if (!here && bank->used && bank->released) checked(cudaStreamWaitEvent(s.drip, bank->released, 0));
            if (!here && bank->pending && bank->ready) checked(cudaStreamWaitEvent(s.drip, bank->ready, 0));
            size_t off = 0;
            for (int p = 0; p < 3; ++p) {
                const auto & d = bank->matrices[p];
                batch_dst.push_back(static_cast<char *>(const_cast<void *>(d.p)) + size_t(slot) * bank->stride[p]);
                batch_src.push_back(src + off);
                batch_bytes.push_back(bank->stride[p]);
                off += bank->stride[p];
                if (bank->aux_stride[p]) {
                    batch_dst.push_back(static_cast<char *>(const_cast<void *>(d.aux)) + size_t(slot) * bank->aux_stride[p]);
                    batch_src.push_back(src + off);
                    batch_bytes.push_back(bank->aux_stride[p]);
                    off += bank->aux_stride[p];
                }
            }
            // age 0: a queued expert the answer does not route to is the first victim, never one it uses
            bank->ids[size_t(slot)] = id; bank->ages[size_t(slot)] = 0;
            if (s.drip_slots) { bank->dripping[size_t(slot)] = 1; s.drip_marked.push_back({layer, slot}); }
            else bank->inflight[size_t(slot)] = 1;
            s.counters.transfer_bytes += off; s.counters.pf_copy_bytes += off; ++s.prefetch_count;
            used += off; ++issued; ++here;
        }
        if (!batch_dst.empty())
            checked(tqllm_cuda::memcpy_batch_async(batch_dst.data(), batch_src.data(), batch_bytes.data(), batch_dst.size(), s.drip, true));
        if (here && !s.drip_slots) {
            if (!bank->ready) checked(cudaEventCreateWithFlags(&bank->ready, cudaEventDisableTiming));
            checked(cudaEventRecord(bank->ready, s.drip)); bank->pending = true;
        }
        if (!bank || q.empty()) it = s.refill_queue.erase(it); else ++it;
    }
    if (tqllm::debug_on("drip")) {
        size_t left = 0; for (const auto & [l, q] : s.refill_queue) left += q.size();
        std::fprintf(stderr, "DRIP %d experts %.1f MB, %zu layers / %zu experts still queued\n", issued, used / 1048576.0, s.refill_queue.size(), left);
    }
    if (issued) { checked(cudaEventRecord(s.drip_done, s.drip)); s.drip_flying = true; recorded = true; }
    return issued;
}
void MixedExpertCache::set_miss_stream(cudaStream_t m) {
    auto & s = *state_;
    if (!m) { if (s.own_miss) checked(cudaStreamSynchronize(s.own_miss)); s.miss_stream = nullptr; s.bound = nullptr; return; }
    s.bound = m;
    if (!s.own_miss) {
        int least = 0, greatest = 0; checked(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        checked(cudaStreamCreateWithPriority(&s.own_miss, cudaStreamNonBlocking, greatest));
    }
    s.miss_stream = s.own_miss;
}
void MixedExpertCache::release_miss_stream(cudaStream_t mine) { if (mine && state_->bound == mine) set_miss_stream(nullptr); }
void MixedExpertCache::set_drip_slot_waits(bool on) { auto & s = *state_; s.drip_quiesce(); s.drip_slots = on; }
void MixedExpertCache::set_prefetch_strict(int from) { state_->pf_strict_from = from; }
void MixedExpertCache::set_guess_link_depth(int depth) { state_->queue.set_max_inflight(depth); }
bool MixedExpertCache::resident(int layer, int expert) const {
    const auto & s = *state_; auto it = s.banks.find(layer); if (it == s.banks.end()) return false;
    for (int id : it->second->ids) if (id == expert) return true;
    return false;
}
std::vector<int> MixedExpertCache::resident_experts(int layer) const {
    const auto it = state_->banks.find(layer);
    if (it == state_->banks.end()) return {};
    std::vector<int> ids;
    for (int id : it->second->ids) if (id >= 0) ids.push_back(id);
    std::sort(ids.begin(), ids.end());
    return ids;
}
std::vector<int> MixedExpertCache::hot_resident_experts(int layer) const {
    const auto & s = *state_;
    const auto it = s.banks.find(layer);
    if (it == s.banks.end()) return {};
    struct Entry { int id; float h; uint64_t fq; uint64_t age; };
    std::vector<Entry> rows;
    rows.reserve(size_t(it->second->cap));
    for (int j = 0; j < it->second->cap; ++j) {
        const int id = it->second->ids[size_t(j)];
        if (id < 0) continue;
        rows.push_back({id, s.heat_of(layer, id), s.frequency[size_t(layer) * s.experts + size_t(id)], it->second->ages[size_t(j)]});
    }
    std::sort(rows.begin(), rows.end(), [](const Entry & a, const Entry & b) {
        if (a.h != b.h) return a.h > b.h;
        if (a.fq != b.fq) return a.fq > b.fq;
        if (a.age != b.age) return a.age > b.age;
        return a.id < b.id;
    });
    std::vector<int> ids; ids.reserve(rows.size());
    for (const auto & r : rows) ids.push_back(r.id);
    return ids;
}
bool MixedExpertCache::full_bank(int layer, std::vector<int> & slot_of) const {
    const auto & s = *state_; auto it = s.banks.find(layer);
    if (it == s.banks.end() || it->second->pending || int(it->second->ids.size()) < s.experts) return false;
    for (uint8_t f : it->second->inflight) if (f) return false;
    for (uint8_t f : it->second->dripping) if (f) return false;
    slot_of.assign(size_t(s.experts), -1); int found = 0;
    const auto & ids = it->second->ids;
    for (int slot = 0; slot < int(ids.size()); ++slot)
        if (ids[slot] >= 0 && ids[slot] < s.experts && slot_of[size_t(ids[slot])] < 0) { slot_of[size_t(ids[slot])] = slot; ++found; }
    return found == s.experts;
}
void MixedExpertCache::set_batch_source(BatchSource source) { state_->batch_source=std::move(source); }
void MixedExpertCache::set_async_batch_source(AsyncBatchSource source) { state_->async_batch_source=std::move(source); }
void MixedExpertCache::set_staged_misses(bool enabled) {
    auto & s = *state_; checked(cudaStreamSynchronize(s.stream));
    if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
    s.staged_misses = enabled;
}
bool MixedExpertCache::split() const { return state_->miss_stream && ((state_->registered && state_->prepacked) || state_->staged_misses); }
const std::vector<uint8_t> & MixedExpertCache::last_missed() const { return state_->missed; }
void MixedExpertCache::wait_misses() { state_->wait_misses_impl(); }
uint64_t MixedExpertCache::prefetched() const { return state_->prefetch_count; }
uint64_t MixedExpertCache::prefetch_used() const { return state_->prefetch_used; }
void MixedExpertCache::set_prepacked(Prepacked p, bool registered) { state_->prepacked = std::move(p); state_->registered = registered; }
void MixedExpertCache::set_host_tier(HostExpertTier * tier) {
    auto & s = *state_; s.tier = tier;
    if (tier) { s.prepacked = [tier](int layer, int id) -> const char * { return tier->find(layer, id); }; s.registered = true; }
    else { s.prepacked = nullptr; s.registered = false; }
}
HostExpertTier * MixedExpertCache::host_tier() const { return state_->tier; }
void MixedExpertCache::tier_before(cudaStream_t other) {
    auto & s = *state_; if (!s.tier) return;
    if (!s.order_ev) checked(cudaEventCreateWithFlags(&s.order_ev, cudaEventDisableTiming));
    checked(cudaEventRecord(s.order_ev, s.miss_stream ? s.miss_stream : s.stream)); checked(cudaStreamWaitEvent(other, s.order_ev, 0));
}
void MixedExpertCache::tier_after(cudaEvent_t done) {
    auto & s = *state_; if (!s.tier) return;
    checked(cudaStreamWaitEvent(s.miss_stream ? s.miss_stream : s.stream, done, 0));
}
Mat MixedExpertCache::gate() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->banks.at(state_->active)->matrices[0]; }
Mat MixedExpertCache::up() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->banks.at(state_->active)->matrices[1]; }
Mat MixedExpertCache::down() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->banks.at(state_->active)->matrices[2]; }
ExpertCacheStats MixedExpertCache::stats() const {
    const auto & s = *state_; auto c = s.counters;
    const auto & q = s.queue.stats();
    c.pf_queued = q.pushed; c.pf_started = q.started; c.pf_expired = q.expired; c.pf_promoted = q.promoted; c.pf_shared = q.shared;
    if (s.park) c.late_pickups = s.park->stats().late_hits;
    return c;
}
void MixedExpertCache::dump_link(std::FILE * out, const char * why) const { state_->trace.dump(out, why); }
size_t MixedExpertCache::peak_device_bytes() const { return state_->peak; }
int MixedExpertCache::slots() const { auto & s = *state_; return s.layer_cap.empty() ? s.capacity : *std::max_element(s.layer_cap.begin(), s.layer_cap.end()); }
int MixedExpertCache::slots(int layer) const {
    const auto & s = *state_;
    const auto it = s.banks.find(layer);
    return it == s.banks.end() ? s.cap_of(layer) : it->second->cap;
}
void MixedExpertCache::set_layer_slots(const std::vector<int> & caps) {
    auto & s = *state_;
    if (!s.banks.empty()) throw std::logic_error("mixed cache: per-layer slots must be set before the first bank");
    if (int(caps.size()) != s.layers) throw std::invalid_argument("mixed cache: per-layer slots need one count per layer");
    for (int c : caps) if (c <= 0 || c > s.experts) throw std::invalid_argument("mixed cache: per-layer slot count out of range");
    s.layer_cap = caps;
}
void MixedExpertCache::set_layer_tiers(const std::vector<int> & floor, size_t keep_bytes) {
    auto & s = *state_; s.tier_keep = keep_bytes;
    if (int(floor.size()) != s.layers) throw std::invalid_argument("mixed cache: slot tiers need one floor per layer");
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);
    s.layer_target = s.layer_cap; s.layer_floor = floor; s.layer_plan = s.layer_target;
    for (int l = 0; l < s.layers; ++l) s.layer_floor[size_t(l)] = std::clamp(floor[size_t(l)], 1, s.layer_target[size_t(l)]);
}
int MixedExpertCache::plan_slots(int layer) {
    auto & s = *state_;
    if (const auto it = s.banks.find(layer); it != s.banks.end()) return it->second->cap;
    s.choose_cap(layer);
    if (s.planned.empty()) s.planned.resize(size_t(s.layers));
    s.planned[size_t(layer)] = 1;
    return s.cap_of(layer);
}
int MixedExpertCache::temporary_bank_slots(int layer, int max_slots) const {
    const auto & s = *state_;
    const int target = s.layer_target.empty() ? s.cap_of(layer) : s.layer_target[size_t(layer)];
    return std::clamp(max_slots, 1, target);
}
bool MixedExpertCache::needs_regrow() const {
    const auto & s = *state_;
    if (s.layer_target.empty()) return false;
    if (!s.layer_plan.empty() && s.layer_target != s.layer_plan) return true;
    for (const auto & [l, b] : s.banks) {
        const int target = !s.layer_plan.empty() ? s.layer_plan[size_t(l)] : s.layer_target[size_t(l)];
        if (b->cap < target) return true;
    }
    return false;
}
int MixedExpertCache::regrow(size_t keep_free) {
    auto & s = *state_; s.drip_quiesce(); if (s.layer_target.empty()) return 0;
    // the targets go back to the plan: a shrink_to_free for an earlier request's state (a kept K/V grown for a longer
    // prompt) lowered them, and every later short request then ran on the smaller banks with the memory left free
    // (RTX 3090, 32K then 128K: 12.0 of 15.8 GB of banks and ~3.7 GB free for every short row after it)
    if (!s.layer_plan.empty()) s.layer_target = s.layer_plan;
    int n = 0;
    // a bank below its target is rebuilt at the target now, with the experts it held: releasing it for a later prepare
    // let the bank refill take the freed memory first, and decode then built those layers' banks by evicting others
    for (int l = 0; l < s.layers; ++l) {
        const auto it = s.banks.find(l);
        if (it == s.banks.end() || it->second->cap >= s.layer_target[size_t(l)]) continue;
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        const size_t grow = size_t(s.layer_target[size_t(l)] - it->second->cap) * s.slot_bytes(l);
        if (fr < keep_free + grow) continue;
        std::vector<int> held; for (int id : it->second->ids) if (id >= 0) held.push_back(id);
        const int was = s.layer_cap[size_t(l)]; ++n;
        s.layer_cap[size_t(l)] = s.layer_target[size_t(l)];
        if (s.rebuild_in_place(l, held, std::min(keep_free, size_t(64) << 20))) continue;
        s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = s.layer_target[size_t(l)];
        if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
        s.planned[size_t(l)] = 1;  // built at the target, not sized again by choose_cap
        if (!held.empty()) { (void) prepare(l, held); wait_misses(); }
    }
    return n;
}
int MixedExpertCache::shrink_to_free(size_t need, int floor_slots, bool preserve_full) {
    auto & s = *state_; s.drip_quiesce();
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);
    std::vector<int> caps(size_t(s.layers)), floor(size_t(s.layers), std::max(1, floor_slots)); std::vector<size_t> sb(size_t(s.layers));
    for (int l = 0; l < s.layers; ++l) {
        const auto it = s.banks.find(l);
        caps[size_t(l)] = it != s.banks.end() ? it->second->cap : s.cap_of(l); sb[size_t(l)] = it != s.banks.end() ? s.slot_bytes(l) : 0;
    }
    const auto next = preserve_full ? tqllm::shrink_waterfill_caps(caps, floor, sb, need)
                                    : tqllm::shrink_caps(caps, floor, sb, need);
    int n = 0;
    for (int l = 0; l < s.layers; ++l) {
        if (next[size_t(l)] >= caps[size_t(l)]) continue;
        const auto it = s.banks.find(l);
        if (it == s.banks.end()) continue;  // Rebuilding a previous bank can evict a later one.
        std::vector<int> held; for (int id : it->second->ids) if (id >= 0) held.push_back(id);
        const uint64_t * fq = s.frequency.data() + size_t(l) * s.experts;  // the most-used experts stay
        std::stable_sort(held.begin(), held.end(), [&](int a, int b) { return fq[a] > fq[b]; });
        if (int(held.size()) > next[size_t(l)]) held.resize(size_t(next[size_t(l)]));
        const int was = s.layer_cap[size_t(l)]; ++n;
        s.layer_cap[size_t(l)] = next[size_t(l)];
        if (!s.layer_target.empty()) s.layer_target[size_t(l)] = std::min(s.layer_target[size_t(l)], next[size_t(l)]);
        if (s.rebuild_in_place(l, held, size_t(64) << 20)) continue;
        s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = next[size_t(l)];
        if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
        s.planned[size_t(l)] = 1;  // built at this size, not sized again by choose_cap
        if (!held.empty()) { (void) prepare(l, held); wait_misses(); }
    }
    return n;
}
int MixedExpertCache::grow_into(size_t keep_free, int max_slots) {
    auto & s = *state_; s.drip_quiesce();
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);  // uniform slots: the per-layer caps start equal
    size_t per = 0; for (const auto & [l, b] : s.banks) per += s.slot_bytes(l);  // one more slot in every banked layer
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    if (!per || fr <= keep_free) return 0;
    const int add = int((fr - keep_free) / per);
    int n = 0;
    for (int l = 0; l < s.layers && add > 0; ++l) {
        const auto it = s.banks.find(l); if (it == s.banks.end()) continue;
        const int cur = it->second->cap, cap = std::min({cur + add, max_slots, s.experts});
        if (cap <= cur) continue;
        std::vector<int> want; std::vector<char> in(size_t(s.experts), 0);
        for (int id : it->second->ids) if (id >= 0) { want.push_back(id); in[size_t(id)] = 1; }
        const std::vector<int> held = want;
        std::vector<int> order(size_t(s.experts)); for (int e = 0; e < s.experts; ++e) order[size_t(e)] = e;
        const uint64_t * fq = s.frequency.data() + size_t(l) * s.experts;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return fq[a] > fq[b]; });
        for (int e : order) { if (int(want.size()) >= cap) break; if (!in[size_t(e)] && fq[e] > 0) { want.push_back(e); in[size_t(e)] = 1; } }
        const int was = s.layer_cap[size_t(l)]; ++n;
        s.layer_cap[size_t(l)] = cap;
        if (s.rebuild_in_place(l, held, std::min(keep_free, size_t(64) << 20))) {  // the held experts copied on the device; only the new ones come from the host
            const std::vector<int> extra(want.begin() + std::ptrdiff_t(held.size()), want.end());
            if (!extra.empty()) { (void) prepare(l, extra); wait_misses(); }
            continue;
        }
        s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = cap;
        if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
        s.planned[size_t(l)] = 1;  // built at this size, not sized again by choose_cap
        if (!want.empty()) { (void) prepare(l, want); wait_misses(); }
    }
    return n;
}
size_t MixedExpertCache::device_staging_bytes() const { return state_->device_staging ? state_->staging_bytes : 0; }
int MixedExpertCache::experts() const { return state_->experts; }
int MixedExpertCache::layers() const { return state_->layers; }
bool MixedExpertCache::bank_ready(int layer) const { return state_->banks.count(layer) != 0; }
MixedExpertCache::BankLayout MixedExpertCache::bank_layout(int layer) const {
    auto & s = *state_;
    if (!s.banks.count(layer)) {  // evicted: the remembered layout, no device pointers
        BankLayout l; const auto & sp = s.saved_piece.at(layer);
        for (int i = 0; i < 6; ++i) { l.piece[i] = sp[size_t(i)]; l.block += sp[size_t(i)]; }
        if (!s.prepacked) return l;
        if (s.tier) { l.host_tier = true; return l; }
        l.src0 = s.prepacked(layer, 0);
        if (!l.src0 || s.prepacked(layer, 1) != l.src0 + l.block) throw std::logic_error("mixed cache: prepacked blocks are not contiguous in the bank layout");
        return l;
    }
    const auto & b = *s.banks.at(layer);
    BankLayout l; int k = 0;
    for (int p = 0; p < 3; ++p) {
        l.dst[k] = static_cast<char *>(const_cast<void *>(b.matrices[p].p)); l.piece[k] = b.stride[p]; ++k;
        l.dst[k] = b.aux_stride[p] ? static_cast<char *>(const_cast<void *>(b.matrices[p].aux)) : nullptr; l.piece[k] = b.aux_stride[p]; ++k;
    }
    for (int i = 0; i < 6; ++i) l.block += l.piece[i];
    if (!s.prepacked) return l;  // sizes only
    if (s.tier) { l.host_tier = true; return l; }
    l.src0 = s.prepacked(layer, 0);
    if (!l.src0 || s.prepacked(layer, 1) != l.src0 + l.block) throw std::logic_error("mixed cache: prepacked blocks are not contiguous in the bank layout");
    return l;
}
MixedExpertCache::BankState MixedExpertCache::bank_state(int layer) const {
    auto & s = *state_; auto & b = *s.banks.at(layer);
    s.wait_misses_impl(); checked(cudaDeviceSynchronize()); b.pending = false;
    BankState st; st.ids = b.ids; st.ages = b.ages;
    st.freq.assign(s.frequency.begin() + size_t(layer) * s.experts, s.frequency.begin() + size_t(layer + 1) * s.experts);
    return st;
}
void MixedExpertCache::bank_import(int layer, const BankState & st) {
    auto & s = *state_; s.drip_quiesce(); auto & b = *s.banks.at(layer);
    if (int(st.ids.size()) != b.cap || int(st.ages.size()) != b.cap || int(st.freq.size()) != s.experts)
        throw std::invalid_argument("mixed cache: imported bank state has the wrong shape");
    b.ids = st.ids; b.ages = st.ages; std::fill(b.speculative.begin(), b.speculative.end(), 0); std::fill(b.inflight.begin(), b.inflight.end(), 0); std::fill(b.pf_age.begin(), b.pf_age.end(), 0);
    std::copy(st.freq.begin(), st.freq.end(), s.frequency.begin() + size_t(layer) * s.experts);
}
Mat MixedExpertCache::bank_mat(int layer, int projection) const {
    const auto & s = *state_; const auto it = s.banks.find(layer);
    return it != s.banks.end() ? it->second->matrices.at(projection) : s.saved_mat.at(layer).at(size_t(projection));
}
bool MixedExpertCache::has_layout(int layer) const { return state_->saved_mat.count(layer) != 0; }
void MixedExpertCache::reserve_staging(int min_cap) {
    auto & s = *state_; size_t need = 0;
    for (const auto & [l, b] : s.banks) { size_t e = 0; for (int p = 0; p < 3; ++p) e += b->stride[p] + b->aux_stride[p]; need = std::max(need, e * size_t(std::max(b->cap, min_cap))); }
    if (need <= s.staging_bytes) return;
    checked(cudaStreamSynchronize(s.stream)); if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
    if (s.staging) cudaFreeHost(s.staging);
    if (s.device_staging) { cudaFree(s.device_staging); s.device_staging = nullptr; }
    checked(cudaMallocHost(reinterpret_cast<void **>(&s.staging), need)); s.staging_bytes = need;
    if (s.prepacked && !s.registered) checked(cudaMalloc(reinterpret_cast<void **>(&s.device_staging), need));  // see prepare
}
std::vector<int> MixedExpertCache::evict_until_free(size_t want, int protect) {
    auto & s = *state_; std::vector<int> out;
    s.wait_misses_impl(); checked(cudaDeviceSynchronize());  // no kernel or copy may still use a victim
    for (;;) {
        if (tqllm::device_free_bytes() >= want) break;
        auto victim = s.banks.end();
        for (auto it = s.banks.begin(); it != s.banks.end(); ++it)
            if (it->first != protect && (victim == s.banks.end() || it->second->touched < victim->second->touched)) victim = it;
        if (victim == s.banks.end()) break;
        for (int id : victim->second->ids) if (id >= 0) ++s.counters.evictions;
        if (s.active == victim->first) s.active = -1;
        out.push_back(victim->first); ++s.counters.bank_drops; s.banks.erase(victim);
    }
    return out;
}
std::vector<int> MixedExpertCache::banks_lru() const {
    auto & s = *state_; std::vector<std::pair<uint64_t, int>> v;
    for (const auto & [l, b] : s.banks) v.emplace_back(b->touched, l);
    std::sort(v.begin(), v.end());
    std::vector<int> out; for (const auto & p : v) out.push_back(p.second);
    return out;
}
size_t MixedExpertCache::bank_bytes(int layer) const {
    auto & s = *state_; const auto it = s.banks.find(layer); if (it == s.banks.end()) return 0;
    size_t b = 0; for (const auto & a : it->second->memory) b += a.bytes;
    return b;
}
void MixedExpertCache::release_bank(int layer) {
    auto & s = *state_; const auto it = s.banks.find(layer); if (it == s.banks.end()) return;
    s.wait_misses_impl(); checked(cudaDeviceSynchronize()); s.drip_quiesce();  // no kernel or copy may still use the bank
    if (s.tier && !host_coherent()) {  // its experts back to the host tier (a prompt borrowed the bank: decode needs them again)
        auto & b = *it->second; std::vector<void *> dst; std::vector<const void *> src; std::vector<size_t> bytes;
        for (int j = 0; j < b.cap; ++j) {
            if (b.ids[size_t(j)] < 0) continue;
            char * home = s.tier->demote(layer, b.ids[size_t(j)], s.tier_fence); if (!home) continue;
            size_t off = 0;
            for (int p = 0; p < 3; ++p) {
                const auto & d = b.matrices[p];
                dst.push_back(home + off); src.push_back(static_cast<const char *>(d.p) + size_t(j) * b.stride[p]); bytes.push_back(b.stride[p]); off += b.stride[p];
                if (b.aux_stride[p]) { dst.push_back(home + off); src.push_back(static_cast<const char *>(d.aux) + size_t(j) * b.aux_stride[p]); bytes.push_back(b.aux_stride[p]); off += b.aux_stride[p]; }
            }
        }
        // one copy each (a batched copy refuses the legacy default stream, which a cache built without a stream uses)
        try { for (size_t q = 0; q < dst.size(); ++q) checked(cudaMemcpyAsync(dst[q], src[q], bytes[q], cudaMemcpyDeviceToHost, s.stream));
              checked(cudaStreamSynchronize(s.stream)); }
        catch (...) { s.tier->unpin_all(); throw; }
        s.tier->unpin_all();
    }
    for (int id : it->second->ids) if (id >= 0) ++s.counters.evictions;
    s.refill_queue.erase(layer);
    if (s.active == layer) s.active = -1;
    ++s.counters.bank_drops; s.banks.erase(it);
}
void MixedExpertCache::reset_usage() { auto & s = *state_; std::fill(s.frequency.begin(), s.frequency.end(), 0); std::fill(s.heat.begin(), s.heat.end(), 0.f); }
void MixedExpertCache::add_device_counters(uint64_t hits, uint64_t misses, uint64_t prefetched, uint64_t bytes) {
    auto & s = *state_; s.counters.hits += hits; s.counters.misses += misses; s.counters.transfer_bytes += bytes; s.prefetch_count += prefetched;
}
// Per-layer slots fitted for this model (see expert_bank_plan.hpp): the environment wins over the file beside the packed
// experts; counts fitted for another slot count are scaled to keep the same total.
void apply_layer_slots(MixedExpertCache & cache, const std::string & experts_path, int slots, const char * env) {
    const char * v = env ? std::getenv(env) : nullptr;
    const bool from_env = v && *v;
    const std::string line = layer_slots_text(env, experts_path);
    if (line.empty()) return;
    const auto caps = parse_layer_slots(line, slots, cache.experts());
    if (caps.empty()) return;
    cache.set_layer_slots(caps);
    std::printf("DECODE per-layer expert slots %d..%d from %s\n", *std::min_element(caps.begin(), caps.end()), cache.slots(),
                (from_env ? env : experts_path + ".slots").c_str());
}
uint64_t MixedExpertCache::clock() const { return state_->clock; }
void MixedExpertCache::set_clock(uint64_t c) { state_->clock = c; }
void MixedExpertCache::clear() {
    auto & s = *state_; s.wait_misses_impl(); checked(cudaStreamSynchronize(s.stream)); s.drip_quiesce(); s.active = -1; s.banks.clear(); s.refill_queue.clear();
    std::fill(s.frequency.begin(), s.frequency.end(), 0); std::fill(s.heat.begin(), s.heat.end(), 0.f); s.counters = {}; s.peak = s.clock = 0;
}
}
