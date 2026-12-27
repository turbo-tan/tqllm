#pragma once
// Host RAM tier of expert blocks: experts read from the GGUF on demand (a box whose RAM cannot pin every expert) are kept
// here in the expert banks' row layout (repacked and tiled once), so a bank miss is a DMA out of pinned memory instead of
// a drive read and a CPU repack. Exclusive with the GPU banks: an expert copied into a bank gives its block back, and an
// expert a bank evicts is copied back here (device to host), so RAM holds what the card does not (replay of the 11-20
// .77 decode routing, 17 GB tier beside 177 slots/layer: 13-16 drive reads per step on chats instead of 32-44 for a tier
// that keeps what it read).
//
// HostTierIndex is the bookkeeping (no CUDA, no threads; tests/host_expert_tier.cpp). A block is reused only once every
// copy that read or wrote it has completed: the caller opens an epoch (mark()) at the start of every batch of copies (a
// cache call) and records events on its copy stream (complete() once an event has passed covers the epochs before its
// mark); a block touched in an earlier epoch whose copies may still fly is reused only after fence() (the caller drains
// what it submitted). A block touched in the open epoch is never reused in it (its copy may not be submitted yet).
// Blocks pinned during one cache call are never taken by that call.
#include "host_expert_tier_plan.hpp"
#include "host_tier_index.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#endif

namespace tqllm {

// The tier's memory and its drive reads. Layers whose experts have the same bank-layout size share one size class (an
// index and a slice of the memory, the slices in proportion to their layers' expert bytes, a whole layer at least): one block size for every
// layer wasted 30 % of the RAM on Flash-Next GSQ IQ3_S (1.5-2.66 MB experts). `load(layer, expert, dst)` writes one
// expert's bank-layout bytes (thread-safe: up to `readers` run at once).
// Elastic part: `chunks` chunks of `chunk_bytes` (each split over the classes as the base memory is) that start detached;
// attach(c, memory) puts chunk c's blocks in use, detach(c) drops their experts and hands the memory back (the caller frees
// it). A box whose RAM the tier shares with a long prompt's host buffers (31 GB .77: K/V tail and rows of a 128K prompt)
// holds more experts in decode and gives the room back for a long prompt.
class HostExpertTier {
public:
    using Load = std::function<void(int layer, int expert, char * dst)>;
    // Optional per-projection loader (e.g. 3 parts: gate/up/down writing disjoint slices of `dst`) so even
    // small 1-2 expert miss waves saturate NVMe queue depth across the persistent reader pool.
    using LoadPart = std::function<void(int layer, int expert, int part, char * dst)>;
    struct Stats {
        uint64_t loads = 0, demotes = 0, demote_hits = 0, stream_reads = 0;
        uint64_t load_bytes = 0, demote_bytes = 0, stream_read_bytes = 0;
        double load_ms = 0;
    };
    struct UniqueReadStats {
        uint64_t req_unique = 0, req_bytes = 0, phase_unique = 0, phase_bytes = 0;
    };
    // layer_bytes[l]: layer l's expert size (0: a layer the tier never holds); `memory` of `bytes` (caller-owned, pinned)
    HostExpertTier(int layers, int experts, const std::vector<size_t> & layer_bytes, char * memory, size_t bytes, Load load, int readers,
                   size_t chunk_bytes = 0, int chunks = 0,
                   int experts_per_layer = 0, const std::vector<int> & layer_vram_slots = {},
                   double max_class_ratio = 1.0, int target_chunks = 0)
        : layers_(layers), experts_(experts), load_(std::move(load)), readers_(std::max(1, readers)),
          layer_bytes_(layer_bytes), class_of_(size_t(layers), -1),
          chunk_bytes_(chunk_bytes), chunk_mem_(size_t(std::max(0, chunks)), nullptr) {
        if (!load_ || int(layer_bytes.size()) != layers) throw std::invalid_argument("host tier: no loader or layer sizes");
#if defined(__linux__)
        CPU_ZERO(&init_affinity_);
        has_init_affinity_ = (pthread_getaffinity_np(pthread_self(), sizeof(init_affinity_), &init_affinity_) == 0);
#endif
        std::vector<size_t> sizes, counts;
        group_size_classes(layer_bytes, sizes, counts, &class_of_, max_class_ratio);
        const bool has_deficit = (experts_per_layer > 0 && layer_vram_slots.size() == layer_bytes.size());
        const auto weights = has_deficit ? class_weights(layer_bytes, counts, class_of_, experts_per_layer, layer_vram_slots)
                                         : counts;
        const auto caps = class_caps(weights, has_deficit, target_chunks);
        const auto base_blocks = host_tier_base_class_blocks(bytes, sizes, weights, experts);
        const auto chunk_blocks = (!has_deficit && target_chunks > 0 && sizes.size() > 1 && chunk_bytes > 0)
            ? host_tier_plan_chunk_blocks(chunk_bytes, sizes, counts, base_blocks, experts, target_chunks)
            : host_tier_pack_class_blocks(chunk_bytes, sizes, weights, caps);
        char * at = memory; size_t chunk_at = 0;
        for (size_t k = 0; k < sizes.size(); ++k) {
            const int blocks = base_blocks[k];
            const int per_chunk = chunk_blocks[k];
            const int all = blocks + per_chunk * int(chunk_mem_.size());
            classes_.push_back(std::make_unique<Class>(Class{HostTierIndex(layers, experts, all, int(counts[k])), sizes[k], at, blocks, per_chunk, chunk_at, int(counts[k])}));
            at += size_t(blocks) * sizes[k]; chunk_at += size_t(per_chunk) * sizes[k];
            std::vector<int> elastic; for (int b = blocks; b < all; ++b) elastic.push_back(b);
            classes_.back()->index.retire(elastic);
        }
        if (bytes && !memory) throw std::invalid_argument("host tier: no memory");
    }
    ~HostExpertTier() noexcept {
        abort_read_into(prefill_admit_);
        pool_.reset();
        free_scratch();
    }
    HostExpertTier(const HostExpertTier &) = delete;
    HostExpertTier & operator=(const HostExpertTier &) = delete;
    void set_frequency_admission(bool on) {
        freq_mode_ = on;
        for (auto & c : classes_) c->index.set_frequency_admission(on);
    }
    bool frequency_admission() const { return freq_mode_; }
    bool has_layer(int layer) const { return layer >= 0 && layer < layers_ && class_of_[size_t(layer)] >= 0; }
    void credit(int layer, int expert, uint16_t weight = 1) { cls(layer).index.credit(layer, expert, weight); }
    uint16_t frequency(int layer, int expert) const { return cls(layer).index.frequency(layer, expert); }
    int layer_resident(int layer) const { return cls(layer).index.layer_resident(layer); }
    int layer_live_resident(int layer) const { return cls(layer).index.layer_live_resident(layer); }
    int layer_blocks_share(int layer) const {
        const auto & c = cls(layer);
        return c.layer_count > 0 ? (c.index.active() / c.layer_count) : 0;
    }
    int class_active_blocks(int layer) const { return cls(layer).index.active(); }
    int chunks() const { return int(chunk_mem_.size()); }
    size_t chunk_bytes() const { return chunk_bytes_; }
    bool attached(int chunk) const { return chunk_mem_.at(size_t(chunk)) != nullptr; }
    int attached_chunks(int from = 0) const { int n = 0; for (size_t k = size_t(from); k < chunk_mem_.size(); ++k) n += chunk_mem_[k] != nullptr; return n; }
    // chunk `chunk`'s blocks in use, in `memory` (chunk_bytes, caller-owned, pinned).
    // Transactional & non-allocating: cannot throw after publishing `chunk_mem_[chunk]`.
    void attach(int chunk, char * memory) {
        if (!memory || attached(chunk)) throw std::logic_error("host tier: attach of an attached chunk or of no memory");
        chunk_mem_[size_t(chunk)] = memory;
        for (auto & c : classes_) {
            const int lo = c->base_blocks + chunk * c->per_chunk;
            c->index.restore_range(lo, lo + c->per_chunk);
        }
    }
    // chunk `chunk`'s experts dropped and its memory returned; no copy may still touch it (the caller drained them) and no
    // block may be pinned
    char * detach(int chunk) {
        char * m = chunk_mem_.at(size_t(chunk)); if (!m) return nullptr;
        for (auto & c : classes_) c->index.retire(chunk_blocks(*c, chunk));
        chunk_mem_[size_t(chunk)] = nullptr; return m;
    }
    // no block of the chunk is in use by the running step: with every copy drained it can be detached
    bool chunk_idle(int chunk) const {
        for (const auto & c : classes_) for (int b : chunk_blocks(*c, chunk)) if (c->index.in_use(b)) return false;
        return true;
    }
    // Non-allocating teardown helper for destructors after cudaDeviceSynchronize(): returns and clears chunk pointer.
    char * release_chunk_noexcept(int chunk) noexcept {
        if (chunk < 0 || size_t(chunk) >= chunk_mem_.size()) return nullptr;
        char * m = chunk_mem_[size_t(chunk)];
        chunk_mem_[size_t(chunk)] = nullptr;
        return m;
    }
    // Summary of how one elastic chunk of `bytes` packs across size classes (matches constructor layout when
    // `has_deficit` is true, `target_chunks == 0`, or `sizes.size() <= 1`; for multi-class base+chunk tiers without
    // VRAM deficits and `target_chunks > 0`, the constructor uses `host_tier_plan_chunk_blocks()` with `base_blocks`).
    struct ChunkPack {
        std::vector<int> per_layer;
        int total_blocks = 0;
        size_t packed_bytes = 0;
        bool all_capped = false;
        int max_needed_chunks = 0;
    };
    static ChunkPack pack_chunk(const std::vector<size_t> & layer_bytes, size_t bytes,
                                int experts_per_layer = 0, const std::vector<int> & layer_vram_slots = {},
                                double max_class_ratio = 1.0, int target_chunks = 0) {
        ChunkPack out;
        out.per_layer.assign(layer_bytes.size(), 0);
        std::vector<size_t> sizes, counts;
        std::vector<int> cls_of;
        group_size_classes(layer_bytes, sizes, counts, &cls_of, max_class_ratio);
        const bool has_deficit = (experts_per_layer > 0 && layer_vram_slots.size() == layer_bytes.size());
        const auto weights = has_deficit ? class_weights(layer_bytes, counts, cls_of, experts_per_layer, layer_vram_slots)
                                         : counts;
        const auto caps = class_caps(weights, has_deficit, target_chunks);
        const auto packed = host_tier_pack_class_blocks(bytes, sizes, weights, caps);
        bool any_active = false;
        bool all_cap = !caps.empty();
        size_t need_ch = 0;
        for (size_t k = 0; k < sizes.size(); ++k) {
            out.total_blocks += packed[k];
            out.packed_bytes += size_t(packed[k]) * sizes[k];
            if (sizes[k] > 0 && weights[k] > 0) {
                any_active = true;
                if (k >= caps.size() || caps[k] <= 0 || packed[k] < caps[k]) all_cap = false;
                if (has_deficit && packed[k] > 0) {
                    const size_t ch = 1u + (weights[k] - 1u) / size_t(packed[k]);
                    need_ch = std::max(need_ch, ch);
                }
            }
        }
        out.all_capped = any_active && all_cap;
        out.max_needed_chunks = int(std::min<size_t>(need_ch, size_t(std::numeric_limits<int>::max())));
        for (size_t l = 0; l < layer_bytes.size(); ++l)
            if (cls_of[l] >= 0) out.per_layer[l] = packed[size_t(cls_of[l])];
        return out;
    }
    // Per-layer size-class block count inside a buffer of `bytes` (0 for layers with layer_bytes[l] == 0).
    static std::vector<int> class_blocks_for(const std::vector<size_t> & layer_bytes, size_t bytes,
                                             int experts_per_layer = 0,
                                             const std::vector<int> & layer_vram_slots = {},
                                             double max_class_ratio = 1.0, int target_chunks = 0) {
        return pack_chunk(layer_bytes, bytes, experts_per_layer, layer_vram_slots, max_class_ratio, target_chunks).per_layer;
    }
    // how many blocks `bytes` gives these layer sizes (what the constructor will make)
    static int blocks_for(const std::vector<size_t> & layer_bytes, size_t bytes,
                          int experts_per_layer = 0, const std::vector<int> & layer_vram_slots = {},
                          double max_class_ratio = 1.0, int target_chunks = 0) {
        return pack_chunk(layer_bytes, bytes, experts_per_layer, layer_vram_slots, max_class_ratio, target_chunks).total_blocks;
    }
    // the smallest base memory that holds a whole layer of every size class: with less, one layer call can miss more experts
    // than its class has blocks
    static size_t least_bytes(const std::vector<size_t> & layer_bytes, int experts) {
        std::vector<size_t> sizes, counts;
        group_size_classes(layer_bytes, sizes, counts);
        return std::accumulate(sizes.begin(), sizes.end(), size_t(0)) * size_t(std::max(0, experts));
    }
    // Base byte size adjusted (at most to `max_base_bytes`) to absorb multi-class chunk packing slack when
    // base + `target_chunks` chunks intend to hold every expert of every size class.
    static size_t full_base_bytes(const std::vector<size_t> & layer_bytes, size_t base_bytes, size_t max_base_bytes,
                                  size_t chunk_bytes, int target_chunks, int experts, double max_class_ratio = 1.0) {
        std::vector<size_t> sizes, counts;
        group_size_classes(layer_bytes, sizes, counts, nullptr, max_class_ratio);
        return host_tier_full_base_bytes(base_bytes, max_base_bytes, chunk_bytes, target_chunks, sizes, counts, experts);
    }
    // Backing slot stride of `layer`'s size class (>= layer_bytes(layer) when classes are coalesced).
    size_t block_bytes(int layer) const { return cls(layer).bytes; }
    // Exact expert payload byte size of `layer` (matches MixedExpertCache::expert_bytes).
    size_t layer_bytes(int layer) const { (void) cls(layer); return layer_bytes_[size_t(layer)]; }
    int layer_per_chunk(int layer) const { return cls(layer).per_chunk; }
    // the expert's bytes if held (touched), else null
    const char * find(int layer, int expert) { auto & c = cls(layer); const int b = c.index.find(layer, expert); return b < 0 ? nullptr : block(c, b); }
    // Same as find(), plus pins the block until unpin_all() so interleaved demotions in the same batch cannot evict it.
    const char * find_pinned(int layer, int expert) {
        auto & c = cls(layer);
        const int b = c.index.find(layer, expert);
        if (b < 0) return nullptr;
        c.index.pin(b);
        return block(c, b);
    }
    int peek(int layer, int expert) const { return cls(layer).index.peek(layer, expert); }
    // Side-effect-free pointer lookup for an already-ensured expert (no hit-stat increment).
    const char * peek_ptr(int layer, int expert) const { const auto & c = cls(layer); const int b = c.index.peek(layer, expert); return b < 0 ? nullptr : block(c, b); }
    // How many of ids[at, end) lie one after the other, block_bytes(layer) apart, in one piece of memory (the base or one chunk:
    // a copy may not cross two allocations). 0: ids[at] is not held.
    size_t held_run(int layer, const std::vector<int> & ids, size_t at, size_t end) const {
        const auto & c = cls(layer);
        if (at >= end) return 0;
        const int first = c.index.peek(layer, ids[at]); if (first < 0) return 0;
        const int stop = first < c.base_blocks ? c.base_blocks : first + c.per_chunk - (first - c.base_blocks) % c.per_chunk;
        size_t n = 1;
        while (at + n < end && first + int(n) < stop && c.index.peek(layer, ids[at + n]) == first + int(n)) ++n;
        return n;
    }
    void set_part_loader(int parts, LoadPart fn) {
        if (parts <= 1 || !fn) { parts_ = 1; part_load_ = nullptr; raw_part_load_ = nullptr; return; }
        parts_ = parts;
        part_load_ = std::move(fn);
    }
    // Optional fast row-major part loader used ONLY for unstored/staged/bypassed reads (`miss_blocks < 0`),
    // skipping CPU column-major transpose for GPU-only prefill waves and 1-shot decode bypass misses.
    void set_raw_part_loader(LoadPart fn) {
        raw_part_load_ = std::move(fn);
    }
    // Opt in to lower CFS CPU priority (+10 relative nice, capped at 19, on Linux) for background ReadPool threads
    // when a concurrent CPU-lane executor shares physical cores (must be set before the first read spawns the pool).
    void set_reader_low_priority(bool on) noexcept {
        reader_low_prio_ = on;
    }
    // every id held and pinned until unpin_all(): the missing ones read from the drive in parallel. An id that finds no
    // block (every block pinned) stays missing: find() returns null for it and the caller takes its own path.
    void ensure(int layer, const std::vector<int> & ids, const std::function<void()> & fence) {
        auto & c = cls(layer);
        std::vector<std::pair<int, int>> jobs;  // (expert, block)
        jobs.reserve(ids.size());
        struct AdmitGuard {
            HostTierIndex * idx;
            const std::vector<std::pair<int, int>> * jobs;
            bool armed = true;
            ~AdmitGuard() noexcept {
                if (!armed) return;
                for (const auto & j : *jobs) idx->drop(j.second);
            }
        } guard{&c.index, &jobs, true};
        for (int id : ids) {
            int b = c.index.find(layer, id);
            if (b >= 0) { c.index.pin(b); continue; }
            b = c.index.take(layer, id, fence);
            if (b >= 0) jobs.push_back({id, b});
        }
        size_t n_jobs = jobs.size();
        std::function<void(size_t)> job_fn, undo_fn;
        if (part_load_ && parts_ > 1) {
            const size_t P = size_t(parts_);
            n_jobs = jobs.size() * P;
            job_fn = [this, layer, P, &c, &jobs](size_t t) {
                const auto & j = jobs[t / P];
                part_load_(layer, j.first, int(t % P), block(c, j.second));
            };
            undo_fn = [P, &c, &jobs](size_t t) { c.index.drop(jobs[t / P].second); };
        } else {
            job_fn = [this, layer, &c, &jobs](size_t i) { load_(layer, jobs[i].first, block(c, jobs[i].second)); };
            undo_fn = [&c, &jobs](size_t i) { c.index.drop(jobs[i].second); };
        }
        guard.armed = false;
        run(n_jobs, job_fn, undo_fn);
        const size_t lb = layer_bytes_[size_t(layer)];
        c.index.mark_layer_seen(layer);
        std::lock_guard<std::mutex> hold(stat_lock_);
        stats_.loads += jobs.size();
        stats_.load_bytes += uint64_t(jobs.size()) * uint64_t(lb);
        if (track_unique_reads_) {
            for (const auto & j : jobs) note_storage_read_locked(layer, j.first, lb);
        }
    }
    void mark_layer_seen(int layer) {
        if (has_layer(layer)) cls(layer).index.mark_layer_seen(layer);
    }
    int unseen_other_layers(int layer) const {
        return has_layer(layer) ? cls(layer).index.unseen_other_layers(layer) : 0;
    }
    // Async CPU-lane fetch: immediately pins & returns pointers for RAM-resident hits so the CPU
    // can execute them in parallel with GPU VRAM hits while ReadPool loads disk misses asynchronously.
    // Cold 1-shot misses rejected by frequency admission stream into aligned temporary scratch without
    // evicting warm HostTier residents.
    struct CpuLaneFetch {
        struct StreamState {
            std::mutex mu;
            std::condition_variable cv;
            std::vector<int> miss_ids;
            std::vector<char *> miss_dsts;
            std::vector<uint8_t> miss_row_major;
            std::vector<int> parts_done;
            std::vector<uint8_t> failed;
            std::vector<size_t> ready_m;
            size_t consumed_m = 0;
            bool all_done = false;
            std::chrono::steady_clock::time_point done_t{};
        };
        int layer = -1;
        std::vector<int> ids;
        std::vector<const char *> ptrs;       // non-null for RAM hits immediately; populated as misses stream or finish()
        std::vector<uint8_t> ptr_row_major;   // 1 iff ptrs[i] was loaded via raw_part_load_ (row-major down)
        std::vector<size_t> miss_pos;         // first index in `ids` per unique disk miss
        std::vector<int> miss_blocks;         // >= 0: admitted HostTier block; -1: streamed into scratch
        std::vector<char *> miss_dsts;        // destination pointer per unique disk miss
        std::vector<std::pair<size_t, size_t>> dup_miss;  // (idx in ids, idx in miss_pos) for duplicate miss IDs
        bool async_active = false;
        std::chrono::steady_clock::time_point t0{};
        std::shared_ptr<StreamState> stream;
    };
    bool cpu_lane_fetch_active() const noexcept { return cpu_lane_fetch_owner_ != nullptr; }
    void begin_cpu_lane_fetch(int layer, const std::vector<int> & ids, const std::function<void()> & fence,
                              CpuLaneFetch & out, bool is_decode = false) {
        if (cpu_lane_fetch_owner_ != nullptr || read_into_owner_ != nullptr ||
            out.async_active || !out.miss_pos.empty())
            throw std::logic_error("host tier: overlapping cpu lane fetch");
        out = CpuLaneFetch{};
        out.layer = layer;
        out.ids = ids;
        out.ptrs.assign(ids.size(), nullptr);
        out.ptr_row_major.assign(ids.size(), 0u);
        if (ids.empty()) return;
        for (int id : ids)
            if (id < 0 || id >= experts_) throw std::out_of_range("host tier: expert out of range");
        auto & c = cls(layer);
        c.index.mark_layer_seen(layer);
        const size_t lb = layer_bytes_[size_t(layer)];
        const size_t aligned_blk = (lb + 4095u) & ~size_t(4095u);
        size_t scratch_used = 0;
        std::vector<std::pair<int, size_t>> miss_map;  // (expert_id, index in miss_pos)
        std::vector<int> hit_blocks;
        miss_map.reserve(ids.size());
        hit_blocks.reserve(ids.size());
        out.miss_pos.reserve(ids.size());
        out.miss_blocks.reserve(ids.size());
        out.miss_dsts.reserve(ids.size());
        out.dup_miss.reserve(ids.size());
        struct AdmitGuard {
            HostTierIndex * idx;
            CpuLaneFetch * fetch;
            std::vector<int> * hits;
            bool armed = true;
            ~AdmitGuard() noexcept {
                if (!armed) return;
                for (int b : fetch->miss_blocks) if (b >= 0) idx->drop(b);
                for (int b : *hits) idx->unpin_one_noexcept(b);
                std::fill(fetch->ptrs.begin(), fetch->ptrs.end(), nullptr);
                std::fill(fetch->ptr_row_major.begin(), fetch->ptr_row_major.end(), uint8_t(0));
                fetch->miss_pos.clear();
                fetch->miss_blocks.clear();
                fetch->miss_dsts.clear();
                fetch->dup_miss.clear();
                fetch->stream.reset();
            }
        } guard{&c.index, &out, &hit_blocks, true};
        // Pass 1: pin all existing RAM hits before admitting any miss so an earlier miss in this batch
        // cannot evict a RAM hit needed later in the same verify/decode batch. Deduplicate within Pass 1
        // so repeated miss IDs never double-count stats_.misses or freq_[k].
        for (size_t i = 0; i < ids.size(); ++i) {
            const int id = ids[i];
            size_t prev = i;
            for (size_t j = 0; j < i; ++j) {
                if (ids[j] == id) { prev = j; break; }
            }
            if (prev < i) {
                out.ptrs[i] = out.ptrs[prev];
                continue;
            }
            const int b = c.index.find_cpu(layer, id);
            if (b >= 0) {
                // Keep probationary Window residents on natural frequency counts so bursts earn Main promotion;
                // Main decode hits still floor at 4 to stay insulated from unrelated prefill scans.
                if (is_decode && !c.index.in_window(b)) c.index.ensure_min_freq(layer, id, 4);
                c.index.pin(b);
                hit_blocks.push_back(b);
                out.ptrs[i] = block(c, b);
            }
        }
        // Pass 2: deduplicate and admit remaining disk misses (with Pass 1 RAM hits safely pinned).
        for (size_t i = 0; i < ids.size(); ++i) {
            if (out.ptrs[i]) continue;
            const int id = ids[i];
            auto it = std::find_if(miss_map.begin(), miss_map.end(), [&](const auto & kv) { return kv.first == id; });
            if (it != miss_map.end()) {
                out.dup_miss.push_back({i, it->second});
                continue;
            }
            const int b = c.index.try_take_admit(layer, id, fence, /*for_cpu=*/true, /*allow_window=*/is_decode);
            const size_t m_idx = out.miss_pos.size();
            miss_map.push_back({id, m_idx});
            out.miss_pos.push_back(i);
            if (b >= 0) {
                // Skip min_freq=4 floor for probationary Window admissions so 1-shot misses stay at freq=1.
                if (is_decode && !c.index.in_window(b)) c.index.ensure_min_freq(layer, id, 4);
                out.miss_blocks.push_back(b);
                out.miss_dsts.push_back(block(c, b));
            } else {
                out.miss_blocks.push_back(-1);
                out.miss_dsts.push_back(nullptr);  // resolved below after sizing scratch once
                ++scratch_used;
            }
        }
        if (scratch_used > 0) {
            ensure_scratch(scratch_used * aligned_blk);
            size_t si = 0;
            for (size_t m = 0; m < out.miss_blocks.size(); ++m) {
                if (out.miss_blocks[m] < 0) {
                    out.miss_dsts[m] = scratch_mem_ + si * aligned_blk;
                    ++si;
                }
            }
        }
        if (out.miss_pos.empty()) {
            cpu_lane_fetch_owner_ = &out;
            guard.armed = false;
            return;
        }
        out.t0 = std::chrono::steady_clock::now();
        if (readers_ > 1 && try_acquire_pool()) {
            struct PoolGuard {
                HostExpertTier * self;
                bool armed = true;
                ~PoolGuard() noexcept { if (armed) self->release_pool(); }
            } pool_guard{this, true};
            start_pool_locked();
            ReadPool & p = *pool_;
            const size_t n_miss = out.miss_pos.size();
            const size_t P = (part_load_ && parts_ > 1) ? size_t(parts_) : 1u;
            const size_t total_jobs = n_miss * P;
            auto st = std::make_shared<CpuLaneFetch::StreamState>();
            st->miss_ids.resize(n_miss);
            st->miss_row_major.resize(n_miss, 0u);
            for (size_t m = 0; m < n_miss; ++m) {
                st->miss_ids[m] = out.ids[out.miss_pos[m]];
                st->miss_row_major[m] = (out.miss_blocks[m] < 0 && P > 1 && raw_part_load_) ? 1u : 0u;
            }
            st->miss_dsts = out.miss_dsts;
            st->parts_done.assign(n_miss, 0);
            st->failed.assign(n_miss, 0);
            st->ready_m.reserve(n_miss);
            p.failed.assign(total_jobs, 0u);
            std::function<void(size_t)> job = [this, layer, P, st](size_t t) {
                const size_t m = t / P;
                const int id = st->miss_ids[m];
                char * dst = st->miss_dsts[m];
                try {
                    load_miss_part(layer, id, P, t % P, dst, st->miss_row_major[m] != 0u);
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> slk(st->mu);
                        st->failed[m] = 1;
                    }
                    throw;
                }
                std::lock_guard<std::mutex> slk(st->mu);
                if (++st->parts_done[m] == int(P) && !st->failed[m]) {
                    st->ready_m.push_back(m);
                    st->cv.notify_one();
                }
            };
            std::function<void()> on_done = [st]() {
                std::lock_guard<std::mutex> slk(st->mu);
                st->done_t = std::chrono::steady_clock::now();
                st->all_done = true;
                st->cv.notify_all();
            };
            // No-throw publication: transfer pool ownership and work to ReadPool atomically.
            out.stream = std::move(st);
            publish_pool_job(p, total_jobs, std::move(job), std::move(on_done));
            out.async_active = true;
            pool_guard.armed = false;
        }
        cpu_lane_fetch_owner_ = &out;
        guard.armed = false;
    }
    // Abort an unfinished fetch (both async and synchronous paths), draining active readers and dropping
    // any admitted HostTier blocks whose load did not complete cleanly.
    void abort_cpu_lane_fetch(CpuLaneFetch & out) noexcept {
        if (cpu_lane_fetch_owner_ != nullptr && cpu_lane_fetch_owner_ != &out) return;
        const size_t P = (part_load_ && parts_ > 1) ? size_t(parts_) : 1u;
        if (out.async_active && pool_) {
            abort_pool_job(*pool_);
            out.async_active = false;
            if (has_layer(out.layer)) {
                auto & c = cls(out.layer);
                const auto & st = out.stream;
                for (size_t m = 0; m < out.miss_blocks.size(); ++m) {
                    if (out.miss_blocks[m] < 0) continue;
                    const bool ok = st && m < st->parts_done.size() && st->parts_done[m] == int(P) && !st->failed[m];
                    if (!ok) c.index.drop(out.miss_blocks[m]);
                }
            }
        } else if (!out.miss_blocks.empty() && has_layer(out.layer)) {
            auto & c = cls(out.layer);
            for (int b : out.miss_blocks) if (b >= 0) c.index.drop(b);
        }
        if (cpu_lane_fetch_owner_ == &out) cpu_lane_fetch_owner_ = nullptr;
        out.miss_pos.clear();
        out.miss_blocks.clear();
        out.miss_dsts.clear();
        out.dup_miss.clear();
        out.stream.reset();
    }
    // Wait until at least one newly completed disk miss is ready (or all background reads finish),
    // populate `out.ptrs` for those misses (and any duplicate IDs in `out.ids`), and store their
    // unique indices (`out.miss_pos[m]`) into `ready_u`. Returns true iff `ready_u` is non-empty.
    bool take_ready_cpu_lane_misses(CpuLaneFetch & out, std::vector<size_t> & ready_u) {
        ready_u.clear();
        if (!out.async_active || !out.stream) return false;
        auto & st = *out.stream;
        std::vector<size_t> batch_m;
        {
            std::unique_lock<std::mutex> lk(st.mu);
            st.cv.wait(lk, [&] { return st.consumed_m < st.ready_m.size() || st.all_done; });
            while (st.consumed_m < st.ready_m.size()) batch_m.push_back(st.ready_m[st.consumed_m++]);
        }
        if (batch_m.empty()) return false;
        ready_u.reserve(batch_m.size());
        for (size_t m : batch_m) {
            const uint8_t rm = (m < st.miss_row_major.size()) ? st.miss_row_major[m] : 0u;
            out.ptrs[out.miss_pos[m]] = out.miss_dsts[m];
            out.ptr_row_major[out.miss_pos[m]] = rm;
            ready_u.push_back(out.miss_pos[m]);
            for (const auto & [idx, dm] : out.dup_miss) {
                if (dm == m) {
                    out.ptrs[idx] = out.miss_dsts[m];
                    out.ptr_row_major[idx] = rm;
                }
            }
        }
        return true;
    }
    void finish_cpu_lane_fetch(CpuLaneFetch & out) {
        if (cpu_lane_fetch_owner_ != nullptr && cpu_lane_fetch_owner_ != &out)
            throw std::logic_error("host tier: finish_cpu_lane_fetch handle mismatch");
        if (out.miss_pos.empty()) {
            if (cpu_lane_fetch_owner_ == &out) cpu_lane_fetch_owner_ = nullptr;
            return;
        }
        auto & c = cls(out.layer);
        const size_t P = (part_load_ && parts_ > 1) ? size_t(parts_) : 1u;
        const size_t n_miss = out.miss_pos.size();
        std::exception_ptr error;
        std::vector<uint8_t> failed;
        bool main_helped = false;
        if (out.async_active) {
            join_pool_with_help(*pool_, error, failed, main_helped);
            out.async_active = false;
        } else {
            const size_t total_jobs = n_miss * P;
            failed.assign(total_jobs, 0u);
            for (size_t t = 0; t < total_jobs; ++t) {
                try {
                    const size_t m = t / P;
                    const int id = out.ids[out.miss_pos[m]];
                    char * dst = out.miss_dsts[m];
                    load_miss_part(out.layer, id, P, t % P, dst, out.miss_blocks[m] < 0);
                } catch (...) {
                    if (!error) error = std::current_exception();
                    failed[t] = 1u;
                }
            }
        }
        const auto t_end = (!main_helped && out.stream && out.stream->all_done)
                               ? out.stream->done_t
                               : std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t_end - out.t0).count();
        auto miss_failed = [&](size_t m) noexcept -> bool { return any_part_failed(failed, m, P); };
        uint64_t n_admit = 0, n_stream = 0;
        for (size_t m = 0; m < n_miss; ++m) {
            if (miss_failed(m)) {
                if (out.miss_blocks[m] >= 0) c.index.drop(out.miss_blocks[m]);
                continue;
            }
            out.ptrs[out.miss_pos[m]] = out.miss_dsts[m];
            out.ptr_row_major[out.miss_pos[m]] = (out.miss_blocks[m] < 0 && P > 1 && raw_part_load_) ? 1u : 0u;
            if (out.miss_blocks[m] >= 0) ++n_admit;
            else ++n_stream;
        }
        for (const auto & [idx, m] : out.dup_miss) {
            if (!miss_failed(m)) {
                out.ptrs[idx] = out.miss_dsts[m];
                out.ptr_row_major[idx] = (out.miss_blocks[m] < 0 && P > 1 && raw_part_load_) ? 1u : 0u;
            }
        }
        if (cpu_lane_fetch_owner_ == &out) cpu_lane_fetch_owner_ = nullptr;
        std::vector<size_t> done_pos = std::move(out.miss_pos);
        out.miss_pos.clear();
        out.miss_blocks.clear();
        out.miss_dsts.clear();
        out.dup_miss.clear();
        out.stream.reset();
        const size_t lb = layer_bytes_[size_t(out.layer)];
        {
            std::lock_guard<std::mutex> hold(stat_lock_);
            stats_.loads += n_admit;
            stats_.load_bytes += n_admit * uint64_t(lb);
            stats_.stream_reads += n_stream;
            stats_.stream_read_bytes += n_stream * uint64_t(lb);
            stats_.load_ms += ms;
            if (track_unique_reads_) {
                for (size_t m = 0; m < n_miss; ++m) {
                    if (!miss_failed(m)) note_storage_read_locked(out.layer, out.ids[done_pos[m]], lb);
                }
            }
        }
        if (error) std::rethrow_exception(error);
    }
    // Prefill admission mask values passed to `prepare_scan_lot()` (every non-zero value protects active experts
    // from same-layer self-eviction in `pick_prefill_victim_safe()`):
    enum PrefillAdmit : uint8_t {
        kAdmitInactive = 0,
        kAdmitFree = 1,       // primary non-VRAM expert: free or released blocks only
        kAdmitHotEvict = 2,   // primary hot non-VRAM expert: free/released or cold same-layer eviction within budget
        kAdmitProtected = 3,  // active expert protected from eviction (e.g. VRAM-bound)
        kAdmitOverflow = 4,   // overflow active non-VRAM expert: surplus truly-free blocks only (never steals primaries/released)
    };
    // Prepare a scan-bypass or hot-stream prefill lot in ONE parallel ReadPool batch:
    // - Existing HostTier hits are touched, pinned, and returned directly.
    // - Missing experts marked in `admit_mask` are admitted without GPU fences, respecting per-layer fair share
    //   for unseen layers and reserving blocks for outstanding primary admissions (`kAdmitFree`/`kAdmitHotEvict`)
    //   before allowing `kAdmitOverflow` to claim surplus free blocks.
    // - Without an `admit_mask`, `allow_free_without_mask` fills free blocks while preserving fair share for unseen layers.
    // - Remaining misses stream into caller-supplied pinned staging via `ensure_staging(n_staged)`.
    // Returns true iff at least one expert was streamed into staging.
    template <class EnsureStaging>
    bool prepare_scan_lot(int layer, const std::vector<int> & ids,
                          const std::vector<uint8_t> * admit_mask, bool allow_free_without_mask,
                          int & evict_budget, EnsureStaging && ensure_staging,
                          std::vector<const char *> & out_ptrs) {
        out_ptrs.assign(ids.size(), nullptr);
        if (ids.empty()) return false;
        auto & c = cls(layer);
        struct Job { int id; int block; char * dst; size_t first_idx; };
        std::vector<Job> jobs;
        std::vector<std::pair<size_t, size_t>> dup_jobs;
        jobs.reserve(ids.size());
        dup_jobs.reserve(ids.size());
        struct AdmitGuard {
            HostTierIndex * idx;
            const std::vector<Job> * jobs;
            bool armed = true;
            ~AdmitGuard() noexcept {
                if (!armed) return;
                for (const auto & j : *jobs) if (j.block >= 0) idx->drop(j.block);
            }
        } guard{&c.index, &jobs, true};
        size_t n_admit = 0, n_staged = 0;
        const int share = c.layer_count > 0 ? (c.index.active() / c.layer_count) : 0;
        const int reserved_unseen = c.index.unseen_other_layers(layer) * share;
        const bool masked = admit_mask != nullptr && !admit_mask->empty();
        // Reserve free blocks for outstanding uncached primary admissions across lots of this layer so colder
        // overflow experts arriving in earlier lots never starve hotter primary experts arriving in later lots.
        int primary_rem = 0;
        if (masked) {
            const int max_e = std::min<int>(experts_, int(admit_mask->size()));
            for (int e = 0; e < max_e; ++e) {
                const uint8_t mv = (*admit_mask)[size_t(e)];
                if ((mv == kAdmitFree || mv == kAdmitHotEvict) && c.index.peek(layer, e) < 0)
                    ++primary_rem;
            }
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const int id = ids[i];
            auto jit = std::find_if(jobs.begin(), jobs.end(), [&](const Job & j) { return j.id == id; });
            if (jit != jobs.end()) {
                dup_jobs.push_back({i, size_t(jit - jobs.begin())});
                continue;
            }
            if (c.index.peek(layer, id) >= 0) {
                const int b = c.index.find(layer, id);
                c.index.pin(b);
                out_ptrs[i] = block(c, b);
                continue;
            }
            const uint8_t mval = (masked && id >= 0 && size_t(id) < admit_mask->size()) ? (*admit_mask)[size_t(id)] : 0u;
            const int free_now = c.index.active() - c.index.resident();
            const bool can_take_free = (free_now > reserved_unseen);
            int admitted_b = -1;
            if (masked) {
                const bool is_primary = (mval == kAdmitFree || mval == kAdmitHotEvict);
                const bool is_overflow = (mval == kAdmitOverflow);
                if (is_primary && primary_rem > 0) --primary_rem;
                if (is_primary || (is_overflow && free_now > reserved_unseen + primary_rem)) {
                    bool evicted_live = false;
                    const bool allow_cold_ev = (mval == kAdmitHotEvict) && (evict_budget > 0);
                    admitted_b = c.index.try_take_prefill_admit(
                        layer, id, /*allow_free=*/can_take_free, /*allow_released=*/is_primary,
                        allow_cold_ev, evicted_live, admit_mask);
                    if (admitted_b >= 0 && evicted_live && evict_budget > 0) --evict_budget;
                }
            } else if (allow_free_without_mask && can_take_free) {
                bool evicted_live = false;
                admitted_b = c.index.try_take_prefill_admit(
                    layer, id, /*allow_free=*/true, /*allow_released=*/false,
                    /*allow_cold_evict=*/false, evicted_live);
            }
            if (admitted_b >= 0) {
                jobs.push_back({id, admitted_b, block(c, admitted_b), i});
                ++n_admit;
            } else {
                jobs.push_back({id, -1, nullptr, i});
                ++n_staged;
            }
        }
        const size_t lb = layer_bytes_[size_t(layer)];
        if (n_staged > 0) {
            char * stg = ensure_staging(n_staged);
            size_t si = 0;
            for (auto & j : jobs) {
                if (j.block < 0) j.dst = stg + (si++) * lb;
            }
        }
        if (!jobs.empty()) {
            size_t n_jobs = jobs.size();
            std::function<void(size_t)> job_fn, undo_fn;
            if (part_load_ && parts_ > 1) {
                const size_t P = size_t(parts_);
                n_jobs = jobs.size() * P;
                job_fn = [this, layer, P, &jobs](size_t t) {
                    const auto & j = jobs[t / P];
                    part_load_(layer, j.id, int(t % P), j.dst);
                };
                undo_fn = [P, &c, &jobs](size_t t) {
                    const auto & j = jobs[t / P];
                    if (j.block >= 0) c.index.drop(j.block);
                };
            } else {
                job_fn = [this, layer, &jobs](size_t j) { load_(layer, jobs[j].id, jobs[j].dst); };
                undo_fn = [&c, &jobs](size_t j) { if (jobs[j].block >= 0) c.index.drop(jobs[j].block); };
            }
            guard.armed = false;
            run(n_jobs, job_fn, undo_fn);
            for (const auto & j : jobs) out_ptrs[j.first_idx] = j.dst;
            for (const auto & [idx, ji] : dup_jobs) out_ptrs[idx] = jobs[ji].dst;
            std::lock_guard<std::mutex> hold(stat_lock_);
            stats_.loads += n_admit;
            stats_.load_bytes += uint64_t(n_admit) * uint64_t(lb);
            stats_.stream_reads += n_staged;
            stats_.stream_read_bytes += uint64_t(n_staged) * uint64_t(lb);
            if (track_unique_reads_) {
                for (const auto & j : jobs) note_storage_read_locked(layer, j.id, lb);
            }
        } else {
            guard.armed = false;
        }
        c.index.mark_layer_seen(layer);
        return n_staged > 0;
    }
    // Async prefill-wave reader: reads missing experts on ReadPool into caller-owned pinned staging
    // (or directly into free/released HostTier blocks when `admit_free` is true and layer is under its fair share).
    // Any existing RAM hits or newly admitted blocks are returned ext-pinned in `out.ext_blocks`; the caller
    // must call `unpin_ext_blocks(layer, out.ext_blocks)` once GPU H2D has touched/epoch-fenced them.
    struct ReadIntoJob {
        int layer = -1;
        std::vector<int> ids;
        std::vector<const char *> ptrs;                  // populated on finish_read_into (and RAM hits on begin)
        std::vector<uint8_t> ptr_row_major;              // 1 iff ptrs[i] was loaded via raw_part_load_ (row-major down)
        std::vector<int> ext_blocks;                     // ext-pinned HostTier blocks (hits + admitted)
        std::vector<size_t> miss_pos;                    // first index in `ids` per unique disk read
        std::vector<int> miss_blocks;                    // >= 0: reserved HostTier block (unpublished, ext-pinned); -1: caller staging
        std::vector<char *> miss_dsts;                   // destination pointer per unique disk read
        std::vector<std::pair<size_t, size_t>> dup_miss; // (idx in ids, idx in miss_pos)
        std::shared_ptr<std::atomic<int64_t>> done_ns;   // steady_clock completion timestamp set by ReadPool
        bool active = false;
        bool async_active = false;
        std::chrono::steady_clock::time_point t0{};
    };
    bool read_into_active() const noexcept { return read_into_owner_ != nullptr; }
    bool read_into_done(const ReadIntoJob & out) const noexcept {
        if (!out.active || read_into_owner_ != &out) return false;
        if (out.miss_pos.empty()) return true;
        if (!out.async_active || !pool_) return false;
        return pool_->remaining_workers.load(std::memory_order_acquire) == 0;
    }
    void begin_read_into(int layer, const std::vector<int> & ids, char * stage_buf, size_t stage_stride,
                         bool admit_free, ReadIntoJob & out,
                         int * cold_evict_budget = nullptr,
                         const std::vector<uint8_t> * admit_mask = nullptr, bool admit_released = true) {
        if (read_into_owner_ != nullptr || cpu_lane_fetch_owner_ != nullptr ||
            out.active || out.async_active)
            throw std::logic_error("host tier: overlapping async read_into");
        out = ReadIntoJob{};
        out.layer = layer;
        out.ids = ids;
        out.ptrs.assign(ids.size(), nullptr);
        out.ptr_row_major.assign(ids.size(), 0u);
        if (ids.empty()) return;
        auto & c = cls(layer);
        const size_t lb = layer_bytes_[size_t(layer)];
        const size_t stride = stage_stride ? stage_stride : lb;
        if (stride < lb) throw std::invalid_argument("host tier: read_into stage_stride smaller than block");
        std::vector<std::pair<int, size_t>> miss_map;
        miss_map.reserve(ids.size());
        out.miss_pos.reserve(ids.size());
        out.miss_blocks.reserve(ids.size());
        out.miss_dsts.reserve(ids.size());
        out.dup_miss.reserve(ids.size());
        out.ext_blocks.reserve(ids.size());
        struct RollbackGuard {
            HostTierIndex * idx;
            ReadIntoJob * job;
            std::vector<int> hit_ext;
            bool armed = true;
            ~RollbackGuard() noexcept {
                if (!armed) return;
                for (int b : hit_ext) idx->unpin_ext_noexcept(b);
                for (int b : job->miss_blocks) {
                    if (b >= 0) idx->cancel_reserved_admit(b);
                }
                job->ptrs.clear();
                job->ptr_row_major.clear();
                job->ext_blocks.clear();
                job->miss_pos.clear();
                job->miss_blocks.clear();
                job->miss_dsts.clear();
                job->dup_miss.clear();
                job->done_ns.reset();
                job->active = false;
                job->async_active = false;
            }
        } guard{&c.index, &out, {}, true};
        guard.hit_ext.reserve(ids.size());
        // Pass 1: validate IDs and ext-pin existing RAM hits before reserving any released blocks,
        // preventing an earlier miss in the same wave from evicting a later released RAM hit.
        for (size_t i = 0; i < ids.size(); ++i) {
            const int id = ids[i];
            if (id < 0 || id >= experts_) throw std::out_of_range("host tier: expert out of range");
            if (c.index.peek(layer, id) >= 0) {
                const int b = c.index.find_cpu(layer, id);
                c.index.pin_ext(b);
                guard.hit_ext.push_back(b);
                out.ext_blocks.push_back(b);
                out.ptrs[i] = block(c, b);
            }
        }
        // Pass 2: deduplicate misses and reserve unpublished free/released (or bounded cold same-layer) blocks
        // (committed only on finish_read_into).
        const int share = c.layer_count > 0 ? (c.index.active() / c.layer_count) : 0;
        const int reserved_other = c.layer_count > 1 ? other_layers_deficit(layer, share) : 0;
        int n_reserved = 0;
        int cold_used = 0;
        const int cold_budget = (cold_evict_budget && *cold_evict_budget > 0) ? *cold_evict_budget : 0;
        size_t staged_i = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (out.ptrs[i]) continue;
            const int id = ids[i];
            auto it = std::find_if(miss_map.begin(), miss_map.end(), [&](const auto & kv) { return kv.first == id; });
            if (it != miss_map.end()) {
                out.dup_miss.push_back({i, it->second});
                continue;
            }
            int admitted_b = -1;
            if (admit_free) {
                const bool has_surplus_free = c.layer_count <= 1 || c.index.safe_free_blocks() > reserved_other;
                const bool under_res_share = c.layer_count <= 1 || c.index.layer_resident(layer) + n_reserved < share;
                const bool under_live_share =
                    c.layer_count <= 1 || c.index.layer_live_resident(layer) + n_reserved < share;
                if (under_res_share) {
                    // Under total fair share: prefer reclaiming safe released duplicates when free blocks are
                    // reserved for peers' fair-share deficits or when this layer holds released duplicates,
                    // then fall back unconditionally to safe free blocks (guarantees 100% admission for
                    // stage_buf == nullptr callers capped at min(share - layer_resident, safe_free_blocks)).
                    if (admit_released && (!has_surplus_free || c.index.layer_released(layer) > 0))
                        admitted_b = c.index.reserve_prefill_admit(/*allow_free=*/false, /*allow_released=*/true);
                    if (admitted_b < 0)
                        admitted_b = c.index.reserve_prefill_admit(/*allow_free=*/true, admit_released);
                } else if (under_live_share) {
                    // Already at/above total share (holding released VRAM duplicates): reclaim safe released
                    // duplicates first; only consume free blocks if surplus exists above peers' deficits.
                    if (admit_released)
                        admitted_b = c.index.reserve_prefill_admit(/*allow_free=*/false, /*allow_released=*/true);
                    if (admitted_b < 0 && has_surplus_free)
                        admitted_b = c.index.reserve_prefill_admit(/*allow_free=*/true, /*allow_released=*/false);
                } else if (has_surplus_free) {
                    admitted_b = c.index.reserve_prefill_admit(/*allow_free=*/true, /*allow_released=*/false);
                }
                if (admitted_b >= 0) ++n_reserved;
            }
            if (admitted_b < 0 && cold_used < cold_budget && admit_mask &&
                size_t(id) < admit_mask->size() && (*admit_mask)[size_t(id)] == kAdmitHotEvict) {
                bool evicted_live = false;
                admitted_b = c.index.reserve_prefill_admit(
                    layer, id, /*allow_free=*/false, /*allow_released=*/false,
                    /*allow_cold_evict=*/true, evicted_live, admit_mask);
                if (admitted_b >= 0) {
                    ++n_reserved;
                    if (evicted_live) ++cold_used;
                }
            }
            const size_t m_idx = out.miss_pos.size();
            miss_map.push_back({id, m_idx});
            out.miss_pos.push_back(i);
            out.miss_blocks.push_back(admitted_b);
            if (admitted_b >= 0) {
                out.miss_dsts.push_back(block(c, admitted_b));
            } else {
                if (!stage_buf) throw std::invalid_argument("host tier: null stage_buf for read_into");
                out.miss_dsts.push_back(stage_buf + (staged_i++) * stride);
            }
        }
        out.active = true;
        if (out.miss_pos.empty()) {
            read_into_owner_ = &out;
            guard.armed = false;
            return;
        }
        out.t0 = std::chrono::steady_clock::now();
        if (readers_ > 1 && try_acquire_pool()) {
            struct PoolGuard {
                HostExpertTier * self;
                bool armed = true;
                ~PoolGuard() noexcept { if (armed) self->release_pool(); }
            } pool_guard{this, true};
            start_pool_locked();
            ReadPool & p = *pool_;
            const size_t n_miss = out.miss_pos.size();
            const size_t P = (part_load_ && parts_ > 1) ? size_t(parts_) : 1u;
            const size_t total_jobs = n_miss * P;
            struct Payload {
                std::vector<int> ids;
                std::vector<char *> dsts;
                std::vector<uint8_t> row_major;
            };
            auto pay = std::make_shared<Payload>();
            pay->ids.resize(n_miss);
            pay->row_major.resize(n_miss, 0u);
            for (size_t m = 0; m < n_miss; ++m) {
                pay->ids[m] = out.ids[out.miss_pos[m]];
                pay->row_major[m] = (out.miss_blocks[m] < 0 && P > 1 && raw_part_load_) ? 1u : 0u;
            }
            pay->dsts = out.miss_dsts;
            auto done_ns = std::make_shared<std::atomic<int64_t>>(0);
            p.failed.assign(total_jobs, 0u);
            std::function<void(size_t)> job = [this, layer, P, pay](size_t t) {
                const size_t m = t / P;
                load_miss_part(layer, pay->ids[m], P, t % P, pay->dsts[m], pay->row_major[m] != 0u);
            };
            std::function<void()> on_done = [done_ns]() {
                done_ns->store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
            };
            out.done_ns = std::move(done_ns);
            publish_pool_job(p, total_jobs, std::move(job), std::move(on_done));
            out.async_active = true;
            pool_guard.armed = false;
        }
        if (cold_evict_budget && cold_used > 0) *cold_evict_budget = std::max(0, *cold_evict_budget - cold_used);
        read_into_owner_ = &out;
        guard.armed = false;
    }
    void abort_read_into(ReadIntoJob & out) noexcept {
        if (!out.active || read_into_owner_ != &out) return;
        if (out.async_active && pool_) {
            abort_pool_job(*pool_);
            out.async_active = false;
        }
        if (has_layer(out.layer)) {
            auto & c = cls(out.layer);
            for (int b : out.ext_blocks) c.index.unpin_ext_noexcept(b);
            for (int b : out.miss_blocks) {
                if (b >= 0) c.index.cancel_reserved_admit(b);
            }
        }
        read_into_owner_ = nullptr;
        out.active = false;
        out.ids.clear();
        out.ptrs.clear();
        out.ptr_row_major.clear();
        out.ext_blocks.clear();
        out.miss_pos.clear();
        out.miss_blocks.clear();
        out.miss_dsts.clear();
        out.dup_miss.clear();
        out.done_ns.reset();
    }
    // Wait for `out` to finish and commit admitted blocks. On throw, `out.ext_blocks` has already been
    // unpinned and cleared; callers must not unpin `out.ext_blocks` again on the error path.
    void finish_read_into(ReadIntoJob & out) {
        if (!out.active) {
            if (read_into_owner_ == &out) read_into_owner_ = nullptr;
            return;
        }
        if (read_into_owner_ != &out)
            throw std::logic_error("host tier: finish_read_into handle mismatch");
        if (out.miss_pos.empty()) {
            read_into_owner_ = nullptr;
            out.active = false;
            return;
        }
        auto & c = cls(out.layer);
        const size_t P = (part_load_ && parts_ > 1) ? size_t(parts_) : 1u;
        const size_t n_miss = out.miss_pos.size();
        std::exception_ptr error;
        std::vector<uint8_t> failed;
        bool main_helped = false;
        if (out.async_active) {
            join_pool_with_help(*pool_, error, failed, main_helped);
            out.async_active = false;
        } else {
            const size_t total_jobs = n_miss * P;
            failed.assign(total_jobs, 0u);
            for (size_t t = 0; t < total_jobs; ++t) {
                try {
                    const size_t m = t / P;
                    const int id = out.ids[out.miss_pos[m]];
                    char * dst = out.miss_dsts[m];
                    load_miss_part(out.layer, id, P, t % P, dst, out.miss_blocks[m] < 0);
                } catch (...) {
                    if (!error) error = std::current_exception();
                    failed[t] = 1u;
                }
            }
        }
        const int64_t end_ns = (!main_helped && out.done_ns)
                                   ? out.done_ns->load(std::memory_order_acquire)
                                   : 0;
        const auto t_end = (end_ns > 0)
                               ? std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(end_ns))
                               : std::chrono::steady_clock::now();
        const double ms = std::max(0.0, std::chrono::duration<double, std::milli>(t_end - out.t0).count());
        auto miss_failed = [&](size_t m) noexcept -> bool { return any_part_failed(failed, m, P); };
        uint64_t n_admit = 0, n_stream = 0;
        for (size_t m = 0; m < n_miss; ++m) {
            if (miss_failed(m)) {
                if (out.miss_blocks[m] >= 0) c.index.cancel_reserved_admit(out.miss_blocks[m]);
                continue;
            }
            const int id = out.ids[out.miss_pos[m]];
            if (out.miss_blocks[m] >= 0) {
                const int b = out.miss_blocks[m];
                if (c.index.commit_reserved_admit(b, out.layer, id)) {
                    out.ptrs[out.miss_pos[m]] = out.miss_dsts[m];
                    out.ext_blocks.push_back(b);
                    ++n_admit;
                } else {
                    // Already admitted concurrently by an interleaved call: drop reserved duplicate and reuse live block.
                    c.index.cancel_reserved_admit(b);
                    const int cur_b = c.index.find_cpu(out.layer, id);
                    if (cur_b >= 0) {
                        c.index.pin_ext(cur_b);
                        out.ext_blocks.push_back(cur_b);
                        out.miss_dsts[m] = block(c, cur_b);
                        out.ptrs[out.miss_pos[m]] = out.miss_dsts[m];
                    }
                }
            } else {
                out.ptrs[out.miss_pos[m]] = out.miss_dsts[m];
                out.ptr_row_major[out.miss_pos[m]] = (P > 1 && raw_part_load_) ? 1u : 0u;
                ++n_stream;
            }
        }
        for (const auto & [idx, m] : out.dup_miss) {
            if (!miss_failed(m)) {
                out.ptrs[idx] = out.miss_dsts[m];
                out.ptr_row_major[idx] = (out.miss_blocks[m] < 0 && P > 1 && raw_part_load_) ? 1u : 0u;
            }
        }
        if (n_admit > 0) c.index.mark_layer_seen(out.layer);
        if (error) {
            // Roll back all ext pins so callers don't leak pins on rethrow.
            for (int b : out.ext_blocks) c.index.unpin_ext_noexcept(b);
            out.ext_blocks.clear();
        }
        read_into_owner_ = nullptr;
        out.active = false;
        std::vector<size_t> done_pos = std::move(out.miss_pos);
        out.miss_pos.clear();
        out.miss_blocks.clear();
        out.miss_dsts.clear();
        out.dup_miss.clear();
        out.done_ns.reset();
        const size_t lb = layer_bytes_[size_t(out.layer)];
        {
            std::lock_guard<std::mutex> hold(stat_lock_);
            stats_.loads += n_admit;
            stats_.load_bytes += n_admit * uint64_t(lb);
            stats_.stream_reads += n_stream;
            stats_.stream_read_bytes += n_stream * uint64_t(lb);
            stats_.load_ms += ms;
            if (track_unique_reads_) {
                try {
                    for (size_t m = 0; m < n_miss; ++m) {
                        if (!miss_failed(m)) note_storage_read_locked(out.layer, out.ids[done_pos[m]], lb);
                    }
                } catch (...) {
                    // Stats tracking is best-effort; never leak caller ext_pins on OOM.
                }
            }
        }
        if (error) std::rethrow_exception(error);
    }
    // reads experts straight into caller memory (a prefill stream ring), the tier unchanged
    void read_into(int layer, const std::vector<int> & ids, const std::vector<char *> & dst) {
        if (ids.size() != dst.size()) throw std::invalid_argument("host tier: read_into sizes differ");
        (void) cls(layer);
        const size_t blk_b = layer_bytes_[size_t(layer)];
        if (part_load_ && parts_ > 1) {
            const size_t P = size_t(parts_);
            run(ids.size() * P,
                [&](size_t t) { const size_t i = t / P; part_load_(layer, ids[i], int(t % P), dst[i]); }, nullptr);
        } else {
            run(ids.size(), [&](size_t i) { load_(layer, ids[i], dst[i]); }, nullptr);
        }
        std::lock_guard<std::mutex> hold(stat_lock_);
        stats_.stream_reads += ids.size();
        stats_.stream_read_bytes += uint64_t(ids.size()) * uint64_t(blk_b);
        if (track_unique_reads_) {
            for (int id : ids) note_storage_read_locked(layer, id, blk_b);
        }
    }
    // Asynchronously admit missing experts into safe free blocks up to the layer's fair share using ReadPool,
    // without blocking the caller thread. Returns true iff at least one background read was launched.
    bool start_prefill_admit_free(int layer, const std::vector<int> & ids) {
        if (cpu_lane_fetch_owner_ || read_into_owner_ || !has_layer(layer) || ids.empty() || readers_ <= 1)
            return false;

        auto & c = cls(layer);
        int limit = c.index.safe_free_blocks();
        if (c.layer_count > 1) {
            const int share = c.index.active() / c.layer_count;
            limit = std::min(limit, std::max(0, share - c.index.layer_resident(layer)));
        }
        std::vector<int> misses;
        misses.reserve(std::min(ids.size(), size_t(limit)));
        for (int id : ids) {
            if (misses.size() == size_t(limit)) break;
            if (id < 0 || id >= experts_ || c.index.peek(layer, id) >= 0) continue;
            if (std::find(misses.begin(), misses.end(), id) == misses.end()) misses.push_back(id);
        }
        if (misses.empty()) {
            c.index.mark_layer_seen(layer);
            return false;
        }

        // Speculative prefetch reserves only free blocks. Publish after joining every read.
        begin_read_into(layer, misses, nullptr, 0, /*admit_free=*/true, prefill_admit_,
                        nullptr, nullptr, /*admit_released=*/false);
        if (!prefill_admit_.async_active) {
            abort_read_into(prefill_admit_);
            return false;
        }
        return true;
    }
    void finish_prefill_admit_free() {
        if (!prefill_admit_.active) return;
        finish_read_into(prefill_admit_);
        auto & c = cls(prefill_admit_.layer);
        for (int b : prefill_admit_.ext_blocks) c.index.unpin_ext_noexcept(b);
        prefill_admit_ = ReadIntoJob{};
    }
    void abort_prefill_admit_free() noexcept {
        abort_read_into(prefill_admit_);
    }
    // a block for an expert a bank is evicting (the caller copies its device bytes in); null when held already or no
    // block is free of pins / worth evicting under frequency admission.
    char * demote(int layer, int expert, const std::function<void()> & fence, uint16_t hint_freq = 0) {
        auto & c = cls(layer);
        if (const int b = c.index.peek(layer, expert); b >= 0) {
            c.index.ensure_min_freq(layer, expert, hint_freq);
            c.index.restore_mru(b);
            std::lock_guard<std::mutex> hold(stat_lock_);
            ++stats_.demote_hits;
            return nullptr;
        }
        const int b = c.index.try_take_demote(layer, expert, fence, hint_freq);
        if (b < 0) return nullptr;
        {
            std::lock_guard<std::mutex> hold(stat_lock_);
            ++stats_.demotes;
            stats_.demote_bytes += uint64_t(layer_bytes_[size_t(layer)]);
        }
        return block(c, b);
    }
    // Discard a failed demotion after draining any copies that may have touched its block.
    void discard(int layer, int expert) {
        auto & c = cls(layer);
        const int b = c.index.peek(layer, expert);
        if (b >= 0) c.index.drop(b);
    }
    void release(int layer, int expert) { cls(layer).index.release(layer, expert); }
    // If an evicted VRAM expert is still held in HostTier (e.g. marked released during an inclusive-decode
    // hot prefill), clear its released marker and restore it to MRU with zero D2H copy.
    void restore_if_held(int layer, int expert) {
        if (!has_layer(layer)) return;
        auto & c = cls(layer);
        if (const int b = c.index.peek(layer, expert); b >= 0) c.index.restore_mru(b);
    }
    void unpin_all() { for (auto & c : classes_) c->index.unpin_all(); }
    // Pin RAM-resident experts with long-lived external pins (immune to unpin_all() during concurrent GPU lots).
    void pin_ram_hits_ext(int layer, const std::vector<int> & ids,
                          std::vector<const char *> & out_ptrs, std::vector<int> & out_blocks) {
        auto & c = cls(layer);
        for (int id : ids) {
            if (id < 0 || id >= experts_) throw std::out_of_range("host tier: expert out of range");
        }
        out_ptrs.resize(ids.size());
        out_blocks.clear();
        out_blocks.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            const int b = c.index.find_cpu(layer, ids[i]);
            if (b >= 0) {
                c.index.pin_ext(b);
                out_ptrs[i] = block(c, b);
                out_blocks.push_back(b);
            } else {
                out_ptrs[i] = nullptr;
            }
        }
    }
    void unpin_ext_blocks(int layer, const std::vector<int> & blocks) {
        if (blocks.empty()) return;
        auto & c = cls(layer);
        for (int b : blocks) c.index.unpin_ext(b);
    }
    void touch_for_dma(int layer, int expert) { cls(layer).index.touch_dma(layer, expert); }
    uint64_t mark() { uint64_t m = 0; for (auto & c : classes_) m = c->index.mark(); return m; }
    void complete(uint64_t through) { for (auto & c : classes_) c->index.complete(through); }
    // every held block: f(layer, expert, bytes)
    template <class F> void for_each(F && f) const {
        for (const auto & c : classes_) for (int b = 0; b < c->index.blocks(); ++b) {
            const auto [l, e] = c->index.key_of(b); if (l >= 0) f(l, e, static_cast<const char *>(block(*c, b)));
        }
    }
    int blocks() const { int n = 0; for (const auto & c : classes_) n += c->index.active(); return n; }
    // blocks of layer's size class still free (taking one evicts nothing)
    int room(int layer) const { const auto & c = cls(layer); return c.index.active() - c.index.resident(); }
    // blocks of layer's size class immediately free and safe to reserve with zero GPU fence
    int safe_free_blocks(int layer) const { return cls(layer).index.safe_free_blocks(); }
    // blocks of layer's size class that are free or released (VRAM duplicates; taking one evicts no useful resident)
    int free_or_released(int layer) const {
        const auto & c = cls(layer);
        return (c.index.active() - c.index.resident()) + c.index.releasable();
    }
    // bytes of the experts the tier has no block for: what one more chunk could hold of use
    size_t missing_bytes() const {
        size_t n = 0;
        for (const auto & c : classes_) n += size_t(std::max(0, c->layer_count * experts_ - c->index.active())) * c->bytes;
        return n;
    }
    // bytes actually packed into one elastic chunk across all size classes (<= chunk_bytes_; smaller when
    // chunk_bytes_ is not a multiple of block size, e.g. 369 * 1454080 < 512 MiB on Qwen4-35B)
    size_t chunk_packed_bytes() const {
        size_t n = 0;
        for (const auto & c : classes_) n += size_t(std::max(0, c->per_chunk)) * c->bytes;
        return n;
    }
    int chunk_block_count() const {
        int n = 0;
        for (const auto & c : classes_) n += std::max(0, c->per_chunk);
        return n;
    }
    int resident() const { int n = 0; for (const auto & c : classes_) n += c->index.resident(); return n; }
    // Backing slot bytes in pinned RAM (`c->bytes`, >= payload `layer_bytes` under class coalescing);
    // I/O counters in `stats()` report exact payload bytes (`layer_bytes_`).
    size_t usable_bytes() const { size_t n = 0; for (const auto & c : classes_) n += size_t(c->index.active()) * c->bytes; return n; }
    size_t resident_bytes() const { size_t n = 0; for (const auto & c : classes_) n += size_t(c->index.resident()) * c->bytes; return n; }
    int classes() const { return int(classes_.size()); }
    HostTierIndex::Stats index_stats() const {
        HostTierIndex::Stats t;
        for (const auto & c : classes_) { const auto & x = c->index.stats(); t.hits += x.hits; t.misses += x.misses; t.taken_free += x.taken_free;
            t.evictions += x.evictions; t.fences += x.fences; t.released += x.released; t.refused += x.refused; t.bypassed += x.bypassed; }
        return t;
    }
    const Stats & stats() const { return stats_; }
    void set_track_unique_reads(bool on) {
        std::lock_guard<std::mutex> hold(stat_lock_);
        track_unique_reads_ = on;
    }
    void reset_unique_reads(bool reset_request) {
        std::lock_guard<std::mutex> hold(stat_lock_);
        if (!track_unique_reads_) return;
        ++phase_read_gen_;
        phase_unique_reads_ = 0;
        phase_unique_bytes_ = 0;
        if (reset_request) {
            ++req_read_gen_;
            req_unique_reads_ = 0;
            req_unique_bytes_ = 0;
        }
    }
    UniqueReadStats unique_read_stats() const {
        std::lock_guard<std::mutex> hold(stat_lock_);
        return {req_unique_reads_, req_unique_bytes_, phase_unique_reads_, phase_unique_bytes_};
    }

private:
    static void group_size_classes(const std::vector<size_t> & layer_bytes,
                                   std::vector<size_t> & sizes,
                                   std::vector<size_t> & counts,
                                   std::vector<int> * class_of = nullptr,
                                   double max_class_ratio = 1.0) {
        sizes.clear();
        counts.clear();
        if (class_of) class_of->assign(layer_bytes.size(), -1);
        const bool coalesce = std::isfinite(max_class_ratio) && max_class_ratio > 1.0;
        const std::vector<size_t> coalesced =
            coalesce ? host_tier_coalesce_size_classes(layer_bytes, max_class_ratio) : std::vector<size_t>{};
        const std::vector<size_t> & eff = coalesce ? coalesced : layer_bytes;
        for (size_t l = 0; l < eff.size(); ++l) {
            const size_t b = eff[l];
            if (!b) continue;
            auto it = std::find(sizes.begin(), sizes.end(), b);
            if (it == sizes.end()) {
                sizes.push_back(b);
                counts.push_back(0);
                it = sizes.end() - 1;
            }
            const size_t k = size_t(it - sizes.begin());
            if (class_of) (*class_of)[l] = int(k);
            ++counts[k];
        }
    }
    static std::vector<size_t> class_weights(const std::vector<size_t> & layer_bytes,
                                             const std::vector<size_t> & counts,
                                             const std::vector<int> & class_of,
                                             int experts_per_layer,
                                             const std::vector<int> & layer_vram_slots) {
        if (experts_per_layer <= 0 || layer_vram_slots.size() != layer_bytes.size()) return counts;
        std::vector<size_t> w(counts.size(), 0);
        for (size_t l = 0; l < layer_bytes.size(); ++l) {
            if (class_of[l] < 0) continue;
            const int res = std::clamp(layer_vram_slots[l], 0, experts_per_layer);
            const size_t def = size_t(std::max(1, experts_per_layer - res));
            w[size_t(class_of[l])] += def;
        }
        return w;
    }
    static std::vector<int> class_caps(const std::vector<size_t> & def_weights,
                                       bool has_deficit,
                                       int target_chunks) {
        // Caps only redistribute surplus blocks into peer classes when >= 2 classes exist.
        // Floor effective deficit at 32 blocks so tiny-deficit / full-VRAM classes do not cap to 1 block/chunk
        // and fail downstream per-class minimum-block checks on small (< 32-chunk) hosts.
        if (target_chunks <= 0 || !has_deficit || def_weights.size() <= 1) return {};
        constexpr size_t kMinClassBlocksFloor = 32u;
        std::vector<int> caps(def_weights.size(), 0);
        for (size_t k = 0; k < def_weights.size(); ++k) {
            if (!def_weights[k]) continue;
            const size_t eff_def = std::max(def_weights[k], kMinClassBlocksFloor);
            const size_t c = 1u + (eff_def - 1u) / size_t(target_chunks);
            caps[k] = int(std::min<size_t>(c, size_t(std::numeric_limits<int>::max())));
        }
        return caps;
    }
    // blocks [0, base_blocks) in the base memory, then per_chunk blocks per elastic chunk (at chunk_at inside each chunk)
    struct Class { HostTierIndex index; size_t bytes; char * base; int base_blocks, per_chunk; size_t chunk_at; int layer_count = 0; };
    char * block(const Class & c, int b) const {
        if (b < c.base_blocks) return c.base + size_t(b) * c.bytes;
        const int k = (b - c.base_blocks) / c.per_chunk, i = (b - c.base_blocks) % c.per_chunk;
        return chunk_mem_[size_t(k)] + c.chunk_at + size_t(i) * c.bytes;
    }
    static std::vector<int> chunk_blocks(const Class & c, int chunk) {
        std::vector<int> v; for (int i = 0; i < c.per_chunk; ++i) v.push_back(c.base_blocks + chunk * c.per_chunk + i); return v;
    }
    Class & cls(int layer) {
        const int k = layer >= 0 && layer < layers_ ? class_of_[size_t(layer)] : -1;
        if (k < 0) throw std::out_of_range("host tier: a layer the tier does not hold");
        return *classes_[size_t(k)];
    }
    const Class & cls(int layer) const { return const_cast<HostExpertTier *>(this)->cls(layer); }
    struct ReadPool {
        std::mutex mu;
        std::condition_variable cv_work, cv_done;
        std::vector<std::thread> workers;
        bool stop = false;
        uint64_t gen = 0;
        size_t active = 0;
        size_t total_jobs = 0;
        std::atomic<size_t> next{0};
        std::atomic<size_t> remaining_workers{0};
        const std::function<void(size_t)> * job = nullptr;
        std::function<void()> on_all_done;
        std::mutex err_mu;
        std::exception_ptr error;
        std::vector<uint8_t> failed;
        ~ReadPool() noexcept {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto & t : workers) if (t.joinable()) t.join();
        }
    };
    void load_miss_part(int layer, int id, size_t P, size_t part, char * dst, bool use_raw) const {
        if (P > 1) {
            if (use_raw && raw_part_load_) raw_part_load_(layer, id, int(part), dst);
            else part_load_(layer, id, int(part), dst);
        } else {
            load_(layer, id, dst);
        }
    }
    void publish_pool_job(ReadPool & p, size_t total_jobs, std::function<void(size_t)> job,
                          std::function<void()> on_done) noexcept {
        async_job_ = std::move(job);
        p.on_all_done = std::move(on_done);
        p.total_jobs = total_jobs;
        p.next.store(0, std::memory_order_relaxed);
        p.remaining_workers.store(p.workers.size(), std::memory_order_relaxed);
        p.job = &async_job_;
        p.error = nullptr;
        {
            std::lock_guard<std::mutex> plk(p.mu);
            p.active = p.workers.size();
            ++p.gen;
        }
        p.cv_work.notify_all();
    }
    void abort_pool_job(ReadPool & p) noexcept {
        p.next.store(p.total_jobs, std::memory_order_relaxed);
        {
            std::unique_lock<std::mutex> lk(p.mu);
            p.cv_done.wait(lk, [&] { return p.active == 0; });
        }
        p.job = nullptr;
        p.on_all_done = nullptr;
        async_job_ = nullptr;
        release_pool();
    }
    void join_pool_with_help(ReadPool & p, std::exception_ptr & error,
                             std::vector<uint8_t> & failed, bool & main_helped) {
        for (size_t i; (i = p.next.fetch_add(1, std::memory_order_relaxed)) < p.total_jobs;) {
            main_helped = true;
            try { async_job_(i); } catch (...) {
                std::lock_guard<std::mutex> g(p.err_mu);
                if (!p.error) p.error = std::current_exception();
                p.failed[i] = 1u;
            }
        }
        {
            std::unique_lock<std::mutex> lk(p.mu);
            p.cv_done.wait(lk, [&] { return p.active == 0; });
        }
        p.job = nullptr;
        p.on_all_done = nullptr;
        error = p.error;
        failed = std::move(p.failed);
        async_job_ = nullptr;
        release_pool();
    }
    // Sum of remaining fair-share block deficits across all other layers in `layer`'s size class.
    int other_layers_deficit(int layer, int share) const noexcept {
        if (share <= 0) return 0;
        const int ci = class_of_[size_t(layer)];
        const auto & idx = classes_[size_t(ci)]->index;
        int deficit = 0;
        for (int l = 0; l < layers_; ++l) {
            if (l != layer && class_of_[size_t(l)] == ci) {
                const int live = idx.layer_live_resident(l);
                if (live < share) deficit += (share - live);
            }
        }
        return deficit;
    }
    static bool any_part_failed(const std::vector<uint8_t> & failed, size_t m, size_t P) noexcept {
        const size_t beg = m * P;
        const size_t end = std::min(failed.size(), beg + P);
        for (size_t t = beg; t < end; ++t) if (failed[t]) return true;
        return false;
    }
    void start_pool_locked() {
        if (pool_ || readers_ <= 1) return;
        auto p = std::make_unique<ReadPool>();
        const int n_bg = readers_ - 1;
        p->workers.reserve(size_t(n_bg));
#if defined(__linux__)
        const bool restore_aff = has_init_affinity_;
        const cpu_set_t init_aff = init_affinity_;
        const bool low_prio = reader_low_prio_;
#endif
        for (int w = 0; w < n_bg; ++w) {
#if defined(__linux__)
            p->workers.emplace_back([rp = p.get(), restore_aff, init_aff, low_prio] {
                if (low_prio) {
                    errno = 0;
                    const int cur = getpriority(PRIO_PROCESS, 0);
                    const int target = (cur == -1 && errno != 0) ? 10 : std::min(19, cur + 10);
                    (void) setpriority(PRIO_PROCESS, 0, target);
                }
                if (restore_aff) {
                    (void) pthread_setaffinity_np(pthread_self(), sizeof(init_aff), &init_aff);
                }
#else
            p->workers.emplace_back([rp = p.get()] {
#endif
                uint64_t seen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(rp->mu);
                        rp->cv_work.wait(lk, [&] { return rp->stop || rp->gen != seen; });
                        if (rp->stop) return;
                        seen = rp->gen;
                    }
                    for (size_t i; (i = rp->next.fetch_add(1, std::memory_order_relaxed)) < rp->total_jobs;) {
                        try { (*rp->job)(i); } catch (...) {
                            std::lock_guard<std::mutex> g(rp->err_mu);
                            if (!rp->error) rp->error = std::current_exception();
                            rp->failed[i] = 1u;
                        }
                    }
                    if (rp->remaining_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        if (rp->on_all_done) rp->on_all_done();
                    }
                    {
                        std::lock_guard<std::mutex> lk(rp->mu);
                        if (--rp->active == 0) rp->cv_done.notify_one();
                    }
                }
            });
        }
        pool_ = std::move(p);
    }
    // runs n jobs on up to readers_ persistent threads (the calling thread included); a failed job runs `undo`
    // and the first error is rethrown after every job has finished
    void run(size_t n, const std::function<void(size_t)> & job, const std::function<void(size_t)> & undo) {
        if (!n) return;
        const auto t0 = std::chrono::steady_clock::now();
        std::exception_ptr error;
        std::vector<uint8_t> failed;
        try {
            failed.assign(n, 0u);
        } catch (...) {
            if (undo) for (size_t i = 0; i < n; ++i) undo(i);
            throw;
        }
        bool ran_pool = false;
        if (n > 1 && readers_ > 1 && try_acquire_pool()) {
            struct PoolGuard {
                HostExpertTier * self;
                ~PoolGuard() noexcept { self->release_pool(); }
            } pool_guard{this};
            bool pool_ready = false;
            try {
                start_pool_locked();
                pool_->failed.assign(n, 0u);
                pool_ready = true;
            } catch (...) {}
            if (pool_ready) {
                ReadPool & p = *pool_;
                p.total_jobs = n;
                p.next.store(0, std::memory_order_relaxed);
                p.remaining_workers.store(p.workers.size(), std::memory_order_relaxed);
                p.job = &job;
                p.on_all_done = nullptr;
                p.error = nullptr;
                {
                    std::lock_guard<std::mutex> lk(p.mu);
                    p.active = p.workers.size();
                    ++p.gen;
                }
                p.cv_work.notify_all();
                for (size_t i; (i = p.next.fetch_add(1, std::memory_order_relaxed)) < n;) {
                    try { job(i); } catch (...) {
                        std::lock_guard<std::mutex> g(p.err_mu);
                        if (!p.error) p.error = std::current_exception();
                        p.failed[i] = 1u;
                    }
                }
                {
                    std::unique_lock<std::mutex> lk(p.mu);
                    p.cv_done.wait(lk, [&] { return p.active == 0; });
                }
                p.job = nullptr;
                error = p.error;
                failed = std::move(p.failed);
                ran_pool = true;
            }
        }
        if (!ran_pool) {
            // Single job, single reader, pool startup fallback, or concurrent caller while pool threads saturate I/O.
            for (size_t i = 0; i < n; ++i) {
                try { job(i); } catch (...) { if (!error) error = std::current_exception(); failed[i] = 1u; }
            }
        }
        { std::lock_guard<std::mutex> hold(stat_lock_); stats_.load_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
        if (undo) for (size_t i = 0; i < n; ++i) if (failed[i]) undo(i);
        if (error) std::rethrow_exception(error);
    }
    void ensure_scratch(size_t bytes) {
        if (bytes <= scratch_bytes_) return;
        free_scratch();
        scratch_mem_ = static_cast<char *>(::operator new(bytes, std::align_val_t{4096}));
        scratch_bytes_ = bytes;
    }
    void free_scratch() noexcept {
        if (scratch_mem_) {
            ::operator delete(scratch_mem_, std::align_val_t{4096});
            scratch_mem_ = nullptr;
            scratch_bytes_ = 0;
        }
    }
    int layers_, experts_;
    Load load_;
    LoadPart part_load_;
    LoadPart raw_part_load_;
    int parts_ = 1;
    int readers_;
    bool freq_mode_ = false;
    std::vector<size_t> layer_bytes_;
    std::vector<int> class_of_;
    std::vector<std::unique_ptr<Class>> classes_;
    size_t chunk_bytes_;
    std::vector<char *> chunk_mem_;
    char * scratch_mem_ = nullptr;
    size_t scratch_bytes_ = 0;
    void note_storage_read_locked(int layer, int expert, size_t blk_bytes) {
        if (layer < 0 || layer >= layers_ || expert < 0 || expert >= experts_) return;
        const size_t n_exp = size_t(layers_) * size_t(experts_);
        if (read_gen_vec_.size() < n_exp) read_gen_vec_.assign(n_exp, {0u, 0u});
        auto & g = read_gen_vec_[size_t(layer) * size_t(experts_) + size_t(expert)];
        if (g.first != req_read_gen_) {
            g.first = req_read_gen_;
            ++req_unique_reads_;
            req_unique_bytes_ += uint64_t(blk_bytes);
        }
        if (g.second != phase_read_gen_) {
            g.second = phase_read_gen_;
            ++phase_unique_reads_;
            phase_unique_bytes_ += uint64_t(blk_bytes);
        }
    }
    ReadIntoJob prefill_admit_;
    const CpuLaneFetch * cpu_lane_fetch_owner_ = nullptr;
    const ReadIntoJob * read_into_owner_ = nullptr;
    Stats stats_; mutable std::mutex stat_lock_;  // read_into runs on a prefetch thread beside the cache's reads (the index is the caller's thread only)
    bool track_unique_reads_ = false;
    uint64_t req_read_gen_ = 1, phase_read_gen_ = 1;
    uint64_t req_unique_reads_ = 0, req_unique_bytes_ = 0, phase_unique_reads_ = 0, phase_unique_bytes_ = 0;
    std::vector<std::pair<uint64_t, uint64_t>> read_gen_vec_;
    bool try_acquire_pool() noexcept { return !pool_busy_.exchange(true, std::memory_order_acq_rel); }
    void release_pool() noexcept { pool_busy_.store(false, std::memory_order_release); }
    std::atomic<bool> pool_busy_{false};
    std::function<void(size_t)> async_job_;
    std::unique_ptr<ReadPool> pool_;
    bool reader_low_prio_ = false;
#if defined(__linux__)
    bool has_init_affinity_ = false;
    cpu_set_t init_affinity_{};
#endif
};

// Exact overflow-free check for `available >= need + chunk + margin`.
inline bool tier_ram_covers(uint64_t available, uint64_t need, uint64_t chunk, uint64_t margin) noexcept {
    if (available < need) return false;
    const uint64_t spare = available - need;
    return spare >= chunk && spare - chunk >= margin;
}

// Whether one more elastic chunk can attach while leaving `need + attach_margin` available (hysteresis avoids
// attach/detach ping-pong on small host RAM dips between requests).
inline bool tier_can_attach_chunk(const HostExpertTier & tier, uint64_t need, uint64_t available,
                                  int most = std::numeric_limits<int>::max(), uint64_t attach_margin = 0) {
    const int n = tier.attached_chunks();
    if (n >= tier.chunks() || n >= most) return false;
    const uint64_t chunk = uint64_t(tier.chunk_bytes());
    const size_t fill = tier.chunk_packed_bytes();
    if (!chunk || !fill || tier.missing_bytes() < fill) return false;
    return tier_ram_covers(available, need, chunk, attach_margin);
}

// The tier's elastic chunks follow the RAM left available (decode_rules.hpp host_tier_keep): chunks are detached (their
// memory freed) until `need` bytes are available, then detached chunks attached again while one more still leaves
// `need + attach_margin` and the experts without a block would fill it (bounded by `max_attach` chunks per call).
// The caller has drained every copy (device sync) and holds no tier pins. attach = false: chunks are only given back
// (request start, or a prompt beside a running reply). most: never more than this many (what give_back_chunk left when
// the system refused pinned memory): chunks a smaller request took again go. fixed: the first chunks belong to the tier's
// own size (attach_fixed) and do not go for RAM. Returns the chunks attached.
template <class Available, class Alloc, class Free>
inline int fit_tier_chunks(HostExpertTier & tier, uint64_t need, Available available, Alloc alloc, Free release, bool attach = true,
                           int most = std::numeric_limits<int>::max(), int fixed = 0,
                           int max_attach = std::numeric_limits<int>::max(), uint64_t attach_margin = 0) {
    tier.mark();  // nothing is in flight: what the last step touched may go
    for (int k = tier.chunks() - 1; k >= 0 && (tier.attached_chunks() > most || (k >= fixed && available() < need)); --k)
        if (tier.attached(k)) release(tier.detach(k));
    int added = 0;
    const uint64_t chunk = uint64_t(tier.chunk_bytes());
    const size_t fill = tier.chunk_packed_bytes();
    for (int k = 0; attach && added < max_attach && k < tier.chunks() && tier.attached_chunks() < most; ++k) {
        if (tier.attached(k)) continue;
        if (!fill || tier.missing_bytes() < fill || !tier_ram_covers(available(), need, chunk, attach_margin)) break;
        char * m = alloc(tier.chunk_bytes()); if (!m) break;
        tier.attach(k, m);
        ++added;
    }
    return tier.attached_chunks();
}

// fit_tier_chunks with the same values would change nothing. False too when too little is available: the caller then also asks
// other holders of host RAM to give some back. attach = false: request path only detaches and never pins synchronously.
inline bool tier_chunks_settled(const HostExpertTier & tier, uint64_t need, uint64_t available,
                                int most = std::numeric_limits<int>::max(), bool attach = true,
                                uint64_t attach_margin = 0) {
    const int n = tier.attached_chunks();
    if (available < need || n > most) return false;
    if (!attach) return true;
    return !tier_can_attach_chunk(tier, need, available, most, attach_margin);
}

// How many chunks a request starts with, from what was left when the system refused pinned memory to an earlier one. It holds for
// requests that need as much RAM or more: after a long prompt a short one takes its chunks again.
struct ChunkLimit {
    std::map<uint64_t, int> left;  // a refused request's need -> chunks left then
    int most(uint64_t need) const {
        int n = std::numeric_limits<int>::max();
        for (const auto & [at, k] : left) if (at <= need) n = std::min(n, k);
        return n;
    }
    void refused(uint64_t need, int chunks) {
        if (chunks >= most(need)) return;
        left[need] = chunks;
        for (auto x = std::next(left.find(need)); x != left.end();) x = x->second >= chunks ? left.erase(x) : std::next(x);
    }
};

// The system refused pinned memory in the middle of a request: the last idle chunk goes, and the caller asks the system again
// (part of what it wants may be free, so one at a time). A chunk with an expert the running step uses stays. The caller has
// drained every copy. Returns the bytes given back, 0 when no chunk is left to give.
template <class Free>
inline size_t give_back_chunk(HostExpertTier & tier, Free release) {
    for (int k = tier.chunks() - 1; k >= 0; --k)
        if (tier.attached(k) && tier.chunk_idle(k)) { release(tier.detach(k)); return tier.chunk_bytes(); }
    return 0;
}

struct TierFitResult {
    int before = 0;
    int after = 0;
    bool refused = false;
    bool backed_off = false;
};

// Fit elastic chunks to available host RAM while applying pin-refusal backoff and ChunkLimit updates.
// When `idle_limit` is true, pin-cap refusals are keyed at 0 so a later drop in idle `need` (after keeping
// a slot model or growing the stream ring) cannot retry into the same OS pin ceiling.
template <class Available, class Alloc, class Free>
inline TierFitResult fit_tier_with_backoff(HostExpertTier & tier, uint64_t need, ChunkLimit & limit,
                                           bool & idle_climbed, Available available, Alloc alloc, Free release,
                                           bool attach = true, int fixed = 0,
                                           int max_attach = std::numeric_limits<int>::max(),
                                           uint64_t attach_margin = 0, bool idle_limit = false) {
    TierFitResult res;
    res.before = tier.attached_chunks();
    bool refused = false;
    const int most = limit.most(need);
    (void) fit_tier_chunks(tier, need, available,
                           [&](size_t bytes) { char * m = alloc(bytes); refused |= !m; return m; },
                           release, attach, most, fixed, max_attach, attach_margin);
    const int mid = tier.attached_chunks();
    if (mid < res.before) idle_climbed = false;
    if (refused) {
        if (mid > res.before || idle_climbed) {
            res.backed_off = give_back_chunk(tier, release) > 0;
            idle_climbed = false;
        }
        limit.refused(idle_limit ? 0 : need, tier.attached_chunks());
    } else if (idle_limit && mid > res.before) {
        idle_climbed = true;
    }
    res.after = tier.attached_chunks();
    res.refused = refused;
    return res;
}

// The tier's own memory as chunks, so that a refused buffer can take some of it back: the first `fixed` ones are attached.
// The system refuses one: the last goes back too, for what the driver pins by itself. false: refused.
template <class Alloc, class Free>
inline bool attach_fixed(HostExpertTier & tier, int fixed, Alloc alloc, Free release) {
    for (int k = 0; k < fixed; ++k) {
        char * m = alloc(tier.chunk_bytes());
        if (!m) { (void) give_back_chunk(tier, release); return false; }
        tier.attach(k, m);
    }
    return true;
}

// Fill the tier's free blocks (at start or after attaching new chunks; skipping already-resident experts). Layers
// take turns, `step` experts each, so every layer gets its share of its size class; nothing is evicted. owned[l]:
// the tier holds layer l. `max_reads > 0` caps total experts read in this call (0 = unbounded). Returns newly read count.
inline int warm_tier(HostExpertTier & tier, const std::vector<char> & owned, int experts, int step = 64,
                     int max_reads = 0) {
    int read = 0;
    const int nlayers = int(owned.size());
    std::vector<int> next(size_t(nlayers), 0);
    struct MarkGuard {
        HostExpertTier & tier;
        ~MarkGuard() noexcept { tier.mark(); }
    } mark_guard{tier};
    for (;;) {
        bool any = false;
        for (int l = 0; l < nlayers; ++l) {
            if (!owned[size_t(l)]) continue;
            int cap = std::min(step, tier.room(l));
            if (max_reads > 0) cap = std::min(cap, max_reads - read);
            if (cap <= 0) continue;
            std::vector<int> ids;
            ids.reserve(size_t(cap));
            for (int & e = next[size_t(l)]; e < experts && int(ids.size()) < cap; ++e) {
                if (tier.peek(l, e) < 0) ids.push_back(e);
            }
            if (ids.empty()) continue;
            struct UnpinGuard {
                HostExpertTier & tier;
                bool active = true;
                ~UnpinGuard() noexcept {
                    if (active) tier.unpin_all();
                }
            } unpin_guard{tier};
            tier.ensure(l, ids, [] {});
            tier.unpin_all();
            unpin_guard.active = false;
            read += int(ids.size());
            any = true;
            if (max_reads > 0 && read >= max_reads) return read;
        }
        if (!any) break;
    }
    return read;
}

}  // namespace tqllm
