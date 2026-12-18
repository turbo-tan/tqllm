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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace tqllm {

class HostTierIndex {
public:
    struct Stats {
        uint64_t hits = 0, misses = 0, taken_free = 0, evictions = 0, fences = 0, released = 0, refused = 0, retired = 0;
        uint64_t bypassed = 0;
    };
    static constexpr uint16_t kMaxFreq = 15;
    HostTierIndex(int layers, int experts, int blocks, int class_layers = 0)
        : layers_(layers), experts_(experts), where_(size_t(layers) * size_t(experts), -1),
          layer_resident_(size_t(layers), 0), blocks_(size_t(blocks)), free_buf_(size_t(blocks)) {
        if (layers < 1 || experts < 1 || blocks < 0) throw std::invalid_argument("host tier: invalid shape");
        const int eff_layers = (class_layers > 0 && class_layers < layers) ? class_layers : layers;
        age_period_ = std::max<uint64_t>(1024, uint64_t(eff_layers) * uint64_t(experts_) * 2u);
        pinned_.reserve(size_t(blocks));
        for (int b = 0; b < blocks; ++b) free_buf_[size_t(b)] = {b, 0};
        free_size_ = size_t(blocks);
    }
    void set_frequency_admission(bool on) {
        freq_mode_ = on;
        if (on && freq_.empty()) freq_.assign(size_t(layers_) * size_t(experts_), 0);
    }
    bool frequency_admission() const { return freq_mode_; }
    void credit(int layer, int expert, uint16_t weight = 1) {
        if (!freq_mode_ || !weight) return;
        note_freq(key(layer, expert), weight);
    }
    uint16_t frequency(int layer, int expert) const {
        if (!freq_mode_ || freq_.empty()) return 0;
        return freq_[key(layer, expert)];
    }
    int layer_resident(int layer) const { return layer_resident_.at(size_t(layer)); }
    int blocks() const { return int(blocks_.size()); }
    int active() const { return int(blocks_.size()) - off_; }
    int resident() const { return resident_; }
    int releasable() const { return released_count_; }
    // the block holding (layer, expert), -1 if none; a hit is touched (most recently used, read in this epoch)
    int find(int layer, int expert) {
        const size_t k = key(layer, expert);
        if (freq_mode_) note_freq(k, 1);
        const int b = where_[k];
        if (b < 0) { ++stats_.misses; return -1; }
        touch(b); ++stats_.hits; return b;
    }
    // CPU-only lookup: updates frequency and MRU without bumping GPU async-copy epoch `used`
    // (CPU reads finish before unpin_all(), so they never need a CUDA stream fence).
    int find_cpu(int layer, int expert) {
        const size_t k = key(layer, expert);
        if (freq_mode_) note_freq(k, 1);
        const int b = where_[k];
        if (b < 0) { ++stats_.misses; return -1; }
        restore_mru(b); ++stats_.hits; return b;
    }
    int peek(int layer, int expert) const { return where_[key(layer, expert)]; }
    void touch(int b) {
        auto & x = blocks_.at(size_t(b));
        x.used = epoch_;
        if (x.released) { x.released = false; --released_count_; }
        unlink(b);
        push_mru(b);
    }
    // A released block whose GPU copy was evicted returns to MRU without bumping its copy epoch.
    void restore_mru(int b) {
        auto & x = blocks_.at(size_t(b));
        if (x.key < 0) return;
        if (x.released) { x.released = false; --released_count_; }
        unlink(b);
        push_mru(b);
    }
    void pin(int b) {
        auto & x = blocks_.at(size_t(b));
        if (x.pins == 0) pinned_.push_back(b);
        ++x.pins;
    }
    void unpin_all() { for (int b : pinned_) blocks_[size_t(b)].pins = 0; pinned_.clear(); }
    void unpin_one_noexcept(int b) noexcept {
        if (b < 0 || size_t(b) >= blocks_.size()) return;
        auto & x = blocks_[size_t(b)];
        if (x.pins > 0 && --x.pins == 0) pinned_.erase(std::remove(pinned_.begin(), pinned_.end(), b), pinned_.end());
    }
    // Long-lived external pins (e.g. concurrent CPU-lane worker): immune to unpin_all() across interleaved GPU lots.
    void pin_ext(int b) { ++blocks_.at(size_t(b)).ext_pins; }
    void unpin_ext(int b) {
        auto & p = blocks_.at(size_t(b)).ext_pins;
        if (p <= 0) throw std::logic_error("host tier: unpin_ext of unpinned block");
        --p;
    }
    void unpin_ext_noexcept(int b) noexcept {
        if (b < 0 || size_t(b) >= blocks_.size()) return;
        auto & p = blocks_[size_t(b)].ext_pins;
        if (p > 0) --p;
    }
    void promote_pin_to_ext(int b) {
        auto & x = blocks_.at(size_t(b));
        if (x.pins > 0) {
            --x.pins;
            if (x.pins == 0) pinned_.erase(std::remove(pinned_.begin(), pinned_.end(), b), pinned_.end());
        }
        ++x.ext_pins;
    }
    // Reserve a safe free or released block with ext_pins = 1 WITHOUT publishing where_[k] = b yet,
    // so concurrent readers/caches never observe half-filled async ReadPool buffers before commit.
    int reserve_prefill_admit(bool allow_free, bool allow_released) {
        int b = -1;
        if (allow_free) b = take_free_safe();
        if (b < 0 && allow_released) b = take_released_safe();
        if (b >= 0) ++blocks_[size_t(b)].ext_pins;
        return b;
    }
    // Publish a reserved block once its async read completes cleanly; keeps ext_pins unchanged.
    // Returns false if (layer, expert) became resident via another path in the meantime.
    bool commit_reserved_admit(int b, int layer, int expert) {
        const size_t k = key(layer, expert);
        if (where_[k] >= 0) return false;
        auto & x = blocks_.at(size_t(b));
        if (x.key >= 0 || x.off) return false;
        if (freq_mode_ && freq_[k] == 0) note_freq(k, 1);
        x.key = int64_t(k);
        where_[k] = b;
        ++resident_;
        ++layer_resident_[size_t(layer)];
        touch(b);
        return true;
    }
    // Release an unpublished reserved block back to the free list (non-allocating for noexcept rollback).
    void cancel_reserved_admit(int b) noexcept {
        if (b < 0 || size_t(b) >= blocks_.size()) return;
        unpin_ext_noexcept(b);
        auto & x = blocks_[size_t(b)];
        if (x.key < 0 && !x.off && !x.linked) free_push_front({b, 0});
    }
    void touch_dma(int layer, int expert) {
        const int b = where_[key(layer, expert)];
        if (b >= 0) touch(b);
    }
    // a block for (layer, expert), which must not be held: a free block whose release has completed, else the least
    // recently used unpinned block whose last copy has completed, else (after `fence`) any free or unpinned block. The
    // block comes back pinned and touched; -1 when every block is pinned.
    int take(int layer, int expert, const std::function<void()> & fence) {
        const size_t k = key(layer, expert);
        if (where_[k] >= 0) throw std::logic_error("host tier: take of a held expert");
        int b = take_safe();
        if (b < 0 && any_unpinned()) {
            if (!fence) throw std::logic_error("host tier: a block needs a fence and none was given");
            // the fence drains the copies submitted so far: the epochs before the open one (the open epoch's copies may
            // still be queued on the host, unsubmitted: a block released in it stays unsafe)
            fence(); complete(epoch_); ++stats_.fences; b = take_safe();
        }
        if (b < 0) { ++stats_.refused; return -1; }
        assign_block(b, layer, k);
        return b;
    }
    // Frequency-gated admission for decode/verify cold misses:
    // - Always admits into a safe free block or a safe released (VRAM-duplicate) block.
    // - Otherwise compares the candidate's decayed frequency against the coldest sampled LRU victim;
    //   1-shot cold misses (freq < 2 or freq < victim_freq) are bypassed (-1) so they stream through
    //   temporary CPU scratch without evicting warm HostTier residents.
    int try_take_admit(int layer, int expert, const std::function<void()> & fence, bool for_cpu = false) {
        if (!freq_mode_) {
            const int b = take(layer, expert, fence);
            if (b >= 0 && for_cpu) blocks_[size_t(b)].used = 0;
            return b;
        }
        const size_t k = key(layer, expert);
        if (where_[k] >= 0) throw std::logic_error("host tier: take of a held expert");
        if (int b = take_free_or_released_safe(); b >= 0) {
            assign_block(b, layer, k, for_cpu);
            return b;
        }
        // Reclaim an earlier-epoch free or released (VRAM-duplicate) block via fence before evicting a live warm resident,
        // except on the CPU lane (`for_cpu == true`): CPU misses have a zero-stall scratch fallback and must never block
        // on in-flight GPU H2D DMA (completed copies advance `safe_` asynchronously via tier_poll()).
        if (!for_cpu && fence && any_unpinned_free_or_released_prior_epoch()) {
            fence(); complete(epoch_); ++stats_.fences;
            if (int b = take_free_or_released_safe(); b >= 0) {
                assign_block(b, layer, k, for_cpu);
                return b;
            }
        }
        int vic = pick_freq_victim_safe();
        if (vic < 0 && !for_cpu && any_unpinned()) {
            if (!fence) throw std::logic_error("host tier: a block needs a fence and none was given");
            fence(); complete(epoch_); ++stats_.fences;
            if (int b = take_free_or_released_safe(); b >= 0) {
                assign_block(b, layer, k, for_cpu);
                return b;
            }
            vic = pick_freq_victim_safe();
        }
        if (vic < 0) {
            if (for_cpu) ++stats_.bypassed;
            else ++stats_.refused;
            return -1;
        }
        const uint16_t cand_f = freq_[k];
        const uint16_t vic_f = freq_[size_t(blocks_[size_t(vic)].key)];
        if (cand_f < 2 || (vic_f >= 2 && cand_f < vic_f)) {
            ++stats_.bypassed;
            return -1;
        }
        evict_block(vic);
        assign_block(vic, layer, k, for_cpu);
        return vic;
    }
    // Non-blocking (zero GPU fence) admission for scan_bypass prefill lots:
    // - Takes a safe truly free block when `allow_free` is true (per-layer fair share during warmup).
    // - Takes a safe released VRAM-duplicate block when `allow_released` is true (zero unique eviction).
    // - When `allow_cold_evict && freq_mode_` and `freq_[k] >= 2`, replaces ONLY a same-layer block
    //   that is inactive in the current prefill window (`admit_mask[e] == 0`) and either cold (`vic_f <= 1`)
    //   or strictly colder (`vic_f < freq_[k]`). Never steals blocks from downstream layers or evicts
    //   active experts of later lots in the same prefill window.
    int try_take_prefill_admit(int layer, int expert, bool allow_free, bool allow_released,
                               bool allow_cold_evict, bool & evicted_live,
                               const std::vector<uint8_t> * admit_mask = nullptr) {
        evicted_live = false;
        const size_t k = key(layer, expert);
        if (where_[k] >= 0) throw std::logic_error("host tier: take of a held expert");
        if (allow_free) {
            if (int b = take_free_safe(); b >= 0) {
                if (freq_mode_ && freq_[k] == 0) note_freq(k, 1);
                assign_block(b, layer, k, /*for_cpu=*/false);
                return b;
            }
        }
        if (allow_released) {
            if (int b = take_released_safe(); b >= 0) {
                if (freq_mode_ && freq_[k] == 0) note_freq(k, 1);
                assign_block(b, layer, k, /*for_cpu=*/false);
                return b;
            }
        }
        if (!allow_cold_evict || !freq_mode_) return -1;
        const uint16_t cand_f = freq_[k];
        if (cand_f < 2) return -1;
        const int vic = pick_prefill_victim_safe(layer, admit_mask);
        if (vic < 0) return -1;
        const uint16_t vic_f = freq_[size_t(blocks_[size_t(vic)].key)];
        if (vic_f >= 2 && cand_f <= vic_f) return -1;
        evict_block(vic);
        assign_block(vic, layer, k, /*for_cpu=*/false);
        evicted_live = true;
        return vic;
    }
    // Frequency-gated, non-blocking block acquisition for VRAM -> HostTier demotion:
    // - When `!freq_mode_`, delegates to `take()` (full-RAM / copy-back behavior unchanged).
    // - When `freq_mode_`, raises `freq_[k]` to at least `hint_freq` (reflecting L1 VRAM warmth not
    //   observed by HostTier), always reclaims a safe free or released VRAM-duplicate block with zero
    //   live eviction, and otherwise evicts a safe victim ONLY if `cand_f >= 2 && cand_f >= vic_f`
    //   (never stalling on a CUDA fence or evicting a strictly hotter HostTier resident for a cold victim).
    int try_take_demote(int layer, int expert, const std::function<void()> & fence, uint16_t hint_freq = 0) {
        if (!freq_mode_) return take(layer, expert, fence);
        const size_t k = key(layer, expert);
        if (where_[k] >= 0) throw std::logic_error("host tier: take of a held expert");
        ensure_min_freq(layer, expert, hint_freq);
        if (int b = take_free_or_released_safe(); b >= 0) {
            assign_block(b, layer, k, /*for_cpu=*/false);
            return b;
        }
        const int vic = pick_freq_victim_safe();
        if (vic < 0) {
            ++stats_.bypassed;
            return -1;
        }
        const uint16_t cand_f = freq_[k];
        const uint16_t vic_f = freq_[size_t(blocks_[size_t(vic)].key)];
        if (cand_f < 2 || cand_f < vic_f) {
            ++stats_.bypassed;
            return -1;
        }
        evict_block(vic);
        assign_block(vic, layer, k, /*for_cpu=*/false);
        return vic;
    }
    void ensure_min_freq(int layer, int expert, uint16_t min_freq) {
        if (!freq_mode_ || !min_freq) return;
        const size_t k = key(layer, expert);
        const uint16_t clamped = std::min<uint16_t>(min_freq, kMaxFreq);
        if (clamped > freq_[k]) freq_[k] = clamped;
    }
    // the expert went to the GPU: its block is the first one taken once the copy that read it has completed (exclusive
    // under pressure), but it keeps the expert until then, so a bank eviction finds it here and copies nothing back
    // (inclusive while the RAM has room: .188 in 64 GB holds 24,569 of 24,576 experts, and every eviction was a D2H copy)
    void release(int layer, int expert) {
        const int b = where_[key(layer, expert)]; if (b < 0) return;
        auto & x = blocks_[size_t(b)];
        x.used = epoch_;
        if (!x.released) { x.released = true; ++released_count_; }
        unlink(b); push_lru(b); ++stats_.released;
    }
    // a block whose fill failed: free at once (nothing read it); strictly non-allocating for noexcept rollback
    void drop(int b) noexcept {
        if (b < 0 || size_t(b) >= blocks_.size()) return;
        auto & x = blocks_[size_t(b)];
        if (x.key < 0) return;
        if (x.released) { x.released = false; --released_count_; }
        if (x.pins > 0) {
            x.pins = 0;
            pinned_.erase(std::remove(pinned_.begin(), pinned_.end(), b), pinned_.end());
        }
        --layer_resident_[size_t(x.key / experts_)];
        unlink(b); where_[size_t(x.key)] = -1; x.key = -1; --resident_;
        free_push_front({b, 0});
    }
    // blocks whose memory is handed back (the elastic part of the tier, given to a long prompt's host buffers): their
    // experts dropped, never taken until restored. The caller has drained every copy (device sync) and holds no pins.
    void retire(const std::vector<int> & bs) {
        std::vector<char> gone(blocks_.size(), 0);
        for (int b : bs) {
            auto & x = blocks_.at(size_t(b)); if (x.off) continue;
            if (x.is_pinned()) throw std::logic_error("host tier: retire of a pinned block");
            if (x.key >= 0) {
                if (x.released) { x.released = false; --released_count_; }
                --layer_resident_[size_t(x.key / experts_)];
                unlink(b); where_[size_t(x.key)] = -1; x.key = -1; --resident_;
            }
            x.off = true; ++off_; gone[size_t(b)] = 1; ++stats_.retired;
        }
        free_remove_if([&](const Freed & f) { return gone[size_t(f.block)] != 0; });
    }
    // retired blocks back in use with fresh memory (no copy ever touched it): free at once
    void restore(const std::vector<int> & bs) {
        for (int b : bs) { auto & x = blocks_.at(size_t(b)); if (!x.off) continue; x.off = false; x.used = 0; --off_; free_push_front({b, 0}); }
    }
    // Non-allocating range restore for transactional chunk attachment (no heap allocations, never throws).
    void restore_range(int begin, int end) noexcept {
        for (int b = begin; b < end; ++b) {
            if (b < 0 || size_t(b) >= blocks_.size()) continue;
            auto & x = blocks_[size_t(b)];
            if (!x.off) continue;
            x.off = false;
            x.used = 0;
            --off_;
            free_push_front({b, 0});
        }
    }
    bool retired(int b) const { return blocks_.at(size_t(b)).off; }
    // epochs: mark() closes the current epoch (the caller records an event on its copy stream right after); complete(e):
    // every copy issued in epochs before e has finished
    uint64_t mark() { return epoch_++; }
    void complete(uint64_t through) { if (through > safe_) safe_ = through; }
    uint64_t epoch() const { return epoch_; }
    const Stats & stats() const { return stats_; }
    std::pair<int, int> key_of(int b) const {
        const int64_t k = blocks_.at(size_t(b)).key; return k < 0 ? std::make_pair(-1, -1) : std::make_pair(int(k / experts_), int(k % experts_));
    }

private:
    static constexpr int kVictimSample = 48;
    struct Block {
        int64_t key = -1;
        uint64_t used = 0;
        int pins = 0, ext_pins = 0, prev = -1, next = -1;
        bool linked = false, off = false, released = false;
        bool is_pinned() const { return pins > 0 || ext_pins > 0; }
    };
    struct Freed { int block; uint64_t at; };
    size_t key(int layer, int expert) const {
        if (layer < 0 || layer >= layers_ || expert < 0 || expert >= experts_) throw std::out_of_range("host tier: expert out of range");
        return size_t(layer) * size_t(experts_) + size_t(expert);
    }
    void note_freq(size_t k, uint16_t weight) {
        const uint32_t next = uint32_t(freq_[k]) + uint32_t(weight);
        freq_[k] = uint16_t(std::min<uint32_t>(kMaxFreq, next));
        freq_ops_ += uint64_t(weight);
        if (freq_ops_ >= age_period_) {
            freq_ops_ = 0;
            for (uint16_t & f : freq_) f = uint16_t(f >> 1);
        }
    }
    void assign_block(int b, int layer, size_t k, bool for_cpu = false) {
        auto & x = blocks_[size_t(b)];
        x.key = int64_t(k);
        where_[k] = b;
        ++resident_;
        ++layer_resident_[size_t(layer)];
        if (for_cpu) {
            x.used = 0;
            restore_mru(b);
        } else {
            touch(b);
        }
        pin(b);
    }
    void evict_block(int b) {
        auto & x = blocks_[size_t(b)];
        if (x.released) { x.released = false; --released_count_; }
        --layer_resident_[size_t(x.key / experts_)];
        unlink(b);
        where_[size_t(x.key)] = -1;
        x.key = -1;
        --resident_;
        ++stats_.evictions;
    }
    Freed & free_at(size_t i) noexcept { return free_buf_[(free_head_ + i) % free_buf_.size()]; }
    const Freed & free_at(size_t i) const noexcept { return free_buf_[(free_head_ + i) % free_buf_.size()]; }
    void free_push_front(Freed f) noexcept {
        const size_t cap = free_buf_.size();
        if (!cap || free_size_ >= cap) return;
        free_head_ = (free_head_ + cap - 1u) % cap;
        free_buf_[free_head_] = f;
        ++free_size_;
    }
    void free_erase_at(size_t pos) noexcept {
        const size_t cap = free_buf_.size();
        if (pos >= free_size_) return;
        if (pos == 0) {
            free_head_ = (free_head_ + 1u) % cap;
        } else {
            for (size_t i = pos; i + 1u < free_size_; ++i) free_at(i) = free_at(i + 1u);
        }
        --free_size_;
    }
    template <class Pred>
    void free_remove_if(Pred && pred) noexcept {
        size_t w = 0;
        for (size_t r = 0; r < free_size_; ++r) {
            const Freed f = free_at(r);
            if (!pred(f)) {
                if (w != r) free_at(w) = f;
                ++w;
            }
        }
        free_size_ = w;
    }
    bool safe(const Block & x) const { return x.used < safe_; }
    bool any_unpinned() const {
        for (size_t i = 0; i < free_size_; ++i)
            if (!blocks_[size_t(free_at(i).block)].is_pinned()) return true;
        for (int b = lru_; b >= 0; b = blocks_[size_t(b)].next) if (!blocks_[size_t(b)].is_pinned()) return true;
        return false;
    }
    bool any_unpinned_free_or_released_prior_epoch() const {
        for (size_t i = 0; i < free_size_; ++i) {
            const Freed f = free_at(i);
            if (!blocks_[size_t(f.block)].is_pinned() && f.at < epoch_) return true;
        }
        if (released_count_ > 0) {
            for (int b = lru_; b >= 0; b = blocks_[size_t(b)].next) {
                const auto & x = blocks_[size_t(b)];
                if (x.released && !x.is_pinned() && x.used < epoch_) return true;
            }
        }
        return false;
    }
    int take_free_safe() {
        for (size_t i = 0; i < free_size_; ++i) {
            const Freed f = free_at(i);
            if (f.at >= safe_) break;  // freed in release order: the safe ones lead
            if (!blocks_[size_t(f.block)].is_pinned()) {
                free_erase_at(i);
                ++stats_.taken_free;
                return f.block;
            }
        }
        return -1;
    }
    int take_released_safe() {
        if (released_count_ > 0) {
            for (int b = lru_; b >= 0; b = blocks_[size_t(b)].next) {
                auto & x = blocks_[size_t(b)];
                if (!x.released || x.is_pinned() || !safe(x)) continue;
                evict_block(b);
                return b;
            }
        }
        return -1;
    }
    int take_free_or_released_safe() {
        if (int b = take_free_safe(); b >= 0) return b;
        return take_released_safe();
    }
    int pick_prefill_victim_safe(int layer, const std::vector<uint8_t> * active_mask) const {
        int best = -1;
        uint16_t best_f = 65535u;
        int seen_layer = 0;
        for (int b = lru_; b >= 0 && seen_layer < kVictimSample; b = blocks_[size_t(b)].next) {
            const auto & x = blocks_[size_t(b)];
            if (x.is_pinned() || !safe(x)) continue;
            const int l = int(x.key / experts_);
            if (l != layer) continue;
            const int e = int(x.key % experts_);
            if (active_mask && size_t(e) < active_mask->size() && (*active_mask)[size_t(e)] != 0u) continue;
            ++seen_layer;
            const uint16_t f = freq_[size_t(x.key)];
            if (best < 0 || f < best_f) {
                best = b;
                best_f = f;
                if (best_f <= 1) break;
            }
        }
        return best;
    }
    int pick_freq_victim_safe() const {
        int active_layers = 0;
        for (int c : layer_resident_) active_layers += (c > 0);
        const int floor = active_layers > 1 ? std::max(1, active() / (2 * active_layers)) : 0;
        int best_any = -1;
        uint16_t best_any_f = 65535u;
        int best_above = -1;
        uint16_t best_above_f = 65535u;
        int seen = 0;
        for (int b = lru_; b >= 0 && seen < kVictimSample; b = blocks_[size_t(b)].next) {
            const auto & x = blocks_[size_t(b)];
            if (x.is_pinned() || !safe(x)) continue;
            ++seen;
            const uint16_t f = freq_[size_t(x.key)];
            if (best_any < 0 || f < best_any_f) {
                best_any = b;
                best_any_f = f;
            }
            const int l = int(x.key / experts_);
            if (layer_resident_[size_t(l)] > floor && (best_above < 0 || f < best_above_f)) {
                best_above = b;
                best_above_f = f;
            }
        }
        return best_above >= 0 ? best_above : best_any;
    }
    int take_safe() {
        if (freq_mode_) {
            if (int b = take_free_or_released_safe(); b >= 0) return b;
            const int vic = pick_freq_victim_safe();
            if (vic >= 0) { evict_block(vic); return vic; }
            return -1;
        }
        if (int b = take_free_safe(); b >= 0) return b;
        for (int b = lru_; b >= 0; b = blocks_[size_t(b)].next) {
            auto & x = blocks_[size_t(b)];
            if (x.is_pinned() || !safe(x)) continue;
            evict_block(b);
            return b;
        }
        return -1;
    }
    void unlink(int b) {
        auto & x = blocks_[size_t(b)]; if (!x.linked) return;
        if (x.prev >= 0) blocks_[size_t(x.prev)].next = x.next; else lru_ = x.next;
        if (x.next >= 0) blocks_[size_t(x.next)].prev = x.prev; else mru_ = x.prev;
        x.prev = x.next = -1; x.linked = false;
    }
    void push_lru(int b) {
        auto & x = blocks_[size_t(b)]; if (x.key < 0) return;
        x.next = lru_; x.prev = -1; x.linked = true;
        if (lru_ >= 0) blocks_[size_t(lru_)].prev = b; else mru_ = b;
        lru_ = b;
    }
    void push_mru(int b) {
        auto & x = blocks_[size_t(b)]; if (x.key < 0) return;
        x.prev = mru_; x.next = -1; x.linked = true;
        if (mru_ >= 0) blocks_[size_t(mru_)].next = b; else lru_ = b;
        mru_ = b;
    }
    int layers_, experts_;
    std::vector<int> where_;
    std::vector<int> layer_resident_;
    std::vector<Block> blocks_;
    std::vector<Freed> free_buf_;
    size_t free_head_ = 0, free_size_ = 0;
    std::vector<int> pinned_;
    int lru_ = -1, mru_ = -1, resident_ = 0, off_ = 0, released_count_ = 0;
    uint64_t epoch_ = 1, safe_ = 1;
    bool freq_mode_ = false;
    std::vector<uint16_t> freq_;
    uint64_t freq_ops_ = 0, age_period_ = 0;
    Stats stats_;
};

// The tier's memory and its drive reads. Layers whose experts have the same bank-layout size share one size class (an
// index and a slice of the memory, the slices in proportion to their layers' expert bytes): one block size for every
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
                   int experts_per_layer = 0, const std::vector<int> & layer_vram_slots = {})
        : layers_(layers), experts_(experts), load_(std::move(load)), readers_(std::max(1, readers)), class_of_(size_t(layers), -1),
          chunk_bytes_(chunk_bytes), chunk_mem_(size_t(std::max(0, chunks)), nullptr) {
        if (!load_ || int(layer_bytes.size()) != layers) throw std::invalid_argument("host tier: no loader or layer sizes");
#if defined(__linux__)
        CPU_ZERO(&init_affinity_);
        has_init_affinity_ = (pthread_getaffinity_np(pthread_self(), sizeof(init_affinity_), &init_affinity_) == 0);
#endif
        std::vector<size_t> sizes, counts;
        group_size_classes(layer_bytes, sizes, counts, &class_of_);
        const auto weights = class_weights(layer_bytes, counts, class_of_, experts_per_layer, layer_vram_slots);
        const auto base_blocks = host_tier_pack_class_blocks(bytes, sizes, weights);
        const auto chunk_blocks = host_tier_pack_class_blocks(chunk_bytes, sizes, weights);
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
    int layer_blocks_share(int layer) const {
        const auto & c = cls(layer);
        return c.layer_count > 0 ? (c.index.active() / c.layer_count) : 0;
    }
    int class_active_blocks(int layer) const { return cls(layer).index.active(); }
    int chunks() const { return int(chunk_mem_.size()); }
    size_t chunk_bytes() const { return chunk_bytes_; }
    bool attached(int chunk) const { return chunk_mem_.at(size_t(chunk)) != nullptr; }
    int attached_chunks() const { int n = 0; for (char * m : chunk_mem_) n += m != nullptr; return n; }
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
    // Non-allocating teardown helper for destructors after cudaDeviceSynchronize(): returns and clears chunk pointer.
    char * release_chunk_noexcept(int chunk) noexcept {
        if (chunk < 0 || size_t(chunk) >= chunk_mem_.size()) return nullptr;
        char * m = chunk_mem_[size_t(chunk)];
        chunk_mem_[size_t(chunk)] = nullptr;
        return m;
    }
    // Per-layer size-class block count inside a buffer of `bytes` (0 for layers with layer_bytes[l] == 0).
    static std::vector<int> class_blocks_for(const std::vector<size_t> & layer_bytes, size_t bytes,
                                             int experts_per_layer = 0,
                                             const std::vector<int> & layer_vram_slots = {}) {
        std::vector<size_t> sizes, counts;
        std::vector<int> cls_of;
        group_size_classes(layer_bytes, sizes, counts, &cls_of);
        const auto weights = class_weights(layer_bytes, counts, cls_of, experts_per_layer, layer_vram_slots);
        const auto packed = host_tier_pack_class_blocks(bytes, sizes, weights);
        std::vector<int> per_layer(layer_bytes.size(), 0);
        for (size_t l = 0; l < layer_bytes.size(); ++l)
            if (cls_of[l] >= 0) per_layer[l] = packed[size_t(cls_of[l])];
        return per_layer;
    }
    // how many blocks `bytes` gives these layer sizes (what the constructor will make)
    static int blocks_for(const std::vector<size_t> & layer_bytes, size_t bytes,
                          int experts_per_layer = 0, const std::vector<int> & layer_vram_slots = {}) {
        std::vector<size_t> sizes, counts;
        std::vector<int> cls_of;
        group_size_classes(layer_bytes, sizes, counts, &cls_of);
        const auto weights = class_weights(layer_bytes, counts, cls_of, experts_per_layer, layer_vram_slots);
        const auto packed = host_tier_pack_class_blocks(bytes, sizes, weights);
        int n = 0; for (int c : packed) n += c;
        return n;
    }
    size_t block_bytes(int layer) const { return cls(layer).bytes; }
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
    void set_part_loader(int parts, LoadPart fn) {
        if (parts <= 1 || !fn) { parts_ = 1; part_load_ = nullptr; return; }
        parts_ = parts;
        part_load_ = std::move(fn);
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
        std::lock_guard<std::mutex> hold(stat_lock_);
        stats_.loads += jobs.size();
        stats_.load_bytes += uint64_t(jobs.size()) * uint64_t(c.bytes);
        if (track_unique_reads_) {
            for (const auto & j : jobs) note_storage_read_locked(layer, j.first, c.bytes);
        }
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
                              CpuLaneFetch & out) {
        if (cpu_lane_fetch_owner_ != nullptr || read_into_owner_ != nullptr || out.async_active || !out.miss_pos.empty())
            throw std::logic_error("host tier: overlapping cpu lane fetch");
        out = CpuLaneFetch{};
        out.layer = layer;
        out.ids = ids;
        out.ptrs.assign(ids.size(), nullptr);
        if (ids.empty()) return;
        for (int id : ids)
            if (id < 0 || id >= experts_) throw std::out_of_range("host tier: expert out of range");
        auto & c = cls(layer);
        const size_t aligned_blk = (c.bytes + 4095u) & ~size_t(4095u);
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
            const int b = c.index.try_take_admit(layer, id, fence, /*for_cpu=*/true);
            const size_t m_idx = out.miss_pos.size();
            miss_map.push_back({id, m_idx});
            out.miss_pos.push_back(i);
            if (b >= 0) {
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
            for (size_t m = 0; m < n_miss; ++m) st->miss_ids[m] = out.ids[out.miss_pos[m]];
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
                    if (P > 1) part_load_(layer, id, int(t % P), dst);
                    else load_(layer, id, dst);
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
            ReadPool & p = *pool_;
            p.next.store(p.total_jobs, std::memory_order_relaxed);
            {
                std::unique_lock<std::mutex> lk(p.mu);
                p.cv_done.wait(lk, [&] { return p.active == 0; });
            }
            p.job = nullptr;
            p.on_all_done = nullptr;
            async_job_ = nullptr;
            out.async_active = false;
            release_pool();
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
            out.ptrs[out.miss_pos[m]] = out.miss_dsts[m];
            ready_u.push_back(out.miss_pos[m]);
            for (const auto & [idx, dm] : out.dup_miss) {
                if (dm == m) out.ptrs[idx] = out.miss_dsts[m];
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
            ReadPool & p = *pool_;
            // Help drain any remaining unclaimed I/O jobs before waiting on background readers.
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
            out.async_active = false;
            release_pool();
        } else {
            const size_t total_jobs = n_miss * P;
            failed.assign(total_jobs, 0u);
            for (size_t t = 0; t < total_jobs; ++t) {
                try {
                    const size_t m = t / P;
                    const int id = out.ids[out.miss_pos[m]];
                    char * dst = out.miss_dsts[m];
                    if (P > 1) part_load_(out.layer, id, int(t % P), dst);
                    else load_(out.layer, id, dst);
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
        auto miss_failed = [&](size_t m) noexcept -> bool {
            const size_t beg = m * P;
            const size_t end = std::min(failed.size(), beg + P);
            for (size_t t = beg; t < end; ++t) if (failed[t]) return true;
            return false;
        };
        uint64_t n_admit = 0, n_stream = 0;
        for (size_t m = 0; m < n_miss; ++m) {
            if (miss_failed(m)) {
                if (out.miss_blocks[m] >= 0) c.index.drop(out.miss_blocks[m]);
                continue;
            }
            out.ptrs[out.miss_pos[m]] = out.miss_dsts[m];
            if (out.miss_blocks[m] >= 0) ++n_admit;
            else ++n_stream;
        }
        for (const auto & [idx, m] : out.dup_miss) {
            if (!miss_failed(m)) out.ptrs[idx] = out.miss_dsts[m];
        }
        if (cpu_lane_fetch_owner_ == &out) cpu_lane_fetch_owner_ = nullptr;
        std::vector<size_t> done_pos = std::move(out.miss_pos);
        out.miss_pos.clear();
        out.miss_blocks.clear();
        out.miss_dsts.clear();
        out.dup_miss.clear();
        out.stream.reset();
        {
            std::lock_guard<std::mutex> hold(stat_lock_);
            stats_.loads += n_admit;
            stats_.load_bytes += n_admit * uint64_t(c.bytes);
            stats_.stream_reads += n_stream;
            stats_.stream_read_bytes += n_stream * uint64_t(c.bytes);
            stats_.load_ms += ms;
            if (track_unique_reads_) {
                for (size_t m = 0; m < n_miss; ++m) {
                    if (!miss_failed(m)) note_storage_read_locked(out.layer, out.ids[done_pos[m]], c.bytes);
                }
            }
        }
        if (error) std::rethrow_exception(error);
    }
    // Prepare a scan-bypass or hot-stream prefill lot in ONE parallel ReadPool batch:
    // - Existing HostTier hits are touched, pinned, and returned directly.
    // - Missing experts marked in `admit_mask` (1 = free/released only; 2 = free/released or cold vic_f<=1 eviction
    //   within `evict_budget`) are admitted without GPU fences, respecting per-layer fair share of free blocks.
    // - Without an `admit_mask`, `allow_free_without_mask` fills free blocks up to the layer's fair share.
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
        const bool masked = admit_mask != nullptr && !admit_mask->empty();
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
            const bool under_share = (c.layer_count <= 1) || (c.index.layer_resident(layer) < share);
            int admitted_b = -1;
            if (masked) {
                if (mval == 1u || mval == 2u) {
                    bool evicted_live = false;
                    const bool allow_cold_ev = (mval == 2u) && (evict_budget > 0);
                    admitted_b = c.index.try_take_prefill_admit(
                        layer, id, /*allow_free=*/under_share, /*allow_released=*/true,
                        allow_cold_ev, evicted_live, admit_mask);
                    if (admitted_b >= 0 && evicted_live && evict_budget > 0) --evict_budget;
                }
            } else if (allow_free_without_mask && under_share) {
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
        if (n_staged > 0) {
            char * stg = ensure_staging(n_staged);
            size_t si = 0;
            for (auto & j : jobs) {
                if (j.block < 0) j.dst = stg + (si++) * c.bytes;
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
            stats_.load_bytes += uint64_t(n_admit) * uint64_t(c.bytes);
            stats_.stream_reads += n_staged;
            stats_.stream_read_bytes += uint64_t(n_staged) * uint64_t(c.bytes);
            if (track_unique_reads_) {
                for (const auto & j : jobs) note_storage_read_locked(layer, j.id, c.bytes);
            }
        } else {
            guard.armed = false;
        }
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
                         bool admit_free, ReadIntoJob & out) {
        if (read_into_owner_ != nullptr || cpu_lane_fetch_owner_ != nullptr || out.active || out.async_active)
            throw std::logic_error("host tier: overlapping async read_into");
        out = ReadIntoJob{};
        out.layer = layer;
        out.ids = ids;
        out.ptrs.assign(ids.size(), nullptr);
        if (ids.empty()) return;
        auto & c = cls(layer);
        const size_t stride = stage_stride ? stage_stride : c.bytes;
        if (stride < c.bytes) throw std::invalid_argument("host tier: read_into stage_stride smaller than block");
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
        // Pass 2: deduplicate misses and reserve unpublished free/released blocks (committed only on finish_read_into).
        const int share = c.layer_count > 0 ? (c.index.active() / c.layer_count) : 0;
        int n_reserved = 0;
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
            if (admit_free && (c.layer_count <= 1 || c.index.layer_resident(layer) + n_reserved < share)) {
                admitted_b = c.index.reserve_prefill_admit(/*allow_free=*/true, /*allow_released=*/true);
                if (admitted_b >= 0) ++n_reserved;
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
            };
            auto pay = std::make_shared<Payload>();
            pay->ids.resize(n_miss);
            for (size_t m = 0; m < n_miss; ++m) pay->ids[m] = out.ids[out.miss_pos[m]];
            pay->dsts = out.miss_dsts;
            auto done_ns = std::make_shared<std::atomic<int64_t>>(0);
            p.failed.assign(total_jobs, 0u);
            std::function<void(size_t)> job = [this, layer, P, pay](size_t t) {
                const size_t m = t / P;
                if (P > 1) part_load_(layer, pay->ids[m], int(t % P), pay->dsts[m]);
                else load_(layer, pay->ids[m], pay->dsts[m]);
            };
            std::function<void()> on_done = [done_ns]() {
                done_ns->store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
            };
            out.done_ns = std::move(done_ns);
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
            out.async_active = true;
            pool_guard.armed = false;
        }
        read_into_owner_ = &out;
        guard.armed = false;
    }
    void abort_read_into(ReadIntoJob & out) noexcept {
        if (!out.active || read_into_owner_ != &out) return;
        if (out.async_active && pool_) {
            ReadPool & p = *pool_;
            p.next.store(p.total_jobs, std::memory_order_relaxed);
            {
                std::unique_lock<std::mutex> lk(p.mu);
                p.cv_done.wait(lk, [&] { return p.active == 0; });
            }
            p.job = nullptr;
            p.on_all_done = nullptr;
            async_job_ = nullptr;
            out.async_active = false;
            release_pool();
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
        out.ext_blocks.clear();
        out.miss_pos.clear();
        out.miss_blocks.clear();
        out.miss_dsts.clear();
        out.dup_miss.clear();
        out.done_ns.reset();
    }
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
            ReadPool & p = *pool_;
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
            out.async_active = false;
            release_pool();
        } else {
            const size_t total_jobs = n_miss * P;
            failed.assign(total_jobs, 0u);
            for (size_t t = 0; t < total_jobs; ++t) {
                try {
                    const size_t m = t / P;
                    const int id = out.ids[out.miss_pos[m]];
                    char * dst = out.miss_dsts[m];
                    if (P > 1) part_load_(out.layer, id, int(t % P), dst);
                    else load_(out.layer, id, dst);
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
        auto miss_failed = [&](size_t m) noexcept -> bool {
            const size_t beg = m * P;
            const size_t end = std::min(failed.size(), beg + P);
            for (size_t t = beg; t < end; ++t) if (failed[t]) return true;
            return false;
        };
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
                ++n_stream;
            }
        }
        for (const auto & [idx, m] : out.dup_miss) {
            if (!miss_failed(m)) out.ptrs[idx] = out.miss_dsts[m];
        }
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
        {
            std::lock_guard<std::mutex> hold(stat_lock_);
            stats_.loads += n_admit;
            stats_.load_bytes += n_admit * uint64_t(c.bytes);
            stats_.stream_reads += n_stream;
            stats_.stream_read_bytes += n_stream * uint64_t(c.bytes);
            stats_.load_ms += ms;
            if (track_unique_reads_) {
                try {
                    for (size_t m = 0; m < n_miss; ++m) {
                        if (!miss_failed(m)) note_storage_read_locked(out.layer, out.ids[done_pos[m]], c.bytes);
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
        const size_t blk_b = cls(layer).bytes;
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
            stats_.demote_bytes += uint64_t(c.bytes);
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
    // blocks of layer's size class that are free or released (VRAM duplicates; taking one evicts no useful resident)
    int free_or_released(int layer) const {
        const auto & c = cls(layer);
        return (c.index.active() - c.index.resident()) + c.index.releasable();
    }
    int resident() const { int n = 0; for (const auto & c : classes_) n += c->index.resident(); return n; }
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
                                   std::vector<int> * class_of = nullptr) {
        sizes.clear();
        counts.clear();
        if (class_of) class_of->assign(layer_bytes.size(), -1);
        for (size_t l = 0; l < layer_bytes.size(); ++l) {
            const size_t b = layer_bytes[l];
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
    void start_pool_locked() {
        if (pool_ || readers_ <= 1) return;
        auto p = std::make_unique<ReadPool>();
        const int n_bg = readers_ - 1;
        p->workers.reserve(size_t(n_bg));
#if defined(__linux__)
        const bool restore_aff = has_init_affinity_;
        const cpu_set_t init_aff = init_affinity_;
#endif
        for (int w = 0; w < n_bg; ++w) {
#if defined(__linux__)
            p->workers.emplace_back([rp = p.get(), restore_aff, init_aff] {
                if (restore_aff) (void) pthread_setaffinity_np(pthread_self(), sizeof(init_aff), &init_aff);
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
    int parts_ = 1;
    int readers_;
    bool freq_mode_ = false;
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
#if defined(__linux__)
    bool has_init_affinity_ = false;
    cpu_set_t init_affinity_{};
#endif
};

// The tier's elastic chunks follow the RAM left available (decode_rules.hpp host_tier_keep): chunks are detached (their
// memory freed) until `need` bytes are available, then detached chunks attached again while one more still leaves `need`.
// The caller has drained every copy (device sync) and holds no tier pins. Returns the chunks attached.
template <class Available, class Alloc, class Free>
inline int fit_tier_chunks(HostExpertTier & tier, uint64_t need, Available available, Alloc alloc, Free release) {
    for (int k = tier.chunks() - 1; k >= 0 && available() < need; --k)
        if (tier.attached(k)) release(tier.detach(k));
    for (int k = 0; k < tier.chunks(); ++k) {
        if (tier.attached(k)) continue;
        if (available() < need + tier.chunk_bytes()) break;
        char * m = alloc(tier.chunk_bytes()); if (!m) break;
        tier.attach(k, m);
    }
    return tier.attached_chunks();
}

// Fill the tier's free blocks at start (a cold tier made the first requests read every expert from the drive: .188 in a
// 64 GB scope ran its first short prompts at 24-60 tok/s and the same prompts warm at 67-80). Layers take turns, `step`
// experts each, so every layer gets its share of its size class; nothing is evicted. owned[l]: the tier holds layer l.
// Returns the experts read.
inline int warm_tier(HostExpertTier & tier, const std::vector<char> & owned, int experts, int step = 64) {
    int read = 0;
    for (int start = 0; start < experts; start += step) {
        bool any = false;
        for (int l = 0; l < int(owned.size()); ++l) {
            if (!owned[size_t(l)]) continue;
            const int n = std::min({step, experts - start, tier.room(l)});
            if (n <= 0) continue;
            std::vector<int> ids; for (int i = 0; i < n; ++i) ids.push_back(start + i);
            tier.ensure(l, ids, [] {}); tier.unpin_all(); read += n; any = true;
        }
        if (!any) break;
    }
    return read;
}

}  // namespace tqllm
