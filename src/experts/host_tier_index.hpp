#pragma once
// Pure bookkeeping index for HostExpertTier (no CUDA, no threads; tested directly by tests/host_expert_tier.cpp).
// A block is reused only once every copy that read or wrote it has completed: callers open an epoch (mark()) at
// the start of every batch of copies and advance safe_ via complete() once the copy stream event passes.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tqllm {

class HostTierIndex {
public:
    struct Stats {
        uint64_t hits = 0, misses = 0, taken_free = 0, evictions = 0, live_evictions = 0,
                 fences = 0, released = 0, refused = 0, retired = 0;
        uint64_t bypassed = 0;
    };
    static constexpr uint16_t kMaxFreq = 15;
    HostTierIndex(int layers, int experts, int blocks, int class_layers = 0)
        : layers_(layers), class_layers_(class_layers > 0 && class_layers < layers ? class_layers : layers),
          experts_(experts), where_(size_t(layers) * size_t(experts), -1),
          layer_resident_(size_t(layers), 0), layer_released_(size_t(layers), 0),
          layer_seen_(size_t(layers), 0u), unseen_layers_(class_layers_),
          blocks_(size_t(blocks)), free_buf_(size_t(blocks)) {
        if (layers < 1 || experts < 1 || blocks < 0) throw std::invalid_argument("host tier: invalid shape");
        age_period_ = std::max<uint64_t>(1024, uint64_t(class_layers_) * uint64_t(experts_) * 2u);
        pinned_.reserve(size_t(blocks));
        for (int b = 0; b < blocks; ++b) free_buf_[size_t(b)] = {b, 0};
        free_size_ = size_t(blocks);
    }
    void mark_layer_seen(int layer) {
        if (active() <= 0) return;
        if (layer >= 0 && layer < layers_ && !layer_seen_[size_t(layer)]) {
            layer_seen_[size_t(layer)] = 1u;
            if (unseen_layers_ > 0) --unseen_layers_;
        }
    }
    int unseen_other_layers(int layer) const {
        const int self_unseen = (layer >= 0 && layer < layers_ && !layer_seen_[size_t(layer)]) ? 1 : 0;
        return unseen_layers_ > self_unseen ? (unseen_layers_ - self_unseen) : 0;
    }
    void set_frequency_admission(bool on) {
        freq_mode_ = on;
        if (on && freq_.empty()) freq_.assign(size_t(layers_) * size_t(experts_), 0);
        if (!on) drain_window_to_main();
    }
    bool frequency_admission() const noexcept { return freq_mode_; }
    bool in_window(int b) const noexcept { return b >= 0 && size_t(b) < blocks_.size() && blocks_[size_t(b)].in_win; }
    int window_size() const noexcept { return win_size_; }
    int window_capacity() const noexcept {
        return (freq_mode_ && active() >= kWinMinActive) ? (active() / kWinDivisor) : 0;
    }
    void credit(int layer, int expert, uint16_t weight = 1) {
        if (!freq_mode_ || !weight) return;
        note_freq(key(layer, expert), weight);
    }
    uint16_t frequency(int layer, int expert) const {
        if (!freq_mode_ || freq_.empty()) return 0;
        return freq_[key(layer, expert)];
    }
    int layer_resident(int layer) const { return layer_resident_.at(size_t(layer)); }
    int layer_released(int layer) const { return layer_released_.at(size_t(layer)); }
    int layer_live_resident(int layer) const {
        const size_t l = size_t(layer);
        return layer_resident_.at(l) - layer_released_.at(l);
    }
    int blocks() const noexcept { return int(blocks_.size()); }
    int active() const noexcept { return int(blocks_.size()) - off_; }
    int resident() const noexcept { return resident_; }
    int releasable() const noexcept { return released_count_; }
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
        blocks_.at(size_t(b)).used = epoch_;
        restore_mru(b);
    }
    // A released block whose GPU copy was evicted returns to MRU without bumping its copy epoch.
    void restore_mru(int b) {
        auto & x = blocks_.at(size_t(b));
        if (x.key < 0) return;
        clear_released(x);
        const bool keep_win = x.in_win;
        unlink(b);
        push_mru(b, keep_win);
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
    // Reserve a safe free or released block with ext_pins = 1 WITHOUT publishing where_[k] = b yet,
    // so concurrent readers/caches never observe half-filled async ReadPool buffers before commit.
    int reserve_prefill_admit(bool allow_free, bool allow_released) {
        int b = -1;
        if (allow_free) b = take_free_safe();
        if (b < 0 && allow_released) b = take_released_safe();
        if (b >= 0) ++blocks_[size_t(b)].ext_pins;
        return b;
    }
    // Extended unpublished reservation that also supports bounded same-layer cold-resident eviction
    // under frequency admission (never evicts active/protected experts in `active_mask`, never steals
    // blocks from other layers when `allow_released == false`, and keeps x.key == -1 until commit_reserved_admit()).
    int reserve_prefill_admit(int layer, int expert, bool allow_free, bool allow_released,
                              bool allow_cold_evict, bool & evicted_live,
                              const std::vector<uint8_t> * active_mask = nullptr) {
        evicted_live = false;
        const size_t k = key(layer, expert);
        if (where_[k] >= 0) return -1;
        int b = -1;
        if (allow_free) b = take_free_safe();
        if (b < 0 && allow_released) b = take_released_safe();
        if (b < 0 && allow_cold_evict && freq_mode_) {
            b = take_cold_prefill_victim_safe(layer, k, active_mask);
            if (b >= 0) evicted_live = true;
        }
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
        int b = freq_mode_ ? take_free_or_released_safe() : take_safe();
        if (b < 0 && freq_mode_ && fence && any_unpinned_free_or_released_prior_epoch()) {
            fence(); complete(epoch_); ++stats_.fences;
            b = take_free_or_released_safe();
        }
        if (b < 0 && freq_mode_) b = take_safe();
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
    // W-TinyLFU frequency-gated admission for decode/verify cold misses:
    // - Always admits into a safe free block (into Main) or a safe released VRAM-duplicate block
    //   (refilling the window when `win_size_ < wcap`, otherwise Main).
    // - When `allow_window` and the cache has >= kWinMinActive blocks, absorbs newly arriving misses into
    //   a 10% LRU admission window so same-turn bursts hit in RAM on their 2nd use instead of re-reading
    //   storage; when full, the oldest safe window block duels the coldest Main LRU-tail victim (promoting
    //   into Main only when `wf >= mf && (wf >= 2 || mf == 0)`), keeping 1-shot scans out of Main.
    // - When the window is inactive (`active() < kWinMinActive` or `allow_window == false`), or when every
    //   window block is pinned / in the open epoch while full, falls back to direct TinyLFU against Main.
    int try_take_admit(int layer, int expert, const std::function<void()> & fence,
                       bool for_cpu = false, bool allow_window = true) {
        if (!freq_mode_) {
            const int b = take(layer, expert, fence);
            if (b >= 0 && for_cpu) blocks_[size_t(b)].used = 0;
            return b;
        }
        const size_t k = key(layer, expert);
        if (where_[k] >= 0) throw std::logic_error("host tier: take of a held expert");
        const int wcap = allow_window ? window_capacity() : 0;
        auto take_free_or_rel = [&]() -> int {
            if (int b = take_free_safe(); b >= 0) {
                assign_block(b, layer, k, for_cpu, /*to_win=*/false);
                return b;
            }
            if (int b = take_released_safe(); b >= 0) {
                assign_block(b, layer, k, for_cpu, /*to_win=*/wcap > 0 && win_size_ < wcap);
                return b;
            }
            return -1;
        };
        if (int b = take_free_or_rel(); b >= 0) return b;
        // Reclaim an earlier-epoch free or released (VRAM-duplicate) block via fence before evicting a live warm resident,
        // except on the CPU lane (`for_cpu == true`): CPU misses have a zero-stall scratch fallback and must never block
        // on in-flight GPU H2D DMA (completed copies advance `safe_` asynchronously via tier_poll()).
        if (!for_cpu && fence && any_unpinned_free_or_released_prior_epoch()) {
            fence(); complete(epoch_); ++stats_.fences;
            if (int b = take_free_or_rel(); b >= 0) return b;
        }
        auto run_fence = [&]() {
            if (!fence) throw std::logic_error("host tier: a block needs a fence and none was given");
            fence(); complete(epoch_); ++stats_.fences;
        };
        if (wcap > 0) {
            auto try_window = [&]() -> int {
                int dst = -1;
                if (win_size_ < wcap) {
                    dst = pick_freq_victim_safe();
                } else {
                    const int wb = pick_win_victim_safe();
                    if (wb < 0) return -1;
                    const int mv = pick_freq_victim_safe();
                    const uint16_t wf = freq_[size_t(blocks_[size_t(wb)].key)];
                    if (mv >= 0) {
                        const uint16_t mf = freq_[size_t(blocks_[size_t(mv)].key)];
                        if (wf >= mf && (wf >= 2 || mf == 0)) {
                            // Promote winning window resident into Main without copying bytes (keep used epoch intact).
                            unlink(wb);
                            push_mru(wb);
                            dst = mv;
                        }
                    }
                    if (dst < 0) dst = wb;
                }
                if (dst < 0) return -1;
                evict_block(dst);
                assign_block(dst, layer, k, for_cpu, /*to_win=*/true);
                return dst;
            };
            if (int b = try_window(); b >= 0) return b;
            const int need_list = (win_size_ < wcap) ? lru_ : win_lru_;
            if (!for_cpu && any_unpinned_list_prior(need_list)) {
                run_fence();
                if (int b = take_free_or_rel(); b >= 0) return b;
                if (int b = try_window(); b >= 0) return b;
            }
            if (win_size_ < wcap) {
                if (for_cpu) ++stats_.bypassed;
                else ++stats_.refused;
                return -1;
            }
            // Window is full with every window block pinned or in the open epoch: fall through to direct Main TinyLFU.
        }
        int vic = pick_freq_victim_safe();
        if (vic < 0 && !for_cpu && any_unpinned_list_prior(lru_)) {
            run_fence();
            if (int b = take_free_or_rel(); b >= 0) return b;
            vic = pick_freq_victim_safe();
        }
        if (vic < 0) {
            if (for_cpu) ++stats_.bypassed;
            else ++stats_.refused;
            return -1;
        }
        const uint16_t cand_f = freq_[k];
        const uint16_t vic_f = freq_[size_t(blocks_[size_t(vic)].key)];
        // Bypass 1-shot cold misses against any live resident (vic_f >= 1), but let freshly accessed
        // misses (cand_f >= 1) reclaim completely decayed corpses (vic_f == 0).
        if (!main_admits(cand_f, vic_f)) {
            ++stats_.bypassed;
            return -1;
        }
        evict_block(vic);
        assign_block(vic, layer, k, for_cpu, /*to_win=*/false);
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
        const int vic = take_cold_prefill_victim_safe(layer, k, admit_mask);
        if (vic < 0) return -1;
        assign_block(vic, layer, k, /*for_cpu=*/false);
        evicted_live = true;
        return vic;
    }
    // Frequency-gated, non-blocking block acquisition for VRAM -> HostTier demotion:
    // - When `!freq_mode_`, delegates to `take()` (full-RAM / copy-back behavior unchanged).
    // - When `freq_mode_`, raises `freq_[k]` to at least `hint_freq` (reflecting L1 VRAM warmth not
    //   observed by HostTier), always reclaims a safe free or released VRAM-duplicate block with zero
    //   live eviction, and otherwise evicts a safe victim ONLY when `main_admits(cand_f, vic_f)` holds
    //   (`cand_f >= 2 && cand_f >= vic_f`, or `cand_f >= 1 && vic_f == 0` to reclaim decayed corpses).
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
        if (!main_admits(cand_f, vic_f)) {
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
        if (!x.released) {
            x.released = true;
            ++released_count_;
            ++layer_released_[size_t(layer)];
        }
        unlink(b); push_lru(b); ++stats_.released;
    }
    // a block whose fill failed: free at once (nothing read it); strictly non-allocating for noexcept rollback
    void drop(int b) noexcept {
        if (b < 0 || size_t(b) >= blocks_.size()) return;
        auto & x = blocks_[size_t(b)];
        if (x.key < 0) return;
        clear_released(x);
        if (x.pins > 0) {
            x.pins = 0;
            pinned_.erase(std::remove(pinned_.begin(), pinned_.end(), b), pinned_.end());
        }
        --layer_resident_[size_t(x.key / experts_)];
        unlink(b); where_[size_t(x.key)] = -1; x.key = -1; --resident_;
        free_push_front({b, 0});
    }
    // pinned, or touched in the open epoch: a copy of it may still wait on the host, where a device sync does not see it
    bool in_use(int b) const { const auto & x = blocks_.at(size_t(b)); return !x.off && (x.is_pinned() || x.used >= epoch_); }
    // blocks whose memory is handed back (the elastic part of the tier, given to a long prompt's host buffers): their
    // experts dropped, never taken until restored. The caller has drained every copy (device sync) and holds no pins.
    void retire(const std::vector<int> & bs) {
        std::vector<char> gone(blocks_.size(), 0);
        for (int b : bs) {
            auto & x = blocks_.at(size_t(b)); if (x.off) continue;
            if (x.is_pinned()) throw std::logic_error("host tier: retire of a pinned block");
            if (x.key >= 0) {
                clear_released(x);
                --layer_resident_[size_t(x.key / experts_)];
                unlink(b); where_[size_t(x.key)] = -1; x.key = -1; --resident_;
            }
            x.off = true; ++off_; gone[size_t(b)] = 1; ++stats_.retired;
        }
        free_remove_if([&](const Freed & f) { return gone[size_t(f.block)] != 0; });
        drain_window_to_main();
        if (active() == 0) {
            std::fill(layer_seen_.begin(), layer_seen_.end(), uint8_t(0));
            unseen_layers_ = class_layers_;
        }
    }
    // retired blocks back in use with fresh memory (no copy ever touched it): free at once
    void restore(const std::vector<int> & bs) {
        for (int b : bs) { auto & x = blocks_.at(size_t(b)); if (!x.off) continue; x.off = false; x.used = 0; --off_; free_push_front({b, 0}); }
    }
    // Non-allocating range restore for transactional chunk attachment (no heap allocations, never throws). The first block is
    // taken first: experts read one after the other then lie one after the other (HostExpertTier::held_run).
    void restore_range(int begin, int end) noexcept {
        for (int b = end - 1; b >= begin; --b) {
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
    bool block_non_free(int b) const noexcept { return b >= 0 && size_t(b) < blocks_.size() && blocks_[size_t(b)].non_free; }
    // epochs: mark() closes the current epoch (the caller records an event on its copy stream right after); complete(e):
    // every copy issued in epochs before e has finished
    uint64_t mark() { return epoch_++; }
    void complete(uint64_t through) { if (through > safe_) safe_ = through; }
    uint64_t epoch() const { return epoch_; }
    int safe_free_blocks() const noexcept {
        int n = 0;
        for (size_t i = 0; i < free_size_; ++i) {
            const Freed f = free_at(i);
            if (f.at >= safe_) break;
            if (!blocks_[size_t(f.block)].is_pinned()) ++n;
        }
        return n;
    }
    const Stats & stats() const { return stats_; }
    std::pair<int, int> key_of(int b) const {
        const int64_t k = blocks_.at(size_t(b)).key; return k < 0 ? std::make_pair(-1, -1) : std::make_pair(int(k / experts_), int(k % experts_));
    }

private:
    static constexpr int kVictimSample = 48;
    static constexpr int kMaxVictimSample = 1024;
    static constexpr int kWinMinActive = 20;
    static constexpr int kWinDivisor = 10;
    static bool main_admits(uint16_t cand_f, uint16_t vic_f) noexcept {
        return cand_f >= 2 ? (cand_f >= vic_f) : (cand_f >= 1 && vic_f == 0);
    }
    struct Block {
        int64_t key = -1;
        uint64_t used = 0;
        int pins = 0, ext_pins = 0, prev = -1, next = -1;
        bool linked = false, off = false, released = false, in_win = false, non_free = false;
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
    void assign_block(int b, int layer, size_t k, bool for_cpu = false, bool to_win = false) {
        auto & x = blocks_[size_t(b)];
        clear_released(x);
        x.key = int64_t(k);
        where_[k] = b;
        ++resident_;
        ++layer_resident_[size_t(layer)];
        unlink(b);
        x.used = for_cpu ? 0 : epoch_;
        push_mru(b, to_win);
        pin(b);
    }
    void clear_released(Block & x) noexcept {
        if (!x.released) return;
        x.released = false;
        --released_count_;
        if (x.key >= 0) --layer_released_[size_t(x.key / experts_)];
    }
    void evict_block(int b) {
        auto & x = blocks_[size_t(b)];
        const bool was_released = x.released;
        clear_released(x);
        --layer_resident_[size_t(x.key / experts_)];
        unlink(b);
        where_[size_t(x.key)] = -1;
        x.key = -1;
        x.non_free = true;
        --resident_;
        ++stats_.evictions;
        if (!was_released) ++stats_.live_evictions;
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
    bool any_unpinned_list_prior(int head) const noexcept {
        for (int b = head; b >= 0; b = blocks_[size_t(b)].next) {
            const auto & x = blocks_[size_t(b)];
            if (!x.is_pinned() && x.used < epoch_) return true;
        }
        return false;
    }
    bool any_unpinned() const {
        for (size_t i = 0; i < free_size_; ++i)
            if (!blocks_[size_t(free_at(i).block)].is_pinned()) return true;
        for (int b = lru_; b >= 0; b = blocks_[size_t(b)].next) if (!blocks_[size_t(b)].is_pinned()) return true;
        for (int b = win_lru_; b >= 0; b = blocks_[size_t(b)].next) if (!blocks_[size_t(b)].is_pinned()) return true;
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
                blocks_[size_t(f.block)].non_free = false;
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
    int take_cold_prefill_victim_safe(int layer, size_t k, const std::vector<uint8_t> * active_mask) {
        const uint16_t cand_f = freq_[k];
        if (cand_f < 2) return -1;
        const int vic = pick_prefill_victim_safe(layer, active_mask);
        if (vic < 0) return -1;
        const uint16_t vic_f = freq_[size_t(blocks_[size_t(vic)].key)];
        if (vic_f >= 2 && cand_f <= vic_f) return -1;
        evict_block(vic);
        return vic;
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
    int pick_win_victim_safe() const {
        for (int b = win_lru_; b >= 0; b = blocks_[size_t(b)].next) {
            const auto & x = blocks_[size_t(b)];
            if (!x.is_pinned() && safe(x)) return b;
        }
        return -1;
    }
    int pick_freq_victim_safe() const {
        int active_layers = 0;
        for (int c : layer_resident_) active_layers += (c > 0);
        const int floor = active_layers > 1 ? std::max(1, active() / (2 * active_layers)) : 0;
        // Scale Main LRU-tail scan to active()/4 (clamped to [48, 1024]) so large partial-RAM tiers find cold
        // residents behind freshly aged-in blocks; early-exit once an above-floor freq==0 victim is found.
        const int sample_limit = std::clamp(active() / 4, kVictimSample, kMaxVictimSample);
        int best_any = -1;
        uint16_t best_any_f = 65535u;
        int best_above = -1;
        uint16_t best_above_f = 65535u;
        int seen = 0;
        for (int b = lru_; b >= 0 && seen < sample_limit; b = blocks_[size_t(b)].next) {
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
                if (best_above_f == 0) break;
            }
        }
        return best_above >= 0 ? best_above : best_any;
    }
    int take_safe() {
        if (freq_mode_) {
            if (int b = take_free_or_released_safe(); b >= 0) return b;
            int vic = pick_freq_victim_safe();
            if (vic < 0) vic = pick_win_victim_safe();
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
        int & head = x.in_win ? win_lru_ : lru_;
        int & tail = x.in_win ? win_mru_ : mru_;
        if (x.prev >= 0) blocks_[size_t(x.prev)].next = x.next; else head = x.next;
        if (x.next >= 0) blocks_[size_t(x.next)].prev = x.prev; else tail = x.prev;
        if (x.in_win) { --win_size_; x.in_win = false; }
        x.prev = x.next = -1; x.linked = false;
    }
    void push_lru(int b) {
        auto & x = blocks_[size_t(b)]; if (x.key < 0) return;
        x.in_win = false; x.next = lru_; x.prev = -1; x.linked = true;
        if (lru_ >= 0) blocks_[size_t(lru_)].prev = b; else mru_ = b;
        lru_ = b;
    }
    void push_mru(int b, bool to_win = false) {
        auto & x = blocks_[size_t(b)]; if (x.key < 0) return;
        int & head = to_win ? win_lru_ : lru_;
        int & tail = to_win ? win_mru_ : mru_;
        x.in_win = to_win; x.prev = tail; x.next = -1; x.linked = true;
        if (tail >= 0) blocks_[size_t(tail)].next = b; else head = b;
        tail = b;
        if (to_win) ++win_size_;
    }
    void drain_window_to_main() {
        const int max_win = window_capacity();
        while (win_size_ > max_win && win_lru_ >= 0) {
            const int b = win_lru_;
            unlink(b);
            if (freq_mode_) push_lru(b);
            else push_mru(b);
        }
    }
    int layers_, class_layers_, experts_;
    std::vector<int> where_;
    std::vector<int> layer_resident_;
    std::vector<int> layer_released_;
    std::vector<uint8_t> layer_seen_;
    int unseen_layers_ = 0;
    std::vector<Block> blocks_;
    std::vector<Freed> free_buf_;
    size_t free_head_ = 0, free_size_ = 0;
    std::vector<int> pinned_;
    int lru_ = -1, mru_ = -1, win_lru_ = -1, win_mru_ = -1, win_size_ = 0;
    int resident_ = 0, off_ = 0, released_count_ = 0;
    uint64_t epoch_ = 1, safe_ = 1;
    bool freq_mode_ = false;
    std::vector<uint16_t> freq_;
    uint64_t freq_ops_ = 0, age_period_ = 0;
    Stats stats_;
};

}  // namespace tqllm
