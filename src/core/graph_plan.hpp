#pragma once
// Pure C++20 CUDA-graph lifecycle state machine (no CUDA headers; tested in CI under ctest -L cpu).
// Separates warmup, transactional capture commitment, LRU eviction, failure policy, and epoch invalidation
// from the CUDA stream/exec mechanics in graph_runner.hpp.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace tqllm {

enum class GraphAction : uint8_t {
    Eager = 0,
    Warmup = 1,
    Capture = 2,
    Replay = 3,
};

struct GraphStats {
    uint64_t captures = 0;
    uint64_t replays = 0;
    uint64_t warmups = 0;
    uint64_t evictions = 0;
    uint64_t invalidations = 0;
    uint64_t failures = 0;
};

struct GraphCachePolicy {
    size_t max_slots = 16;            // 0 = unbounded (for small fixed key spaces)
    int warmup_hits = 0;              // eager warmup runs required per key before capture
    bool retry_clear_on_oom = false;  // clear cached slots and retry capture once on OOM
    bool disable_on_failure = false;  // disable all graphs on failure (vs per-key failure list)
    size_t min_free_bytes = 0;        // skip capture (stay eager, not failed) when free VRAM <= min_free_bytes
};

struct GraphDecision {
    GraphAction action = GraphAction::Eager;
    int slot = -1;            // live slot to replay (Replay), or target slot for commit_capture (Capture)
    bool invalidated = false; // epoch changed: caller must drain and destroy all cached execs
    bool evicted = false;     // slot held a live graph that was evicted: caller must drain and destroy exec[slot]
};

// Multi-slot LRU cache plan for FullStep strategies (requires only operator== on Key and Epoch).
// Transactional contract: pick() NEVER marks a target slot live; callers mark it live via commit_capture() only after
// capture and instantiation succeed, or report a failed capture via record_failure().
template <class Key, class Epoch = uint64_t>
class GraphCachePlan {
  public:
    GraphCachePlan() = default;
    explicit GraphCachePlan(GraphCachePolicy policy) : policy_(policy) {}

    void set_policy(GraphCachePolicy policy) noexcept { policy_ = policy; }
    const GraphCachePolicy & policy() const noexcept { return policy_; }
    const GraphStats & stats() const noexcept { return stats_; }
    bool disabled() const noexcept { return disabled_; }

    size_t live_count() const noexcept {
        size_t n = 0;
        for (const auto & s : slots_) n += s.live ? 1u : 0u;
        return n;
    }
    bool slot_live(int slot) const noexcept {
        return slot >= 0 && size_t(slot) < slots_.size() && slots_[size_t(slot)].live;
    }
    const Key & slot_key(int slot) const { return slots_.at(size_t(slot)).key; }
    int warm_count(const Key & key) const {
        for (const auto & kv : warm_counts_) {
            if (kv.first == key) return kv.second;
        }
        return 0;
    }
    bool is_failed(const Key & key) const {
        for (const auto & k : failed_) {
            if (k == key) return true;
        }
        return false;
    }
    bool would_invalidate(const Epoch & epoch) const { return has_epoch_ && !(epoch_ == epoch); }
    bool has_epoch() const noexcept { return has_epoch_; }
    const Epoch & epoch() const noexcept { return epoch_; }

    // Explicit invalidation (drops live slots, warm-up state, and per-key failures; re-enables only when `reenable`).
    void invalidate(bool reenable = false) noexcept {
        const bool had_state = live_count() > 0 || !warm_counts_.empty() || !failed_.empty();
        drop_epoch_state();
        has_epoch_ = false;
        if (reenable) disabled_ = false;
        if (had_state) ++stats_.invalidations;
    }

    void set_disabled(bool v) noexcept {
        disabled_ = v;
        if (v) drop_epoch_state();
    }

    // Evicts the least-recently-used live slot across all slots and returns its index (-1 if none are live).
    int evict_lru_one() noexcept {
        size_t victim = 0;
        bool found = false;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].live) continue;
            if (!found || slots_[i].last_use < slots_[victim].last_use) {
                victim = i;
                found = true;
            }
        }
        if (!found) return -1;
        slots_[victim].live = false;
        ++stats_.evictions;
        return int(victim);
    }

    // Read-only lookup: returns live slot index iff `epoch` matches and `key` is live, without mutating LRU/stats.
    int find_live_slot(const Key & key, const Epoch & epoch) const {
        if (disabled_ || !has_epoch_ || !(epoch_ == epoch)) return -1;
        return find_live_slot_idx(key);
    }

    // Records a replay hit on an already-validated live slot (updates LRU and replay counter).
    void record_replay(int slot) noexcept {
        if (slot < 0 || size_t(slot) >= slots_.size() || !slots_[size_t(slot)].live) return;
        slots_[size_t(slot)].last_use = ++tick_;
        ++stats_.replays;
    }

    // Read-only replay lookup: returns the live slot index (and updates LRU/replay count) iff `epoch` matches
    // and `key` is currently live; otherwise returns -1 without mutating epoch, warmup, or eviction state.
    int try_replay(const Key & key, const Epoch & epoch) {
        const int slot = find_live_slot(key, epoch);
        if (slot >= 0) record_replay(slot);
        return slot;
    }

    template <class FreeVramFn>
    GraphDecision pick_with_vram(const Key & key, const Epoch & epoch, bool allow_capture, FreeVramFn && free_vram_fn) {
        const bool inv = sync_epoch(epoch);
        if (disabled_ || !allow_capture) {
            return {GraphAction::Eager, -1, inv, false};
        }
        if (const int hit = find_live_slot_idx(key); hit >= 0) {
            record_replay(hit);
            return {GraphAction::Replay, hit, inv, false};
        }
        if (is_failed(key)) {
            return {GraphAction::Eager, -1, inv, false};
        }
        if (policy_.warmup_hits > 0 && warm_count(key) < policy_.warmup_hits) {
            return {GraphAction::Warmup, -1, inv, false};
        }
        if (policy_.min_free_bytes > 0 && free_vram_fn() <= policy_.min_free_bytes) {
            return {GraphAction::Eager, -1, inv, false};
        }
        if (policy_.max_slots > 0 && live_count() >= policy_.max_slots) {
            return {GraphAction::Capture, evict_lru_one(), inv, true};
        }
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].live) return {GraphAction::Capture, int(i), inv, false};
        }
        slots_.push_back({Key{}, false, 0});
        return {GraphAction::Capture, int(slots_.size()) - 1, inv, false};
    }

    GraphDecision pick(const Key & key, const Epoch & epoch, bool allow_capture = true,
                       size_t free_bytes = (std::numeric_limits<size_t>::max)()) {
        return pick_with_vram(key, epoch, allow_capture, [free_bytes] { return free_bytes; });
    }

    void record_warmup(const Key & key) {
        for (auto & kv : warm_counts_) {
            if (kv.first == key) {
                ++kv.second;
                ++stats_.warmups;
                return;
            }
        }
        warm_counts_.emplace_back(key, 1);
        ++stats_.warmups;
    }

    void commit_capture(int slot, const Key & key) {
        if (slot < 0 || size_t(slot) >= slots_.size()) return;
        slots_[size_t(slot)] = {key, true, ++tick_};
        ++stats_.captures;
    }

    bool should_retry_oom() const noexcept { return policy_.retry_clear_on_oom && live_count() > 0; }

    // Drops all cached slots to reclaim VRAM for one retry capture; preserves warm_counts_ since the epoch is unchanged.
    int clear_for_oom_retry() {
        stats_.evictions += live_count();
        slots_.clear();
        slots_.push_back({Key{}, false, 0});
        return 0;
    }

    void record_failure(const Key & key) {
        ++stats_.failures;
        if (policy_.disable_on_failure) {
            disabled_ = true;
            drop_epoch_state();
        } else if (!is_failed(key)) {
            failed_.push_back(key);
        }
    }

  private:
    struct Slot {
        Key key{};
        bool live = false;
        uint64_t last_use = 0;
    };

    int find_live_slot_idx(const Key & key) const {
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].live && slots_[i].key == key) return int(i);
        }
        return -1;
    }

    bool sync_epoch(const Epoch & epoch) {
        if (!has_epoch_) {
            epoch_ = epoch;
            has_epoch_ = true;
            return false;
        }
        if (epoch_ == epoch) return false;
        epoch_ = epoch;
        drop_epoch_state();
        ++stats_.invalidations;
        return true;
    }

    void drop_epoch_state() noexcept {
        slots_.clear();
        warm_counts_.clear();
        failed_.clear();
    }

    GraphCachePolicy policy_{};
    std::vector<Slot> slots_;
    std::vector<std::pair<Key, int>> warm_counts_;
    std::vector<Key> failed_;
    Epoch epoch_{};
    bool has_epoch_ = false;
    bool disabled_ = false;
    uint64_t tick_ = 0;
    GraphStats stats_{};
};

// Direct single-slot plan for PerLayer sub-graphs (e.g. ds41 pre/shared/moe_hit).
// Same transactional contract as GraphCachePlan: a failed capture never leaves live_ true, and an epoch change drops
// both live_ and warm_count_. Policy is passed per call so GraphSlot stays compact across hundreds of layer slots.
template <class Key = uint64_t, class Epoch = uint64_t>
class SingleSlotPlan {
  public:
    SingleSlotPlan() = default;

    bool live() const noexcept { return live_; }
    const Key & key() const noexcept { return key_; }
    const Epoch & epoch() const noexcept { return epoch_; }
    int warm_count() const noexcept { return warm_count_; }
    bool failed() const noexcept { return failed_; }
    bool would_invalidate(const Epoch & epoch) const { return has_epoch_ && !(epoch_ == epoch); }

    void invalidate() noexcept {
        drop_epoch_state();
        has_epoch_ = false;
    }

    template <class FreeVramFn>
    GraphDecision pick_with_vram(const Key & key, const Epoch & epoch, const GraphCachePolicy & policy,
                                 bool allow_capture, FreeVramFn && free_vram_fn) {
        const bool inv = sync_epoch(epoch);
        if (!allow_capture) return {GraphAction::Eager, -1, inv, false};
        if (live_ && has_key_ && key_ == key) return {GraphAction::Replay, 0, inv, false};
        bool evicted = false;
        if (live_) {
            live_ = false;
            evicted = true;
        }
        if (!has_key_ || !(key_ == key)) {
            key_ = key;
            has_key_ = true;
            warm_count_ = 0;
            failed_ = false;
        }
        if (failed_) return {GraphAction::Eager, -1, inv, evicted};
        if (policy.warmup_hits > 0 && warm_count_ < policy.warmup_hits) {
            return {GraphAction::Warmup, -1, inv, evicted};
        }
        if (policy.min_free_bytes > 0 && free_vram_fn() <= policy.min_free_bytes) {
            return {GraphAction::Eager, -1, inv, evicted};
        }
        return {GraphAction::Capture, 0, inv, evicted};
    }

    GraphDecision pick(const Key & key, const Epoch & epoch, const GraphCachePolicy & policy,
                       bool allow_capture = true,
                       size_t free_bytes = (std::numeric_limits<size_t>::max)()) {
        return pick_with_vram(key, epoch, policy, allow_capture, [free_bytes] { return free_bytes; });
    }

    void record_warmup() noexcept { ++warm_count_; }

    void commit_capture(const Key & key) {
        key_ = key;
        has_key_ = true;
        live_ = true;
    }

    void record_failure() noexcept {
        live_ = false;
        failed_ = true;
    }

  private:
    bool sync_epoch(const Epoch & epoch) {
        if (!has_epoch_) {
            epoch_ = epoch;
            has_epoch_ = true;
            return false;
        }
        if (epoch_ == epoch) return false;
        epoch_ = epoch;
        drop_epoch_state();
        return true;
    }

    void drop_epoch_state() noexcept {
        live_ = false;
        has_key_ = false;
        warm_count_ = 0;
        failed_ = false;
    }

    Key key_{};
    Epoch epoch_{};
    bool has_key_ = false;
    bool has_epoch_ = false;
    bool live_ = false;
    int warm_count_ = 0;
    bool failed_ = false;
};

}  // namespace tqllm
