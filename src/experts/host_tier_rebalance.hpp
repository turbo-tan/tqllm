#pragma once
// Closed-loop cross-rank HostExpertTier RAM rebalancing planner shared across MoE engines
// (DeepSeek-V4.1, NemoChonk). Pure host-side arithmetic (no CUDA, no threads).
#include "host_pinned_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace tqllm {

namespace detail {

inline uint64_t rebalance_sat_add_u64(uint64_t a, uint64_t b) noexcept {
    return (b > std::numeric_limits<uint64_t>::max() - a) ? std::numeric_limits<uint64_t>::max() : (a + b);
}

inline size_t rebalance_sat_add_sz(size_t a, size_t b) noexcept {
    return (b > std::numeric_limits<size_t>::max() - a) ? std::numeric_limits<size_t>::max() : (a + b);
}

inline uint64_t rebalance_ceil_div_u64(uint64_t num, uint64_t den) noexcept {
    return den ? (num / den + ((num % den) != 0u ? 1u : 0u)) : 0u;
}

inline size_t rebalance_ceil_div_sz(size_t num, size_t den) noexcept {
    return den ? (num / den + ((num % den) != 0u ? 1u : 0u)) : 0u;
}

}  // namespace detail

// Per-rank snapshot for closed-loop cross-rank HostExpertTier RAM rebalancing on multi-GPU `--split layer`.
struct HostTierRebalanceRank {
    int32_t attached = 0;
    int32_t max_chunks = 0;
    int32_t min_viable = 0;
    uint64_t decode_misses = 0;
    uint64_t chunk_bytes = 0;
    uint64_t vram_free = 0;
    uint64_t vram_keep = 0;
};
static_assert(std::is_trivially_copyable_v<HostTierRebalanceRank>,
              "HostTierRebalanceRank must remain trivially copyable for ctl_all_gather");

// Decaying per-step chunk shift cap (12 -> 6 -> 3 -> 2) so successive multi-rank HostExpertTier
// rebalance steps converge smoothly instead of oscillating +/-12 chunks (~6 GiB) between ranks.
inline constexpr int host_tier_rebalance_max_shift(int step) noexcept {
    return std::max(2, 12 >> std::clamp(step, 0, 3));
}

// Plan a single damped cross-rank HostExpertTier chunk transfer (zero net RAM growth) from the most
// over-provisioned rank (ram_share > miss_share) to the most miss-heavy rank (miss_share > ram_share).
// Under Zipf/power-law miss curves M_i ~ C_i * R_i^(-alpha), minimizing sum_i M_i has equilibrium
// M_i / R_i = const (miss_share == ram_share); step gain 0.35 keeps Jacobian |1 - 0.35*(1 + alpha)| < 1
// even across steep cache knees (alpha up to 4.5).
// `vram_pt_spare_bytes` is added to each rank's `vram_keep` when callers do not fold page-table headroom
// into `vram_keep` themselves.
// Returns per-rank chunk deltas (negative = donor detaches, positive = receiver attaches; all zeros = no-op).
inline std::vector<int> host_tier_plan_rebalance(const std::vector<HostTierRebalanceRank> & ranks,
                                                 int max_shift_chunks = 12,
                                                 uint64_t min_total_misses = 400,
                                                 uint64_t vram_pt_spare_bytes = 0) {
    std::vector<int> out(ranks.size(), 0);
    if (ranks.size() < 2u || max_shift_chunks < 2) return out;

    uint64_t total_misses = 0;
    uint64_t total_ram = 0;
    for (const auto & r : ranks) {
        if (r.attached < 0 || r.max_chunks < r.attached) return out;
        if (r.attached > 0 && r.chunk_bytes == 0) return out;
        if (r.decode_misses > std::numeric_limits<uint64_t>::max() - total_misses) return out;
        total_misses += r.decode_misses;
        if (r.chunk_bytes > 0 && uint64_t(r.attached) > std::numeric_limits<uint64_t>::max() / r.chunk_bytes) return out;
        const uint64_t rb = uint64_t(r.attached) * r.chunk_bytes;
        if (rb > std::numeric_limits<uint64_t>::max() - total_ram) return out;
        total_ram += rb;
    }
    if (total_misses == 0 || total_misses < min_total_misses || total_ram == 0) return out;

    constexpr uint64_t kMinPtPerChunk = uint64_t(kHostPinnedPtBytes4kPerGib) / 4u;
    auto vram_pt_cap = [&](const HostTierRebalanceRank & r) -> int {
        if (r.chunk_bytes == 0) return 0;
        if (r.vram_keep > std::numeric_limits<uint64_t>::max() - vram_pt_spare_bytes) return 0;
        const uint64_t floor_b = r.vram_keep + vram_pt_spare_bytes;
        if (r.vram_free <= floor_b) return 0;
        // ~4 MiB CUDA host-mapping page-table VRAM per GiB of pinned host tier (min 1 MiB/chunk).
        const uint64_t pt_per_chunk = std::max<uint64_t>(kMinPtPerChunk, detail::rebalance_ceil_div_u64(r.chunk_bytes, 256u));
        const uint64_t cap = (r.vram_free - floor_b) / pt_per_chunk;
        return int(std::min<uint64_t>(cap, uint64_t(std::numeric_limits<int>::max())));
    };
    auto donor_floor = [](const HostTierRebalanceRank & r) -> int {
        return std::max(std::max(1, int(r.min_viable)), int(r.attached / 3));
    };

    auto plan_with_min = [&](int min_ch) -> bool {
        std::vector<std::pair<double, int>> hot_order;
        for (size_t i = 0; i < ranks.size(); ++i) {
            const auto & r = ranks[i];
            const double gap = double(r.decode_misses) / double(total_misses) -
                               double(uint64_t(r.attached) * r.chunk_bytes) / double(total_ram);
            if (r.chunk_bytes > 0 && (r.max_chunks - r.attached) >= min_ch && vram_pt_cap(r) >= min_ch &&
                gap >= 0.08 - 1e-9) {
                hot_order.push_back({gap, int(i)});
            }
        }
        std::stable_sort(hot_order.begin(), hot_order.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
        for (const auto & [hot_gap, hot] : hot_order) {
            const auto & rh = ranks[size_t(hot)];
            const int recv_cap = std::min({max_shift_chunks, int(rh.max_chunks - rh.attached), vram_pt_cap(rh)});
            int cold = -1;
            double cold_surplus = 0.0;
            uint64_t cold_max_recv = 0;
            for (size_t i = 0; i < ranks.size(); ++i) {
                if (int(i) == hot) continue;
                const auto & r = ranks[i];
                const double surplus = double(uint64_t(r.attached) * r.chunk_bytes) / double(total_ram) -
                                       double(r.decode_misses) / double(total_misses);
                const int slack = std::min(max_shift_chunks, int(r.attached) - donor_floor(r));
                if (r.chunk_bytes == 0 || slack < 1) continue;
                const uint64_t max_recv_by_d = (uint64_t(slack) * r.chunk_bytes) / rh.chunk_bytes;
                if (max_recv_by_d < uint64_t(min_ch)) continue;
                // In the 1-chunk fallback pass, only accept boundary-eligible pairs (receiver room == 1 or
                // donor supplies == 1) so normal >= 2 multi-chunk damping is preserved away from boundaries.
                if (min_ch == 1 && recv_cap != 1 && max_recv_by_d != 1u) continue;
                if (surplus > cold_surplus) {
                    cold_surplus = surplus;
                    cold = int(i);
                    cold_max_recv = max_recv_by_d;
                }
            }
            if (cold < 0 || cold_surplus < 0.06 - 1e-9) continue;

            const auto & rc = ranks[size_t(cold)];
            const double raw_recv = std::floor(
                (0.35 * std::min(hot_gap, cold_surplus) * double(total_ram)) / double(rh.chunk_bytes) + 1e-9);
            if (raw_recv < double(min_ch)) continue;
            int d_recv = (raw_recv >= double(recv_cap)) ? recv_cap : int(raw_recv);
            if (uint64_t(d_recv) > cold_max_recv) d_recv = int(cold_max_recv);
            if (d_recv < min_ch) continue;

            const uint64_t recv_bytes = uint64_t(d_recv) * rh.chunk_bytes;
            out[size_t(cold)] = -int(detail::rebalance_ceil_div_u64(recv_bytes, rc.chunk_bytes));
            out[size_t(hot)] = d_recv;
            return true;
        }
        return false;
    };
    if (!plan_with_min(2)) (void) plan_with_min(1);
    return out;
}

// Clamp a rank's rebalance snapshot when its HostTier has a proven full-coverage floor
// (`holds_all_chunks > 0`) or a trusted near-full floor (`protect_near_full`):
// - Once attached >= holds_all_chunks: freeze growth (`max_chunks = attached`) and protect `holds_all_chunks`.
// - While attached < holds_all_chunks: cap `max_chunks` at `holds_all_chunks` (never overshooting full
//   coverage; `host_tier_plan_rebalance()` handles bounded 1-chunk final boundary recovery), and protect
//   `min_viable >= attached` when `protect_near_full` is true.
// - When `holds_all_chunks == 0`: freeze and protect ranks when `protect_near_full` is true (callers whose
//   multi-class coverage is unproven pass `false` here or supply a proven `holds_all_chunks` upper bound).
inline void host_tier_apply_rebalance_full_guard(HostTierRebalanceRank & mine,
                                                 int holds_all_chunks,
                                                 bool protect_near_full) noexcept {
    if (mine.attached <= 0) return;
    if (holds_all_chunks > 0) {
        if (mine.attached >= holds_all_chunks) {
            mine.max_chunks = mine.attached;
            mine.min_viable = std::max(mine.min_viable, int32_t(holds_all_chunks));
        } else {
            mine.max_chunks = std::max(mine.attached, std::min(mine.max_chunks, int32_t(holds_all_chunks)));
            if (protect_near_full) {
                mine.min_viable = std::max(mine.min_viable, mine.attached);
            }
        }
    } else if (protect_near_full) {
        mine.max_chunks = mine.attached;
        mine.min_viable = std::max(mine.min_viable, mine.attached);
    }
}

// Whole chunks needed across non-per-expert coalesced layer size classes to cover all partial layers
// (`vram_slots[k] < n_expert`). When `inclusive` is false, counts only disjoint non-VRAM deficits
// (`n_expert - vram_slots[k]`); when `inclusive` is true, counts all `n_expert` experts per partial layer.
inline int host_tier_need_chunks(const std::vector<size_t> & block_bytes, const std::vector<int> & per_chunk,
                                 const std::vector<int> & vram_slots, int n_expert,
                                 bool inclusive = false) noexcept {
    if (n_expert <= 0) return 0;
    size_t need = 0;
    const size_t nl = std::min(block_bytes.size(), vram_slots.size());
    for (size_t l = 0; l < nl; ++l) {
        if (!block_bytes[l]) continue;
        size_t missing = 0;
        for (size_t k = 0; k < nl; ++k) {
            if (!block_bytes[k] || block_bytes[k] != block_bytes[l]) continue;
            const int slots_k = std::clamp(vram_slots[k], 0, n_expert);
            if (slots_k >= n_expert) continue;
            const size_t add = size_t(inclusive ? n_expert : (n_expert - slots_k));
            missing = detail::rebalance_sat_add_sz(missing, add);
        }
        if (!missing) continue;
        if (l >= per_chunk.size() || per_chunk[l] <= 0) return std::numeric_limits<int>::max();
        need = std::max(need, detail::rebalance_ceil_div_sz(missing, size_t(per_chunk[l])));
    }
    return int(std::min<size_t>(need, size_t(std::numeric_limits<int>::max())));
}

// Proven worst-case whole chunks for a per-expert multi-class HostExpertTier: sums every expert of
// each class on every partial layer (`vram_slots[l] < n_expert`), so coverage holds regardless of
// `SizedSlots::place()` ordering or eviction skew. Returns INT_MAX if any active class gets 0 blocks.
inline int host_tier_proven_multi_class_need_chunks(
    const std::vector<int> & per_class,
    const std::vector<std::vector<int>> & layer_class_counts,
    const std::vector<int> & vram_slots, int n_expert) noexcept {
    if (n_expert <= 0) return 0;
    const size_t nc = per_class.size();
    size_t need = 0;
    for (size_t k = 0; k < nc; ++k) {
        size_t need_k = 0;
        for (size_t l = 0; l < layer_class_counts.size(); ++l) {
            if (l < vram_slots.size() && vram_slots[l] >= n_expert) continue;
            const auto & row = layer_class_counts[l];
            if (k < row.size() && row[k] > 0) need_k = detail::rebalance_sat_add_sz(need_k, size_t(row[k]));
        }
        if (!need_k) continue;
        if (per_class[k] <= 0) return std::numeric_limits<int>::max();
        need = std::max(need, detail::rebalance_ceil_div_sz(need_k, size_t(per_class[k])));
    }
    return int(std::min<size_t>(need, size_t(std::numeric_limits<int>::max())));
}

// Post-rebalance donor recovery target: deducts only the whole donor chunks actually needed to fund the
// receiver's pinned bytes (`ceil(total_pinned / chunk_bytes)`), preserving any unreclaimed chunks as an
// idle-recovery target instead of permanently shrinking the donor when receiver attach or reclaim fails.
inline int host_tier_rebalance_donor_target(int target_before, int final_attached,
                                            uint64_t total_pinned, size_t chunk_bytes) noexcept {
    const int base = std::max(0, target_before);
    const int att = std::max(0, final_attached);
    if (!chunk_bytes || !total_pinned) return std::max(att, base);
    const uint64_t funded = detail::rebalance_ceil_div_u64(total_pinned, uint64_t(chunk_bytes));
    const int reduced = (funded >= uint64_t(base)) ? 0 : (base - int(funded));
    return std::max(att, reduced);
}

// Causal windowed decode capacity-miss accumulator shared across MoE engines (DeepSeek-V4.1, NemoChonk).
// Separates compulsory cold-start fills (into empty free blocks or pre-existing released VRAM-duplicate
// blocks with no prior combined-cache eviction) from true capacity misses: streaming bypasses plus
// non-free loads causally matched by simultaneous or earlier combined-cache drops
// (`live_evictions + demote_drops`). Unmatched cold non-free loads are never retained for retroactive
// pairing against later pure VRAM<->RAM churn, and `clear_pending()` discards leftover churn credit
// before intervening prefills reshuffle released blocks.
struct HostTierDecodeMissWindow {
    uint64_t matched_misses = 0;
    uint64_t pending_drops = 0;

    struct Snapshot {
        uint64_t non_free_loads = 0;
        uint64_t streams = 0;
        uint64_t capacity_drops = 0;
    };

    static uint64_t sat_add(uint64_t a, uint64_t b) noexcept { return detail::rebalance_sat_add_u64(a, b); }

    template <class Tier>
    static Snapshot snapshot(const Tier & tier) noexcept {
        const auto & st = tier.stats();
        return {st.non_free_loads, st.stream_reads,
                sat_add(tier.index_stats().live_evictions, st.demote_drops)};
    }

    void add(uint64_t d_non_free_loads, uint64_t d_streams, uint64_t d_capacity_drops) noexcept {
        pending_drops = sat_add(pending_drops, d_capacity_drops);
        const uint64_t paired = std::min(d_non_free_loads, pending_drops);
        pending_drops -= paired;
        matched_misses = sat_add(matched_misses, sat_add(d_streams, paired));
    }

    void add_delta(const Snapshot & before, const Snapshot & after) noexcept {
        add(after.non_free_loads > before.non_free_loads ? (after.non_free_loads - before.non_free_loads) : 0u,
            after.streams > before.streams ? (after.streams - before.streams) : 0u,
            after.capacity_drops > before.capacity_drops ? (after.capacity_drops - before.capacity_drops) : 0u);
    }

    template <class Tier>
    struct Guard {
        HostTierDecodeMissWindow * win = nullptr;
        const Tier * tier = nullptr;
        Snapshot before{};
        Guard(const Guard &) = delete;
        Guard & operator=(const Guard &) = delete;
        Guard(HostTierDecodeMissWindow * w, const Tier * t, bool on) noexcept {
            if (on && w && t) {
                win = w;
                tier = t;
                before = snapshot(*t);
            }
        }
        ~Guard() noexcept {
            if (win && tier) win->add_delta(before, snapshot(*tier));
        }
    };

    uint64_t capacity_misses() const noexcept { return matched_misses; }
    void clear_pending() noexcept { pending_drops = 0; }

    void decay_half() noexcept {
        matched_misses >>= 1;
        pending_drops >>= 1;
    }

    void reset() noexcept {
        matched_misses = 0;
        pending_drops = 0;
    }
};

}  // namespace tqllm
