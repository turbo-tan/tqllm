#pragma once
// Host RAM expert-tier sizing, budget, and page-cache policy helpers shared across MoE engines
// (DeepSeek-V4.1, NemoChonk). Pure host-side planning logic (no CUDA, no threads).
#include "host_pinned_chunk.hpp"
#include "sized_slots.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tqllm {

// Parsed TQLLM_HOST_TIER and TQLLM_HOST_TIER_RESERVE environment variables shared across MoE engines
// (DeepSeek-V4.1, NemoChonk).
struct HostTierEnv {
    enum Mode { Auto, Off, CapGiB };
    Mode mode = Auto;
    size_t cap_bytes = 0;      // total host-wide cap when mode == CapGiB
    size_t reserve_bytes = 0;  // explicit host RAM reserve override (0 = auto)
};

inline constexpr double kHostTierMaxEnvGiB = 4096.0;

inline std::string host_tier_norm_env_ascii(const char * val) {
    if (!val) return {};
    std::string s(val);
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    s = s.substr(b, e - b);
    for (char & c : s)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

inline size_t parse_host_tier_reserve_env(const char * val, const char * err_prefix = "tqllm") {
    const std::string s = host_tier_norm_env_ascii(val);
    if (s.empty() || s == "auto") return 0;
    char * end = nullptr;
    const double gib = std::strtod(s.c_str(), &end);
    if (end != s.c_str() && *end == '\0' && std::isfinite(gib) && gib >= 1.0) {
        const double clamped = std::min(gib, kHostTierMaxEnvGiB);
        return static_cast<size_t>(std::ldexp(clamped, 30));
    }
    throw std::invalid_argument(std::string(err_prefix) + ": invalid TQLLM_HOST_TIER_RESERVE='" + std::string(val) +
                                "' (expected auto or GiB >= 1.0)");
}

inline HostTierEnv parse_host_tier_env(const char * val, const char * reserve_val = nullptr,
                                       const char * err_prefix = "tqllm") {
    HostTierEnv out{};
    out.reserve_bytes = parse_host_tier_reserve_env(reserve_val, err_prefix);
    const std::string s = host_tier_norm_env_ascii(val);
    if (s.empty() || s == "auto") return out;
    if (s == "off" || s == "0" || s == "false" || s == "no") {
        out.mode = HostTierEnv::Off;
        return out;
    }
    char * end = nullptr;
    const double gib = std::strtod(s.c_str(), &end);
    if (end != s.c_str() && *end == '\0' && std::isfinite(gib) && gib >= 0.0) {
        if (gib == 0.0) {
            out.mode = HostTierEnv::Off;
            return out;
        }
        out.mode = HostTierEnv::CapGiB;
        const double clamped = std::min(gib, kHostTierMaxEnvGiB);
        out.cap_bytes = static_cast<size_t>(std::ldexp(clamped, 30));
        return out;
    }
    throw std::invalid_argument(std::string(err_prefix) + ": invalid TQLLM_HOST_TIER='" + std::string(val) +
                                "' (expected auto, off, 0, or positive GiB)");
}

inline HostTierEnv read_host_tier_env(const char * err_prefix = "tqllm") {
    return parse_host_tier_env(std::getenv("TQLLM_HOST_TIER"), std::getenv("TQLLM_HOST_TIER_RESERVE"), err_prefix);
}

struct HostTierPlan {
    size_t chunk_bytes = 0;
    int elastic_chunks = 0;    // elastic chunks attached/detached dynamically
    size_t want_bytes = 0;     // elastic_chunks * chunk_bytes
    size_t reserve_bytes = 0;  // host RAM kept available beside pinned chunks
    size_t vram_overhead = 0;  // approximate CUDA host-mapping page-table VRAM
    size_t host_cap_bytes = 0; // effective host-wide pinned RAM policy cap (0 = none beyond avail - reserve)
};

// Minimum number of attached elastic chunks required to satisfy both aggregate block count and
// per-size-class minimums. Returns INT_MAX when any active layer has zero blocks per chunk.
inline int host_tier_min_chunks(size_t min_total_blocks, size_t total_per_chunk,
                                const std::vector<size_t> & layer_slot_bytes,
                                const std::vector<int> & layer_per_chunk,
                                size_t min_class_blocks) {
    if (!total_per_chunk) return std::numeric_limits<int>::max();
    size_t need = (min_total_blocks + total_per_chunk - 1) / total_per_chunk;
    for (size_t ll = 0; ll < layer_slot_bytes.size(); ++ll) {
        if (!layer_slot_bytes[ll]) continue;
        if (ll >= layer_per_chunk.size() || layer_per_chunk[ll] <= 0)
            return std::numeric_limits<int>::max();
        const size_t pc = size_t(layer_per_chunk[ll]);
        need = std::max(need, (min_class_blocks + pc - 1) / pc);
    }
    return int(std::min<size_t>(need, size_t(std::numeric_limits<int>::max())));
}

// Class-aware minimum viable elastic chunks: caps each active size class's required blocks at its
// total expert population (`class_expert_counts[k]` when > 0), so a small outlier class with fewer
// than `min_class_blocks` experts saturates in ceil(pop / per_class[k]) chunks instead of demanding
// blocks beyond its total population.
inline int host_tier_min_chunks_for_classes(size_t min_total_blocks, size_t total_per_chunk,
                                            const std::vector<int> & per_class,
                                            const std::vector<size_t> & class_expert_counts,
                                            size_t min_class_blocks) {
    if (!total_per_chunk) return std::numeric_limits<int>::max();
    size_t need = (min_total_blocks + total_per_chunk - 1u) / total_per_chunk;
    for (size_t k = 0; k < per_class.size(); ++k) {
        const size_t pop = (k < class_expert_counts.size()) ? class_expert_counts[k] : 0u;
        const size_t req = (pop > 0u) ? std::min(min_class_blocks, pop) : min_class_blocks;
        if (!req) continue;
        if (per_class[k] <= 0) return std::numeric_limits<int>::max();
        const size_t pc = size_t(per_class[k]);
        need = std::max(need, (req + pc - 1u) / pc);
    }
    return int(std::min<size_t>(need, size_t(std::numeric_limits<int>::max())));
}

// Number of additional chunks to attach given current available RAM and the minimum viable total chunks.
// Returns 0 whenever RAM cannot reach min_viable_chunks, preventing repeated alloc/free thrashing.
// After `first_fit`, paces drain_idle() recovery to 1 chunk/call on multi-GPU (2 on single-GPU) when already
// attached, or one safe per-rank minimum-viable bootstrap batch when recovering from full detach (`attached_now == 0`).
inline int host_tier_attach_chunks(int attached_now, int max_chunks, int min_viable_chunks,
                                   uint64_t avail_bytes, uint64_t fit_need, uint64_t chunk_bytes,
                                   bool first_fit = true, int local_ranks = 1) {
    if (!chunk_bytes || attached_now >= max_chunks || min_viable_chunks > max_chunks) return 0;
    if (avail_bytes <= fit_need || (avail_bytes - fit_need) < chunk_bytes) return 0;
    uint64_t room = (avail_bytes - fit_need) / chunk_bytes;
    const int ranks = std::max(1, local_ranks);
    // On uncoordinated multi-GPU recovery from full detach, require enough RAM for every local rank's
    // bootstrap batch so concurrent drain_idle() calls cannot split RAM and repeatedly roll back class_ok.
    if (!first_fit && attached_now == 0 && ranks > 1) room /= uint64_t(ranks);
    int add = int(std::min<uint64_t>(room, uint64_t(max_chunks - attached_now)));
    if (attached_now + add < min_viable_chunks) return 0;
    if (!first_fit) {
        const int step = attached_now > 0 ? (ranks > 1 ? 1 : 2) : std::max(1, min_viable_chunks);
        add = std::min(add, step);
    }
    return add;
}

// Host-wide usable pinned RAM bytes and reserve/cap policy shared by plan_host_tier()
// and coordinated multi-rank split planners.
struct HostTierUsable {
    size_t usable_bytes = 0;
    size_t reserve_bytes = 0;
    size_t host_cap_bytes = 0;
};

inline HostTierUsable host_tier_usable_bytes(size_t host_avail, size_t host_total,
                                             size_t model_experts_bytes,
                                             size_t min_reserve, size_t max_reserve,
                                             HostTierEnv env = {}, bool wsl = false,
                                             bool direct_io_supported = true,
                                             bool model_exceeds_ram = false,
                                             size_t oversized_dio_cap_pct = 84u,
                                             bool oversized_memguard_reserve = true) noexcept {
    HostTierUsable out{};
    if (env.mode == HostTierEnv::Off || (env.mode == HostTierEnv::Auto && wsl)) return out;
    auto pct_of = [](size_t total, size_t pct) noexcept -> size_t {
        return (total / 100u) * pct + ((total % 100u) * pct) / 100u;
    };
    const bool oversized = host_total > 0 && (model_exceeds_ram || model_experts_bytes > host_total);
    const size_t lo_res = min_reserve;
    const size_t hi_res_base = std::max(lo_res, max_reserve);
    if (env.reserve_bytes > 0) {
        out.reserve_bytes = env.reserve_bytes;
    } else if (oversized && direct_io_supported && oversized_memguard_reserve) {
        const size_t hi_res = max_reserve <= std::numeric_limits<size_t>::max() / 3u
                                  ? std::max(lo_res, max_reserve * 3u)
                                  : std::numeric_limits<size_t>::max();
        out.reserve_bytes = std::clamp(pct_of(host_total, 9u), lo_res, hi_res);
    } else {
        out.reserve_bytes = host_total ? std::clamp(host_total / 20u, lo_res, hi_res_base) : hi_res_base;
    }
    if (host_avail <= out.reserve_bytes) return out;
    out.usable_bytes = host_avail - out.reserve_bytes;
    if (env.mode == HostTierEnv::Auto && host_total > 0) {
        const size_t cap_pct = oversized ? (direct_io_supported ? oversized_dio_cap_pct : 75u) : 60u;
        out.host_cap_bytes = pct_of(host_total, cap_pct);
        out.usable_bytes = std::min(out.usable_bytes, out.host_cap_bytes);
    } else if (env.mode == HostTierEnv::CapGiB) {
        out.host_cap_bytes = env.cap_bytes;
        out.usable_bytes = std::min(out.usable_bytes, env.cap_bytes);
    }
    return out;
}

// Shared elastic pinned host expert-tier sizing policy (DeepSeek-V4.1, NemoChonk):
// - Disabled when TQLLM_HOST_TIER=off or in auto mode under WSL2.
// - Reserves env.reserve_bytes when explicitly set (TQLLM_HOST_TIER_RESERVE), else clamp(host_total / 20,
//   min_reserve, max_reserve) on in-RAM models, or clamp(9% of host_total, min_reserve, max_reserve * 3)
//   on oversized models (> host_total) with direct I/O when oversized_memguard_reserve is true so post-load +
//   lazy runtime allocations keep >= 14 GiB MemAvailable safely above OS / memguard floors.
// - Caps host-wide pinned RAM in auto mode at <= 60 % (or <= oversized_dio_cap_pct % with direct I/O / 75 %
//   without when model tensors or routed experts exceed host_total).
// - Splits usable RAM on single-node multi-GPU via explicit `rank_budget_override` when set (clamped to
//   `usable`, honoring explicit 0), otherwise proportionally to each rank's expert bytes/weight.
inline HostTierPlan plan_host_tier(size_t host_avail, size_t host_total,
                                   size_t rank_experts_bytes, size_t model_experts_bytes,
                                   int local_ranks, int world_ranks, size_t min_bytes,
                                   size_t chunk_bytes, size_t min_reserve, size_t max_reserve,
                                   size_t pt_bytes_per_gib,
                                   HostTierEnv env = {}, bool wsl = false,
                                   double rank_tier_weight = 0.0, double total_tier_weight = 0.0,
                                   size_t extra_host_reserved = 0,
                                   bool direct_io_supported = true,
                                   bool model_exceeds_ram = false,
                                   size_t oversized_dio_cap_pct = 84u,
                                   bool oversized_memguard_reserve = true,
                                   std::optional<size_t> rank_budget_override = std::nullopt) {
    HostTierPlan plan{};
    plan.chunk_bytes = chunk_bytes;
    if (!chunk_bytes) return plan;
    const HostTierUsable u = host_tier_usable_bytes(
        host_avail, host_total, model_experts_bytes, min_reserve, max_reserve, env, wsl,
        direct_io_supported, model_exceeds_ram, oversized_dio_cap_pct, oversized_memguard_reserve);
    plan.reserve_bytes = u.reserve_bytes;
    plan.host_cap_bytes = u.host_cap_bytes;
    const size_t usable = u.usable_bytes;
    if (!rank_experts_bytes || !usable) return plan;
    const int loc = std::max(1, local_ranks);
    const int wrd = std::max(loc, world_ranks);
    size_t per_rank = usable / size_t(loc);
    if (loc > 1 && loc == wrd) {
        if (rank_budget_override.has_value()) {
            per_rank = std::min(usable, *rank_budget_override);
        } else if (total_tier_weight > 0.0 && rank_tier_weight > 0.0) {
            const double share = std::clamp(rank_tier_weight / total_tier_weight, 0.0, 1.0);
            per_rank = std::min(usable, size_t(double(usable) * share));
        } else if (model_experts_bytes >= rank_experts_bytes && model_experts_bytes > 0) {
            const double share = double(rank_experts_bytes) / double(model_experts_bytes);
            per_rank = std::min(usable, size_t(double(usable) * share));
        }
    }
    if (extra_host_reserved > 0)
        per_rank = per_rank > extra_host_reserved ? (per_rank - extra_host_reserved) : 0;
    const size_t raw_want = std::min(per_rank, rank_experts_bytes);
    const size_t aligned = (raw_want / chunk_bytes) * chunk_bytes;
    if (aligned < min_bytes || aligned < chunk_bytes) return plan;
    plan.elastic_chunks = int(aligned / chunk_bytes);
    plan.want_bytes = size_t(plan.elastic_chunks) * chunk_bytes;
    const size_t gib_unit = size_t(1024) * size_t(1024) * size_t(1024);
    plan.vram_overhead = ((plan.want_bytes + gib_unit - 1u) / gib_unit) * pt_bytes_per_gib;
    return plan;
}

// Whether combined VRAM banks + pinned host tier cover less than 85% of this rank's routed experts.
inline bool host_tier_partial_ram(size_t tier_bytes, size_t rank_experts_bytes,
                                  size_t vram_bank_bytes = 0) {
    if (!tier_bytes || !rank_experts_bytes) return false;
    if (tier_bytes >= rank_experts_bytes) return false;
    const size_t covered = vram_bank_bytes <= rank_experts_bytes - tier_bytes
                               ? (tier_bytes + vram_bank_bytes)
                               : rank_experts_bytes;
    const size_t thresh = (rank_experts_bytes / 100u) * 85u + ((rank_experts_bytes % 100u) * 85u) / 100u;
    return covered < thresh;
}

// Whether a partial-RAM pinned host tier covers < 40% of this rank's experts and should copy back VRAM evictions.
inline bool host_tier_needs_copy_back(size_t tier_bytes, size_t rank_experts_bytes,
                                      size_t vram_bank_bytes = 0) {
    if (!host_tier_partial_ram(tier_bytes, rank_experts_bytes, vram_bank_bytes)) return false;
    const size_t thresh40 = (rank_experts_bytes / 100u) * 40u + ((rank_experts_bytes % 100u) * 40u) / 100u;
    return tier_bytes < thresh40;
}

// Whether HostTier alone covers < 85% while VRAM banks + HostTier combined reach >= 85% (disjoint L1+L2 coverage).
inline bool host_tier_disjoint_copy_back(size_t tier_bytes, size_t rank_experts_bytes,
                                         size_t vram_bank_bytes) {
    if (!tier_bytes || !rank_experts_bytes || !vram_bank_bytes || tier_bytes >= rank_experts_bytes) return false;
    return host_tier_partial_ram(tier_bytes, rank_experts_bytes, 0) &&
           !host_tier_partial_ram(tier_bytes, rank_experts_bytes, vram_bank_bytes);
}

// Multi-GPU HostTier split weights proportional to each rank's non-VRAM expert deficit.
inline void host_tier_deficit_weights(size_t rank_experts_bytes, size_t model_experts_bytes,
                                      size_t rank_vram_est_bytes, int local_ranks,
                                      double & rank_weight, double & total_weight) {
    rank_weight = double(rank_experts_bytes);
    total_weight = double(model_experts_bytes);
    if (local_ranks <= 1 || model_experts_bytes <= rank_experts_bytes) return;
    const size_t my_def = rank_experts_bytes > rank_vram_est_bytes ? (rank_experts_bytes - rank_vram_est_bytes) : 0;
    const size_t cluster_vram = std::min(model_experts_bytes, size_t(local_ranks) * rank_vram_est_bytes);
    const size_t tot_def = model_experts_bytes > cluster_vram ? (model_experts_bytes - cluster_vram) : 0;
    if (tot_def > 0 && my_def > 0 && my_def <= tot_def) {
        rank_weight = double(my_def);
        total_weight = double(tot_def);
    }
}

// Whether HostExpertTier loads should bypass/drop OS page cache (O_DIRECT + fadvise DONTNEED).
inline bool host_tier_should_discard_pages(bool partial_ram, size_t attached_bytes,
                                           size_t rank_experts_bytes, size_t model_experts_bytes,
                                           uint64_t host_total_ram, bool model_exceeds_ram = false) {
    if (partial_ram) return true;
    if (!attached_bytes || !host_total_ram) return false;
    if (model_exceeds_ram || model_experts_bytes > host_total_ram) return true;
    const double scale = (rank_experts_bytes > 0 && model_experts_bytes > rank_experts_bytes)
        ? (double(model_experts_bytes) / double(rank_experts_bytes))
        : 1.0;
    const double est_all_pinned = double(attached_bytes) * scale;
    return (est_all_pinned + double(model_experts_bytes)) > double(host_total_ram);
}

// Whether the host OS supports direct/page-cache-dropping expert reads (O_DIRECT / FADV_DONTNEED).
inline constexpr bool host_tier_os_direct_io_supported() noexcept {
#if defined(_WIN32)
    return false;
#else
    return true;
#endif
}

// Default max slot-size ratio for pooling heterogeneous per-layer MoE sizes in HostExpertTier.
inline constexpr double kHostTierDefaultCoalesceRatio = 1.18;

// Coalesce nearby expert slot sizes into shared pools when a rank has many distinct layer sizes
// (e.g. heterogeneous per-layer pruned MoE ff_exp), so high-entropy layers can dynamically borrow
// unused RAM blocks from skewed peer layers within the same pool via HostTierIndex LRU/frequency
// eviction. Only activates when there are >= min_distinct_classes distinct non-zero sizes and
// max_ratio > 1.0; each merged layer maps to its pool's largest slot size (preserving alignment).
inline std::vector<size_t> host_tier_coalesce_size_classes(const std::vector<size_t> & layer_bytes,
                                                           double max_ratio = kHostTierDefaultCoalesceRatio,
                                                           size_t min_distinct_classes = 5) {
    if (layer_bytes.empty() || !std::isfinite(max_ratio) || max_ratio <= 1.0) return layer_bytes;
    std::vector<size_t> uniq;
    uniq.reserve(layer_bytes.size());
    for (size_t b : layer_bytes) {
        if (b > 0) uniq.push_back(b);
    }
    std::sort(uniq.begin(), uniq.end(), std::greater<size_t>());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (uniq.size() < min_distinct_classes) return layer_bytes;

    std::vector<size_t> pooled(uniq.size(), 0);
    size_t hi = 0;
    for (size_t i = 0; i < uniq.size(); ++i) {
        const size_t s = uniq[i];
        if (hi == 0 || double(hi) > double(s) * max_ratio) hi = s;
        pooled[i] = hi;
    }
    std::vector<size_t> out(layer_bytes.size(), 0);
    for (size_t l = 0; l < layer_bytes.size(); ++l) {
        const size_t b = layer_bytes[l];
        if (!b) continue;
        const auto it = std::lower_bound(uniq.begin(), uniq.end(), b, std::greater<size_t>());
        if (it != uniq.end() && *it == b) out[l] = pooled[size_t(it - uniq.begin())];
    }
    return out;
}

// A class gets bytes in proportion to its layers' total packed bytes. Dividing by the
// class's block size cancels it out, leaving this exact floor block count (overflow-safe).
inline int host_tier_class_blocks(size_t bytes, size_t class_layers, size_t layer_bytes_sum) {
    if (!bytes || !class_layers || !layer_bytes_sum) return 0;
    const size_t q = bytes / layer_bytes_sum;
    const size_t r = bytes % layer_bytes_sum;
    const size_t max_i = size_t(std::numeric_limits<int>::max());
    if (q > max_i / class_layers) return std::numeric_limits<int>::max();
    const size_t hi = q * class_layers;
    size_t lo = 0;
    if (class_layers <= std::numeric_limits<size_t>::max() / std::max<size_t>(1u, r)) {
        lo = (r * class_layers) / layer_bytes_sum;
    } else {
        // Portable binary mul-div for (r * class_layers) / layer_bytes_sum without 128-bit integers.
        size_t acc = 0, quot = 0, a = r, b = class_layers;
        while (b > 0) {
            if (b & 1u) {
                if (acc >= layer_bytes_sum - a) {
                    acc -= (layer_bytes_sum - a);
                    ++quot;
                } else {
                    acc += a;
                }
            }
            if (a >= layer_bytes_sum - a) {
                a -= (layer_bytes_sum - a);
                quot += (b >> 1);
            } else {
                a += a;
            }
            b >>= 1;
        }
        lo = quot;
    }
    return (lo >= max_i || hi >= max_i - lo) ? std::numeric_limits<int>::max() : int(hi + lo);
}

// Distribute `bytes` across distinct size classes `sizes[k]` (with weight `counts[k]` each) proportionally,
// clamping any class with a positive `caps[k]` (e.g. ceil(class_deficit / target_chunks)) via water-filling
// so small classes cannot waste blocks beyond their total deficit, then pack leftover slack with
// largest-remainder deficit so multi-class chunks do not waste ~1 block/class.
inline std::vector<int> host_tier_pack_class_blocks(size_t bytes, const std::vector<size_t> & sizes,
                                                    const std::vector<size_t> & counts,
                                                    const std::vector<int> & caps = {}) {
    std::vector<int> blocks(sizes.size(), 0);
    if (!bytes || sizes.empty() || sizes.size() != counts.size()) return blocks;
    std::vector<uint8_t> active(sizes.size(), 0u);
    for (size_t k = 0; k < sizes.size(); ++k) {
        if (sizes[k] > 0 && counts[k] > 0) active[k] = 1u;
    }
    auto cap_of = [&](size_t k) noexcept -> int {
        return (k < caps.size() && caps[k] > 0) ? caps[k] : std::numeric_limits<int>::max();
    };
    size_t rem = bytes;
    for (;;) {
        size_t wsum = 0;
        for (size_t k = 0; k < sizes.size(); ++k) {
            if (!active[k]) continue;
            if (sizes[k] > std::numeric_limits<size_t>::max() / counts[k] ||
                wsum > std::numeric_limits<size_t>::max() - sizes[k] * counts[k]) {
                return blocks;
            }
            wsum += sizes[k] * counts[k];
        }
        if (!wsum) return blocks;
        const size_t pass_bytes = rem;
        bool capped_any = false;
        for (size_t k = 0; k < sizes.size(); ++k) {
            if (!active[k]) continue;
            const int target = host_tier_class_blocks(pass_bytes, counts[k], wsum);
            const int cap = cap_of(k);
            if (target >= cap) {
                const int fit = int(std::min<size_t>(size_t(cap), rem / sizes[k]));
                blocks[k] = fit;
                rem -= size_t(fit) * sizes[k];
                active[k] = 0u;
                capped_any = true;
            }
        }
        if (!capped_any) {
            for (size_t k = 0; k < sizes.size(); ++k) {
                if (!active[k]) continue;
                const int fit = host_tier_class_blocks(pass_bytes, counts[k], wsum);
                blocks[k] = fit;
                rem -= size_t(fit) * sizes[k];
            }
            break;
        }
    }
    // Maximizing per-weight deficit (pass_bytes / wsum - blocks[k] / counts[k]) is identical to minimizing
    // blocks[k] / counts[k] across remaining active uncapped classes.
    for (;;) {
        size_t best = sizes.size();
        double best_ratio = 0.0;
        for (size_t k = 0; k < sizes.size(); ++k) {
            if (!active[k] || sizes[k] > rem || blocks[k] >= cap_of(k)) continue;
            const double ratio = double(blocks[k]) / double(counts[k]);
            if (best == sizes.size() || ratio < best_ratio) {
                best = k;
                best_ratio = ratio;
            }
        }
        if (best == sizes.size()) break;
        ++blocks[best];
        rem -= sizes[best];
    }
    return blocks;
}

// Base memory split over the size classes by bytes, but no class below `floor_blocks` (one layer's experts: a layer call can
// miss them all) when `bytes` holds that many of each. Without the floor a class of few layers got too few blocks for a miss.
inline std::vector<int> host_tier_base_class_blocks(size_t bytes, const std::vector<size_t> & sizes,
                                                    std::vector<size_t> counts, int floor_blocks) {
    auto even = host_tier_pack_class_blocks(bytes, sizes, counts);
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t fb = size_t(std::max(0, floor_blocks));
    size_t floors = 0;
    for (size_t k = 0; k < sizes.size() && k < counts.size(); ++k) {
        if (!counts[k] || !sizes[k] || !fb) continue;
        if (sizes[k] > max_sz / fb) return even;
        const size_t need = sizes[k] * fb;
        if (floors > max_sz - need) return even;
        floors += need;
    }
    if (floors > bytes) return even;
    std::vector<int> fixed(even.size(), 0);
    for (size_t k = 0; k < even.size(); ) {  // a class raised to the floor leaves less for the others: look again from the first
        if (!counts[k] || even[k] >= floor_blocks) { ++k; continue; }
        fixed[k] = floor_blocks; counts[k] = 0; bytes -= sizes[k] * size_t(floor_blocks);
        even = host_tier_pack_class_blocks(bytes, sizes, counts); k = 0;
    }
    for (size_t k = 0; k < even.size(); ++k) even[k] += fixed[k];
    return even;
}

// Count how many pointers starting at ptrs[0] lie contiguously `stride` bytes apart (0 when n == 0 or ptrs[0] == nullptr).
inline size_t contiguous_ptr_run(const char * const * ptrs, size_t n, size_t stride) noexcept {
    if (!n || !ptrs || !ptrs[0]) return 0;
    size_t run = 1;
    while (run < n && ptrs[run] == ptrs[run - 1] + stride) ++run;
    return run;
}

// Pack one chunk's blocks across size classes for a base+chunk tier without per-layer VRAM deficits.
// Weights and caps follow each class's remaining uncached experts (`counts[k] * experts - base_blocks[k]`) over
// `target_chunks`, so a small class lifted to its per-layer floor in the base cannot waste chunk blocks past its
// total experts while leaving larger classes short.
inline std::vector<int> host_tier_plan_chunk_blocks(size_t chunk_bytes, const std::vector<size_t> & sizes,
                                                    const std::vector<size_t> & counts,
                                                    const std::vector<int> & base_blocks, int experts,
                                                    int target_chunks) {
    if (!chunk_bytes || sizes.empty() || sizes.size() != counts.size() || sizes.size() != base_blocks.size() ||
        experts <= 0 || target_chunks <= 0) {
        return host_tier_pack_class_blocks(chunk_bytes, sizes, counts);
    }
    std::vector<size_t> rem(sizes.size(), 0);
    std::vector<int> caps(sizes.size(), 0);
    bool any_rem = false;
    for (size_t k = 0; k < sizes.size(); ++k) {
        if (!counts[k] || !sizes[k]) continue;
        if (counts[k] > std::numeric_limits<size_t>::max() / size_t(experts)) {
            return host_tier_pack_class_blocks(chunk_bytes, sizes, counts);
        }
        const size_t total = counts[k] * size_t(experts);
        const size_t base = base_blocks[k] > 0 ? size_t(base_blocks[k]) : 0u;
        if (total <= base) continue;
        rem[k] = total - base;
        any_rem = true;
        const size_t c = 1u + (rem[k] - 1u) / size_t(target_chunks);
        caps[k] = int(std::min<size_t>(c, size_t(std::numeric_limits<int>::max())));
    }
    if (!any_rem) return std::vector<int>(sizes.size(), 0);
    return host_tier_pack_class_blocks(chunk_bytes, sizes, rem, caps);
}

// When the caller's budget intends to hold every expert across base + `target_chunks` chunks, raise `base_bytes`
// slightly (never above `max_base_bytes`, and at most one chunk) to absorb multi-class chunk packing slack so
// every size class reaches 100% expert coverage instead of leaving a handful of experts uncached.
inline size_t host_tier_full_base_bytes(size_t base_bytes, size_t max_base_bytes, size_t chunk_bytes, int target_chunks,
                                        const std::vector<size_t> & sizes, const std::vector<size_t> & counts,
                                        int experts, int base_floor_override = -1) {
    if (!chunk_bytes || target_chunks <= 0 || sizes.size() <= 1 || sizes.size() != counts.size() || experts <= 0 ||
        max_base_bytes <= base_bytes) {
        return base_bytes;
    }
    const int base_floor = base_floor_override >= 0 ? base_floor_override : experts;
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t cap = std::min(max_base_bytes, base_bytes <= max_sz - chunk_bytes
                                                    ? base_bytes + chunk_bytes
                                                    : max_base_bytes);
    auto shortage = [&](size_t b, size_t & miss) -> bool {
        const auto bb = host_tier_base_class_blocks(b, sizes, counts, base_floor);
        const auto cb = host_tier_plan_chunk_blocks(chunk_bytes, sizes, counts, bb, experts, target_chunks);
        miss = 0;
        for (size_t k = 0; k < sizes.size(); ++k) {
            if (!counts[k] || !sizes[k]) continue;
            if (counts[k] > max_sz / size_t(experts)) return false;
            const size_t total = counts[k] * size_t(experts);
            const size_t c_bk = size_t(std::max(0, cb[k]));
            if (c_bk > max_sz / size_t(target_chunks)) return false;
            const size_t chunk_have = size_t(target_chunks) * c_bk;
            const size_t b_bk = size_t(std::max(0, bb[k]));
            if (b_bk > max_sz - chunk_have) return false;
            const size_t have = b_bk + chunk_have;
            if (total > have) {
                const size_t rem_blocks = total - have;
                if (rem_blocks > max_sz / sizes[k]) return false;
                const size_t rem_bytes = rem_blocks * sizes[k];
                if (miss > max_sz - rem_bytes) return false;
                miss += rem_bytes;
            }
        }
        return true;
    };
    size_t best_b = base_bytes;
    size_t best_miss = 0;
    if (!shortage(base_bytes, best_miss)) return base_bytes;
    if (!best_miss) return best_b;
    size_t cur = base_bytes;
    size_t cur_miss = best_miss;
    for (int step = 0; step < 6 && best_miss > 0 && cur < cap; ++step) {
        const size_t add = cur_miss;
        if (!add) break;
        const size_t next = (add >= cap - cur) ? cap : cur + add;
        if (next == cur) break;
        cur = next;
        if (!shortage(cur, cur_miss)) return base_bytes;
        if (cur_miss < best_miss) {
            best_miss = cur_miss;
            best_b = cur;
        }
        if (cur == cap) break;
    }
    return best_b;
}

struct HostTierTrimResult {
    size_t chunk_bytes = 0;
    int elastic_chunks = 0;
    size_t want_bytes = 0;
    bool trimmed = false;
};

// Trim dead tail slack from an elastic chunk size (aligned up to `align_bytes`, e.g. 2 MiB THP or 4 KiB).
// When all classes already hit their deficit caps (`all_capped`), preserves `elastic_chunks` so trimmed
// chunks actually reduce pinned RAM rather than inflating chunk count past 100% coverage; otherwise
// converts reclaimed tail bytes into extra full chunks up to `max_needed_chunks` within `want_bytes`.
inline HostTierTrimResult host_tier_trim_chunk_plan(size_t chunk_bytes, int elastic_chunks, size_t want_bytes,
                                                    size_t packed_bytes, size_t max_slot_bytes, size_t align_bytes,
                                                    bool all_capped, int max_needed_chunks = 0) noexcept {
    HostTierTrimResult out{chunk_bytes, elastic_chunks, want_bytes, false};
    if (!chunk_bytes || elastic_chunks <= 0 || !packed_bytes || !max_slot_bytes) return out;
    const size_t align = std::max<size_t>(1u, align_bytes);
    if (packed_bytes > std::numeric_limits<size_t>::max() - (align - 1u)) return out;
    const size_t trimmed_b = ((packed_bytes + align - 1u) / align) * align;
    if (trimmed_b < max_slot_bytes || trimmed_b >= chunk_bytes) return out;
    int new_elastic = elastic_chunks;
    if (!all_capped) {
        const size_t raw_el = want_bytes / trimmed_b;
        int budget_el = int(std::min<size_t>(raw_el, size_t(std::numeric_limits<int>::max())));
        if (max_needed_chunks > 0) budget_el = std::min(budget_el, max_needed_chunks);
        new_elastic = std::max(elastic_chunks, budget_el);
    }
    out.chunk_bytes = trimmed_b;
    out.elastic_chunks = new_elastic;
    out.want_bytes = size_t(new_elastic) * trimmed_b;
    out.trimmed = true;
    return out;
}

namespace detail {
// C++17 std::type_identity_t: CUDA sources include this header as C++17; keeps Pack deduced from pack only.
template <class T> struct host_tier_identity { using type = T; };
struct HostTierAcceptTrim {
    constexpr bool operator()(const HostTierTrimResult &) const noexcept { return true; }
};
}  // namespace detail

// Try trimming dead tail bytes (2 MiB THP or 4 KiB aligned) from an elastic chunk plan and verify
// by re-packing that no size class loses blocks, total blocks do not shrink, min viable chunks fit,
// total planned bytes do not exceed `want_bytes`, and optional caller predicate `accept_fn` holds.
template <class Pack, class PackFn, class AcceptFn = detail::HostTierAcceptTrim>
inline bool host_tier_try_trim_chunks(size_t & chunk_bytes, int & elastic_chunks, size_t & want_bytes,
                                      const Pack & pack, typename detail::host_tier_identity<Pack>::type * pack_out, int * min_viable_out,
                                      size_t max_slot_bytes, size_t min_total_blocks, size_t min_class_blocks,
                                      PackFn && pack_fn, AcceptFn && accept_fn = {}) {
    const size_t trim_align = (pack.packed_bytes >= size_t(kHostThpPageBytes)) ? size_t(kHostThpPageBytes) : size_t(4096);
    const auto tr = host_tier_trim_chunk_plan(
        chunk_bytes, elastic_chunks, want_bytes,
        pack.packed_bytes, max_slot_bytes, trim_align, pack.all_capped, pack.max_needed_chunks);
    if (!tr.trimmed || tr.want_bytes > want_bytes) return false;
    Pack tp_chk = pack_fn(tr.chunk_bytes);
    if (tp_chk.total_blocks < pack.total_blocks || tp_chk.per_class.size() != pack.per_class.size()) return false;
    for (size_t k = 0; k < pack.per_class.size(); ++k) {
        if (tp_chk.per_class[k] < pack.per_class[k]) return false;
    }
    const int trim_min = host_tier_min_chunks_for_classes(
        min_total_blocks, size_t(tp_chk.total_blocks),
        tp_chk.per_class, tp_chk.class_expert_counts, min_class_blocks);
    if (trim_min > tr.elastic_chunks) return false;
    if (!accept_fn(tr)) return false;
    chunk_bytes = tr.chunk_bytes;
    elastic_chunks = tr.elastic_chunks;
    want_bytes = tr.want_bytes;
    if (pack_out) *pack_out = std::move(tp_chk);
    if (min_viable_out) *min_viable_out = trim_min;
    return true;
}

// Per-expert size-class plan for HostExpertTier when mixed-width/mixed-code layers carry SizedSlots.
// Falls back to uniform-per-layer grouping when `layer_sized` is empty or has no non-null entries.
struct HostTierExpertClasses {
    bool per_expert = false;
    std::vector<uint8_t> layer_compact;               // [layers] 1 iff layer l stores compact per-expert SizedSlots blocks
    std::vector<size_t> sizes;                        // [n_classes] backing block byte size per class
    std::vector<size_t> layer_counts;                 // [n_classes] distinct layers with experts in class k
    std::vector<size_t> expert_counts;                // [n_classes] total (layer, expert) pairs in class k
    std::vector<int> layer_class_of;                  // [layers] class index when !per_expert (or -1)
    std::vector<int16_t> expert_class_of;             // [layers * experts] class index when per_expert (or -1)
    std::vector<uint32_t> expert_bytes;               // [layers * experts] exact compact payload bytes when per_expert
    std::vector<std::vector<int>> layer_classes;      // [layers] distinct class indices used by layer l
    std::vector<std::vector<int>> layer_class_counts; // [layers][n_classes] expert count of layer l in class k
};

inline HostTierExpertClasses host_tier_build_expert_classes(
    int layers, int experts, const std::vector<size_t> & layer_bytes,
    const std::vector<std::shared_ptr<const SizedSlots>> & layer_sized = {},
    double max_class_ratio = 1.0) {
    HostTierExpertClasses out;
    out.layer_compact.assign(layer_bytes.size(), 0u);
    out.layer_class_of.assign(layer_bytes.size(), -1);
    const bool coalesce = std::isfinite(max_class_ratio) && max_class_ratio > 1.0;
    bool any_sized = (experts > 0 && int(layer_bytes.size()) == layers && layer_sized.size() == layer_bytes.size());
    if (any_sized) {
        any_sized = false;
        for (size_t l = 0; l < layer_bytes.size(); ++l) {
            if (layer_bytes[l] && layer_sized[l] && layer_sized[l]->experts_count() == experts) {
                any_sized = true;
                break;
            }
        }
    }
    if (!any_sized) {
        const std::vector<size_t> coalesced =
            coalesce ? host_tier_coalesce_size_classes(layer_bytes, max_class_ratio) : std::vector<size_t>{};
        const std::vector<size_t> & eff = coalesce ? coalesced : layer_bytes;
        for (size_t l = 0; l < eff.size(); ++l) {
            const size_t b = eff[l];
            if (!b) continue;
            auto it = std::find(out.sizes.begin(), out.sizes.end(), b);
            if (it == out.sizes.end()) {
                out.sizes.push_back(b);
                out.layer_counts.push_back(0);
                out.expert_counts.push_back(0);
                it = out.sizes.end() - 1;
            }
            const size_t k = size_t(it - out.sizes.begin());
            out.layer_class_of[l] = int(k);
            ++out.layer_counts[k];
            out.expert_counts[k] += size_t(std::max(0, experts));
        }
        return out;
    }

    out.per_expert = true;
    const size_t total_slots = size_t(layers) * size_t(experts);
    out.expert_class_of.assign(total_slots, int16_t(-1));
    out.expert_bytes.assign(total_slots, 0u);
    std::vector<std::pair<size_t, size_t>> freq;  // (exact_bytes, count)
    size_t total_active = 0;
    for (int l = 0; l < layers; ++l) {
        const size_t lb = layer_bytes[size_t(l)];
        if (!lb) continue;
        const auto & sz = layer_sized[size_t(l)];
        const bool use_sz = sz && sz->experts_count() == experts;
        out.layer_compact[size_t(l)] = use_sz ? 1u : 0u;
        for (int e = 0; e < experts; ++e) {
            const size_t b = use_sz ? SizedSlots::total(sz->of(e)) : lb;
            if (!b || b > size_t(std::numeric_limits<uint32_t>::max()))
                throw std::invalid_argument("host tier: invalid per-expert block byte size");
            out.expert_bytes[size_t(l) * size_t(experts) + size_t(e)] = uint32_t(b);
            ++total_active;
            auto it = std::find_if(freq.begin(), freq.end(), [b](const auto & kv) { return kv.first == b; });
            if (it == freq.end()) freq.push_back({b, 1u});
            else ++it->second;
        }
    }
    if (freq.empty()) return out;
    std::sort(freq.begin(), freq.end(), [](const auto & a, const auto & b) { return a.first > b.first; });

    struct Bucket { size_t cap = 0; size_t count = 0; };
    std::vector<Bucket> buckets;
    for (const auto & [sz, cnt] : freq) {
        if (buckets.empty() || (coalesce ? (double(buckets.back().cap) > double(sz) * max_class_ratio)
                                         : (buckets.back().cap != sz))) {
            buckets.push_back({sz, cnt});
        } else {
            buckets.back().count += cnt;
        }
    }
    if (coalesce && buckets.size() > 1) {
        const size_t min_exps = total_active / 24u;
        for (size_t k = buckets.size() - 1; k > 0; --k) {
            if (buckets[k].count < min_exps) {
                buckets[k - 1].count += buckets[k].count;
                buckets.erase(buckets.begin() + ptrdiff_t(k));
            }
        }
        while (buckets.size() > 1 && buckets[0].count < min_exps) {
            buckets[0].count += buckets[1].count;
            buckets.erase(buckets.begin() + 1);
        }
    }
    constexpr size_t kMaxPerExpertClasses = 126u;  // 7-bit class tag in non-negative int block handle
    while (buckets.size() > kMaxPerExpertClasses) {
        size_t best = 1;
        double best_r = double(buckets[0].cap) / double(buckets[1].cap);
        for (size_t k = 2; k < buckets.size(); ++k) {
            const double r = double(buckets[k - 1].cap) / double(buckets[k].cap);
            if (r < best_r) { best = k; best_r = r; }
        }
        buckets[best - 1].count += buckets[best].count;
        buckets.erase(buckets.begin() + ptrdiff_t(best));
    }

    const size_t nc = buckets.size();
    out.sizes.resize(nc);
    for (size_t k = 0; k < nc; ++k) out.sizes[k] = buckets[k].cap;
    out.layer_counts.assign(nc, 0u);
    out.expert_counts.assign(nc, 0u);
    out.layer_classes.resize(size_t(layers));
    out.layer_class_counts.assign(size_t(layers), std::vector<int>(nc, 0));

    for (int l = 0; l < layers; ++l) {
        if (!layer_bytes[size_t(l)]) continue;
        for (int e = 0; e < experts; ++e) {
            const size_t idx = size_t(l) * size_t(experts) + size_t(e);
            const size_t b = out.expert_bytes[idx];
            // Pick the smallest-cap bucket >= b (buckets are strictly descending by cap).
            size_t pick = 0;
            while (pick + 1 < nc && out.sizes[pick + 1] >= b) ++pick;
            out.expert_class_of[idx] = int16_t(pick);
            ++out.expert_counts[pick];
            ++out.layer_class_counts[size_t(l)][pick];
        }
        for (size_t k = 0; k < nc; ++k) {
            if (out.layer_class_counts[size_t(l)][k] > 0) {
                out.layer_classes[size_t(l)].push_back(int(k));
                ++out.layer_counts[k];
            }
        }
        if (!out.layer_classes[size_t(l)].empty()) out.layer_class_of[size_t(l)] = out.layer_classes[size_t(l)][0];
    }
    return out;
}

inline std::vector<size_t> host_tier_expert_class_weights(
    const HostTierExpertClasses & ec, const std::vector<size_t> & layer_bytes,
    int experts_per_layer, const std::vector<int> & layer_vram_slots) {
    const size_t nc = ec.sizes.size();
    const bool has_deficit = (experts_per_layer > 0 && layer_vram_slots.size() == layer_bytes.size());
    if (!ec.per_expert) {
        if (!has_deficit) return ec.layer_counts;
        std::vector<size_t> w(nc, 0);
        for (size_t l = 0; l < layer_bytes.size(); ++l) {
            if (ec.layer_class_of[l] < 0) continue;
            const int res = std::clamp(layer_vram_slots[l], 0, experts_per_layer);
            w[size_t(ec.layer_class_of[l])] += size_t(std::max(1, experts_per_layer - res));
        }
        return w;
    }
    if (!has_deficit) return ec.expert_counts;
    std::vector<size_t> w(nc, 0);
    for (size_t l = 0; l < layer_bytes.size(); ++l) {
        if (!layer_bytes[l] || l >= ec.layer_classes.size()) continue;
        const int res = std::clamp(layer_vram_slots[l], 0, experts_per_layer);
        const uint64_t def = uint64_t(std::max(1, experts_per_layer - res));
        for (int ci : ec.layer_classes[l]) {
            const uint64_t cnt = uint64_t(ec.layer_class_counts[l][size_t(ci)]);
            const uint64_t scaled = (cnt * def + uint64_t(experts_per_layer) / 2u) / uint64_t(experts_per_layer);
            w[size_t(ci)] += size_t(std::max<uint64_t>(1u, scaled));
        }
    }
    return w;
}

// Per-class block caps inside one chunk for deficit-weighted multi-class packing (shared by
// HostExpertTier::pack_chunk / constructor and coordinated multi-GPU split planners).
// Floors effective deficit at min(32, class_expert_count) blocks so tiny-deficit classes do not cap to
// 1 block/chunk and fail downstream minimum-block checks without inflating small outlier classes beyond
// their total expert population.
inline std::vector<int> host_tier_deficit_class_caps(const std::vector<size_t> & def_weights,
                                                     const std::vector<size_t> & expert_counts,
                                                     bool has_deficit,
                                                     int target_chunks) {
    if (target_chunks <= 0 || !has_deficit || def_weights.size() <= 1) return {};
    constexpr size_t kMinClassBlocksFloor = 32u;
    std::vector<int> caps(def_weights.size(), 0);
    for (size_t k = 0; k < def_weights.size(); ++k) {
        if (!def_weights[k]) continue;
        const size_t pop = (k < expert_counts.size()) ? expert_counts[k] : 0u;
        const size_t floor_k = (pop > 0u) ? std::min(kMinClassBlocksFloor, pop) : kMinClassBlocksFloor;
        const size_t eff_def = std::max(def_weights[k], floor_k);
        const size_t c = 1u + (eff_def - 1u) / size_t(target_chunks);
        caps[k] = int(std::min<size_t>(c, size_t(std::numeric_limits<int>::max())));
    }
    return caps;
}

// Multi-GPU single-host elastic chunk metadata headroom (+50%, capped at full rank coverage) so
// closed-loop cross-rank rebalancing can shift chunks between ranks without growing pinned RAM.
inline int host_tier_elastic_meta_chunks(int elastic_chunks, int local_ranks, int world_ranks,
                                         size_t chunk_bytes, int blocks_per_chunk,
                                         const std::vector<size_t> & layer_bytes, int experts_per_layer,
                                         int min_full_chunks = 0) noexcept {
    if (elastic_chunks <= 0 || local_ranks <= 1 || local_ranks != world_ranks || !chunk_bytes || experts_per_layer <= 0)
        return elastic_chunks;
    const size_t bpc = size_t(std::max(1, blocks_per_chunk));
    size_t total_blocks = 0;
    for (size_t sb : layer_bytes) {
        if (sb) total_blocks += size_t(experts_per_layer);
    }
    if (!total_blocks) return elastic_chunks;
    const size_t full_chunks = (total_blocks + bpc - 1u) / bpc;
    int full_i = int(std::min<size_t>(full_chunks, size_t(std::numeric_limits<int>::max())));
    if (min_full_chunks > full_i) full_i = min_full_chunks;
    const int grown = std::min(full_i, (elastic_chunks * 3) / 2);
    return std::max(elastic_chunks, grown);
}

namespace detail {

// Water-fill `pool` bytes across active ranks in `room_b` using finite weights `w` (normalized to avoid
// +inf sum overflow). Returns per-rank byte allocations <= room_b[r] with sum <= pool.
inline std::vector<size_t> host_tier_waterfill_bytes(size_t pool, const std::vector<size_t> & room_b,
                                                     const std::vector<double> & w,
                                                     const std::vector<uint8_t> & eligible) {
    const size_t n = room_b.size();
    std::vector<size_t> out(n, 0u);
    if (!n || !pool || w.size() != n || eligible.size() != n) return out;

    std::vector<uint8_t> active(n, 0u);
    double max_w = 0.0;
    for (size_t r = 0; r < n; ++r) {
        if (eligible[r] && room_b[r] > 0 && std::isfinite(w[r]) && w[r] > 0.0) {
            active[r] = 1u;
            max_w = std::max(max_w, w[r]);
        }
    }
    if (!(max_w > 0.0)) return out;

    std::vector<double> nw(n, 0.0);
    for (size_t r = 0; r < n; ++r)
        if (active[r]) nw[r] = w[r] / max_w;

    while (pool > 0) {
        double wsum = 0.0;
        for (size_t r = 0; r < n; ++r)
            if (active[r]) wsum += nw[r];
        if (!(wsum > 0.0) || !std::isfinite(wsum)) break;
        bool capped_any = false;
        const size_t pass_pool = pool;
        for (size_t r = 0; r < n; ++r) {
            if (!active[r]) continue;
            const double ideal = double(pass_pool) * (nw[r] / wsum);
            if (ideal >= double(room_b[r])) {
                const size_t take = std::min(room_b[r], pool);
                out[r] = take;
                pool -= take;
                active[r] = 0u;
                capped_any = true;
            }
        }
        if (!capped_any) {
            size_t rem = pool;
            for (size_t r = 0; r < n; ++r) {
                if (!active[r]) continue;
                const double ideal = double(pass_pool) * (nw[r] / wsum);
                const size_t take = std::min({room_b[r], rem, size_t(std::max(0.0, ideal))});
                out[r] = take;
                rem -= take;
            }
            break;
        }
    }
    return out;
}

}  // namespace detail

// Allocate whole rank-aligned chunks across ranks within `usable_bytes` (supports heterogeneous per-rank
// `chunk_b[r]`): guarantees `alloc[r] == ch[r] * chunk_b[r]`, `ch[r] == 0 || ch[r] >= min_ch[r]`,
// `ch[r] <= cap_ch[r]`, and `sum(alloc) <= usable_bytes`. Excludes individually unaffordable ranks
// (`min_ch[r] * chunk_b[r] > usable_bytes`) before allocation.
inline std::vector<size_t> host_tier_waterfill_ranked_chunks(
    size_t usable_bytes, const std::vector<size_t> & chunk_b,
    const std::vector<size_t> & min_ch, const std::vector<size_t> & need_ch,
    const std::vector<size_t> & cap_ch, const std::vector<double> & weights = {}) {
    const size_t n = chunk_b.size();
    std::vector<size_t> alloc(n, 0u);
    if (!n || !usable_bytes || min_ch.size() != n || need_ch.size() != n || cap_ch.size() != n) return alloc;

    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    auto sat_add = [](size_t a, size_t b) noexcept { return (b > kMax - a) ? kMax : (a + b); };
    auto sat_mul = [](size_t a, size_t b) noexcept {
        return (!a || !b) ? 0u : ((a > kMax / b) ? kMax : (a * b));
    };

    std::vector<size_t> eff_min(n, 0u), eff_need(n, 0u), eff_cap(n, 0u);
    size_t sum_need_b = 0;
    bool need_fits = true;
    for (size_t r = 0; r < n; ++r) {
        if (!chunk_b[r] || cap_ch[r] == 0) continue;
        const size_t max_aff = usable_bytes / chunk_b[r];
        const size_t mc = std::max<size_t>(1u, min_ch[r]);
        if (mc > cap_ch[r] || mc > max_aff) continue;
        eff_min[r] = mc;
        eff_cap[r] = std::min(cap_ch[r], max_aff);
        if (need_ch[r] > 0) {
            if (need_ch[r] > max_aff) {
                eff_need[r] = eff_cap[r];
                need_fits = false;
            } else {
                eff_need[r] = std::clamp(need_ch[r], mc, eff_cap[r]);
                const size_t nb = eff_need[r] * chunk_b[r];
                if (sum_need_b > usable_bytes - nb) need_fits = false;
                else sum_need_b += nb;
            }
        }
    }

    auto apply_grants_and_topup = [&](std::vector<size_t> & ch, size_t & rem,
                                      const std::vector<size_t> & lim_ch,
                                      const std::vector<size_t> & grants,
                                      const std::vector<uint8_t> & active) {
        std::vector<size_t> target_b(n, 0u);
        for (size_t r = 0; r < n; ++r) {
            if (!active[r]) continue;
            const size_t base_b = ch[r] * chunk_b[r];
            const size_t add = std::min(lim_ch[r] - ch[r], grants[r] / chunk_b[r]);
            ch[r] += add;
            rem -= add * chunk_b[r];
            target_b[r] = sat_add(base_b, grants[r]);
        }
        for (;;) {
            size_t best = n;
            double best_gap = -1.0;
            for (size_t r = 0; r < n; ++r) {
                if (!active[r] || !chunk_b[r] || ch[r] >= lim_ch[r]) continue;
                const size_t step = (ch[r] == 0) ? eff_min[r] : 1u;
                if (step > lim_ch[r] - ch[r] || step > rem / chunk_b[r]) continue;
                const size_t cost = step * chunk_b[r];
                const size_t cur_b = ch[r] * chunk_b[r];
                const double gap = (target_b[r] > cur_b)
                                       ? (1.0 + double(target_b[r] - cur_b) / double(cost))
                                       : (1.0 / double(ch[r] + step));
                if (best == n || gap > best_gap) {
                    best = r;
                    best_gap = gap;
                }
            }
            if (best == n) break;
            const size_t step = (ch[best] == 0) ? eff_min[best] : 1u;
            ch[best] += step;
            rem -= step * chunk_b[best];
        }
    };

    std::vector<size_t> ch(n, 0u);
    if (need_fits) {
        ch = eff_need;
        size_t rem = usable_bytes - sum_need_b;
        std::vector<uint8_t> active(n, 0u);
        for (size_t r = 0; r < n; ++r)
            if (eff_cap[r] > ch[r]) active[r] = 1u;

        for (;;) {
            std::vector<size_t> slack_b(n, 0u);
            std::vector<double> sw(n, 0.0);
            bool any = false;
            for (size_t r = 0; r < n; ++r) {
                if (!active[r] || eff_cap[r] <= ch[r]) continue;
                slack_b[r] = sat_mul(eff_cap[r] - ch[r], chunk_b[r]);
                sw[r] = double(slack_b[r]);
                any = true;
            }
            if (!any || rem == 0) break;
            const auto grants = detail::host_tier_waterfill_bytes(rem, slack_b, sw, active);
            bool dropped = false;
            for (size_t r = 0; r < n; ++r) {
                if (!active[r] || ch[r] > 0) continue;
                if (grants[r] / chunk_b[r] < eff_min[r]) {
                    active[r] = 0u;
                    dropped = true;
                }
            }
            if (dropped) continue;
            apply_grants_and_topup(ch, rem, eff_cap, grants, active);
            break;
        }
    } else {
        std::vector<uint8_t> active(n, 0u);
        std::vector<size_t> need_b(n, 0u);
        std::vector<double> w(n, 0.0);
        for (size_t r = 0; r < n; ++r) {
            if (eff_need[r] == 0) continue;
            active[r] = 1u;
            need_b[r] = sat_mul(eff_need[r], chunk_b[r]);
            const bool has_w = (r < weights.size() && std::isfinite(weights[r]) && weights[r] > 0.0);
            w[r] = has_w ? weights[r] : double(need_b[r]);
        }
        for (;;) {
            ch.assign(n, 0u);
            size_t n_act = 0;
            for (size_t r = 0; r < n; ++r) n_act += active[r];
            if (!n_act) break;

            const auto grants = detail::host_tier_waterfill_bytes(usable_bytes, need_b, w, active);
            size_t rem = usable_bytes;
            apply_grants_and_topup(ch, rem, eff_need, grants, active);

            bool any_sub_min = false;
            size_t sum_min_b = 0;
            bool min_fits = true;
            for (size_t r = 0; r < n; ++r) {
                if (!active[r]) continue;
                if (ch[r] < eff_min[r]) any_sub_min = true;
                const size_t mb = sat_mul(eff_min[r], chunk_b[r]);
                if (mb > usable_bytes || sum_min_b > usable_bytes - mb) min_fits = false;
                else sum_min_b += mb;
            }
            if (!any_sub_min) break;
            if (min_fits) {
                ch.assign(n, 0u);
                std::vector<size_t> extra_b(n, 0u);
                for (size_t r = 0; r < n; ++r) {
                    if (!active[r]) continue;
                    ch[r] = eff_min[r];
                    extra_b[r] = sat_mul(eff_need[r] - eff_min[r], chunk_b[r]);
                }
                size_t extra_rem = usable_bytes - sum_min_b;
                const auto extra_g = detail::host_tier_waterfill_bytes(extra_rem, extra_b, w, active);
                apply_grants_and_topup(ch, extra_rem, eff_need, extra_g, active);
                break;
            }
            size_t victim = n;
            for (size_t r = 0; r < n; ++r) {
                if (!active[r]) continue;
                if (victim == n || w[r] <= w[victim]) victim = r;
            }
            if (victim == n) {
                ch.assign(n, 0u);
                break;
            }
            active[victim] = 0u;
        }
    }

    for (size_t r = 0; r < n; ++r) alloc[r] = ch[r] * chunk_b[r];
    return alloc;
}

}  // namespace tqllm
