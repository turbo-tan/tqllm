#pragma once
// Host RAM expert-tier sizing, budget, and page-cache policy helpers shared across MoE engines
// (DeepSeek-V4.1, NemoChonk). Pure host-side planning logic (no CUDA, no threads).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

// Parsed TQLLM_HOST_TIER environment variable shared across MoE engines (DeepSeek-V4.1, NemoChonk).
struct HostTierEnv {
    enum Mode { Auto, Off, CapGiB };
    Mode mode = Auto;
    size_t cap_bytes = 0;  // total host-wide cap when mode == CapGiB
};

inline HostTierEnv parse_host_tier_env(const char * val, const char * err_prefix = "tqllm") {
    HostTierEnv out{};
    if (!val) return out;
    std::string s(val);
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    s = s.substr(b, e - b);
    for (char & c : s)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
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
        const double clamped = std::min(gib, 4096.0);
        out.cap_bytes = static_cast<size_t>(std::ldexp(clamped, 30));
        return out;
    }
    throw std::invalid_argument(std::string(err_prefix) + ": invalid TQLLM_HOST_TIER='" + std::string(val) +
                                "' (expected auto, off, 0, or positive GiB)");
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

// Shared elastic pinned host expert-tier sizing policy (DeepSeek-V4.1, NemoChonk):
// - Disabled when TQLLM_HOST_TIER=off or in auto mode under WSL2.
// - Reserves clamp(host_total / 20, min_reserve, max_reserve) on in-RAM models, or clamp(9% of host_total,
//   min_reserve, max_reserve * 3) on oversized models (> host_total) with direct I/O when
//   oversized_memguard_reserve is true so post-load + lazy runtime allocations keep >= 14 GiB MemAvailable
//   safely above OS / memguard floors.
// - Caps host-wide pinned RAM in auto mode at <= 60 % (or <= oversized_dio_cap_pct % with direct I/O / 75 %
//   without when model tensors or routed experts exceed host_total).
// - Splits usable RAM proportionally to each rank's expert bytes/weight on single-node multi-GPU.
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
                                   bool oversized_memguard_reserve = true) {
    HostTierPlan plan{};
    plan.chunk_bytes = chunk_bytes;
    if (!chunk_bytes || env.mode == HostTierEnv::Off || (env.mode == HostTierEnv::Auto && wsl)) return plan;
    const bool oversized = host_total > 0 && (model_exceeds_ram || model_experts_bytes > host_total);
    if (oversized && direct_io_supported && oversized_memguard_reserve) {
        const size_t pct9 = (host_total / 100u) * 9u + ((host_total % 100u) * 9u) / 100u;
        const size_t hi_res = max_reserve <= std::numeric_limits<size_t>::max() / 3u
                                  ? max_reserve * 3u
                                  : std::numeric_limits<size_t>::max();
        plan.reserve_bytes = std::clamp(pct9, min_reserve, std::max(min_reserve, hi_res));
    } else {
        plan.reserve_bytes = host_total ? std::clamp(host_total / 20, min_reserve, max_reserve) : max_reserve;
    }
    if (!rank_experts_bytes || host_avail <= plan.reserve_bytes) return plan;
    size_t usable = host_avail - plan.reserve_bytes;
    if (env.mode == HostTierEnv::Auto && host_total > 0) {
        const size_t cap_pct = oversized ? (direct_io_supported ? oversized_dio_cap_pct : 75u) : 60u;
        const size_t cap_bytes = (host_total / 100u) * cap_pct + ((host_total % 100u) * cap_pct) / 100u;
        plan.host_cap_bytes = cap_bytes;
        usable = std::min(usable, cap_bytes);
    } else if (env.mode == HostTierEnv::CapGiB) {
        plan.host_cap_bytes = env.cap_bytes;
        usable = std::min(usable, env.cap_bytes);
    }
    const int loc = std::max(1, local_ranks);
    const int wrd = std::max(loc, world_ranks);
    size_t per_rank = usable / size_t(loc);
    if (loc > 1 && loc == wrd) {
        if (total_tier_weight > 0.0 && rank_tier_weight > 0.0) {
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

// A class gets bytes in proportion to its layers' total packed bytes. Dividing by the
// class's block size cancels it out, leaving this exact floor block count.
inline int host_tier_class_blocks(size_t bytes, size_t class_layers, size_t layer_bytes_sum) {
    return int(bytes / layer_bytes_sum * class_layers +
               (bytes % layer_bytes_sum) * class_layers / layer_bytes_sum);
}

// Distribute `bytes` across distinct size classes `sizes[k]` (with `counts[k]` layers each) proportionally,
// then pack leftover slack with largest-remainder deficit so multi-class chunks do not waste ~1 block/class.
inline std::vector<int> host_tier_pack_class_blocks(size_t bytes, const std::vector<size_t> & sizes,
                                                    const std::vector<size_t> & counts) {
    std::vector<int> blocks(sizes.size(), 0);
    if (!bytes || sizes.empty() || sizes.size() != counts.size()) return blocks;
    size_t layer_bytes_sum = 0;
    for (size_t k = 0; k < sizes.size(); ++k) layer_bytes_sum += sizes[k] * counts[k];
    if (!layer_bytes_sum) return blocks;
    size_t used = 0;
    for (size_t k = 0; k < sizes.size(); ++k) {
        if (!sizes[k] || !counts[k]) continue;
        blocks[k] = host_tier_class_blocks(bytes, counts[k], layer_bytes_sum);
        used += size_t(blocks[k]) * sizes[k];
    }
    size_t rem = bytes > used ? (bytes - used) : 0;
    for (;;) {
        size_t best = sizes.size();
        double best_deficit = -1e30;
        for (size_t k = 0; k < sizes.size(); ++k) {
            if (!sizes[k] || !counts[k] || sizes[k] > rem) continue;
            const double target_blocks = double(bytes) * double(counts[k]) / double(layer_bytes_sum);
            const double deficit = (target_blocks - double(blocks[k])) / double(counts[k]);
            if (best == sizes.size() || deficit > best_deficit) {
                best = k;
                best_deficit = deficit;
            }
        }
        if (best == sizes.size()) break;
        ++blocks[best];
        rem -= sizes[best];
    }
    return blocks;
}

}  // namespace tqllm
