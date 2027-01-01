#pragma once
// Coordinated single-host multi-GPU HostExpertTier budget planner and rebalance guard for NemoChonk.
// Pure CUDA-free arithmetic: builds each rank's exact backing size classes and packed chunk needs from
// gathered split VRAM budgets and layer ranges, then water-fills whole rank-aligned chunks across ranks
// so heterogeneous GPUs reach full coverage without starving peers or wasting fractional chunks.
#include "layer_split.hpp"
#include "nemochonk_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace tqllm {

// Per-MoE-layer metadata extracted once from GGUF for coordinated single-host HostTier planning.
struct NemoChonkSplitMoeMeta {
    std::vector<uint8_t> banked;         // 0 for all-F32 direct-VRAM MoE layers, 1 for banked MoE layers
    std::vector<uint8_t> bank_sized;     // 1 iff neither projection uses aux_stride (runtime SizedSlots VRAM bank eligible)
    std::vector<uint8_t> compact_sized;  // 1 iff both up/down are GGML_FITQ2_EXPS and bank_sized (per-expert SizedSlots)
    std::vector<uint8_t> fitq2;          // 1 iff either up/down is GGML_FITQ2_EXPS (rank-local coalescing)
    std::vector<uint8_t> x3;             // 1 iff either up/down is GGML_X3 (capped floor packing eligibility)
    std::vector<uint8_t> down_col;       // 0=not MXFP4 col-layout, 1=MXFP4 col-layout ineligible, 2=eligible
    std::vector<uint8_t> fast_fitq2;     // 1 iff AVX2 FITQ2 CPU-lane decode eligible on this host
    bool any_fitq2 = false;
    bool direct_io_ok = true;
    size_t model_total_bytes = 0;
    uint64_t layout_digest = 0;          // deterministic ordered digest of planner-relevant GGUF tensor metadata
};

namespace detail {

inline size_t split_ht_sat_add(size_t a, size_t b) noexcept {
    return (b > std::numeric_limits<size_t>::max() - a) ? std::numeric_limits<size_t>::max() : (a + b);
}

inline size_t split_ht_sat_mul(size_t a, size_t b) noexcept {
    if (!a || !b) return 0u;
    return (a > std::numeric_limits<size_t>::max() / b) ? std::numeric_limits<size_t>::max() : (a * b);
}

inline size_t split_ht_ceil_div(size_t num, size_t den) noexcept {
    return den ? (num / den + ((num % den) != 0u ? 1u : 0u)) : 0u;
}

// Water-fill `pool` bytes across active ranks in `room_b` using finite weights `w` (normalized to avoid
// +inf sum overflow). Returns per-rank byte allocations <= room_b[r] with sum <= pool.
inline std::vector<size_t> split_ht_waterfill_bytes(size_t pool, const std::vector<size_t> & room_b,
                                                    const std::vector<double> & w,
                                                    const std::vector<uint8_t> & eligible) {
    const size_t n = room_b.size();
    std::vector<size_t> out(n, 0u);
    if (!n || !pool) return out;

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

// Exact GDP verify-snapshot device VRAM per GDP layer (shared by runtime setup and split planner).
inline size_t nemochonk_gdp_verify_snapshot_bytes(const NemoChonkConfig & cfg, int verify_max) noexcept {
    if (verify_max <= 0 || cfg.gdp_n_head <= 0 || cfg.gdp_dk <= 0 || cfg.gdp_dv <= 0 || cfg.gdp_r <= 0) return 0u;
    const size_t conv_hist = cfg.gdp_conv_k > 1 ? size_t(cfg.gdp_conv_k - 1) : 0u;
    const size_t conv_elems = detail::split_ht_sat_mul(size_t(std::max(0, cfg.gdp_conv_channels())), conv_hist);
    const size_t qd = detail::split_ht_sat_mul(size_t(cfg.gdp_n_head), size_t(cfg.gdp_dk));
    const size_t s_elems = detail::split_ht_sat_mul(qd, size_t(cfg.gdp_dv));
    const size_t kd = detail::split_ht_sat_mul(size_t(cfg.gdp_r), qd);
    const size_t vd = detail::split_ht_sat_mul(size_t(cfg.gdp_r), size_t(std::max(0, cfg.gdp_inner)));
    const size_t per_tok = detail::split_ht_sat_add(
        detail::split_ht_sat_add(qd, kd),
        detail::split_ht_sat_add(vd, detail::split_ht_sat_mul(size_t(cfg.gdp_n_head), size_t(1 + cfg.gdp_r))));
    const size_t total_elems = detail::split_ht_sat_add(
        detail::split_ht_sat_add(conv_elems, s_elems), detail::split_ht_sat_mul(size_t(verify_max), per_tok));
    return detail::split_ht_sat_mul(total_elems, sizeof(float));
}

// Coordinated single-host ranks consistently reserve `kHostPinnedPtBytes4kPerGib` (4 MiB/GiB)
// in both split planning and runtime `setup_experts()` so differing THP visibility or PT2 vs PT4
// differences cannot cause non-monotonic deficit-weighted packing flips; uncoordinated ranks
// preserve `host_pinned_pt_bytes_per_gib()`.
inline constexpr size_t nemochonk_rank_pt_bytes_per_gib(bool use_coord_budget,
                                                        size_t runtime_pt_per_gib) noexcept {
    return use_coord_budget ? kHostPinnedPtBytes4kPerGib : runtime_pt_per_gib;
}

// Effective elastic chunk size for a rank: trims dead tail bytes (aligned up to 4 KiB) when every
// banked layer shares one uniform non-compact expert slot size (shared by runtime setup and split planner).
inline size_t nemochonk_trim_homogeneous_chunk_bytes(size_t base_chunk_b, size_t rank_total_b,
                                                     const std::vector<size_t> & slot_bytes,
                                                     size_t max_slot_b, bool any_ht_sized) noexcept {
    size_t chunk_b = std::min(base_chunk_b, std::max(size_t(16) << 20, rank_total_b));
    if (any_ht_sized || !max_slot_b || chunk_b < max_slot_b) return chunk_b;
    for (size_t sb : slot_bytes) {
        if (sb && sb != max_slot_b) return chunk_b;
    }
    const size_t packed = (chunk_b / max_slot_b) * max_slot_b;
    const size_t aligned = (packed + 4095u) & ~size_t(4095u);
    return (aligned <= chunk_b && aligned >= max_slot_b) ? aligned : chunk_b;
}

// Minimum whole chunks required to hold every expert of every active backing class (0 if unviable).
inline size_t nemochonk_host_tier_max_chunks(const std::vector<int> & per_class,
                                             const std::vector<size_t> & class_expert_counts) noexcept {
    size_t need = 0;
    for (size_t k = 0; k < per_class.size() && k < class_expert_counts.size(); ++k) {
        if (!class_expert_counts[k]) continue;
        if (per_class[k] <= 0) return 0u;
        need = std::max(need, detail::split_ht_ceil_div(class_expert_counts[k], size_t(per_class[k])));
    }
    return need;
}

// Fast CPU-lane decode (AVX2 FITQ 2.0, or sparse col-major MXFP4 under NVMe spill) reclaims permanent
// decode transient scratch into `sw_transient_slots` (borrowed transiently during super-window prefill)
// so the reclaimed VRAM goes directly to permanent expert banks without decode DDR/PCIe contention.
inline constexpr bool nemochonk_reclaim_decode_scratch(
    bool all_fast_cpu_decode, bool est_nvme_spill, bool fitq2_experts) noexcept {
    return all_fast_cpu_decode && (est_nvme_spill || fitq2_experts);
}

inline bool split_ht_default_proj_has_aux(const GgufTensor & t) noexcept {
    return t.type != GGML_FITQ2_EXPS && t.type != GGML_X3 &&
           t.type != GGML_F32 && t.type != GGML_BF16 && t.type != GGML_F16;
}

inline uint8_t split_ht_default_down_col(const GgufTensor &, const GgufTensor &) noexcept { return 0u; }
inline bool split_ht_default_fast_fitq2(const GgufTensor &, const GgufTensor &) noexcept { return false; }

template <typename HasAuxFn = bool (*)(const GgufTensor &) noexcept,
          typename DownColFn = uint8_t (*)(const GgufTensor &, const GgufTensor &) noexcept,
          typename FastFitq2Fn = bool (*)(const GgufTensor &, const GgufTensor &) noexcept>
inline NemoChonkSplitMoeMeta nemochonk_inspect_split_moe(
    const GgufFile & g, const NemoChonkConfig & cfg, bool use_mtp,
    HasAuxFn && has_aux_fn = split_ht_default_proj_has_aux,
    DownColFn && down_col_fn = split_ht_default_down_col,
    FastFitq2Fn && fast_fitq2_fn = split_ht_default_fast_fitq2) {
    NemoChonkSplitMoeMeta out{};
    bool any_unbuffered = false;
    auto inspect = [&](const std::string & up_name, const std::string & dn_name) {
        const auto itu = g.tensors.find(up_name);
        const auto itd = g.tensors.find(dn_name);
        uint8_t banked = 0u, b_sized = 0u, compact = 0u, is_fq2 = 0u, is_x3 = 0u, dcol = 0u, ffq2 = 0u;
        if (itu != g.tensors.end() && itd != g.tensors.end()) {
            const uint32_t ut = itu->second.type, dt = itd->second.type;
            banked = (ut == GGML_F32 && dt == GGML_F32) ? 0u : 1u;
            if ((itu->second.make_slice && !itu->second.read_slice_body) ||
                (itd->second.make_slice && !itd->second.read_slice_body)) {
                any_unbuffered = true;
            }
            const bool no_aux = !has_aux_fn(itu->second) && !has_aux_fn(itd->second);
            const bool both_fq2 = (ut == GGML_FITQ2_EXPS && dt == GGML_FITQ2_EXPS);
            b_sized = (banked && no_aux) ? 1u : 0u;
            compact = (b_sized && both_fq2) ? 1u : 0u;
            is_fq2 = (ut == GGML_FITQ2_EXPS || dt == GGML_FITQ2_EXPS) ? 1u : 0u;
            is_x3 = (ut == GGML_X3 || dt == GGML_X3) ? 1u : 0u;
            dcol = banked ? down_col_fn(itu->second, itd->second) : 0u;
            ffq2 = (both_fq2 && fast_fitq2_fn(itu->second, itd->second)) ? 1u : 0u;
            if (is_fq2) out.any_fitq2 = true;
        }
        out.banked.push_back(banked);
        out.bank_sized.push_back(b_sized);
        out.compact_sized.push_back(compact);
        out.fitq2.push_back(is_fq2);
        out.x3.push_back(is_x3);
        out.down_col.push_back(dcol);
        out.fast_fitq2.push_back(ffq2);
    };
    for (int blk = 0; blk < cfg.n_layer; ++blk) {
        if (size_t(blk) < cfg.layers.size() && cfg.layers[size_t(blk)].has_moe) {
            inspect(nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnUpExps),
                    nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnDownExps));
        }
    }
    if (use_mtp && cfg.has_mtp && cfg.n_layer > 0) {
        inspect(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps),
                nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
    }
    out.direct_io_ok = host_tier_os_direct_io_supported() && !any_unbuffered;

    // Build a deterministic, ordered digest over all planner-relevant tensor metadata (including trunk
    // dense quants, shapes, byte counts, slice layouts, rate groups, and MoE flags) so ranks cannot
    // disagree on model files that happen to share identical architecture headers and total bytes.
    std::vector<const std::string *> names;
    names.reserve(g.tensors.size());
    for (const auto & kv : g.tensors) {
        out.model_total_bytes = detail::split_ht_sat_add(out.model_total_bytes, size_t(kv.second.bytes));
        names.push_back(&kv.first);
    }
    std::sort(names.begin(), names.end(),
              [](const std::string * a, const std::string * b) { return *a < *b; });
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(uint64_t(names.size()));
    for (const std::string * np : names) {
        for (unsigned char ch : *np) mix(uint64_t(ch));
        mix(0xffull);
        const auto & t = g.tensors.at(*np);
        mix(uint64_t(t.type));
        mix(t.bytes);
        mix(t.slot_bytes);
        mix(uint64_t(t.ne.size()));
        for (uint64_t d : t.ne) mix(d);
        if (t.slice_layouts) {
            mix(uint64_t(t.slice_layouts->size()));
            for (uint8_t lv : *t.slice_layouts) mix(uint64_t(lv));
        } else {
            mix(0u);
        }
        if (t.rate_groups) {
            mix(uint64_t(t.rate_groups->parts.size()));
            for (const auto & pt : t.rate_groups->parts) {
                mix(uint64_t(pt.type));
                mix(pt.bytes);
                mix(pt.slot_bytes);
                mix(uint64_t(pt.ne.size()));
                for (uint64_t d : pt.ne) mix(d);
            }
            mix(uint64_t(t.rate_groups->group.size()));
            for (uint8_t gv : t.rate_groups->group) mix(uint64_t(gv));
        } else {
            mix(0u);
        }
    }
    for (size_t i = 0; i < out.banked.size(); ++i) {
        mix(uint64_t(out.banked[i]) | (uint64_t(out.bank_sized[i]) << 1) |
            (uint64_t(out.compact_sized[i]) << 2) | (uint64_t(out.fitq2[i]) << 3) |
            (uint64_t(out.x3[i]) << 4) | (uint64_t(out.down_col[i]) << 5) |
            (uint64_t(out.fast_fitq2[i]) << 7));
    }
    out.layout_digest = h;
    return out;
}

// Deterministic digest of single-host HostTier policy + model layout inputs mixed into check_nemochonk_split()
// so ranks on one host cannot silently disagree on cgroup host_total, TQLLM_HOST_TIER*, CPU lane, or trunk quants.
inline uint64_t nemochonk_split_host_policy_hash(uint64_t host_total, const HostTierEnv & env,
                                                 bool wsl, bool direct_io_ok,
                                                 uint64_t layout_digest = 0u,
                                                 bool cpu_lane_enabled = false) noexcept {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(host_total);
    mix(uint64_t(env.mode));
    mix(uint64_t(env.cap_bytes));
    mix(uint64_t(env.reserve_bytes));
    mix((wsl ? 1ull : 0ull) | (direct_io_ok ? 2ull : 0ull) | (cpu_lane_enabled ? 4ull : 0ull));
    mix(layout_digest);
    return h;
}

// Compute `(plan, floor_plan)` for lazy-KV MoE banks while guaranteeing `plan.slots[l] >= floor_plan.slots[l]`
// for every banked layer `l`. Because `expert_layer_slots()` is not componentwise monotonic across small
// budget deltas (e.g. +54 MiB lazy KV can trade 1 narrow-layer slot for wider-layer slots), an independent
// `plan` could start below `floor_plan.slots[l]`, clamping `set_layer_tiers()` below the floor assumed by
// HostExpertTier sizing. Whenever the independent `plan` violates any banked layer's floor, start from
// `floor_plan` and greedily distribute the extra lazy-KV budget across banked layers.
inline std::pair<BankSlotPlan, BankSlotPlan> nemochonk_lazy_layer_slots(
    size_t budget, size_t floor_budget, const std::vector<LayerBankBytes> & moe_bank,
    const std::vector<double> & spread, int min_slots, int experts) {
    if (floor_budget >= budget) {
        const auto p = expert_layer_slots(budget, moe_bank, spread, min_slots, experts);
        return {p, p};
    }
    const auto floor_plan = expert_layer_slots(floor_budget, moe_bank, spread, min_slots, experts);
    const auto cand = expert_layer_slots(budget, moe_bank, spread, min_slots, experts);
    if (!floor_plan.fits) return {cand, floor_plan};
    if (cand.fits) {
        bool monotone = true;
        for (size_t l = 0; l < moe_bank.size(); ++l) {
            if (moe_bank[l].banked() && cand.slots[l] < floor_plan.slots[l]) {
                monotone = false;
                break;
            }
        }
        if (monotone) return {cand, floor_plan};
    }
    BankSlotPlan plan = floor_plan;
    for (;;) {
        size_t best = moe_bank.size();
        double best_score = std::numeric_limits<double>::infinity();
        size_t best_total = 0;
        for (size_t l = 0; l < moe_bank.size(); ++l) {
            if (!moe_bank[l].banked() || plan.slots[l] >= experts) continue;
            const size_t cur_b = moe_bank[l].at(plan.slots[l]);
            const size_t nxt_b = moe_bank[l].at(plan.slots[l] + 1);
            size_t nxt_total = plan.bytes;
            if (nxt_b >= cur_b) {
                const size_t add = nxt_b - cur_b;
                if (add > budget - plan.bytes) continue;
                nxt_total = plan.bytes + add;
            } else {
                const size_t sub = cur_b - nxt_b;
                nxt_total = (plan.bytes > sub) ? (plan.bytes - sub) : 0u;
                if (nxt_total > budget) continue;
            }
            const double w = (l < spread.size() && spread[l] > 0.0) ? spread[l] : 1.0;
            const double score = double(plan.slots[l]) / w;
            if (best == moe_bank.size() || score < best_score) {
                best = l;
                best_score = score;
                best_total = nxt_total;
            }
        }
        if (best == moe_bank.size()) break;
        ++plan.slots[best];
        plan.bytes = best_total;
    }
    return {plan, floor_plan};
}

// Whether every banked MoE layer currently retains at least its full-context `floor_slots[mi]`.
// When false (e.g. after an emergency OOM shrink or emergency unbuilt-bank cap), published
// `holds_all_chunks` / `near_full_98` floors no longer hold and rebalance must stay free to grow.
inline bool nemochonk_banks_meet_floor(const std::vector<size_t> & slot_bytes,
                                       const std::vector<int> & cur_slots,
                                       const std::vector<int> & floor_slots) noexcept {
    if (floor_slots.empty()) return true;
    const size_t n = std::min({slot_bytes.size(), cur_slots.size(), floor_slots.size()});
    for (size_t i = 0; i < n; ++i) {
        if (slot_bytes[i] > 0 && cur_slots[i] < floor_slots[i]) return false;
    }
    return true;
}

// Cap unbuilt MoE layer slot counts after lazy-KV growth while respecting per-layer full-context
// `floor_slots` whenever the vector floor fits inside `avail_bytes` (so unbuilt banks never drop
// below `floor_plan.slots` and violate published `holds_all_chunks` coverage guarantees). Falls back
// to `nemochonk_cap_unbuilt_slots()` with `min_slots` only under emergency OOM pressure.
inline std::vector<int> nemochonk_cap_unbuilt_slots_with_floor(
    size_t avail_bytes, const std::vector<int> & cur_caps,
    const std::vector<LayerBankBytes> & unbuilt, const std::vector<double> & spread,
    const std::vector<int> & floor_slots, int min_slots, int experts) {
    const size_t n = unbuilt.size();
    if (cur_caps.size() != n || spread.size() != n)
        throw std::invalid_argument("nemochonk_cap_unbuilt_slots_with_floor: mismatched layer vectors");
    if (n == 0 || experts <= 0) return {};
    if (floor_slots.size() != n) {
        return nemochonk_cap_unbuilt_slots(avail_bytes, cur_caps, unbuilt, spread, min_slots, experts);
    }

    const int floor_k = std::clamp(min_slots, 1, experts);
    bool any_unbuilt = false;
    bool any_full_unbuilt = false;
    size_t planned_bytes = 0;
    size_t floor_bytes = 0;
    std::vector<int> caps(n, 0);
    std::vector<int> fl(n, 0);
    for (size_t l = 0; l < n; ++l) {
        if (!unbuilt[l].banked()) continue;
        any_unbuilt = true;
        caps[l] = std::clamp(cur_caps[l], 0, experts);
        if (caps[l] >= experts) any_full_unbuilt = true;
        fl[l] = std::min(caps[l], std::clamp(floor_slots[l], floor_k, experts));
        planned_bytes += unbuilt[l].at(caps[l]);
        floor_bytes += unbuilt[l].at(fl[l]);
    }
    if (!any_unbuilt || planned_bytes <= avail_bytes) return caps;
    if (floor_bytes <= avail_bytes) {
        if (any_full_unbuilt) {
            return shrink_waterfill_caps(std::move(caps), fl, unbuilt, planned_bytes - avail_bytes);
        }
        const auto prop = expert_layer_slots(avail_bytes, unbuilt, spread, min_slots, experts);
        bool prop_ok = prop.fits;
        for (size_t l = 0; l < n && prop_ok; ++l) {
            if (unbuilt[l].banked() && (prop.slots[l] < fl[l] || prop.slots[l] > caps[l])) prop_ok = false;
        }
        if (prop_ok) return prop.slots;
        return shrink_caps(std::move(caps), fl, unbuilt, planned_bytes - avail_bytes);
    }
    return nemochonk_cap_unbuilt_slots(avail_bytes, caps, unbuilt, spread, min_slots, experts);
}

// Clamp a rank's rebalance snapshot when its HostTier has a proven full-coverage floor
// (`holds_all_chunks > 0`):
// - Once attached >= holds_all_chunks: freeze growth (`max_chunks = attached`) and protect `holds_all_chunks`.
// - While attached < holds_all_chunks: cap `max_chunks` at `holds_all_chunks` (never overshooting full
//   coverage; `nemochonk_plan_host_tier_rebalance()` handles bounded 1-chunk final boundary recovery),
//   and preserve the donor floor (`min_viable >= attached`) when `near_full_98 && !multi_class_estimated`.
// - When `holds_all_chunks == 0`: protect only non-multi-class-estimated ranks already >= 98% covered
//   (`near_full_98`), never freezing compact multi-class pools whose class coverage is only estimated.
inline void nemochonk_apply_rebalance_full_guard(NemoChonkRebalanceRank & mine,
                                                 int holds_all_chunks,
                                                 bool near_full_98,
                                                 bool multi_class_estimated = false) noexcept {
    if (mine.attached <= 0) return;
    if (holds_all_chunks > 0) {
        if (mine.attached >= holds_all_chunks) {
            mine.max_chunks = mine.attached;
            mine.min_viable = std::max(mine.min_viable, int32_t(holds_all_chunks));
        } else {
            mine.max_chunks = std::max(mine.attached, std::min(mine.max_chunks, int32_t(holds_all_chunks)));
            if (near_full_98 && !multi_class_estimated) {
                mine.min_viable = std::max(mine.min_viable, mine.attached);
            }
        }
    } else if (near_full_98 && !multi_class_estimated) {
        mine.max_chunks = mine.attached;
        mine.min_viable = std::max(mine.min_viable, mine.attached);
    }
}

// Proven worst-case whole chunks for a per-expert multi-class HostExpertTier: sums every expert of
// each class on every partial layer (`floor_slots[l] < n_expert`), so coverage holds regardless of
// `SizedSlots::place()` ordering or eviction skew. Returns INT_MAX if any active class gets 0 blocks.
inline int nemochonk_proven_multi_class_need_chunks(
    const std::vector<int> & per_class,
    const std::vector<std::vector<int>> & layer_class_counts,
    const std::vector<int> & floor_slots, int n_expert) noexcept {
    if (n_expert <= 0) return 0;
    const size_t nc = per_class.size();
    std::vector<size_t> need_cls(nc, 0u);
    for (size_t l = 0; l < layer_class_counts.size(); ++l) {
        if (l < floor_slots.size() && floor_slots[l] >= n_expert) continue;
        const auto & row = layer_class_counts[l];
        for (size_t k = 0; k < nc && k < row.size(); ++k) {
            if (row[k] > 0) need_cls[k] = detail::split_ht_sat_add(need_cls[k], size_t(row[k]));
        }
    }
    size_t need = 0;
    for (size_t k = 0; k < nc; ++k) {
        if (!need_cls[k]) continue;
        if (per_class[k] <= 0) return std::numeric_limits<int>::max();
        need = std::max(need, detail::split_ht_ceil_div(need_cls[k], size_t(per_class[k])));
    }
    return int(std::min<size_t>(need, size_t(std::numeric_limits<int>::max())));
}

struct NemoChonkFinalizeTierOpts {
    int n_expert = 0;
    int local_ranks = 1;
    size_t max_slot_b = 0;
    double max_tier_class_ratio = 1.0;
    size_t min_total_blocks = 0;
    size_t min_class_blocks = 0;
    bool fitq2_or_x3 = false;
    bool high_ht_cap = false;
    bool use_coord_budget = false;
    bool any_partial = false;
    bool tier_ok = false;
};

struct NemoChonkFinalizeTierState {
    size_t chunk_bytes = 0;
    int elastic_chunks = 0;
    size_t want_bytes = 0;
    int min_viable_chunks = std::numeric_limits<int>::max();
    bool use_deficit_class_weights = false;
    int tier_cap_chunks = 0;
    std::vector<int> tier_vram_slots;
    int holds_all_chunks = 0;
    bool multi_class_estimated = false;
};

// Runtime HostExpertTier chunk packing, tail-slack trimming, and `nemochonk_cut_tier()` selection
// (shared directly between `setup_experts()` and CPU unit tests):
// - Preserves single-local-rank cut eligibility for uncoordinated hosts while enabling coordinated cuts.
// - Evaluates capped floor-slot packing alongside even/uncapped candidates so small-deficit dedicated
//   classes (e.g. MTP with spread 3.75 under lazy KV) stay viable and preserve their selected cap.
// - Validates chunk trimming against full-context `floor_slots` before committing a smaller chunk size.
// - Requires proven per-class coverage before reducing/repacking compact multi-class tiers and marks any
//   unproven multi-class pool (compact or non-compact) so aggregate 98% near-full guards never freeze it.
template <typename PackFn>
inline void nemochonk_finalize_host_tier_packing(NemoChonkFinalizeTierState & st,
                                                 const std::vector<size_t> & slot_bytes,
                                                 const std::vector<int> & floor_slots,
                                                 const NemoChonkFinalizeTierOpts & o,
                                                 PackFn && pack_fn) {
    st.use_deficit_class_weights = false;
    st.tier_cap_chunks = 0;
    st.holds_all_chunks = 0;
    st.multi_class_estimated = false;
    const std::vector<size_t> tier_block_bytes = host_tier_coalesce_size_classes(slot_bytes, o.max_tier_class_ratio);
    const bool allow_cut = ((o.local_ranks == 1 && o.high_ht_cap) || o.use_coord_budget) && o.any_partial;
    bool compact_mc = false;
    if (o.tier_ok && st.chunk_bytes > 0) {
        const auto init_even = pack_fn(st.chunk_bytes, {}, 0);
        compact_mc = init_even.per_expert && init_even.per_class.size() > 1u;
    }

    struct CutEval {
        NemoChonkTierCut cut{};
        std::vector<NemoChonkTierSplit> splits;
        bool chosen_any_mc = false;
        int floor_cap = 0;
    };
    auto eval_cut = [&](size_t cb, int chunks, bool def_w, const std::vector<int> & vslots, int cap_c) -> CutEval {
        const auto p0 = def_w ? pack_fn(cb, vslots, cap_c) : pack_fn(cb, {}, 0);
        const auto p1 = pack_fn(cb, {}, 0);
        const auto p2 = pack_fn(cb, floor_slots, 0);
        const int floor_cap = (o.fitq2_or_x3 && !compact_mc) ? chunks : 0;
        const bool has_p3 = (floor_cap > 0);
        const auto p3 = has_p3 ? pack_fn(cb, floor_slots, floor_cap) : p2;
        const auto split_of = [&](const auto & c) -> NemoChonkTierSplit {
            const bool mc = c.per_expert && c.per_class.size() > 1u;
            int need = 0;
            if (!c.per_expert) {
                need = nemochonk_tier_need_chunks(tier_block_bytes, c.per_layer, floor_slots, o.n_expert);
            } else if (!mc) {
                need = nemochonk_tier_need_chunks(c.per_class, c.layer_class_counts, floor_slots, o.n_expert);
            } else {
                need = nemochonk_proven_multi_class_need_chunks(c.per_class, c.layer_class_counts, floor_slots, o.n_expert);
            }
            const int min_ch = host_tier_min_chunks_for_classes(
                o.min_total_blocks, size_t(c.total_blocks), c.per_class, c.class_expert_counts, o.min_class_blocks);
            return {need, min_ch};
        };
        CutEval ev{};
        ev.floor_cap = floor_cap;
        ev.splits = {split_of(p0), split_of(p1), split_of(p2)};
        if (has_p3) ev.splits.push_back(split_of(p3));
        ev.cut = nemochonk_cut_tier(chunks, ev.splits);
        const auto & chosen = (ev.cut.split == 0) ? p0 : (ev.cut.split == 1 ? p1 : (ev.cut.split == 2 ? p2 : p3));
        ev.chosen_any_mc = chosen.per_class.size() > 1u;
        return ev;
    };

    if (o.tier_ok && st.elastic_chunks > 0) {
        const bool coord_mc = o.use_coord_budget && compact_mc;
        const int cap_chunks = (o.fitq2_or_x3 && !coord_mc) ? st.elastic_chunks : 0;
        const auto wp = pack_fn(st.chunk_bytes, st.tier_vram_slots, cap_chunks);
        bool ok = true;
        for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
            if (slot_bytes[mi] && wp.per_layer[mi] <= 0) { ok = false; break; }
        }
        if (ok) {
            const int weighted_min_chunks = host_tier_min_chunks_for_classes(
                o.min_total_blocks, size_t(wp.total_blocks), wp.per_class, wp.class_expert_counts, o.min_class_blocks);
            if (weighted_min_chunks <= st.elastic_chunks) {
                st.min_viable_chunks = weighted_min_chunks;
                st.use_deficit_class_weights = true;
                st.tier_cap_chunks = cap_chunks;

                const size_t trim_align = (wp.packed_bytes >= (size_t(2) << 20)) ? (size_t(2) << 20) : size_t(4096);
                const auto tr = host_tier_trim_chunk_plan(
                    st.chunk_bytes, st.elastic_chunks, st.want_bytes,
                    wp.packed_bytes, o.max_slot_b, trim_align, wp.all_capped, wp.max_needed_chunks);
                if (o.fitq2_or_x3 && tr.trimmed) {
                    const auto tp_chk = pack_fn(tr.chunk_bytes, st.tier_vram_slots, cap_chunks);
                    bool trim_ok = (tp_chk.total_blocks >= wp.total_blocks &&
                                    tp_chk.per_class.size() == wp.per_class.size());
                    for (size_t k = 0; k < wp.per_class.size() && trim_ok; ++k) {
                        if (tp_chk.per_class[k] < wp.per_class[k]) trim_ok = false;
                    }
                    if (trim_ok) {
                        const int trim_min = host_tier_min_chunks_for_classes(
                            o.min_total_blocks, size_t(tp_chk.total_blocks),
                            tp_chk.per_class, tp_chk.class_expert_counts, o.min_class_blocks);
                        trim_ok = (trim_min <= tr.elastic_chunks);
                        if (trim_ok && allow_cut) {
                            const auto pre_ev = eval_cut(st.chunk_bytes, st.elastic_chunks, true, st.tier_vram_slots, cap_chunks);
                            const auto post_ev = eval_cut(tr.chunk_bytes, tr.elastic_chunks, true, st.tier_vram_slots, cap_chunks);
                            const bool shrank_for_cap =
                                wp.all_capped ||
                                (wp.max_needed_chunks > 0 && st.want_bytes / tr.chunk_bytes > size_t(tr.elastic_chunks));
                            if (pre_ev.cut.holds_all) {
                                const size_t pre_b = detail::split_ht_sat_mul(size_t(pre_ev.cut.chunks), st.chunk_bytes);
                                const size_t post_b = detail::split_ht_sat_mul(size_t(post_ev.cut.chunks), tr.chunk_bytes);
                                if (!post_ev.cut.holds_all || post_b > pre_b) trim_ok = false;
                            } else if (shrank_for_cap && !post_ev.cut.holds_all) {
                                trim_ok = false;
                            }
                        }
                        if (trim_ok) {
                            st.chunk_bytes = tr.chunk_bytes;
                            st.elastic_chunks = tr.elastic_chunks;
                            st.want_bytes = tr.want_bytes;
                            st.min_viable_chunks = trim_min;
                        }
                    }
                }
            }
        }
    }

    if (allow_cut && st.elastic_chunks >= st.min_viable_chunks && st.elastic_chunks > 0) {
        const auto ev = eval_cut(
            st.chunk_bytes, st.elastic_chunks, st.use_deficit_class_weights, st.tier_vram_slots, st.tier_cap_chunks);
        if (ev.cut.split > 0) {
            st.use_deficit_class_weights = (ev.cut.split == 2 || ev.cut.split == 3);
            if (st.use_deficit_class_weights) st.tier_vram_slots = floor_slots;
            st.tier_cap_chunks = (ev.cut.split == 3) ? ev.floor_cap : 0;
            st.min_viable_chunks = ev.splits[ev.cut.split].min_chunks;
        }
        const int chosen_need = ev.splits[ev.cut.split].need;
        if (chosen_need > 0 && chosen_need < std::numeric_limits<int>::max()) {
            st.holds_all_chunks = chosen_need;
        }
        st.multi_class_estimated = ev.chosen_any_mc && !ev.cut.holds_all;
        st.elastic_chunks = ev.cut.chunks;
        st.want_bytes = size_t(ev.cut.chunks) * st.chunk_bytes;
    } else if (o.any_partial && st.elastic_chunks >= st.min_viable_chunks && st.elastic_chunks > 0) {
        const auto fp = pack_fn(st.chunk_bytes, st.use_deficit_class_weights ? st.tier_vram_slots : std::vector<int>{},
                                st.tier_cap_chunks);
        st.multi_class_estimated = (fp.per_class.size() > 1u);
    }
}

// Deterministic per-rank VRAM budget adjustment for `--fit` context retries (`ctx != c`) using
// rank-independent scratch plans while respecting the `max(1 GiB, eff_margin + scratch)` fixed-cost floor.
inline std::vector<uint64_t> nemochonk_adjust_split_vram_budgets_for_retry(
    const std::vector<uint64_t> & base_budgets, uint64_t eff_margin,
    uint64_t base_common_scratch, uint64_t retry_common_scratch) {
    constexpr uint64_t kFixedFloor = uint64_t(1) << 30;
    auto sat_u64 = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (b > std::numeric_limits<uint64_t>::max() - a) ? std::numeric_limits<uint64_t>::max() : (a + b);
    };
    const uint64_t base_fix = std::max(kFixedFloor, sat_u64(eff_margin, base_common_scratch));
    const uint64_t retry_fix = std::max(kFixedFloor, sat_u64(eff_margin, retry_common_scratch));
    std::vector<uint64_t> out = base_budgets;
    if (base_fix == retry_fix) return out;
    for (uint64_t & b : out) {
        if (retry_fix < base_fix) {
            b = sat_u64(b, base_fix - retry_fix);
        } else {
            const uint64_t sub = retry_fix - base_fix;
            b = (b > sub) ? (b - sub) : 0u;
        }
    }
    return out;
}

// Allocate whole rank-aligned chunks across ranks within `usable_bytes`:
// - Guarantees `alloc[r] == ch[r] * chunk_b[r]`, `ch[r] == 0 || ch[r] >= min_ch[r]`, `ch[r] <= cap_ch[r]`,
//   and `sum(alloc) <= usable_bytes`.
// - Excludes individually unaffordable ranks (`min_ch[r] * chunk_b[r] > usable_bytes`) before allocation
//   so impossible ranks never starve affordable peers or leave stale sub-minimum grants.
inline std::vector<size_t> nemochonk_waterfill_ranked_chunks(
    size_t usable_bytes, const std::vector<size_t> & chunk_b,
    const std::vector<size_t> & min_ch, const std::vector<size_t> & need_ch,
    const std::vector<size_t> & cap_ch, const std::vector<double> & weights = {}) {
    const size_t n = chunk_b.size();
    std::vector<size_t> alloc(n, 0u);
    if (!n || !usable_bytes || min_ch.size() != n || need_ch.size() != n || cap_ch.size() != n) return alloc;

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
            target_b[r] = detail::split_ht_sat_add(base_b, grants[r]);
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
                slack_b[r] = detail::split_ht_sat_mul(eff_cap[r] - ch[r], chunk_b[r]);
                sw[r] = double(slack_b[r]);
                any = true;
            }
            if (!any || rem == 0) break;
            const auto grants = detail::split_ht_waterfill_bytes(rem, slack_b, sw, active);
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
            need_b[r] = detail::split_ht_sat_mul(eff_need[r], chunk_b[r]);
            const bool has_w = (r < weights.size() && std::isfinite(weights[r]) && weights[r] > 0.0);
            w[r] = has_w ? weights[r] : double(need_b[r]);
        }
        for (;;) {
            ch.assign(n, 0u);
            size_t n_act = 0;
            for (size_t r = 0; r < n; ++r) n_act += active[r];
            if (!n_act) break;

            const auto grants = detail::split_ht_waterfill_bytes(usable_bytes, need_b, w, active);
            size_t rem = usable_bytes;
            apply_grants_and_topup(ch, rem, eff_need, grants, active);

            bool any_sub_min = false;
            size_t sum_min_b = 0;
            bool min_fits = true;
            for (size_t r = 0; r < n; ++r) {
                if (!active[r]) continue;
                if (ch[r] < eff_min[r]) any_sub_min = true;
                const size_t mb = detail::split_ht_sat_mul(eff_min[r], chunk_b[r]);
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
                    extra_b[r] = detail::split_ht_sat_mul(eff_need[r] - eff_min[r], chunk_b[r]);
                }
                size_t extra_rem = usable_bytes - sum_min_b;
                const auto extra_g = detail::split_ht_waterfill_bytes(extra_rem, extra_b, w, active);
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

struct NemoChonkSplitHostTierOpts {
    size_t host_avail = 0;
    size_t host_total = 0;
    bool expect_nvme_spill = false;
    HostTierEnv env{};
    bool wsl = false;
    bool direct_io_ok = true;
    size_t model_total_bytes = 0;
    int verify_max = 8;
    int pf_chunk = 0;
    bool cpu_lane_enabled = false;
    // Per-MoE-layer metadata aligned with `plan.moe_bank`:
    std::vector<uint8_t> moe_banked;         // empty => all banked() entries treated as banked
    std::vector<uint8_t> moe_bank_sized;     // empty => keep plan.moe_bank[mi].sized; 0 => clear sized (aux_stride > 0)
    std::vector<uint8_t> moe_compact_sized;  // empty => none compact per-expert
    std::vector<uint8_t> moe_fitq2;          // empty => none FITQ2 coalesced
    std::vector<uint8_t> moe_x3;             // empty => none EXL3
    std::vector<uint8_t> moe_down_col;       // 0=not MXFP4 col-layout, 1=MXFP4 col-layout ineligible, 2=eligible
    std::vector<uint8_t> moe_fast_fitq2;     // 1 iff AVX2 FITQ2 CPU-lane decode eligible on this host
};

inline std::vector<size_t> nemochonk_plan_split_host_tier(
    const NemoChonkConfig & cfg, const NemoChonkVramPlan & plan,
    const std::vector<LayerRange> & ranges, const std::vector<uint64_t> & rank_vram_budgets,
    const NemoChonkSplitHostTierOpts & opts) {
    const size_t world = ranges.size();
    if (world < 2u || rank_vram_budgets.size() != world || plan.moe_bank.empty() ||
        cfg.n_layer <= 0 || cfg.n_expert <= 0 || cfg.n_expert_used <= 0 ||
        cfg.n_expert_used > cfg.n_expert ||
        plan.layer_non_expert_bytes.size() < size_t(cfg.n_layer)) {
        return {};
    }

    std::vector<int> blk_to_moe(size_t(cfg.n_layer), -1);
    size_t next_moe = 0;
    for (int blk = 0; blk < cfg.n_layer; ++blk) {
        if (size_t(blk) < cfg.layers.size() && cfg.layers[size_t(blk)].has_moe) {
            blk_to_moe[size_t(blk)] = int(next_moe++);
        }
    }
    const int mtp_moe_idx =
        (cfg.has_mtp && plan.moe_bank.size() == next_moe + 1u) ? int(next_moe++) : -1;
    if (next_moe != plan.moe_bank.size()) return {};

    for (size_t mi = 0; mi < plan.moe_bank.size(); ++mi) {
        if (plan.moe_bank[mi].sized && plan.moe_bank[mi].sized->experts_count() != cfg.n_expert) return {};
    }

    auto is_banked = [&](size_t mi) noexcept -> bool {
        if (mi >= plan.moe_bank.size() || !plan.moe_bank[mi].banked()) return false;
        return opts.moe_banked.empty() ? true : (mi < opts.moe_banked.size() && opts.moe_banked[mi] != 0u);
    };
    auto is_bank_sized = [&](size_t mi) noexcept -> bool {
        if (!is_banked(mi) || !plan.moe_bank[mi].sized) return false;
        return opts.moe_bank_sized.empty() ? true : (mi < opts.moe_bank_sized.size() && opts.moe_bank_sized[mi] != 0u);
    };
    auto is_compact = [&](size_t mi) noexcept -> bool {
        return is_bank_sized(mi) && mi < opts.moe_compact_sized.size() && opts.moe_compact_sized[mi] != 0u;
    };
    auto is_fitq2 = [&](size_t mi) noexcept -> bool {
        return is_banked(mi) && mi < opts.moe_fitq2.size() && opts.moe_fitq2[mi] != 0u;
    };
    auto is_x3 = [&](size_t mi) noexcept -> bool {
        return is_banked(mi) && mi < opts.moe_x3.size() && opts.moe_x3[mi] != 0u;
    };

    size_t model_experts_b = 0;
    for (size_t mi = 0; mi < plan.moe_bank.size(); ++mi) {
        if (!is_banked(mi)) continue;
        const auto & b = plan.moe_bank[mi];
        const size_t lb = is_compact(mi) ? b.sized->bytes(cfg.n_expert)
                                         : detail::split_ht_sat_mul(b.slot, size_t(cfg.n_expert));
        model_experts_b = detail::split_ht_sat_add(model_experts_b, lb);
    }
    if (model_experts_b == 0) return std::vector<size_t>(world, 0u);

    const bool high_cap = nemochonk_host_tier_high_cap(
        uint64_t(model_experts_b), uint64_t(opts.model_total_bytes), uint64_t(opts.host_total));
    const auto [min_reserve, max_reserve] = nemochonk_host_tier_reserve_bounds(opts.host_total, high_cap);
    const HostTierUsable hu = host_tier_usable_bytes(
        opts.host_avail, opts.host_total, model_experts_b, min_reserve, max_reserve,
        opts.env, opts.wsl, opts.direct_io_ok, high_cap);
    if (hu.usable_bytes == 0) return std::vector<size_t>(world, 0u);

    const bool model_exceeds_ram =
        opts.host_total > 0 && std::max(model_experts_b, opts.model_total_bytes) > opts.host_total;
    const int mid_layer = cfg.n_layer / 2;
    // Use a constant, process-independent page-table VRAM estimate (matched by coordinated runtime
    // `setup_experts()` via `nemochonk_rank_pt_bytes_per_gib()`) so ranks with differing THP visibility
    // always compute identical coordinated budgets and identical runtime packing.
    constexpr size_t kCoordPtBytesPerGib = kHostPinnedPtBytes4kPerGib;
    const size_t gdp_snap_b = nemochonk_gdp_verify_snapshot_bytes(cfg, opts.verify_max);
    constexpr size_t kPostPlanVramSlack = size_t(16) << 20;
    constexpr size_t kBorderlineCushionVram = size_t(2) << 30;
    constexpr double kEarlyLayerWeight = 1.18;
    constexpr double kMtpLayerWeight = 0.58;
    const size_t cpu_pf_max_asg = (opts.cpu_lane_enabled && opts.pf_chunk > 0 && cfg.moe_latent_dim > 0)
        ? nemochonk_cpu_pf_max_asg(opts.pf_chunk, cfg.n_expert_used, kNemoChonkCpuSmallMax)
        : 0u;
    const size_t cpu_lane_dev_vram = cpu_pf_max_asg > 0
        ? detail::split_ht_sat_mul(
              cpu_pf_max_asg,
              detail::split_ht_sat_add(detail::split_ht_sat_mul(size_t(cfg.moe_latent_dim), size_t(2)), sizeof(int)))
        : 0u;

    struct RankPlanCtx {
        bool valid = false;
        std::vector<LayerBankBytes> rank_banks;
        std::vector<size_t> rank_slots_b;
        std::vector<int> rank_blks;
        std::vector<double> rank_spread;
        HostTierExpertClasses ec;
        std::vector<int> pack_even;
        std::vector<size_t> cls_block_b;
        bool rank_fitq2 = false;
        bool rank_x3 = false;
        bool compact_mc = false;
        bool reclaim_decode_scratch = false;
        size_t max_slot_b = 0;
        size_t min_bank_b = 0;
        size_t tier_chunk_b = 0;
        size_t min_class_blocks = 0;
        size_t min_total_blocks = 0;
        size_t min_viable_ch = 0;
        size_t max_chunks_cap = 0;
        size_t base_vram_avail = 0;
        size_t side_vram_ovh = 0;
    };
    struct RankDemand {
        bool active = false;
        size_t need_c = 0;
        double weight = 0.0;
    };
    auto eval_rank = [&](const RankPlanCtx & rc, size_t grant_bytes) -> RankDemand {
        RankDemand out{};
        const size_t n_banked = rc.rank_banks.size();
        const size_t est_pt_vram =
            detail::split_ht_sat_mul(detail::split_ht_ceil_div(grant_bytes, size_t(1) << 30), kCoordPtBytesPerGib);
        const size_t tier_vram_ovh = detail::split_ht_sat_add(rc.side_vram_ovh, est_pt_vram);
        size_t vram_avail = (rc.base_vram_avail > tier_vram_ovh) ? (rc.base_vram_avail - tier_vram_ovh) : 0u;
        if (!rc.reclaim_decode_scratch && vram_avail > rc.min_bank_b) {
            const int scr_slots = nemochonk_transient_scratch_slots(
                vram_avail - rc.min_bank_b, rc.max_slot_b, kExpertBankMaxPadding, cfg.n_expert, cfg.n_expert_used);
            if (scr_slots >= 2) {
                const size_t scr_b = detail::split_ht_sat_add(
                    detail::split_ht_sat_mul(rc.max_slot_b, size_t(scr_slots)), kExpertBankMaxPadding);
                if (vram_avail > rc.min_bank_b + scr_b) vram_avail -= scr_b;
            }
        }

        const auto sp = expert_layer_slots(vram_avail, rc.rank_banks, rc.rank_spread, cfg.n_expert_used, cfg.n_expert);
        std::vector<int> have(n_banked, cfg.n_expert_used);
        bool any_missing = false;
        for (size_t i = 0; i < n_banked; ++i) {
            have[i] = std::clamp(sp.fits ? std::max(sp.slots[i], cfg.n_expert_used) : cfg.n_expert_used,
                                 0, cfg.n_expert);
            if (have[i] < cfg.n_expert) any_missing = true;
        }
        if (!any_missing) return out;

        auto eval_packing = [&](const std::vector<int> & packed) -> size_t {
            const size_t tot = size_t(std::accumulate(packed.begin(), packed.end(), 0));
            if (!tot) return std::numeric_limits<size_t>::max();
            int need_i = 0;
            if (rc.ec.per_expert) {
                need_i = nemochonk_tier_need_chunks(packed, rc.ec.layer_class_counts, have, cfg.n_expert);
            } else {
                std::vector<int> per_layer(n_banked, 0);
                for (size_t i = 0; i < n_banked; ++i)
                    if (rc.ec.layer_class_of[i] >= 0) per_layer[i] = packed[size_t(rc.ec.layer_class_of[i])];
                need_i = nemochonk_tier_need_chunks(rc.cls_block_b, per_layer, have, cfg.n_expert);
            }
            if (need_i == std::numeric_limits<int>::max()) return std::numeric_limits<size_t>::max();
            const int min_i = host_tier_min_chunks_for_classes(
                rc.min_total_blocks, tot, packed, rc.ec.expert_counts, rc.min_class_blocks);
            if (min_i == std::numeric_limits<int>::max()) return std::numeric_limits<size_t>::max();
            return std::max({size_t(need_i), size_t(min_i), rc.min_viable_ch});
        };

        size_t rank_missing_b = 0;
        double rank_ent_w = 0.0;
        for (size_t i = 0; i < n_banked; ++i) {
            const int miss_i = std::max(0, cfg.n_expert - have[i]);
            if (!miss_i) continue;
            size_t lb_miss = 0;
            if (rc.ec.per_expert) {
                for (int ci : rc.ec.layer_classes[i]) {
                    const size_t cnt = size_t(rc.ec.layer_class_counts[i][size_t(ci)]);
                    const size_t m_cls =
                        cnt - size_t(nemochonk_mul_div_u64(uint64_t(cnt), uint64_t(have[i]), uint64_t(cfg.n_expert)));
                    lb_miss = detail::split_ht_sat_add(lb_miss, detail::split_ht_sat_mul(m_cls, rc.ec.sizes[size_t(ci)]));
                }
            } else {
                lb_miss = detail::split_ht_sat_mul(rc.cls_block_b[i], size_t(miss_i));
            }
            rank_missing_b = detail::split_ht_sat_add(rank_missing_b, lb_miss);
            const double lw = (rc.rank_blks[i] < 0) ? kMtpLayerWeight
                                                    : (rc.rank_blks[i] < mid_layer ? kEarlyLayerWeight : 1.00);
            rank_ent_w += double(lb_miss) * lw;
        }

        const auto w_def = host_tier_expert_class_weights(rc.ec, rc.rank_slots_b, cfg.n_expert, have);
        const auto pack_def = host_tier_pack_class_blocks(rc.tier_chunk_b, rc.ec.sizes, w_def);
        size_t best_full = std::min(eval_packing(rc.pack_even), eval_packing(pack_def));
        // Mirror runtime `p3` capped floor packing (`nemochonk_finalize_host_tier_packing`) when eligible:
        // find the smallest chunk grant `t` where `host_tier_deficit_class_caps(..., t)` achieves full
        // viable coverage, so MTP ranks with small-deficit classes never overestimate demand.
        if ((rc.rank_fitq2 || rc.rank_x3) && !rc.compact_mc && rc.ec.sizes.size() > 1u) {
            const size_t t_lo = std::max(rc.min_viable_ch, detail::split_ht_ceil_div(rank_missing_b, rc.tier_chunk_b));
            const size_t t_hi = (best_full == std::numeric_limits<size_t>::max())
                                    ? rc.max_chunks_cap
                                    : std::min(rc.max_chunks_cap, best_full > 0 ? best_full - 1u : 0u);
            auto capped_ok = [&](size_t t) -> bool {
                if (t == 0 || t > size_t(std::numeric_limits<int>::max())) return false;
                const auto caps = host_tier_deficit_class_caps(w_def, rc.ec.expert_counts, true, int(t));
                const auto pk = host_tier_pack_class_blocks(rc.tier_chunk_b, rc.ec.sizes, w_def, caps);
                return eval_packing(pk) <= t;
            };
            if (t_lo <= t_hi) {
                if (t_hi - t_lo <= 256u) {
                    for (size_t t = t_lo; t <= t_hi; ++t) {
                        if (capped_ok(t)) {
                            best_full = t;
                            break;
                        }
                    }
                } else {
                    size_t lo_s = t_lo, hi_s = t_hi;
                    while (lo_s < hi_s) {
                        const size_t mid = lo_s + (hi_s - lo_s) / 2u;
                        if (capped_ok(mid)) hi_s = mid;
                        else lo_s = mid + 1u;
                    }
                    if (capped_ok(lo_s)) best_full = lo_s;
                }
            }
        }
        if (best_full == std::numeric_limits<size_t>::max()) return out;

        out.active = true;
        out.need_c = std::min(rc.max_chunks_cap, best_full);
        out.weight = model_exceeds_ram ? rank_ent_w : double(rank_missing_b);
        return out;
    };

    std::vector<RankPlanCtx> rank_ctxs(world);
    std::vector<size_t> rank_chunk_b(world, 0u);
    std::vector<size_t> rank_min_ch(world, 0u);
    std::vector<size_t> rank_need_ch(world, 0u);
    std::vector<size_t> rank_cap_ch(world, 0u);
    std::vector<double> rank_weights(world, 0.0);

    for (size_t r = 0; r < world; ++r) {
        const int lo = int(std::min<uint32_t>(ranges[r].lo, uint32_t(cfg.n_layer)));
        const int hi = int(std::min<uint32_t>(ranges[r].hi, uint32_t(cfg.n_layer)));
        if (lo >= hi) continue;

        uint64_t rank_fixed_vram = 0;
        size_t rank_gdp_layers = 0;
        std::vector<LayerBankBytes> rank_banks;
        std::vector<size_t> rank_slots_b;
        std::vector<std::shared_ptr<const SizedSlots>> rank_ht_sized;
        std::vector<int> rank_blks;
        bool any_compact_r = false, any_sized_r = false, rank_fitq2 = false, rank_x3 = false;
        bool want_col_down = false, all_mxfp4_col_down = true;
        bool rank_all_fast_cpu = opts.cpu_lane_enabled;
        size_t max_slot_b = 0, min_bank_b = 0, rank_bank_full_b = 0, rank_raw_total_b = 0;

        auto add_moe = [&](size_t mi, int blk) {
            LayerBankBytes b = plan.moe_bank[mi];
            if (!is_banked(mi)) {
                const uint64_t fb = b.at(cfg.n_expert);
                rank_fixed_vram = (fb > std::numeric_limits<uint64_t>::max() - rank_fixed_vram)
                                      ? std::numeric_limits<uint64_t>::max()
                                      : (rank_fixed_vram + fb);
                return;
            }
            if (!is_bank_sized(mi)) b.sized.reset();
            if (b.sized) any_sized_r = true;
            const bool cmp = is_compact(mi);
            if (cmp) any_compact_r = true;
            if (is_fitq2(mi)) rank_fitq2 = true;
            if (is_x3(mi)) rank_x3 = true;
            if (opts.cpu_lane_enabled) {
                const uint8_t dc = (mi < opts.moe_down_col.size()) ? opts.moe_down_col[mi] : 0u;
                if (dc == 2u) {
                    want_col_down = true;
                } else {
                    if (dc == 1u) all_mxfp4_col_down = false;
                    const bool fast_fq2 =
                        is_fitq2(mi) && mi < opts.moe_fast_fitq2.size() && opts.moe_fast_fitq2[mi] != 0u;
                    if (!fast_fq2) rank_all_fast_cpu = false;
                }
            }
            rank_banks.push_back(b);
            rank_slots_b.push_back(b.slot);
            rank_ht_sized.push_back(cmp ? b.sized : nullptr);
            rank_blks.push_back(blk);
            max_slot_b = std::max(max_slot_b, b.slot);
            min_bank_b = detail::split_ht_sat_add(min_bank_b, b.at(cfg.n_expert_used));
            rank_bank_full_b = detail::split_ht_sat_add(rank_bank_full_b, b.at(cfg.n_expert));
            const size_t raw_l = cmp ? b.sized->bytes(cfg.n_expert)
                                     : detail::split_ht_sat_mul(b.slot, size_t(cfg.n_expert));
            rank_raw_total_b = detail::split_ht_sat_add(rank_raw_total_b, raw_l);
        };

        for (int blk = lo; blk < hi; ++blk) {
            const uint64_t nb = plan.layer_non_expert_bytes[size_t(blk)];
            rank_fixed_vram = (nb > std::numeric_limits<uint64_t>::max() - rank_fixed_vram)
                                  ? std::numeric_limits<uint64_t>::max()
                                  : (rank_fixed_vram + nb);
            if (size_t(blk) < cfg.layers.size() && cfg.layers[size_t(blk)].is_gdp) ++rank_gdp_layers;
            if (blk_to_moe[size_t(blk)] >= 0) add_moe(size_t(blk_to_moe[size_t(blk)]), blk);
        }
        const bool has_mtp_r = (mtp_moe_idx >= 0 && hi == cfg.n_layer);
        if (has_mtp_r) add_moe(size_t(mtp_moe_idx), -1);

        const size_t n_banked = rank_banks.size();
        if (n_banked == 0 || max_slot_b == 0 || rank_raw_total_b == 0) continue;

        const size_t tier_chunk_b = nemochonk_trim_homogeneous_chunk_bytes(
            kNemoChonkHostTierChunk, rank_raw_total_b, rank_slots_b, max_slot_b, any_compact_r);
        const double max_ratio = any_compact_r ? 1.05 : (rank_fitq2 ? kHostTierDefaultCoalesceRatio : 1.0);
        const auto ec = host_tier_build_expert_classes(
            int(n_banked), cfg.n_expert, rank_slots_b, rank_ht_sized, max_ratio);
        const size_t min_class_blocks = size_t(std::max(cfg.n_expert_used * 2, 32));
        const size_t min_total_blocks = size_t(std::max(cfg.n_expert_used * int(n_banked), 64));
        const auto w_even = host_tier_expert_class_weights(ec, rank_slots_b, 0, {});
        const auto pack_even = host_tier_pack_class_blocks(tier_chunk_b, ec.sizes, w_even);
        const size_t even_tot = size_t(std::accumulate(pack_even.begin(), pack_even.end(), 0));
        const int init_min_i = host_tier_min_chunks_for_classes(
            min_total_blocks, even_tot, pack_even, ec.expert_counts, min_class_blocks);
        if (init_min_i == std::numeric_limits<int>::max()) continue;

        // Backing-class capacity ceiling: matches coordinated runtime `tier_rank_b` so pooled compact
        // classes are never truncated to unpooled raw payload bytes.
        const size_t max_chunks_cap = std::max(
            rank_raw_total_b / tier_chunk_b, nemochonk_host_tier_max_chunks(pack_even, ec.expert_counts));
        const size_t min_bytes = detail::split_ht_sat_mul(min_total_blocks, max_slot_b);
        const size_t min_viable_ch = std::max(size_t(init_min_i), detail::split_ht_ceil_div(min_bytes, tier_chunk_b));
        if (max_chunks_cap == 0 || min_viable_ch > max_chunks_cap) continue;

        const size_t lazy_res = detail::split_ht_sat_mul(rank_gdp_layers, gdp_snap_b);
        const size_t bank_pad = detail::split_ht_sat_add(
            detail::split_ht_sat_mul(n_banked, kExpertBankMaxPadding), lazy_res);
        size_t base_vram_avail = (rank_vram_budgets[r] > rank_fixed_vram)
                                     ? size_t(rank_vram_budgets[r] - rank_fixed_vram)
                                     : 0u;
        base_vram_avail = (base_vram_avail > bank_pad) ? (base_vram_avail - bank_pad) : 0u;

        // Check full-VRAM residency BEFORE deducting optional HostTier PT overhead or transient scratch.
        if (base_vram_avail >= rank_bank_full_b) {
            if (base_vram_avail - rank_bank_full_b < kBorderlineCushionVram) {
                rank_chunk_b[r] = tier_chunk_b;
                rank_min_ch[r] = min_viable_ch;
                rank_need_ch[r] = 0u;
                rank_cap_ch[r] = std::min(max_chunks_cap, std::max<size_t>(min_viable_ch, 4u));
            }
            continue;
        }

        const double mtp_spread = nemochonk_mtp_vram_spread(model_exceeds_ram || opts.expect_nvme_spill, rank_fitq2);
        std::vector<double> rank_spread(n_banked, has_mtp_r ? 1.0 : 0.0);
        for (size_t i = 0; i < n_banked; ++i)
            if (rank_blks[i] < 0) rank_spread[i] = mtp_spread;
        std::vector<size_t> cls_block_b(n_banked, 0u);
        for (size_t i = 0; i < n_banked; ++i) {
            if (!ec.per_expert && ec.layer_class_of[i] >= 0) cls_block_b[i] = ec.sizes[size_t(ec.layer_class_of[i])];
        }

        RankPlanCtx & rc = rank_ctxs[r];
        rc.valid = true;
        rc.rank_banks = std::move(rank_banks);
        rc.rank_slots_b = std::move(rank_slots_b);
        rc.rank_blks = std::move(rank_blks);
        rc.rank_spread = std::move(rank_spread);
        rc.ec = std::move(ec);
        rc.pack_even = std::move(pack_even);
        rc.cls_block_b = std::move(cls_block_b);
        rc.rank_fitq2 = rank_fitq2;
        rc.rank_x3 = rank_x3;
        rc.compact_mc = rc.ec.per_expert && rc.ec.sizes.size() > 1u;
        if (!all_mxfp4_col_down) {
            want_col_down = false;
            rank_all_fast_cpu = false;
        }
        rc.reclaim_decode_scratch = nemochonk_reclaim_decode_scratch(
            rank_all_fast_cpu, opts.expect_nvme_spill, rank_fitq2);
        rc.max_slot_b = max_slot_b;
        rc.min_bank_b = min_bank_b;
        rc.tier_chunk_b = tier_chunk_b;
        rc.min_class_blocks = min_class_blocks;
        rc.min_total_blocks = min_total_blocks;
        const size_t down_trans_vram = want_col_down ? max_slot_b : 0u;
        rc.min_viable_ch = min_viable_ch;
        rc.max_chunks_cap = max_chunks_cap;
        rc.base_vram_avail = base_vram_avail;
        rc.side_vram_ovh = detail::split_ht_sat_add(
            kPostPlanVramSlack, detail::split_ht_sat_add(cpu_lane_dev_vram, down_trans_vram));

        // Solve per-rank grant-based page-table overhead fixed point: runtime charges PT VRAM against
        // whole-chunk `want_bytes` (`plan_host_tier()`), which can exceed raw `rough_miss_b` on multi-class ranks.
        size_t g_b = size_t(nemochonk_vram_in_host_bytes(
            rank_bank_full_b - base_vram_avail, rank_bank_full_b, rank_raw_total_b));
        RankDemand d = eval_rank(rc, g_b);
        size_t prev_need = 0;
        for (int it = 0; it < 4 && d.active; ++it) {
            const size_t next_gb = detail::split_ht_sat_mul(d.need_c, rc.tier_chunk_b);
            if (detail::split_ht_ceil_div(next_gb, size_t(1) << 30) ==
                detail::split_ht_ceil_div(g_b, size_t(1) << 30)) {
                break;
            }
            g_b = next_gb;
            const RankDemand nxt = eval_rank(rc, g_b);
            if (!nxt.active) { d = nxt; break; }
            if (nxt.need_c == d.need_c) { d = nxt; break; }
            if (nxt.need_c == prev_need) {
                if (d.need_c < nxt.need_c) d = nxt;
                break;
            }
            prev_need = d.need_c;
            d = nxt;
        }
        // Minimize to the smallest self-consistent PT bucket down to the proven lower bound:
        // `expert_layer_slots()` and deficit-weighted packing can jump sharply across PT buckets, so a
        // higher fixed point can coexist with a substantially smaller feasible fixed point many buckets below.
        if (d.active && d.need_c > min_viable_ch) {
            const size_t best_pt = detail::split_ht_ceil_div(
                detail::split_ht_sat_mul(d.need_c, rc.tier_chunk_b), size_t(1) << 30);
            const size_t min_viable_b = detail::split_ht_sat_mul(rc.min_viable_ch, rc.tier_chunk_b);
            const size_t vram_floor_b = std::max(rc.base_vram_avail, rc.min_bank_b);
            const size_t min_miss_b = (!any_sized_r && rank_bank_full_b > vram_floor_b)
                                          ? (rank_bank_full_b - vram_floor_b)
                                          : 0u;
            const size_t min_pt = std::max<size_t>(
                1u, detail::split_ht_ceil_div(std::max(min_viable_b, min_miss_b), size_t(1) << 30));
            for (size_t p = best_pt; p >= min_pt; --p) {
                const size_t t_hi_p = std::min(
                    rc.max_chunks_cap, detail::split_ht_sat_mul(p, size_t(1) << 30) / rc.tier_chunk_b);
                const size_t t_lo_p = std::max(
                    rc.min_viable_ch,
                    detail::split_ht_sat_mul(p - 1u, size_t(1) << 30) / rc.tier_chunk_b + 1u);
                if (t_hi_p < rc.min_viable_ch) break;
                if (t_lo_p > t_hi_p) continue;
                const size_t probe_b = detail::split_ht_sat_mul(t_hi_p, rc.tier_chunk_b);
                if (detail::split_ht_ceil_div(probe_b, size_t(1) << 30) != p) continue;
                const RankDemand dp = eval_rank(rc, probe_b);
                if (dp.active && dp.need_c <= t_hi_p) {
                    const size_t t_cand = std::max(dp.need_c, t_lo_p);
                    if (t_cand < d.need_c &&
                        detail::split_ht_ceil_div(detail::split_ht_sat_mul(t_cand, rc.tier_chunk_b), size_t(1) << 30) == p) {
                        d = dp;
                        d.need_c = t_cand;
                    }
                }
            }
        }
        if (!d.active) {
            rc.valid = false;
            continue;
        }

        rank_chunk_b[r] = tier_chunk_b;
        rank_min_ch[r] = min_viable_ch;
        rank_need_ch[r] = d.need_c;
        rank_cap_ch[r] = high_cap ? max_chunks_cap : std::min(max_chunks_cap, d.need_c + 4u);
        rank_weights[r] = d.weight;
    }

    std::vector<size_t> alloc = nemochonk_waterfill_ranked_chunks(
        hu.usable_bytes, rank_chunk_b, rank_min_ch, rank_need_ch, rank_cap_ch, rank_weights);

    // Re-evaluate against the actual water-filled grant's PT overhead until stable so every surplus
    // redistribution across any number of ranks is validated before returning. Termination is guaranteed:
    // partial-RAM passes only decrease `rank_need_ch`, while fit passes either permanently cap a rank at
    // `rank_need_ch` or strictly increase `sum_need_b <= hu.usable_bytes`.
    for (;;) {
        bool changed = false;
        size_t sum_need_b = 0;
        bool need_fits_now = true;
        for (size_t r = 0; r < world; ++r) {
            if (rank_need_ch[r] > 0 && rank_chunk_b[r] > 0) {
                const size_t nb = detail::split_ht_sat_mul(rank_need_ch[r], rank_chunk_b[r]);
                if (nb > hu.usable_bytes || sum_need_b > hu.usable_bytes - nb) need_fits_now = false;
                else sum_need_b += nb;
            }
        }
        for (size_t r = 0; r < world; ++r) {
            if (!rank_ctxs[r].valid || rank_need_ch[r] == 0 || alloc[r] == 0) continue;
            const size_t cur_ch = alloc[r] / rank_chunk_b[r];
            const size_t cur_pt = detail::split_ht_ceil_div(alloc[r], size_t(1) << 30);
            const size_t ref_pt = detail::split_ht_ceil_div(
                detail::split_ht_sat_mul(rank_need_ch[r], rank_chunk_b[r]), size_t(1) << 30);
            if (cur_pt == ref_pt) continue;
            const RankDemand d_al = eval_rank(rank_ctxs[r], alloc[r]);
            if (!d_al.active) {
                if (cur_ch > rank_need_ch[r] && need_fits_now) {
                    rank_cap_ch[r] = rank_need_ch[r];
                    changed = true;
                }
                continue;
            }
            if (cur_ch >= rank_need_ch[r] && cur_ch >= d_al.need_c) continue;
            if (d_al.need_c > cur_ch && cur_ch > rank_need_ch[r] && need_fits_now) {
                // Surplus chunks bumped PT overhead above what `cur_ch` covers: grow need only if
                // `d_al.need_c` is itself self-consistent and fits in usable_bytes; else cap at proven `rank_need_ch[r]`.
                const size_t add_b = detail::split_ht_sat_mul(d_al.need_c - rank_need_ch[r], rank_chunk_b[r]);
                const size_t d_al_b = detail::split_ht_sat_mul(d_al.need_c, rank_chunk_b[r]);
                const bool self_ok = (detail::split_ht_ceil_div(d_al_b, size_t(1) << 30) == cur_pt) ||
                                     ([&]() {
                                         const RankDemand chk = eval_rank(rank_ctxs[r], d_al_b);
                                         return chk.active && chk.need_c <= d_al.need_c;
                                     })();
                if (self_ok && add_b <= hu.usable_bytes - sum_need_b) {
                    sum_need_b += add_b;
                    rank_need_ch[r] = d_al.need_c;
                    rank_cap_ch[r] = high_cap ? rank_ctxs[r].max_chunks_cap
                                              : std::min(rank_ctxs[r].max_chunks_cap, d_al.need_c + 4u);
                    rank_weights[r] = d_al.weight;
                } else {
                    rank_cap_ch[r] = rank_need_ch[r];
                }
                changed = true;
            } else if (!need_fits_now && cur_ch < rank_need_ch[r] && cur_ch >= d_al.need_c) {
                // A far-lower PT bucket under partial RAM turned out self-consistent: lock it in.
                rank_need_ch[r] = cur_ch;
                rank_cap_ch[r] = high_cap ? rank_ctxs[r].max_chunks_cap
                                          : std::min(rank_ctxs[r].max_chunks_cap, cur_ch + 4u);
                rank_weights[r] = d_al.weight;
                changed = true;
            }
        }
        if (!changed) break;
        alloc = nemochonk_waterfill_ranked_chunks(
            hu.usable_bytes, rank_chunk_b, rank_min_ch, rank_need_ch, rank_cap_ch, rank_weights);
    }
    return alloc;
}

}  // namespace tqllm
