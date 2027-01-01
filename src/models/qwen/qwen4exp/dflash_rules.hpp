#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace tqllm::flashnext {

// DFlash2 drafter selection and multi-slot VRAM sizing rules (no CUDA) included by decode_rules.hpp.
enum class DrafterChoice { None, Mtp, Dflash2 };

// The fewest slots a bank keeps: every distinct expert of the largest verify block (drafts + 1 rows of topk), rounded up
// to 8 (5 drafts x top-10: 64; a small card's 3 drafts: 40), so layer_takes_waves keeps the split path at every bank size.
inline int verify_slot_min(int drafts, int topk) { return ((std::max(drafts, 0) + 1) * topk + 7) / 8 * 8; }

// Minimum expert slots/layer required to keep DFlash2 loaded under --np > 1:
// full-resident configs keep verify_slot_min(2, topk); partial-bank configs also keep at least np * topk slots so
// concurrent requests can batch without forcing serial fallback or starving shrink headroom.
inline int dflash_multi_verify_slots(int nslots, int topk, bool every_expert_resident) {
    const int base = verify_slot_min(2, topk);
    if (every_expert_resident) return base;
    return std::max(base, std::max(nslots, 1) * std::max(topk, 1));
}

// DFlash2 holds ~720 MiB of device memory that goes to expert banks when experts spill; prefer DFlash2 when every
// expert fits on device, and prefer MTP when experts spill (unless only DFlash2 was provided).
inline DrafterChoice select_drafter_by_residency(bool dflash_available, bool mtp_available, bool every_expert_resident) {
    if (dflash_available && (every_expert_resident || !mtp_available)) return DrafterChoice::Dflash2;
    if (mtp_available) return DrafterChoice::Mtp;
    return DrafterChoice::None;
}

// Reason DFlash2 stays unloaded when a drafter file is available, or nullptr when should_load_dflash permits loading.
// small_volta: a small card without m16n8 MMA (V100 16 GB). Its DFlash2 weights cost expert slots (230 vs 247 of 256
// per layer) and greedy decode measured 80.5 tok/s with DFlash2 vs 115.4 MTP-only (12-16, 3.3 ad3767b30, 16K context):
// with an MTP head it drafts with MTP and leaves DFlash2 unloaded (owner 12-16: DFlash2 on the 3090, not on the V100).
// has_mmproj only skips default auto-selection in tqserve (--np 1); any drafter passed to engine load is user-chosen
// (-md, --drafter dflash2, or manifest dflash=) and stays loaded so text wins while image requests are refused.
inline const char * dflash_skip_reason(int nslots, bool dflash_available, bool mtp_available,
                                       bool every_expert_resident, bool slots_auto, bool unified_memory,
                                       bool small_volta = false, bool /*has_mmproj*/ = false) {
    if (!dflash_available) return nullptr;
    if (small_volta && mtp_available) return "small card without m16n8 MMA prefers MTP";
    if (nslots <= 1) {
        if (slots_auto) return nullptr;
        if (select_drafter_by_residency(true, mtp_available, every_expert_resident) != DrafterChoice::Dflash2)
            return "partial expert residency with fixed slots prefers MTP";
        return nullptr;
    }
    if (!(every_expert_resident || unified_memory || slots_auto))
        return "fixed slot count on partial expert residency";
    if (select_drafter_by_residency(true, mtp_available, every_expert_resident) != DrafterChoice::Dflash2)
        return "insufficient free VRAM for full expert residency; prefers MTP";
    return nullptr;
}

// Single-slot runs load DFlash2 when auto-slots or residency picks it; multi-slot runs load it when every
// expert fits, on unified memory, or with auto-slots on a DFlash2-only card (post-bank capacity checks still drop
// it if slots or free VRAM fall short; dual-drafter spilling cards prefer MTP).
inline bool should_load_dflash(int nslots, bool dflash_available, bool mtp_available,
                               bool every_expert_resident, bool slots_auto, bool unified_memory,
                               bool small_volta = false, bool has_mmproj = false) {
    return dflash_available &&
           dflash_skip_reason(nslots, true, mtp_available, every_expert_resident, slots_auto, unified_memory,
                              small_volta, has_mmproj) == nullptr;
}

// Whether --drafter auto should drop the MTP expert bank after final KV allocation and bank sizing so coupled
// DFlash2 handles both greedy and sampled requests on full-resident Ampere+ single-slot text servers.
// Explicit manifest mtp= keeps MTP loaded; partial-resident cards (final_slots < experts), Volta small cards,
// --mmproj, --self-spec, multi-slot servers, and TQFN_KEEP_MTP_WITH_DFLASH=1 all keep MTP.
inline bool should_drop_mtp_for_dflash(bool has_mtp_cache, bool has_dflash, bool explicit_mtp,
                                       int nslots, int final_slots, int experts,
                                       bool volta_small, bool has_mmproj, bool has_mma,
                                       bool keep_mtp_flag, bool self_spec = false) {
    return has_mtp_cache && has_dflash && !explicit_mtp && nslots == 1 &&
           experts > 0 && final_slots >= experts && !volta_small &&
           !has_mmproj && has_mma && !keep_mtp_flag && !self_spec;
}

// Cap the DFlash2 tree budget to the per-request --draft-max cap when set, preserving the default budget otherwise.
inline int dflash_tree_budget(int tree_budget_cfg, int req_drafts, int max_drafts) noexcept {
    const int cap = std::max(1, max_drafts);
    const int base = std::clamp(tree_budget_cfg, 1, cap);
    return req_drafts > 0 ? std::min(base, req_drafts) : base;
}

// Whether a decode step uses DFlash2 tree drafting (explicit --self-spec takes precedence over DFlash2 trees).
inline bool should_use_dflash_tree(bool dfl_on, bool dfl, bool head, bool has_split, bool tree_enabled,
                                   bool dfl_tree_cfg, bool use_dcut, int dflash_want,
                                   bool self_spec_active) noexcept {
    return dfl_on && dfl && head && !has_split && tree_enabled && dfl_tree_cfg &&
           !use_dcut && dflash_want > 1 && !self_spec_active;
}

// Minimum post-bank free VRAM required to keep batched DFlash2 active (saturating on overflow).
// On small cards (16 GB), `keep_need` already includes `kSmallCardDflashKeepBytes` and both drafter and arena
// are allocated before bank sizing.
inline size_t batched_dflash_min_free_bytes(size_t keep_need, size_t arena_decode_bytes,
                                            size_t drafter_bytes, bool small_card = false) noexcept {
    if (small_card) return keep_need;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    const size_t dfl_extra = arena_decode_bytes > kMax - drafter_bytes ? kMax : arena_decode_bytes + drafter_bytes;
    return keep_need > kMax - dfl_extra ? kMax : keep_need + dfl_extra;
}

// Keep batched DFlash2 on full-resident cards only when post-bank free VRAM covers multi-slot keep, decode arena,
// and drafter-scale graph/KV headroom without shrinking resident banks; `FullMultiGraphs` stay disabled on partial banks.
inline bool batched_dflash_fits_after_banks(size_t free_after_banks, size_t keep_need,
                                            size_t arena_decode_bytes, size_t drafter_bytes,
                                            bool small_card = false) noexcept {
    return free_after_banks >= batched_dflash_min_free_bytes(keep_need, arena_decode_bytes, drafter_bytes, small_card);
}

// Whether initial size_banks() may raise its keep budget above auto_keep to preserve batched DFlash2:
// only multi-slot DFlash2-only runs where partial residency is allowed (nslots <= partial_np_max, i.e. 16).
// Dual-drafter runs (has_mtp) never use batched DFlash2 in spec_step() and fall back to MTP when non-resident;
// --np > 16 requires full residency, so shedding slots before the drop check would fail startup.
inline bool should_reserve_batched_dflash(bool multi_dfl, bool has_mtp, int nslots, int partial_np_max) noexcept {
    return multi_dfl && !has_mtp && nslots <= partial_np_max;
}

// Keep budget for initial size_banks() when batched DFlash2 reservation is enabled: reserves at least the
// batched_dflash_min_free_bytes() floor so bank sizing sheds a few slots instead of over-allocating resident
// banks and dropping batched DFlash2 when a display server holds a few hundred MiB. Small cards already include
// kSmallCardDflashKeepBytes in auto_keep.
inline size_t dflash_bank_keep_bytes(size_t auto_keep, size_t keep_dfl_base,
                                     size_t arena_decode_bytes, size_t drafter_bytes,
                                     bool small_card = false) noexcept {
    if (small_card) return auto_keep;
    return std::max(auto_keep, batched_dflash_min_free_bytes(keep_dfl_base, arena_decode_bytes, drafter_bytes, false));
}

// Keep budget for a post-bank lockstep resize: when batched DFlash2 was reserved, is still active, and this rank
// still meets post_need (peer-triggered resize under --split layer), keep bank_keep instead of regrowing past the floor.
inline size_t post_bank_resize_keep_bytes(bool reserve_batched_dfl, bool drafter_active,
                                          size_t free_after, size_t post_need, size_t bank_keep) noexcept {
    return (reserve_batched_dfl && drafter_active && free_after >= post_need)
        ? std::max(post_need, bank_keep)
        : post_need;
}

// --split layer: every rank must agree before loading or keeping batched DFlash2, so block sizes never diverge.
inline bool split_keep_batched_dflash(const std::vector<int> & per_rank_keep) {
    if (per_rank_keep.empty()) return false;
    for (const int k : per_rank_keep) if (!k) return false;
    return true;
}

}  // namespace tqllm::flashnext
