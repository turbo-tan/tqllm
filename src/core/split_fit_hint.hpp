#pragma once
// Optional measured context-fit bounds reported by an engine load to SplitFit (--fit).
#include <algorithm>
#include <cstdint>

namespace tqllm {

inline constexpr uint32_t kSplitFitAlign = 1024;

struct SplitFitHint {
    uint32_t tier_fit_ctx = 0;     // measured max context keeping the host tier (kSplitFitAlign-aligned; 0 = unknown, 1 = < align)
    uint32_t no_tier_fit_ctx = 0;  // measured max context without the host tier (kSplitFitAlign-aligned; 0 = unknown, 1 = < align)
};

// Exact context upper bound (aligned down to kSplitFitAlign, 1 when < align, 0 when kv_per_pos == 0) from one measured load:
// `have_bytes` vs `need_bytes` at `ctx`, where changing context moves VRAM by `kv_per_pos` bytes per token.
inline uint32_t fit_ctx_from_headroom(uint32_t ctx, uint64_t have_bytes, uint64_t need_bytes, uint64_t kv_per_pos) {
    if (!kv_per_pos) return 0;
    if (have_bytes >= need_bytes) {
        const uint64_t add = (have_bytes - need_bytes) / kv_per_pos;
        const uint64_t total = uint64_t(ctx) + add;
        const uint32_t aligned = uint32_t(std::min<uint64_t>(total, uint64_t(UINT32_MAX)) / kSplitFitAlign * kSplitFitAlign);
        return aligned ? aligned : 1u;
    }
    const uint64_t deficit = need_bytes - have_bytes;
    const uint64_t trim = (deficit + kv_per_pos - 1u) / kv_per_pos;
    if (trim >= ctx) return 1u;
    const uint32_t aligned = uint32_t(ctx - trim) / kSplitFitAlign * kSplitFitAlign;
    return aligned ? aligned : 1u;
}

// Exact context upper bound (aligned down to kSplitFitAlign, 1 when < align, 0 when `kv_bytes_for(ctx) == 0`) from one
// measured load when KV and auxiliary context buffers grow in steps (e.g. VMM 2 MiB granules). `kv_bytes_for(c)` must be
// monotonically non-decreasing in `c`.
template <class Fn>
inline uint32_t fit_ctx_from_kv_cost(uint32_t ctx, uint64_t have_bytes, uint64_t need_bytes, Fn && kv_bytes_for) {
    const uint64_t cur_kv = kv_bytes_for(ctx);
    if (!cur_kv) return 0;
    uint64_t kv_budget = 0;
    if (have_bytes >= need_bytes) {
        const uint64_t add = have_bytes - need_bytes;
        kv_budget = (add > UINT64_MAX - cur_kv) ? UINT64_MAX : cur_kv + add;
    } else {
        const uint64_t deficit = need_bytes - have_bytes;
        if (deficit >= cur_kv) return 1u;
        kv_budget = cur_kv - deficit;
    }
    const uint32_t max_aligned = UINT32_MAX / kSplitFitAlign * kSplitFitAlign;
    uint32_t hi = ctx;
    if (have_bytes > need_bytes) {
        hi = std::max<uint32_t>(kSplitFitAlign, ctx / kSplitFitAlign * kSplitFitAlign);
        while (hi < max_aligned && kv_bytes_for(hi) <= kv_budget) {
            const uint64_t next = std::min<uint64_t>(uint64_t(hi) * 2u, uint64_t(max_aligned));
            const uint32_t next_a = uint32_t(next / kSplitFitAlign * kSplitFitAlign);
            if (next_a <= hi) break;
            hi = next_a;
        }
        if (kv_bytes_for(hi) <= kv_budget) return hi;
    }
    if (kv_bytes_for(kSplitFitAlign) > kv_budget) return 1u;
    uint32_t lo_blk = 1u;
    uint32_t hi_blk = hi / kSplitFitAlign;
    if (hi_blk < 1u) return 1u;
    while (lo_blk < hi_blk) {
        const uint32_t mid_blk = lo_blk + (hi_blk - lo_blk + 1u) / 2u;
        if (kv_bytes_for(mid_blk * kSplitFitAlign) <= kv_budget) lo_blk = mid_blk;
        else hi_blk = mid_blk - 1u;
    }
    return lo_blk * kSplitFitAlign;
}

}  // namespace tqllm
