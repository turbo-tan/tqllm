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

}  // namespace tqllm
