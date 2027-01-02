#pragma once

// Pure CPU planning and placement rules for DeepSeek-V4.1 CUDA (no CUDA headers):
// - Expert bank VRAM budget and layer-major prefill window sizing.
// - Bank-borrow deficit calculation for on-demand prefill workspace allocation.
// - Post-prefill hot-expert-preserving lot packing (exact: output is invariant to lot order).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "expert_bank_plan.hpp"
#include "host_expert_tier.hpp"
#include "host_tier_cpu_exec.hpp"
#include "prefill_windows.hpp"

namespace tqllm {

inline constexpr int kDs41PlanChunk = 64;
inline constexpr int kDs41PlanAttnChunk = 960;
inline constexpr int kDs41PlanPrefillBaseMax = 4096;
inline constexpr int kDs41PlanPrefillMax = 16384;
inline constexpr int kDs41PlanBatchAssign = 4096;
inline constexpr int kDs41PlanTailTokens = 256;
inline constexpr int kDs41TempBankSlots = 48;
inline constexpr int kDs41RefillSeedSlots = 16;
inline constexpr int kDs41PeerDripExperts = 12;      // max GGUF-repack experts per peer step (fallback cap)
inline constexpr int kDs41PeerDripExpertsTier = 24;  // max host-tier experts per peer step (time-budgeted cap)
inline constexpr int kDs41IdleDrainMs = 250;         // drain_idle's refill budget between requests
inline constexpr int kDs41VerifyMax = 8;             // max tokens per speculative verify pass (1 + up to 7 drafts)
inline constexpr int kDs41PrefixSlack = 1024;        // SWA ring slack for prefix reuse and DSpark context ring
inline constexpr int kDs41LargePrefixSlack = 8192;   // stripped-<think> SWA rewind slack on >=16K multi-turn context
inline constexpr int kDs41DefaultSuffixDraft = 6;    // default SuffixCopy draft length when --draft-max is 0
inline constexpr int kDs41VerifyDedupCols = 8;       // matches tqllm_cuda::kDedupCols
inline constexpr int kDs41VerifyDedupStride = 2 + 2 * kDs41VerifyDedupCols;  // matches tqllm_cuda::kDedupStride
inline constexpr size_t kDs41HostTierChunk = size_t(512) << 20;  // elastic pinned host tier chunk (matches Flash-Next)
inline constexpr uint64_t kDs41RebalanceVramPtSpare = uint64_t(64) << 20;  // receiver page-table VRAM headroom during rebalance
inline constexpr size_t kDs41MinDecodeReserve = size_t(384) << 20;
inline constexpr size_t kDs41MinIntegratedReserve = size_t(12) << 30;  // unified-memory (GB10) OS + page + scratch floor
inline constexpr size_t kDs41PrefillMargin = size_t(384) << 20;
inline constexpr size_t kDs41BorrowSpare = size_t(256) << 20;
inline constexpr size_t kDs41AllocSlack = size_t(32) << 20;

// Effective SWA ring capacity: scales prefix-rewind slack up to 8192 rows on >=16K prompt-cached sessions
// (~280 MiB total across 40 FP16 SWA layers) so multi-turn agent histories that strip <think>...</think>
// blocks >1024 tokens never invalidate the 15K-100K prefix KV cache.
inline int ds41_swa_ring_rows(uint32_t ctx, int sliding_window, int chunk, bool prompt_reuse) noexcept {
    const int slack = (prompt_reuse && ctx >= 16384u)
                          ? std::min<int>(int(ctx / 4u), kDs41LargePrefixSlack)
                          : kDs41PrefixSlack;
    const int want = std::max(chunk - 1, slack);
    return int(std::min<int64_t>(int64_t(ctx), int64_t(sliding_window) + int64_t(want)));
}

// Effective free-memory floor kept outside expert banks:
// - Discrete GPUs (or <=1 GiB synthetic fixtures): max(keep_free, 384 MiB).
// - Unified-memory GPUs (GB10, integrated == true) serving >1 GiB MoE models: max(keep_free, 12 GiB + extra_host_bytes)
//   so auto-fit without explicit -fitt never starves the Linux OS / user space down to <2 GiB MemAvailable.
inline size_t ds41_effective_keep_free(size_t keep_free, bool integrated, size_t total_routed_bytes,
                                       size_t extra_host_bytes = 0) noexcept {
    if (integrated && total_routed_bytes > (size_t(1) << 30)) {
        return std::max(keep_free, kDs41MinIntegratedReserve + extra_host_bytes);
    }
    return std::max(keep_free, kDs41MinDecodeReserve);
}

// Whether direct GGUF expert loads (when no HostExpertTier is active) should bypass OS page cache via O_DIRECT:
// - True on unified-memory GPUs (host_coherent_mem, e.g. GB10) for >1 GiB models so GGUF slices never
//   double-buffer in Linux page cache alongside unified-RAM GPU banks and push user/Engram memory into swap.
// - True on partial-VRAM discrete GPUs when the model exceeds physical host RAM.
inline bool ds41_should_bypass_loader_page_cache(bool host_coherent_mem, bool any_partial_experts,
                                                 size_t model_experts_bytes, size_t model_total_bytes,
                                                 uint64_t host_total_ram) noexcept {
    const size_t big = std::max(model_experts_bytes, model_total_bytes);
    if (big <= (size_t(1) << 30)) return false;
    if (host_coherent_mem) return true;
    return any_partial_experts && host_total_ram > 0 && uint64_t(big) > host_total_ram;
}

struct Ds41WorkShape {
    int hidden = 0;
    int hc_mult = 0;
    int ff_exp = 0;
    int top_k = 0;
    int n_experts = 0;
    int head_dim = 0;
    int n_heads = 0;
    int q_lora_rank = 0;
    int o_groups = 1;
    int o_lora_rank = 0;
    int indexer_heads = 0;
    int indexer_top_k = 0;
    int block_stride = 0;
    int max_slots = 0;
    int chunk = kDs41PlanChunk;
};

// Request-specific candidate-mask row stride: ceil(absolute_end / block_size), clamped to engine maximum.
inline int ds41_prefill_candidate_stride(int maximum, int block_size, size_t absolute_end) {
    if (maximum <= 0 || block_size <= 0 || absolute_end == 0) return 0;
    const size_t blk = size_t(block_size);
    const size_t need = (absolute_end - 1) / blk + 1;
    return int(std::min<size_t>(size_t(maximum), need));
}

// Geometric capacity rounding for prefill candidate buffer allocation so growing multi-turn sessions
// do not reallocate pf_work on every turn while keeping exact per-request relay/kernel strides.
inline int ds41_alloc_candidate_stride(int maximum, int need) {
    if (maximum <= 0 || need <= 0) return 0;
    size_t cap = 64;
    while (cap < size_t(need) && cap < size_t(maximum)) cap <<= 1;
    return int(std::min<size_t>(size_t(maximum), std::max<size_t>(size_t(need), cap)));
}

// Attention super-chunk size that fits 2 * q/attended inside down_b on large windows while keeping
// a 256-token floor so 512-2K prompts do not fragment into tiny qb/oa/ob GEMMs.
inline int ds41_prefill_attn_chunk(const Ds41WorkShape &s, int w) {
    if (w <= 0) return 0;
    const int base = std::max(1, s.chunk);
    const int floor_chunk = std::max(base, 256);
    const size_t q_row = size_t(std::max(1, s.n_heads)) * size_t(std::max(1, s.head_dim)) * sizeof(float);
    const size_t down_b = size_t(w) * size_t(std::max(1, s.top_k)) * size_t(std::max(1, s.hidden)) * 2u;
    const size_t fit = q_row > 0 ? down_b / (2u * q_row) : size_t(kDs41PlanAttnChunk);
    const int aligned = int((fit / size_t(base)) * size_t(base));
    return std::min(w, std::min(kDs41PlanAttnChunk, std::max(floor_chunk, aligned)));
}

inline constexpr int kDs41MaxTcAttnSplits = 8;
static_assert(kDs41MaxTcAttnSplits >= 4 && kDs41MaxTcAttnSplits <= 32);

// True when DS4.1 decode/verify attention is eligible for the Dual-FP16 TC Split-K kernel
// (matches the geometry/ring preconditions of ds41_sparse_attn_mqa_tc_split on CUDA and HIP).
inline bool ds41_tc_attn_eligible(bool compact_ckv, int head_dim, int n_heads,
                                  int sliding_window, int ring_rows, bool has_tc_device) noexcept {
    return compact_ckv && has_tc_device && head_dim == 512 && n_heads >= 16 &&
           sliding_window > 0 && ring_rows >= sliding_window &&
           ring_rows <= std::numeric_limits<int>::max() / 2;
}

// Derive Split-K decode attention splits from GPU SM count and head blocks.
// Cap the Dual-FP16 TC path (16 heads/CTA) at kDs41MaxTcAttnSplits: beyond 8 splits, extra Q
// reloads and partial-buffer write/read traffic outweigh the KV read on both T=1 decode and
// T=2..8 verify (which reuse `attn_splits` for 0-ULP decode/verify parity) while inflating
// `attn_split_buf`.
inline int ds41_attn_splits(int n_heads, int sm_count, bool tc_path) {
    const int h_per_cta = tc_path ? 16 : 8;
    const int max_splits = tc_path ? kDs41MaxTcAttnSplits : 32;
    const int head_blocks = std::max(1, (std::max(1, n_heads) + h_per_cta - 1) / h_per_cta);
    const int target_ctas = sm_count > 0 ? std::max(64, sm_count * 2) : 128;
    const int splits = (target_ctas + head_blocks - 1) / head_blocks;
    return std::clamp(splits, 4, max_splits);
}

// Per-token Split-K splits for multi-token verify (T = 2..kDs41VerifyMax) fitting inside `max_total_slots`.
inline int ds41_verify_attn_splits(int n_heads, int sm_count, int n_tokens, int max_total_slots) {
    if (n_tokens <= 1 || n_tokens > kDs41VerifyMax || max_total_slots < 2 * n_tokens) return 0;
    const int head_blocks = std::max(1, (std::max(1, n_heads) + 15) / 16);
    const int target_ctas = sm_count > 0 ? std::max(64, sm_count * 2) : 128;
    const int want = (target_ctas + head_blocks * n_tokens - 1) / (head_blocks * n_tokens);
    const int cap = std::min(kDs41MaxTcAttnSplits, max_total_slots / n_tokens);
    return std::clamp(want, 2, cap);
}

// Shared Split-K factor for small-row FP32 GEMV (`mv_f32_splitk`): returns 0 when unsplit `mv_f32`
// should run, or a split count in [2, min(16, partial_cap / (n * rows))]. Used by both the main
// projection path and the overlapped mHC decode stream so 1-token decode stays bit-exact with
// 1-token prefill across every GPU SM count (including <=36-SM cards like RTX 5060 Ti).
inline int ds41_f32_mv_splits(int rows, int cols, int n, int sm_count, size_t partial_cap) {
    if (cols < 1024 || rows <= 0 || n <= 0 || sm_count <= 0) return 0;
    const size_t out_rows = size_t(n) * size_t(rows);
    if (out_rows >= size_t(sm_count) || out_rows * 2u > partial_cap) return 0;
    const size_t target = size_t(sm_count) * 2u;
    const size_t max_sp = std::min<size_t>(16u, partial_cap / out_rows);
    return int(std::clamp<size_t>(1u + (target - 1u) / out_rows, 2u, max_sp));
}

// Shared layout arithmetic for Ds41PrefillWork so ds41_prefill_work_bytes() and ensure_prefill_work()
// never drift on chunk sizes, aliasing boundaries, or 256-byte alignments.
struct Ds41PrefillLayout {
    int batch_cap = 0, tiles_cap = 0, attn_chunk = 0;
    size_t q_bytes = 0, q_pitch = 0, down_bytes = 0, shared_bytes = 0;
    size_t o_mid_elems = 0, o_mid_pitch = 0, gin_elems = 0, gin_pitch = 0, gout_elems = 0;
    bool alias_q = false;
    size_t bg_b = 0, bu_b = 0, ba_b = 0, bd_b = 0;
};

inline constexpr size_t ds41_align256(size_t b) noexcept { return (b + 255u) & ~size_t(255u); }

inline Ds41PrefillLayout ds41_prefill_layout(const Ds41WorkShape &s, int w) {
    Ds41PrefillLayout l{};
    if (w <= 0) return l;
    const size_t H = size_t(s.hidden), F = size_t(s.ff_exp), K = size_t(s.top_k);
    const size_t D = size_t(s.head_dim), heads = size_t(s.n_heads);
    const size_t max_slots = size_t(std::max(0, s.max_slots));
    l.batch_cap = int(std::min<size_t>(size_t(kDs41PlanBatchAssign), size_t(w) * K));
    l.tiles_cap = int(max_slots) + l.batch_cap;
    l.attn_chunk = ds41_prefill_attn_chunk(s, w);
    const size_t attn_s = size_t(l.attn_chunk);
    l.q_bytes = attn_s * heads * D * sizeof(float);
    l.q_pitch = ds41_align256(l.q_bytes);
    l.down_bytes = size_t(w) * K * H * 2;  // __nv_bfloat16 = 2 bytes
    l.shared_bytes = std::max(size_t(2) * l.q_pitch, l.down_bytes);
    const size_t og = size_t(std::max(1, s.o_groups));
    l.o_mid_elems = attn_s * og * size_t(s.o_lora_rank);
    l.o_mid_pitch = ds41_align256(l.o_mid_elems * sizeof(float));
    l.gin_elems = (og > 1 && heads > 0) ? attn_s * (heads * D / og) : 0;
    l.gin_pitch = ds41_align256(l.gin_elems * sizeof(float));
    l.gout_elems = (og > 1 && heads > 0) ? attn_s * size_t(s.o_lora_rank) : 0;
    l.alias_q = heads > 0 && l.q_bytes > 0 && (l.o_mid_pitch + l.gin_pitch + l.gout_elems * sizeof(float) <= l.q_pitch);
    l.bg_b = ds41_align256(size_t(l.batch_cap) * F * 2);
    l.bu_b = ds41_align256(size_t(l.batch_cap) * F * 2);
    l.ba_b = ds41_align256(size_t(l.batch_cap) * F * 2);
    l.bd_b = ds41_align256(size_t(l.batch_cap) * H * 2);
    return l;
}

// Device bytes needed by Ds41PrefillWork for a layer-major window of `w` tokens.
inline size_t ds41_prefill_work_bytes(const Ds41WorkShape &s, int w, size_t mq_x_bytes, size_t mq_a_bytes) {
    if (w <= 0) return 0;
    const Ds41PrefillLayout l = ds41_prefill_layout(s, w);
    const size_t H = size_t(s.hidden), hc = size_t(s.hc_mult), F = size_t(s.ff_exp), K = size_t(s.top_k);
    const size_t D = size_t(s.head_dim), E = size_t(s.n_experts);
    const size_t max_slots = size_t(std::max(0, s.max_slots));
    const size_t per_tok =
        (hc * H + H) * sizeof(float) + H * 2 +  // __half
        (hc + hc + hc * hc + hc * (2 + hc)) * sizeof(float) +
        (size_t(s.q_lora_rank) + D + E + size_t(s.indexer_heads)) * sizeof(float) +
        K * (sizeof(int) + sizeof(float)) +
        size_t(s.indexer_top_k + 1) * sizeof(int) + size_t(s.block_stride);
    const size_t attn_bytes = l.alias_q ? 0 : (l.o_mid_elems + l.gin_elems + l.gout_elems) * sizeof(float);
    const size_t batch_cap = size_t(l.batch_cap);
    const size_t batch_bytes =
        batch_cap * (H * 4 + F * 6 + 4 * sizeof(int)) + mq_x_bytes + mq_a_bytes +
        size_t(l.tiles_cap) * 8 + 2 * max_slots * sizeof(int) +  // int2 = 8 bytes; double-buffered counts/tok/asg
        2 * max_slots * std::min<size_t>(size_t(w), batch_cap) * sizeof(int);
    return size_t(w) * per_tok + l.shared_bytes + batch_bytes + attn_bytes + kDs41AllocSlack;
}

struct Ds41BudgetDecision {
    size_t budget = 0;
    size_t reserve = 0;
    bool fits = false;
};

// Choose expert bank byte budget from currently free VRAM.
// When bank borrowing is enabled for layer-major prefill, only the decode reserve (keep_free / 384 MiB + padding)
// is kept outside the banks, maximizing resident decode expert slots; prefill borrows banks temporarily when needed.
inline Ds41BudgetDecision ds41_choose_expert_budget(size_t free_bytes, size_t keep_free, size_t padding,
                                                    size_t min_bank, size_t explicit_budget) {
    const size_t reserve = std::max(keep_free, kDs41MinDecodeReserve) + padding;
    const size_t available = free_bytes > reserve ? free_bytes - reserve : 0;
    const size_t budget = explicit_budget ? explicit_budget : available;
    const bool fits = budget <= available && budget >= min_bank;
    return {budget, reserve, fits};
}

// Maximum device bytes we can reclaim during prefill by lending up to half of the banked layers
// (keeping at least one layer unborrowed and leaving room for one temporary bank of `temp_slots`).
inline size_t ds41_borrowable_bank_bytes(const std::vector<size_t> &bank_bytes, size_t max_temp_bank_bytes) {
    std::vector<size_t> active;
    active.reserve(bank_bytes.size());
    for (size_t b : bank_bytes)
        if (b > 0) active.push_back(b);
    if (active.size() < 2) return 0;
    std::sort(active.begin(), active.end(), std::greater<size_t>());
    const size_t max_lend = std::max<size_t>(1, active.size() / 2);
    size_t sum = 0;
    for (size_t i = 0; i < max_lend; ++i) sum += active[i];
    return sum > max_temp_bank_bytes ? sum - max_temp_bank_bytes : 0;
}

// Pick the largest layer-major prefill window in [2 * chunk, max_win] fitting within `avail_bytes`.
inline int ds41_choose_prefill_window(size_t avail_bytes, int max_win, int chunk,
                                      const std::function<size_t(int)> &work_bytes) {
    if (chunk <= 0 || max_win < 2 * chunk) return 0;
    const int top = (max_win / chunk) * chunk;
    for (int w = top; w >= 2 * chunk; w -= chunk) {
        if (work_bytes(w) <= avail_bytes) return w;
    }
    return 0;
}

// Cap the borrowed layer-major prefill window across hardware and parallelism modes:
// - Multi-GPU --split layer (split_world > 1):
//   - When combined VRAM + pinned host tier cover >=85% of the rank's routed experts and the full model
//     fits in host RAM (!prefer_wide_window), cap at 4096 tokens so ranks overlap micro-batches in the pipeline.
//   - When routed experts exceed combined VRAM + RAM or the full model exceeds host RAM (prefer_wide_window == true:
//     large GGUF or EXL3), allow up to kDs41PlanPrefillMax (16384) tokens when the host tier covers the borrowed
//     bytes, so active experts are swept once instead of re-read across multiple passes and all ranks agree on the
//     same window during split-window sync.
// - Single-GPU (split_world <= 1) allows up to kDs41PlanPrefillMax tokens when free VRAM covers it without borrowing,
//   or when every layer holds >=25 % of experts and the pinned host tier covers the borrowed bytes.
inline int ds41_prefill_window_limit(size_t capacity, size_t free_headroom, int chunk,
                                     const std::function<size_t(int)> &work_bytes,
                                     int n_experts, int min_slots, size_t host_tier_bytes,
                                     size_t borrow_at_max_bytes, int split_world = 1,
                                     bool prefer_wide_window = false) {
    const int base_max = int(std::min<size_t>(capacity, size_t(kDs41PlanPrefillBaseMax)));
    const int cap_max = int(std::min<size_t>(capacity, size_t(kDs41PlanPrefillMax)));
    const bool fast_refill = host_tier_bytes > 0 && host_tier_bytes >= borrow_at_max_bytes;
    if (split_world > 1) {
        if (prefer_wide_window && fast_refill && n_experts > 0 && min_slots >= 16) return cap_max;
        return base_max;
    }
    const bool wide_banks = n_experts > 0 && min_slots > 0 && int64_t(min_slots) * 4 >= int64_t(n_experts);
    if (wide_banks && fast_refill) return cap_max;
    const int no_borrow = ds41_choose_prefill_window(free_headroom, cap_max, chunk, work_bytes);
    return std::max(base_max, no_borrow);
}

// Time-budgeted peer refill byte cap: scales automatically with PCIe generation, host-tier vs
// CPU-repack speed, and actual upstream/downstream relay wait instead of a fixed expert count.
inline size_t ds41_peer_drip_budget(double relay_wait_us, double bytes_per_us,
                                    size_t max_slot_bytes, bool has_host_tier) {
    if (!max_slot_bytes) return 0;
    const int max_exp = has_host_tier ? kDs41PeerDripExpertsTier : kDs41PeerDripExperts;
    const size_t ceiling = size_t(max_exp) * max_slot_bytes;
    if (relay_wait_us <= 0.0 || bytes_per_us <= 0.0) {
        const int init_exp = has_host_tier ? 6 : 3;
        return std::min(ceiling, size_t(init_exp) * max_slot_bytes);
    }
    const double target = relay_wait_us * 0.70 * bytes_per_us;
    if (target < double(max_slot_bytes)) return max_slot_bytes;
    return std::min(ceiling, size_t(target));
}

// Time-budgeted async VRAM promotion byte cap:
// - Single-GPU (!multi_gpu): returns 1 (promote_async_batch admits at most 1 valid item per step).
// - Multi-GPU (multi_gpu): keeps total DMA (up to ~2x slot bytes for D2H demote + H2D promote)
//   within 35% of the measured peer relay wait window, clamped to [1, 3] * max_slot_bytes.
inline size_t ds41_peer_async_promote_budget(bool multi_gpu, double relay_wait_us,
                                             double pcie_h2d_gbps, double drip_bw_bpus,
                                             size_t max_slot_bytes) {
    return host_tier_peer_async_promote_budget(multi_gpu, relay_wait_us, pcie_h2d_gbps, drip_bw_bpus,
                                               max_slot_bytes, /*max_peer_promotes=*/4,
                                               /*unknown_peer_promotes=*/3);
}

// Estimate average resident expert slots per layer for multi-GPU layer-split cost balancing from real
// cluster free VRAM, falling back to 128 when free VRAM is unknown (unit tests or zero budget).
inline uint64_t ds41_estimate_split_slots(uint64_t total_free_budget, uint64_t non_expert_bytes,
                                          uint64_t slot_bytes_sum, int n_experts_used, int n_experts) {
    const uint64_t lo = uint64_t(std::max(1, n_experts_used));
    const uint64_t hi = uint64_t(std::max(int(lo), n_experts));
    if (!total_free_budget || !slot_bytes_sum) return std::min(hi, std::max<uint64_t>(lo, 128));
    if (total_free_budget <= non_expert_bytes) return lo;
    const uint64_t est = (total_free_budget - non_expert_bytes) / slot_bytes_sum;
    return std::clamp(est, lo, hi);
}

// Apply 12% elastic headroom to partial-VRAM split slot estimates so prefer_clean_cuts() can shift
// +/-1..2 layers to a zero-relay clean cut (e.g. cut 20 on DS41) instead of hitting 99% budget saturation.
// Full-VRAM clusters (est >= n_experts) keep exact costs with zero artificial slack.
inline uint64_t ds41_split_elastic_slots(uint64_t total_free_budget, uint64_t non_expert_bytes,
                                         uint64_t slot_bytes_sum, int n_experts_used, int n_experts) {
    const uint64_t est = ds41_estimate_split_slots(total_free_budget, non_expert_bytes, slot_bytes_sum, n_experts_used, n_experts);
    const uint64_t lo = uint64_t(std::max(1, n_experts_used));
    const uint64_t hi = uint64_t(std::max(int(lo), n_experts));
    if (!total_free_budget || est >= hi) return est;
    return std::max(lo, (est * 88u) / 100u);
}

inline uint64_t ds41_pct_of(uint64_t x, uint64_t pct) {
    return (x / 100u) * pct + ((x % 100u) * pct) / 100u;
}

// Whether combined VRAM banks + pinned host tier cover less than 85% of this rank's routed experts.
// When true, OS page cache must be dropped after direct reads (preventing double-caching / swap)
// and multi-GPU layer-major prefill unlocks 8192-token 1-pass windows to avoid reading cold experts twice.
// Distribute `total` tokens evenly across windows while absorbing a small overflow tail (up to max(2*chunk, pf_window/8),
// capped by `max_win_cap`) into the existing floor(total / pf_window) windows when >= 2 windows already run.
inline int ds41_balanced_prefill_window(int total, int pf_window, int chunk, int max_win_cap = kDs41PlanPrefillMax) {
    if (total > 0 && pf_window > 0 && pf_window < kDs41PlanPrefillBaseMax) return std::min(total, pf_window);
    return balanced_prefill_window(total, pf_window, std::min(max_win_cap, pf_window + std::max(chunk * 2, pf_window / 8)));
}

inline bool ds41_host_tier_partial_ram(size_t tier_bytes, size_t rank_experts_bytes,
                                       size_t vram_bank_bytes = 0) {
    return host_tier_partial_ram(tier_bytes, rank_experts_bytes, vram_bank_bytes);
}

// Whether HostTier alone covers less than 95% of this rank's routed experts and therefore needs
// frequency-gated admission and scan-resistant prefill streaming (keeping L1/L2 disjoint across prefill
// while non-partial ranks keep decode residency inclusive with zero decode D2H demotes).
// Keeping these guards on even when VRAM + HostTier >= 85% prevents VRAM duplicates and prefill scans
// from collapsing unique L1+L2 coverage down to L2 alone and wiping warm decode experts across turns.
inline bool ds41_host_tier_needs_scan_guard(size_t tier_bytes, size_t rank_experts_bytes) {
    if (!tier_bytes || !rank_experts_bytes) return false;
    // Overflow-safe ceil(95%): rank - floor(rank / 20), so 18/19 (94.74%) stays guarded while 19/20 (95.0%) clears.
    const size_t thresh95 = rank_experts_bytes - (rank_experts_bytes / 20u);
    return tier_bytes < thresh95;
}

inline bool ds41_host_tier_needs_copy_back(size_t tier_bytes, size_t rank_experts_bytes,
                                           size_t vram_bank_bytes = 0) {
    return host_tier_needs_copy_back(tier_bytes, rank_experts_bytes, vram_bank_bytes);
}

inline bool ds41_host_tier_disjoint_copy_back(size_t tier_bytes, size_t rank_experts_bytes,
                                              size_t vram_bank_bytes) {
    return host_tier_disjoint_copy_back(tier_bytes, rank_experts_bytes, vram_bank_bytes);
}

// Whether disjoint VRAM + HostTier combined cover virtually all (>= 98%) of this rank's routed experts,
// leaving no cyclic-eviction cliff on full 384-expert prefill scans even with scan_guard disabled.
inline bool ds41_host_tier_disjoint_covers_rank(size_t tier_bytes, size_t rank_experts_bytes,
                                                size_t vram_bank_bytes) {
    if (!tier_bytes || !rank_experts_bytes) return true;
    const size_t covered = vram_bank_bytes >= rank_experts_bytes - tier_bytes
                               ? rank_experts_bytes
                               : (tier_bytes + vram_bank_bytes);
    // Overflow-safe ceil(98%): rank - floor(rank / 50), so 88-97% stays scan-guarded while >= 98% clears.
    const size_t thresh98 = rank_experts_bytes - (rank_experts_bytes / 50u);
    return covered >= thresh98;
}

// Effective HostTier residency and scan-guard policy for one rank, composed in one place so callers and tests
// never diverge on the disjoint copy-back vs inclusive scan-guard boundary.
struct Ds41HostTierMode {
    bool disjoint_cb = false;
    bool copy_back = false;
    bool true_partial_ram = false;
    bool partial_ram = false;
    bool scan_guard = false;
    bool decode_exclusive = false;
};

inline Ds41HostTierMode ds41_host_tier_mode(size_t attached_bytes, size_t rank_experts_bytes,
                                            size_t vram_bank_bytes) {
    Ds41HostTierMode m{};
    m.disjoint_cb = ds41_host_tier_disjoint_copy_back(attached_bytes, rank_experts_bytes, vram_bank_bytes);
    m.copy_back = m.disjoint_cb || ds41_host_tier_needs_copy_back(attached_bytes, rank_experts_bytes, vram_bank_bytes);
    m.true_partial_ram = ds41_host_tier_partial_ram(attached_bytes, rank_experts_bytes,
                                                    m.copy_back ? vram_bank_bytes : 0u);
    m.partial_ram = m.disjoint_cb || m.true_partial_ram;
    // Only disable scan_guard under disjoint copy-back when VRAM + HostTier combined cover >= 98% of the rank
    // (where full 384-expert prefill scans cannot trigger Belady cyclic LRU eviction). At 85-97% combined
    // coverage (e.g. TQLLM_HOST_TIER=96 at 88.2%), keep scan_guard ON alongside disjoint copy-back so cold
    // prefill tail misses stream via read_into() without evicting warm HostTier residents.
    const bool disjoint_full =
        m.disjoint_cb && ds41_host_tier_disjoint_covers_rank(attached_bytes, rank_experts_bytes, vram_bank_bytes);
    m.scan_guard = m.true_partial_ram ||
                   (!disjoint_full && ds41_host_tier_needs_scan_guard(attached_bytes, rank_experts_bytes));
    m.decode_exclusive = m.true_partial_ram && !m.copy_back;
    return m;
}

// Effective full-coverage chunk floor for DS4.1 rebalancing: uses `disjoint_holds_all` only when
// disjoint copy-back is active now and stays active there; else returns `inclusive_holds_all`.
inline int ds41_host_tier_effective_holds_all(int disjoint_holds_all, int inclusive_holds_all,
                                              size_t chunk_bytes, size_t total_bytes,
                                              size_t vram_bytes, bool copy_back_now) noexcept {
    if (disjoint_holds_all > 0 && copy_back_now && chunk_bytes > 0) {
        const size_t dj_b = (size_t(disjoint_holds_all) > std::numeric_limits<size_t>::max() / chunk_bytes)
                                ? std::numeric_limits<size_t>::max()
                                : (size_t(disjoint_holds_all) * chunk_bytes);
        if (ds41_host_tier_mode(dj_b, total_bytes, vram_bytes).copy_back) return disjoint_holds_all;
    }
    return inclusive_holds_all;
}

// Compute multi-GPU HostTier split weights proportional to each rank's non-VRAM expert deficit
// (rank_experts_bytes - rank_vram_est_bytes) so mixed-quant or asymmetric splits never over-allocate
// one rank past 100% while starving another rank of pinned host blocks.
inline void ds41_host_tier_deficit_weights(size_t rank_experts_bytes, size_t model_experts_bytes,
                                           size_t rank_vram_est_bytes, int local_ranks,
                                           double &rank_weight, double &total_weight) {
    host_tier_deficit_weights(rank_experts_bytes, model_experts_bytes, rank_vram_est_bytes, local_ranks,
                              rank_weight, total_weight);
}

inline bool ds41_host_tier_should_discard_pages(bool partial_ram, size_t attached_bytes,
                                                size_t rank_experts_bytes, size_t model_experts_bytes,
                                                uint64_t host_total_ram, bool model_exceeds_ram = false) {
    return host_tier_should_discard_pages(partial_ram, attached_bytes, rank_experts_bytes, model_experts_bytes,
                                          host_total_ram, model_exceeds_ram);
}

inline constexpr bool ds41_os_direct_io_supported() noexcept {
    return host_tier_os_direct_io_supported();
}

struct Ds41HostTierPartPlan {
    int readers = 1;
    int per_proj_parts = 1;
    int n_parts = 3;
};

// Size HostExpertTier reader threads (clamped to [1, 12]) and per-projection striping (n_parts = 3 * per_proj_parts):
// - direct_io_ok && has_slice_part: readers scale with hw_conc (zero-repack O_DIRECT readers block mostly in NVMe
//   wait and --split layer runs one rank at a time); enables 4 parts/proj (12 parts) when readers > 3 so NVMe queue
//   depth stays saturated on 1-2 expert decode misses and cold-prefill wave tails.
// - !direct_io_ok or !has_slice_part: readers divide hw_conc by local_ranks and striping stays off (3 parts total)
//   so CPU-repacking GGUF loaders keep their per-rank thread budget on multi-GPU hosts.
// - readers <= 3: keeps 1 part/proj (3 parts total, since 3 projections already keep <=3 readers busy).
inline constexpr Ds41HostTierPartPlan ds41_host_tier_part_plan(
    int hw_conc, int local_ranks, bool direct_io_ok, bool has_slice_part) noexcept {
    const int hc = hw_conc > 0 ? hw_conc : 1;
    const int lr = local_ranks > 0 ? local_ranks : 1;
    const bool stripe = direct_io_ok && has_slice_part;
    const int cap = stripe ? hc : (hc / lr);
    const int readers = std::clamp(cap, 1, 12);
    const int per_proj = (stripe && readers > 3) ? 4 : 1;
    return {readers, per_proj, 3 * per_proj};
}

// ASCII trim + lowercase helper shared by DS41 environment parsers.
inline std::string ds41_norm_env_ascii(const char *val) {
    return host_tier_norm_env_ascii(val);
}

using Ds41HostTierEnv = HostTierEnv;

inline Ds41HostTierEnv ds41_parse_host_tier_env(const char *val, const char *reserve_val = nullptr) {
    return parse_host_tier_env(val, reserve_val, "deepseek41");
}

// Parse TQLLM_DS41_SUFFIX_DRAFT ("auto"/empty -> default, "off"/"0"/"false"/"no" -> 0, or integer 1..kDs41VerifyMax-1).
inline int ds41_parse_suffix_draft_env(const char *val) {
    const std::string s = ds41_norm_env_ascii(val);
    if (s.empty() || s == "auto") return kDs41DefaultSuffixDraft;
    if (s == "off" || s == "0" || s == "false" || s == "no") return 0;
    char *end = nullptr;
    const long n = std::strtol(s.c_str(), &end, 10);
    if (end != s.c_str() && *end == '\0' && n >= 0 && n < kDs41VerifyMax) return int(n);
    throw std::invalid_argument("deepseek41: invalid TQLLM_DS41_SUFFIX_DRAFT='" + std::string(val) +
                                "' (expected auto, off, or integer 0.." + std::to_string(kDs41VerifyMax - 1) + ")");
}

// Parse TQLLM_DS41_DRAFT (empty/"0"/"off"/"false"/"no" -> false, "1"/"on"/"true"/"yes" -> true).
inline bool ds41_parse_ngram_draft_env(const char *val) {
    const std::string s = ds41_norm_env_ascii(val);
    if (s.empty() || s == "0" || s == "off" || s == "false" || s == "no") return false;
    if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
    throw std::invalid_argument("deepseek41: invalid TQLLM_DS41_DRAFT='" + std::string(val) +
                                "' (expected 0/off/false/no or 1/on/true/yes)");
}

// Parse TQLLM_DS41_DSPARK_CONF (empty/"auto" -> -1.0f hardware-aware survival policy, "off"/"0"/"false"/"no" -> 0.0f
// disabled, or explicit float in [0.0, 1.0]).
inline float ds41_parse_dspark_conf_env(const char *val) {
    const std::string s = ds41_norm_env_ascii(val);
    if (s.empty() || s == "auto") return -1.0f;
    if (s == "off" || s == "0" || s == "false" || s == "no") return 0.0f;
    char *end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end != s.c_str() && *end == '\0' && std::isfinite(v) && v >= 0.0 && v <= 1.0) return float(v);
    throw std::invalid_argument("deepseek41: invalid TQLLM_DS41_DSPARK_CONF='" + std::string(val) +
                                "' (expected auto, off, 0, or float in [0.0, 1.0])");
}

// Plan bounded in-RAM Engram row cache from total host RAM and TQLLM_DS41_ENGRAM_CACHE_MB.
// - "auto" / empty: 512 MiB on >= 32 GiB hosts (~1.88M compact MXFP8 rows or 524,288 FP32 rows for head_dim=256),
//   128 MiB on >= 16 GiB, else 0.
// - "off" / "0" / "false" / "no": 0 (disabled).
// - Positive number: MiB clamped to [0, 4096].
inline size_t ds41_plan_engram_cache_bytes(size_t host_total, const char *val) {
    const std::string s = ds41_norm_env_ascii(val);
    if (s.empty() || s == "auto") {
        if (host_total >= (size_t(32) << 30)) return size_t(512) << 20;
        if (host_total >= (size_t(16) << 30)) return size_t(128) << 20;
        return 0;
    }
    if (s == "off" || s == "0" || s == "false" || s == "no") return 0;
    char *end = nullptr;
    const double mib = std::strtod(s.c_str(), &end);
    if (end != s.c_str() && *end == '\0' && std::isfinite(mib) && mib >= 0.0) {
        const double clamped = std::min(mib, 4096.0);
        return size_t(clamped * double(size_t(1) << 20));
    }
    throw std::invalid_argument("deepseek41: invalid TQLLM_DS41_ENGRAM_CACHE_MB='" + std::string(val) +
                                "' (expected auto, off, 0, or non-negative MiB)");
}

// Whether a target DS41 model will actually use HostTierCpuExec at runtime:
// - Requires a viable host tier (`usable_host_tier_bytes > 0`) because CPU-lane runs over HostExpertTier.
// - True for untiled CPU-lane formats (e.g. EXL3, heterogeneous GGUF).
// - For tileable formats (e.g. homogeneous IQ1_S/IQ2_XXS/IQ2_S/Q4_K), true when combined VRAM + usable host tier
//   is partial-RAM (< 85% of routed experts), when VRAM holds < 25% of routed experts (so > 75% of decode accesses
//   miss VRAM and benefit from CPU+PCIe co-execution), or when the full model exceeds host RAM.
inline bool ds41_target_cpu_lane_effective(bool untiled_supported, bool tileable_supported,
                                           uint64_t routed_expert_bytes, uint64_t avail_vram_for_experts,
                                           uint64_t usable_host_tier_bytes, bool model_exceeds_ram) {
    if (!usable_host_tier_bytes || !routed_expert_bytes) return false;
    if (untiled_supported) return true;
    if (!tileable_supported) return false;
    return model_exceeds_ram ||
           avail_vram_for_experts < routed_expert_bytes / 4u ||
           ds41_host_tier_partial_ram(size_t(usable_host_tier_bytes), size_t(routed_expert_bytes),
                                      size_t(avail_vram_for_experts));
}

// Decide whether DSpark's routed experts should offload to host CPU RAM so the target DS41 model
// reclaims VRAM expert slots (or when the drafter's expert format is CPU-only, e.g. GGML NVFP4 type 40).
// - `need_target_vram`: remaining target VRAM required for 100% routed-expert residency (multi-GPU: non_expert + routed;
//                       single-GPU after dense/KV/head load: routed only).
// - `avail_target_vram`: VRAM available for `need_target_vram` if DSpark stays 100% GPU-resident (already deducts
//                        decode reserve, output.weight, and full `dspark_vram_bytes`).
// - `gpu_experts_supported`: true when all DSpark routed expert types have a CUDA WeightFormat supporting expert_matvec.
// - `target_cpu_lane_supported`: true when the target model's routed experts will use HostTierCpuExec (so trading a
//                                small share of last-rank VRAM for HostTier RAM does not stall target decode).
// - `last_rank_avail_vram`: remaining VRAM on the DSpark rank after placing full GPU-resident DSpark + head + reserve.
inline bool ds41_should_offload_dspark_experts(bool cpu_offload_supported,
                                               uint64_t dspark_vram_bytes,
                                               uint64_t dspark_routed_bytes,
                                               uint64_t need_target_vram,
                                               uint64_t avail_target_vram,
                                               uint64_t host_avail_bytes,
                                               bool gpu_experts_supported = true,
                                               bool target_cpu_lane_supported = false,
                                               uint64_t last_rank_avail_vram = 0) {
    constexpr uint64_t kMinHostHeadroom = uint64_t(4) << 30;
    if (!cpu_offload_supported || !dspark_routed_bytes || dspark_routed_bytes >= dspark_vram_bytes) return false;
    if (dspark_routed_bytes > (std::numeric_limits<uint64_t>::max() - kMinHostHeadroom) / 2u) return false;
    const bool host_ok = host_avail_bytes > dspark_routed_bytes * 2u + kMinHostHeadroom;
    // CPU-only DSpark formats (e.g. GGML NVFP4 type 40 without a CUDA WeightFormat) must offload whenever host RAM allows.
    if (!gpu_experts_supported) return host_ok;
    if (need_target_vram <= avail_target_vram) return false;
    // When the target model already has a fast HostTier CPU lane + GPU transient scratch co-execution,
    // keeping DSpark 100% GPU-resident avoids ~13-25 ms/step DDR4 CPU draft stalls and returns
    // `dspark_routed_bytes` of Host RAM to HostTier (often eliminating partial-RAM NVMe misses).
    // Only keep it on GPU when the last rank still retains >= max(10 GiB, 1.5x DSpark routed VRAM) for target
    // dense + KV + expert banks (24 GiB+ GPUs keep DSpark on GPU; 16 GiB GPUs still offload to CPU).
    if (target_cpu_lane_supported) {
        constexpr uint64_t kMinLastRankVram = uint64_t(10) << 30;
        const uint64_t min_vram = dspark_routed_bytes <= std::numeric_limits<uint64_t>::max() / 3u
                                      ? std::max(kMinLastRankVram, (dspark_routed_bytes * 3u) / 2u)
                                      : std::numeric_limits<uint64_t>::max();
        if (last_rank_avail_vram >= min_vram) return false;
    }
    return host_ok;
}

// True when every active banked layer holds >= 75% of routed experts in GPU memory (e.g. GB10 318/384 or full-VRAM),
// making 2-3 token unanimous SuffixCopy verify nearly miss-free while rejected drafts stay deferred in probation.
inline bool ds41_is_high_residency_bank(int min_slots, int n_experts) noexcept {
    return n_experts > 0 && min_slots > 0 && int64_t(min_slots) * 4 >= int64_t(n_experts) * 3;
}

// Adaptive SuffixCopy draft budget from longest-match length, occurrence count, unanimous continuation
// prefix length (consensus_len), and consecutive zero-accept streak.
// - When multiple occurrences reach `match_len`, drafts stop right before the first branching token
//   (consensus_len == 0 skips branch points entirely, avoiding wasted off-distribution MoE misses).
// - When a single occurrence matches, depth scales smoothly with match length and backs off on weak streaks.
// - When `high_residency` is true (>= 75% expert slots resident in GPU memory), unlocks unanimous 2-3 token
//   context matches with fast 2-reject backoff, recovering ~2x speculative decode on code and structured tool output.
inline int ds41_suffix_draft_budget(int match_len, int match_count, int consensus_len,
                                    int max_draft, int reject_streak, bool high_residency = false) {
    const int min_len = high_residency ? 2 : 4;
    if (max_draft <= 0 || match_len < min_len || consensus_len <= 0) return 0;
    const int cap = std::min({max_draft, consensus_len, kDs41VerifyMax - 1});
    if (high_residency && match_len < 4) {
        if (reject_streak >= 2) return 0;
        if (match_len == 2) return std::min(cap, match_count >= 2 ? 4 : 2);
        return std::min(cap, match_count >= 2 ? 5 : 3);
    }
    if (match_count >= 2) return cap;
    if (reject_streak >= (high_residency ? 4 : 2) && match_len < 8) return 0;
    if (match_len < 7) return std::min(cap, high_residency ? 3 : 2);
    if (match_len < 12) return std::min(cap, high_residency ? 4 : 3);
    if (match_len < 16) return std::min(cap, 5);
    return cap;
}

// Static dedup map [groups][kDs41VerifyDedupStride] for batched grouped OA projection on n tokens (1..kDs41VerifyMax).
inline std::vector<int> ds41_build_oa_group_dmap(int groups, int n) {
    std::vector<int> dm;
    if (groups <= 0 || n <= 0 || n > kDs41VerifyDedupCols) return dm;
    dm.assign(size_t(groups) * size_t(kDs41VerifyDedupStride), 0);
    for (int g = 0; g < groups; ++g) {
        const size_t base = size_t(g) * size_t(kDs41VerifyDedupStride);
        dm[base + 0] = g;
        dm[base + 1] = n;
        for (int t = 0; t < n; ++t) {
            dm[base + 2 + size_t(t)] = t * groups + g;
            dm[base + 2 + size_t(kDs41VerifyDedupCols) + size_t(t)] = t * groups + g;
        }
    }
    return dm;
}

// Safe multi-token speculative verify requires enough SWA ring slack that writing n tokens at pos..pos+n-1
// cannot overwrite live SWA rows [pos - win + 1, pos - 1] needed on rollback.
inline bool ds41_can_verify_tokens(int n, int ring_rows, int sliding_window) {
    return n >= 1 && n <= kDs41VerifyMax && (n == 1 || ring_rows >= sliding_window + n);
}

// Hit-first deduplicated dispatch maps for multi-token verify (n = 2..kDs41VerifyMax).
// Compact indices [0..n_hit_asg) belong to resident hit groups and [n_hit_asg..n*K) to miss groups,
// so gate/up + SwiGLU + down for all resident hits overlap with miss DMA and write directly to down_b[a].
struct Ds41VerifyDedupCounts {
    int hit_groups = 0;
    int miss_groups = 0;
    int hit_asgs = 0;
    int miss_asgs = 0;
    size_t gu_ints = 0;  // size_t(hit_groups + miss_groups) * kDs41VerifyDedupStride; == dn_ints when !identity_out
};

struct Ds41VerifyDedupPlan {
    std::vector<int> gu_map;
    std::vector<int> dn_map;
    int hit_groups = 0;
    int miss_groups = 0;
    int hit_asgs = 0;
    int miss_asgs = 0;
};

// Zero-allocation hit-first dedup map builder writing straight into caller-owned `dst_gu` / `dst_dn`
// (when `dst_dn == nullptr` and `!identity_out`, writes `dn_map` contiguously at `dst_gu + gu_ints` for a single H2D upload).
// When `identity_out` is true (A8 expert dedup), writes only `dst_gu` with original assignment index `a` in output slots
// and treats `missed == nullptr` as all-hits.
// Caller must provide capacity >= n * K * kDs41VerifyDedupStride ints per map (2x when `!identity_out && !dst_dn`).
inline Ds41VerifyDedupCounts ds41_fill_verify_dedup_maps(const int *slots, const uint8_t *missed,
                                                         int n, int K, int *dst_gu, int *dst_dn = nullptr,
                                                         bool identity_out = false) {
    Ds41VerifyDedupCounts out{};
    if (n <= 0 || K <= 0 || n > std::numeric_limits<int>::max() / K || !slots || (!identity_out && !missed) || !dst_gu)
        return out;
    const int total = n * K;
    // Stack-backed intrusive bucket list avoids per-bucket heap allocations on verify (total <= 128).
    constexpr int kStackMax = 128;
    int s_ints[5 * kStackMax];
    uint8_t s_miss[kStackMax];
    std::vector<int> h_ints;
    std::vector<uint8_t> h_miss;
    int *buf = s_ints;
    uint8_t *b_miss = s_miss;
    if (total > kStackMax) {
        h_ints.resize(5u * size_t(total));
        h_miss.resize(size_t(total));
        buf = h_ints.data();
        b_miss = h_miss.data();
    }
    int *b_slot = buf;
    int *b_head = buf + total;
    int *b_tail = buf + 2 * total;
    int *b_cnt = buf + 3 * total;
    int *next_asg = buf + 4 * total;
    int n_buckets = 0;
    for (int a = 0; a < total; ++a) {
        const int sl = slots[size_t(a)];
        if (sl < 0) continue;  // assignment skipped by GPU launch (e.g. executed on CPU host-tier lane)
        const uint8_t ms = (missed && missed[size_t(a)] != 0) ? 1u : 0u;
        int bi = -1;
        for (int i = 0; i < n_buckets; ++i) {
            if (b_slot[i] == sl && b_miss[i] == ms) {
                bi = i;
                break;
            }
        }
        next_asg[a] = -1;
        if (bi < 0) {
            bi = n_buckets++;
            b_slot[bi] = sl;
            b_miss[bi] = ms;
            b_head[bi] = b_tail[bi] = a;
            b_cnt[bi] = 1;
        } else {
            next_asg[b_tail[bi]] = a;
            b_tail[bi] = a;
            ++b_cnt[bi];
        }
    }
    int total_groups = 0;
    for (int i = 0; i < n_buckets; ++i)
        total_groups += (b_cnt[i] + kDs41VerifyDedupCols - 1) / kDs41VerifyDedupCols;
    const size_t map_ints = size_t(total_groups) * size_t(kDs41VerifyDedupStride);
    out.gu_ints = map_ints;
    if (map_ints == 0) return out;
    int *gu = dst_gu;
    int *dn = identity_out ? nullptr : (dst_dn ? dst_dn : (dst_gu + map_ints));
    std::fill_n(gu, map_ints, 0);
    if (dn) std::fill_n(dn, map_ints, 0);
    int compact = 0;
    size_t g_pos = 0;
    auto emit_phase = [&](uint8_t want_miss) {
        int groups = 0, asgs_out = 0;
        for (int i = 0; i < n_buckets; ++i) {
            if (b_miss[i] != want_miss) continue;
            int cur = b_head[i];
            int rem = b_cnt[i];
            while (rem > 0) {
                const int cnt = std::min(kDs41VerifyDedupCols, rem);
                const size_t base = g_pos * size_t(kDs41VerifyDedupStride);
                gu[base + 0] = b_slot[i];
                gu[base + 1] = cnt;
                if (dn) {
                    dn[base + 0] = b_slot[i];
                    dn[base + 1] = cnt;
                }
                for (int c = 0; c < cnt; ++c) {
                    const int a = cur;
                    cur = next_asg[cur];
                    const int idx = identity_out ? a : compact++;
                    gu[base + 2 + size_t(c)] = a / K;
                    gu[base + 2 + size_t(kDs41VerifyDedupCols) + size_t(c)] = idx;
                    if (dn) {
                        dn[base + 2 + size_t(c)] = idx;
                        dn[base + 2 + size_t(kDs41VerifyDedupCols) + size_t(c)] = a;
                    }
                }
                rem -= cnt;
                ++g_pos;
                ++groups;
                asgs_out += cnt;
            }
        }
        if (want_miss) {
            out.miss_groups = groups;
            out.miss_asgs = asgs_out;
        } else {
            out.hit_groups = groups;
            out.hit_asgs = asgs_out;
        }
    };
    emit_phase(0u);
    emit_phase(1u);
    return out;
}

// Hit-first A8 dedup map builder (FITQ / FITQ 2.0): packs [hit_slots (total), miss_slots (total),
// hit_dedup_groups, miss_dedup_groups] contiguously into `dst` for a single H2D upload.
// Caller must provide capacity >= total * (2 + kDs41VerifyDedupStride) ints.
inline Ds41VerifyDedupCounts ds41_fill_a8_verify_dedup_maps(const int *slots, const uint8_t *missed,
                                                            int n, int K, int *dst) {
    Ds41VerifyDedupCounts out{};
    if (n <= 0 || K <= 0 || n > std::numeric_limits<int>::max() / K || !slots || !dst) return out;
    const int total = n * K;
    for (int a = 0; a < total; ++a) {
        const int sl = slots[size_t(a)];
        const bool is_miss = missed && missed[size_t(a)] != 0;
        dst[size_t(a)] = (sl >= 0 && !is_miss) ? sl : -1;
        dst[size_t(total) + size_t(a)] = (sl >= 0 && is_miss) ? sl : -1;
    }
    return ds41_fill_verify_dedup_maps(slots, missed, n, K, dst + 2 * size_t(total), nullptr, /*identity_out=*/true);
}

inline Ds41VerifyDedupPlan ds41_build_verify_dedup_maps(const std::vector<int> &slots,
                                                        const std::vector<uint8_t> &missed,
                                                        int n, int K) {
    Ds41VerifyDedupPlan plan;
    if (n <= 0 || K <= 0 || n > std::numeric_limits<int>::max() / K) return plan;
    const int total = n * K;
    if (int(slots.size()) != total || int(missed.size()) != total) return plan;
    const size_t cap = size_t(total) * size_t(kDs41VerifyDedupStride);
    plan.gu_map.resize(cap);
    plan.dn_map.resize(cap);
    const Ds41VerifyDedupCounts c =
        ds41_fill_verify_dedup_maps(slots.data(), missed.data(), n, K, plan.gu_map.data(), plan.dn_map.data());
    plan.gu_map.resize(c.gu_ints);
    plan.dn_map.resize(c.gu_ints);
    plan.hit_groups = c.hit_groups;
    plan.miss_groups = c.miss_groups;
    plan.hit_asgs = c.hit_asgs;
    plan.miss_asgs = c.miss_asgs;
    return plan;
}

// Shared elastic HostTier planning helpers (delegating to src/experts/host_expert_tier.hpp).
inline int ds41_host_tier_min_chunks(size_t min_total_blocks, size_t total_per_chunk,
                                     const std::vector<size_t> &layer_slot_bytes,
                                     const std::vector<int> &layer_per_chunk,
                                     size_t min_class_blocks) {
    return host_tier_min_chunks(min_total_blocks, total_per_chunk, layer_slot_bytes, layer_per_chunk, min_class_blocks);
}

inline constexpr uint64_t ds41_sat_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (b > kMax - a) ? kMax : (a + b);
}

// Extra host-RAM margin kept above `reserve_bytes` when attaching elastic HostTier chunks:
// - Auto mode (`!explicit_reserve`): on `first_fit`, reserves `(1 + ranks) * chunk_bytes + lazy_host_bytes`
//   to cover lazy staging/graph/Engram allocations; on later re-attaches, keeps `2 * ranks * chunk_bytes`.
// - Explicit `TQLLM_HOST_TIER_RESERVE` (`explicit_reserve`): honors the user's floor, reserving only
//   `lazy_host_bytes` on `first_fit` and 1 chunk of hysteresis after `first_fit`.
inline uint64_t ds41_host_tier_fit_margin(uint64_t chunk_bytes, uint64_t local_ranks,
                                          uint64_t lazy_host_bytes, bool first_fit,
                                          bool explicit_reserve = false) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (explicit_reserve) return first_fit ? lazy_host_bytes : chunk_bytes;
    const uint64_t ranks = std::max<uint64_t>(1u, local_ranks);
    const uint64_t mult = first_fit ? (ranks < kMax ? ranks + 1u : kMax)
                                    : (ranks <= kMax / 2u ? 2u * ranks : kMax);
    const uint64_t base = (chunk_bytes && mult > kMax / chunk_bytes) ? kMax : (mult * chunk_bytes);
    return first_fit ? ds41_sat_add_u64(base, lazy_host_bytes) : base;
}

// Host RAM kept unpinned during startup attachment (reserve + first-fit margin + one-chunk loop guard).
inline uint64_t ds41_host_tier_startup_keep(uint64_t reserve_bytes, uint64_t chunk_bytes,
                                            uint64_t local_ranks, uint64_t lazy_host_bytes = 0,
                                            bool explicit_reserve = false) {
    const uint64_t margin =
        ds41_host_tier_fit_margin(chunk_bytes, local_ranks, lazy_host_bytes, /*first_fit=*/true, explicit_reserve);
    return ds41_sat_add_u64(ds41_sat_add_u64(reserve_bytes, margin), chunk_bytes);
}

inline constexpr uint64_t kDs41HostTierBudgetExplicitReserve = 1ull << 0;

// Fixed-width wire record gathered across local multi-GPU ranks right before Pass-2 HostTier attachment.
struct Ds41HostTierBudget {
    int32_t planned_chunks = 0;
    int32_t min_viable_chunks = 0;
    uint64_t avail_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t lazy_host_bytes = 0;
    uint64_t chunk_bytes = 0;
    uint64_t host_cap_bytes = 0;
    uint64_t flags = 0;
};
static_assert(sizeof(Ds41HostTierBudget) == 56, "Ds41HostTierBudget must remain fixed-width POD for ctl_all_gather");

// Coordinate fair per-rank startup chunk caps on single-node multi-GPU via exact integer water-filling:
// - Excludes structurally non-viable plans (planned < min_viable or min_viable > total_attachable) up front.
// - If total minimums exceed `total_attachable`, disables smallest-planned positive-min ranks until remaining fit.
// - Locks ranks whose proportional share falls below their minimum at `min_viable` and redistributes the rest
//   proportionally with exact integer largest-remainder rounding, preserving `caps[i] <= planned[i]`.
inline std::vector<int> ds41_host_tier_fair_startup_caps(const std::vector<int> &planned,
                                                         const std::vector<int> &min_viable,
                                                         int total_attachable) {
    const size_t n = planned.size();
    std::vector<int> caps(n, 0);
    if (!n || total_attachable <= 0) return caps;
    std::vector<int> p(n, 0), mv(n, 0);
    int64_t sum_mv = 0, sum_p = 0;
    for (size_t i = 0; i < n; ++i) {
        const int pi = std::max(0, planned[i]);
        const int mvi = (i < min_viable.size()) ? std::max(0, min_viable[i]) : 0;
        if (pi > 0 && pi >= mvi && mvi <= total_attachable) {
            p[i] = pi;
            mv[i] = mvi;
            sum_mv += mvi;
            sum_p += pi;
        }
    }
    while (sum_mv > int64_t(total_attachable)) {
        size_t drop = n;
        for (size_t i = 0; i < n; ++i) {
            if (p[i] <= 0 || mv[i] <= 0) continue;
            if (drop == n || p[i] < p[drop] || (p[i] == p[drop] && i > drop)) drop = i;
        }
        if (drop == n) return caps;
        sum_mv -= mv[drop];
        sum_p -= p[drop];
        p[drop] = 0;
    }
    if (sum_p <= int64_t(total_attachable)) return p;
    int64_t rem_b = total_attachable;
    for (;;) {
        bool locked_any = false;
        for (size_t i = 0; i < n; ++i) {
            if (p[i] <= 0) continue;
            if ((int64_t(p[i]) * rem_b) / sum_p < int64_t(mv[i])) {
                caps[i] = mv[i];
                rem_b -= mv[i];
                sum_p -= p[i];
                p[i] = 0;
                locked_any = true;
            }
        }
        if (!locked_any || sum_p <= 0 || rem_b <= 0) break;
    }
    if (sum_p <= 0 || rem_b <= 0) return caps;
    std::vector<std::pair<int64_t, size_t>> rems;
    rems.reserve(n);
    int64_t left = rem_b;
    for (size_t i = 0; i < n; ++i) {
        if (p[i] <= 0) continue;
        const int64_t num = int64_t(p[i]) * rem_b;
        const int q = int(num / sum_p);
        caps[i] = q;
        left -= q;
        rems.push_back({num % sum_p, i});
    }
    std::sort(rems.begin(), rems.end(), [](const auto &a, const auto &b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (const auto &[r, idx] : rems) {
        (void) r;
        if (left <= 0) break;
        ++caps[idx];
        --left;
    }
    return caps;
}

// Whether all active local ranks agreed on explicit TQLLM_HOST_TIER_RESERVE (fail-closed to auto if mixed).
inline bool ds41_host_tier_explicit_reserve(const std::vector<Ds41HostTierBudget> &ranks) noexcept {
    bool any_active = false;
    for (const auto &r : ranks) {
        if (r.chunk_bytes == 0) continue;
        any_active = true;
        if ((r.flags & kDs41HostTierBudgetExplicitReserve) == 0) return false;
    }
    return any_active;
}

// Compute coordinated per-rank Pass-2 startup caps from gathered local-rank budgets and post-load host RAM.
inline std::vector<int> ds41_host_tier_startup_caps(const std::vector<Ds41HostTierBudget> &ranks) {
    const size_t n = ranks.size();
    std::vector<int> planned(n, 0), min_viable(n, 0);
    uint64_t avail_host = n ? ranks[0].avail_bytes : 0u;
    uint64_t max_reserve = 0, sum_lazy = 0, chunk_b = 0, min_host_cap = 0;
    bool heterogeneous = false;
    for (size_t i = 0; i < n; ++i) {
        planned[i] = int(ranks[i].planned_chunks);
        min_viable[i] = int(ranks[i].min_viable_chunks);
        avail_host = std::min(avail_host, ranks[i].avail_bytes);
        max_reserve = std::max(max_reserve, ranks[i].reserve_bytes);
        sum_lazy = ds41_sat_add_u64(sum_lazy, ranks[i].lazy_host_bytes);
        if (ranks[i].chunk_bytes > 0) {
            if (chunk_b && ranks[i].chunk_bytes != chunk_b) heterogeneous = true;
            chunk_b = std::max(chunk_b, ranks[i].chunk_bytes);
        }
        if (ranks[i].host_cap_bytes > 0)
            min_host_cap = min_host_cap ? std::min(min_host_cap, ranks[i].host_cap_bytes) : ranks[i].host_cap_bytes;
    }
    if (!chunk_b) return std::vector<int>(n, -1);
    const bool all_explicit = ds41_host_tier_explicit_reserve(ranks);
    const uint64_t keep = ds41_host_tier_startup_keep(max_reserve, chunk_b, uint64_t(n), sum_lazy, all_explicit);
    // Auto mode reserves ~1% post-load slack for kernel pinned-memory page tables during cudaMallocHost;
    // explicit TQLLM_HOST_TIER_RESERVE already budgets `chunk_b` in `keep` and relies on per-chunk live RAM guards.
    uint64_t attachable_b = 0u;
    if (avail_host > keep) {
        const uint64_t raw = avail_host - keep;
        attachable_b = all_explicit ? raw : ds41_pct_of(raw, 99u);
    }
    if (min_host_cap > 0) attachable_b = std::min(attachable_b, min_host_cap);
    if (!heterogeneous) {
        const int total_attachable =
            int(std::min<uint64_t>(attachable_b / chunk_b, uint64_t(std::numeric_limits<int>::max())));
        return ds41_host_tier_fair_startup_caps(planned, min_viable, total_attachable);
    }
    std::vector<size_t> ch_b(n, 0u), min_ch(n, 0u), need_ch(n, 0u);
    std::vector<double> weights(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (ranks[i].chunk_bytes > 0 && ranks[i].chunk_bytes <= uint64_t(std::numeric_limits<size_t>::max()) &&
            planned[i] > 0 && planned[i] >= std::max(0, min_viable[i])) {
            ch_b[i] = size_t(ranks[i].chunk_bytes);
            min_ch[i] = size_t(std::max(0, min_viable[i]));
            need_ch[i] = size_t(planned[i]);
            weights[i] = double(need_ch[i]) * double(ch_b[i]);
        }
    }
    const size_t usable_sz = size_t(std::min<uint64_t>(attachable_b, uint64_t(std::numeric_limits<size_t>::max())));
    const auto alloc = host_tier_waterfill_ranked_chunks(usable_sz, ch_b, min_ch, need_ch, need_ch, weights);
    std::vector<int> caps(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (ch_b[i] > 0 && alloc[i] > 0)
            caps[i] = int(std::min<size_t>(alloc[i] / ch_b[i], size_t(std::numeric_limits<int>::max())));
    }
    return caps;
}

inline int ds41_host_tier_attach_chunks(int attached_now, int max_chunks, int min_viable_chunks,
                                        uint64_t avail_bytes, uint64_t fit_need, uint64_t chunk_bytes,
                                        bool first_fit = true, int local_ranks = 1) {
    return host_tier_attach_chunks(attached_now, max_chunks, min_viable_chunks, avail_bytes, fit_need, chunk_bytes,
                                   first_fit, local_ranks);
}

enum class Ds41HostTierBlock : uint8_t { None = 0, Ram, Resource };

// Whether a fit_host_tier() pass should pause idle_pending() re-attachment retries until host/device
// memory frees up, preventing AheadWorker/Scheduler spin loops when RAM, VRAM, or allocation floors
// cap attachment below `cap_chunks`.
inline Ds41HostTierBlock ds41_host_tier_reattach_block(
    int now, int cap_chunks, int added, int target_add,
    bool first_fit, bool ram_stopped, bool resource_stopped) noexcept {
    if (cap_chunks <= 0 || now >= cap_chunks) return Ds41HostTierBlock::None;
    if (resource_stopped) return Ds41HostTierBlock::Resource;
    if (first_fit || ram_stopped || target_add <= 0 || added < target_add) return Ds41HostTierBlock::Ram;
    return Ds41HostTierBlock::None;
}

// Wave slot limit for short non-layer-major prefills: caps wave size to `max_hot_stream` (at least `n_experts_used`)
// under exclusive scan-guard mode so misses stream cleanly through staging instead of falling back to ensure().
inline int ds41_short_prefill_wave_slots(int bank_slots, int tier_cap, int n_experts_used,
                                         bool exclusive_scan_guard, int max_hot_stream = 24) {
    int wave = tier_cap > 0 ? std::min(bank_slots, tier_cap) : bank_slots;
    if (exclusive_scan_guard) wave = std::min(wave, std::max(n_experts_used, max_hot_stream));
    return wave;
}

using Ds41HostTierPlan = HostTierPlan;

inline Ds41HostTierPlan ds41_plan_host_tier(size_t host_avail, size_t host_total,
                                            size_t rank_experts_bytes, size_t model_experts_bytes,
                                            int local_ranks, int world_ranks, size_t min_bytes,
                                            Ds41HostTierEnv env = {}, bool wsl = false,
                                            double rank_tier_weight = 0.0, double total_tier_weight = 0.0,
                                            size_t extra_host_reserved = 0,
                                            bool direct_io_supported = true,
                                            bool model_exceeds_ram = false,
                                            size_t pt_bytes_per_gib = size_t(4) << 20) {
    return plan_host_tier(host_avail, host_total, rank_experts_bytes, model_experts_bytes,
                          local_ranks, world_ranks, min_bytes, kDs41HostTierChunk,
                          size_t(4) << 30, size_t(5) << 30, pt_bytes_per_gib,
                          env, wsl, rank_tier_weight, total_tier_weight,
                          extra_host_reserved, direct_io_supported, model_exceeds_ram);
}

// Effective usable pinned host-tier bytes for a rank/host plan, sharing ds41_plan_host_tier()'s exact
// reserve, cap, per-rank split, extra_host_reserved (e.g. Engram cache), and min_bytes viability rules.
inline uint64_t ds41_effective_host_tier_bytes(uint64_t host_avail, uint64_t host_total,
                                               uint64_t rank_experts_bytes, uint64_t model_experts_bytes,
                                               int local_ranks = 1, int world_ranks = 1,
                                               uint64_t min_bytes = 0,
                                               Ds41HostTierEnv env = {}, bool wsl = false,
                                               bool cpu_threads_ok = true,
                                               uint64_t extra_host_reserved = 0,
                                               bool direct_io_supported = true,
                                               bool model_exceeds_ram = false) {
    if (!cpu_threads_ok) return 0;
    const auto plan = ds41_plan_host_tier(size_t(host_avail), size_t(host_total),
                                          size_t(rank_experts_bytes), size_t(model_experts_bytes),
                                          local_ranks, world_ranks, size_t(min_bytes), env, wsl,
                                          0.0, 0.0, size_t(extra_host_reserved), direct_io_supported,
                                          model_exceeds_ram);
    return uint64_t(plan.want_bytes);
}

// Choose unbuilt layers to keep bankless during a cold-start prefill so lazy full-bank allocations
// do not exhaust VRAM while pf_work is alive. Picks from the highest layer downward.
inline std::vector<int> ds41_select_unbuilt_borrow(const std::vector<size_t> &planned_bytes,
                                                   const std::vector<uint8_t> &built,
                                                   size_t need_release) {
    std::vector<int> picked;
    if (!need_release) return picked;
    size_t got = 0;
    for (int l = int(planned_bytes.size()) - 1; l >= 0 && got < need_release; --l) {
        if (built[size_t(l)] || !planned_bytes[size_t(l)]) continue;
        picked.push_back(l);
        got += planned_bytes[size_t(l)];
    }
    return picked;
}

struct Ds41PrefillLots {
    std::vector<std::vector<int>> lots;
    std::vector<uint8_t> is_cold_lot;  // 1 for cold-miss scan lots (parallel with `lots`)
    std::vector<int> tail_hot;  // top experts ordered hottest-first (projected score, or prompt tail then total count)
};

// Count per-expert total and prompt-tail assignments from prefill buckets.
inline void ds41_bucket_counts(const std::vector<std::vector<int>> &buckets, int tail_start_asg,
                               std::vector<int> &tail_counts, std::vector<int> &total_counts) {
    const size_t E = buckets.size();
    tail_counts.assign(E, 0);
    total_counts.assign(E, 0);
    for (size_t e = 0; e < E; ++e) {
        total_counts[e] = int(buckets[e].size());
        int tc = 0;
        for (int a : buckets[e])
            if (a >= tail_start_asg) ++tc;
        tail_counts[e] = tc;
    }
}

// Plan per-layer prefill expert lots:
// - Computes post-prefill priority (projected ARC-Heat score when provided, else prompt-tail then total assignments).
// - On a non-borrowed bank: runs already-resident experts first (0 misses), streams cold misses in capped lots
//   that preserve the hot resident set from eviction, and runs hot misses LAST so the bank exits prefill holding
//   the hottest experts for decode.
// - On a borrowed bank: packs all active experts into lots of at most `temp_slots` (for a temporary bank).
inline Ds41PrefillLots ds41_plan_prefill_lots(const std::vector<std::vector<int>> &buckets,
                                              int tail_start_asg,
                                              const std::vector<uint8_t> &is_resident,
                                              int slots_bank,
                                              int batch_cap,
                                              bool borrowed,
                                              int temp_slots = kDs41TempBankSlots,
                                              const std::vector<float> *projected_scores = nullptr,
                                              int scan_slots = 0,
                                              int prob_slots = 0,
                                              const std::vector<int> *precomputed_tail_cnt = nullptr,
                                              int max_miss_lot = 0,
                                              bool preserve_residents = false,
                                              bool interleave_res = true,
                                              int stream_lot_cap = 0,
                                              const std::vector<uint8_t> *in_host_tier = nullptr) {
    Ds41PrefillLots out;
    const int E = int(buckets.size());
    std::vector<int> active;
    active.reserve(size_t(E));
    std::vector<int> local_tail_cnt;
    const std::vector<int> *tail_ptr =
        (precomputed_tail_cnt && int(precomputed_tail_cnt->size()) == E) ? precomputed_tail_cnt : nullptr;
    if (!tail_ptr) {
        std::vector<int> unused_total;
        ds41_bucket_counts(buckets, tail_start_asg, local_tail_cnt, unused_total);
    }
    for (int e = 0; e < E; ++e)
        if (!buckets[size_t(e)].empty()) active.push_back(e);
    const auto &tail_cnt = tail_ptr ? *tail_ptr : local_tail_cnt;
    if (active.empty()) return out;

    const bool use_proj = projected_scores && int(projected_scores->size()) == E;
    auto prio_cmp = [&](int a, int b, bool desc) {
        if (use_proj && (*projected_scores)[size_t(a)] != (*projected_scores)[size_t(b)])
            return desc ? ((*projected_scores)[size_t(a)] > (*projected_scores)[size_t(b)])
                        : ((*projected_scores)[size_t(a)] < (*projected_scores)[size_t(b)]);
        if (tail_cnt[size_t(a)] != tail_cnt[size_t(b)])
            return desc ? (tail_cnt[size_t(a)] > tail_cnt[size_t(b)]) : (tail_cnt[size_t(a)] < tail_cnt[size_t(b)]);
        if (buckets[size_t(a)].size() != buckets[size_t(b)].size())
            return desc ? (buckets[size_t(a)].size() > buckets[size_t(b)].size())
                        : (buckets[size_t(a)].size() < buckets[size_t(b)].size());
        return a < b;
    };
    auto hotter = [&](int a, int b) { return prio_cmp(a, b, true); };
    auto colder = [&](int a, int b) { return prio_cmp(a, b, false); };

    std::vector<int> ranked;
    if (use_proj) {
        ranked.reserve(size_t(E));
        for (int e = 0; e < E; ++e) {
            const bool res = size_t(e) < is_resident.size() && is_resident[size_t(e)] != 0;
            if (!buckets[size_t(e)].empty() || res || (*projected_scores)[size_t(e)] > 0.f) ranked.push_back(e);
        }
    } else {
        ranked = active;
    }
    std::sort(ranked.begin(), ranked.end(), hotter);
    const size_t keep_n = std::min(ranked.size(), size_t(std::max(1, slots_bank)));
    out.tail_hot.assign(ranked.begin(), ranked.begin() + long(keep_n));

    auto pack_into = [&](const std::vector<int> &src, int lot_limit, std::vector<std::vector<int>> &dst) {
        const int lim = std::max(1, lot_limit);
        std::vector<int> cur;
        int cur_asg = 0;
        for (int e : src) {
            const int cnt = int(buckets[size_t(e)].size());
            if (!cur.empty() && (int(cur.size()) >= lim || cur_asg + cnt > batch_cap)) {
                dst.push_back(std::move(cur));
                cur.clear();
                cur_asg = 0;
            }
            cur.push_back(e);
            cur_asg += cnt;
        }
        if (!cur.empty()) dst.push_back(std::move(cur));
    };
    auto pack = [&](const std::vector<int> &src, int lot_limit, uint8_t cold_flag = 0) {
        const size_t before = out.lots.size();
        pack_into(src, lot_limit, out.lots);
        out.is_cold_lot.insert(out.is_cold_lot.end(), out.lots.size() - before, cold_flag);
    };

    const int miss_cap = max_miss_lot > 0 ? std::min(slots_bank, max_miss_lot) : slots_bank;
    const int stream_cap = stream_lot_cap > 0 ? std::min(miss_cap, stream_lot_cap) : miss_cap;
    auto balance_ram_disk = [&](std::vector<int> &ids) {
        if (!in_host_tier || int(in_host_tier->size()) != E || ids.size() < 2) return;
        std::vector<int> ram, disk;
        ram.reserve(ids.size());
        disk.reserve(ids.size());
        for (int e : ids) {
            if ((*in_host_tier)[size_t(e)]) ram.push_back(e);
            else disk.push_back(e);
        }
        if (ram.empty() || disk.empty()) return;
        // Spread NVMe misses evenly across HostTier RAM-hit lots (Bresenham schedule, RAM-first/last)
        // so ReadPool NVMe reads for lot li+1 stay hidden underneath miss_stream PCIe DMA of lot li.
        const size_t n_ram = ram.size(), n_disk = disk.size(), n_tot = n_ram + n_disk;
        ids.clear();
        size_t ri = 0, di = 0;
        size_t acc = (n_ram > n_disk) ? ((n_tot - n_disk) / 2u) : 0u;
        for (size_t k = 0; k < n_tot; ++k) {
            if (di < n_disk && (ri >= n_ram || acc + n_disk >= n_tot)) {
                ids.push_back(disk[di++]);
                acc = (acc + n_disk) - n_tot;
            } else {
                ids.push_back(ram[ri++]);
                acc += n_disk;
            }
        }
    };
    if (borrowed) {
        // Run colder active experts first and hottest (tail_hot) last; ping-pong half the temporary bank so
        // DMA/GPU-repack for lot li+1 overlaps cleanly with MMQ compute for lot li. Mark non-tail_hot lots
        // as cold scans so HostExpertTier streams them through pinned staging without evicting warm residents.
        std::vector<uint8_t> in_hot(size_t(E), 0);
        for (int e : out.tail_hot) in_hot[size_t(e)] = 1;
        std::vector<int> cold_order, hot_order;
        cold_order.reserve(active.size());
        hot_order.reserve(out.tail_hot.size());
        for (auto it = ranked.rbegin(); it != ranked.rend(); ++it) {
            if (buckets[size_t(*it)].empty()) continue;
            if (in_hot[size_t(*it)]) hot_order.push_back(*it);
            else cold_order.push_back(*it);
        }
        balance_ram_disk(cold_order);
        const int eff_temp = std::min(slots_bank, std::max(1, temp_slots));
        const int borrow_lot = std::min(stream_cap, eff_temp >= 16 ? (eff_temp / 2) : eff_temp);
        pack(cold_order, borrow_lot, 1);
        pack(hot_order, borrow_lot, 0);
        return out;
    }

    const int eff_prob = (use_proj && prob_slots > 0 && slots_bank > prob_slots) ? prob_slots : 0;
    const size_t target_n = std::min(ranked.size(), size_t(std::max(1, slots_bank - eff_prob)));
    std::vector<uint8_t> target(size_t(E), 0);
    for (size_t i = 0; i < target_n; ++i) target[size_t(ranked[i])] = 1;

    std::vector<int> res_ids, cold_misses, hot_misses;
    int hot_res = 0, target_res = 0;
    for (int e = 0; e < E; ++e)
        if (target[size_t(e)] && size_t(e) < is_resident.size() && is_resident[size_t(e)]) ++target_res;
    for (int e : active) {
        if (size_t(e) < is_resident.size() && is_resident[size_t(e)]) {
            res_ids.push_back(e);
            if (target[size_t(e)]) ++hot_res;
        } else if (!preserve_residents && target[size_t(e)]) {
            hot_misses.push_back(e);
        } else {
            cold_misses.push_back(e);
        }
    }

    // Cold misses ascending by priority (then balanced across RAM/disk to avoid bursty NVMe stalls);
    // hot misses ascending so hottest land last.
    std::sort(cold_misses.begin(), cold_misses.end(), colder);
    balance_ram_disk(cold_misses);
    std::sort(hot_misses.begin(), hot_misses.end(), colder);

    // Keep cold lots small enough that MixedExpertCache never has to evict the hot resident set,
    // and split available scan slots in half (ping-pong) when >= 8 so DMA/split(li+1) overlaps MMQ(li).
    // On incremental warm prefills (preserve_residents), bound avail_scan strictly to scan_slots so
    // cold streaming never spills into the top (slots_bank - scan_slots) protected decode residents.
    const int protected_res = std::min(hot_res, (slots_bank * 3) / 4);
    const int avail_scan = (preserve_residents && scan_slots > 0)
                               ? std::max(1, std::min(slots_bank, scan_slots))
                               : (use_proj && scan_slots > 0)
                                     ? std::max(1, std::min(slots_bank, std::max(scan_slots, slots_bank - target_res)))
                                     : std::max(1, std::min(slots_bank, std::max(slots_bank - protected_res, slots_bank / 4)));
    const int cold_lot_cap = std::min(stream_cap, ((use_proj || preserve_residents) && scan_slots > 0 && avail_scan >= 8) ? (avail_scan / 2) : avail_scan);
    // When backed by a partial-RAM HostTier (`stream_lot_cap > 0`), split large hot-miss waves into
    // bounded streaming lots (hottest last) so cold-start layers do not stall NVMe/PCIe on one 800 MB lot.
    const int hot_lot_cap = (stream_lot_cap > 0 && int(hot_misses.size()) > stream_lot_cap)
                                ? std::min(miss_cap, std::max(stream_lot_cap, 10))
                                : miss_cap;

    if (interleave_res && use_proj && scan_slots > 0 && avail_scan >= 8 && res_ids.size() > size_t(std::max(avail_scan, 16)) && !cold_misses.empty()) {
        std::vector<std::vector<int>> cold_lots;
        pack_into(cold_misses, cold_lot_cap, cold_lots);
        if (cold_lots.size() >= 2) {
            // Interleave resident sub-lots with cold scan lots (at most cold_lots.size() tail sub-lots
            // so wide 48/80 GB banks and short prompts never fragment into many tiny resident lots).
            // Sort residents colder-first so unprotected bottom scan-slot residents run in Res_0 BEFORE Cold_0.
            std::sort(res_ids.begin(), res_ids.end(), colder);
            const size_t head_n = std::min(res_ids.size(), size_t(std::max(avail_scan, 16)));
            std::vector<int> res_head(res_ids.begin(), res_ids.begin() + long(head_n));
            std::vector<int> res_tail(res_ids.begin() + long(head_n), res_ids.end());
            std::vector<std::vector<int>> res_lots;
            pack_into(res_head, int(head_n), res_lots);
            if (!res_tail.empty()) {
                const size_t n_cold = cold_lots.size();
                const int res_step = std::max(20, int((res_tail.size() + n_cold - 1) / n_cold));
                pack_into(res_tail, res_step, res_lots);
            }
            size_t ri = 0, ci = 0;
            while (ri < res_lots.size() || ci < cold_lots.size()) {
                if (ri < res_lots.size()) {
                    out.lots.push_back(std::move(res_lots[ri++]));
                    out.is_cold_lot.push_back(0);
                }
                if (ci < cold_lots.size()) {
                    out.lots.push_back(std::move(cold_lots[ci++]));
                    out.is_cold_lot.push_back(1);
                }
            }
            pack(hot_misses, hot_lot_cap, 0);
            return out;
        }
    }

    pack(res_ids, slots_bank, 0);
    pack(cold_misses, cold_lot_cap, 1);
    pack(hot_misses, hot_lot_cap, 0);
    return out;
}

// Per-layer bank weights from a "<model>.slots" line (comma-separated counts fitted on a route trace): the raw counts,
// at least 1 each, so their ratios split the expert budget. Empty: no line, or one for another layer count.
inline std::vector<double> ds41_slot_weights(const std::string &text, int layers) {
    std::vector<double> w;
    if (text.empty()) return w;
    for (size_t at = 0; at <= text.size();) {
        const size_t e = std::min(text.find(',', at), text.size());
        const std::string item = text.substr(at, e - at);
        char *end = nullptr;
        const double v = std::strtod(item.c_str(), &end);
        if (item.empty() || *end || !std::isfinite(v) || v < 0)
            throw std::invalid_argument("deepseek41: slot weight " + std::to_string(w.size()) + " is not a count: '" + item + "'");
        w.push_back(std::max(1.0, v));
        at = e + 1;
    }
    if (int(w.size()) != layers) w.clear();
    return w;
}

// Slice the next tier-safe sub-lot from `planned_lot[cursor..]` using live residency right before prepare().
// Guarantees the returned sub-lot contains at most `max_miss_lot` currently non-resident experts (when > 0),
// even if earlier sub-lots evicted residents scheduled later in `planned_lot`.
template <class IsResident>
inline std::vector<int> ds41_take_live_sublot(const std::vector<int> &planned_lot, size_t &cursor,
                                              int max_miss_lot, IsResident &&is_resident,
                                              size_t end_limit = SIZE_MAX) {
    std::vector<int> sub;
    const size_t lim = std::min(planned_lot.size(), end_limit);
    if (cursor >= lim) return sub;
    if (max_miss_lot <= 0) {
        sub.assign(planned_lot.begin() + ptrdiff_t(cursor), planned_lot.begin() + ptrdiff_t(lim));
        cursor = lim;
        return sub;
    }
    int misses = 0;
    while (cursor < lim) {
        const int e = planned_lot[cursor];
        const bool is_miss = !is_resident(e);
        if (is_miss && misses >= max_miss_lot && !sub.empty()) break;
        sub.push_back(e);
        if (is_miss) ++misses;
        ++cursor;
    }
    return sub;
}

// Prompt-tail ranking of a borrowed layer after one more window: a window shorter than the tail keeps the earlier
// window's experts behind its own, so a short last window does not drop the rest of the prompt tail.
inline std::vector<int> ds41_update_tail_hot(const std::vector<int> &prev, const std::vector<int> &window_hot,
                                             int window_tokens, int cap) {
    if (window_tokens >= kDs41PlanTailTokens) return window_hot;
    return merge_lent_experts(window_hot, prev, size_t(std::max(0, cap)));
}

using Ds41MissPartition = HostTierMissPartition;

inline Ds41MissPartition ds41_partition_cpu_gpu_misses(const std::vector<int> &tok_counts, size_t slot_bytes,
                                                       int cpu_threads, double pcie_gbps, double gpu_busy_ms,
                                                       double gpu_overlap_credit_ms, int max_gpu_experts = 64,
                                                       const HostTierCpuTiming *cpu_cost = nullptr,
                                                       double ddr_gbps = 0.0) {
    return host_tier_partition_cpu_gpu_misses(tok_counts, slot_bytes, cpu_threads, pcie_gbps, gpu_busy_ms,
                                              gpu_overlap_credit_ms, max_gpu_experts, cpu_cost, ddr_gbps);
}

// Makespan-paced synchronous empty-slot promotion cap for CPU-lane MoE steps:
// counts unique misses, accounts for non-promotable (disk) misses as extra CPU work that overlaps with PCIe,
// and partitions promotable misses via ds41_partition_cpu_gpu_misses so cold start never stalls PCIe.
// When async promotion cannot drain surplus misses (`allow_zero == false`), floors at 1.
template <class InRamFn>
inline int ds41_plan_empty_sync_cap(const std::vector<int> &miss_asg_ids, InRamFn &&in_ram,
                                    bool require_empty_ram, size_t slot_bytes, int cpu_threads,
                                    double pcie_gbps, double overlap_credit_ms,
                                    const HostTierCpuTiming *cpu_cost, double ddr_gbps,
                                    bool allow_zero) {
    if (slot_bytes == 0 || miss_asg_ids.empty()) return 0;
    std::vector<int> uniq_m, uniq_cnt;
    uniq_m.reserve(miss_asg_ids.size());
    uniq_cnt.reserve(miss_asg_ids.size());
    for (int id : miss_asg_ids) {
        const auto it = std::find(uniq_m.begin(), uniq_m.end(), id);
        if (it == uniq_m.end()) { uniq_m.push_back(id); uniq_cnt.push_back(1); }
        else ++uniq_cnt[size_t(it - uniq_m.begin())];
    }
    std::vector<int> prom_counts;
    prom_counts.reserve(uniq_m.size());
    double extra_cpu_ms = 0.0;
    for (size_t i = 0; i < uniq_m.size(); ++i) {
        if (!require_empty_ram || in_ram(uniq_m[i])) prom_counts.push_back(uniq_cnt[i]);
        else extra_cpu_ms += host_tier_estimate_cpu_ms(uniq_cnt[i], slot_bytes, cpu_threads, cpu_cost);
    }
    if (prom_counts.empty()) return 0;
    const auto epart = ds41_partition_cpu_gpu_misses(
        prom_counts, slot_bytes, cpu_threads, pcie_gbps, 0.0,
        overlap_credit_ms + extra_cpu_ms, 64, cpu_cost, ddr_gbps);
    int cap = int(epart.gpu_idx.size());
    if (cap == 0 && !allow_zero) cap = 1;
    return cap;
}

struct Ds41PendingAsyncPromote {
    int local_layer = -1;
    int expert_id = -1;
    float gain = 0.0f;
    bool defer_heat = false;
    bool empty_only = false;
};

// Queue background promotions for peer-wait / step-boundary flush, holding any verify()-queued items
// (including 1-token verify(1)) until commit_verify() resolves accepted vs rejected tokens.
inline void ds41_queue_async_promotes(std::vector<Ds41PendingAsyncPromote> & pending, int local_layer,
                                      const std::vector<int> & ids, float gain,
                                      bool defer_heat, bool verify_recording, bool empty_only) {
    const bool hold_for_commit = defer_heat || verify_recording;
    for (int pid : ids) pending.push_back({local_layer, pid, gain, hold_for_commit, empty_only});
}

// Partition queued async promotions into ready (to issue now) vs deferred (still awaiting verify commit),
// ordering zero-eviction empty-slot fills strictly ahead of full-bank replacements regardless of gain.
inline std::vector<Ds41PendingAsyncPromote> ds41_take_ready_async_promotes(
    std::vector<Ds41PendingAsyncPromote> & pending) {
    std::vector<Ds41PendingAsyncPromote> ready, deferred;
    ready.reserve(pending.size());
    for (const auto & c : pending) (c.defer_heat ? deferred : ready).push_back(c);
    pending = std::move(deferred);
    auto clean_gain = [](float g) { return (std::isfinite(g) && g > 0.0f) ? g : 0.0f; };
    std::stable_sort(ready.begin(), ready.end(), [&](const Ds41PendingAsyncPromote & a, const Ds41PendingAsyncPromote & b) {
        if (a.empty_only != b.empty_only) return a.empty_only;
        return clean_gain(a.gain) > clean_gain(b.gain);
    });
    return ready;
}

// Resolve queued speculative async promotions against the committed verify prefix `k` of `verify_n`:
// drops rejected experts (including rejected 1-token verify(1)->commit(0)) and clears `defer_heat` on accepted ones.
inline std::vector<Ds41PendingAsyncPromote> ds41_filter_committed_async_promotes(
    const std::vector<Ds41PendingAsyncPromote> & pending,
    const std::vector<std::vector<int>> & layer_routes,
    int verify_n, int k, int top_k) {
    std::vector<Ds41PendingAsyncPromote> kept;
    kept.reserve(pending.size());
    const size_t committed_asgs = (k > 0 && top_k > 0) ? (size_t(k) * size_t(top_k)) : 0u;
    for (auto c : pending) {
        if (!c.defer_heat) {
            kept.push_back(c);
            continue;
        }
        if (k <= 0) continue;
        if (verify_n == 1) {
            // Single-token verify(1) uses the eager decode MoE path (layer_routes not populated): k >= 1 accepts token 0.
            c.defer_heat = false;
            kept.push_back(c);
            continue;
        }
        if (c.local_layer < 0 || size_t(c.local_layer) >= layer_routes.size()) continue;
        const auto & routes = layer_routes[size_t(c.local_layer)];
        const size_t lim = std::min(routes.size(), committed_asgs);
        if (std::find(routes.begin(), routes.begin() + ptrdiff_t(lim), c.expert_id) !=
            routes.begin() + ptrdiff_t(lim)) {
            c.defer_heat = false;
            kept.push_back(c);
        }
    }
    return kept;
}

inline std::vector<int> ds41_select_prefill_cpu_experts(const std::vector<std::vector<int>> &buckets,
                                                        const std::vector<uint8_t> &is_resident,
                                                        const std::vector<uint8_t> &in_host_tier,
                                                        size_t slot_bytes, int cpu_threads,
                                                        double pcie_gbps, double nvme_gbps = 4.2,
                                                        int max_tok_per_expert = 16, int max_total_asgs = 4096,
                                                        const HostTierCpuTiming *cpu_cost = nullptr,
                                                        const std::vector<uint8_t> *exclude_mask = nullptr,
                                                        double ddr_gbps = 0.0) {
    return host_tier_select_prefill_cpu_experts(buckets, is_resident, in_host_tier, slot_bytes, cpu_threads,
                                                pcie_gbps, nvme_gbps, max_tok_per_expert, max_total_asgs,
                                                cpu_cost, exclude_mask, ddr_gbps);
}

struct Ds41SuperPrefillShape {
    int hidden = 0;
    int hc_mult = 0;
    int top_k = 0;
    int indexer_top_k = 0;
    int cand_stride = 0;
    bool need_topk = false;
    bool need_cand = false;
};

struct Ds41SuperStateLayout {
    bool h_in_vram = false;     // h_bf16 + pre/post/comb reside in VRAM
    bool h_bf16 = false;        // hidden state stored as BF16 (always true when h_in_vram or pipe_ready)
    bool topk_in_vram = false;  // topk_counts + topk_ids reside in VRAM
    bool cand_in_vram = false;  // packed candidate bitmask resides in VRAM
};

struct Ds41SuperHostSplit {
    size_t pinned_bytes = 0;    // pinned_ids + optional pinned pre/post/comb + tk_counts
    size_t pageable_bytes = 0;  // optional pageable h + tk_ids + cand
    size_t total_bytes() const noexcept { return pinned_bytes + pageable_bytes; }
};

struct Ds41SuperPrefillPlan {
    int super_cap = 0;
    bool use_down_b = false;
    size_t dev_bytes = 0;
    size_t host_bytes = 0;
    bool h_in_vram = false;
    bool topk_in_vram = false;
};

inline size_t ds41_super_borrowable_bank_bytes(const std::vector<size_t> &bank_bytes, size_t temp_bank_bytes) {
    std::vector<size_t> active;
    active.reserve(bank_bytes.size());
    for (size_t b : bank_bytes)
        if (b > 0) active.push_back(b);
    if (active.size() < 2) return 0;
    std::sort(active.begin(), active.end(), std::greater<size_t>());
    const size_t keep = std::max<size_t>(1, active.size() / 10);
    const size_t max_lend = active.size() > keep ? (active.size() - keep) : 0;
    size_t sum = 0;
    for (size_t i = 0; i < max_lend; ++i) {
        sum = active[i] > std::numeric_limits<size_t>::max() - sum ? std::numeric_limits<size_t>::max()
                                                                   : (sum + active[i]);
    }
    return sum > temp_bank_bytes ? sum - temp_bank_bytes : 0;
}

inline size_t ds41_super_prefill_dev_bytes(const Ds41SuperPrefillShape &s, int tokens, bool use_down_b) {
    if (tokens <= 0 || s.hidden <= 0) return 0;
    const size_t t = size_t(tokens), H = size_t(s.hidden), K = size_t(std::max(0, s.top_k));
    size_t bytes = ds41_align256(t * H * 2u) +           // whole_xh (__half)
                   ds41_align256(t * H * sizeof(float)) +  // whole_y (float)
                   ds41_align256(t * K * sizeof(float));   // whole_weights (float)
    if (use_down_b) bytes += ds41_align256(t * K * H * 2u);  // whole_down_b (__nv_bfloat16)
    return bytes;
}

inline size_t ds41_super_vram_state_bytes(const Ds41SuperPrefillShape &s, int tokens, bool include_topk) {
    if (tokens <= 0 || s.hidden <= 0 || s.hc_mult <= 0) return 0;
    const size_t t = size_t(tokens), H = size_t(s.hidden), hc = size_t(s.hc_mult);
    size_t bytes = ds41_align256(t * hc * H * 2u) +            // dev_h_bf16 (__nv_bfloat16)
                   ds41_align256(t * hc * sizeof(float)) +     // dev_pre
                   ds41_align256(t * hc * sizeof(float)) +     // dev_post
                   ds41_align256(t * hc * hc * sizeof(float)); // dev_comb
    if (include_topk && s.need_topk) {
        bytes += ds41_align256(t * sizeof(int)) +
                 ds41_align256(t * size_t(std::max(0, s.indexer_top_k)) * sizeof(int));
    }
    return bytes;
}

// Single source of truth for super-window host pinned + pageable bytes across all VRAM/host fallback placements.
inline Ds41SuperHostSplit ds41_super_prefill_host_split(const Ds41SuperPrefillShape &s, int tokens,
                                                        const Ds41SuperStateLayout &lay) {
    if (tokens <= 0 || s.hidden <= 0 || s.hc_mult <= 0) return {};
    const size_t t = size_t(tokens), H = size_t(s.hidden), hc = size_t(s.hc_mult);
    const size_t K = size_t(std::max(0, s.top_k));
    const bool host_h = !lay.h_in_vram;
    const bool host_tk = s.need_topk && !lay.topk_in_vram;
    const bool host_cand = s.need_cand && s.cand_stride > 0 && !lay.cand_in_vram;
    Ds41SuperHostSplit out{};
    out.pinned_bytes = ds41_align256(t * K * sizeof(int)) +
                       (host_h ? (ds41_align256(t * hc * sizeof(float)) +
                                  ds41_align256(t * hc * sizeof(float)) +
                                  ds41_align256(t * hc * hc * sizeof(float))) : 0u) +
                       (host_tk ? ds41_align256(t * sizeof(int)) : 0u);
    out.pageable_bytes = (host_h ? ds41_align256(t * hc * H * (lay.h_bf16 ? 2u : sizeof(float))) : 0u) +
                         (host_tk ? ds41_align256(t * size_t(std::max(0, s.indexer_top_k)) * sizeof(int)) : 0u) +
                         (host_cand ? ds41_align256(t * size_t(s.cand_stride)) : 0u);
    return out;
}

inline size_t ds41_super_prefill_host_bytes(const Ds41SuperPrefillShape &s, int tokens, bool h_bf16 = false) {
    return ds41_super_prefill_host_split(s, tokens, {false, h_bf16, false, false}).total_bytes();
}

// Whether a multi-window layer-major prefill is eligible for a layer-outer super-window:
// gates on the engine's `pf_window >= kDs41PlanPrefillBaseMax` (NOT the balanced `win_cap`, which
// ds41_balanced_prefill_window() shrinks to e.g. 3011 on 9031 tokens or 3709 on 14836 tokens).
inline bool ds41_super_prefill_eligible(int total, int win_cap, int pf_window) noexcept {
    return win_cap > 0 && pf_window >= kDs41PlanPrefillBaseMax && total > win_cap;
}

// Evaluate one candidate `cap > win_cap`: prefers VRAM-resident BF16 state (when !exact and avail_h_vram allows),
// otherwise falls back to host-resident state (exact whole_down_b first, then streaming scatter-add when !exact).
inline Ds41SuperPrefillPlan ds41_plan_super_prefill_for_cap(const Ds41SuperPrefillShape &s, int cap, int win_cap,
                                                            size_t avail_extra_vram, size_t avail_h_vram,
                                                            size_t avail_extra_host, bool exact,
                                                            bool h_bf16 = false) {
    if (win_cap <= 0 || cap <= win_cap || s.hidden <= 0 || s.hc_mult <= 0)
        return {std::max(0, win_cap), false, 0, 0, false, false};
    if (!exact && avail_h_vram > 0) {
        const size_t dev_stream = ds41_super_prefill_dev_bytes(s, cap, /*use_down_b=*/false);
        auto try_vram = [&](bool inc_tk) -> Ds41SuperPrefillPlan {
            const size_t dev_b = dev_stream + ds41_super_vram_state_bytes(s, cap, inc_tk);
            const size_t host_b = ds41_super_prefill_host_split(s, cap, {true, true, inc_tk, false}).total_bytes();
            if (host_b <= avail_extra_host && dev_b <= avail_h_vram && avail_h_vram - dev_b >= kDs41AllocSlack) {
                return {cap, false, dev_b, host_b, true, inc_tk};
            }
            return {};
        };
        if (s.need_topk) {
            if (const auto p = try_vram(true); p.super_cap > 0) return p;
        }
        if (const auto p = try_vram(false); p.super_cap > 0) return p;
    }
    const size_t host_b = ds41_super_prefill_host_bytes(s, cap, h_bf16);
    if (host_b > avail_extra_host) return {win_cap, false, 0, 0, false, false};
    const size_t dev_exact = ds41_super_prefill_dev_bytes(s, cap, true);
    if (dev_exact <= avail_extra_vram && avail_extra_vram - dev_exact >= kDs41AllocSlack) {
        return {cap, true, dev_exact, host_b, false, false};
    }
    if (!exact) {
        const size_t dev_stream = ds41_super_prefill_dev_bytes(s, cap, false);
        if (dev_stream <= avail_extra_vram && avail_extra_vram - dev_stream >= kDs41AllocSlack) {
            return {cap, false, dev_stream, host_b, false, false};
        }
    }
    return {win_cap, false, 0, 0, false, false};
}

// Plan the largest multi-window layer-outer super-window `super_cap in [2 * win_cap .. total]`
// fitting VRAM-resident state (up to `avail_h_vram`) or host-resident state (up to `avail_extra_vram`).
inline Ds41SuperPrefillPlan ds41_plan_super_prefill(const Ds41SuperPrefillShape &s, int total, int win_cap,
                                                    size_t avail_extra_vram, size_t avail_h_vram,
                                                    size_t avail_extra_host, bool exact, bool h_bf16 = false) {
    const auto plan = largest_prefill_window(total, win_cap, [&](int cap) -> std::optional<Ds41SuperPrefillPlan> {
        const auto p = ds41_plan_super_prefill_for_cap(s, cap, win_cap, avail_extra_vram, avail_h_vram, avail_extra_host,
                                                       exact, h_bf16);
        return p.super_cap > win_cap ? std::optional(p) : std::nullopt;
    });
    return plan ? *plan : Ds41SuperPrefillPlan{std::max(0, win_cap), false, 0, 0, false, false};
}

// Balance multi-pass super-window size when `total` exceeds the largest feasible `agreed`
// super-window (so `n_passes >= 2` full expert sweeps are unavoidable). Shrinks `agreed` to
// `ceil(n_sub / n_passes) * win_cap`, keeping the exact same number of expert sweeps and
// sub-windows while eliminating multi-GPU pipeline bubbles, reducing VRAM bank borrowing,
// and preserving VRAM headroom for ckv_f16 / layer_dq / cand_vram.
inline int ds41_balanced_super_cap(int total, int win_cap, int agreed) noexcept {
    if (win_cap <= 0 || agreed <= win_cap || total <= agreed) return agreed;
    const int64_t t64 = total, w64 = win_cap, a64 = agreed;
    const int64_t n_passes = (t64 + a64 - 1) / a64;
    const int64_t n_sub = (t64 + w64 - 1) / w64;
    const int64_t pass_subs = (n_sub + n_passes - 1) / n_passes;
    const int64_t balanced = std::min(a64, pass_subs * w64);
    return balanced > w64 ? int(balanced) : agreed;
}

// Compute DSpark context ring capacity from sliding_window (single source of truth across split ranks).
inline int ds41_dspark_ring_cap(int sliding_window) {
    if (sliding_window <= 0) return 0;
    return std::max(sliding_window + kDs41VerifyMax + 16, sliding_window + kDs41PrefixSlack);
}

// Compute balanced sub-window size using the request's negotiated logical window rather than cached
// buffer capacity so multi-rank callers with mismatched prior pf_work->win_cap agree on sub-window count.
inline int ds41_super_prefill_sub_window(int total, int cached_win_cap, int negotiated_win_cap, int chunk) {
    const int log_win = negotiated_win_cap > 0 ? std::min(cached_win_cap, negotiated_win_cap) : cached_win_cap;
    return ds41_balanced_prefill_window(total, log_win, chunk, log_win);
}

// Verify that all DSpark retained context tokens fit inside the final balanced sub-window of a super-window.
inline bool ds41_super_prefill_dspark_fits_last(int wpos, int super_tokens, int logical_win_cap, int chunk,
                                                 int full_total, int cluster_dspark_ring_cap) {
    if (cluster_dspark_ring_cap <= 0 || super_tokens <= logical_win_cap) return true;
    const int sub_win = ds41_balanced_prefill_window(super_tokens, logical_win_cap, chunk, logical_win_cap);
    const int last_woff = sub_win > 0 ? ((super_tokens - 1) / sub_win) * sub_win : 0;
    const int dspark_total_end = std::max(full_total, wpos + super_tokens);
    const int dspark_keep_from = std::max(0, dspark_total_end - cluster_dspark_ring_cap);
    const int dspark_keep_start = std::max(wpos, dspark_keep_from);
    const int dspark_keep_n = std::max(0, (wpos + super_tokens) - dspark_keep_start);
    return dspark_keep_n == 0 || dspark_keep_start >= wpos + last_woff;
}

// Balance multi-pass `agreed` super-window size while preserving DSpark's last-sub-window invariant across
// every balanced pass whenever `cluster_dspark_ring_cap > 0` (matching `ds41_super_prefill_step_tokens()`).
inline int ds41_balanced_super_cap_for_dspark(int total, int win_cap, int agreed, int chunk, int max_end_pos,
                                              int cluster_dspark_ring_cap) {
    const int balanced = ds41_balanced_super_cap(total, win_cap, agreed);
    if (balanced >= agreed) return agreed;
    if (cluster_dspark_ring_cap > 0) {
        const int full_end = std::max(total, max_end_pos);
        const int wpos_base = full_end - total;
        for (int64_t off = 0; off < total; off += balanced) {
            const int pass_n = int(std::min<int64_t>(balanced, int64_t(total) - off));
            if (pass_n > win_cap &&
                !ds41_super_prefill_dspark_fits_last(wpos_base + int(off), pass_n, win_cap, chunk,
                                                     full_end, cluster_dspark_ring_cap)) {
                return agreed;
            }
        }
    }
    return balanced;
}

// Deterministic step token count shared identically across all split ranks so upstream ranks never enter
// prefill_layer_major_super while the last rank falls back to prefill_layer_major_window for DSpark.
inline int ds41_super_prefill_step_tokens(int wpos, size_t remaining, int logical_win_cap, int super_cap,
                                          int chunk, int full_total, int cluster_dspark_ring_cap, bool layer_major) {
    const int step_cap = layer_major ? std::max(logical_win_cap, super_cap) : logical_win_cap;
    int n = int(std::min<size_t>(size_t(step_cap), remaining));
    if (layer_major && n > logical_win_cap && cluster_dspark_ring_cap > 0 &&
        !ds41_super_prefill_dspark_fits_last(wpos, n, logical_win_cap, chunk, full_total, cluster_dspark_ring_cap)) {
        n = logical_win_cap;
    }
    return n;
}

enum class Ds41DenseI8Path { None, Direct, Slab };

// In auto mode (--prefill-int8 omitted), enable INT8 dense prefill by default only when the format
// supports direct straight-to-INT8 dequantization and lacks a native fused quantized GEMM (e.g. EXL3 /
// GGML_X3: +5% to +10.3% on 2x RTX 3090). Formats that already have a fused GEMM or require 2-pass slab
// quantization (GGUF K-quants / Q8_0 / IQ1_M: +1% to +2%) stay on FP16 by default to avoid paying the
// small KLD cost for a marginal gain; pass --prefill-int8 on to opt in.
inline constexpr bool ds41_dense_i8_auto_worthy(Ds41DenseI8Path path, bool has_fused_gemm) noexcept {
    return path == Ds41DenseI8Path::Direct && !has_fused_gemm;
}

// Dense INT8 prefill policy (--prefill-int8 on|off):
//   0  -> force OFF (100% FP16 dequant_h prefill)
//   1  -> force ON when hardware supports Int8Gemm (sm_80+)
//  -1  -> default ON on GPUs where Int8Gemm::default_on() is true (RTX 30/40/50) and the model's dense
//         projections benefit enough (auto_format_worthy == true)
inline bool ds41_use_prefill_int8(int prefill_int8, bool i8_supported, bool i8_default_on,
                                  bool auto_format_worthy = true) noexcept {
    if (!i8_supported) return false;
    if (prefill_int8 == 0) return false;
    if (prefill_int8 == 1) return true;
    return i8_default_on && auto_format_worthy;
}

// Format/shape eligibility for DS41 dense INT8 prefill GEMMs (qa, kv, qb, oa, ob, shared_*):
//   Direct -> format implements straight-to-INT8 dequant_i8() (EXL3, K6T, IQ4N, TQT, TQV, FQ4)
//   Slab   -> quantized format implements aligned dequant_rows_h() for L2-warm slab -> int8_quant_rows (Q6_K/Q5_K/Q4_K/Q8_0)
// Float matrices (F32/F16/BF16, is_quantized == false) stay on the FP16/FP32 path.
inline constexpr Ds41DenseI8Path ds41_dense_i8_path(
    int rows, int cols, bool is_quantized, int dq_align, bool has_direct_i8) noexcept {
    constexpr int kMaxI8Cols = std::numeric_limits<int32_t>::max() / (127 * 127);
    if (!is_quantized || rows <= 0 || cols <= 0 || cols > kMaxI8Cols || (rows % 4) != 0 || (cols % 4) != 0)
        return Ds41DenseI8Path::None;
    if (has_direct_i8) {
        const bool ok = dq_align > 0 ? ((rows % dq_align) == 0) : ((cols % 32) == 0);
        return ok ? Ds41DenseI8Path::Direct : Ds41DenseI8Path::None;
    }
    return (dq_align > 0 && (rows % dq_align) == 0) ? Ds41DenseI8Path::Slab : Ds41DenseI8Path::None;
}

inline constexpr int ds41_dense_i8_min_tokens(bool has_fused_gemm) noexcept {
    return has_fused_gemm ? 128 : 64;
}

// Exact YOCO causal-cone prefill schedule for models whose last compressed KV source layer precedes the
// final layer (e.g. DeepSeek-V4.1: kv_sources = [2, 8, 14, 20] of 40 layers, sliding_window = 128).
// Above `cut_layer`, layers attend only to compressed KV written at or before `cut_layer` plus their own
// local sliding window (`sliding_window - 1` preceding tokens). Positions before `kv_start[l]` need no
// local SWA KV or attention/MoE at `l > cut_layer`; positions in `[0, kv_start[cut_layer])` at `cut_layer`
// need only compressed KV + indexer keys (`compress_into`). Exact for final logits, SWA rings, prompt-end
// SWA save points (`swa_save_rows`), and DSpark context taps (`dspark_ring_cap`).
struct Ds41YocoPlan {
    int cut_layer = -1;
    std::vector<int> in_start;   // [n_layer]: first logical position whose h_in entering layer l is needed
    std::vector<int> kv_start;   // [n_layer]: first logical position whose local SWA KV at layer l is needed
    std::vector<int> out_start;  // [n_layer]: first logical position whose full layer l output is needed

    bool active() const noexcept { return cut_layer >= 0; }
    int start_in(int l) const noexcept {
        return (cut_layer >= 0 && l >= 0 && l < int(in_start.size())) ? in_start[size_t(l)] : 0;
    }
    int start_kv(int l) const noexcept {
        return (cut_layer >= 0 && l >= 0 && l < int(kv_start.size())) ? kv_start[size_t(l)] : 0;
    }
    int start_out(int l) const noexcept {
        return (cut_layer >= 0 && l >= 0 && l < int(out_start.size())) ? out_start[size_t(l)] : 0;
    }
    uint32_t min_swa_retained(int wpos, int n) const noexcept {
        if (!active() || n <= 0) return 0u;
        const int kv_last = start_kv(int(kv_start.size()) - 1);
        if (kv_last <= wpos) return 0u;
        const int64_t end64 = std::min<int64_t>(int64_t(wpos) + int64_t(n), int64_t(kv_last));
        return end64 > 0 ? uint32_t(end64) : 0u;
    }
};

inline Ds41YocoPlan ds41_plan_yoco_prefill(int n_layer, const std::vector<int> &kv_src_of,
                                           const std::vector<int> &engram_layers, int sliding_window,
                                           int full_total, int swa_save_rows, int dspark_ring_cap,
                                           bool enable = true) {
    if (!enable || n_layer <= 1 || sliding_window <= 0 || full_total <= 1 || int(kv_src_of.size()) != n_layer)
        return {};
    int cut = -1;
    for (int l = 0; l < n_layer; ++l) {
        if (kv_src_of[size_t(l)] == l) cut = l;
    }
    if (cut < 0 || cut >= n_layer - 1) return {};
    for (int l = cut + 1; l < n_layer; ++l) {
        if (kv_src_of[size_t(l)] > cut) return {};
    }
    // Keep Engram layers strictly below `cut` so `cut`'s compress-only prefix never skips an Engram gate.
    for (int el : engram_layers) {
        if (el >= cut) return {};
    }

    Ds41YocoPlan plan;
    plan.cut_layer = cut;
    plan.in_start.assign(size_t(n_layer), 0);
    plan.kv_start.assign(size_t(n_layer), 0);
    plan.out_start.assign(size_t(n_layer), 0);

    const int64_t end64 = int64_t(full_total);
    const int64_t win_dep = int64_t(sliding_window - 1);
    const int64_t tail_kv = std::max<int64_t>({1, sliding_window, swa_save_rows, dspark_ring_cap});
    auto start_from_need = [&](int64_t need) noexcept -> int {
        return need >= end64 ? 0 : int(end64 - need);
    };

    const int64_t last_kv_need = std::min(end64, tail_kv);
    int64_t in_need = last_kv_need;
    plan.out_start[size_t(n_layer - 1)] = start_from_need(1);
    plan.kv_start[size_t(n_layer - 1)] = start_from_need(last_kv_need);
    plan.in_start[size_t(n_layer - 1)] = plan.kv_start[size_t(n_layer - 1)];

    for (int l = n_layer - 2; l >= cut; --l) {
        const int64_t out_need = in_need;
        const int64_t kv_need = std::min(end64, out_need + win_dep);
        in_need = kv_need;
        plan.out_start[size_t(l)] = start_from_need(out_need);
        plan.kv_start[size_t(l)] = start_from_need(kv_need);
        plan.in_start[size_t(l)] = (l == cut) ? 0 : plan.kv_start[size_t(l)];
    }

    return plan;
}

// Minimum per-expert assignment count to switch a Plain-basis expert projection from its grouped
// kernel to dequant_h + cuBLAS FP16 GEMM (returns INT_MAX to stay on the native grouped kernel).
// Formats with a fast native grouped kernel (e.g. X3 pmoe_wide / pmoe_wide128) stay on
// that kernel at all token counts: register-direct FP16-acc Tensor Cores run at 2x the peak rate of
// CUBLAS_COMPUTE_32F on consumer Ampere/Ada/Blackwell GPUs with zero FP16 weight DRAM round-trip.
inline constexpr int ds41_expert_cublas_min_tokens(bool mmq_supported, bool native_expert_gemm) noexcept {
    if (native_expert_gemm) return std::numeric_limits<int>::max();
    return mmq_supported ? 512 : 256;
}

// Cap speculative super-prefill HostTier prefetch (`start_prefill_admit_free`) so background NVMe
// reads finish inside ~75% of the remaining GPU attention + shared-expert window before
// `finish_prefill_admit_free()`, avoiding multi-second synchronous stalls on cold prompts while
// still warming the hottest missing experts for zero-stall VRAM seeding. `disk_gbps` is measured
// once per machine, so divide by `local_ranks` when multiple local ranks share the same drive.
inline size_t ds41_plan_super_admit_cap(size_t miss_count, double rem_gpu_ms,
                                        double disk_gbps, size_t slot_bytes,
                                        int local_ranks = 1) noexcept {
    if (miss_count == 0 || !std::isfinite(rem_gpu_ms) || rem_gpu_ms <= 0.0 || slot_bytes == 0)
        return 0u;
    const double machine_gbps = (std::isfinite(disk_gbps) && disk_gbps > 0.0)
                                    ? std::clamp(disk_gbps, 0.2, 32.0)
                                    : 3.5;
    const double eff_gbps = machine_gbps / double(std::max(1, local_ranks));
    const double exp_ms = (double(slot_bytes) / 1.0e6) / eff_gbps;
    const double raw = (0.75 * rem_gpu_ms) / exp_ms;
    if (!(raw >= 1.0)) return 0u;
    constexpr double kTwoPow64 = 18446744073709551616.0;
    if (raw >= kTwoPow64 || raw >= double(miss_count)) return miss_count;
    return std::min(miss_count, size_t(std::floor(raw)));
}

// Fixed per-token latency estimates matching DS41's layer-0 super-prefill fallbacks so HostTier
// prefetch sizing never depends on live cudaEventQuery / cudaEventElapsedTime jitter.
inline constexpr double kDs41SuperSubMsPerTok = 0.008;
inline constexpr double kDs41SuperSharedMsPerTok = 0.0007;

inline double ds41_super_admit_rem_gpu_ms(int n_moe, int first_moe_nw, bool has_shared_expert) noexcept {
    const int rem_tok = std::max(0, std::max(0, n_moe) - std::max(0, first_moe_nw));
    const double sub_ms = kDs41SuperSubMsPerTok * double(rem_tok);
    const double sh_ms = has_shared_expert ? (kDs41SuperSharedMsPerTok * double(std::max(0, n_moe))) : 0.0;
    return sub_ms + sh_ms;
}

// Deterministic sub-window index at which super-prefill waits on `first_moe_wi`'s router D2H and
// kicks background HostTier admission (after queueing sub-window `first_moe_wi + 1` on the stream).
inline constexpr int ds41_super_admit_trigger_wi(int first_moe_wi, int n_subs) noexcept {
    if (first_moe_wi < 0 || n_subs <= 1 || first_moe_wi >= n_subs - 1) return -1;
    return first_moe_wi + 1;
}

// Deterministic 3-stage prefill wave schedule interleaving RAM scratch waves (`0`) and NVMe waves (`1`)
// without polling ReadPool completion (`host_tier_read_into_done()`). Spreads RAM waves evenly ahead
// of each NVMe wave so admission/eviction order and wave execution never vary with drive latency.
inline std::vector<uint8_t> ds41_plan_pipe_waves(size_t n_nvme, size_t n_scr) {
    if (n_nvme > std::numeric_limits<size_t>::max() - n_scr)
        throw std::length_error("ds41_plan_pipe_waves: wave count overflow");
    std::vector<uint8_t> plan(n_nvme + n_scr, 0u);
    if (n_nvme == 0u) return plan;
    const size_t q = n_scr / n_nvme;
    const size_t r = n_scr % n_nvme;
    size_t pos = 0u;
    for (size_t g = 0u; g < n_nvme; ++g) {
        pos += q + (g < r ? 1u : 0u);
        plan[pos++] = 1u;
    }
    return plan;
}

}  // namespace tqllm
