#pragma once
// Pure CUDA-free planning rules for NemoChonk background full-bank expert preloading (#362, #421).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tqllm {

inline constexpr int kNemoChonkPreloadBatchMin = 8;
inline constexpr int kNemoChonkPreloadBatch = 32;  // bounds prepare() staging; 128/512 load no faster (#360)
inline constexpr int kNemoChonkPreloadBatchMax = 64;
inline constexpr int kNemoChonkPreloadRetryCooldownMs = 5000;
inline constexpr size_t kNemoChonkDecodePreloadWarmTokens = 16;
inline constexpr int kNemoChonkDecodePreloadSlicesPerStep = 1;

// Deterministic per-step slice quota for advancing background full-bank preloading between decode
// steps while an answer runs (#421 bullet 1). Waits until `generated_tokens >= warm_tokens` so TTFT
// and short replies stay uncontended, then grants each decode step a fixed slice count (preserving
// #574 HostExpertTier determinism and avoiding wall-clock budget overshoot).
inline constexpr int nemochonk_decode_preload_slices(
    size_t generated_tokens, bool local_preload_pending, bool preload_paused,
    size_t warm_tokens = kNemoChonkDecodePreloadWarmTokens,
    int slices_per_step = kNemoChonkDecodePreloadSlicesPerStep) noexcept {
    if (!local_preload_pending || preload_paused || slices_per_step <= 0 || generated_tokens < warm_tokens) {
        return 0;
    }
    return slices_per_step;
}

// Overflow-safe retry gate for paused background preload: free VRAM must grow past `paused_free_b`
// by at least `need_margin_b` (and strictly grow when `need_margin_b == 0`).
inline constexpr bool nemochonk_preload_retry_ready(size_t free_b, size_t paused_free_b,
                                                    size_t need_margin_b) noexcept {
    return free_b > paused_free_b && (free_b - paused_free_b) >= need_margin_b;
}

// Idle retry cooldown gate: cools only after a prior attempt when `cooldown_ms > 0`
// and fewer than `cooldown_ms` milliseconds have elapsed.
inline constexpr bool nemochonk_preload_cooldown_active(int64_t elapsed_ms, bool has_last_retry,
                                                        int64_t cooldown_ms = kNemoChonkPreloadRetryCooldownMs) noexcept {
    return has_last_retry && cooldown_ms > 0 && elapsed_ms < cooldown_ms;
}

// Plan-derived preload slice size clamped to [8, 64], `n_expert`, and (when > 0) `tier_class_cap`
// (HostExpertTier::class_active_blocks(layer) so bank->prepare() never exhausts ensure()).
// Defaults to kNemoChonkPreloadBatch (32) when `expert_bytes`, `slice_budget_b`, or `n_expert` is unset.
inline constexpr int nemochonk_preload_batch_for_plan(size_t expert_bytes, size_t slice_budget_b,
                                                      int n_expert, int tier_class_cap = 0) noexcept {
    int batch = kNemoChonkPreloadBatch;
    if (n_expert > 0) {
        if (expert_bytes > 0 && slice_budget_b > 0) {
            const size_t fit = slice_budget_b / expert_bytes;
            batch = fit >= size_t(kNemoChonkPreloadBatchMax) ? kNemoChonkPreloadBatchMax
                    : (fit <= size_t(kNemoChonkPreloadBatchMin) ? kNemoChonkPreloadBatchMin : int(fit));
        }
        if (batch > n_expert) batch = n_expert;
    }
    if (tier_class_cap > 0 && batch > tier_class_cap) batch = tier_class_cap;
    return batch;
}

// Incremental cursor for background full-bank expert preloading (#362): walks full-capacity MoE layers
// in slices of up to `batch_size` non-resident experts, skipping partial layers and experts already loaded
// on demand by an early request.
struct NemoChonkPreloadCursor {
    int layer = 0;
    int next_expert = 0;

    void reset() noexcept {
        layer = 0;
        next_expert = 0;
    }

    template <class HoldsAllFn, class IsResidentFn>
    bool has_remaining(int n_layers, int n_experts, HoldsAllFn && holds_all, IsResidentFn && is_resident) {
        if (n_layers <= 0 || n_experts <= 0) {
            layer = std::max(0, n_layers);
            next_expert = 0;
            return false;
        }
        while (layer < n_layers) {
            if (!holds_all(layer)) {
                ++layer;
                next_expert = 0;
                continue;
            }
            while (next_expert < n_experts && is_resident(layer, next_expert)) {
                ++next_expert;
            }
            if (next_expert < n_experts) return true;
            ++layer;
            next_expert = 0;
        }
        return false;
    }

    template <class HoldsAllFn, class IsResidentFn>
    int next_batch(int n_layers, int n_experts, int batch_size, HoldsAllFn && holds_all,
                   IsResidentFn && is_resident, std::vector<int> & out_ids) {
        out_ids.clear();
        if (batch_size <= 0 || !has_remaining(n_layers, n_experts, holds_all, is_resident)) return -1;
        const int picked_layer = layer;
        const size_t cap = size_t(std::min(batch_size, n_experts));
        out_ids.reserve(cap);
        while (next_expert < n_experts && out_ids.size() < cap) {
            const int e = next_expert++;
            if (!is_resident(picked_layer, e)) out_ids.push_back(e);
        }
        if (next_expert >= n_experts) {
            ++layer;
            next_expert = 0;
        }
        return picked_layer;
    }
};

// Finish remaining full-bank preload in parallel across all ranks before chunk 0 when an early long prompt
// would otherwise touch nearly every expert per layer serially across --split layer ranks.
inline constexpr bool nemochonk_finish_preload_for_prompt(size_t new_tokens, int n_expert,
                                                          int n_expert_used) noexcept {
    if (new_tokens < 512u || n_expert <= 0 || n_expert_used <= 0) return false;
    return uint64_t(new_tokens) * uint64_t(n_expert_used) >= uint64_t(n_expert) * 4u;
}

}  // namespace tqllm
