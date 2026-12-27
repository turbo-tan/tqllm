#pragma once
// Pure CUDA-free prefill chunk, super-window, and deterministic scatter-sort helpers for NemoChonk.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

inline constexpr int kNemoChonkChunkMin = 32;
inline constexpr int kNemoChonkChunkMax = 8192;
inline constexpr int kNemoChonkSuperMaxMin = 64;
inline constexpr int kNemoChonkSuperMaxMax = 131072;
inline constexpr int kNemoChonkGatherGridMaxY = 65535;

// Resolve prefill chunk rows from an optional CLI override (0 uses default_chunk).
// Routed gather launches use gridDim.y = chunk * top_k, capped at CUDA's 65535 limit.
inline int nemochonk_resolve_chunk(int override_chunk, int default_chunk, int top_k,
                                   bool * clamped = nullptr) {
    if (clamped) *clamped = false;
    if (override_chunk <= 0) return default_chunk;
    if (override_chunk < kNemoChonkChunkMin || override_chunk > kNemoChonkChunkMax) {
        throw std::invalid_argument("NemoChonk: --nemochonk-chunk must be 0 (default) or in [" +
                                    std::to_string(kNemoChonkChunkMin) + ", " +
                                    std::to_string(kNemoChonkChunkMax) + "]");
    }
    const int grid_limit = kNemoChonkGatherGridMaxY / std::max(1, top_k);
    if (override_chunk > grid_limit) {
        if (clamped) *clamped = true;
        return grid_limit;
    }
    return override_chunk;
}

// Resolve layer-outer super-window cap in tokens (0 uses default_max).
inline int nemochonk_resolve_super_max(int override_max, int default_max) {
    if (override_max <= 0) return default_max;
    if (override_max < kNemoChonkSuperMaxMin || override_max > kNemoChonkSuperMaxMax) {
        throw std::invalid_argument("NemoChonk: --nemochonk-super-max must be 0 (default) or in [" +
                                    std::to_string(kNemoChonkSuperMaxMin) + ", " +
                                    std::to_string(kNemoChonkSuperMaxMax) + "]");
    }
    return override_max;
}

// Sort (assignment, source row) pairs into map: sorted ids at [0, n), source rows at [cap, cap + n).
// Equal assignments preserve ascending source-row order (matching std::sort on std::pair<int, int>).
// Uses stable counting sort for dense nonnegative assignment ids; falls back to std::sort for negative or sparse ids.
inline void nemochonk_fill_sorted_scatter_map(const int * asg, int n, int cap, int * map) {
    if (n <= 0) return;
    int max_a = asg[0];
    bool nonnegative = true;
    for (int r = 0; r < n; ++r) {
        max_a = std::max(max_a, asg[r]);
        nonnegative = nonnegative && asg[r] >= 0;
    }
    if (!nonnegative || uint64_t(max_a) > 4u * uint64_t(n)) {
        std::vector<std::pair<int, int>> v(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) v[size_t(r)] = {asg[r], r};
        std::sort(v.begin(), v.end());
        for (int i = 0; i < n; ++i) {
            map[i] = v[size_t(i)].first;
            map[cap + i] = v[size_t(i)].second;
        }
        return;
    }
    std::vector<int> next(static_cast<size_t>(max_a) + 1u, 0);
    for (int r = 0; r < n; ++r) ++next[size_t(asg[r])];
    int at = 0;
    for (int a = 0; a <= max_a; ++a) {
        const int cnt = next[size_t(a)];
        next[size_t(a)] = at;
        at += cnt;
    }
    for (int r = 0; r < n; ++r) {
        const int a = asg[r];
        const int i = next[size_t(a)]++;
        map[i] = a;
        map[cap + i] = r;
    }
}

}  // namespace tqllm
