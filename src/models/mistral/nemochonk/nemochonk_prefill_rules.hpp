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

}  // namespace tqllm
