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
    const int grid_limit = kNemoChonkGatherGridMaxY / std::max(1, top_k);
    int resolved = default_chunk;
    if (override_chunk > 0) {
        if (override_chunk < kNemoChonkChunkMin || override_chunk > kNemoChonkChunkMax) {
            throw std::invalid_argument("NemoChonk: --nemochonk-chunk must be 0 (default) or in [" +
                                        std::to_string(kNemoChonkChunkMin) + ", " +
                                        std::to_string(kNemoChonkChunkMax) + "]");
        }
        resolved = override_chunk;
    }
    if (resolved > grid_limit) {
        if (clamped) *clamped = true;
        return grid_limit;
    }
    return resolved;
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
// Uses stable 8-bit LSD radix sort over sign-flipped uint32 keys, skipping uniform byte passes (O(n), zero fallback).
inline void nemochonk_fill_sorted_scatter_map(const int * asg, int n, int cap, int * map) {
    if (n <= 0) return;
    if (n == 1) {
        map[0] = asg[0];
        map[cap] = 0;
        return;
    }
    constexpr int kRadix = 256;
    uint32_t hist[4][kRadix] = {};
    bool sorted = true;
    int prev = asg[0];
    for (int r = 0; r < n; ++r) {
        const int v = asg[r];
        if (v < prev) sorted = false;
        prev = v;
        const uint32_t key = uint32_t(v) ^ 0x80000000u;
        ++hist[0][key & 0xFFu];
        ++hist[1][(key >> 8) & 0xFFu];
        ++hist[2][(key >> 16) & 0xFFu];
        ++hist[3][(key >> 24) & 0xFFu];
    }
    if (sorted) {
        for (int i = 0; i < n; ++i) {
            map[i] = asg[i];
            map[cap + i] = i;
        }
        return;
    }
    int passes[4];
    int n_passes = 0;
    const uint32_t first_key = uint32_t(asg[0]) ^ 0x80000000u;
    for (int s = 0; s < 4; ++s) {
        const uint32_t first_b = (first_key >> (s * 8)) & 0xFFu;
        if (hist[s][first_b] != uint32_t(n)) passes[n_passes++] = s;
    }
    thread_local std::vector<int> tmp_a;
    thread_local std::vector<int> tmp_r;
    if (n_passes > 1) {
        if (tmp_a.size() < size_t(n)) tmp_a.resize(size_t(n));
        if (tmp_r.size() < size_t(n)) tmp_r.resize(size_t(n));
    }
    const int * src_a = asg;
    const int * src_r = nullptr;
    int * dst_a = (n_passes & 1) ? map : tmp_a.data();
    int * dst_r = (n_passes & 1) ? (map + cap) : tmp_r.data();
    for (int pi = 0; pi < n_passes; ++pi) {
        const int shift = passes[pi] * 8;
        int pos[kRadix];
        int at = 0;
        for (int b = 0; b < kRadix; ++b) {
            pos[b] = at;
            at += int(hist[passes[pi]][b]);
        }
        if (pi == 0) {
            for (int r = 0; r < n; ++r) {
                const int v = src_a[r];
                const uint32_t b = ((uint32_t(v) ^ 0x80000000u) >> shift) & 0xFFu;
                const int o = pos[b]++;
                dst_a[o] = v;
                dst_r[o] = r;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                const int v = src_a[i];
                const uint32_t b = ((uint32_t(v) ^ 0x80000000u) >> shift) & 0xFFu;
                const int o = pos[b]++;
                dst_a[o] = v;
                dst_r[o] = src_r[i];
            }
        }
        src_a = dst_a;
        src_r = dst_r;
        const bool next_to_map = (dst_a != map);
        dst_a = next_to_map ? map : tmp_a.data();
        dst_r = next_to_map ? (map + cap) : tmp_r.data();
    }
}

}  // namespace tqllm
