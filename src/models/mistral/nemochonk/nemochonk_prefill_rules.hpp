#pragma once
// Pure CUDA-free prefill chunk, super-window, and deterministic scatter-sort helpers for NemoChonk.
#include "nemochonk_unified_rules.hpp"
#include "prefill_windows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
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

inline constexpr int kNemoChonkCpuSmallMax = 16;  // decode/verify + small incremental prefill CPU-lane threshold
inline constexpr int kNemoChonkSuperMaxPartialRam = 32768;
inline constexpr int kNemoChonkSuperMinSingleChunk = 64;  // full-RAM heavy-offload single-chunk threshold
inline constexpr int kNemoChonkSuperMinSingleChunkNvme = kNemoChonkCpuSmallMax + 1;  // NVMe-spill single-chunk threshold
inline constexpr int kNemoChonkInVramStreamsMaxTokens = 8192;
inline constexpr int kNemoChonkInVramExtScrCapSlots = 16;  // Pass-B scratch floor protected by keep_pad (capped at sw_transient_slots)
inline constexpr uint64_t kNemoChonkInVramKeepFloorBytes = uint64_t(320) << 20;
inline constexpr uint64_t kNemoChonkInVramDynamicSlackBytes = uint64_t(160) << 20;
inline constexpr uint64_t kNemoChonkInVramHostSpareWarmBytes = uint64_t(1) << 20;
inline constexpr uint64_t kNemoChonkInVramHostSpareColdBytes = uint64_t(32) << 20;
inline constexpr uint64_t kNemoChonkSuperNvmeRingSpareBytes = uint64_t(64) << 20;
inline constexpr uint64_t kNemoChonkSuperHostFallbackSpareBytes = uint64_t(128) << 20;

inline constexpr uint64_t nemochonk_sat_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (b > kMax - a) ? kMax : (a + b);
}

inline constexpr uint64_t nemochonk_sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a == 0u || b == 0u) ? 0u : (a > kMax / b ? kMax : a * b);
}

// Shortest prompt a single-chunk super-window takes. The window streams cold experts past the RAM tier, so the answer
// reads them from disk again: only FITQ 2.0 experts start below 64 tokens.
inline constexpr int nemochonk_super_min_single_chunk(bool fitq2_experts, bool nvme_spill) noexcept {
    return fitq2_experts && nvme_spill ? kNemoChonkSuperMinSingleChunkNvme : kNemoChonkSuperMinSingleChunk;
}

// Per-buffer metadata int count for super-window Pass-B routing/scatter tables (shared with NemoChonkSuperWork).
inline constexpr uint64_t nemochonk_super_meta_ints(int n_expert, int eff_chunk, int top_k) noexcept {
    if (n_expert < 0 || eff_chunk <= 0 || top_k <= 0) return 0u;
    const uint64_t E = uint64_t(n_expert), C = uint64_t(eff_chunk), K = uint64_t(top_k);
    const uint64_t batch_cap = nemochonk_sat_mul_u64(C, K);
    return nemochonk_sat_add_u64(
        nemochonk_sat_add_u64(E, nemochonk_sat_mul_u64(E, C)),
        nemochonk_sat_mul_u64(4u, batch_cap));
}

// Transient GPU VRAM required for a layer-outer super-window of `tokens` tokens with sub-batch `batch_cap`:
// - Default (`!all_a8`): whole_lat_h [tokens, L] FP16 + whole_lat_acc [tokens, L] FP32 + whole_weights [tokens, K] FP32
//   + d_batch_xh [batch_cap, L] FP16 + quad-buffered metadata + 4 MiB slack (covers d_ids_stage & alignment).
// - Shared-A8 (`all_a8`, e.g. FITQ 2.0): conservative upper estimate for shared INT8 activation storage (covers
//   FITQ2 block-128 scales/sums + alignment padding) without whole_lat_h / d_batch_xh, plus double-buffered
//   chunk-sized FP16 CPU-lane staging. Saturates to UINT64_MAX on overflow.
inline uint64_t nemochonk_super_prefill_dev_bytes(int tokens, int latent_dim, int top_k, int batch_cap,
                                                  int n_expert = 512, int chunk = 512, bool all_a8 = false) noexcept {
    if (tokens <= 0 || latent_dim <= 0 || top_k <= 0 || batch_cap <= 0) return 0u;
    const uint64_t t = uint64_t(tokens), L = uint64_t(latent_dim), K = uint64_t(top_k), B = uint64_t(batch_cap);
    const uint64_t E = uint64_t(std::max(0, n_expert));
    const uint64_t C = uint64_t(std::max(0, chunk));
    const uint64_t meta_per_buf = nemochonk_sat_add_u64(
        nemochonk_sat_add_u64(E, nemochonk_sat_mul_u64(E, C)),
        nemochonk_sat_mul_u64(2u, B));
    const uint64_t meta_b = nemochonk_sat_mul_u64(16u, meta_per_buf);
    const uint64_t slack = uint64_t(4) << 20;
    if (all_a8) {
        const uint64_t a8_row_b = nemochonk_sat_add_u64(L, nemochonk_sat_mul_u64((L + 31u) / 32u, 4u));
        const uint64_t per_tok = nemochonk_sat_add_u64(
            nemochonk_sat_add_u64(nemochonk_sat_mul_u64(L, 4u), a8_row_b),
            nemochonk_sat_mul_u64(K, 4u));
        const uint64_t lat_stage_b = nemochonk_sat_mul_u64(4u, nemochonk_sat_mul_u64(C, L));
        return nemochonk_sat_add_u64(
            nemochonk_sat_add_u64(nemochonk_sat_mul_u64(t, per_tok), lat_stage_b),
            nemochonk_sat_add_u64(meta_b, slack));
    }
    const uint64_t per_tok = nemochonk_sat_add_u64(nemochonk_sat_mul_u64(L, 6u), nemochonk_sat_mul_u64(K, 4u));
    const uint64_t batch_xh_b = nemochonk_sat_mul_u64(2u, nemochonk_sat_mul_u64(B, L));
    return nemochonk_sat_add_u64(
        nemochonk_sat_add_u64(nemochonk_sat_mul_u64(t, per_tok), batch_xh_b),
        nemochonk_sat_add_u64(meta_b, slack));
}

inline uint64_t nemochonk_super_streams_vram_bytes(int tokens, int hidden, int hc_mult) noexcept {
    if (tokens <= 0 || hidden <= 0 || hc_mult <= 0) return 0u;
    return nemochonk_sat_mul_u64(uint64_t(tokens), nemochonk_sat_mul_u64(nemochonk_sat_mul_u64(uint64_t(hc_mult), uint64_t(hidden)), 4u));
}

inline uint64_t nemochonk_super_ext_scratch_bytes(int slots, uint64_t max_slot_bytes) noexcept {
    slots &= ~1;
    if (slots < 2 || max_slot_bytes == 0u) return 0u;
    // Matches MixedExpertCache::init_transient_scratch() 6-piece 64 KiB + 256 B alignment headroom.
    constexpr uint64_t kPad = 6u * (uint64_t(65536) + 256u);
    return nemochonk_sat_add_u64(nemochonk_sat_mul_u64(uint64_t(slots), max_slot_bytes), kPad);
}

inline int nemochonk_borrow_ext_scratch_slots(int sw_slots, uint64_t max_slot_bytes,
                                              uint64_t free_vram, uint64_t borrow_pad) noexcept {
    sw_slots &= ~1;
    if (sw_slots < 2 || max_slot_bytes == 0u || free_vram <= borrow_pad) return 0;
    const uint64_t avail = free_vram - borrow_pad;
    for (int sl = sw_slots; sl >= 2; sl -= 2) {
        const uint64_t sb = nemochonk_super_ext_scratch_bytes(sl, max_slot_bytes);
        if (sb < avail) return sl;
    }
    return 0;
}

inline uint64_t nemochonk_super_in_vram_keep_pad(uint64_t base_pad_b, uint64_t ext_scr_b,
                                                 uint64_t dev_arena_b, uint64_t shared_floor = 0u) noexcept {
    const uint64_t dynamic_pad = nemochonk_sat_add_u64(
        base_pad_b, nemochonk_sat_add_u64(nemochonk_sat_add_u64(ext_scr_b, dev_arena_b), kNemoChonkInVramDynamicSlackBytes));
    return nemochonk_sat_add_u64(shared_floor, std::max(kNemoChonkInVramKeepFloorBytes, dynamic_pad));
}

// Single source of truth for the VRAM floor (`free_vram > need_vram`) required to hold multi-chunk
// super-window streams directly in GPU VRAM. Returns UINT64_MAX on invalid dimensions or overflow.
inline uint64_t nemochonk_super_in_vram_total_vram_bytes(int tokens, int chunk, int hidden, int hc_mult,
                                                         int latent_dim, int top_k, int n_expert, bool all_a8,
                                                         uint64_t base_pad_b, uint64_t ext_scr_b,
                                                         uint64_t shared_floor = 0u) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (tokens <= 0 || chunk <= 0 || hidden <= 0 || hc_mult <= 0 || latent_dim <= 0 || top_k <= 0) return kMax;
    const int eff_chunk = std::min(chunk, tokens);
    if (eff_chunk > std::numeric_limits<int>::max() / top_k) return kMax;
    const uint64_t dev_b = nemochonk_super_prefill_dev_bytes(
        tokens, latent_dim, top_k, eff_chunk * top_k, n_expert, eff_chunk, all_a8);
    const uint64_t stream_b = nemochonk_super_streams_vram_bytes(tokens, hidden, hc_mult);
    if (dev_b == 0u || dev_b == kMax || stream_b == 0u || stream_b == kMax) return kMax;
    const uint64_t keep_pad = nemochonk_super_in_vram_keep_pad(base_pad_b, ext_scr_b, dev_b, shared_floor);
    return nemochonk_sat_add_u64(keep_pad, stream_b);
}

inline constexpr bool nemochonk_in_vram_host_fits(uint64_t avail_host, uint64_t meta_add_b,
                                                  uint64_t ids_add_b) noexcept {
    const uint64_t add_b = nemochonk_sat_add_u64(meta_add_b, ids_add_b);
    if (add_b == 0u) return true;
    const uint64_t spare = (meta_add_b == 0u) ? kNemoChonkInVramHostSpareWarmBytes : kNemoChonkInVramHostSpareColdBytes;
    const uint64_t need = nemochonk_sat_add_u64(add_b, spare);
    return need < std::numeric_limits<uint64_t>::max() && avail_host >= need;
}

// Host-RAM admission gate for allocating a fresh double-buffered NVMe staging ring (`2 * cap * stride`).
inline constexpr bool nemochonk_super_nvme_ring_fits(int cap, uint64_t stride, uint64_t avail_host_per_rank,
                                                     uint64_t host_avail_total, uint64_t shared_floor) noexcept {
    if (cap <= 0 || stride == 0u) return false;
    const uint64_t ring_b = nemochonk_sat_mul_u64(2u, nemochonk_sat_mul_u64(uint64_t(cap), stride));
    if (ring_b == std::numeric_limits<uint64_t>::max()) return false;
    if (shared_floor > 0u) {
        return nemochonk_shared_room(size_t(host_avail_total), size_t(ring_b), size_t(shared_floor));
    }
    const uint64_t need = nemochonk_sat_add_u64(ring_b, kNemoChonkSuperNvmeRingSpareBytes);
    return need < std::numeric_limits<uint64_t>::max() && avail_host_per_rank >= need;
}

// Host-RAM admission gate for falling back from in-VRAM streams to host-backed `h_host`.
inline constexpr bool nemochonk_super_host_fallback_fits(uint64_t host_fallback_b,
                                                         uint64_t avail_host_per_rank,
                                                         uint64_t host_avail_total,
                                                         uint64_t shared_floor) noexcept {
    if (shared_floor > 0u) {
        return nemochonk_shared_room(size_t(host_avail_total), size_t(host_fallback_b), size_t(shared_floor));
    }
    const uint64_t need = nemochonk_sat_add_u64(host_fallback_b, kNemoChonkSuperHostFallbackSpareBytes);
    return need < std::numeric_limits<uint64_t>::max() && avail_host_per_rank >= need;
}

// Step down `max_pass_w > chunk` when initial VRAM-stream allocation failed and `h_host` is unaffordable:
// tries halved chunk-aligned widths via `try_alloc(cand_w)`, falling back to `chunk` (`streams_buf`, 0 B `h_host`).
template <class TryAllocFn>
inline int nemochonk_super_step_down_vram_streams(int max_pass_w, int chunk, uint64_t shared_floor,
                                                  TryAllocFn && try_alloc) {
    if (chunk <= 0 || max_pass_w <= chunk) return std::max(0, max_pass_w);
    if (shared_floor == 0u) {
        int cand_w = (std::min(max_pass_w - 1, kNemoChonkInVramStreamsMaxTokens) / chunk) * chunk;
        while (cand_w > chunk) {
            if (try_alloc(cand_w)) return cand_w;
            cand_w = ((cand_w / 2) / chunk) * chunk;
        }
    }
    return chunk;
}

// Re-split `total` tokens into balanced passes each <= `cap` (aligned to `chunk`), preserving sum == `total`.
inline std::vector<int> nemochonk_split_passes_to_cap(int total, int chunk, int cap) {
    if (total <= 0) return {};
    const int eff_chunk = std::max(1, chunk);
    const int eff_cap = std::max(eff_chunk, (cap >= eff_chunk) ? ((cap / eff_chunk) * eff_chunk) : eff_chunk);
    if (total <= eff_cap) return {total};
    const int n_passes = int((int64_t(total) + eff_cap - 1) / eff_cap);
    const int per_pass = int((((int64_t(total) + n_passes - 1) / n_passes + eff_chunk - 1) / eff_chunk) * eff_chunk);
    const int step = std::min(eff_cap, std::max(eff_chunk, per_pass));
    std::vector<int> out;
    out.reserve(size_t(n_passes));
    for (int rem = total; rem > 0;) {
        const int w = std::min(step, rem);
        out.push_back(w);
        rem -= w;
    }
    return out;
}

// Discrete-GPU (`shared_floor == 0`) in-VRAM streams super-window planner: keeps super-window active even when
// host `MemAvailable` is tightly clamped (e.g. high Linux watermark_scale_factor with multi-GiB MemFree) by
// sizing a window whose streams fit directly in GPU VRAM (`h_host = 0`, zero host stream bounce) while
// evaluating incremental pinned-ID host growth per candidate width.
inline int nemochonk_choose_in_vram_super_window(int total, int chunk, int max_win,
                                                 int hidden, int hc_mult, int latent_dim, int top_k,
                                                 uint64_t free_vram, uint64_t base_pad_b, uint64_t ext_scr_b,
                                                 int n_expert, bool all_a8, bool allow_single_chunk,
                                                 uint64_t avail_host, uint64_t meta_add_b, uint64_t cached_ids_elems,
                                                 uint64_t shared_floor = 0u) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (shared_floor > 0u || chunk <= 0 || total <= 0 || max_win <= 0 ||
        hidden <= 0 || hc_mult <= 0 || latent_dim <= 0 || top_k <= 0) {
        return 0;
    }
    auto host_fits_w = [&](int w) noexcept -> bool {
        const uint64_t need_elems = nemochonk_sat_mul_u64(uint64_t(w), uint64_t(top_k));
        if (need_elems == kMax) return false;
        const uint64_t ids_add_b = (need_elems > cached_ids_elems) ? nemochonk_sat_mul_u64(need_elems, 4u) : 0u;
        return nemochonk_in_vram_host_fits(avail_host, meta_add_b, ids_add_b);
    };
    if (total <= chunk) {
        if (!allow_single_chunk || total < kNemoChonkSuperMinSingleChunkNvme || total > max_win) return 0;
        if (total > std::numeric_limits<int>::max() / top_k || !host_fits_w(total)) return 0;
        const uint64_t dev_b = nemochonk_super_prefill_dev_bytes(
            total, latent_dim, top_k, total * top_k, n_expert, total, all_a8);
        if (dev_b == 0u || dev_b == kMax) return 0;
        const uint64_t need = nemochonk_sat_add_u64(base_pad_b, nemochonk_sat_add_u64(dev_b, uint64_t(256) << 20));
        return need < kMax && free_vram >= need ? total : 0;
    }
    const int capped = std::min({total, max_win, kNemoChonkInVramStreamsMaxTokens});
    if (capped <= chunk) return 0;
    auto fits = [&](int w) noexcept -> bool {
        if (!host_fits_w(w)) return false;
        const uint64_t need = nemochonk_super_in_vram_total_vram_bytes(
            w, chunk, hidden, hc_mult, latent_dim, top_k, n_expert, all_a8, base_pad_b, ext_scr_b, 0u);
        return need < kMax && free_vram > need;
    };
    const auto w = largest_prefill_window(capped, chunk, [&](int n) { return fits(n) ? std::optional(n) : std::nullopt; });
    return w ? *w : 0;
}

}  // namespace tqllm
