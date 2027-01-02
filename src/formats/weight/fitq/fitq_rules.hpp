#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace tqllm::fitq {

constexpr int kMaxGridY = 65535;

constexpr int prefill_tile(int tokens) { return tokens <= 8 ? 8 : 32; }

constexpr int i8_chunk_size(int rows, int n) {
    const size_t denom = rows > 0 ? size_t(rows) * sizeof(int) : sizeof(int);
    const size_t max_tok = (64ULL << 20) / denom;
    const int cap = int(std::clamp<size_t>(max_tok, 64, kMaxGridY));
    return n < cap ? n : cap;
}

constexpr int split_k(int cols, int rows, int tokens) {
    if (tokens > 8 || rows > 8192) return 1;
    if (cols >= 4096) return 4;
    return cols >= 2048 ? 2 : 1;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr int act_stride(int cols) { return (cols + 31) / 32 * 32; }
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr int sum_stride(int cols) { return (cols + 127) / 128; }
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr bool act_in_registers(int cols, int block) {
    return block <= 128 && (cols & 127) == 0 && cols <= 5120;
}

constexpr size_t fitq_align16(size_t n) { return (n + 15u) & ~size_t(15); }

constexpr size_t fitq_act_buf_bytes(int cols, int cap) {
    return fitq_align16(size_t(cap) * act_stride(cols) + size_t(cap) * sizeof(float) +
                        size_t(cap) * sum_stride(cols) * sizeof(int));
}

struct MmaPlan {
    bool use_p8_gemv = false, fused_p8 = false;
    int tile = 8, cap = 0, splits = 1;
};

constexpr MmaPlan plan_dense_mma(int rows, int cols, int n, bool plain8, bool aligned16, bool rot_out_one) {
    MmaPlan p{};
    if (n <= 0) return p;
    p.use_p8_gemv = plain8 && n <= 8 && aligned16 && (cols & 15) == 0;
    p.fused_p8 = p.use_p8_gemv && rot_out_one;
    p.tile = prefill_tile(n);
    p.cap = n < p.tile ? n : p.tile;
    p.splits = p.use_p8_gemv ? 1 : split_k(cols, rows, n);
    return p;
}

constexpr size_t exact_mma_workspace_bytes(int rows, int cols, int n, bool plain8, bool aligned16,
                                           bool rot_out_one, bool has_shared_act) {
    if (n <= 0) return 0;
    const auto p = plan_dense_mma(rows, cols, n, plain8, aligned16, rot_out_one);
    const size_t body = (has_shared_act ? 0 : fitq_act_buf_bytes(cols, p.cap)) +
                        (p.fused_p8 ? 0 : fitq_align16(size_t(p.cap) * size_t(rows) * size_t(p.splits) * sizeof(int)));
    return body ? 16u + body : 0;
}

// Monotonic upper bound over 1..n tokens so a caller reserving once for max_tokens
// never under-allocates when split_k() jumps at tokens <= 8.
constexpr size_t dense_mma_workspace_bytes(int rows, int cols, int n, bool plain8, bool aligned16,
                                           bool rot_out_one, bool has_shared_act) {
    const size_t own = exact_mma_workspace_bytes(rows, cols, n, plain8, aligned16, rot_out_one, has_shared_act);
    if (n <= 8) return own;
    const size_t at8 = exact_mma_workspace_bytes(rows, cols, 8, plain8, aligned16, rot_out_one, has_shared_act);
    return own > at8 ? own : at8;
}

// ---- FITQ 2.0 (Block-128 A8 + FWHT-128 + F32 s_row) pure dispatch & workspace rules ----

constexpr int kV2PrefillMaxCap = 512;

constexpr size_t fitq2_act_buf_bytes(int cols, int cap) {
    if (cols <= 0 || (cols % 128) != 0 || cap <= 0) return 0;
    const size_t nb = size_t(cols) / 128u;
    return fitq_align16(size_t(cap) * size_t(cols))
         + fitq_align16(size_t(cap) * nb * sizeof(float))
         + fitq_align16(size_t(cap) * nb * sizeof(int));
}

constexpr int v2_split_k(int cols, int rows, int tokens) {
    if (tokens > 8 || rows > 16384) return 1;
    if (rows > 8192) return cols >= 4096 ? 2 : 1;
    if (cols >= 4096) return (rows <= 2048) ? 8 : 4;
    return cols >= 2048 ? 2 : 1;
}

// Pure decode split-K planner for routed experts (flat & dedup).
// Large-K short-N projections (cols >= 4096, rows <= 2048, e.g. down 1536x7168) use splits = 4 so the
// 128-row 4-CTA/SM dedup kernel saturates SMs across both partial-VRAM (a = 4..20) and full-VRAM verify.
constexpr int v2_decode_splits(int rows, int cols, int assignments, int projections) noexcept {
    if (cols >= 4096 && rows <= 2048) return 4;
    return (cols >= 1024 && int64_t(assignments) * ((rows + 31) / 32) * projections <= 512) ? 2 : 1;
}

// Monotonic flat/dedup decode extra-workspace upper bound over 1..assignments.
constexpr size_t v2_expert_flat_extra_bytes(int rows, int cols, int64_t assignments, int projections) noexcept {
    if (rows <= 0 || cols <= 0 || assignments <= 0 || projections <= 0 ||
        assignments > std::numeric_limits<int>::max()) return 0;
    const int64_t per = int64_t((rows + 31) / 32) * projections;
    int64_t worst = assignments;
    if (cols >= 4096 && rows <= 2048) {
        worst = 4 * assignments;
    } else if (cols >= 1024 && per > 0) {
        const int64_t max_split2 = std::min<int64_t>(assignments, 512 / per);
        worst = std::max(worst, 2 * max_split2);
    }
    return size_t(projections) * size_t(worst) * size_t(rows) * sizeof(float);
}

struct V2MmaPlan {
    int tile = 8;
    int cap = 0;
    int splits = 1;
};

constexpr V2MmaPlan plan_v2_dense_mma(int rows, int cols, int n, bool plain8 = false) {
    V2MmaPlan p{};
    if (rows <= 0 || cols <= 0 || n <= 0) return p;
    // The prefill kernels own 128 rows per block; other row counts (a plain8 head) stay on the 16-row kernels, 8 tokens a call.
    const int max_cap = (rows % 128) == 0 ? kV2PrefillMaxCap : 8;
    p.cap = n < max_cap ? n : max_cap;
    p.tile = prefill_tile(p.cap);
    p.splits = plain8 ? 1 : v2_split_k(cols, rows, n);
    return p;
}

// Fused MMA+epilogue (zero intermediate accum): prefill tile=32, or decode tile=8 with splits=1 & rot_out=1.
constexpr bool v2_plan_uses_fused(const V2MmaPlan & p, uint32_t layout) noexcept {
    return p.splits == 1 && (p.tile == 32 || (p.tile == 8 && (layout >> 8) == 0u));
}

// Wide 128-column cooperative SMEM-weight MMA dispatch rules (sm_80+ Ampere+ only).
constexpr bool v2_use_dense_wide128(int tokens, bool has_ampere_mma) noexcept {
    return has_ampere_mma && tokens >= 64;
}

// Per-slot hybrid wide128/narrow32 tile split for grouped prefill (sm_80+ Ampere+):
// full 128-col chunks and tails > 64 go to wide128 (>= 3x weight reuse), while small slots
// or tails in [1, 64] go to 1 or 2 narrow32 tiles (4 CTAs/SM). Note: wide + narrow <= ceil(count / 32).
constexpr size_t kV2GroupedCountsBytes = 32u;

struct V2GroupedTileSplit {
    int64_t wide = 0;
    int64_t narrow = 0;
    int64_t wide_active = 0;
};

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr V2GroupedTileSplit v2_split_slot_tiles(int64_t count, bool allow_wide128) noexcept {
    if (count <= 0) return {};
    if (!allow_wide128) return {0, (count - 1) / 32 + 1, 0};
    const int64_t full = count / 128;
    const int64_t rem = count & 127;
    if (rem == 0) return {full, 0, count};
    if (rem > 64) return {full + 1, 0, count};
    return {full, (rem + 31) / 32, full * 128};
}

struct V2GroupedTileStats {
    int64_t exact_active = 0;
    int64_t exact_tiles32 = 0;
    int64_t exact_tiles128 = 0;
    int64_t hybrid_wide_tiles = 0;
    int64_t hybrid_wide_active = 0;
    int64_t hybrid_narrow_tiles = 0;

    constexpr void add_slot(int64_t count, bool allow_wide128) noexcept {
        if (count <= 0) return;
        exact_active += count;
        exact_tiles32 += (count - 1) / 32 + 1;
        exact_tiles128 += (count - 1) / 128 + 1;
        if (allow_wide128) {
            const auto sp = v2_split_slot_tiles(count, true);
            hybrid_wide_tiles += sp.wide;
            hybrid_wide_active += sp.wide_active;
            hybrid_narrow_tiles += sp.narrow;
        }
    }
};

enum class V2GroupedMode : uint8_t {
    Narrow32 = 0,
    Wide128 = 1,
    Hybrid = 2,
};

// Choose single-kernel Wide128, single-kernel Narrow32, or Hybrid (Wide128 + Narrow32) grouped prefill.
// Hybrid fires only when both halves fill enough CTAs (`min(wide, narrow) * row_blocks >= 512`) so two
// launches never pay a serial wave-tail penalty (e.g. small row_blocks=12 down projections), and when
// the wide half averages > 64 tokens/tile. Otherwise pick Wide128 only when 32-col needs >= 3x as many
// tiles and wide128 averages > 64 tokens/tile (tails > 64 and well-filled full shapes; short tails <= 64
// and mixed low-row-block down projections stay on Narrow32). All comparisons are signed-int64 overflow-free.
constexpr V2GroupedMode v2_plan_grouped_mode(const V2GroupedTileStats & st, int row_blocks,
                                             bool has_wide128) noexcept {
    if (!has_wide128 || st.exact_tiles128 <= 0 || row_blocks <= 0) return V2GroupedMode::Narrow32;
    const int64_t min_half =
        st.hybrid_wide_tiles < st.hybrid_narrow_tiles ? st.hybrid_wide_tiles : st.hybrid_narrow_tiles;
    if (min_half > 0 && (min_half >= 512 || min_half * int64_t(row_blocks) >= 512) &&
        st.hybrid_wide_active >= 0 && st.hybrid_wide_active / 65 >= st.hybrid_wide_tiles) {
        return V2GroupedMode::Hybrid;
    }
    const int64_t t128 = st.exact_tiles128;
    if (st.exact_tiles32 >= 0 && st.exact_tiles32 / 3 >= t128 &&
        st.exact_active >= 0 && st.exact_active / 65 >= t128) {
        return V2GroupedMode::Wide128;
    }
    return V2GroupedMode::Narrow32;
}

constexpr size_t v2_exact_workspace_bytes(int rows, int cols, int n, bool has_shared_act,
                                          uint32_t layout = (7u << 8), bool plain8 = false) {
    if (rows <= 0 || cols <= 0 || n <= 0) return 0;
    const auto p = plan_v2_dense_mma(rows, cols, n, plain8);
    const size_t act_b = has_shared_act ? 0 : fitq2_act_buf_bytes(cols, p.cap);
    const size_t acc_b = v2_plan_uses_fused(p, layout)
        ? 0
        : fitq_align16(size_t(p.cap) * size_t(rows) * size_t(p.splits) * sizeof(float));
    const size_t body = act_b + acc_b;
    return body ? 16u + body : 0;
}

// Monotonic upper bound over 1..n tokens so a caller reserving once for max_tokens
// never under-allocates when v2_split_k() jumps at tokens <= 8.
constexpr size_t v2_dense_workspace_bytes(int rows, int cols, int n, bool has_shared_act,
                                          uint32_t layout = (7u << 8), bool plain8 = false) {
    const size_t own = v2_exact_workspace_bytes(rows, cols, n, has_shared_act, layout, plain8);
    if (n <= 8) return own;
    const size_t at8 = v2_exact_workspace_bytes(rows, cols, 8, has_shared_act, layout, plain8);
    return own > at8 ? own : at8;
}

constexpr int kV2MaxGroupedSlices = 16;

// Monotonic workspace bytes for grouped_slices_project_a8() over 1..tokens (decode/verify tile=8, tokens <= 8).
constexpr size_t v2_grouped_slices_workspace_bytes(int rows, int cols, int groups, int tokens,
                                                   uint32_t layout = (7u << 8), bool plain8 = false) {
    const uint32_t rot_out = layout >> 8;
    if (rows <= 0 || (rows % 128) != 0 || cols <= 0 || (cols % 128) != 0 ||
        groups < 2 || groups > kV2MaxGroupedSlices || tokens <= 0 || (rot_out != 0u && rot_out != 7u))
        return 0;
    const int cap = tokens < 8 ? tokens : 8;
    const auto p = plan_v2_dense_mma(rows, cols, cap, plain8);
    const size_t total_toks = size_t(groups) * size_t(cap);
    const size_t act_b = fitq2_act_buf_bytes(cols, int(total_toks));
    const size_t acc_b = v2_plan_uses_fused(p, layout)
        ? 0
        : fitq_align16(total_toks * size_t(rows) * size_t(p.splits) * sizeof(float));
    const size_t body = act_b + acc_b;
    return body ? 16u + body : 0;
}

} // namespace tqllm::fitq
