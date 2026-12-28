#include "common.cuh"
#include "device_caps.hpp"
#include "fitq2_act.cuh"
#include "fitq2_kernels.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tqllm::fitq {
namespace {

constexpr int kV2ExpertTile = kV2PrefillCols;
constexpr int kV2RowTile = kV2PrefillRows;
constexpr int kV2SmemStride = kV2PrefillSmemStride;
using tqllm_cuda::kDedupCols;
using tqllm_cuda::kDedupStride;

struct V2BankRef {
    const char * p;
    const uint64_t * offsets;
    uint32_t layout;
    int cols;
    bool allow_smaller;
};

__device__ __forceinline__ V2BankRef v2_bank_ref(const Mat & b) {
    return {static_cast<const char *>(b.p), static_cast<const uint64_t *>(b.meta),
            b.layout, b.cols, b.meta != nullptr || b.slot_layouts != nullptr};
}

// Keep the ternary on V2BankRef values (never `v2_bank_ref(proj ? b1 : b0)`): selecting a `const Mat &`
// at runtime forces NVCC to spill both 72 B kernel params into 144 B of local stack memory.
__device__ __forceinline__ V2BankRef pick_v2_bank(const Mat & b0, const Mat & b1, int proj) {
    return proj ? v2_bank_ref(b1) : v2_bank_ref(b0);
}

__device__ __forceinline__ const FitqSlot & v2_slot_header(V2BankRef bank, int slot) {
    const size_t off = bank.offsets ? size_t(bank.offsets[slot]) : (size_t(slot) * size_t(bank.layout));
    return *reinterpret_cast<const FitqSlot *>(bank.p + off);
}

__device__ __forceinline__ void v2_check_slot(const FitqSlot & h, int rows, int cols, uint32_t slot_bytes,
                                              bool allow_smaller) {
    int bad = 0;
    if ((threadIdx.x & 31u) == 0u) {
        const bool code_ok = fitq_is_v2_packed_code(h.code);
        const bool rot_ok = (h.rot_in_log2 == 7u) && (h.rot_out_log2 == 0u || h.rot_out_log2 == 7u);
        const uint8_t want_flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (h.rot_out_log2 ? kFitqFlagOutSign : 0u));
        const uint32_t want_out_signs = h.rot_out_log2 ? uint32_t(rows >> 3) : 0u;
        const uint64_t want_stream =
            code_ok ? (uint64_t(rows >> 4) * uint64_t(cols >> 4) * uint64_t(fitq_tile_bytes(h.code))) : 0ull;
        const uint64_t end_off = fitq_stream_offset(h, false) + want_stream;
        const bool slot_ok = allow_smaller
            ? (h.slot_bytes != 0u && (h.slot_bytes & 63u) == 0u && h.slot_bytes <= slot_bytes &&
               end_off <= uint64_t(h.slot_bytes))
            : (h.slot_bytes == slot_bytes && end_off <= uint64_t(slot_bytes));
        bad = (slot_bytes == 0u || (slot_bytes & 63u) != 0u || h.magic != 0x51544946u || !code_ok || !rot_ok ||
               h.flags != want_flags || h.rows != uint32_t(rows) || h.cols != uint32_t(cols) ||
               !slot_ok || h.sign_bytes != uint32_t(cols >> 3) ||
               uint64_t(h.row_scale_bytes) != uint64_t(rows) * 4ull || h.out_sign_bytes != want_out_signs ||
               uint64_t(h.stream_bytes) != want_stream ||
               !isfinite(h.unit) || h.unit <= 0.f || h.centre != fitq_code_centre(h.code))
                  ? 1
                  : 0;
    }
    // Warp-uniform trap in every warp prevents warps 1..7 from reading w_base on corrupt headers while keeping
    // convergence analysis intact so downstream shuffles stay inline without spills.
    if (__shfl_sync(0xffffffffu, bad, 0)) __trap();
}

template<bool Check = false>
__device__ __forceinline__ Mat v2_slot_matrix(
    const Mat & b0, const Mat & b1, int proj, int slot, int rows, const FitqSlot *& h_out) {
    const V2BankRef bank = pick_v2_bank(b0, b1, proj);
    const auto & h = v2_slot_header(bank, slot);
    if constexpr (Check) v2_check_slot(h, rows, bank.cols, bank.layout, bank.allow_smaller);
    h_out = &h;
    Mat m;
    m.p = reinterpret_cast<const char *>(&h) + fitq_stream_offset(h, false);
    m.rows = rows;
    m.cols = bank.cols;
    m.aux = in_signs(h) + h.sign_bytes;
    return m;
}

template<int FixedCode>
__device__ __forceinline__ int v2_dual_tile_pos(int tile_idx, int tile_limit) {
    return (FixedCode >= 0) ? tile_idx : (tile_limit - 1 - tile_idx);
}

struct alignas(16) V2GroupedCounts {
    int wide_fast;
    int wide_gen;
    int wide_total;
    int active;
    int narrow_fast;
    int narrow_gen;
    int narrow_total;
    int pad;
};
static_assert(sizeof(V2GroupedCounts) == kV2GroupedCountsBytes && alignof(V2GroupedCounts) == 16u);

constexpr size_t v2_grouped_assign_offset(int mt) { return sizeof(V2GroupedCounts) + size_t(mt) * sizeof(int4); }

struct V2ExpertPrefill128Smem {
    V2Prefill128Smem body;
    __align__(16) int assignments[kV2Prefill128Cols];
    __align__(16) int inputs[kV2Prefill128Cols];
};  // 68,608 B (67.0 KiB, 0 B static SMEM)
static_assert(sizeof(V2ExpertPrefill128Smem) == 68608u && alignof(V2ExpertPrefill128Smem) == 16u);

struct V2GroupedBounds {
    int active = 0;
    int wide_tiles = 0;
    int narrow_tiles = 0;
    V2GroupedMode mode = V2GroupedMode::Narrow32;
    int total_tiles() const { return wide_tiles + narrow_tiles; }
    size_t extra_bytes() const {
        const int tt = total_tiles();
        if (active <= 0 || tt <= 0) return 0;
        return v2_grouped_assign_offset(tt) + size_t(active) * sizeof(int2);
    }
};

V2GroupedBounds v2_grouped_bounds(const A8ExpertRoutes & routes, int rows) {
    const int64_t by_route = int64_t(routes.tokens) * routes.topk;
    const int64_t by_table = int64_t(routes.slot_count) * routes.list_stride;
    const int64_t max_active64 = std::max<int64_t>(0, std::min(by_route, by_table));
    const int64_t max_tiles64 = (max_active64 + kV2ExpertTile - 1) / kV2ExpertTile + int64_t(routes.slot_count);
    const int64_t int_max = std::numeric_limits<int>::max();
    if (max_active64 > int_max || max_tiles64 > int_max)
        throw std::invalid_argument("FITQ2 experts: grouped route dimensions overflow int32");
    if (!routes.host_counts) {
        return {int(max_active64), 0, int(max_tiles64), V2GroupedMode::Narrow32};
    }
    const bool has_wide128 = v2_host_allow_wide128() && tqllm::has_mma_m16n8() &&
                             tqllm_dev::smem_optin() >= sizeof(V2ExpertPrefill128Smem);
    V2GroupedTileStats st{};
    for (int sl = 0; sl < routes.slot_count; ++sl) {
        const int64_t c = std::min<int64_t>(std::max(0, routes.host_counts[sl]), routes.list_stride);
        st.add_slot(c, has_wide128);
    }
    if (st.exact_active > max_active64 || st.exact_tiles32 > max_tiles64)
        throw std::invalid_argument("FITQ2 experts: host_counts exceeds route capacity");
    const int row_blocks = rows / kV2RowTile;
    const V2GroupedMode mode = v2_plan_grouped_mode(st, row_blocks, has_wide128);
    switch (mode) {
        case V2GroupedMode::Hybrid:
            return {int(st.exact_active), int(st.hybrid_wide_tiles), int(st.hybrid_narrow_tiles), mode};
        case V2GroupedMode::Wide128:
            return {int(st.exact_active), int(st.exact_tiles128), 0, mode};
        case V2GroupedMode::Narrow32:
            return {int(st.exact_active), 0, int(st.exact_tiles32), mode};
    }
    return {int(st.exact_active), 0, int(st.exact_tiles32), V2GroupedMode::Narrow32};
}

__device__ __forceinline__ int v2_claim_range(int * counter, int delta, int limit) {
    if (delta <= 0) return 0;
    const int base = atomicAdd(counter, delta);
    if (delta > limit || base < 0 || base > limit - delta) asm("trap;");
    return base;
}

// Warp-parallel tile & active-assignment builder: 4 warps/CTA = 1 warp/slot, 32-lane coalesced copies.
// Validates each active slot's header once (for b0 and optional b1) and partitions tiles into forward
// [0..*_fast) slots matching `hot_code` and backward [max_* - *_gen..max_*) slots for generic fallback.
__global__ void __launch_bounds__(128) fitq2_build_tiles_k(
    Mat b0_mat, Mat b1_mat, int rows, uint8_t hot_code,
    A8ExpertRoutes routes, int4 * tiles_wide, int4 * tiles_narrow, V2GroupedCounts * counts_dev,
    int2 * active_assigns, int max_wide, int max_narrow, int max_active, V2GroupedMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint64_t slot64 = uint64_t(blockIdx.x) * 4u + (uint32_t(threadIdx.x) >> 5);
    if (slot64 >= uint64_t(routes.slot_count)) return;
    const int slot = int(slot64);
    const int n = min(routes.counts[slot], routes.list_stride);
    if (n <= 0) return;

    const V2BankRef bank0 = v2_bank_ref(b0_mat);
    const auto & h0 = v2_slot_header(bank0, slot);
    v2_check_slot(h0, rows, bank0.cols, bank0.layout, bank0.allow_smaller);
    bool is_hot = (hot_code != 0u) && (h0.code == hot_code);
    if (b1_mat.p) {
        const V2BankRef bank1 = v2_bank_ref(b1_mat);
        const auto & h1 = v2_slot_header(bank1, slot);
        v2_check_slot(h1, rows, bank1.cols, bank1.layout, bank1.allow_smaller);
        is_hot = is_hot && (h1.code == hot_code);
    }

    int nw = 0, nn = 0;
    if (mode == V2GroupedMode::Hybrid) {
        const auto sp = v2_split_slot_tiles(n, true);
        nw = int(sp.wide);
        nn = int(sp.narrow);
    } else if (mode == V2GroupedMode::Wide128) {
        nw = int((uint64_t(n) + uint64_t(kV2Prefill128Cols - 1)) >> 7);
    } else {
        nn = int((uint64_t(n) + uint64_t(kV2ExpertTile - 1)) >> 5);
    }

    int base_w = 0, base_n = 0, base_a = 0;
    if (lane == 0u) {
        (void)v2_claim_range(&counts_dev->wide_total, nw, max_wide);
        (void)v2_claim_range(&counts_dev->narrow_total, nn, max_narrow);
        base_w = v2_claim_range(is_hot ? &counts_dev->wide_fast : &counts_dev->wide_gen, nw, max_wide);
        base_n = v2_claim_range(is_hot ? &counts_dev->narrow_fast : &counts_dev->narrow_gen, nn, max_narrow);
        if (active_assigns) base_a = v2_claim_range(&counts_dev->active, n, max_active);
    }
    base_w = __shfl_sync(0xffffffffu, base_w, 0);
    base_n = __shfl_sync(0xffffffffu, base_n, 0);
    base_a = __shfl_sync(0xffffffffu, base_a, 0);

    if (active_assigns) {
        const int * src = routes.assignments + size_t(slot) * size_t(routes.list_stride);
        for (uint32_t i = lane; i < uint32_t(n); i += 32u) active_assigns[uint32_t(base_a) + i] = make_int2(src[i], slot);
    }
    for (uint32_t i = lane; i < uint32_t(nw); i += 32u) {
        const int off = int(i << 7);
        const uint32_t pos = is_hot ? (uint32_t(base_w) + i) : (uint32_t(max_wide - 1) - (uint32_t(base_w) + i));
        tiles_wide[pos] = make_int4(slot, off, base_a + off, 0);
    }
    const int narrow_base = (mode == V2GroupedMode::Hybrid) ? ((n >> 7) << 7) : 0;
    for (uint32_t i = lane; i < uint32_t(nn); i += 32u) {
        const int off = narrow_base + int(i << 5);
        const uint32_t pos = is_hot ? (uint32_t(base_n) + i) : (uint32_t(max_narrow - 1) - (uint32_t(base_n) + i));
        tiles_narrow[pos] = make_int4(slot, off, base_a + off, 0);
    }
}

// Block-128 activation for routed experts: 4 warps/CTA = 512 cols/CTA, zero shared memory.
// Grouped mode (`active_assigns != nullptr`) already validated every active slot in fitq2_build_tiles_k.
template<class T, V2PreAct PreAct = V2PreAct::None>
__global__ void __launch_bounds__(128) fitq2_expert_act_k(
    Mat b0, Mat b1, int rows, const T * __restrict__ input, A8ExpertRoutes routes,
    const int2 * __restrict__ active_assigns, const int * __restrict__ active_count,
    bool per_assignment, A8Act act0, A8Act act1, int y0, float clamp_scale) {
    const int nb = b0.cols >> 7;
    const int b = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (b >= nb) return;
    const int idx = y0 + int(blockIdx.y);
    int assignment = idx, slot = -1;
    if (active_assigns) {
        if (idx >= *active_count) return;
        const int2 pair = active_assigns[idx];
        assignment = pair.x;
        slot = pair.y;
    } else {
        slot = routes.slots[idx];
        if (slot < 0) return;
    }
    const V2BankRef bank = pick_v2_bank(b0, b1, int(blockIdx.z));
    const auto & h = v2_slot_header(bank, slot);
    if (!active_assigns) v2_check_slot(h, rows, bank.cols, bank.layout, bank.allow_smaller);
    const int row = per_assignment ? assignment : assignment / routes.topk;
    v2_activate_block128<T, PreAct>(input + size_t(row) * size_t(bank.cols), b, nb, in_signs(h),
                                    blockIdx.z ? act1 : act0, idx, int(threadIdx.x) & 31, clamp_scale);
}

// ---- Flat decode path (routes.counts == nullptr, !routes.dedup) ----
// Sequential b0..b1-1 accumulation (BStep = 1) matches v2_mma_k_loop_rt bit-for-bit so single-token flat
// decode and multi-token dedup verification produce identical FP32/BF16 outputs for every matching split count.
__device__ __forceinline__ void v2_decode_dot_warp_rt(
    uint8_t code, const uint32_t * __restrict__ w_base, int rows, int cols_dim, const A8Act & act, int x_idx,
    int row0, int b0, int b1, uint32_t lane, float & acc_lo, float & acc_hi) {
    if (b0 >= b1) return;
    const V2RuntimeTileDecoder dec(code, lane);
    const uint32_t tw = dec.tile_words();
    const float cshift = fitq_v2_gpu_centre_shift(code);
    const uint32_t t = lane & 3u;
    const int nb = cols_dim >> 7;
    const int words = cols_dim >> 2;
    const uint32_t nt = uint32_t(rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    // Valid slots have cols >= 128 and stream_bytes < slot_bytes <= UINT32_MAX, so U32 offsets fit in uint32_t.
    const uint32_t k_tile_stride = nt * tw;
    const uint32_t * wp = w_base + (uint32_t(b0 << 3) * nt + row_tile) * tw;
    const uint32_t * xb = reinterpret_cast<const uint32_t *>(act.q) + size_t(x_idx) * size_t(words) + size_t(b0 << 5) + t;
    const size_t act_base = size_t(x_idx) * size_t(nb);

    for (int b = b0; b < b1; ++b) {
        int d_lo = 0, d_hi = 0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const uint32_t x0 = __ldg(xb + size_t(s << 3));
            const uint32_t x1 = __ldg(xb + size_t(s << 3) + 4u);
            uint32_t a0, a1, a2, a3;
            dec.decode_tile_pair(wp, wp + k_tile_stride, lane, a0, a1, a2, a3);
            d_lo = __dp4a(int(a0), int(x0), d_lo);
            d_lo = __dp4a(int(a2), int(x1), d_lo);
            d_hi = __dp4a(int(a1), int(x0), d_hi);
            d_hi = __dp4a(int(a3), int(x1), d_hi);
            wp += 2u * k_tile_stride;
        }
        d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1);
        d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
        d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1);
        d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
        if (cshift != 0.f) v2_fold_block128_pair<true>(acc_lo, acc_hi, d_lo, d_hi, cshift, act, act_base + size_t(b));
        else v2_fold_block128_pair<false>(acc_lo, acc_hi, d_lo, d_hi, 0.f, act, act_base + size_t(b));
        xb += 32u;
    }
}

// 128-row (8 warps x 16 rows, BStep = 1) flat decode kernel with coalesced float4 accum stores.
__global__ void __launch_bounds__(256, 4) fitq2_expert_dot_decode_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    float * __restrict__ accum_buf, int split_shift, bool shared, int y0) {
    const int assign = y0 + int(blockIdx.y);
    const int slot = routes.slots[assign];
    if (slot < 0) return;

    const int proj = int(blockIdx.z) >> split_shift;
    const int split = int(blockIdx.z) & ((1 << split_shift) - 1);
    const V2BankRef bank = pick_v2_bank(b0_mat, b1_mat, proj);
    const auto & h = v2_slot_header(bank, slot);
    v2_check_slot(h, rows, bank.cols, bank.layout, bank.allow_smaller);
    const auto * w_base = reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(&h) + fitq_stream_offset(h, false));
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int row0 = int(blockIdx.x) * kV2RowTile + int(warp) * 16;
    const int nb = bank.cols >> 7;
    const int blk0 = int((uint32_t(nb) * uint32_t(split)) >> split_shift);
    const int blk1 = int((uint32_t(nb) * uint32_t(split + 1)) >> split_shift);
    const int x_idx = shared ? (assign / routes.topk) : assign;

    float acc_lo = 0.f, acc_hi = 0.f;
    v2_decode_dot_warp_rt(h.code, w_base, rows, bank.cols, act, x_idx, row0, blk0, blk1, lane, acc_lo, acc_hi);

    const uint32_t ep_lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t ep_warp = uint32_t(threadIdx.x) >> 5;
    __shared__ __align__(16) float smem[kV2RowTile];
    if ((ep_lane & 3u) == 0u) {
        const uint32_t r_lo = ep_warp * 16u + (ep_lane >> 2);
        smem[r_lo] = acc_lo;
        smem[r_lo + 8u] = acc_hi;
    }
    __syncthreads();

    if (ep_warp == 0u) {
        const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
        const int r0 = int(blockIdx.x) * kV2RowTile + (int(ep_lane) << 2);
        const float4 a4 = *reinterpret_cast<const float4 *>(&smem[ep_lane << 2]);
        *reinterpret_cast<float4 *>(
            accum_buf + (size_t(blockIdx.z) * total_a + size_t(y0 + int(blockIdx.y))) * size_t(rows) + size_t(r0)) = a4;
    }
}

// ---- Deduplicated decode / verify path (up to 8 tokens sharing one expert slot) ----
__device__ __forceinline__ void v2_dedup_mma_warp_rt(
    uint8_t code, const uint32_t * __restrict__ w_base, int rows, int cols_dim, const A8Act & act,
    const int * __restrict__ e, int cols, bool shared,
    int row0, int b0, int b1, uint32_t lane, float (&acc)[4]) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int nb = cols_dim >> 7;
    const int words = cols_dim >> 2;
    const uint32_t nt = uint32_t(rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);

    const int idx_off = shared ? 2 : (2 + kDedupCols);
    const int x_tok = int(g) < cols ? e[idx_off + int(g)] : -1;
    const uint32_t * x_row = x_tok >= 0 ? (x_base + size_t(x_tok) * size_t(words) + t) : nullptr;
    const int col_e = int(2u * t);
    const int in_e = col_e < cols ? e[idx_off + col_e] : -1;
    const int in_o = (col_e + 1) < cols ? e[idx_off + col_e + 1] : -1;

    v2_mma_k_loop_rt(code, w_base, nt, row_tile, nb, b0, b1, lane, x_row, act, in_e, in_o, acc);
}

__device__ __forceinline__ void v2_transpose_dedup_acc(
    const float (&acc)[4], int cols, uint32_t warp, uint32_t lane, float (&smem)[kDedupCols][kV2SmemStride]) {
    const int r_lo = int(warp) * 16 + int(lane >> 2);
    const int col = int(2u * (lane & 3u));
    if (col < cols) {
        smem[col][r_lo] = acc[0];
        smem[col][r_lo + 8] = acc[2];
    }
    if (col + 1 < cols) {
        smem[col + 1][r_lo] = acc[1];
        smem[col + 1][r_lo + 8] = acc[3];
    }
    __syncthreads();
}

// 128-row (8 warps x 16 rows, BStep = 1) split-K dedup MMA kernel with coalesced float4 accum stores.
// Pairs with fitq2_expert_epilogue_decode_k when splits is a power of two > 1 (split_shift in {1, 2});
// shift/mask indexing avoids live div/mod CSE across the K-loop so __launch_bounds__(256, 4) hits STACK: 0.
__global__ void __launch_bounds__(256, 4) fitq2_expert_dot_dedup_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    float * __restrict__ accum_buf, int split_shift, bool shared, int y0) {
    const int * e = routes.dedup + size_t(y0 + int(blockIdx.y)) * kDedupStride;
    const int slot = e[0];
    if (slot < 0) return;
    const int cols = e[1];

    const int proj = int(blockIdx.z) >> split_shift;
    const int split = int(blockIdx.z) & ((1 << split_shift) - 1);
    const V2BankRef bank = pick_v2_bank(b0_mat, b1_mat, proj);
    const auto & h = v2_slot_header(bank, slot);
    v2_check_slot(h, rows, bank.cols, bank.layout, bank.allow_smaller);
    const auto * w_base = reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(&h) + fitq_stream_offset(h, false));
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int row0 = int(blockIdx.x) * kV2RowTile + int(warp) * 16;
    const int nb = bank.cols >> 7;
    const int blk0 = int((uint32_t(nb) * uint32_t(split)) >> split_shift);
    const int blk1 = int((uint32_t(nb) * uint32_t(split + 1)) >> split_shift);

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    v2_dedup_mma_warp_rt(h.code, w_base, rows, bank.cols, act, e, cols, shared, row0, blk0, blk1, lane, acc);

    // Rematerialize epilogue indices after MMA so they stay dead across the K-loop (REG<=64, STACK:0).
    const uint32_t ep_lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t ep_warp = uint32_t(threadIdx.x) >> 5;
    const int * ep_e = routes.dedup + size_t(y0 + int(blockIdx.y)) * kDedupStride;
    const int ep_cols = ep_e[1];

    __shared__ __align__(16) float smem[kDedupCols][kV2SmemStride];
    v2_transpose_dedup_acc(acc, ep_cols, ep_warp, ep_lane, smem);

    if (int(ep_warp) >= ep_cols) return;
    const int out_a = ep_e[2 + kDedupCols + int(ep_warp)];
    const int r0 = int(blockIdx.x) * kV2RowTile + (int(ep_lane) << 2);
    const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
    const float4 a4 = *reinterpret_cast<const float4 *>(&smem[ep_warp][ep_lane << 2]);
    *reinterpret_cast<float4 *>(
        accum_buf + (size_t(blockIdx.z) * total_a + size_t(out_a)) * size_t(rows) + size_t(r0)) = a4;
}

// Single-launch fused dedup MMA + F32-scale + FWHT-128 + out_signs epilogue (128 output rows per CTA).
// Eliminates intermediate accum_buf VRAM traffic and the separate epilogue launch when splits == 1.
// __launch_bounds__(256, 4) keeps <= 64 regs/thread for 4 CTAs/SM occupancy on Ampere+.
__global__ void __launch_bounds__(256, 4) fitq2_expert_dedup_fused_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    A8ExpertOutput out0, A8ExpertOutput out1, bool bf16, bool shared, int y0) {
    const int * e = routes.dedup + size_t(y0 + int(blockIdx.y)) * kDedupStride;
    const int slot = e[0];
    if (slot < 0) return;
    const int cols = e[1];

    const int proj = int(blockIdx.z);
    const V2BankRef bank = pick_v2_bank(b0_mat, b1_mat, proj);
    const auto & h = v2_slot_header(bank, slot);
    v2_check_slot(h, rows, bank.cols, bank.layout, bank.allow_smaller);
    const auto * w_base = reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(&h) + fitq_stream_offset(h, false));
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int block_row0 = int(blockIdx.x) * kV2RowTile;
    const int row0 = block_row0 + int(warp) * 16;
    const int nb = bank.cols >> 7;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    v2_dedup_mma_warp_rt(h.code, w_base, rows, bank.cols, act, e, cols, shared, row0, 0, nb, lane, acc);

    // Rematerialize epilogue pointers after the MMA loop so h/e/cols stay dead across it (REG<=64, STACK:0).
    const int ep_proj = int(blockIdx.z);
    const int * ep_e = routes.dedup + size_t(y0 + int(blockIdx.y)) * kDedupStride;
    const int ep_cols = ep_e[1];

    __shared__ __align__(16) float smem[kDedupCols][kV2SmemStride];
    v2_transpose_dedup_acc(acc, ep_cols, warp, lane, smem);

    if (int(warp) >= ep_cols) return;
    const auto & ep_h = v2_slot_header(pick_v2_bank(b0_mat, b1_mat, ep_proj), ep_e[0]);
    void * out_values = ep_proj ? out1.values : out0.values;
    const auto * sc_base = reinterpret_cast<const float *>(in_signs(ep_h) + ep_h.sign_bytes);
    const int out_a = ep_e[2 + kDedupCols + int(warp)];
    const bool has_rot_out = ep_h.rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = int(blockIdx.x) * kV2RowTile + (int(lane) << 2);
    const float4 a4 = *reinterpret_cast<const float4 *>(&smem[warp][lane << 2]);
    const float4 sc = *reinterpret_cast<const float4 *>(sc_base + r0);
    float v[4];
    v2_finish_block128(ep_h, a4, sc, has_rot_out, gain, r0, int(lane), v);
    v2_store_vec4(out_values, size_t(out_a) * size_t(rows) + size_t(r0), v, bf16);
}

// Register-shuffle epilogue for flat / split-K decode: 4 warps = 512 rows per CTA, zero smem.
__global__ void __launch_bounds__(128) fitq2_expert_epilogue_decode_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes,
    const float * __restrict__ accum_buf, A8ExpertOutput out0, A8ExpertOutput out1,
    int splits, bool bf16) {
    const int assign = int(blockIdx.x);
    const int slot = routes.slots[assign];
    if (slot < 0) return;

    const int row0 = (int(blockIdx.y) * 4 + (int(threadIdx.x) >> 5)) * kV2RowTile;
    if (row0 >= rows) return;

    const int proj = int(blockIdx.z);
    const FitqSlot * hp = nullptr;
    const auto m = v2_slot_matrix<true>(b0_mat, b1_mat, proj, slot, rows, hp);
    void * out_values = proj ? out1.values : out0.values;

    const int lane = int(threadIdx.x) & 31;
    const bool has_rot_out = hp->rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
    const size_t stride_proj = size_t(splits) * total_a * size_t(m.rows);
    const size_t stride_split = total_a * size_t(m.rows);
    const size_t base_acc = size_t(proj) * stride_proj + size_t(assign) * size_t(m.rows);
    const int r0 = row0 + (lane << 2);

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
    for (int z = 0; z < splits; ++z) {
        const float4 a4 = *reinterpret_cast<const float4 *>(accum_buf + base_acc + size_t(z) * stride_split + r0);
        acc.x = __fadd_rn(acc.x, a4.x);
        acc.y = __fadd_rn(acc.y, a4.y);
        acc.z = __fadd_rn(acc.z, a4.z);
        acc.w = __fadd_rn(acc.w, a4.w);
    }
    const float4 sc = *reinterpret_cast<const float4 *>(static_cast<const float *>(m.aux) + r0);
    float v[4];
    v2_finish_block128(*hp, acc, sc, has_rot_out, gain, r0, lane, v);
    v2_store_vec4(out_values, size_t(assign) * size_t(m.rows) + size_t(r0), v, bf16);
}

// Shared tile setup for 32-col and 128-col grouped expert prefill kernels.
template<int TileCols>
__device__ __forceinline__ void v2_fill_grouped_tile(
    const A8ExpertRoutes & routes, int slot, int first, int act_base, int count,
    bool shared, int * assignments, int * inputs) {
    if (int(threadIdx.x) < TileCols) {
        const int c = int(threadIdx.x);
        int a = 0, x = 0;
        if (c < count) {
            a = routes.assignments[size_t(slot) * size_t(routes.list_stride) + first + c];
            x = shared ? (routes.shared_row_map ? routes.shared_row_map[a] : (a / routes.topk))
                       : (act_base + c);
        }
        assignments[c] = a;
        inputs[c] = x;
    }
    __syncthreads();
}

// ---- Grouped prefill path (routes.counts != nullptr, compact 32-column tiles) ----
// FixedCode >= 0: forward-indexed tiles [0..tile_count) using compile-time WarpTileDecoder<FixedCode>.
// FixedCode < 0: backward-indexed tiles [tile_limit - tile_count..tile_limit) using V2RuntimeTileDecoder.
// Slot headers are validated once per active slot in fitq2_build_tiles_k before launch.
template<int FixedCode>
__global__ void __launch_bounds__(256, 3) fitq2_expert_prefill_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes,
    const int4 * __restrict__ tiles, const int * __restrict__ tile_count, int tile_limit,
    A8Act act0, A8Act act1, A8ExpertOutput out0, A8ExpertOutput out1, bool bf16, bool shared) {
    const int tile_idx = int(blockIdx.x);
    if (tile_idx >= *tile_count) return;
    const int pos = v2_dual_tile_pos<FixedCode>(tile_idx, tile_limit);
    const int4 tile = tiles[pos];
    const int slot = tile.x, first = tile.y, act_base = tile.z;
    const int count = min(kV2ExpertTile, min(routes.counts[slot], routes.list_stride) - first);
    if (count <= 0) return;

    const int proj = int(blockIdx.z);
    const FitqSlot * hp = nullptr;
    const auto m = v2_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
    const A8Act act = proj ? act1 : act0;

    __shared__ int assignments[kV2ExpertTile], inputs[kV2ExpertTile];
    __shared__ V2PrefillSmem smem;
    v2_fill_grouped_tile<kV2ExpertTile>(routes, slot, first, act_base, count, shared, assignments, inputs);

    const int row0 = int(blockIdx.y) * kV2RowTile;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int rb = row0 + int(warp) * 16;
    const V2ArrayRowMap map_in{inputs};

    float acc[kV2ExpertTile / 8][4] = {};
    if constexpr (FixedCode >= 0) {
        v2_mma32_smem_loop<FixedCode>(m, act, map_in, count, rb, warp, lane, smem, acc);
    } else {
        v2_mma32_smem_loop_rt(hp->code, m, act, map_in, count, rb, warp, lane, smem, acc);
    }
    v2_transpose_acc32_to_smem(acc, count, warp, lane, smem);

    // Deliberately rematerialize epilogue pointers after the MMA loop so hp/sc_base/out stay dead across it (REG<=80).
    const int ep_proj = int(blockIdx.z);
    const int ep_pos = v2_dual_tile_pos<FixedCode>(int(blockIdx.x), tile_limit);
    const int ep_slot = reinterpret_cast<const volatile int *>(tiles + ep_pos)[0];
    const auto & h = v2_slot_header(pick_v2_bank(b0_mat, b1_mat, ep_proj), ep_slot);
    void * out_values = ep_proj ? out1.values : out0.values;
    const auto * sc_base = reinterpret_cast<const float *>(in_signs(h) + h.sign_bytes);
    const bool has_rot_out = h.rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = int(blockIdx.y) * kV2RowTile + (int(lane) << 2);
    const float4 sc = *reinterpret_cast<const float4 *>(sc_base + r0);

    const int c_iters = (count + 7) >> 3;
    for (int it = 0; it < c_iters; ++it) {
        const int c = (it << 3) + int(warp);
        if (c >= count) break;
        const int assign = assignments[c];
        const float4 d4 = *reinterpret_cast<const float4 *>(smem.dots + c * kV2SmemStride + (int(lane) << 2));
        float v[4];
        v2_finish_block128(h, d4, sc, has_rot_out, gain, r0, int(lane), v);
        v2_store_vec4(out_values, size_t(assign) * size_t(rows) + size_t(r0), v, bf16);
    }
}

// Wide 2-stage pipelined 128-column grouped prefill kernel (512 threads = 16 warps, 67 KiB dynamic SMEM, sm_80+).
// FixedCode >= 0 uses compile-time WarpTileDecoder<FixedCode> (4-way upfront load_raw MLP, #pragma unroll, STACK:0);
// FixedCode < 0 uses runtime V2RuntimeTileDecoder for remaining mixed-code tiles.
template<int FixedCode>
__global__ void __launch_bounds__(512, 1) fitq2_expert_prefill128_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes,
    const int4 * __restrict__ tiles, const int * __restrict__ tile_count, int tile_limit,
    A8Act act0, A8Act act1, A8ExpertOutput out0, A8ExpertOutput out1, bool bf16, bool shared) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || TQLLM_SM70_PATH
    (void)b0_mat; (void)b1_mat; (void)rows; (void)routes; (void)tiles; (void)tile_count; (void)tile_limit;
    (void)act0; (void)act1; (void)out0; (void)out1; (void)bf16; (void)shared;
    tqllm_dev::sm70::no_tensor_mma();
#else
    extern __shared__ __align__(16) char dyn_smem[];
    auto & xsmem = *reinterpret_cast<V2ExpertPrefill128Smem *>(dyn_smem);
    const int tile_idx = int(blockIdx.x);
    if (tile_idx >= *tile_count) return;
    const int pos = v2_dual_tile_pos<FixedCode>(tile_idx, tile_limit);
    const int4 tile = tiles[pos];
    const int slot = tile.x, first = tile.y, act_base = tile.z;
    const int count = min(kV2Prefill128Cols, min(routes.counts[slot], routes.list_stride) - first);
    if (count <= 0) return;

    v2_fill_grouped_tile<kV2Prefill128Cols>(routes, slot, first, act_base, count, shared,
                                            xsmem.assignments, xsmem.inputs);

    const int proj = int(blockIdx.z);
    const FitqSlot * hp = nullptr;
    const auto m = v2_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
    const A8Act act = proj ? act1 : act0;

    const int row0 = int(blockIdx.y) * kV2RowTile;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const V2ArrayRowMap map_in{xsmem.inputs};

    float acc[2][4][4] = {};
    if constexpr (FixedCode >= 0) {
        v2_mma128_smem_loop<FixedCode>(m, act, map_in, count, row0, warp, lane, xsmem.body, acc);
    } else {
        v2_mma128_smem_loop_rt(hp->code, m, act, map_in, count, row0, warp, lane, xsmem.body, acc);
    }
    // Volatile reload defeats NVCC CSE of `slot` across the MMA loop so `slot`/64b-sign-ext stay dead (REG<=128, STACK:0).
    const int ep_proj = int(blockIdx.z);
    const int ep_pos = v2_dual_tile_pos<FixedCode>(int(blockIdx.x), tile_limit);
    const int ep_slot = reinterpret_cast<const volatile int *>(tiles + ep_pos)[0];
    const auto & h = v2_slot_header(pick_v2_bank(b0_mat, b1_mat, ep_proj), ep_slot);
    void * out_values = ep_proj ? out1.values : out0.values;
    const auto * sc_base = reinterpret_cast<const float *>(in_signs(h) + h.sign_bytes);
    v2_epilogue128_from_acc(
        h, sc_base, int(blockIdx.y) * kV2RowTile, acc, count, warp, lane, xsmem.body,
        V2ExpertStore4{out_values, xsmem.assignments, rows, bf16});
#endif
}

constexpr uint8_t kV2GroupedHotCodes[5] = {
    kFitqCodeFq3p5,
    kFitqCodeFq3,
    kFitqCodeFq2p5,
    kFitqCodeFq4,
    kFitqCodeFq2,
};

// Host-side hint selecting one compile-time specialized FITQ 2.0 expert code for the dual-end tile split.
// Never trusted for correctness: fitq2_build_tiles_k checks each active slot's real device h.code and routes
// any non-matching tile to the generic runtime fallback.
uint8_t v2_pick_grouped_hot_code(const Mat & b0, const Mat & b1, int rows, const A8ExpertRoutes & routes) {
    auto match_uniform = [&](const Mat & m) -> uint8_t {
        if (m.meta || m.slot_layouts) return 0u;
        for (uint8_t c : kV2GroupedHotCodes) {
            const size_t b_no = fitq2_layout_slot_bytes(rows, m.cols, fitq2_pack_layout(c, false));
            const size_t b_ro = fitq2_layout_slot_bytes(rows, m.cols, fitq2_pack_layout(c, true));
            if ((b_no && size_t(m.layout) == b_no) || (b_ro && size_t(m.layout) == b_ro)) return c;
        }
        return 0u;
    };
    const uint8_t u0 = match_uniform(b0);
    const uint8_t u1 = b1.p ? match_uniform(b1) : u0;
    if (!b0.slot_layouts && (!b1.p || !b1.slot_layouts)) {
        return (u0 != 0u && u0 == u1) ? u0 : 0u;
    }
    if ((!b0.slot_layouts && u0 == 0u) || (b1.p && !b1.slot_layouts && u1 == 0u)) return 0u;
    int lim = routes.slot_count;
    if (b0.slot_layouts) {
        if (b0.rows <= 0 || (b0.rows % rows) != 0) return 0u;
        lim = std::min(lim, b0.rows / rows);
    }
    if (b1.p && b1.slot_layouts) {
        if (b1.rows <= 0 || (b1.rows % rows) != 0) return 0u;
        lim = std::min(lim, b1.rows / rows);
    }
    int64_t score[std::size(kV2GroupedHotCodes)] = {};
    int64_t total_cnt = 0;
    for (int sl = 0; sl < lim; ++sl) {
        const int64_t cnt = routes.host_counts
            ? std::min<int64_t>(std::max(0, routes.host_counts[sl]), routes.list_stride)
            : 1;
        if (cnt <= 0) continue;
        total_cnt += cnt;
        const uint8_t c0 = b0.slot_layouts ? fitq2_layout_code(b0.slot_layouts[sl]) : u0;
        const uint8_t c1 = b1.p ? (b1.slot_layouts ? fitq2_layout_code(b1.slot_layouts[sl]) : u1) : c0;
        if (c0 != c1) continue;
        for (size_t k = 0; k < std::size(kV2GroupedHotCodes); ++k) {
            if (c0 == kV2GroupedHotCodes[k]) { score[k] += cnt; break; }
        }
    }
    int best = -1;
    int64_t best_cnt = 0;
    for (size_t k = 0; k < std::size(kV2GroupedHotCodes); ++k) {
        if (score[k] > best_cnt) { best_cnt = score[k]; best = int(k); }
    }
    // Require >= 25% of routed work to match the hot code before paying a dual-end launch.
    return (best >= 0 && total_cnt > 0 && best_cnt * 4 >= total_cnt) ? kV2GroupedHotCodes[size_t(best)] : 0u;
}

struct V2PrefillLaunch {
    const Mat & b0;
    const Mat & b1;
    int rows;
    const A8ExpertRoutes & routes;
    int gy;
    int projections;
    A8Act a0;
    A8Act a1;
    A8ExpertOutput o0;
    A8ExpertOutput o1;
    bool bf16;
    bool shared;
    cudaStream_t s;

    template<bool Wide, int FixedCode>
    void run_code(const int4 * tiles, const int * tile_count, int tile_limit) const {
        const dim3 grid(tile_limit, gy, projections);
        if constexpr (Wide) {
            constexpr size_t kWideExpSmem = sizeof(V2ExpertPrefill128Smem);
            static tqllm_dev::PerDevice wide_exp_optin;  // distinct per <true, FixedCode> instantiation
            v2_set_dyn_smem_once(wide_exp_optin, fitq2_expert_prefill128_k<FixedCode>, kWideExpSmem, "fitq2_expert_prefill128_k");
            fitq2_expert_prefill128_k<FixedCode><<<grid, 512, kWideExpSmem, s>>>(
                b0, b1, rows, routes, tiles, tile_count, tile_limit, a0, a1, o0, o1, bf16, shared);
        } else {
            fitq2_expert_prefill_k<FixedCode><<<grid, 256, 0, s>>>(
                b0, b1, rows, routes, tiles, tile_count, tile_limit, a0, a1, o0, o1, bf16, shared);
        }
        check_cuda(cudaGetLastError());
    }

    template<bool Wide>
    void run_dual(uint8_t hot_code, const int4 * tiles, const int * fast_cnt, const int * gen_cnt, int tile_limit) const {
        if (tile_limit <= 0) return;
        static_assert(std::size(kV2GroupedHotCodes) == 5);
        if (hot_code != 0u) {
            switch (hot_code) {
                case kFitqCodeFq3p5: run_code<Wide, kFitqCodeFq3p5>(tiles, fast_cnt, tile_limit); break;
                case kFitqCodeFq3:   run_code<Wide, kFitqCodeFq3>(tiles, fast_cnt, tile_limit);   break;
                case kFitqCodeFq2p5: run_code<Wide, kFitqCodeFq2p5>(tiles, fast_cnt, tile_limit); break;
                case kFitqCodeFq4:   run_code<Wide, kFitqCodeFq4>(tiles, fast_cnt, tile_limit);   break;
                case kFitqCodeFq2:   run_code<Wide, kFitqCodeFq2>(tiles, fast_cnt, tile_limit);   break;
                default: throw std::logic_error("FITQ2 experts: unsupported grouped hot code");
            }
        }
        run_code<Wide, -1>(tiles, gen_cnt, tile_limit);
    }
};

void check_v2_shared_a8(const A8Act & shared) {
    if (shared.q && !v2_act_ptrs_valid(shared))
        throw std::invalid_argument("FITQ2 experts: invalid or misaligned shared A8 activation");
}

void check_v2_bank_mat(const Mat & bank, int expected_cols) {
    if (!bank.p || bank.cols != expected_cols || bank.cols <= 0 || (bank.cols & 127) != 0 ||
        bank.layout == 0u || (bank.layout & 63u) != 0u || (reinterpret_cast<uintptr_t>(bank.p) & 15u) != 0u ||
        (bank.meta && (reinterpret_cast<uintptr_t>(bank.meta) & 7u) != 0u))
        throw std::invalid_argument("FITQ2 experts: invalid or misaligned bank descriptor");
}

void check_v2_output_ptrs(const A8ExpertOutput & out, bool bf16) {
    if (out.dots)
        throw std::invalid_argument("FITQ2 experts: raw int32 dots are not defined for block-128 A8");
    const uintptr_t val_mask = bf16 ? 7u : 15u;
    if (!out.values || (reinterpret_cast<uintptr_t>(out.values) & val_mask) != 0u)
        throw std::invalid_argument("FITQ2 experts: null or misaligned output pointer");
}

template<class T, V2PreAct PreAct = V2PreAct::None>
void launch_v2_expert_act(const Mat & b0, const Mat & b1, int rows, const T * input,
                          const A8ExpertRoutes & routes, const int2 * active_assigns, const int * active_count,
                          bool per_assignment, A8Act act0, A8Act act1, int total_y, int projections, cudaStream_t s,
                          float clamp_scale = 0.0f) {
    const int gx = ((b0.cols >> 7) + 3) / 4;
    for (int y0 = 0; y0 < total_y; y0 += kMaxGridY) {
        const int ny = std::min(kMaxGridY, total_y - y0);
        fitq2_expert_act_k<T, PreAct><<<dim3(gx, ny, projections), 128, 0, s>>>(
            b0, b1, rows, input, routes, active_assigns, active_count, per_assignment, act0, act1, y0, clamp_scale);
    }
    check_cuda(cudaGetLastError());
}

enum class V2ExpertActKind : uint8_t {
    F32 = 0,
    F16 = 1,
    Bf16ClampedReluSqrF16 = 2,
};

void dispatch_v2_expert_act(const Mat & b0, const Mat & b1, int rows, const void * input, V2ExpertActKind act_kind,
                            const A8ExpertRoutes & routes, const int2 * active_assigns, const int * active_count,
                            bool per_assignment, A8Act act0, A8Act act1, int total_y, int projections,
                            cudaStream_t s, float clamp_scale) {
    switch (act_kind) {
        case V2ExpertActKind::F32:
            launch_v2_expert_act<float, V2PreAct::None>(
                b0, b1, rows, static_cast<const float *>(input), routes, active_assigns, active_count,
                per_assignment, act0, act1, total_y, projections, s, 0.0f);
            return;
        case V2ExpertActKind::F16:
            launch_v2_expert_act<__half, V2PreAct::None>(
                b0, b1, rows, static_cast<const __half *>(input), routes, active_assigns, active_count,
                per_assignment, act0, act1, total_y, projections, s, 0.0f);
            return;
        case V2ExpertActKind::Bf16ClampedReluSqrF16:
            launch_v2_expert_act<__nv_bfloat16, V2PreAct::ClampedReluSqrF16>(
                b0, b1, rows, static_cast<const __nv_bfloat16 *>(input), routes, active_assigns, active_count,
                per_assignment, act0, act1, total_y, projections, s, clamp_scale);
            return;
    }
    throw std::invalid_argument("FITQ2 experts: unknown activation kind");
}

void v2_project(const Mat & b0, const Mat & b1, int rows, const void * input, V2ExpertActKind act_kind,
                const A8ExpertRoutes & routes, A8ExpertOutput o0, A8ExpertOutput o1, bool bf16,
                bool per_assignment, cudaStream_t s, void * workspace, A8Act shared,
                void * extra_workspace, float clamp_scale = 0.0f) {
    if (routes.tokens == 0 || (routes.counts && routes.slot_count == 0)) return;
    if (rows <= 0 || (rows & 127) != 0 || routes.tokens < 0 || routes.topk <= 0 ||
        (!shared.q && !input) ||
        (routes.counts ? (!routes.assignments || routes.list_stride <= 0 || routes.slot_count < 0) : !routes.slots))
        throw std::invalid_argument("FITQ2 experts: invalid shape, routing, or input pointer");
    check_v2_bank_mat(b0, b0.cols);
    if (b1.p) check_v2_bank_mat(b1, b0.cols);
    check_v2_output_ptrs(o0, bf16);
    if (b1.p) check_v2_output_ptrs(o1, bf16);
    if ((workspace && (reinterpret_cast<uintptr_t>(workspace) & 3u)) ||
        (extra_workspace && (reinterpret_cast<uintptr_t>(extra_workspace) & 15u)))
        throw std::invalid_argument("FITQ2 experts: misaligned workspace pointer");
    check_v2_shared_a8(shared);
    if (routes.shared_row_map && (!routes.counts || !shared.q ||
                                  (reinterpret_cast<uintptr_t>(routes.shared_row_map) & 3u) != 0u))
        throw std::invalid_argument("FITQ2 experts: shared_row_map requires grouped routes, shared A8, and 4B alignment");
    const int64_t a64 = int64_t(routes.tokens) * int64_t(routes.topk);
    if (a64 > std::numeric_limits<int>::max())
        throw std::invalid_argument("FITQ2 experts: assignment count overflows int32");
    require_v2_s8("FITQ2 experts");

    const int projections = b1.p ? 2 : 1;
    const int a = int(a64), cols = b0.cols;
    auto a0 = shared, a1 = shared;

    if (routes.counts) {
        const auto bounds = v2_grouped_bounds(routes, rows);
        const size_t need_extra = bounds.extra_bytes();
        if (need_extra == 0) return;
        Scratch extra_ws(extra_workspace, need_extra, s);
        auto * ex = extra_ws.as<char>();
        auto * counts_dev = reinterpret_cast<V2GroupedCounts *>(ex);
        auto * tiles_wide = reinterpret_cast<int4 *>(ex + sizeof(V2GroupedCounts));
        auto * tiles_narrow = tiles_wide + bounds.wide_tiles;
        auto * active_dev = !shared.q
            ? reinterpret_cast<int2 *>(ex + v2_grouped_assign_offset(bounds.total_tiles()))
            : nullptr;
        check_cuda(cudaMemsetAsync(counts_dev, 0, sizeof(V2GroupedCounts), s));
        const uint8_t hot_code = v2_pick_grouped_hot_code(b0, b1, rows, routes);
        const uint32_t build_blocks = (uint32_t(routes.slot_count) + 3u) / 4u;
        fitq2_build_tiles_k<<<build_blocks, 128, 0, s>>>(
            b0, b1, rows, hot_code, routes, tiles_wide, tiles_narrow, counts_dev,
            active_dev, bounds.wide_tiles, bounds.narrow_tiles, bounds.active, bounds.mode);
        check_cuda(cudaGetLastError());

        const size_t act_bytes = shared.q ? 0 : fitq2_act_buf_bytes(cols, bounds.active);
        Scratch act_ws(workspace, projections * act_bytes, s);
        if (!shared.q) {
            a0 = make_v2_act_view(act_ws.as<char>(), cols, bounds.active);
            if (b1.p) a1 = make_v2_act_view(act_ws.as<char>() + act_bytes, cols, bounds.active);
            dispatch_v2_expert_act(b0, b1, rows, input, act_kind, routes, active_dev, &counts_dev->active,
                                   per_assignment, a0, a1, bounds.active, projections, s, clamp_scale);
        }
        const int gy = rows / kV2RowTile;
        if (gy > kMaxGridY) throw std::invalid_argument("FITQ2 experts: row count exceeds gridDim.y");
        const V2PrefillLaunch launch{b0, b1, rows, routes, gy, projections, a0, a1, o0, o1, bf16, shared.q != nullptr, s};
        launch.run_dual<true>(hot_code, tiles_wide, &counts_dev->wide_fast, &counts_dev->wide_gen, bounds.wide_tiles);
        launch.run_dual<false>(hot_code, tiles_narrow, &counts_dev->narrow_fast, &counts_dev->narrow_gen, bounds.narrow_tiles);
        extra_ws.release();
        act_ws.release();
        return;
    }

    const size_t act_bytes = shared.q ? 0 : fitq2_act_buf_bytes(cols, a);
    Scratch act_ws(workspace, projections * act_bytes, s);
    if (!shared.q) {
        a0 = make_v2_act_view(act_ws.as<char>(), cols, a);
        if (b1.p) a1 = make_v2_act_view(act_ws.as<char>() + act_bytes, cols, a);
        dispatch_v2_expert_act(b0, b1, rows, input, act_kind, routes, nullptr, nullptr, per_assignment, a0, a1, a,
                               projections, s, clamp_scale);
    }

    const int splits = v2_decode_splits(rows, cols, a, projections);
    if (routes.dedup && routes.dedup_groups > 0 && splits == 1) {
        static tqllm_dev::PerDevice l1_dedup_fused;
        v2_prefer_l1_once(l1_dedup_fused, reinterpret_cast<const void *>(fitq2_expert_dedup_fused_k), 256);
        const int row_blocks = rows / kV2RowTile;
        for (int y0 = 0; y0 < routes.dedup_groups; y0 += kMaxGridY) {
            const int ny = std::min(kMaxGridY, routes.dedup_groups - y0);
            fitq2_expert_dedup_fused_k<<<dim3(row_blocks, ny, projections), 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, o0, o1, bf16, shared.q != nullptr, y0);
        }
        check_cuda(cudaGetLastError());
        act_ws.release();
        return;
    }

    const size_t acc_bytes = size_t(projections) * size_t(splits) * size_t(a) * size_t(rows) * sizeof(float);
    Scratch extra_ws(extra_workspace, acc_bytes, s);
    float * accum_buf = extra_ws.as<float>();
    if (splits != 1 && splits != 2 && splits != 4)
        throw std::logic_error("FITQ2 experts: decode splits must be a power of two in {1, 2, 4}");
    const int split_shift = (splits == 4) ? 2 : (splits == 2 ? 1 : 0);
    const int row_blocks = rows / kV2RowTile;
    if (routes.dedup && routes.dedup_groups > 0) {
        static tqllm_dev::PerDevice l1_dedup_dot;
        v2_prefer_l1_once(l1_dedup_dot, reinterpret_cast<const void *>(fitq2_expert_dot_dedup_k), 256);
        for (int y0 = 0; y0 < routes.dedup_groups; y0 += kMaxGridY) {
            const int ny = std::min(kMaxGridY, routes.dedup_groups - y0);
            fitq2_expert_dot_dedup_k<<<dim3(row_blocks, ny, projections * splits), 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, accum_buf, split_shift, shared.q != nullptr, y0);
        }
    } else {
        static tqllm_dev::PerDevice l1_decode_dot;
        v2_prefer_l1_once(l1_decode_dot, reinterpret_cast<const void *>(fitq2_expert_dot_decode_k), 256);
        for (int y0 = 0; y0 < a; y0 += kMaxGridY) {
            const int ny = std::min(kMaxGridY, a - y0);
            fitq2_expert_dot_decode_k<<<dim3(row_blocks, ny, projections * splits), 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, accum_buf, split_shift, shared.q != nullptr, y0);
        }
    }
    check_cuda(cudaGetLastError());

    const dim3 ep_grid(a, (rows + 511) / 512, projections);
    fitq2_expert_epilogue_decode_k<<<ep_grid, 128, 0, s>>>(b0, b1, rows, routes, accum_buf, o0, o1, splits, bf16);
    check_cuda(cudaGetLastError());
    extra_ws.release();
    act_ws.release();
}

} // namespace

size_t v2_expert_extra_bytes(int rows, int cols, const A8ExpertRoutes & routes, bool paired) {
    if (rows <= 0 || (rows & 127) != 0 || cols <= 0 || routes.tokens <= 0 || routes.topk <= 0) return 0;
    if (routes.counts) {
        if (routes.slot_count <= 0 || routes.list_stride <= 0) return 0;
        return v2_grouped_bounds(routes, rows).extra_bytes();
    }
    const int64_t a64 = int64_t(routes.tokens) * routes.topk;
    if (a64 > std::numeric_limits<int>::max())
        throw std::invalid_argument("FITQ2 experts: assignment count overflows int32");
    return v2_expert_flat_extra_bytes(rows, cols, a64, paired ? 2 : 1);
}

void v2_expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const A8ExpertRoutes & routes,
                         A8ExpertOutput eg, A8ExpertOutput eu, bool bf16, cudaStream_t s, void * workspace,
                         A8Act shared, void * extra_workspace) {
    if (!g.p && !u.p) throw std::invalid_argument("FITQ2 experts: both gate and up banks are null");
    const Mat & b0 = g.p ? g : u;
    const Mat & b1 = (g.p && u.p) ? u : Mat{};
    const A8ExpertOutput o0 = g.p ? eg : eu;
    const A8ExpertOutput o1 = (g.p && u.p) ? eu : A8ExpertOutput{};
    v2_project(b0, b1, rows, x, V2ExpertActKind::F32, routes, o0, o1, bf16, false, s, workspace, shared, extra_workspace);
}

void v2_expert_down_a8(const Mat & d, int rows, const __half * x, const A8ExpertRoutes & routes,
                       A8ExpertOutput ed, bool bf16, cudaStream_t s, void * workspace, void * extra_workspace) {
    v2_project(d, {}, rows, x, V2ExpertActKind::F16, routes, ed, {}, bf16, true, s, workspace, {}, extra_workspace);
}

void v2_expert_down_a8_bf16_clamped_relu_sqr(const Mat & d, int rows, const __nv_bfloat16 * x, float clamp_scale,
                                             const A8ExpertRoutes & routes, A8ExpertOutput ed, bool bf16,
                                             cudaStream_t s, void * workspace, void * extra_workspace) {
    v2_project(d, {}, rows, x, V2ExpertActKind::Bf16ClampedReluSqrF16,
               routes, ed, {}, bf16, true, s, workspace, {}, extra_workspace, clamp_scale);
}

void v2_expert_project_h(const Mat & m, int rows, const __half * x, const A8ExpertRoutes & routes,
                         __nv_bfloat16 * y, bool per_assignment, cudaStream_t s) {
    v2_project(m, {}, rows, x, V2ExpertActKind::F16, routes, {y}, {}, true, per_assignment, s, nullptr, {}, nullptr);
}

} // namespace tqllm::fitq
