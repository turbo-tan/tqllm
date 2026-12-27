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
    uint32_t layout;
    int cols;
};

__device__ __forceinline__ V2BankRef pick_v2_bank(const Mat & b0, const Mat & b1, int proj) {
    return proj ? V2BankRef{static_cast<const char *>(b1.p), b1.layout, b1.cols}
                : V2BankRef{static_cast<const char *>(b0.p), b0.layout, b0.cols};
}

__device__ __forceinline__ const FitqSlot & v2_slot_header(V2BankRef bank, int slot) {
    return *reinterpret_cast<const FitqSlot *>(bank.p + size_t(slot) * size_t(bank.layout));
}

// Returns true when a bank's slot stride is strictly smaller than the minimum valid FQ5/FQ6 slot
// (rot_out == 1), proving every valid slot in the bank must use FQ3P5 (code == 3) so decode kernels
// can dispatch to a zero-spill code-3 specialization without changing mixed-code bank semantics.
constexpr bool v2_slot_only_fq3p5(int rows, int cols, uint32_t slot_bytes) noexcept {
    if (rows <= 0 || cols <= 0 || (rows & 127) != 0 || (cols & 127) != 0) return false;
    const uint64_t hdr_meta = sizeof(FitqSlot) + uint64_t(cols >> 3) + uint64_t(rows) * 4ull;
    const uint64_t fq5_stream = uint64_t(rows >> 4) * uint64_t(cols >> 4) * uint64_t(fitq_tile_bytes(5));
    return uint64_t(slot_bytes) < hdr_meta + fq5_stream;
}

template<int FixedCode = 0>
__device__ __forceinline__ void v2_check_slot(const FitqSlot & h, int rows, int cols, uint32_t slot_bytes) {
    int bad = 0;
    if ((threadIdx.x & 31u) == 0u) {
        const bool code_ok = (FixedCode != 0)
            ? (h.code == uint8_t(FixedCode))
            : (h.code == 3u || h.code == 5u || h.code == kFitqCodeFq6);
        const bool rot_ok = (h.rot_in_log2 == 7u) && (h.rot_out_log2 == 0u || h.rot_out_log2 == 7u);
        const uint8_t want_flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (h.rot_out_log2 ? kFitqFlagOutSign : 0u));
        const uint32_t want_out_signs = h.rot_out_log2 ? uint32_t(rows >> 3) : 0u;
        const uint64_t want_stream =
            code_ok ? (uint64_t(rows >> 4) * uint64_t(cols >> 4) * uint64_t(fitq_tile_bytes(h.code))) : 0ull;
        const uint64_t end_off = fitq_stream_offset(h, false) + want_stream;
        bad = (slot_bytes == 0u || (slot_bytes & 63u) != 0u || h.magic != 0x51544946u || !code_ok || !rot_ok ||
               h.flags != want_flags || h.rows != uint32_t(rows) || h.cols != uint32_t(cols) ||
               h.slot_bytes != slot_bytes || h.sign_bytes != uint32_t(cols >> 3) ||
               uint64_t(h.row_scale_bytes) != uint64_t(rows) * 4ull || h.out_sign_bytes != want_out_signs ||
               uint64_t(h.stream_bytes) != want_stream || end_off > uint64_t(slot_bytes) ||
               !isfinite(h.unit) || h.unit <= 0.f || h.centre != fitq_code_centre(h.code))
                  ? 1
                  : 0;
    }
    // Warp-uniform trap in every warp prevents warps 1..7 from reading w_base on corrupt headers while keeping
    // convergence analysis intact so downstream shuffles stay inline without spills.
    if (__shfl_sync(0xffffffffu, bad, 0)) __trap();
}

template<int FixedCode = 0>
__device__ __forceinline__ Mat v2_checked_slot_matrix(
    const Mat & b0, const Mat & b1, int proj, int slot, int rows, const FitqSlot *& h_out) {
    const V2BankRef bank = pick_v2_bank(b0, b1, proj);
    const auto & h = v2_slot_header(bank, slot);
    v2_check_slot<FixedCode>(h, rows, bank.cols, bank.layout);
    h_out = &h;
    Mat m;
    m.p = reinterpret_cast<const char *>(&h) + fitq_stream_offset(h, false);
    m.rows = rows;
    m.cols = bank.cols;
    m.aux = in_signs(h) + h.sign_bytes;
    return m;
}

struct alignas(16) V2GroupedCounts {
    int wide;
    int active;
    int narrow;
};
static_assert(sizeof(V2GroupedCounts) == 16u && alignof(V2GroupedCounts) == 16u);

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
    const bool has_wide128 = tqllm::has_mma_m16n8() && tqllm_dev::smem_optin() >= sizeof(V2ExpertPrefill128Smem);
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
__global__ void __launch_bounds__(128) fitq2_build_tiles_k(
    A8ExpertRoutes routes, int4 * tiles_wide, int4 * tiles_narrow, V2GroupedCounts * counts_dev,
    int2 * active_assigns, int max_wide, int max_narrow, int max_active, V2GroupedMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint64_t slot64 = uint64_t(blockIdx.x) * 4u + (uint32_t(threadIdx.x) >> 5);
    if (slot64 >= uint64_t(routes.slot_count)) return;
    const int slot = int(slot64);
    const int n = min(routes.counts[slot], routes.list_stride);
    if (n <= 0) return;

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
        base_w = v2_claim_range(&counts_dev->wide, nw, max_wide);
        base_n = v2_claim_range(&counts_dev->narrow, nn, max_narrow);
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
        tiles_wide[uint32_t(base_w) + i] = make_int4(slot, off, base_a + off, 0);
    }
    const int narrow_base = (mode == V2GroupedMode::Hybrid) ? ((n >> 7) << 7) : 0;
    for (uint32_t i = lane; i < uint32_t(nn); i += 32u) {
        const int off = narrow_base + int(i << 5);
        tiles_narrow[uint32_t(base_n) + i] = make_int4(slot, off, base_a + off, 0);
    }
}

// Block-128 activation for routed experts: 4 warps/CTA = 512 cols/CTA, zero shared memory.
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
    v2_check_slot(h, rows, bank.cols, bank.layout);
    const int row = per_assignment ? assignment : assignment / routes.topk;
    v2_activate_block128<T, PreAct>(input + size_t(row) * size_t(bank.cols), b, nb, in_signs(h),
                                    blockIdx.z ? act1 : act0, idx, int(threadIdx.x) & 31, clamp_scale);
}

// ---- Flat decode path (routes.counts == nullptr, !routes.dedup) ----
template<int Code>
__device__ __forceinline__ void v2_decode_dot_warp(
    const uint32_t * __restrict__ w_base, int rows, int cols_dim, const A8Act & act, int x_idx,
    int row0, int b0, int b1, uint32_t kp, uint32_t lane, float & acc_lo, float & acc_hi) {
    const int b_start = b0 + int(kp);
    if (b_start >= b1) return;
    constexpr uint32_t tw = uint32_t(fitq_tile_words(Code));
    constexpr bool kCrossB = WarpTileDecoder<Code>::single_load;
    const uint32_t t = lane & 3u;
    const int nb = cols_dim >> 7;
    const int words = cols_dim >> 2;
    const uint32_t nt = uint32_t(rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    // Valid slots have cols >= 128 (kt = cols/16 >= 8) and 4 * kt * nt * tw = stream_bytes < slot_bytes <= UINT32_MAX,
    // so k_tile_stride = nt * tw < 2^27 and b_tile_stride = 32 * k_tile_stride <= stream_bytes < 2^32.
    const uint32_t k_tile_stride = nt * tw;
    const uint32_t b_tile_stride = 32u * k_tile_stride;
    const uint32_t * x_row = reinterpret_cast<const uint32_t *>(act.q) + size_t(x_idx) * size_t(words) + t;
    const WarpTileDecoder<Code> dec(lane);

    size_t b_off = (size_t(uint32_t(b_start) << 3) * nt + row_tile) * tw;
    uint32_t cw0 = 0, fw0 = 0, cw1 = 0, fw1 = 0;
    if constexpr (kCrossB) {
        dec.load_raw(w_base + b_off, lane, cw0, fw0);
        dec.load_raw(w_base + b_off + k_tile_stride, lane, cw1, fw1);
    }
    for (int b = b_start; b < b1; b += 4) {
        int d_lo = 0, d_hi = 0;
        size_t t_off = b_off;
        const size_t next_b_off = b_off + size_t(b_tile_stride);
        const uint32_t * xb = x_row + size_t(b << 5);
        if constexpr (!kCrossB) {
            dec.load_raw(w_base + t_off, lane, cw0, fw0);
            dec.load_raw(w_base + t_off + k_tile_stride, lane, cw1, fw1);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t x0 = __ldg(xb + size_t(s << 3));
            const uint32_t x1 = __ldg(xb + size_t(s << 3) + 4u);
            uint32_t ncw0 = 0, nfw0 = 0, ncw1 = 0, nfw1 = 0;
            if (s < 3) {
                const size_t nt_off = t_off + 2u * size_t(k_tile_stride);
                dec.load_raw(w_base + nt_off, lane, ncw0, nfw0);
                dec.load_raw(w_base + nt_off + k_tile_stride, lane, ncw1, nfw1);
            } else if constexpr (kCrossB) {
                if (b + 4 < b1) {
                    dec.load_raw(w_base + next_b_off, lane, ncw0, nfw0);
                    dec.load_raw(w_base + next_b_off + k_tile_stride, lane, ncw1, nfw1);
                }
            }
            uint32_t a0, a1, a2, a3;
            dec.decode_loaded(cw0, fw0, a0, a1);
            dec.decode_loaded(cw1, fw1, a2, a3);
            d_lo = __dp4a(int(a0), int(x0), d_lo);
            d_lo = __dp4a(int(a2), int(x1), d_lo);
            d_hi = __dp4a(int(a1), int(x0), d_hi);
            d_hi = __dp4a(int(a3), int(x1), d_hi);
            cw0 = ncw0; fw0 = nfw0; cw1 = ncw1; fw1 = nfw1;
            t_off += 2u * size_t(k_tile_stride);
        }
        d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1);
        d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
        d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1);
        d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
        v2_fold_block128_pair<Code>(acc_lo, acc_hi, d_lo, d_hi, act, x_idx, nb, b);
        b_off = next_b_off;
    }
}

template<int FixedCode = 0>
__global__ void __launch_bounds__(256, 4) fitq2_expert_dot_decode_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    float * __restrict__ accum_buf, int splits, bool shared, int y0) {
    const int assign = y0 + int(blockIdx.y);
    const int slot = routes.slots[assign];
    if (slot < 0) return;

    const int proj = (splits == 1) ? int(blockIdx.z) : int(uint32_t(blockIdx.z) / uint32_t(splits));
    const int split = (splits == 1) ? 0 : int(uint32_t(blockIdx.z) % uint32_t(splits));
    const V2BankRef bank = pick_v2_bank(b0_mat, b1_mat, proj);
    const auto & h = v2_slot_header(bank, slot);
    v2_check_slot<FixedCode>(h, rows, bank.cols, bank.layout);
    const auto * w_base = reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(&h) + fitq_stream_offset(h, false));
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.x) * 32 + int(rt) * 16;
    const int nb = bank.cols >> 7;
    const int blk0 = (splits == 1) ? 0 : int((uint32_t(nb) * uint32_t(split)) / uint32_t(splits));
    const int blk1 = (splits == 1) ? nb : int((uint32_t(nb) * uint32_t(split + 1)) / uint32_t(splits));
    const int x_idx = shared ? (assign / routes.topk) : assign;

    float acc_lo = 0.f, acc_hi = 0.f;
    if constexpr (FixedCode != 0) {
        v2_decode_dot_warp<FixedCode>(w_base, rows, bank.cols, act, x_idx, row0, blk0, blk1, kp, lane, acc_lo, acc_hi);
    } else {
        switch (h.code) {
            case 3: v2_decode_dot_warp<3>(w_base, rows, bank.cols, act, x_idx, row0, blk0, blk1, kp, lane, acc_lo, acc_hi); break;
            case 5: v2_decode_dot_warp<5>(w_base, rows, bank.cols, act, x_idx, row0, blk0, blk1, kp, lane, acc_lo, acc_hi); break;
            case kFitqCodeFq6: v2_decode_dot_warp<kFitqCodeFq6>(w_base, rows, bank.cols, act, x_idx, row0, blk0, blk1, kp, lane, acc_lo, acc_hi); break;
            default: asm("trap;"); return;
        }
    }

    __shared__ float red[2][4][16];
    if (t == 0u) {
        red[rt][kp][g] = acc_lo;
        red[rt][kp][g + 8u] = acc_hi;
    }
    __syncthreads();

    if (kp == 0u && lane < 16u) {
        const float sum = __fadd_rn(__fadd_rn(red[rt][0][lane], red[rt][1][lane]),
                                    __fadd_rn(red[rt][2][lane], red[rt][3][lane]));
        const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
        const size_t stride_proj = size_t(splits) * total_a * size_t(rows);
        const size_t stride_split = total_a * size_t(rows);
        accum_buf[size_t(proj) * stride_proj + size_t(split) * stride_split + size_t(assign) * size_t(rows) + row0 + int(lane)] = sum;
    }
}

// ---- Deduplicated decode / verify path (up to 8 tokens sharing one expert slot) ----
template<int Code, int BStep>
__device__ __forceinline__ void v2_dedup_mma_warp(
    const uint32_t * __restrict__ w_base, int rows, int cols_dim, const A8Act & act,
    const int * __restrict__ e, int cols, bool shared,
    int row0, int b0, int b1, uint32_t kp, uint32_t lane, float (&acc)[4]) {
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
    const bool col_e_ok = col_e < cols;
    const int in_e = col_e_ok ? e[idx_off + col_e] : 0;
    const int col_o = col_e + 1;
    const bool col_o_ok = col_o < cols;
    const int in_o = col_o_ok ? e[idx_off + col_o] : 0;

    v2_mma_k_loop<Code, BStep>(w_base, nt, row_tile, nb, b0, b1, kp, lane, x_row, act,
                               in_e, col_e_ok, in_o, col_o_ok, acc);
}

template<int BStep, int FixedCode = 0>
__device__ __forceinline__ bool dispatch_v2_dedup_mma(
    uint32_t code, const uint32_t * __restrict__ w_base, int rows, int cols_dim,
    const A8Act & act, const int * __restrict__ e, int cols, bool shared,
    int row0, int b0, int b1, uint32_t kp, uint32_t lane, float (&acc)[4]) {
    if constexpr (FixedCode != 0) {
        (void)code;
        v2_dedup_mma_warp<FixedCode, BStep>(w_base, rows, cols_dim, act, e, cols, shared, row0, b0, b1, kp, lane, acc);
        return true;
    } else {
        switch (code) {
            case 3: v2_dedup_mma_warp<3, BStep>(w_base, rows, cols_dim, act, e, cols, shared, row0, b0, b1, kp, lane, acc); return true;
            case 5: v2_dedup_mma_warp<5, BStep>(w_base, rows, cols_dim, act, e, cols, shared, row0, b0, b1, kp, lane, acc); return true;
            case kFitqCodeFq6: v2_dedup_mma_warp<kFitqCodeFq6, BStep>(w_base, rows, cols_dim, act, e, cols, shared, row0, b0, b1, kp, lane, acc); return true;
            default: asm("trap;"); return false;
        }
    }
}

template<int FixedCode = 0>
__global__ void __launch_bounds__(256, 4) fitq2_expert_dot_dedup_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    float * __restrict__ accum_buf, int splits, bool shared, int y0) {
    const int * e = routes.dedup + size_t(y0 + int(blockIdx.y)) * kDedupStride;
    const int slot = e[0];
    if (slot < 0) return;
    const int cols = e[1];

    const int proj = (splits == 1) ? int(blockIdx.z) : int(uint32_t(blockIdx.z) / uint32_t(splits));
    const int split = (splits == 1) ? 0 : int(uint32_t(blockIdx.z) % uint32_t(splits));
    const FitqSlot * hp = nullptr;
    const auto m = v2_checked_slot_matrix<FixedCode>(b0_mat, b1_mat, proj, slot, rows, hp);
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.x) * 32 + int(rt) * 16;
    const int nb = m.cols >> 7;
    const int blk0 = (splits == 1) ? 0 : int((uint32_t(nb) * uint32_t(split)) / uint32_t(splits));
    const int blk1 = (splits == 1) ? nb : int((uint32_t(nb) * uint32_t(split + 1)) / uint32_t(splits));

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (!dispatch_v2_dedup_mma<4, FixedCode>(hp->code, static_cast<const uint32_t *>(m.p), m.rows, m.cols,
                                             act, e, cols, shared, row0, blk0, blk1, kp, lane, acc)) return;

    __shared__ float red[2][4][32][4];
    if (kp != 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) red[rt][kp][lane][i] = acc[i];
    }
    __syncthreads();

    if (kp == 0u) {
        #pragma unroll
        for (int q = 1; q < 4; ++q) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fadd_rn(acc[i], red[rt][q][lane][i]);
        }
        const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
        const size_t stride_proj = size_t(splits) * total_a * size_t(m.rows);
        const size_t stride_split = total_a * size_t(m.rows);
        float * dst = accum_buf + size_t(proj) * stride_proj + size_t(split) * stride_split;
        const int row = row0 + int(g);
        const int col = int(2u * t);
        if (col < cols) {
            const int out_a = e[2 + kDedupCols + col];
            dst[size_t(out_a) * size_t(m.rows) + row] = acc[0];
            dst[size_t(out_a) * size_t(m.rows) + row + 8] = acc[2];
        }
        if (col + 1 < cols) {
            const int out_a = e[2 + kDedupCols + col + 1];
            dst[size_t(out_a) * size_t(m.rows) + row] = acc[1];
            dst[size_t(out_a) * size_t(m.rows) + row + 8] = acc[3];
        }
    }
}

// Single-launch fused dedup MMA + F32-scale + FWHT-128 + out_signs epilogue (128 output rows per CTA).
// Eliminates intermediate accum_buf VRAM traffic and the separate epilogue launch when splits == 1.
// __launch_bounds__(256, 4) keeps <= 64 regs/thread for 4 CTAs/SM occupancy on Ampere+.
template<int FixedCode = 0>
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
    v2_check_slot<FixedCode>(h, rows, bank.cols, bank.layout);
    const auto * w_base = reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(&h) + fitq_stream_offset(h, false));
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int block_row0 = int(blockIdx.x) * kV2RowTile;
    const int row0 = block_row0 + int(warp) * 16;
    const int nb = bank.cols >> 7;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (!dispatch_v2_dedup_mma<1, FixedCode>(h.code, w_base, rows, bank.cols, act, e, cols, shared, row0, 0, nb, 0u, lane, acc)) return;

    __shared__ __align__(16) float smem[kDedupCols][kV2SmemStride];
    const int col = int(2u * t);
    const int r_lo = int(warp) * 16 + int(g);
    if (col < cols) {
        smem[col][r_lo] = acc[0];
        smem[col][r_lo + 8] = acc[2];
    }
    if (col + 1 < cols) {
        smem[col + 1][r_lo] = acc[1];
        smem[col + 1][r_lo + 8] = acc[3];
    }
    __syncthreads();

    if (int(warp) >= cols) return;
    void * out_values = proj ? out1.values : out0.values;
    const auto * sc_base = reinterpret_cast<const float *>(in_signs(h) + h.sign_bytes);
    const int out_a = e[2 + kDedupCols + int(warp)];
    const bool has_rot_out = h.rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = block_row0 + (int(lane) << 2);
    const float4 a4 = *reinterpret_cast<const float4 *>(&smem[warp][lane << 2]);
    const float4 sc = *reinterpret_cast<const float4 *>(sc_base + r0);
    float v[4];
    v2_finish_block128(h, a4, sc, has_rot_out, gain, r0, int(lane), v);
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
    const auto m = v2_checked_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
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
// 256 threads (8 warps) = 128 output rows; __launch_bounds__(256, 4) keeps <= 64 regs/thread for
// 4 CTAs/SM (66.7% occupancy on sm_86 with 100 KiB SMEM carveout, zero inner-loop spills).
__global__ void __launch_bounds__(256, 4) fitq2_expert_prefill_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes,
    const int4 * __restrict__ tiles, const int * __restrict__ tile_count,
    A8Act act0, A8Act act1, A8ExpertOutput out0, A8ExpertOutput out1, bool bf16, bool shared) {
    const int tile_idx = int(blockIdx.x);
    if (tile_idx >= *tile_count) return;
    const int4 tile = tiles[tile_idx];
    const int slot = tile.x, first = tile.y, act_base = tile.z;
    const int count = min(kV2ExpertTile, min(routes.counts[slot], routes.list_stride) - first);
    if (count <= 0) return;

    const int proj = int(blockIdx.z);
    const FitqSlot * hp = nullptr;
    const auto m = v2_checked_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
    const uint8_t code = hp->code;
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
    switch (code) {
        case 3: v2_mma32_smem_loop<3>(m, act, map_in, count, rb, warp, lane, smem, acc); break;
        case 5: v2_mma32_smem_loop<5>(m, act, map_in, count, rb, warp, lane, smem, acc); break;
        case kFitqCodeFq6: v2_mma32_smem_loop<kFitqCodeFq6>(m, act, map_in, count, rb, warp, lane, smem, acc); break;
        default: asm("trap;"); return;
    }
    v2_transpose_acc32_to_smem(acc, count, warp, lane, smem);

    // Deliberately rematerialize epilogue pointers after the MMA loop so hp/sc_base/out stay dead across it (REG<=64, STACK:0).
    const int ep_proj = int(blockIdx.z);
    const auto & h = v2_slot_header(pick_v2_bank(b0_mat, b1_mat, ep_proj), tiles[int(blockIdx.x)].x);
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
__global__ void __launch_bounds__(512, 1) fitq2_expert_prefill128_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes,
    const int4 * __restrict__ tiles, const int * __restrict__ tile_count,
    A8Act act0, A8Act act1, A8ExpertOutput out0, A8ExpertOutput out1, bool bf16, bool shared) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || TQLLM_SM70_PATH
    (void)b0_mat; (void)b1_mat; (void)rows; (void)routes; (void)tiles; (void)tile_count;
    (void)act0; (void)act1; (void)out0; (void)out1; (void)bf16; (void)shared;
    tqllm_dev::sm70::no_tensor_mma();
#else
    extern __shared__ __align__(16) char dyn_smem[];
    auto & xsmem = *reinterpret_cast<V2ExpertPrefill128Smem *>(dyn_smem);
    const int tile_idx = int(blockIdx.x);
    if (tile_idx >= *tile_count) return;
    const int4 tile = tiles[tile_idx];
    const int slot = tile.x, first = tile.y, act_base = tile.z;
    const int count = min(kV2Prefill128Cols, min(routes.counts[slot], routes.list_stride) - first);
    if (count <= 0) return;

    const int proj = int(blockIdx.z);
    const FitqSlot * hp = nullptr;
    const auto m = v2_checked_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
    const uint8_t code = hp->code;
    const A8Act act = proj ? act1 : act0;

    v2_fill_grouped_tile<kV2Prefill128Cols>(routes, slot, first, act_base, count, shared,
                                            xsmem.assignments, xsmem.inputs);

    const int row0 = int(blockIdx.y) * kV2RowTile;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const V2ArrayRowMap map_in{xsmem.inputs};

    float acc[2][4][4] = {};
    switch (code) {
        case 3: v2_mma128_smem_loop<3>(m, act, map_in, count, row0, warp, lane, xsmem.body, acc); break;
        case 5: v2_mma128_smem_loop<5>(m, act, map_in, count, row0, warp, lane, xsmem.body, acc); break;
        case kFitqCodeFq6: v2_mma128_smem_loop<kFitqCodeFq6>(m, act, map_in, count, row0, warp, lane, xsmem.body, acc); break;
        default: asm("trap;"); return;
    }
    // Deliberately rematerialize epilogue pointers after the MMA loop so hp/sc_base/out stay dead across it (REG<=128, STACK:0).
    const int ep_proj = int(blockIdx.z);
    const auto & h = v2_slot_header(pick_v2_bank(b0_mat, b1_mat, ep_proj), tiles[int(blockIdx.x)].x);
    void * out_values = ep_proj ? out1.values : out0.values;
    const auto * sc_base = reinterpret_cast<const float *>(in_signs(h) + h.sign_bytes);
    v2_epilogue128_from_acc(
        h, sc_base, int(blockIdx.y) * kV2RowTile, acc, count, warp, lane, xsmem.body,
        V2ExpertStore4{out_values, xsmem.assignments, rows, bf16});
#endif
}

void check_v2_shared_a8(const A8Act & shared) {
    if (shared.q && !v2_act_ptrs_valid(shared))
        throw std::invalid_argument("FITQ2 experts: invalid or misaligned shared A8 activation");
}

void check_v2_bank_mat(const Mat & bank, int expected_cols) {
    if (!bank.p || bank.cols != expected_cols || bank.cols <= 0 || (bank.cols & 127) != 0 ||
        bank.layout == 0u || (bank.layout & 63u) != 0u || (reinterpret_cast<uintptr_t>(bank.p) & 15u) != 0u)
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
        const uint32_t build_blocks = (uint32_t(routes.slot_count) + 3u) / 4u;
        fitq2_build_tiles_k<<<build_blocks, 128, 0, s>>>(
            routes, tiles_wide, tiles_narrow, counts_dev,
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
        if (bounds.wide_tiles > 0) {
            constexpr size_t kWideExpSmem = sizeof(V2ExpertPrefill128Smem);
            static tqllm_dev::PerDevice wide_exp_optin;
            v2_set_dyn_smem_once(wide_exp_optin, fitq2_expert_prefill128_k, kWideExpSmem, "fitq2_expert_prefill128_k");
            fitq2_expert_prefill128_k<<<dim3(bounds.wide_tiles, gy, projections), 512, kWideExpSmem, s>>>(
                b0, b1, rows, routes, tiles_wide, &counts_dev->wide, a0, a1, o0, o1, bf16, shared.q != nullptr);
            check_cuda(cudaGetLastError());
        }
        if (bounds.narrow_tiles > 0) {
            fitq2_expert_prefill_k<<<dim3(bounds.narrow_tiles, gy, projections), 256, 0, s>>>(
                b0, b1, rows, routes, tiles_narrow, &counts_dev->narrow, a0, a1, o0, o1, bf16, shared.q != nullptr);
            check_cuda(cudaGetLastError());
        }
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

    const bool fq3p5_only = v2_slot_only_fq3p5(rows, cols, b0.layout) &&
                            (!b1.p || v2_slot_only_fq3p5(rows, cols, b1.layout));
    const int splits = v2_decode_splits(rows, cols, a, projections);
    if (routes.dedup && routes.dedup_groups > 0 && splits == 1) {
        const auto fn = fq3p5_only ? fitq2_expert_dedup_fused_k<3> : fitq2_expert_dedup_fused_k<0>;
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fn), 256);
        const int row_blocks = rows / kV2RowTile;
        for (int y0 = 0; y0 < routes.dedup_groups; y0 += kMaxGridY) {
            const int ny = std::min(kMaxGridY, routes.dedup_groups - y0);
            fn<<<dim3(row_blocks, ny, projections), 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, o0, o1, bf16, shared.q != nullptr, y0);
        }
        check_cuda(cudaGetLastError());
        act_ws.release();
        return;
    }

    const size_t acc_bytes = size_t(projections) * size_t(splits) * size_t(a) * size_t(rows) * sizeof(float);
    Scratch extra_ws(extra_workspace, acc_bytes, s);
    float * accum_buf = extra_ws.as<float>();
    const int row_blocks = rows >> 5;
    if (routes.dedup && routes.dedup_groups > 0) {
        const auto fn = fq3p5_only ? fitq2_expert_dot_dedup_k<3> : fitq2_expert_dot_dedup_k<0>;
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fn), 256);
        for (int y0 = 0; y0 < routes.dedup_groups; y0 += kMaxGridY) {
            const int ny = std::min(kMaxGridY, routes.dedup_groups - y0);
            fn<<<dim3(row_blocks, ny, projections * splits), 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, accum_buf, splits, shared.q != nullptr, y0);
        }
    } else {
        const auto fn = fq3p5_only ? fitq2_expert_dot_decode_k<3> : fitq2_expert_dot_decode_k<0>;
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fn), 256);
        for (int y0 = 0; y0 < a; y0 += kMaxGridY) {
            const int ny = std::min(kMaxGridY, a - y0);
            fn<<<dim3(row_blocks, ny, projections * splits), 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, accum_buf, splits, shared.q != nullptr, y0);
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
    return v2_expert_flat_extra_bytes(rows, cols, int64_t(routes.tokens) * routes.topk, paired ? 2 : 1);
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
