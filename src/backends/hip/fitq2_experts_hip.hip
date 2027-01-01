// Native AMD ROCm/HIP wave32 routed-expert FITQ 2.0 decode, dedup, and grouped prefill kernels.
#include "fitq2_hip.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm::fitq {
namespace {

using namespace hip_detail;
using tqllm_cuda::kDedupCols;
using tqllm_cuda::kDedupStride;

constexpr int kV2ExpertTile = kV2PrefillCols;
static_assert(kV2ExpertTile == 64);
constexpr int kV2RowTile = kV2PrefillRows;
constexpr int kV2SmemStride = kV2PrefillSmemStride;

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
    if (tqllm_hip::shfl(tqllm_hip::kWave32Mask, bad, 0)) __builtin_trap();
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

struct alignas(16) V2GroupedCounts {
    int active;
    int narrow_total;
    uint32_t present_mask;  // bit c set iff a specialized tile with code c exists; bit 0 set iff a generic tile exists.
};
static_assert(sizeof(V2GroupedCounts) <= kV2GroupedCountsBytes && alignof(V2GroupedCounts) == 16u);

constexpr size_t v2_grouped_assign_offset(int mt) { return sizeof(V2GroupedCounts) + size_t(mt) * sizeof(int4); }

struct V2GroupedBounds {
    int active = 0;
    int narrow_tiles = 0;
    size_t extra_bytes() const {
        if (active <= 0 || narrow_tiles <= 0) return 0;
        return v2_grouped_assign_offset(narrow_tiles) + size_t(active) * sizeof(int2);
    }
};

V2GroupedBounds v2_grouped_bounds(const A8ExpertRoutes & routes) {
    const int64_t by_route = int64_t(routes.tokens) * routes.topk;
    const int64_t by_table = int64_t(routes.slot_count) * routes.list_stride;
    const int64_t max_active64 = std::max<int64_t>(0, std::min(by_route, by_table));
    const int64_t max_tiles64 = (max_active64 + kV2ExpertTile - 1) / kV2ExpertTile + int64_t(routes.slot_count);
    const int64_t int_max = std::numeric_limits<int>::max();
    if (max_active64 > int_max || max_tiles64 > int_max)
        throw std::invalid_argument("FITQ2 experts: grouped route dimensions overflow int32");
    if (!routes.host_counts) {
        return {int(max_active64), int(max_tiles64)};
    }
    int64_t exact_active = 0;
    int64_t exact_tiles = 0;
    for (int sl = 0; sl < routes.slot_count; ++sl) {
        const int64_t c = std::min<int64_t>(std::max(0, routes.host_counts[sl]), routes.list_stride);
        exact_active += c;
        if (c > 0) exact_tiles += (c + kV2ExpertTile - 1) / kV2ExpertTile;
    }
    if (exact_active > max_active64 || exact_tiles > max_tiles64)
        throw std::invalid_argument("FITQ2 experts: host_counts exceeds route capacity");
    return {int(exact_active), int(exact_tiles)};
}

__device__ __forceinline__ int v2_claim_range(int * counter, int delta, int limit) {
    if (delta <= 0) return 0;
    const int base = atomicAdd(counter, delta);
    if (delta > limit || base < 0 || base > limit - delta) __builtin_trap();
    return base;
}

__global__ void __launch_bounds__(128) fitq2_build_tiles_k(
    Mat b0_mat, Mat b1_mat, int rows, uint32_t hot_mask,
    A8ExpertRoutes routes, int4 * tiles_narrow, V2GroupedCounts * counts_dev,
    int2 * active_assigns, int max_narrow, int max_active) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint64_t slot64 = uint64_t(blockIdx.x) * 4u + (uint32_t(threadIdx.x) >> 5);
    if (slot64 >= uint64_t(routes.slot_count)) return;
    const int slot = int(slot64);
    const int n = min(routes.counts[slot], routes.list_stride);
    if (n <= 0) return;

    const V2BankRef bank0 = v2_bank_ref(b0_mat);
    const auto & h0 = v2_slot_header(bank0, slot);
    v2_check_slot(h0, rows, bank0.cols, bank0.layout, bank0.allow_smaller);
    uint8_t pair_code = h0.code;
    if (b1_mat.p) {
        const V2BankRef bank1 = v2_bank_ref(b1_mat);
        const auto & h1 = v2_slot_header(bank1, slot);
        v2_check_slot(h1, rows, bank1.cols, bank1.layout, bank1.allow_smaller);
        if (h1.code != pair_code) pair_code = 0u;
    }
    const bool is_hot = (pair_code < 32u) && ((hot_mask & (1u << pair_code)) != 0u);
    const int tag = is_hot ? int(pair_code) : 0;

    const int nn = int((uint64_t(n) + uint64_t(kV2ExpertTile - 1)) / uint64_t(kV2ExpertTile));
    int base_n = 0, base_a = 0;
    if (lane == 0u) {
        base_n = v2_claim_range(&counts_dev->narrow_total, nn, max_narrow);
        atomicOr(&counts_dev->present_mask, 1u << uint32_t(tag));
        if (active_assigns) base_a = v2_claim_range(&counts_dev->active, n, max_active);
    }
    base_n = tqllm_hip::shfl(tqllm_hip::kWave32Mask, base_n, 0);
    base_a = tqllm_hip::shfl(tqllm_hip::kWave32Mask, base_a, 0);

    if (active_assigns) {
        const int * src = routes.assignments + size_t(slot) * size_t(routes.list_stride);
        for (uint32_t i = lane; i < uint32_t(n); i += 32u) active_assigns[uint32_t(base_a) + i] = make_int2(src[i], slot);
    }
    for (uint32_t i = lane; i < uint32_t(nn); i += 32u) {
        const int off = int(i * uint32_t(kV2ExpertTile));
        tiles_narrow[uint32_t(base_n) + i] = make_int4(slot, off, base_a + off, tag);
    }
}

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

// ---- Routed-expert decode (flat) & deduplicated verify/decode (up to kDedupCols) warp K-loops ----
// Flat decode (v2_expert_dot_flat_impl) stays register-resident with zero K-loop LDS barriers.
// Deduplicated decode/verify dispatches by group width (bit-identical to flat decode for all cols 1..8):
//   - cols == 1: register-resident flat decode (zero K-loop LDS / barriers).
//   - cols in [2, 3]: register-resident sudot4 with warp-private permuted sx_small[8][3] (zero smem.acc RMW).
//   - cols in [4, 8]: double-buffered CTA-shared activation staging (8x fewer VMEM activation loads, 1 CTA
//     barrier per Block-128) + native wave32 16x16x16 INT8 WMMA with register-resident FP32 accumulators.
// All three tiers share one 7,424 B LDS union (down from 12,448 B) aliased with the epilogue transpose buffer.
constexpr int kV2DedupSmallMaxCols = 3;

struct V2ExpertDedupWmmaStage {
    alignas(16) uint32_t x[2][kDedupCols][kV2WmmaActStride];
    alignas(16) uint32_t w[8][16][kV2WmmaWStride];  // warp-private 16x32 int8 tile (no cross-warp barrier)
    alignas(16) float step[2][kDedupCols];
    alignas(16) int qsum[2][kDedupCols];
};

union V2ExpertDedupSmem {
    V2ExpertDedupWmmaStage stage;
    V2WarpSxBlock sx_small[8][kV2DedupSmallMaxCols];
    alignas(16) float dots[kDedupCols][kV2SmemStride];
};

template<int FixedCode>
__device__ __forceinline__ void v2_expert_dot_flat_impl(
    uint8_t code, const uint32_t * __restrict__ w_base, int rows, int cols_dim, const A8Act & act,
    int x_tok, int row0, int b0, int b1, uint32_t lane, float & acc_lo, float & acc_hi) {
    const V2TileDecoder<FixedCode> dec(code, lane);
    const uint32_t tw = dec.tile_words();
    const uint32_t t = lane & 3u;
    const int nb = cols_dim >> 7;
    const int words = cols_dim >> 2;
    const uint32_t nt = uint32_t(rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * wp = w_base + (size_t(uint32_t(b0) << 3) * nt + row_tile) * tw;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q) + size_t(x_tok) * size_t(words) + t;

    for (int b = b0; b < b1; ++b) {
        int d_lo = 0, d_hi = 0;
        const size_t b_off = size_t(b << 5);
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            dec.decode_pair(wp, wp + k_tile_stride, lane, a0, a1, a2, a3);
            wp += 2u * k_tile_stride;
            const uint32_t * xr = x_base + b_off + size_t(s << 3);
            v2_dp4a_pair(a0, a1, a2, a3, __ldg(xr), __ldg(xr + 4u), d_lo, d_hi);
        }
        v2_reduce4_pair(d_lo, d_hi);
        if (t == 0u) dec.fold_pair(acc_lo, acc_hi, d_lo, d_hi, act, size_t(x_tok) * size_t(nb) + size_t(b));
    }
}

template<bool HasCentre>
__device__ __forceinline__ void v2_fold_wmma_dedup(
    float (&acc)[tqllm_hip::wmma::kAccRegs], const tqllm_hip::wmma::I32Acc & d,
    float step, float cshift, int qsum, bool tok_ok) {
    namespace wmma = tqllm_hip::wmma;
    const float ct = (HasCentre && tok_ok) ? __fmul_rn(cshift, float(qsum)) : 0.f;
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const float dot = HasCentre ? __fsub_rn(float(d[i]), ct) : float(d[i]);
        acc[i] = __fadd_rn(acc[i], __fmul_rn(dot, step));
    }
}

template<int FixedCode>
__device__ __forceinline__ void v2_load_pair_raw(
    const V2TileDecoder<FixedCode> & d, const uint32_t * t0, const uint32_t * t1, uint32_t lane,
    uint32_t & cw0, uint32_t & fw0, uint32_t & cw1, uint32_t & fw1) {
    d.dec.load_raw(t0, lane, cw0, fw0);
    d.dec.load_raw(t1, lane, cw1, fw1);
}

template<int FixedCode>
__device__ __forceinline__ void v2_decode_pair_loaded(
    const V2TileDecoder<FixedCode> & d, uint32_t cw0, uint32_t fw0, uint32_t cw1, uint32_t fw1,
    uint32_t & a0, uint32_t & a1, uint32_t & a2, uint32_t & a3) {
    if constexpr (FixedCode >= 0) {
        constexpr bool kXor = V2TileDecoder<FixedCode>::kXor;
        constexpr uint8_t kBias = V2TileDecoder<FixedCode>::kBias;
        d.dec.template decode_loaded<kXor, kBias>(cw0, fw0, a0, a1);
        d.dec.template decode_loaded<kXor, kBias>(cw1, fw1, a2, a3);
    } else {
        d.dec.decode_loaded(cw0, fw0, a0, a1);
        d.dec.decode_loaded(cw1, fw1, a2, a3);
    }
}

struct V2DedupAct {
    uint32_t xv = 0u;
    float step = 0.f;
    int qsum = 0;
};

__device__ __forceinline__ V2DedupAct v2_dedup_load_act_block(
    const A8Act & act, const uint32_t * x_warp_base, size_t meta_row, int b, uint32_t lane, bool has_centre) {
    V2DedupAct out;
    out.xv = __ldg(x_warp_base + size_t(b << 5));
    if (lane == 0u) {
        const size_t midx = meta_row + size_t(b);
        out.step = __ldg(act.amax + midx);
        if (has_centre) out.qsum = __ldg(act.sum + midx);
    }
    return out;
}

__device__ __forceinline__ void v2_dedup_store_act_block(
    V2ExpertDedupWmmaStage & st, int buf, uint32_t warp, uint32_t lane, bool has_centre, const V2DedupAct & a) {
    st.x[buf][warp][lane] = a.xv;
    if (lane == 0u) {
        st.step[buf][warp] = a.step;
        if (has_centre) st.qsum[buf][warp] = a.qsum;
    }
}

template<int FixedCode>
__device__ __forceinline__ void v2_expert_dot_dedup_small_impl(
    uint8_t code, const uint32_t * __restrict__ w_base, int rows, int cols_dim, const A8Act & act,
    const int * __restrict__ e, int cols, bool shared, int row0, int b0, int b1, uint32_t warp, uint32_t lane,
    V2ExpertDedupSmem & smem) {
    const uint32_t t = lane & 3u;
    const uint32_t r_lo = warp * 16u + (lane >> 2);
    const int idx_off = shared ? 2 : (2 + kDedupCols);
    if (cols == 1) {
        float acc_lo = 0.f, acc_hi = 0.f;
        v2_expert_dot_flat_impl<FixedCode>(code, w_base, rows, cols_dim, act, e[idx_off], row0, b0, b1, lane,
                                           acc_lo, acc_hi);
        if (t == 0u) {
            smem.dots[0][r_lo] = acc_lo;
            smem.dots[0][r_lo + 8u] = acc_hi;
        }
        return;
    }

    const V2TileDecoder<FixedCode> dec(code, lane);
    const uint32_t tw = dec.tile_words();
    const int nb = cols_dim >> 7;
    const int words = cols_dim >> 2;
    const uint32_t nt = uint32_t(rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * wp = w_base + (size_t(uint32_t(b0) << 3) * nt + row_tile) * tw;

    int tok[kV2DedupSmallMaxCols];
#pragma unroll
    for (int c = 0; c < kV2DedupSmallMaxCols; ++c) tok[c] = (c < cols) ? e[idx_off + c] : 0;
    const uint32_t sx_wr = V2WarpSxBlock::write_idx(lane);
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q) + lane;
    float acc_lo[kV2DedupSmallMaxCols] = {}, acc_hi[kV2DedupSmallMaxCols] = {};

    for (int b = b0; b < b1; ++b) {
        const size_t b_off = size_t(b << 5);
        uint32_t xv[kV2DedupSmallMaxCols];
#pragma unroll
        for (int c = 0; c < kV2DedupSmallMaxCols; ++c) {
            if (c >= cols) break;
            xv[c] = __ldg(x_base + size_t(tok[c]) * size_t(words) + b_off);
        }
#pragma unroll
        for (int c = 0; c < kV2DedupSmallMaxCols; ++c) {
            if (c >= cols) break;
            smem.sx_small[warp][c].w[sx_wr] = xv[c];
        }
        tqllm_hip::wmma::wave_lds_barrier();

        int d_lo[kV2DedupSmallMaxCols] = {}, d_hi[kV2DedupSmallMaxCols] = {};
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            dec.decode_pair(wp, wp + k_tile_stride, lane, a0, a1, a2, a3);
            wp += 2u * k_tile_stride;
            const uint32_t s_off = uint32_t(s << 3) + (t << 1);
#pragma unroll
            for (int c = 0; c < kV2DedupSmallMaxCols; ++c) {
                if (c >= cols) break;
                const uint2 u = smem.sx_small[warp][c].load_pair(s_off);
                v2_dp4a_pair(a0, a1, a2, a3, u.x, u.y, d_lo[c], d_hi[c]);
            }
        }
        tqllm_hip::wmma::wave_lds_barrier();

#pragma unroll
        for (int c = 0; c < kV2DedupSmallMaxCols; ++c) {
            if (c >= cols) break;
            v2_reduce4_pair(d_lo[c], d_hi[c]);
            if (t == 0u) dec.fold_pair(acc_lo[c], acc_hi[c], d_lo[c], d_hi[c], act, size_t(tok[c]) * size_t(nb) + size_t(b));
        }
    }

    __syncthreads();
    if (t == 0u) {
#pragma unroll
        for (int c = 0; c < kV2DedupSmallMaxCols; ++c) {
            if (c >= cols) break;
            smem.dots[c][r_lo] = acc_lo[c];
            smem.dots[c][r_lo + 8u] = acc_hi[c];
        }
    }
}

template<int FixedCode>
__device__ __forceinline__ void v2_expert_dot_dedup_wmma_impl(
    uint8_t code, const uint32_t * __restrict__ w_base, int rows, int cols_dim, const A8Act & act,
    int cols, int warp_tok, int row0, int b0, int b1, uint32_t warp, uint32_t lane,
    V2ExpertDedupSmem & smem) {
    namespace wmma = tqllm_hip::wmma;
    const V2TileDecoder<FixedCode> dec(code, lane);
    const uint32_t tw = dec.tile_words();
    const bool has_centre = dec.has_centre();
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int nb = cols_dim >> 7;
    const int words = cols_dim >> 2;
    const uint32_t nt = uint32_t(rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * wp = w_base + (size_t(uint32_t(b0) << 3) * nt + row_tile) * tw;

    const bool load_x = (int(warp) < cols);
    // Keep x_warp_base unconditionally derived from act.q (no nullptr ternary) so LLVM emits
    // global_load_b32 instead of flat_load_b32 (caller guarantees warp_tok == 0 when !load_x).
    const uint32_t * const x_warp_base =
        reinterpret_cast<const uint32_t *>(act.q) + size_t(warp_tok) * size_t(words) + lane;
    const size_t meta_row = size_t(warp_tok) * size_t(nb);

    const int w_r = wmma::out_b_idx(lane);
    const bool tok_ok = (w_r < cols);
    const int x_r = tok_ok ? w_r : 0;

    auto & st = smem.stage;
    float acc[wmma::kAccRegs] = {};

    // Prologue: stage Block-128 b0 activations into st[0].
    if (load_x) {
        const V2DedupAct a0 = v2_dedup_load_act_block(act, x_warp_base, meta_row, b0, lane, has_centre);
        v2_dedup_store_act_block(st, 0, warp, lane, has_centre, a0);
    }
    __syncthreads();

    for (int b = b0; b < b1; ++b) {
        const int buf = (b - b0) & 1;
        const bool has_next_b = (b + 1 < b1);
        uint32_t cw0, fw0, cw1, fw1;
        v2_load_pair_raw(dec, wp, wp + k_tile_stride, lane, cw0, fw0, cw1, fw1);
        wp += 2u * k_tile_stride;

        wmma::I32Acc d = wmma::zero_i32();
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            v2_decode_pair_loaded(dec, cw0, fw0, cw1, fw1, a0, a1, a2, a3);
            st.w[warp][g][t] = a0;
            st.w[warp][g + 8u][t] = a1;
            st.w[warp][g][4u + t] = a2;
            st.w[warp][g + 8u][4u + t] = a3;
            wmma::wave_lds_barrier();
            uint32_t ncw0 = 0u, nfw0 = 0u, ncw1 = 0u, nfw1 = 0u;
            if (s < 3) {
                // Issue next sub-step's weight loads into fresh locals so they overlap with ds_load + 2x WMMA.
                v2_load_pair_raw(dec, wp, wp + k_tile_stride, lane, ncw0, nfw0, ncw1, nfw1);
                wp += 2u * k_tile_stride;
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const wmma::I8Frag fa = wmma::load_i8_frag_seg4(&st.w[warp][w_r][half << 2], lane);
                const wmma::I8Frag fb = wmma::load_i8_frag_seg4(&st.x[buf][x_r][(s << 3) + (half << 2)], lane);
                d = wmma::mma_i8(fa, fb, d);
            }
            cw0 = ncw0; fw0 = nfw0; cw1 = ncw1; fw1 = nfw1;
            if (s < 3) wmma::wave_lds_barrier();
        }

        // Issue next Block-128's activation loads before the FP32 fold so they overlap with it.
        V2DedupAct next_act;
        if (has_next_b && load_x) {
            next_act = v2_dedup_load_act_block(act, x_warp_base, meta_row, b + 1, lane, has_centre);
        }

        // Unconditional fold across all 32 lanes (step == 0 for w_r >= cols) keeps WMMA
        // outputs live under the full EXEC mask, preventing partial-EXEC sinking on gfx12.
        const float step = tok_ok ? st.step[buf][w_r] : 0.f;
        if constexpr (FixedCode >= 0) {
            constexpr bool kHC = V2TileDecoder<FixedCode>::kHasCentre;
            const int qsum = (kHC && tok_ok) ? st.qsum[buf][w_r] : 0;
            v2_fold_wmma_dedup<kHC>(acc, d, step, V2TileDecoder<FixedCode>::kCentreShift, qsum, tok_ok);
        } else if (has_centre) {
            const int qsum = tok_ok ? st.qsum[buf][w_r] : 0;
            v2_fold_wmma_dedup<true>(acc, d, step, dec.cshift, qsum, tok_ok);
        } else {
            v2_fold_wmma_dedup<false>(acc, d, step, 0.f, 0, tok_ok);
        }

        if (has_next_b) {
            if (load_x) v2_dedup_store_act_block(st, buf ^ 1, warp, lane, has_centre, next_act);
            __syncthreads();
        }
    }

    __syncthreads();
    if (tok_ok) {
        const int warp_r0 = int(warp) * 16;
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            smem.dots[w_r][warp_r0 + wmma::out_a_idx(lane, i)] = acc[i];
        }
    }
}

template<class Fn>
__device__ __forceinline__ void v2_dispatch_expert_code(uint8_t code, Fn && run) {
    if (v2_dispatch_hot_code(code, run)) return;
    // Also specialize low-bit routed-expert codes outside the K-loop without duplicating
    // grouped-prefill kernels.
    switch (code) {
        case kFitqCodeFq1p75: run.template operator()<kFitqCodeFq1p75>(); return;
        case kFitqCodeFq1p5:  run.template operator()<kFitqCodeFq1p5>();  return;
        case kFitqCodeFq1p25: run.template operator()<kFitqCodeFq1p25>(); return;
        case kFitqCodeFq1:    run.template operator()<kFitqCodeFq1>();    return;
        case kFitqCodeFq0p75: run.template operator()<kFitqCodeFq0p75>(); return;
        default:              run.template operator()<-1>();              return;
    }
}

__device__ __forceinline__ void v2_store_expert_decode_vec4(
    const FitqSlot & h, const void * sc_ptr, int rows, const A8ExpertRoutes & routes,
    float * __restrict__ accum_buf, A8ExpertOutput out0, A8ExpertOutput out1,
    int proj, int out_a, int r0, uint32_t lane, float4 a4, bool fused, bool bf16) {
    if (fused) {
        void * out_values = proj ? out1.values : out0.values;
        const bool has_rot_out = h.rot_out_log2 != 0u;
        const float gain = has_rot_out ? kV2Gain128 : 1.f;
        const float4 sc = *reinterpret_cast<const float4 *>(static_cast<const float *>(sc_ptr) + r0);
        float v[4];
        v2_finish_block128(h, a4, sc, has_rot_out, gain, r0, int(lane), v);
        v2_store_vec4(out_values, size_t(out_a) * size_t(rows) + size_t(r0), v, bf16);
    } else {
        const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
        *reinterpret_cast<float4 *>(
            accum_buf + (size_t(blockIdx.z) * total_a + size_t(out_a)) * size_t(rows) + size_t(r0)) = a4;
    }
}

__global__ void __launch_bounds__(256) fitq2_expert_decode_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    float * __restrict__ accum_buf, A8ExpertOutput out0, A8ExpertOutput out1,
    int split_shift, bool bf16, bool shared, int y0) {
    const int assign = y0 + int(blockIdx.y);
    const int slot = routes.slots[assign];
    if (slot < 0) return;

    const bool fused = (accum_buf == nullptr);
    const int proj = fused ? int(blockIdx.z) : (int(blockIdx.z) >> split_shift);
    const int split = fused ? 0 : (int(blockIdx.z) & ((1 << split_shift) - 1));
    const FitqSlot * hp = nullptr;
    const auto m = v2_slot_matrix<true>(b0_mat, b1_mat, proj, slot, rows, hp);
    const auto * w_base = static_cast<const uint32_t *>(m.p);
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int row0 = int(blockIdx.x) * kV2RowTile + int(warp) * 16;
    const int nb = m.cols >> 7;
    const int blk0 = fused ? 0 : int((uint32_t(nb) * uint32_t(split)) >> split_shift);
    const int blk1 = fused ? nb : int((uint32_t(nb) * uint32_t(split + 1)) >> split_shift);
    const int x_tok = shared ? (assign / routes.topk) : assign;

    float acc_lo = 0.f, acc_hi = 0.f;
    if (blk0 < blk1) {
        v2_dispatch_expert_code(hp->code, [&]<int FixedCode>() {
            v2_expert_dot_flat_impl<FixedCode>(hp->code, w_base, rows, m.cols, act, x_tok, row0, blk0, blk1, lane,
                                               acc_lo, acc_hi);
        });
    }

    alignas(16) __shared__ float smem[kV2RowTile];
    if ((lane & 3u) == 0u) {
        const uint32_t r_lo = warp * 16u + (lane >> 2);
        smem[r_lo] = acc_lo;
        smem[r_lo + 8u] = acc_hi;
    }
    __syncthreads();

    if (warp == 0u) {
        const int r0 = int(blockIdx.x) * kV2RowTile + (int(lane) << 2);
        const float4 a4 = *reinterpret_cast<const float4 *>(&smem[lane << 2]);
        v2_store_expert_decode_vec4(*hp, m.aux, rows, routes, accum_buf, out0, out1, proj, assign, r0, lane, a4, fused, bf16);
    }
}

__global__ void __launch_bounds__(256) fitq2_expert_dedup_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    float * __restrict__ accum_buf, A8ExpertOutput out0, A8ExpertOutput out1,
    int split_shift, bool bf16, bool shared, int y0) {
    const int * e = routes.dedup + size_t(y0 + int(blockIdx.y)) * kDedupStride;
    const int slot = e[0];
    if (slot < 0) return;
    const int cols = min(e[1], kDedupCols);
    if (cols <= 0) return;

    const bool fused = (accum_buf == nullptr);
    const int proj = fused ? int(blockIdx.z) : (int(blockIdx.z) >> split_shift);
    const int split = fused ? 0 : (int(blockIdx.z) & ((1 << split_shift) - 1));
    const FitqSlot * hp = nullptr;
    const auto m = v2_slot_matrix<true>(b0_mat, b1_mat, proj, slot, rows, hp);
    const auto * w_base = static_cast<const uint32_t *>(m.p);
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int block_row0 = int(blockIdx.x) * kV2RowTile;
    const int row0 = block_row0 + int(warp) * 16;
    const int nb = m.cols >> 7;
    const int blk0 = fused ? 0 : int((uint32_t(nb) * uint32_t(split)) >> split_shift);
    const int blk1 = fused ? nb : int((uint32_t(nb) * uint32_t(split + 1)) >> split_shift);
    __shared__ V2ExpertDedupSmem smem;
    if (blk0 < blk1) {
        if (cols <= kV2DedupSmallMaxCols) {
            v2_dispatch_expert_code(hp->code, [&]<int FixedCode>() {
                v2_expert_dot_dedup_small_impl<FixedCode>(hp->code, w_base, rows, m.cols, act, e, cols, shared, row0,
                                                          blk0, blk1, warp, lane, smem);
            });
        } else {
            const int warp_tok = (int(warp) < cols) ? e[(shared ? 2 : (2 + kDedupCols)) + int(warp)] : 0;
            v2_dispatch_expert_code(hp->code, [&]<int FixedCode>() {
                v2_expert_dot_dedup_wmma_impl<FixedCode>(hp->code, w_base, rows, m.cols, act, cols, warp_tok, row0,
                                                         blk0, blk1, warp, lane, smem);
            });
        }
    } else if (int(warp) < cols) {
        *reinterpret_cast<float4 *>(&smem.dots[warp][lane << 2]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();

    if (int(warp) >= cols) return;
    const int out_a = e[2 + kDedupCols + int(warp)];
    const int r0 = block_row0 + (int(lane) << 2);
    const float4 a4 = *reinterpret_cast<const float4 *>(&smem.dots[warp][lane << 2]);
    v2_store_expert_decode_vec4(*hp, m.aux, rows, routes, accum_buf, out0, out1, proj, out_a, r0, lane, a4, fused, bf16);
}

__global__ void __launch_bounds__(128) fitq2_expert_epilogue_decode_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes,
    const float * __restrict__ accum_buf, A8ExpertOutput out0, A8ExpertOutput out1,
    int splits, bool bf16, int a0) {
    const int assign = a0 + int(blockIdx.x);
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
        const float4 a4 = *reinterpret_cast<const float4 *>(accum_buf + base_acc + size_t(z) * stride_split + size_t(r0));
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

// ---- Grouped prefill path (compact 64-column WMMA INT8 tiles) ----
template<int FixedCode>
__global__ void __launch_bounds__(256) fitq2_expert_prefill_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes,
    const int4 * __restrict__ tiles, const V2GroupedCounts * __restrict__ counts_dev,
    A8Act act0, A8Act act1, A8ExpertOutput out0, A8ExpertOutput out1, bool bf16, bool shared) {
    static_assert(FixedCode == -1 || (FixedCode > 0 && FixedCode < 32));
    constexpr int kWantTag = (FixedCode >= 0) ? FixedCode : 0;
    constexpr uint32_t kWantBit = 1u << uint32_t(kWantTag);
    if ((counts_dev->present_mask & kWantBit) == 0u) return;
    const int tile_idx = int(blockIdx.x);
    if (tile_idx >= counts_dev->narrow_total) return;
    const int4 tile = tiles[tile_idx];
    if (tile.w != kWantTag) return;
    const int slot = tile.x, first = tile.y, act_base = tile.z;
    const int count = min(kV2ExpertTile, min(routes.counts[slot], routes.list_stride) - first);
    if (count <= 0) return;

    const int proj = int(blockIdx.z);
    const FitqSlot * hp = nullptr;
    const auto m = v2_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
    const A8Act act = proj ? act1 : act0;

    __shared__ int assignments[kV2ExpertTile], inputs[kV2ExpertTile];
    __shared__ V2PrefillSmem smem;
    if (int(threadIdx.x) < kV2ExpertTile) {
        const int c = int(threadIdx.x);
        int a = 0, x = 0;
        if (c < count) {
            a = routes.assignments[size_t(slot) * size_t(routes.list_stride) + size_t(first + c)];
            x = shared ? (routes.shared_row_map ? routes.shared_row_map[a] : (a / routes.topk))
                       : (act_base + c);
        }
        assignments[c] = a;
        inputs[c] = x;
    }
    __syncthreads();

    const int row0 = int(blockIdx.y) * kV2RowTile;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const int rb = row0 + int(warp) * 16;
    const V2ArrayRowMap map_in{inputs};

    float acc[kV2PrefillColGroups][tqllm_hip::wmma::kAccRegs] = {};
    v2_prefill_loop<FixedCode>(hp->code, m, act, map_in, count, rb, warp, lane, smem, acc);

    void * out_values = proj ? out1.values : out0.values;
    v2_prefill_epilogue(
        *hp, static_cast<const float *>(m.aux), row0, count, warp, lane, acc, smem,
        V2ArrayRowMap{assignments},
        [&](int assign, int r0, const float (&v)[4]) {
            v2_store_vec4(out_values, size_t(assign) * size_t(rows) + size_t(r0), v, bf16);
        });
}

constexpr uint32_t v2_hot_code_mask() {
    uint32_t m = 0u;
    for (uint8_t c : kV2HotCodes) {
        if (c == 0u || c >= 32u || !fitq_is_v2_packed_code(c) || (m & (1u << uint32_t(c))) != 0u) return 0u;
        m |= (1u << uint32_t(c));
    }
    return m;
}
constexpr uint32_t kV2HotCodeMask = v2_hot_code_mask();
static_assert(kV2HotCodeMask != 0u, "FITQ2 experts: kV2HotCodes must be non-empty distinct v2 packed codes in [1, 31]");

// Returns a bitmask of candidate specialized codes from kV2HotCodes present in active slots (or all slots when
// host_counts is null). Never trusted for correctness: fitq2_build_tiles_k validates each device slot header and
// routes any unmatched or paired-mismatched code to tag 0 / FixedCode = -1.
uint32_t v2_pick_grouped_hot_mask(const Mat & b0, const Mat & b1, int rows, const A8ExpertRoutes & routes) {
    auto match_uniform = [&](const Mat & m) -> uint8_t {
        if (m.meta || m.slot_layouts) return 0u;
        for (uint8_t c : kV2HotCodes) {
            const size_t b_no = fitq2_layout_slot_bytes(rows, m.cols, fitq2_pack_layout(c, false));
            const size_t b_ro = fitq2_layout_slot_bytes(rows, m.cols, fitq2_pack_layout(c, true));
            if ((b_no && size_t(m.layout) == b_no) || (b_ro && size_t(m.layout) == b_ro)) return c;
        }
        return 0u;
    };
    const uint8_t u0 = match_uniform(b0);
    const uint8_t u1 = b1.p ? match_uniform(b1) : u0;
    if (!b0.slot_layouts && (!b1.p || !b1.slot_layouts)) {
        return (u0 != 0u && u0 == u1) ? (1u << uint32_t(u0)) : 0u;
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
    uint32_t mask = 0u;
    for (int sl = 0; sl < lim; ++sl) {
        if (routes.host_counts && routes.host_counts[sl] <= 0) continue;
        const uint8_t c0 = b0.slot_layouts ? fitq2_layout_code(b0.slot_layouts[sl]) : u0;
        const uint8_t c1 = b1.p ? (b1.slot_layouts ? fitq2_layout_code(b1.slot_layouts[sl]) : u1) : c0;
        if (c0 != c1) continue;
        if (c0 < 32u) mask |= (1u << uint32_t(c0)) & kV2HotCodeMask;
        if (mask == kV2HotCodeMask) break;
    }
    return mask;
}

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
    const unsigned gx = unsigned((uint64_t(b0.cols >> 7) + 3u) / 4u);
    for (int y0 = 0; y0 < total_y; ) {
        const int ny = std::min(kMaxGridY, total_y - y0);
        const dim3 grid{gx, unsigned(ny), unsigned(projections)};
        v2_check_grid(grid, 128u, "fitq2_expert_act");
        fitq2_expert_act_k<T, PreAct><<<grid, 128, 0, s>>>(
            b0, b1, rows, input, routes, active_assigns, active_count, per_assignment, act0, act1, y0, clamp_scale);
        tqllm_hip::check_launch("fitq2_expert_act");
        y0 += ny;
    }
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
        const auto bounds = v2_grouped_bounds(routes);
        const size_t need_extra = bounds.extra_bytes();
        if (need_extra == 0) return;
        Scratch extra_ws(extra_workspace, need_extra, s);
        auto * ex = extra_ws.as<char>();
        auto * counts_dev = reinterpret_cast<V2GroupedCounts *>(ex);
        auto * tiles_narrow = reinterpret_cast<int4 *>(ex + sizeof(V2GroupedCounts));
        auto * active_dev = !shared.q
            ? reinterpret_cast<int2 *>(ex + v2_grouped_assign_offset(bounds.narrow_tiles))
            : nullptr;
        const hipError_t me = hipMemsetAsync(counts_dev, 0, sizeof(V2GroupedCounts), s);
        if (me != hipSuccess) {
            (void) hipGetLastError();
            throw std::runtime_error(std::string("FITQ2 experts: hipMemsetAsync: ") + hipGetErrorString(me));
        }
        const uint32_t hot_mask = v2_pick_grouped_hot_mask(b0, b1, rows, routes);
        const dim3 build_grid{unsigned((uint64_t(routes.slot_count) + 3u) / 4u), 1u, 1u};
        v2_check_grid(build_grid, 128u, "fitq2_build_tiles");
        fitq2_build_tiles_k<<<build_grid, 128, 0, s>>>(
            b0, b1, rows, hot_mask, routes, tiles_narrow, counts_dev, active_dev, bounds.narrow_tiles, bounds.active);
        tqllm_hip::check_launch("fitq2_build_tiles");

        const size_t act_bytes = shared.q ? 0 : fitq2_act_buf_bytes(cols, bounds.active);
        Scratch act_ws(workspace, projections * act_bytes, s);
        if (!shared.q) {
            a0 = make_v2_act_view(act_ws.as<char>(), cols, bounds.active);
            if (b1.p) a1 = make_v2_act_view(act_ws.as<char>() + act_bytes, cols, bounds.active);
            dispatch_v2_expert_act(b0, b1, rows, input, act_kind, routes, active_dev, &counts_dev->active,
                                   per_assignment, a0, a1, bounds.active, projections, s, clamp_scale);
        }
        const dim3 grid{unsigned(bounds.narrow_tiles), unsigned(rows / kV2RowTile), unsigned(projections)};
        v2_check_grid(grid, 256u, "fitq2_expert_prefill");
        auto run_code = [&]<int FixedCode>() {
            fitq2_expert_prefill_k<FixedCode><<<grid, 256, 0, s>>>(
                b0, b1, rows, routes, tiles_narrow, counts_dev,
                a0, a1, o0, o1, bf16, shared.q != nullptr);
            tqllm_hip::check_launch("fitq2_expert_prefill");
        };
        for (uint8_t c : kV2HotCodes) {
            if ((hot_mask & (1u << uint32_t(c))) == 0u) continue;
            if (!v2_dispatch_hot_code(c, run_code)) {
                throw std::logic_error("FITQ2 experts: unsupported grouped hot code");
            }
        }
        // Always enqueue generic fallback: host hot_mask is an untrusted hint, and unused launches exit immediately
        // when present_mask bit 0 is clear.
        run_code.template operator()<-1>();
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
    if (splits != 1 && splits != 2 && splits != 4)
        throw std::logic_error("FITQ2 experts: decode splits must be a power of two in {1, 2, 4}");
    const bool fused = (splits == 1);
    const int split_shift = (splits == 4) ? 2 : (splits == 2 ? 1 : 0);
    size_t acc_bytes = 0;
    if (!fused) {
        auto checked_mul = [](size_t lhs, size_t rhs) -> size_t {
            if (lhs != 0u && rhs > std::numeric_limits<size_t>::max() / lhs)
                throw std::invalid_argument("FITQ2 experts: workspace byte count overflows size_t");
            return lhs * rhs;
        };
        acc_bytes = checked_mul(checked_mul(checked_mul(size_t(projections), size_t(splits)),
                                            checked_mul(size_t(a), size_t(rows))),
                                sizeof(float));
    }
    Scratch extra_ws(extra_workspace, acc_bytes, s);
    float * const accum_buf = fused ? nullptr : extra_ws.as<float>();
    const A8ExpertOutput ko0 = fused ? o0 : A8ExpertOutput{};
    const A8ExpertOutput ko1 = fused ? o1 : A8ExpertOutput{};
    const bool dedup = routes.dedup && routes.dedup_groups > 0;
    const int total_y = dedup ? routes.dedup_groups : a;
    const int row_blocks = rows / kV2RowTile;
    const unsigned gz = unsigned(projections * splits);
    const char * const tag = dedup ? (fused ? "fitq2_expert_dedup_fused" : "fitq2_expert_dot_dedup")
                                   : (fused ? "fitq2_expert_decode_fused" : "fitq2_expert_dot_decode");
    for (int y0 = 0; y0 < total_y; ) {
        const int ny = std::min(kMaxGridY, total_y - y0);
        const dim3 grid{unsigned(row_blocks), unsigned(ny), gz};
        v2_check_grid(grid, 256u, tag);
        if (dedup) {
            fitq2_expert_dedup_k<<<grid, 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, accum_buf, ko0, ko1, split_shift, fused && bf16, shared.q != nullptr, y0);
        } else {
            fitq2_expert_decode_k<<<grid, 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, accum_buf, ko0, ko1, split_shift, fused && bf16, shared.q != nullptr, y0);
        }
        tqllm_hip::check_launch(tag);
        y0 += ny;
    }

    if (!fused) {
        const unsigned ep_gy = unsigned((uint64_t(rows) + 511u) / 512u);
        for (int a0 = 0; a0 < a; ) {
            const int na = std::min(kMaxGridY, a - a0);
            const dim3 ep_grid{unsigned(na), ep_gy, unsigned(projections)};
            v2_check_grid(ep_grid, 128u, "fitq2_expert_epilogue_decode");
            fitq2_expert_epilogue_decode_k<<<ep_grid, 128, 0, s>>>(
                b0, b1, rows, routes, accum_buf, o0, o1, splits, bf16, a0);
            tqllm_hip::check_launch("fitq2_expert_epilogue_decode");
            a0 += na;
        }
    }
    extra_ws.release();
    act_ws.release();
}

}  // namespace

size_t v2_expert_extra_bytes(int rows, int cols, const A8ExpertRoutes & routes, bool paired) {
    if (rows <= 0 || (rows & 127) != 0 || cols <= 0 || routes.tokens <= 0 || routes.topk <= 0) return 0;
    if (routes.counts) {
        if (routes.slot_count <= 0 || routes.list_stride <= 0) return 0;
        return v2_grouped_bounds(routes).extra_bytes();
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

}  // namespace tqllm::fitq
