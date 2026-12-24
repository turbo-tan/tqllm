#include "common.cuh"
#include "device_caps.hpp"
#include "fitq2_act.cuh"
#include "fitq2_kernels.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <stdexcept>

namespace tqllm::fitq {
namespace {

constexpr int kV2ExpertTile = 32;
constexpr int kV2RowTile = 128;
// Padded by 4 floats (16 bytes) to eliminate 4-way smem bank conflicts while preserving float4 alignment.
constexpr int kV2SmemStride = kV2RowTile + 4;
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

__device__ __forceinline__ void v2_check_slot(const FitqSlot & h, int rows, int cols, uint32_t slot_bytes) {
    if (threadIdx.x == 0) {
        const bool code_ok = (h.code == 3u || h.code == 5u || h.code == kFitqCodeFq6);
        const bool rot_ok = (h.rot_in_log2 == 7u) && (h.rot_out_log2 == 0u || h.rot_out_log2 == 7u);
        const uint8_t want_flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (h.rot_out_log2 ? kFitqFlagOutSign : 0u));
        const uint32_t want_out_signs = h.rot_out_log2 ? uint32_t(rows >> 3) : 0u;
        const uint64_t want_stream =
            code_ok ? (uint64_t(rows >> 4) * uint64_t(cols >> 4) * uint64_t(fitq_tile_bytes(h.code))) : 0ull;
        const uint64_t end_off = fitq_stream_offset(h, false) + want_stream;
        if (slot_bytes == 0u || (slot_bytes & 63u) != 0u || h.magic != 0x51544946u || !code_ok || !rot_ok ||
            h.flags != want_flags || h.rows != uint32_t(rows) || h.cols != uint32_t(cols) ||
            h.slot_bytes != slot_bytes || h.sign_bytes != uint32_t(cols >> 3) ||
            uint64_t(h.row_scale_bytes) != uint64_t(rows) * 4ull || h.out_sign_bytes != want_out_signs ||
            uint64_t(h.stream_bytes) != want_stream || end_off > uint64_t(slot_bytes) ||
            !isfinite(h.unit) || h.unit <= 0.f || h.centre != fitq_code_centre(h.code)) {
            __trap();
        }
    }
    // Reconverge warp 0 so subsequent warp shuffles stay inline without divergent-call overhead or spills.
    __syncwarp();
}

__device__ __forceinline__ Mat v2_checked_slot_matrix(
    const Mat & b0, const Mat & b1, int proj, int slot, int rows, const FitqSlot *& h_out) {
    const V2BankRef bank = pick_v2_bank(b0, b1, proj);
    const auto & h = v2_slot_header(bank, slot);
    v2_check_slot(h, rows, bank.cols, bank.layout);
    h_out = &h;
    Mat m;
    m.p = reinterpret_cast<const char *>(&h) + fitq_stream_offset(h, false);
    m.rows = rows;
    m.cols = bank.cols;
    m.aux = in_signs(h) + h.sign_bytes;
    return m;
}

int v2_decode_splits(int rows, int cols, int assignments, int projections) {
    return (cols >= 1024 && int64_t(assignments) * ((rows + 31) / 32) * projections <= 512) ? 2 : 1;
}

int v2_max_grouped_active(const A8ExpertRoutes & routes) {
    const int64_t by_route = int64_t(routes.tokens) * routes.topk;
    const int64_t by_table = int64_t(routes.slot_count) * routes.list_stride;
    return int(std::max<int64_t>(0, std::min(by_route, by_table)));
}

int v2_max_grouped_tiles(const A8ExpertRoutes & routes) {
    return (v2_max_grouped_active(routes) + kV2ExpertTile - 1) / kV2ExpertTile + routes.slot_count;
}

constexpr size_t v2_grouped_assign_offset(int mt) { return 16u + size_t(mt) * sizeof(int4); }

__global__ void fitq2_build_tiles_k(A8ExpertRoutes routes, int4 * tiles, int * tile_count,
                                    int2 * active_assigns, int * active_count) {
    const int slot = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (slot >= routes.slot_count) return;
    const int n = min(routes.counts[slot], routes.list_stride);
    if (n <= 0) return;
    const int nt = (n + kV2ExpertTile - 1) / kV2ExpertTile;
    const int base_tile = atomicAdd(tile_count, nt);
    int base_a = 0;
    if (active_assigns) {
        base_a = atomicAdd(active_count, n);
        const int * src = routes.assignments + size_t(slot) * size_t(routes.list_stride);
        for (int i = 0; i < n; ++i) active_assigns[base_a + i] = make_int2(src[i], slot);
    }
    for (int i = 0; i < nt; ++i) tiles[base_tile + i] = make_int4(slot, i * kV2ExpertTile, base_a + i * kV2ExpertTile, 0);
}

// Block-128 activation for routed experts: 4 warps/CTA = 512 cols/CTA, zero shared memory.
template<class T>
__global__ void __launch_bounds__(128) fitq2_expert_act_k(
    Mat b0, Mat b1, int rows, const T * __restrict__ input, A8ExpertRoutes routes,
    const int2 * __restrict__ active_assigns, const int * __restrict__ active_count,
    bool per_assignment, A8Act act0, A8Act act1, int y0) {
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
    v2_activate_block128(input + size_t(row) * size_t(bank.cols), b, nb, in_signs(h),
                         blockIdx.z ? act1 : act0, idx, int(threadIdx.x) & 31);
}

// ---- Flat decode path (routes.counts == nullptr, !routes.dedup) ----
template<int Code>
__device__ __forceinline__ void v2_decode_dot_warp(
    const Mat & m, const A8Act & act, int x_idx, int row0, int b0, int b1,
    uint32_t kp, uint32_t lane, float & acc_lo, float & acc_hi) {
    constexpr uint32_t tw = uint32_t(fitq_tile_words(Code));
    const uint32_t t = lane & 3u;
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const size_t k_tile_stride = size_t(nt) * tw;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const uint32_t * x_row = reinterpret_cast<const uint32_t *>(act.q) + size_t(x_idx) * size_t(words) + t;
    const WarpTileDecoder<Code> dec(lane);

    #pragma unroll 1
    for (int b = b0 + int(kp); b < b1; b += 4) {
        int d_lo = 0, d_hi = 0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k = (b << 2) + s;
            const uint32_t kt0 = uint32_t(k) << 1;
            const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
            uint32_t a0, a1, a2, a3;
            dec.decode_tile(tile0, lane, a0, a1);
            dec.decode_tile(tile0 + k_tile_stride, lane, a2, a3);
            const uint32_t x0 = __ldg(x_row + (k << 3));
            const uint32_t x1 = __ldg(x_row + (k << 3) + 4);
            d_lo = __dp4a(int(a0), int(x0), d_lo);
            d_lo = __dp4a(int(a2), int(x1), d_lo);
            d_hi = __dp4a(int(a1), int(x0), d_hi);
            d_hi = __dp4a(int(a3), int(x1), d_hi);
        }
        d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1);
        d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
        d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1);
        d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
        v2_fold_block128_pair<Code>(acc_lo, acc_hi, d_lo, d_hi, act, x_idx, nb, b);
    }
}

__global__ void __launch_bounds__(256) fitq2_expert_dot_decode_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    float * __restrict__ accum_buf, int splits, bool shared, int y0) {
    const int assign = y0 + int(blockIdx.y);
    const int slot = routes.slots[assign];
    if (slot < 0) return;

    const int proj = int(blockIdx.z) / splits;
    const int split = int(blockIdx.z) % splits;
    const FitqSlot * hp = nullptr;
    const auto m = v2_checked_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.x) * 32 + int(rt) * 16;
    const int nb = m.cols >> 7;
    const int blk0 = int(int64_t(nb) * split / splits);
    const int blk1 = int(int64_t(nb) * (split + 1) / splits);
    const int x_idx = shared ? (assign / routes.topk) : assign;

    float acc_lo = 0.f, acc_hi = 0.f;
    switch (hp->code) {
        case 3: v2_decode_dot_warp<3>(m, act, x_idx, row0, blk0, blk1, kp, lane, acc_lo, acc_hi); break;
        case 5: v2_decode_dot_warp<5>(m, act, x_idx, row0, blk0, blk1, kp, lane, acc_lo, acc_hi); break;
        case kFitqCodeFq6: v2_decode_dot_warp<kFitqCodeFq6>(m, act, x_idx, row0, blk0, blk1, kp, lane, acc_lo, acc_hi); break;
        default: asm("trap;"); return;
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
        const size_t stride_proj = size_t(splits) * total_a * size_t(m.rows);
        const size_t stride_split = total_a * size_t(m.rows);
        accum_buf[size_t(proj) * stride_proj + size_t(split) * stride_split + size_t(assign) * size_t(m.rows) + row0 + int(lane)] = sum;
    }
}

// ---- Deduplicated decode / verify path (up to 8 tokens sharing one expert slot) ----
template<int Code, int BStep>
__device__ __forceinline__ void v2_dedup_mma_warp(
    const Mat & m, const A8Act & act, const int * __restrict__ e, int cols, bool shared,
    int row0, int b0, int b1, uint32_t kp, uint32_t lane, float (&acc)[4]) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t row_tile = uint32_t(row0) >> 4;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);

    const int idx_off = shared ? 2 : (2 + kDedupCols);
    const int x_tok[1] = {int(g) < cols ? e[idx_off + int(g)] : -1};
    const int col_e = int(2u * t);
    const bool col_e_ok = col_e < cols;
    const int in_e = col_e_ok ? e[idx_off + col_e] : 0;
    const int col_o = col_e + 1;
    const bool col_o_ok = col_o < cols;
    const int in_o = col_o_ok ? e[idx_off + col_o] : 0;

    const WarpTileDecoder<Code> dec(lane);
    #pragma unroll 1
    for (int b = b0 + int(kp); b < b1; b += BStep) {
        int dot[1][4] = {{0, 0, 0, 0}};
        v2_mma_block128<Code, 1>(dec, w_base, nt, row_tile, b, lane, x_base, words, x_tok, 8, dot);
        v2_fold_block128<Code>(acc, dot[0], act, nb, b, in_e, col_e_ok, in_o, col_o_ok);
    }
}

template<int BStep>
__device__ __forceinline__ bool dispatch_v2_dedup_mma(
    uint32_t code, const Mat & m, const A8Act & act, const int * __restrict__ e, int cols, bool shared,
    int row0, int b0, int b1, uint32_t kp, uint32_t lane, float (&acc)[4]) {
    switch (code) {
        case 3: v2_dedup_mma_warp<3, BStep>(m, act, e, cols, shared, row0, b0, b1, kp, lane, acc); return true;
        case 5: v2_dedup_mma_warp<5, BStep>(m, act, e, cols, shared, row0, b0, b1, kp, lane, acc); return true;
        case kFitqCodeFq6: v2_dedup_mma_warp<kFitqCodeFq6, BStep>(m, act, e, cols, shared, row0, b0, b1, kp, lane, acc); return true;
        default: asm("trap;"); return false;
    }
}

__global__ void __launch_bounds__(256) fitq2_expert_dot_dedup_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    float * __restrict__ accum_buf, int splits, bool shared, int y0) {
    const int * e = routes.dedup + size_t(y0 + int(blockIdx.y)) * kDedupStride;
    const int slot = e[0];
    if (slot < 0) return;
    const int cols = e[1];

    const int proj = int(blockIdx.z) / splits;
    const int split = int(blockIdx.z) % splits;
    const FitqSlot * hp = nullptr;
    const auto m = v2_checked_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
    const A8Act act = proj ? act1 : act0;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.x) * 32 + int(rt) * 16;
    const int nb = m.cols >> 7;
    const int blk0 = int(int64_t(nb) * split / splits);
    const int blk1 = int(int64_t(nb) * (split + 1) / splits);

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (!dispatch_v2_dedup_mma<4>(hp->code, m, act, e, cols, shared, row0, blk0, blk1, kp, lane, acc)) return;

    __shared__ float red[2][4][32][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) red[rt][kp][lane][i] = acc[i];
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
__global__ void __launch_bounds__(256) fitq2_expert_dedup_fused_k(
    Mat b0_mat, Mat b1_mat, int rows, A8ExpertRoutes routes, A8Act act0, A8Act act1,
    A8ExpertOutput out0, A8ExpertOutput out1, bool bf16, bool shared, int y0) {
    const int * e = routes.dedup + size_t(y0 + int(blockIdx.y)) * kDedupStride;
    const int slot = e[0];
    if (slot < 0) return;
    const int cols = e[1];

    const int proj = int(blockIdx.z);
    const FitqSlot * hp = nullptr;
    const auto m = v2_checked_slot_matrix(b0_mat, b1_mat, proj, slot, rows, hp);
    const A8Act act = proj ? act1 : act0;
    void * out_values = proj ? out1.values : out0.values;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int block_row0 = int(blockIdx.x) * kV2RowTile;
    const int row0 = block_row0 + int(warp) * 16;
    const int nb = m.cols >> 7;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (!dispatch_v2_dedup_mma<1>(hp->code, m, act, e, cols, shared, row0, 0, nb, 0u, lane, acc)) return;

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
    const int out_a = e[2 + kDedupCols + int(warp)];
    const bool has_rot_out = hp->rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = block_row0 + (int(lane) << 2);
    const float4 a4 = *reinterpret_cast<const float4 *>(&smem[warp][lane << 2]);
    const float4 sc = *reinterpret_cast<const float4 *>(static_cast<const float *>(m.aux) + r0);
    float v[4];
    v2_finish_block128(*hp, a4, sc, has_rot_out, gain, r0, int(lane), v);
    v2_store_vec4(out_values, size_t(out_a) * size_t(m.rows) + size_t(r0), v, bf16);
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

// ---- Grouped prefill path (routes.counts != nullptr, compact 32-column tiles) ----
// 256 threads (8 warps) = 128 output rows, single-pass padded 16.5 KB float smem transpose + warp FWHT-128.
template<int Code>
__device__ __forceinline__ void v2_grouped_mma_warp(
    const Mat & m, const A8Act & act, const int * __restrict__ inputs, int count,
    int rb, uint32_t lane, float (&acc)[kV2ExpertTile / 8][4]) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t row_tile = uint32_t(rb) >> 4;
    const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);

    int x_tok[kV2ExpertTile / 8];
    #pragma unroll
    for (int j = 0; j < kV2ExpertTile / 8; ++j) {
        const int c = j * 8 + int(g);
        x_tok[j] = c < count ? inputs[c] : -1;
    }

    const WarpTileDecoder<Code> dec(lane);
    for (int b = 0; b < nb; ++b) {
        int dot[kV2ExpertTile / 8][4] = {};
        v2_mma_block128<Code, kV2ExpertTile / 8>(dec, w_base, nt, row_tile, b, lane, x_base, words, x_tok, count, dot);
        #pragma unroll
        for (int j = 0; j < kV2ExpertTile / 8; ++j) {
            if (j == 0 || (j << 3) < count) {
                const int ce = j * 8 + int(2u * t);
                const int co = ce + 1;
                if (ce < count) v2_fold_block128_pair<Code>(acc[j][0], acc[j][2], dot[j][0], dot[j][2], act, inputs[ce], nb, b);
                if (co < count) v2_fold_block128_pair<Code>(acc[j][1], acc[j][3], dot[j][1], dot[j][3], act, inputs[co], nb, b);
            }
        }
    }
}

__global__ void __launch_bounds__(256) fitq2_expert_prefill_k(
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
    const A8Act act = proj ? act1 : act0;
    const A8ExpertOutput out = proj ? out1 : out0;
    const int row0 = int(blockIdx.y) * kV2RowTile;

    __shared__ int assignments[kV2ExpertTile], inputs[kV2ExpertTile];
    __shared__ __align__(16) float dots_sm[kV2ExpertTile * kV2SmemStride];

    if (int(threadIdx.x) < kV2ExpertTile) {
        const int c = int(threadIdx.x);
        int a = 0, x = 0;
        if (c < count) {
            a = routes.assignments[size_t(slot) * size_t(routes.list_stride) + first + c];
            x = shared ? a / routes.topk : act_base + c;
        }
        assignments[c] = a;
        inputs[c] = x;
    }
    __syncthreads();

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int rb = row0 + int(warp) * 16;

    float acc[kV2ExpertTile / 8][4] = {};
    switch (hp->code) {
        case 3: v2_grouped_mma_warp<3>(m, act, inputs, count, rb, lane, acc); break;
        case 5: v2_grouped_mma_warp<5>(m, act, inputs, count, rb, lane, acc); break;
        case kFitqCodeFq6: v2_grouped_mma_warp<kFitqCodeFq6>(m, act, inputs, count, rb, lane, acc); break;
        default: asm("trap;"); return;
    }

    #pragma unroll
    for (int j = 0; j < kV2ExpertTile / 8; ++j) {
        if (j == 0 || (j << 3) < count) {
            const int c = j * 8 + int(2u * t);
            const int local_r = int(warp) * 16 + int(g);
            float * dest = dots_sm + c * kV2SmemStride + local_r;
            if (c < count) { dest[0] = acc[j][0]; dest[8] = acc[j][2]; }
            if (c + 1 < count) { dest[kV2SmemStride] = acc[j][1]; dest[kV2SmemStride + 8] = acc[j][3]; }
        }
    }
    __syncthreads();

    const bool has_rot_out = hp->rot_out_log2 != 0u;
    const float gain = has_rot_out ? kV2Gain128 : 1.f;
    const int r0 = row0 + (int(lane) << 2);
    const float4 sc = *reinterpret_cast<const float4 *>(static_cast<const float *>(m.aux) + r0);

    const int c_iters = (count + 7) >> 3;
    for (int it = 0; it < c_iters; ++it) {
        const int c = (it << 3) + int(warp);
        if (c >= count) break;
        const int assign = assignments[c];
        const float4 d4 = *reinterpret_cast<const float4 *>(dots_sm + c * kV2SmemStride + (int(lane) << 2));
        float v[4];
        v2_finish_block128(*hp, d4, sc, has_rot_out, gain, r0, int(lane), v);
        v2_store_vec4(out.values, size_t(assign) * size_t(m.rows) + size_t(r0), v, bf16);
    }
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

template<class T>
void launch_v2_expert_act(const Mat & b0, const Mat & b1, int rows, const T * input,
                          const A8ExpertRoutes & routes, const int2 * active_assigns, const int * active_count,
                          bool per_assignment, A8Act act0, A8Act act1, int total_y, int projections, cudaStream_t s) {
    const int gx = ((b0.cols >> 7) + 3) / 4;
    for (int y0 = 0; y0 < total_y; y0 += kMaxGridY) {
        const int ny = std::min(kMaxGridY, total_y - y0);
        fitq2_expert_act_k<T><<<dim3(gx, ny, projections), 128, 0, s>>>(
            b0, b1, rows, input, routes, active_assigns, active_count, per_assignment, act0, act1, y0);
    }
    check_cuda(cudaGetLastError());
}

template<class T>
void v2_project(const Mat & b0, const Mat & b1, int rows, const T * input, const A8ExpertRoutes & routes,
                A8ExpertOutput o0, A8ExpertOutput o1, bool bf16, bool per_assignment, cudaStream_t s,
                void * workspace, A8Act shared, void * extra_workspace) {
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
    require_v2_s8("FITQ2 experts");

    const int projections = b1.p ? 2 : 1;
    const int a = routes.size(), cols = b0.cols;
    auto a0 = shared, a1 = shared;

    if (routes.counts) {
        const int max_active = v2_max_grouped_active(routes);
        if (max_active <= 0) return;
        const size_t need_extra = v2_expert_extra_bytes(rows, cols, routes, b1.p != nullptr);
        Scratch extra_ws(extra_workspace, need_extra, s);
        auto * ex = extra_ws.as<char>();
        const int mt = v2_max_grouped_tiles(routes);
        auto * counts_dev = reinterpret_cast<int *>(ex);
        auto * tiles_dev = reinterpret_cast<int4 *>(ex + 16);
        auto * active_dev = !shared.q ? reinterpret_cast<int2 *>(ex + v2_grouped_assign_offset(mt)) : nullptr;
        check_cuda(cudaMemsetAsync(counts_dev, 0, 2 * sizeof(int), s));
        fitq2_build_tiles_k<<<(routes.slot_count + 255) / 256, 256, 0, s>>>(
            routes, tiles_dev, counts_dev, active_dev, counts_dev + 1);
        check_cuda(cudaGetLastError());

        const size_t act_bytes = shared.q ? 0 : fitq2_act_buf_bytes(cols, max_active);
        Scratch act_ws(workspace, projections * act_bytes, s);
        if (!shared.q) {
            a0 = make_v2_act_view(act_ws.as<char>(), cols, max_active);
            if (b1.p) a1 = make_v2_act_view(act_ws.as<char>() + act_bytes, cols, max_active);
            launch_v2_expert_act(b0, b1, rows, input, routes, active_dev, counts_dev + 1,
                                 per_assignment, a0, a1, max_active, projections, s);
        }
        const dim3 grid(mt, rows / kV2RowTile, projections);
        fitq2_expert_prefill_k<<<grid, 256, 0, s>>>(
            b0, b1, rows, routes, tiles_dev, counts_dev, a0, a1, o0, o1, bf16, shared.q != nullptr);
        check_cuda(cudaGetLastError());
        extra_ws.release();
        act_ws.release();
        return;
    }

    const size_t act_bytes = shared.q ? 0 : fitq2_act_buf_bytes(cols, a);
    Scratch act_ws(workspace, projections * act_bytes, s);
    if (!shared.q) {
        a0 = make_v2_act_view(act_ws.as<char>(), cols, a);
        if (b1.p) a1 = make_v2_act_view(act_ws.as<char>() + act_bytes, cols, a);
        launch_v2_expert_act(b0, b1, rows, input, routes, nullptr, nullptr, per_assignment, a0, a1, a, projections, s);
    }

    const int splits = v2_decode_splits(rows, cols, a, projections);
    if (routes.dedup && routes.dedup_groups > 0 && splits == 1) {
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fitq2_expert_dedup_fused_k), 256);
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
    const int row_blocks = rows >> 5;
    if (routes.dedup && routes.dedup_groups > 0) {
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fitq2_expert_dot_dedup_k), 256);
        for (int y0 = 0; y0 < routes.dedup_groups; y0 += kMaxGridY) {
            const int ny = std::min(kMaxGridY, routes.dedup_groups - y0);
            fitq2_expert_dot_dedup_k<<<dim3(row_blocks, ny, projections * splits), 256, 0, s>>>(
                b0, b1, rows, routes, a0, a1, accum_buf, splits, shared.q != nullptr, y0);
        }
    } else {
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(fitq2_expert_dot_decode_k), 256);
        for (int y0 = 0; y0 < a; y0 += kMaxGridY) {
            const int ny = std::min(kMaxGridY, a - y0);
            fitq2_expert_dot_decode_k<<<dim3(row_blocks, ny, projections * splits), 256, 0, s>>>(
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
    if (rows <= 0 || cols <= 0 || routes.tokens <= 0 || routes.topk <= 0) return 0;
    const int projections = paired ? 2 : 1;
    if (routes.counts) {
        if (routes.slot_count <= 0 || routes.list_stride <= 0) return 0;
        const int max_active = v2_max_grouped_active(routes);
        if (max_active <= 0) return 0;
        return v2_grouped_assign_offset(v2_max_grouped_tiles(routes)) + size_t(max_active) * sizeof(int2);
    }
    const int64_t a = int64_t(routes.tokens) * routes.topk;
    const int64_t per = int64_t((rows + 31) / 32) * projections;
    int64_t worst = a;
    if (cols >= 1024 && per > 0) {
        const int64_t max_split2 = std::min<int64_t>(a, 512 / per);
        worst = std::max(worst, 2 * max_split2);
    }
    return size_t(projections) * size_t(worst) * size_t(rows) * sizeof(float);
}

void v2_expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const A8ExpertRoutes & routes,
                         A8ExpertOutput eg, A8ExpertOutput eu, bool bf16, cudaStream_t s, void * workspace,
                         A8Act shared, void * extra_workspace) {
    if (!g.p && !u.p) throw std::invalid_argument("FITQ2 experts: both gate and up banks are null");
    const Mat & b0 = g.p ? g : u;
    const Mat & b1 = (g.p && u.p) ? u : Mat{};
    const A8ExpertOutput o0 = g.p ? eg : eu;
    const A8ExpertOutput o1 = (g.p && u.p) ? eu : A8ExpertOutput{};
    v2_project(b0, b1, rows, x, routes, o0, o1, bf16, false, s, workspace, shared, extra_workspace);
}

void v2_expert_down_a8(const Mat & d, int rows, const __half * x, const A8ExpertRoutes & routes,
                       A8ExpertOutput ed, bool bf16, cudaStream_t s, void * workspace, void * extra_workspace) {
    v2_project(d, {}, rows, x, routes, ed, {}, bf16, true, s, workspace, {}, extra_workspace);
}

void v2_expert_project_h(const Mat & m, int rows, const __half * x, const A8ExpertRoutes & routes,
                         __nv_bfloat16 * y, bool per_assignment, cudaStream_t s) {
    v2_project(m, {}, rows, x, routes, {y}, {}, true, per_assignment, s, nullptr, {}, nullptr);
}

} // namespace tqllm::fitq
