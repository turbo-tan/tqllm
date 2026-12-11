#include "common.cuh"
#include "device_caps.hpp"
#include "fitq_act.cuh"

#include <optional>
#include <stdexcept>

namespace tqllm::fitq {
namespace {

constexpr int expert_tile = 64, ep_chunk = 32, row_tile = 128;
constexpr int kDedupCols = 8, kDedupStride = 2 + 2 * kDedupCols;

void require_fitq_mma() {
    if (!has_mma_m16n8())
        throw std::runtime_error("FITQ experts require sm_80 or newer; use the TQ_XS GGUF");
}

__device__ __forceinline__ void load_scales4(const __half * scale, int r0, float (&sc)[4]) {
    // FitqSlot header is 64-byte aligned and sign_bytes is a multiple of 4, so scale + r0 is 4-byte aligned.
    const __half2 h0 = *reinterpret_cast<const __half2 *>(scale + r0);
    const __half2 h1 = *reinterpret_cast<const __half2 *>(scale + r0 + 2);
    sc[0] = __low2float(h0);
    sc[1] = __high2float(h0);
    sc[2] = __low2float(h1);
    sc[3] = __high2float(h1);
}

__device__ __forceinline__ void store_vec4(void * values, size_t dst, const float (&v)[4], bool bf16) {
    if (bf16) {
        __nv_bfloat162 b0(__float2bfloat16_rn(v[0]), __float2bfloat16_rn(v[1]));
        __nv_bfloat162 b1(__float2bfloat16_rn(v[2]), __float2bfloat16_rn(v[3]));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t *>(&b0);
        u.y = *reinterpret_cast<const uint32_t *>(&b1);
        *reinterpret_cast<uint2 *>(static_cast<__nv_bfloat16 *>(values) + dst) = u;
    } else {
        *reinterpret_cast<float4 *>(static_cast<float *>(values) + dst) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

__device__ __forceinline__ const FitqSlot & slot_header(const Mat & bank, int slot) {
    return *reinterpret_cast<const FitqSlot *>(static_cast<const char *>(bank.p) + size_t(slot) * bank.layout);
}

__device__ __forceinline__ void check_slot(const FitqSlot & h, int rows, int cols, uint32_t slot_bytes) {
    if (threadIdx.x == 0 &&
        (slot_bytes == 0u || (slot_bytes & 63u) != 0u ||
         h.magic != 0x51544946u || h.code > 7u || h.rot_in_log2 == 0u || h.rot_in_log2 > 12u ||
         h.rot_out_log2 > 7u || h.rows != uint32_t(rows) || h.cols != uint32_t(cols) ||
         h.slot_bytes != slot_bytes)) {
        __trap();
    }
}

__device__ __forceinline__ Mat slot_matrix(const FitqSlot & h, int rows, int cols) {
    const auto * scales = in_signs(h) + h.sign_bytes;
    const size_t stream = fitq_stream_offset(h, true);
    Mat m;
    m.p = reinterpret_cast<const char *>(&h) + stream;
    m.rows = rows;
    m.cols = cols;
    m.aux = scales;
    return m;
}

__device__ __forceinline__ float rotation_gain(int log2) {
    // Multiplying by a power of two preserves the rounded sqrt(1/2) exactly.
    return ldexpf(log2 % 2 ? 0.7071067811865475f : 1.f, -(log2 / 2));
}

int decode_splits(int rows, int cols, int assignments, int projections) {
    return (cols >= 1024 && int64_t(assignments) * ((rows + 31) / 32) * projections <= 512) ? 2 : 1;
}

int max_grouped_active(const A8ExpertRoutes & routes) {
    const int64_t by_route = int64_t(routes.tokens) * routes.topk;
    const int64_t by_table = int64_t(routes.slot_count) * routes.list_stride;
    return int(std::max<int64_t>(0, std::min(by_route, by_table)));
}

int max_grouped_tiles(const A8ExpertRoutes & routes) {
    return (max_grouped_active(routes) + expert_tile - 1) / expert_tile + routes.slot_count;
}

// Compact active tiles and active (assignment, slot) pairs for grouped prefill.
// tiles[i] = {slot, first_in_slot, act_base, 0}, where act_base indexes pass-local
// activation scratch so partial waves with late global assignment IDs stay in bounds.
__global__ void fitq_build_tiles_k(A8ExpertRoutes routes, int4 * tiles, int * tile_count,
                                   int2 * active_assigns, int * active_count) {
    const int slot = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (slot >= routes.slot_count) return;
    const int n = min(routes.counts[slot], routes.list_stride);
    if (n <= 0) return;
    const int nt = (n + expert_tile - 1) / expert_tile;
    const int base_tile = atomicAdd(tile_count, nt);
    int base_a = 0;
    if (active_assigns) {
        base_a = atomicAdd(active_count, n);
        const int * src = routes.assignments + size_t(slot) * routes.list_stride;
        for (int i = 0; i < n; ++i) active_assigns[base_a + i] = make_int2(src[i], slot);
    }
    for (int i = 0; i < nt; ++i) tiles[base_tile + i] = make_int4(slot, i * expert_tile, base_a + i * expert_tile, 0);
}

template<class T>
__global__ void fitq_expert_act_flat_k(Mat gate, Mat up, int rows, const T * input, A8ExpertRoutes routes, bool per_assignment,
                                       A8Act gate_act, A8Act up_act) {
    extern __shared__ __align__(16) float x[];
    __shared__ float maxima[8];
    const int assignment = int(blockIdx.x);
    const int slot = routes.slots[assignment];
    if (slot < 0) return;
    const Mat & bank = blockIdx.z ? up : gate;
    const auto & h = slot_header(bank, slot);
    check_slot(h, rows, bank.cols, bank.layout);
    const int row = per_assignment ? assignment : assignment / routes.topk;
    activate_row(input + size_t(row) * gate.cols, gate.cols, in_signs(h), 1 << h.rot_in_log2,
                 rotation_gain(h.rot_in_log2), blockIdx.z ? up_act : gate_act, assignment, x, maxima);
}

template<class T>
__global__ void fitq_expert_act_compact_k(Mat gate, Mat up, int rows, const T * input, const int2 * active_assigns,
                                          const int * active_count, int topk, bool per_assignment,
                                          A8Act gate_act, A8Act up_act) {
    extern __shared__ __align__(16) float x[];
    __shared__ float maxima[8];
    const int idx = int(blockIdx.x);
    if (idx >= *active_count) return;
    const int2 pair = active_assigns[idx];
    const int assignment = pair.x, slot = pair.y;
    const Mat & bank = blockIdx.z ? up : gate;
    const auto & h = slot_header(bank, slot);
    check_slot(h, rows, bank.cols, bank.layout);
    const int row = per_assignment ? assignment : assignment / topk;
    activate_row(input + size_t(row) * gate.cols, gate.cols, in_signs(h), 1 << h.rot_in_log2,
                 rotation_gain(h.rot_in_log2), blockIdx.z ? up_act : gate_act, idx, x, maxima);
}

// ---- Flat decode path (routes.counts == nullptr, 1 assignment per x-block) ----
// 256 threads = 2 row-tiles (32 rows) x 4 K-warps; grid splits K when SM occupancy needs it.
// Uses WarpTileDecoder<Code> + __dp4a (2 int accumulators per lane, 0 spills, 100% coalesced).
template<int Code>
__device__ __forceinline__ void decode_dot_warp(const Mat & m, const uint32_t * __restrict__ x_row,
                                                int row0, int k0, int k1, uint32_t kp, uint32_t lane,
                                                int & acc_lo, int & acc_hi) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    if constexpr (Code == 7) {
        const auto * w = static_cast<const uint32_t *>(m.p);
        const size_t w_stride = size_t(m.cols) >> 2;
        const int r0 = row0 + int(g), r1 = r0 + 8;
        for (int k = k0 + int(kp); k < k1; k += 4) {
            const int col = (k << 5) + int(4u * t);
            const size_t c4 = size_t(col) >> 2;
            const uint32_t x0 = __ldg(x_row + c4);
            const uint32_t x1 = __ldg(x_row + c4 + 4);
            if (col < m.cols) {
                acc_lo = __dp4a(int(__ldg(w + size_t(r0) * w_stride + c4) ^ 0x80808080u), int(x0), acc_lo);
                acc_hi = __dp4a(int(__ldg(w + size_t(r1) * w_stride + c4) ^ 0x80808080u), int(x0), acc_hi);
            }
            if (col + 16 < m.cols) {
                acc_lo = __dp4a(int(__ldg(w + size_t(r0) * w_stride + c4 + 4) ^ 0x80808080u), int(x1), acc_lo);
                acc_hi = __dp4a(int(__ldg(w + size_t(r1) * w_stride + c4 + 4) ^ 0x80808080u), int(x1), acc_hi);
            }
        }
    } else {
        const WarpTileDecoder<Code> dec(lane);
        const uint32_t nt = uint32_t(m.rows) >> 4;
        const uint32_t kt_total = uint32_t(m.cols) >> 4;
        constexpr uint32_t tw = uint32_t(tile_words<Code>);
        const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
        const size_t k_tile_stride = size_t(nt) * tw;
        const uint32_t row_tile = uint32_t(row0) >> 4;
        const bool aligned_k = (m.cols & 31) == 0;

        const int total_k = k1 - k0;
        const int full_k = total_k >> 2;
        for (int it = 0; it < full_k; ++it) {
            const int k = k0 + (it << 2) + int(kp);
            const uint32_t kt0 = uint32_t(k) << 1;
            const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
            uint32_t a0, a1, a2, a3;
            dec.decode_tile(tile0, lane, a0, a1);
            const bool has_hi = aligned_k || (kt0 + 1u < kt_total);
            dec.decode_tile(has_hi ? (tile0 + k_tile_stride) : tile0, lane, a2, a3);
            if (!has_hi) { a2 = 0u; a3 = 0u; }
            const size_t c4 = size_t(k << 3) + t;
            const uint32_t x0 = __ldg(x_row + c4);
            const uint32_t x1 = __ldg(x_row + c4 + 4);
            acc_lo = __dp4a(int(a0), int(x0), acc_lo);
            acc_lo = __dp4a(int(a2), int(x1), acc_lo);
            acc_hi = __dp4a(int(a1), int(x0), acc_hi);
            acc_hi = __dp4a(int(a3), int(x1), acc_hi);
        }
        if (total_k & 3) {
            const int k = k0 + (full_k << 2) + int(kp);
            const bool ok = k < k1;
            const int sk = ok ? k : k0;
            const uint32_t kt0 = uint32_t(sk) << 1;
            const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
            uint32_t a0, a1, a2, a3;
            dec.decode_tile(tile0, lane, a0, a1);
            const bool has_hi = aligned_k || (kt0 + 1u < kt_total);
            dec.decode_tile(has_hi ? (tile0 + k_tile_stride) : tile0, lane, a2, a3);
            if (!has_hi) { a2 = 0u; a3 = 0u; }
            if (ok) {
                const size_t c4 = size_t(sk << 3) + t;
                const uint32_t x0 = __ldg(x_row + c4);
                const uint32_t x1 = __ldg(x_row + c4 + 4);
                acc_lo = __dp4a(int(a0), int(x0), acc_lo);
                acc_lo = __dp4a(int(a2), int(x1), acc_lo);
                acc_hi = __dp4a(int(a1), int(x0), acc_hi);
                acc_hi = __dp4a(int(a3), int(x1), acc_hi);
            }
        }
    }
}

__global__ void __launch_bounds__(256) fitq_expert_dot_decode_k(
    Mat gate, Mat up, int rows, A8ExpertRoutes routes, A8Act gate_act, A8Act up_act,
    int * __restrict__ dots_buf, int splits, bool shared) {
    const int assign = int(blockIdx.x);
    const int slot = routes.slots[assign];
    if (slot < 0) return;

    const int proj = int(blockIdx.z) / splits;
    const int split = int(blockIdx.z) % splits;
    const Mat & bank = proj ? up : gate;
    const auto & h = slot_header(bank, slot);
    check_slot(h, rows, bank.cols, bank.layout);
    const auto m = slot_matrix(h, rows, bank.cols);
    const auto act = proj ? up_act : gate_act;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.y) * 32 + int(rt) * 16;
    const int safe_row0 = min(row0, m.rows - 16);
    const int words = act_stride(m.cols) >> 2;
    const int steps = words >> 3;
    const int k0 = steps * split / splits;
    const int k1 = steps * (split + 1) / splits;
    const int x_idx = shared ? (assign / routes.topk) : assign;
    const uint32_t * x_row = reinterpret_cast<const uint32_t *>(act.q) + size_t(x_idx) * words;

    int acc_lo = 0, acc_hi = 0;
    switch (h.code) {
        case 0: decode_dot_warp<0>(m, x_row, safe_row0, k0, k1, kp, lane, acc_lo, acc_hi); break;
        case 1: decode_dot_warp<1>(m, x_row, safe_row0, k0, k1, kp, lane, acc_lo, acc_hi); break;
        case 2: decode_dot_warp<2>(m, x_row, safe_row0, k0, k1, kp, lane, acc_lo, acc_hi); break;
        case 3: decode_dot_warp<3>(m, x_row, safe_row0, k0, k1, kp, lane, acc_lo, acc_hi); break;
        case 4: decode_dot_warp<4>(m, x_row, safe_row0, k0, k1, kp, lane, acc_lo, acc_hi); break;
        case 5: decode_dot_warp<5>(m, x_row, safe_row0, k0, k1, kp, lane, acc_lo, acc_hi); break;
        case 6: decode_dot_warp<6>(m, x_row, safe_row0, k0, k1, kp, lane, acc_lo, acc_hi); break;
        case 7: decode_dot_warp<7>(m, x_row, safe_row0, k0, k1, kp, lane, acc_lo, acc_hi); break;
        default: asm("trap;"); return;
    }

    // Sum the 4 t-lanes within each 8-row group
    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);

    // Reduce across the 4 K-warps via tiny shared memory (512 bytes)
    __shared__ int red[2][4][16];
    if (t == 0u) {
        red[rt][kp][g] = acc_lo;
        red[rt][kp][g + 8u] = acc_hi;
    }
    __syncthreads();

    if (kp == 0u && row0 < m.rows && lane < 16u) {
        const int sum = red[rt][0][lane] + red[rt][1][lane] + red[rt][2][lane] + red[rt][3][lane];
        const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
        const size_t stride_proj = size_t(splits) * total_a * m.rows;
        const size_t stride_split = total_a * m.rows;
        dots_buf[size_t(proj) * stride_proj + size_t(split) * stride_split + size_t(assign) * m.rows + row0 + int(lane)] = sum;
    }
}

// ---- Deduplicated decode path (routes.dedup != nullptr, up to 8 assignments/group) ----
// 256 threads = 2 row-tiles (32 rows) x 4 K-warps. Decodes each unique expert tile once and
// multiplies up to 8 tokens simultaneously via mma.s8 (m16n8k32), 100% bit-exact int32 dots.
template<int Code>
__device__ __forceinline__ void dedup_mma_warp(
    const Mat & m, const uint32_t * __restrict__ x_base, int words,
    const int * __restrict__ e, int cols, bool shared,
    int row0, int k0, int k1, uint32_t kp, uint32_t lane, int (&sums)[4]) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const bool col_ok = int(g) < cols;
    const int in_row = col_ok ? e[(shared ? 2 : 2 + kDedupCols) + int(g)] : 0;
    const uint32_t * x_row = col_ok ? (x_base + size_t(in_row) * words + t) : nullptr;
    if constexpr (Code == 7) {
        const auto * w = static_cast<const uint32_t *>(m.p);
        const size_t w_stride = size_t(m.cols) >> 2;
        const int r0 = row0 + int(g), r1 = r0 + 8;
        for (int k = k0 + int(kp); k < k1; k += 4) {
            const int col = (k << 5) + int(4u * t);
            const size_t c4 = size_t(col) >> 2;
            const uint32_t a0 = col < m.cols ? (__ldg(w + size_t(r0) * w_stride + c4) ^ 0x80808080u) : 0u;
            const uint32_t a1 = col < m.cols ? (__ldg(w + size_t(r1) * w_stride + c4) ^ 0x80808080u) : 0u;
            const uint32_t a2 = col + 16 < m.cols ? (__ldg(w + size_t(r0) * w_stride + c4 + 4) ^ 0x80808080u) : 0u;
            const uint32_t a3 = col + 16 < m.cols ? (__ldg(w + size_t(r1) * w_stride + c4 + 4) ^ 0x80808080u) : 0u;
            const uint32_t b0 = col_ok ? __ldg(x_row + (k << 3)) : 0u;
            const uint32_t b1 = col_ok ? __ldg(x_row + (k << 3) + 4) : 0u;
            tqllm_dev::mma_s8(sums, a0, a1, a2, a3, b0, b1);
        }
    } else {
        const WarpTileDecoder<Code> dec(lane);
        const uint32_t nt = uint32_t(m.rows) >> 4;
        const uint32_t kt_total = uint32_t(m.cols) >> 4;
        constexpr uint32_t tw = uint32_t(tile_words<Code>);
        const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
        const size_t k_tile_stride = size_t(nt) * tw;
        const uint32_t row_tile = uint32_t(row0) >> 4;
        const bool aligned_k = (m.cols & 31) == 0;

        const int total_k = k1 - k0;
        const int full_k = total_k >> 2;
        for (int it = 0; it < full_k; ++it) {
            const int k = k0 + (it << 2) + int(kp);
            const uint32_t kt0 = uint32_t(k) << 1;
            const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
            uint32_t a0, a1, a2, a3;
            dec.decode_tile(tile0, lane, a0, a1);
            const bool has_hi = aligned_k || (kt0 + 1u < kt_total);
            dec.decode_tile(has_hi ? (tile0 + k_tile_stride) : tile0, lane, a2, a3);
            if (!has_hi) { a2 = 0u; a3 = 0u; }
            const uint32_t b0 = col_ok ? __ldg(x_row + (k << 3)) : 0u;
            const uint32_t b1 = col_ok ? __ldg(x_row + (k << 3) + 4) : 0u;
            tqllm_dev::mma_s8(sums, a0, a1, a2, a3, b0, b1);
        }
        if (total_k & 3) {
            const int k = k0 + (full_k << 2) + int(kp);
            const bool ok = k < k1;
            const int sk = ok ? k : k0;
            const uint32_t kt0 = uint32_t(sk) << 1;
            const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
            uint32_t a0, a1, a2, a3;
            dec.decode_tile(tile0, lane, a0, a1);
            const bool has_hi = aligned_k || (kt0 + 1u < kt_total);
            dec.decode_tile(has_hi ? (tile0 + k_tile_stride) : tile0, lane, a2, a3);
            if (!has_hi) { a2 = 0u; a3 = 0u; }
            const uint32_t b0 = (ok && col_ok) ? __ldg(x_row + (sk << 3)) : 0u;
            const uint32_t b1 = (ok && col_ok) ? __ldg(x_row + (sk << 3) + 4) : 0u;
            tqllm_dev::mma_s8(sums, a0, a1, a2, a3, b0, b1);
        }
    }
}

__global__ void __launch_bounds__(256) fitq_expert_dot_dedup_k(
    Mat gate, Mat up, int rows, A8ExpertRoutes routes, A8Act gate_act, A8Act up_act,
    int * __restrict__ dots_buf, int splits, bool shared) {
    const int * e = routes.dedup + size_t(blockIdx.x) * kDedupStride;
    const int slot = e[0];
    if (slot < 0) return;
    const int cols = e[1];

    const int proj = int(blockIdx.z) / splits;
    const int split = int(blockIdx.z) % splits;
    const Mat & bank = proj ? up : gate;
    const auto & h = slot_header(bank, slot);
    check_slot(h, rows, bank.cols, bank.layout);
    const auto m = slot_matrix(h, rows, bank.cols);
    const auto act = proj ? up_act : gate_act;

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t rt = warp >> 2, kp = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int row0 = int(blockIdx.y) * 32 + int(rt) * 16;
    const int safe_row0 = min(row0, m.rows - 16);
    const int words = act_stride(m.cols) >> 2;
    const int steps = words >> 3;
    const int k0 = steps * split / splits;
    const int k1 = steps * (split + 1) / splits;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);

    int sums[4] = {};
    switch (h.code) {
        case 0: dedup_mma_warp<0>(m, x_base, words, e, cols, shared, safe_row0, k0, k1, kp, lane, sums); break;
        case 1: dedup_mma_warp<1>(m, x_base, words, e, cols, shared, safe_row0, k0, k1, kp, lane, sums); break;
        case 2: dedup_mma_warp<2>(m, x_base, words, e, cols, shared, safe_row0, k0, k1, kp, lane, sums); break;
        case 3: dedup_mma_warp<3>(m, x_base, words, e, cols, shared, safe_row0, k0, k1, kp, lane, sums); break;
        case 4: dedup_mma_warp<4>(m, x_base, words, e, cols, shared, safe_row0, k0, k1, kp, lane, sums); break;
        case 5: dedup_mma_warp<5>(m, x_base, words, e, cols, shared, safe_row0, k0, k1, kp, lane, sums); break;
        case 6: dedup_mma_warp<6>(m, x_base, words, e, cols, shared, safe_row0, k0, k1, kp, lane, sums); break;
        case 7: dedup_mma_warp<7>(m, x_base, words, e, cols, shared, safe_row0, k0, k1, kp, lane, sums); break;
        default: asm("trap;"); return;
    }

    __shared__ int red[2][4][32][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) red[rt][kp][lane][i] = sums[i];
    __syncthreads();

    if (kp == 0u && row0 < m.rows) {
        #pragma unroll
        for (int q = 1; q < 4; ++q) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sums[i] += red[rt][q][lane][i];
        }
        const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
        const size_t stride_proj = size_t(splits) * total_a * m.rows;
        const size_t stride_split = total_a * m.rows;
        int * dst = dots_buf + size_t(proj) * stride_proj + size_t(split) * stride_split;
        const int row = row0 + int(g);
        const int col = int(2u * t);
        if (col < cols) {
            const int out_a = e[2 + kDedupCols + col];
            dst[size_t(out_a) * m.rows + row] = sums[0];
            dst[size_t(out_a) * m.rows + row + 8] = sums[2];
        }
        if (col + 1 < cols) {
            const int out_a = e[2 + kDedupCols + col + 1];
            dst[size_t(out_a) * m.rows + row] = sums[1];
            dst[size_t(out_a) * m.rows + row + 8] = sums[3];
        }
    }
}

// Fused bit-exact gate/up epilogue -> BF16 -> SwiGLU -> FP16 -> down A8 activation.
// 1 CTA per assignment with (ff / 128) warps (4 warps = 128 threads for ff = 512).
// Eliminates intermediate VRAM traffic for eg, eu, ax and replaces 3 kernels with 1.
__global__ void __launch_bounds__(1024) fitq_expert_epilogue_swiglu_act_k(
    Mat gate, Mat up, Mat down, int ff, int hidden, A8ExpertRoutes routes, A8Act gate_act, A8Act up_act,
    const int * __restrict__ dots_buf, A8Act down_act, int splits, bool shared) {
    extern __shared__ __align__(16) float x[];
    __shared__ float maxima[32];
    const int assign = int(blockIdx.x);
    const int slot = routes.slots[assign];
    if (slot < 0) return;

    const auto & hg = slot_header(gate, slot);
    const auto & hu = slot_header(up, slot);
    const auto & hd = slot_header(down, slot);
    check_slot(hg, ff, gate.cols, gate.layout);
    check_slot(hu, ff, up.cols, up.layout);
    check_slot(hd, hidden, ff, down.layout);
    const auto mg = slot_matrix(hg, ff, gate.cols), mu = slot_matrix(hu, ff, up.cols);

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int num_warps = int(blockDim.x) >> 5;
    const int x_idx = shared ? (assign / routes.topk) : assign;

    int total_g = 0, total_u = 0;
    const int ns = sum_stride(mg.cols);
    if (hg.code != 7) {
        const int * sptr = gate_act.sum + size_t(x_idx) * ns;
        for (int i = lane; i < ns; i += 32) total_g += __ldg(sptr + i);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) total_g += __shfl_xor_sync(0xffffffffu, total_g, off);
    }
    if (hu.code != 7) {
        if (shared && hg.code != 7) {
            total_u = total_g;
        } else {
            const int * sptr = up_act.sum + size_t(x_idx) * ns;
            for (int i = lane; i < ns; i += 32) total_u += __ldg(sptr + i);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) total_u += __shfl_xor_sync(0xffffffffu, total_u, off);
        }
    }

    const float step_g = __fdiv_rn(__ldg(gate_act.amax + x_idx), 127.f);
    const float step_u = shared ? step_g : __fdiv_rn(__ldg(up_act.amax + x_idx), 127.f);
    const int block_g = 1 << hg.rot_out_log2, block_u = 1 << hu.rot_out_log2;
    const float gain_g = rotation_gain(hg.rot_out_log2), gain_u = rotation_gain(hu.rot_out_log2);
    const auto * sc_g = static_cast<const __half *>(mg.aux);
    const auto * sc_u = static_cast<const __half *>(mu.aux);
    const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
    const size_t stride_proj = size_t(splits) * total_a * ff;
    const size_t stride_split = total_a * ff;
    const size_t base_g = size_t(assign) * ff;
    const size_t base_u = stride_proj + base_g;
    const int r0 = warp * 128 + (lane << 2);

    int acc_g[4] = {0, 0, 0, 0}, acc_u[4] = {0, 0, 0, 0};
    for (int z = 0; z < splits; ++z) {
        const size_t off = size_t(z) * stride_split + r0;
        const int4 ag = *reinterpret_cast<const int4 *>(dots_buf + base_g + off);
        const int4 au = *reinterpret_cast<const int4 *>(dots_buf + base_u + off);
        acc_g[0] += ag.x; acc_g[1] += ag.y; acc_g[2] += ag.z; acc_g[3] += ag.w;
        acc_u[0] += au.x; acc_u[1] += au.y; acc_u[2] += au.z; acc_u[3] += au.w;
    }

    float fsg[4], fsu[4];
    load_scales4(sc_g, r0, fsg);
    load_scales4(sc_u, r0, fsu);

    float vg[4], vu[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        vg[i] = __fmul_rn(scaled_dot(hg, acc_g[i], total_g, step_g, fsg[i]), gain_g);
        vu[i] = __fmul_rn(scaled_dot(hu, acc_u[i], total_u, step_u, fsu[i]), gain_u);
    }
    if (block_g > 1) fwht_warp_le128(vg[0], vg[1], vg[2], vg[3], lane, block_g);
    if (block_u > 1) fwht_warp_le128(vu[0], vu[1], vu[2], vu[3], lane, block_u);

    const uint8_t * os_g = out_signs(hg), * os_u = out_signs(hu);
    const int block_d = 1 << hd.rot_in_log2;
    const float gain_d = rotation_gain(hd.rot_in_log2);
    const uint8_t * is_d = in_signs(hd);

    float vd[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g_val = block_g > 1 ? signed_value(vg[i], os_g, r0 + i) : vg[i];
        const float u_val = block_u > 1 ? signed_value(vu[i], os_u, r0 + i) : vu[i];
        const float gf = __bfloat162float(__float2bfloat16_rn(g_val));
        const float uf = __bfloat162float(__float2bfloat16_rn(u_val));
        const __half axh = __float2half_rn(__fmul_rn(__fdiv_rn(gf, __fadd_rn(1.f, expf(-gf))), uf));
        vd[i] = prep_in_elem(__half2float(axh), is_d, block_d, gain_d, r0 + i);
    }

    const int reg_block = block_d < 128 ? block_d : 128;
    if (reg_block > 1) fwht_warp_le128(vd[0], vd[1], vd[2], vd[3], lane, reg_block);

    float peak = 1e-8f;
    if (block_d <= 128) {
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(vd[0]), fabsf(vd[1])), fmaxf(fabsf(vd[2]), fabsf(vd[3]))));
    } else {
        *reinterpret_cast<float4 *>(x + r0) = make_float4(vd[0], vd[1], vd[2], vd[3]);
        __syncthreads();
        if (block_d == 512 && (int(blockDim.x) & 127) == 0) {
            const int tid = int(threadIdx.x);
            const int off = tid & 127;
            for (int b0 = (tid >> 7) * 512; b0 < ff; b0 += (int(blockDim.x) >> 7) * 512) {
                float a0 = x[b0 + off], a1 = x[b0 + 128 + off], a2 = x[b0 + 256 + off], a3 = x[b0 + 384 + off];
                const float s0 = __fadd_rn(a0, a1), d0 = __fsub_rn(a0, a1);
                const float s1 = __fadd_rn(a2, a3), d1 = __fsub_rn(a2, a3);
                a0 = __fadd_rn(s0, s1); a2 = __fsub_rn(s0, s1);
                a1 = __fadd_rn(d0, d1); a3 = __fsub_rn(d0, d1);
                x[b0 + off] = a0; x[b0 + 128 + off] = a1; x[b0 + 256 + off] = a2; x[b0 + 384 + off] = a3;
                peak = fmaxf(peak, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
            }
        } else {
            fwht_from(x, ff, block_d, 128);
            const float4 f = *reinterpret_cast<const float4 *>(x + r0);
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    }

    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (lane == 0) maxima[warp] = peak;
    __syncthreads();
    for (int i = 0; i < num_warps; ++i) peak = fmaxf(peak, maxima[i]);
    if (threadIdx.x == 0) down_act.amax[assign] = peak;
    const float inv = __fdiv_rn(127.f, peak);

    const float4 f = block_d <= 128 ? make_float4(vd[0], vd[1], vd[2], vd[3])
                                    : *reinterpret_cast<const float4 *>(x + r0);
    const int q0 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.x, inv))));
    const int q1 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.y, inv))));
    const int q2 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.z, inv))));
    const int q3 = __float2int_rn(fminf(127.f, fmaxf(-127.f, __fmul_rn(f.w, inv))));
    auto * q32 = reinterpret_cast<uint32_t *>(down_act.q + size_t(assign) * act_stride(ff));
    q32[r0 >> 2] = (uint32_t(q0 & 255)) | (uint32_t(q1 & 255) << 8) |
                   (uint32_t(q2 & 255) << 16) | (uint32_t(q3 & 255) << 24);
    int sum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
    if (lane == 0) down_act.sum[size_t(assign) * sum_stride(ff) + warp] = sum;
}

// Register-shuffle epilogue for flat decode: 1 warp = 128 rows (1 complete output rotation block).
// Zero shared memory, zero CTA barriers.
__global__ void __launch_bounds__(32) fitq_expert_epilogue_decode_k(
    Mat gate, Mat up, int rows, A8ExpertRoutes routes, A8Act gate_act, A8Act up_act,
    const int * __restrict__ dots_buf, A8ExpertOutput gate_out, A8ExpertOutput up_out,
    int splits, bool bf16, bool shared) {
    const int assign = int(blockIdx.x);
    const int slot = routes.slots[assign];
    if (slot < 0) return;

    const int proj = int(blockIdx.z);
    const Mat & bank = proj ? up : gate;
    const auto & h = slot_header(bank, slot);
    check_slot(h, rows, bank.cols, bank.layout);
    const auto m = slot_matrix(h, rows, bank.cols);
    const auto act = proj ? up_act : gate_act;
    const auto out = proj ? up_out : gate_out;
    const int row0 = int(blockIdx.y) * row_tile;
    if (row0 >= m.rows) return;

    const int lane = threadIdx.x & 31;
    const int x_idx = shared ? (assign / routes.topk) : assign;
    int total = 0;
    if (h.code != 7) {
        const int ns = sum_stride(m.cols);
        const int * sptr = act.sum + size_t(x_idx) * ns;
        for (int i = lane; i < ns; i += 32) total += __ldg(sptr + i);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
    }

    const float step = __fdiv_rn(__ldg(act.amax + x_idx), 127.f);
    const int block = 1 << h.rot_out_log2;
    const float gain = rotation_gain(h.rot_out_log2);
    const auto * scale = static_cast<const __half *>(m.aux);
    const size_t total_a = size_t(routes.tokens) * size_t(routes.topk);
    const size_t stride_proj = size_t(splits) * total_a * m.rows;
    const size_t stride_split = total_a * m.rows;
    const size_t base_dots = size_t(proj) * stride_proj + size_t(assign) * m.rows;
    const int r0 = row0 + (lane << 2);

    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (r0 + 3 < m.rows) {
        int acc[4] = {0, 0, 0, 0};
        for (int z = 0; z < splits; ++z) {
            const int4 a4 = *reinterpret_cast<const int4 *>(dots_buf + base_dots + size_t(z) * stride_split + r0);
            acc[0] += a4.x; acc[1] += a4.y; acc[2] += a4.z; acc[3] += a4.w;
        }
        if (out.dots) {
            *reinterpret_cast<int4 *>(out.dots + size_t(assign) * m.rows + r0) =
                make_int4(acc[0], acc[1], acc[2], acc[3]);
        }
        float sc[4];
        load_scales4(scale, r0, sc);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(scaled_dot(h, acc[i], total, step, sc[i]), gain);
    }

    if (block > 1) fwht_warp_le128(v[0], v[1], v[2], v[3], lane, block);

    if (r0 + 3 < m.rows) {
        const uint8_t * signs = out_signs(h);
        if (block > 1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = signed_value(v[i], signs, r0 + i);
        }
        store_vec4(out.values, size_t(assign) * m.rows + r0, v, bf16);
    }
}

// ---- Grouped prefill path (routes.counts != nullptr, compact 64-column tiles) ----
// 256 threads (8 warps) = 128 output rows (1 warp per 16-row tile, single pass over K).
// Only 16 KB smem (reused across the two 32-column epilogue halves); register-shuffle FWHT-128.
template<int Code>
__device__ __forceinline__ void grouped_mma_warp(const Mat & m, A8Act act, const int * inputs, int count,
                                                 int rb, uint32_t lane, int (&sums)[expert_tile / 8][4]) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int words = act_stride(m.cols) >> 2;
    const int steps = words >> 3;
    const auto * x = reinterpret_cast<const uint32_t *>(act.q);

    // Precompute input row base pointers for all 8 column groups (each lane g owns 1 column per group)
    const uint32_t * x_col[expert_tile / 8];
    #pragma unroll
    for (int j = 0; j < expert_tile / 8; ++j) {
        const int c = j * 8 + int(g);
        x_col[j] = c < count ? (x + size_t(inputs[c]) * words + t) : nullptr;
    }

    if constexpr (Code == 7) {
        const auto * w = static_cast<const uint32_t *>(m.p);
        const size_t w_stride = size_t(m.cols) >> 2;
        const int row = rb + int(g);
        for (int k = 0; k < steps; ++k) {
            const int col = (k << 5) + int(4u * t);
            const size_t c4 = size_t(col) >> 2;
            const uint32_t a0 = col < m.cols ? (__ldg(w + size_t(row) * w_stride + c4) ^ 0x80808080u) : 0u;
            const uint32_t a1 = col < m.cols ? (__ldg(w + size_t(row + 8) * w_stride + c4) ^ 0x80808080u) : 0u;
            const uint32_t a2 = col + 16 < m.cols ? (__ldg(w + size_t(row) * w_stride + c4 + 4) ^ 0x80808080u) : 0u;
            const uint32_t a3 = col + 16 < m.cols ? (__ldg(w + size_t(row + 8) * w_stride + c4 + 4) ^ 0x80808080u) : 0u;
            #pragma unroll
            for (int j = 0; j < expert_tile / 8; ++j) {
                const uint32_t b0 = x_col[j] ? __ldg(x_col[j] + (k << 3)) : 0u;
                const uint32_t b1 = x_col[j] ? __ldg(x_col[j] + (k << 3) + 4) : 0u;
                tqllm_dev::mma_s8(sums[j], a0, a1, a2, a3, b0, b1);
            }
        }
    } else {
        const WarpTileDecoder<Code> dec(lane);
        const uint32_t nt = uint32_t(m.rows) >> 4;
        const uint32_t kt_total = uint32_t(m.cols) >> 4;
        constexpr uint32_t tw = uint32_t(tile_words<Code>);
        const uint32_t * w_base = static_cast<const uint32_t *>(m.p);
        const size_t k_tile_stride = size_t(nt) * tw;
        const uint32_t row_tile = uint32_t(rb) >> 4;
        const bool aligned_k = (m.cols & 31) == 0;

        for (int k = 0; k < steps; ++k) {
            const uint32_t kt0 = uint32_t(k) << 1;
            const uint32_t * tile0 = w_base + (size_t(kt0) * nt + row_tile) * tw;
            uint32_t a0, a1, a2, a3;
            dec.decode_tile(tile0, lane, a0, a1);
            const bool has_hi = aligned_k || (kt0 + 1u < kt_total);
            dec.decode_tile(has_hi ? (tile0 + k_tile_stride) : tile0, lane, a2, a3);
            if (!has_hi) { a2 = 0u; a3 = 0u; }
            #pragma unroll
            for (int j = 0; j < expert_tile / 8; ++j) {
                const uint32_t b0 = x_col[j] ? __ldg(x_col[j] + (k << 3)) : 0u;
                const uint32_t b1 = x_col[j] ? __ldg(x_col[j] + (k << 3) + 4) : 0u;
                tqllm_dev::mma_s8(sums[j], a0, a1, a2, a3, b0, b1);
            }
        }
    }
}

__global__ void __launch_bounds__(256) fitq_expert_prefill_k(
    Mat gate, Mat up, int rows, A8ExpertRoutes routes, const int4 * __restrict__ tiles, const int * __restrict__ tile_count,
    A8Act gate_act, A8Act up_act, A8ExpertOutput gate_out, A8ExpertOutput up_out, bool bf16, bool shared) {
    const int tile_idx = int(blockIdx.x);
    if (tile_idx >= *tile_count) return;
    const int4 tile = tiles[tile_idx];
    const int slot = tile.x, first = tile.y, act_base = tile.z;
    const int count = min(expert_tile, min(routes.counts[slot], routes.list_stride) - first);
    if (count <= 0) return;

    const Mat & bank = blockIdx.z ? up : gate;
    const auto & h = slot_header(bank, slot);
    check_slot(h, rows, bank.cols, bank.layout);
    const auto m = slot_matrix(h, rows, bank.cols);
    const auto act = blockIdx.z ? up_act : gate_act;
    const auto out = blockIdx.z ? up_out : gate_out;
    const int row0 = int(blockIdx.y) * row_tile;
    if (row0 >= m.rows) return;

    __shared__ int assignments[expert_tile], inputs[expert_tile], totals[expert_tile];
    __shared__ float steps[expert_tile];
    __shared__ __align__(16) int dots_sm[ep_chunk * row_tile];  // 16 KB (reused across the 2 halves of 32 columns)

    if (threadIdx.x < expert_tile) {
        const int c = int(threadIdx.x);
        int a = 0, x = 0;
        if (c < count) {
            a = routes.assignments[size_t(slot) * routes.list_stride + first + c];
            x = shared ? a / routes.topk : act_base + c;
            int total = 0;
            if (h.code != 7) {
                const int ns = sum_stride(m.cols);
                const int * sptr = act.sum + size_t(x) * ns;
                for (int i = 0; i < ns; ++i) total += __ldg(sptr + i);
            }
            totals[c] = total;
            steps[c] = __fdiv_rn(__ldg(act.amax + x), 127.f);
        }
        assignments[c] = a;
        inputs[c] = x;
    }
    __syncthreads();

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int rb = row0 + int(warp) * 16;

    const int safe_rb = min(rb, m.rows - 16);
    int sums[expert_tile / 8][4] = {};
    switch (h.code) {
        case 0: grouped_mma_warp<0>(m, act, inputs, count, safe_rb, lane, sums); break;
        case 1: grouped_mma_warp<1>(m, act, inputs, count, safe_rb, lane, sums); break;
        case 2: grouped_mma_warp<2>(m, act, inputs, count, safe_rb, lane, sums); break;
        case 3: grouped_mma_warp<3>(m, act, inputs, count, safe_rb, lane, sums); break;
        case 4: grouped_mma_warp<4>(m, act, inputs, count, safe_rb, lane, sums); break;
        case 5: grouped_mma_warp<5>(m, act, inputs, count, safe_rb, lane, sums); break;
        case 6: grouped_mma_warp<6>(m, act, inputs, count, safe_rb, lane, sums); break;
        case 7: grouped_mma_warp<7>(m, act, inputs, count, safe_rb, lane, sums); break;
        default: asm("trap;"); return;
    }

    const int block = 1 << h.rot_out_log2;
    const float gain = rotation_gain(h.rot_out_log2);
    const auto * scale = static_cast<const __half *>(m.aux);
    const uint8_t * signs = out_signs(h);
    const int r0 = row0 + (int(lane) << 2);
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
    if (r0 + 3 < m.rows) load_scales4(scale, r0, sc);

    // Epilogue in halves of 32 columns, reusing dots_sm (16 KB) with register-shuffle FWHT-128.
    #pragma unroll
    for (int half = 0; half < expert_tile / ep_chunk; ++half) {
        const int c_off = half * ep_chunk;
        const int c_lim = min(ep_chunk, count - c_off);
        if (c_lim <= 0) break;
        if (half > 0) __syncthreads();
        if (rb < m.rows) {
            #pragma unroll
            for (int j = 0; j < ep_chunk / 8; ++j) {
                const int c = j * 8 + int(2u * t);
                const int local_r = int(warp) * 16 + int(g);
                int * dest = dots_sm + c * row_tile + local_r;
                if (c < c_lim) { dest[0] = sums[half * (ep_chunk / 8) + j][0]; dest[8] = sums[half * (ep_chunk / 8) + j][2]; }
                if (c + 1 < c_lim) { dest[row_tile] = sums[half * (ep_chunk / 8) + j][1]; dest[row_tile + 8] = sums[half * (ep_chunk / 8) + j][3]; }
            }
        }
        __syncthreads();

        const int c_iters = (c_lim + 7) >> 3;
        for (int it = 0; it < c_iters; ++it) {
            const int c = (it << 3) + int(warp);
            const bool c_ok = c < c_lim;
            const int safe_c = c_ok ? c : 0;
            const int cg = c_off + safe_c;
            const int assign = assignments[cg];
            const int total = totals[cg];
            const float step = steps[cg];
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (r0 + 3 < m.rows) {
                const int4 d4 = *reinterpret_cast<const int4 *>(dots_sm + safe_c * row_tile + (int(lane) << 2));
                if (c_ok && out.dots) *reinterpret_cast<int4 *>(out.dots + size_t(assign) * m.rows + r0) = d4;
                v[0] = __fmul_rn(scaled_dot(h, d4.x, total, step, sc[0]), gain);
                v[1] = __fmul_rn(scaled_dot(h, d4.y, total, step, sc[1]), gain);
                v[2] = __fmul_rn(scaled_dot(h, d4.z, total, step, sc[2]), gain);
                v[3] = __fmul_rn(scaled_dot(h, d4.w, total, step, sc[3]), gain);
            }
            if (block > 1) fwht_warp_le128(v[0], v[1], v[2], v[3], int(lane), block);
            if (c_ok && r0 + 3 < m.rows) {
                if (block > 1) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = signed_value(v[i], signs, r0 + i);
                }
                store_vec4(out.values, size_t(assign) * m.rows + r0, v, bf16);
            }
        }
    }
}

void check_shared_a8(const A8Act & shared) {
    if (shared.q && (!shared.amax || !shared.sum || (reinterpret_cast<uintptr_t>(shared.q) & 3u) ||
                     (reinterpret_cast<uintptr_t>(shared.amax) & 3u) || (reinterpret_cast<uintptr_t>(shared.sum) & 3u)))
        throw std::invalid_argument("FITQ experts: invalid or misaligned shared A8 activation");
}

void check_bank_mat(const Mat & bank, int expected_cols) {
    if (!bank.p || bank.cols != expected_cols || bank.cols <= 0 || (bank.cols & 15) != 0 || bank.cols > 8192 ||
        bank.layout == 0u || (bank.layout & 63u) != 0u || (reinterpret_cast<uintptr_t>(bank.p) & 15u) != 0u)
        throw std::invalid_argument("FITQ experts: invalid or misaligned bank descriptor");
}

void check_output_ptrs(const A8ExpertOutput & out, bool bf16) {
    const uintptr_t val_mask = bf16 ? 7u : 15u;
    if (!out.values || (reinterpret_cast<uintptr_t>(out.values) & val_mask) != 0u ||
        (out.dots && (reinterpret_cast<uintptr_t>(out.dots) & 15u) != 0u))
        throw std::invalid_argument("FITQ experts: null or misaligned output pointer");
}

template<class T>
void project(const Mat & gate, const Mat & up, int rows, const T * input, const A8ExpertRoutes & routes,
             A8ExpertOutput eg, A8ExpertOutput eu, bool bf16, bool per_assignment, cudaStream_t s,
             void * workspace, A8Act shared, void * extra_workspace) {
    if (routes.tokens == 0 || (routes.counts && routes.slot_count == 0)) return;
    if (rows <= 0 || (rows & 15) != 0 || routes.tokens < 0 || routes.topk <= 0 ||
        (!shared.q && !input) ||
        (routes.counts ? (!routes.assignments || routes.list_stride <= 0 || routes.slot_count < 0) : !routes.slots))
        throw std::invalid_argument("FITQ experts: invalid shape, routing, or input pointer");
    check_bank_mat(gate, gate.cols);
    if (up.p) check_bank_mat(up, gate.cols);
    check_output_ptrs(eg, bf16);
    if (up.p) check_output_ptrs(eu, bf16);
    if ((workspace && (reinterpret_cast<uintptr_t>(workspace) & 3u)) ||
        (extra_workspace && (reinterpret_cast<uintptr_t>(extra_workspace) & 15u)))
        throw std::invalid_argument("FITQ experts: misaligned workspace pointer");
    check_shared_a8(shared);
    require_fitq_mma();
    const int projections = up.p ? 2 : 1;
    const int a = routes.size(), cols = gate.cols;
    std::optional<Scratch> act_storage, extra_storage;
    auto g = shared, u = shared;

    if (routes.counts) {
        const int max_active = max_grouped_active(routes);
        if (max_active <= 0) return;
        const size_t need_extra = expert_extra_bytes(rows, cols, routes, up.p != nullptr);
        void * ex = extra_workspace ? extra_workspace : extra_storage.emplace(need_extra, s).as<char>();
        const int mt = max_grouped_tiles(routes);
        auto * counts_dev = static_cast<int *>(ex);
        auto * tiles_dev = reinterpret_cast<int4 *>(static_cast<char *>(ex) + 16);
        const size_t assign_off = (16 + size_t(mt) * sizeof(int4) + 15u) & ~size_t(15);
        auto * active_dev = !shared.q ? reinterpret_cast<int2 *>(static_cast<char *>(ex) + assign_off) : nullptr;
        check_cuda(cudaMemsetAsync(counts_dev, 0, 2 * sizeof(int), s));
        fitq_build_tiles_k<<<(routes.slot_count + 255) / 256, 256, 0, s>>>(
            routes, tiles_dev, counts_dev, active_dev, counts_dev + 1);
        check_cuda(cudaGetLastError());

        if (!shared.q) {
            const size_t act_bytes = expert_a8_bytes(cols, max_active, false);
            if (!workspace) workspace = act_storage.emplace(projections * act_bytes, s).as<int8_t>();
            g = expert_a8_view(workspace, cols, max_active);
            if (up.p) u = expert_a8_view(static_cast<char *>(workspace) + act_bytes, cols, max_active);
            fitq_expert_act_compact_k<<<dim3(max_active, 1, projections), 256, size_t(cols) * sizeof(float), s>>>(
                gate, up, rows, input, active_dev, counts_dev + 1, routes.topk, per_assignment, g, u);
            check_cuda(cudaGetLastError());
        }
        const dim3 grid(mt, (rows + row_tile - 1) / row_tile, projections);
        fitq_expert_prefill_k<<<grid, 256, 0, s>>>(
            gate, up, rows, routes, tiles_dev, counts_dev, g, u, eg, eu, bf16, shared.q != nullptr);
        check_cuda(cudaGetLastError());
    } else {
        if (!shared.q) {
            const size_t act_bytes = expert_a8_bytes(cols, a, false);
            if (!workspace) workspace = act_storage.emplace(projections * act_bytes, s).as<int8_t>();
            g = expert_a8_view(workspace, cols, a);
            if (up.p) u = expert_a8_view(static_cast<char *>(workspace) + act_bytes, cols, a);
            fitq_expert_act_flat_k<<<dim3(a, 1, projections), 256, size_t(cols) * sizeof(float), s>>>(
                gate, up, rows, input, routes, per_assignment, g, u);
            check_cuda(cudaGetLastError());
        }
        const int splits = decode_splits(rows, cols, a, projections);
        const size_t dots_bytes = size_t(projections) * splits * a * rows * sizeof(int);
        int * dots_buf = extra_workspace ? static_cast<int *>(extra_workspace)
                                         : extra_storage.emplace(dots_bytes, s).as<int>();
        if (routes.dedup && routes.dedup_groups > 0) {
            const dim3 dot_grid(routes.dedup_groups, (rows + 31) / 32, projections * splits);
            fitq_expert_dot_dedup_k<<<dot_grid, 256, 0, s>>>(
                gate, up, rows, routes, g, u, dots_buf, splits, shared.q != nullptr);
        } else {
            const dim3 dot_grid(a, (rows + 31) / 32, projections * splits);
            fitq_expert_dot_decode_k<<<dot_grid, 256, 0, s>>>(
                gate, up, rows, routes, g, u, dots_buf, splits, shared.q != nullptr);
        }
        check_cuda(cudaGetLastError());
        const dim3 ep_grid(a, (rows + row_tile - 1) / row_tile, projections);
        fitq_expert_epilogue_decode_k<<<ep_grid, 32, 0, s>>>(
            gate, up, rows, routes, g, u, dots_buf, eg, eu, splits, bf16, shared.q != nullptr);
        check_cuda(cudaGetLastError());
    }

    if (extra_storage) extra_storage->release();
    if (act_storage) act_storage->release();
}

} // namespace

size_t expert_a8_bytes(int cols, int assignments, bool paired) {
    return size_t(assignments) * (act_stride(cols) + sizeof(float) + sum_stride(cols) * sizeof(int)) * (paired ? 2 : 1);
}

size_t expert_extra_bytes(int rows, int cols, const A8ExpertRoutes & routes, bool paired) {
    if (rows <= 0 || cols <= 0 || routes.tokens <= 0 || routes.topk <= 0) return 0;
    const int projections = paired ? 2 : 1;
    if (routes.counts) {
        if (routes.slot_count <= 0 || routes.list_stride <= 0) return 0;
        const int max_active = max_grouped_active(routes);
        if (max_active <= 0) return 0;
        const int mt = max_grouped_tiles(routes);
        const size_t assign_off = (16 + size_t(mt) * sizeof(int4) + 15u) & ~size_t(15);
        return assign_off + size_t(max_active) * sizeof(int2);
    }
    const int64_t a = int64_t(routes.tokens) * routes.topk;
    const int64_t per = int64_t((rows + 31) / 32) * projections;
    int64_t worst = a;
    if (cols >= 1024 && per > 0) {
        const int64_t max_split2 = std::min<int64_t>(a, 512 / per);
        worst = std::max(worst, 2 * max_split2);
    }
    return size_t(projections) * size_t(worst) * size_t(rows) * sizeof(int);
}

A8Act expert_a8_view(void * workspace, int cols, int rows) {
    auto * q = static_cast<int8_t *>(workspace);
    auto * peak = q + size_t(rows) * act_stride(cols);
    return {q, reinterpret_cast<float *>(peak), reinterpret_cast<int *>(peak + rows * sizeof(float))};
}

void expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const A8ExpertRoutes & routes,
                      A8ExpertOutput eg, A8ExpertOutput eu, bool bf16, cudaStream_t s, void * workspace, A8Act shared,
                      void * extra_workspace) {
    project(g, u, rows, x, routes, eg, eu, bf16, false, s, workspace, shared, extra_workspace);
}

void expert_down_a8(const Mat & d, int rows, const __half * x, const A8ExpertRoutes & routes,
                    A8ExpertOutput ed, bool bf16, cudaStream_t s, void * workspace, void * extra_workspace) {
    project(d, {}, rows, x, routes, ed, {}, bf16, true, s, workspace, {}, extra_workspace);
}

void expert_moe_a8_fused(const Mat & g, const Mat & u, const Mat & d, int ff, int hidden, const float * x,
                         const A8ExpertRoutes & routes, __nv_bfloat16 * ed, cudaStream_t s, void * gate_ws,
                         void * down_ws, A8Act shared, void * extra_ws) {
    if (routes.tokens == 0) return;
    if (routes.counts) throw std::invalid_argument("FITQ fused MoE does not accept grouped routes (counts must be null)");
    if (routes.tokens < 0 || routes.topk <= 0 || !routes.slots || (!shared.q && !x) || !ed)
        throw std::invalid_argument("FITQ fused MoE: invalid routing or buffer pointer");
    if ((reinterpret_cast<uintptr_t>(ed) & 7u) != 0u)
        throw std::invalid_argument("FITQ fused MoE: misaligned output pointer");
    if ((gate_ws && (reinterpret_cast<uintptr_t>(gate_ws) & 3u)) ||
        (down_ws && (reinterpret_cast<uintptr_t>(down_ws) & 3u)) ||
        (extra_ws && (reinterpret_cast<uintptr_t>(extra_ws) & 15u)))
        throw std::invalid_argument("FITQ fused MoE: misaligned workspace pointer");
    check_shared_a8(shared);
    if (ff < 128 || ff % 128 != 0 || ff > 4096 || hidden <= 0 || hidden % 16 != 0 || hidden > 8192)
        throw std::invalid_argument("FITQ fused MoE requires 128 <= ff <= 4096 (multiple of 128) and 16 <= hidden <= 8192 (multiple of 16)");
    check_bank_mat(g, hidden);
    check_bank_mat(u, hidden);
    check_bank_mat(d, ff);
    require_fitq_mma();
    const int a = routes.size();
    std::optional<Scratch> gate_storage, down_storage, extra_storage;
    auto ga = shared, ua = shared;
    if (!shared.q) {
        const size_t act_bytes = expert_a8_bytes(hidden, a, false);
        if (!gate_ws) gate_ws = gate_storage.emplace(2 * act_bytes, s).as<char>();
        ga = expert_a8_view(gate_ws, hidden, a);
        ua = expert_a8_view(static_cast<char *>(gate_ws) + act_bytes, hidden, a);
        fitq_expert_act_flat_k<<<dim3(a, 1, 2), 256, size_t(hidden) * sizeof(float), s>>>(
            g, u, ff, x, routes, false, ga, ua);
        check_cuda(cudaGetLastError());
    }
    const int splits_gu = decode_splits(ff, hidden, a, 2);
    const int splits_dn = decode_splits(hidden, ff, a, 1);
    const size_t dots_bytes = std::max(size_t(2) * splits_gu * a * ff, size_t(splits_dn) * a * hidden) * sizeof(int);
    int * dots_buf = extra_ws ? static_cast<int *>(extra_ws) : extra_storage.emplace(dots_bytes, s).as<int>();
    if (routes.dedup && routes.dedup_groups > 0) {
        const dim3 dot_grid(routes.dedup_groups, (ff + 31) / 32, 2 * splits_gu);
        fitq_expert_dot_dedup_k<<<dot_grid, 256, 0, s>>>(g, u, ff, routes, ga, ua, dots_buf, splits_gu, shared.q != nullptr);
    } else {
        const dim3 dot_grid(a, (ff + 31) / 32, 2 * splits_gu);
        fitq_expert_dot_decode_k<<<dot_grid, 256, 0, s>>>(g, u, ff, routes, ga, ua, dots_buf, splits_gu, shared.q != nullptr);
    }
    check_cuda(cudaGetLastError());

    if (!down_ws) down_ws = down_storage.emplace(expert_a8_bytes(ff, a, false), s).as<char>();
    const A8Act da = expert_a8_view(down_ws, ff, a);
    const int threads = (ff / 128) * 32;
    fitq_expert_epilogue_swiglu_act_k<<<a, threads, size_t(ff) * sizeof(float), s>>>(
        g, u, d, ff, hidden, routes, ga, ua, dots_buf, da, splits_gu, shared.q != nullptr);
    check_cuda(cudaGetLastError());

    if (routes.dedup && routes.dedup_groups > 0) {
        const dim3 dot_grid(routes.dedup_groups, (hidden + 31) / 32, splits_dn);
        fitq_expert_dot_dedup_k<<<dot_grid, 256, 0, s>>>(d, {}, hidden, routes, da, da, dots_buf, splits_dn, false);
    } else {
        const dim3 dot_grid(a, (hidden + 31) / 32, splits_dn);
        fitq_expert_dot_decode_k<<<dot_grid, 256, 0, s>>>(d, {}, hidden, routes, da, da, dots_buf, splits_dn, false);
    }
    check_cuda(cudaGetLastError());

    const dim3 ep_grid(a, (hidden + row_tile - 1) / row_tile, 1);
    fitq_expert_epilogue_decode_k<<<ep_grid, 32, 0, s>>>(d, {}, hidden, routes, da, da, dots_buf, {ed}, {}, splits_dn, true, false);
    check_cuda(cudaGetLastError());

    if (extra_storage) extra_storage->release();
    if (down_storage) down_storage->release();
    if (gate_storage) gate_storage->release();
}

void expert_project_h(const Mat & m, int rows, const __half * x, const A8ExpertRoutes & routes,
                      __nv_bfloat16 * y, bool per_assignment, cudaStream_t s) {
    project(m, {}, rows, x, routes, {y}, {}, true, per_assignment, s, nullptr, {}, nullptr);
}

} // namespace tqllm::fitq
