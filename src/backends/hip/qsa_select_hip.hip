// Native AMD ROCm/HIP wave32 QSA selection pipeline (qsa_select.cuh) for RDNA3 / RDNA4 (gfx11xx / gfx12xx):
//   - Indexer scoring: generic + fixed 4x128 wave32 butterfly-fold FP32 kernels and native wave32 residual-split
//     FP16 WMMA score_bits_wmma_k (64x32 tiles, 51 KiB static LDS, coalesced direct writes).
//   - Zero-CUB 256-thread (11,11,10)-bit radix top-k (single-CTA + 16-way split/merge) via radix_topk.cuh.
//   - Zero-CUB exact 8-pass 8-bit LSD descending uint64 radix sort (single & segmented) for QsaSelector / full().
//   - QsaBatchScratch, QsaSelector, and QsaIndexer (select, select_batch, select_batch_dpos, select_batch_tree_dpos).
#include "qsa_select.cuh"
#include "qsa_rules.hpp"
#include "debug.hpp"
#include "hip_device.cuh"
#include "hip_wmma.cuh"
#include "norm_rope.cuh"
#include "radix_topk.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm_cuda {
namespace {

namespace wmma = tqllm_hip::wmma;
using tqllm_hip::check_hip;
using tqllm_hip::check_launch;
using tqllm_hip::kWave32Mask;
using tqllm_hip::shfl;
using tqllm_hip::shfl_down;
using tqllm_hip::shfl_up;
using tqllm_hip::shfl_xor;

void ck(cudaError_t e, int line = __builtin_LINE()) {
    check_hip(e, "qsa_select_hip", line);
}

__device__ __forceinline__ uint64_t pack_score_key(uint32_t score_bits, int block_idx) {
    return (uint64_t(score_bits) << 32) | uint32_t(~uint32_t(block_idx));
}

__device__ __forceinline__ void warp_append_key(bool pred, uint32_t bits, int idx, int lane,
                                                int & counter, uint64_t * dst) {
    const uint32_t m = __ballot_sync(kWave32Mask, pred);
    if (!m) return;
    int wb = 0;
    if (lane == 0) wb = atomicAdd(&counter, __popc(m));
    wb = shfl(kWave32Mask, wb, 0);
    if (pred) dst[wb + __popc(m & ((1u << lane) - 1u))] = pack_score_key(bits, idx);
}

template <int OFF, int N>
__device__ __forceinline__ void butterfly_fold(float (&a)[16], int lane) {
    const bool upper = (lane & OFF) != 0;
#pragma unroll
    for (int j = 0; j < N / 2; ++j) {
        const float mine = upper ? a[j + N / 2] : a[j];
        const float send = upper ? a[j] : a[j + N / 2];
        a[j] = mine + shfl_xor(kWave32Mask, send, OFF);
    }
    if constexpr (OFF > 2) butterfly_fold<OFF / 2, N / 2>(a, lane);
}

// ---- Zero-CUB exact 8-pass 8-bit LSD descending uint64 radix sort (single & segmented) ----
constexpr int kSortTile = 1024;  // 256 threads x 4 chunks of 256

size_t align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

size_t radix_sort_u64_temp_bytes(int segments, int seg_len) {
    if (segments <= 0 || seg_len <= 0) return 0u;
    const size_t num_tiles = size_t((seg_len + kSortTile - 1) / kSortTile);
    const size_t tmp_keys = align16(size_t(segments) * size_t(seg_len) * sizeof(uint64_t));
    const size_t tile_hist = size_t(segments) * 256u * num_tiles * sizeof(uint32_t);
    return tmp_keys + tile_hist;
}

__global__ void __launch_bounds__(256) radix8_hist_k(
    const uint64_t * __restrict__ src, uint32_t * __restrict__ tile_hist,
    int segments, int seg_len, int num_tiles, int shift
) {
    __shared__ uint32_t s_hist[256];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int tile = int(blockIdx.x);
    const int tile_base = tile * kSortTile;
    for (int seg = int(blockIdx.y); seg < segments; seg += int(gridDim.y)) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint64_t * seg_src = src + int64_t(seg) * seg_len;
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int idx = tile_base + chunk * 256 + tid;
            const bool valid = idx < seg_len;
            const uint32_t b = valid ? (255u - uint32_t((seg_src[idx] >> shift) & 0xFFull)) : 0u;
            common::radix_hist_bin_warp(valid, b, lane, s_hist);
        }
        __syncthreads();
        tile_hist[(int64_t(seg) * 256 + tid) * num_tiles + tile] = s_hist[tid];
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) radix8_scan_seg_k(uint32_t * __restrict__ hist, int num_tiles) {
    __shared__ uint32_t warp_tot[8];
    const int seg = int(blockIdx.x);
    const int M = 256 * num_tiles;
    uint32_t * row = hist + int64_t(seg) * M;
    uint32_t carry = 0u;
    for (int base = 0; base < M; base += 256) {
        const int i = base + int(threadIdx.x);
        const uint32_t v = row[i];
        uint32_t excl = 0u;
        const uint32_t total = common::block_excl_scan_u32<256>(v, warp_tot, excl);
        row[i] = carry + excl;
        carry += total;
    }
}

__global__ void __launch_bounds__(256) radix8_scatter_k(
    const uint64_t * __restrict__ src, uint64_t * __restrict__ dst,
    const uint32_t * __restrict__ tile_off,
    int segments, int seg_len, int num_tiles, int shift
) {
    alignas(8) __shared__ uint8_t s_wcnt[256][8];
    __shared__ uint32_t s_base[256];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = int(blockIdx.x);
    const int tile_base = tile * kSortTile;
    for (int seg = int(blockIdx.y); seg < segments; seg += int(gridDim.y)) {
        const uint64_t * seg_src = src + int64_t(seg) * seg_len;
        uint64_t * seg_dst = dst + int64_t(seg) * seg_len;
        s_base[tid] = tile_off[(int64_t(seg) * 256 + tid) * num_tiles + tile];
#pragma unroll 1
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int idx = tile_base + chunk * 256 + tid;
            const bool valid = idx < seg_len;
            const uint64_t key = valid ? seg_src[idx] : 0ull;
            const uint32_t b = valid ? (255u - uint32_t((key >> shift) & 0xFFull)) : 0u;
            *reinterpret_cast<uint2 *>(s_wcnt[tid]) = make_uint2(0u, 0u);
            __syncthreads();
            uint32_t lane_rank = 0u;
            const uint32_t active = __ballot_sync(kWave32Mask, valid);
            if (valid) {
                const uint32_t peers = __match_any_sync(active, b);
                lane_rank = uint32_t(__popc(peers & ((1u << lane) - 1u)));
                if (lane_rank == 0u) s_wcnt[b][warp] = uint8_t(__popc(peers));
            }
            __syncthreads();
            uint32_t sum = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = s_wcnt[tid][w];
                s_wcnt[tid][w] = uint8_t(sum);
                sum += c;
            }
            const uint32_t next_base = s_base[tid] + sum;
            __syncthreads();
            if (valid) {
                const uint32_t dst_idx = s_base[b] + uint32_t(s_wcnt[b][warp]) + lane_rank;
                seg_dst[dst_idx] = key;
            }
            __syncthreads();
            s_base[tid] = next_base;
        }
    }
}

void radix_sort_u64_desc(const uint64_t * in, uint64_t * out, int segments, int seg_len,
                         void * temp, size_t temp_bytes, cudaStream_t stream) {
    if (segments <= 0 || seg_len <= 0) return;
    const size_t needed = radix_sort_u64_temp_bytes(segments, seg_len);
    if (!temp || needed > temp_bytes) {
        throw std::runtime_error("QSA radix sort: scratch is too small");
    }
    const int num_tiles = (seg_len + kSortTile - 1) / kSortTile;
    const size_t tmp_keys_bytes = align16(size_t(segments) * size_t(seg_len) * sizeof(uint64_t));
    auto * tmp_keys = static_cast<uint64_t *>(temp);
    auto * tile_hist = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(temp) + tmp_keys_bytes);
    const unsigned gy = unsigned(std::min(segments, 65535));
    for (int pass = 0; pass < 8; ++pass) {
        const int shift = pass * 8;
        const uint64_t * src = (pass == 0) ? in : ((pass & 1) ? tmp_keys : out);
        uint64_t * dst = (pass & 1) ? out : tmp_keys;
        radix8_hist_k<<<dim3(unsigned(num_tiles), gy), 256, 0, stream>>>(
            src, tile_hist, segments, seg_len, num_tiles, shift);
        radix8_scan_seg_k<<<unsigned(segments), 256, 0, stream>>>(tile_hist, num_tiles);
        radix8_scatter_k<<<dim3(unsigned(num_tiles), gy), 256, 0, stream>>>(
            src, dst, tile_hist, segments, seg_len, num_tiles, shift);
    }
    check_launch("radix_sort_u64_desc");
}

// ---- Scoring, query norm/RoPE, and selection expansion ----
__device__ __forceinline__ float score_block_warp(const float * pooled_keys, const float * q,
                                                  int block, int heads, int dim, int lane) {
    float total = 0.f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.f;
        for (int d = lane; d < dim; d += 32) {
            dot = fmaf(pooled_keys[int64_t(block) * dim + d], q[int64_t(h) * dim + d], dot);
        }
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) dot += shfl_down(kWave32Mask, dot, delta);
        if (lane == 0) total += fmaxf(dot, 0.f);
    }
    return total;
}

__global__ void __launch_bounds__(256) pack_scores(const float * scores, uint64_t * keys, int blocks) {
    const int b = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= blocks) return;
    const float score = scores[b] == 0.f ? 0.f : scores[b];
    keys[b] = pack_score_key(__float_as_uint(score), b);
}

__global__ void __launch_bounds__(128) score_blocks(const float * pooled_keys, const float * query, float * scores,
                                                    int blocks, int heads, int dim) {
    const int block = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (block >= blocks) return;
    const int lane = int(threadIdx.x);
    const float total = score_block_warp(pooled_keys, query, block, heads, dim, lane);
    if (lane == 0) scores[block] = total;
}

__global__ void __launch_bounds__(128) score_pack_batch(
    const float * pooled_keys, const float * query, uint64_t * keys,
    int blocks, int first_position, int ratio, int heads, int dim
) {
    const int block = int(blockIdx.x) * 4 + int(threadIdx.y), t = int(blockIdx.y);
    if (block >= blocks) return;
    uint64_t * out = keys + int64_t(t) * blocks;
    if (block >= (first_position + t + 1) / ratio) {
        if (threadIdx.x == 0u) out[block] = 0ull;
        return;
    }
    const int lane = int(threadIdx.x);
    const float total = score_block_warp(pooled_keys, query + int64_t(t) * heads * dim, block, heads, dim, lane);
    if (lane == 0) {
        const float score = total == 0.f ? 0.f : total;
        out[block] = pack_score_key(__float_as_uint(score), block);
    }
}

struct QsaPosSrc {
    int fp;
    const int * dp;
    __device__ __forceinline__ int get() const { return dp ? *dp : fp; }
};

template <bool Pack64, int RB, int QT, int W, class OutT>
__global__ void __launch_bounds__(32 * W) score_4x128_k(
    const float * pooled_keys, const float * query, OutT * scores_out,
    int blocks, int tokens, QsaPosSrc pos_src, int ratio, bool committed_only = false
) {
    constexpr int H = 4, DIM = 128, J = DIM / 32;
    static_assert(RB == 4, "lane mapping below assumes 16 values per lane");
    __shared__ float4 qs[QT][H][32];
    const int lane = int(threadIdx.x), t0 = int(blockIdx.y) * QT;
    const int block0 = (int(blockIdx.x) * W + int(threadIdx.y)) * RB;
    const int first_position = pos_src.get();
    const int active_blocks = (!Pack64 && pos_src.dp)
        ? min(blocks, committed_only ? (first_position / ratio) : ((first_position + tokens) / ratio))
        : blocks;
    const int nq = min(QT, tokens - t0);
    for (int i = int(threadIdx.y) * 32 + lane; i < nq * H * 32; i += 32 * W) {
        const int qi = i / (H * 32), h = (i / 32) % H, m = i % 32;
        const float4 v = reinterpret_cast<const float4 *>(query + int64_t(t0 + qi) * H * DIM + h * DIM)[m];
        float * dst = reinterpret_cast<float *>(&qs[qi][h][0]);
        dst[((4 * m) % 32) * 4 + (4 * m) / 32] = v.x;
        dst[((4 * m + 1) % 32) * 4 + (4 * m + 1) / 32] = v.y;
        dst[((4 * m + 2) % 32) * 4 + (4 * m + 2) / 32] = v.z;
        dst[((4 * m + 3) % 32) * 4 + (4 * m + 3) / 32] = v.w;
    }
    __syncthreads();
    if (block0 >= active_blocks) return;
    float kv[RB][J];
#pragma unroll
    for (int b = 0; b < RB; ++b) {
        const float * k = pooled_keys + int64_t(min(block0 + b, active_blocks - 1)) * DIM;
#pragma unroll
        for (int j = 0; j < J; ++j) kv[b][j] = k[lane + 32 * j];
    }
    const int ob = block0 + (((lane >> 4) << 1) | ((lane >> 3) & 1));
    int complete = (first_position + t0 + 1) / ratio, rem = (first_position + t0 + 1) % ratio;
#pragma unroll 1
    for (int qi = 0; qi < QT; ++qi, complete += (++rem == ratio ? (rem = 0, 1) : 0)) {
        const int t = t0 + qi;
        if (t >= tokens) return;
        OutT * out = scores_out + int64_t(t) * blocks;
        if (block0 >= complete) {
            if constexpr (Pack64) {
                if ((lane & 7) == 0 && ob < blocks) out[ob] = 0ull;
            }
            continue;
        }
        float a[RB * H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float4 q4 = qs[qi][h][lane];
            const float qr[J] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int b = 0; b < RB; ++b) {
                float dot = 0.f;
#pragma unroll
                for (int j = 0; j < J; ++j) dot = fmaf(kv[b][j], qr[j], dot);
                a[b * H + h] = dot;
            }
        }
        butterfly_fold<16, RB * H>(a, lane);
        const float dot = a[0] + shfl_xor(kWave32Mask, a[0], 1);
        const float d1 = shfl_down(kWave32Mask, dot, 2);
        const float d2 = shfl_down(kWave32Mask, dot, 4);
        const float d3 = shfl_down(kWave32Mask, dot, 6);
        if ((lane & 7) == 0 && ob < active_blocks) {
            if (ob >= complete) {
                if constexpr (Pack64) out[ob] = 0ull;
                continue;
            }
            float total = 0.f;
            total += fmaxf(dot, 0.f);
            total += fmaxf(d1, 0.f);
            total += fmaxf(d2, 0.f);
            total += fmaxf(d3, 0.f);
            const uint32_t bits = __float_as_uint(total == 0.f ? 0.f : total);
            if constexpr (Pack64) out[ob] = pack_score_key(bits, ob);
            else out[ob] = bits;
        }
    }
}

__global__ void __launch_bounds__(256) qsa_query_norm_rope_dpos_k(
    const float * x, const float * weight, float * out, const float2 * tab,
    const int * d_pos, int rows, int heads, int dim, int rotary, float eps,
    const int * d_dep = nullptr
) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const int head = row % heads, token = row / heads, pos = *d_pos;
    const int tok_off = d_dep ? d_dep[token] : token;
    const float * src = x + (int64_t(token) * heads + head) * dim;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
#pragma unroll
    for (int step = 16; step; step >>= 1) ss += shfl_xor(kWave32Mask, ss, step);
    const float inv = rsqrtf(ss / float(dim) + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float v = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab[int64_t(pos + tok_off) * half + d % half];
            const int od = d < half ? d + half : d - half;
            const float other = __fmul_rn(__fmul_rn(src[od], inv), weight[od]);
            v = d < half ? v * cs.x - other * cs.y : v * cs.x + other * cs.y;
        }
        out[int64_t(row) * dim + d] = v;
    }
}

__global__ void __launch_bounds__(256) expand_selection_batch(
    const uint64_t * sorted, int32_t * positions, uint8_t * valid,
    int width, int sorted_stride, int max_blocks, QsaPosSrc pos_src, int ratio,
    const int * d_dep = nullptr, const int * d_par = nullptr
) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x), t = int(blockIdx.y);
    __shared__ int path[16];
    if (d_par && threadIdx.x == 0u) {
        int tmp[16], plen = 0;
        for (int a = t; a >= 0 && plen < 16; a = d_par[a]) tmp[plen++] = a;
        for (int k = 0; k < plen; ++k) path[k] = tmp[plen - 1 - k];
    }
    if (d_par) __syncthreads();
    if (i >= width) return;
    const int pos0 = pos_src.get();
    const int query_position = pos0 + (d_dep ? d_dep[t] : t);
    const int qlen = max(0, query_position + 1);
    const int full_complete = qlen / ratio;
    const int tail = qlen % ratio;
    const int max_sorted = sorted_stride > 0 ? min(max_blocks, sorted_stride) : max_blocks;
    const int complete = min(full_complete, max(0, max_sorted));
    auto map_pos = [&](int lp) { return (!d_par || lp < pos0) ? lp : (pos0 + path[lp - pos0]); };
    sorted += int64_t(t) * sorted_stride;
    positions += int64_t(t) * width;
    valid += int64_t(t) * width;
    if (i < tail) {
        positions[i] = map_pos(full_complete * ratio + i);
        valid[i] = 1;
        return;
    }
    const int rank = i - tail;
    if (rank < complete * ratio) {
        const int block = int(~uint32_t(sorted[rank / ratio]));
        positions[i] = map_pos(block * ratio + rank % ratio);
        valid[i] = 1;
        return;
    }
    positions[i] = d_par ? (pos0 + 16) : (query_position + 1 + rank - complete * ratio);
    valid[i] = 0;
}

constexpr int kTopkCap = 1024, kTopkWide = 2048;

// Residual-split FP16 WMMA indexer scoring: 64 queries x 32 blocks per 256-thread CTA (8 waves: 4 Q-tiles x 2 B-tiles).
// Static LDS: (2 * 32 + 2 * 64) * 136 * 2 B = 52,224 B (51 KiB <= 64 KiB RDNA3/RDNA4 limit), 0% bank conflicts.
// Operand A = Q (a_row = out_a_idx), Operand B = K (b_row = lane & 15) -> coalesced global writes, zero output LDS.
constexpr int kTcQ = 64, kTcB = 32, kTcLd = 136;

__device__ __forceinline__ void split_rows_to_lds(
    const float * __restrict__ src, int64_t stride, int rows, int valid,
    uint16_t * __restrict__ hi, uint16_t * __restrict__ lo
) {
    for (int i = int(threadIdx.x); i < rows * 32; i += 256) {
        const int r = i >> 5, c = (i & 31) << 2;
        const float4 v = (r < valid) ? *reinterpret_cast<const float4 *>(src + int64_t(r) * stride + c)
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint2 hv, lv;
        wmma::split4_f32_to_f16_pair(v, hv, lv);
        *reinterpret_cast<uint2 *>(hi + r * kTcLd + c) = hv;
        *reinterpret_cast<uint2 *>(lo + r * kTcLd + c) = lv;
    }
}

__global__ void __launch_bounds__(256) score_bits_wmma_k(
    const float * __restrict__ pooled_keys, const float * __restrict__ query, uint32_t * __restrict__ scores,
    int blocks, int tokens, int first_position, int ratio
) {
    constexpr int H = 4, DIM = 128;
    alignas(16) __shared__ uint16_t kh[kTcB][kTcLd];
    alignas(16) __shared__ uint16_t kl[kTcB][kTcLd];
    alignas(16) __shared__ uint16_t qh[kTcQ][kTcLd];
    alignas(16) __shared__ uint16_t ql[kTcQ][kTcLd];

    const int t0 = int(blockIdx.y) * kTcQ;
    const int n0 = int(blockIdx.x) * kTcB;
    const int last = min(tokens, t0 + kTcQ) - 1;
    if (last < t0 || n0 >= min(blocks, (first_position + last + 1) / ratio)) return;

    split_rows_to_lds(pooled_keys + int64_t(n0) * DIM, DIM, kTcB, min(kTcB, blocks - n0), &kh[0][0], &kl[0][0]);

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const int wq = int(warp >> 1);
    const int wb = int(warp & 1u);
    const int q_row = wq * 16 + int(lane & 15u);
    const int k_row = wb * 16 + int(lane & 15u);

    wmma::F32Acc total = wmma::zero_f32();
#pragma unroll 1
    for (int h = 0; h < H; ++h) {
        __syncthreads();
        split_rows_to_lds(query + int64_t(t0) * H * DIM + h * DIM, H * DIM, kTcQ, min(kTcQ, tokens - t0),
                          &qh[0][0], &ql[0][0]);
        __syncthreads();
        wmma::F32Acc acc = wmma::zero_f32();
#pragma unroll
        for (int kk = 0; kk < DIM; kk += 16) {
            const wmma::F16Frag ah = wmma::load_f16_frag_row(&qh[q_row][kk], lane);
            const wmma::F16Frag al = wmma::load_f16_frag_row(&ql[q_row][kk], lane);
            const wmma::F16Frag bh = wmma::load_f16_frag_row(&kh[k_row][kk], lane);
            const wmma::F16Frag bl = wmma::load_f16_frag_row(&kl[k_row][kk], lane);
            acc = wmma::mma_f16(al, bh, acc);
            acc = wmma::mma_f16(ah, bl, acc);
            acc = wmma::mma_f16(ah, bh, acc);
        }
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) total[i] += fmaxf(acc[i], 0.0f);
    }

    const int b = n0 + wb * 16 + wmma::out_b_idx(lane);
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int t = t0 + wq * 16 + wmma::out_a_idx(lane, i);
        if (t < tokens && b < blocks && b < (first_position + t + 1) / ratio) {
            const float v = total[i];
            scores[int64_t(t) * blocks + b] = __float_as_uint(v == 0.0f ? 0.0f : v);
        }
    }
}

// ---- Zero-CUB 256-thread (11,11,10)-bit radix top-k + 16-way split/merge ----
constexpr int kTopkSplits = kQsaTopkSplits;

__device__ __forceinline__ uint4 select_cached_s4(bool reg_cached,
                                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                                                  const uint4 * s4, int i4) {
    if (reg_cached) {
        const bool lo = i4 < 256;
        return make_uint4(lo ? a0 : b0, lo ? a1 : b1, lo ? a2 : b2, lo ? a3 : b3);
    }
    return s4[i4];
}

template <int CAP>
__device__ __forceinline__ void topk_bits_range(const uint32_t * scores, int len, int base_offset,
                                                int need, uint64_t * out) {
    const int tid = int(threadIdx.x), lane = tid & 31;
    if (need <= 0 || len <= 0) return;
    __shared__ uint32_t warp_tot[8];
    alignas(8) __shared__ unsigned hist[2048];
    __shared__ uint32_t prefix_s, remain_s;
    __shared__ int count_s, eq_count_s;
    __shared__ uint64_t buf[CAP];
    const bool aligned4 = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
    const int n4 = aligned4 ? (len >> 2) : 0;
    const int tail_start = n4 * 4;
    const uint4 * s4 = reinterpret_cast<const uint4 *>(scores);
    const bool reg_cached = aligned4 && n4 <= 512;
    uint32_t r0x = 0u, r0y = 0u, r0z = 0u, r0w = 0u;
    uint32_t r1x = 0u, r1y = 0u, r1z = 0u, r1w = 0u;
    if (reg_cached && tid < n4) {
        const uint4 t0 = s4[tid];
        r0x = t0.x; r0y = t0.y; r0z = t0.z; r0w = t0.w;
    }
    if (reg_cached && tid + 256 < n4) {
        const uint4 t1 = s4[tid + 256];
        r1x = t1.x; r1y = t1.y; r1z = t1.z; r1w = t1.w;
    }
    uint32_t prefix = 0u, mask = 0u;
    int remain = need;
    bool fast2 = false;
#pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        const int shift = (p == 0) ? 21 : (p == 1 ? 10 : 0);
        const int bcnt = (p == 2) ? 10 : 11;
        const uint32_t bm = (1u << bcnt) - 1u;
        const int nb = int(bm) + 1;
        for (int i = tid; i < nb; i += 256) hist[i] = 0u;
        __syncthreads();
        if (aligned4) {
            const int n4_pad = (n4 + 255) & ~255;
            for (int i4 = tid; i4 < n4_pad; i4 += 256) {
                const bool ok4 = i4 < n4;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (ok4) v = select_cached_s4(reg_cached, r0x, r0y, r0z, r0w, r1x, r1y, r1z, r1w, s4, i4);
                const uint32_t ks[4] = {v.x, v.y, v.z, v.w};
                if (p == 0 || __any_sync(kWave32Mask, ok4 && (((ks[0] & mask) == prefix) || ((ks[1] & mask) == prefix) ||
                                                              ((ks[2] & mask) == prefix) || ((ks[3] & mask) == prefix)))) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        common::radix_hist_bin_warp(ok4 && (ks[q] & mask) == prefix, (ks[q] >> shift) & bm, lane, hist);
                    }
                }
            }
        }
        for (int i = tail_start + tid; i < ((len - tail_start + 255) & ~255) + tail_start; i += 256) {
            const bool ok = i < len;
            const uint32_t k = ok ? scores[i] : 0u;
            common::radix_hist_bin_warp(ok && (k & mask) == prefix, (k >> shift) & bm, lane, hist);
        }
        __syncthreads();
        if (p == 2) {
            (void) common::radix_reduce_bins_256<1024>(hist, 0, prefix, uint32_t(remain), warp_tot, prefix_s, remain_s);
        } else {
            (void) common::radix_reduce_bins_256<2048>(hist, shift, prefix, uint32_t(remain), warp_tot, prefix_s, remain_s);
        }
        __syncthreads();
        prefix = prefix_s;
        remain = int(remain_s);
        mask |= bm << shift;
        if (p == 0) fast2 = hist[prefix >> 21] <= 1024u;
        __syncthreads();
        if (fast2) break;
    }
    if (tid == 0) { count_s = 0; eq_count_s = 0; }
    for (int i = tid; i < CAP; i += 256) buf[i] = 0ull;
    uint64_t * eq_buf = reinterpret_cast<uint64_t *>(hist);
    if (fast2) for (int i = tid; i < 1024; i += 256) eq_buf[i] = 0ull;
    __syncthreads();
    auto bitonic_sort = [&](uint64_t * arr, int n_items, int max_cap) {
        int sn = 32;
        while (sn < n_items && sn < max_cap) sn <<= 1;
        for (int size = 2; size <= sn; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = tid; i < sn; i += 256) {
                    const int j = i ^ stride;
                    if (j > i) {
                        const bool desc = (i & size) == 0;
                        const uint64_t a = arr[i], b = arr[j];
                        if (desc ? a < b : a > b) { arr[i] = b; arr[j] = a; }
                    }
                }
                if (stride >= 32 || size > 32 || stride == 1) __syncthreads();
                else wmma::wave_lds_barrier();
            }
        }
    };
    auto sort_buf = [&](int n_items) {
        if constexpr (CAP >= 513) {
            if (n_items == 513) {
                __shared__ uint64_t min_val[8];
                __shared__ int min_pos[8];
                uint64_t mv = ~0ull;
                int mp = -1;
                for (int i = tid; i < 513; i += 256) {
                    const uint64_t v = buf[i];
                    if (v < mv) { mv = v; mp = i; }
                }
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const uint64_t ov = shfl_xor(kWave32Mask, mv, off);
                    const int op = shfl_xor(kWave32Mask, mp, off);
                    if (ov < mv) { mv = ov; mp = op; }
                }
                if (lane == 0) { min_val[tid >> 5] = mv; min_pos[tid >> 5] = mp; }
                __syncthreads();
                if (tid == 0) {
                    uint64_t bval = min_val[0];
                    int bpos = min_pos[0];
                    for (int w = 1; w < 8; ++w) if (min_val[w] < bval) { bval = min_val[w]; bpos = min_pos[w]; }
                    if (bpos != 512) { const uint64_t tmp = buf[512]; buf[512] = bval; buf[bpos] = tmp; }
                }
                __syncthreads();
                bitonic_sort(buf, 512, 512);
                return;
            }
        }
        bitonic_sort(buf, n_items, CAP);
    };
    if (fast2) {
        const uint32_t hi_bin = prefix >> 21;
        if (aligned4) {
            const int n4_pad = (n4 + 255) & ~255;
            for (int i4 = tid; i4 < n4_pad; i4 += 256) {
                const bool ok4 = i4 < n4;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (ok4) v = select_cached_s4(reg_cached, r0x, r0y, r0z, r0w, r1x, r1y, r1z, r1w, s4, i4);
                const uint32_t ks[4] = {v.x, v.y, v.z, v.w};
                const int base_i = base_offset + i4 * 4;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t kb = ks[q] >> 21;
                    warp_append_key(ok4 && kb > hi_bin, ks[q], base_i + q, lane, count_s, buf);
                    warp_append_key(ok4 && kb == hi_bin, ks[q], base_i + q, lane, eq_count_s, eq_buf);
                }
            }
        }
        for (int i = tail_start + tid; i < ((len - tail_start + 255) & ~255) + tail_start; i += 256) {
            const bool ok = i < len;
            const uint32_t k = ok ? scores[i] : 0u;
            const uint32_t kb = k >> 21;
            warp_append_key(ok && kb > hi_bin, k, base_offset + i, lane, count_s, buf);
            warp_append_key(ok && kb == hi_bin, k, base_offset + i, lane, eq_count_s, eq_buf);
        }
        __syncthreads();
        if (eq_count_s > 0) bitonic_sort(eq_buf, eq_count_s, 1024);
        const int base_out = count_s;
        for (int i = tid; i < remain; i += 256) buf[base_out + i] = eq_buf[i];
        __syncthreads();
        sort_buf(need);
        for (int i = tid; i < need; i += 256) out[i] = buf[i];
        return;
    }
    int ties = 0;
    if (aligned4) {
#pragma unroll 1
        for (int base4 = 0; base4 < n4; base4 += 256) {
            const int i4 = base4 + tid;
            const bool ok4 = i4 < n4;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (ok4) v = select_cached_s4(reg_cached, r0x, r0y, r0z, r0w, r1x, r1y, r1z, r1w, s4, i4);
            const uint32_t ks[4] = {v.x, v.y, v.z, v.w};
            bool gt_m[4], eq_m[4];
            int eq_cnt = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                gt_m[q] = ok4 && ks[q] > prefix;
                eq_m[q] = ok4 && ks[q] == prefix;
                if (eq_m[q]) ++eq_cnt;
            }
            uint32_t rank_u = 0u, total_u = 0u;
            if (__syncthreads_count(eq_cnt > 0) > 0) {
                total_u = common::block_excl_scan_u32<256>(uint32_t(eq_cnt), warp_tot, rank_u);
            }
            const int rank = int(rank_u), total = int(total_u);
            const int base_i = base_offset + i4 * 4;
            int eq_before = 0;
            uint32_t tmask = 0u;
            int my_cnt = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool take = gt_m[q] || (eq_m[q] && ties + rank + eq_before < remain);
                if (eq_m[q]) ++eq_before;
                if (take) { tmask |= (1u << q); ++my_cnt; }
            }
            int w_incl = my_cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = shfl_up(kWave32Mask, w_incl, unsigned(off));
                if (lane >= off) w_incl += n;
            }
            const int w_tot = shfl(kWave32Mask, w_incl, 31);
            int wbase = 0;
            if (lane == 0 && w_tot > 0) wbase = atomicAdd(&count_s, w_tot);
            wbase = shfl(kWave32Mask, wbase, 0);
            int pos = wbase + w_incl - my_cnt;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if ((tmask >> q) & 1u) buf[pos++] = pack_score_key(ks[q], base_i + q);
            }
            ties += total;
            __syncthreads();
        }
    }
#pragma unroll 1
    for (int base = tail_start; base < len; base += 256) {
        const int i = base + tid;
        const bool ok = i < len;
        const uint32_t k = ok ? scores[i] : 0u;
        const bool gt = ok && k > prefix, eq = ok && k == prefix;
        uint32_t rank_u = 0u, total_u = 0u;
        if (__syncthreads_count(eq) > 0) {
            total_u = common::block_excl_scan_u32<256>(uint32_t(eq ? 1u : 0u), warp_tot, rank_u);
        }
        const int rank = int(rank_u), total = int(total_u);
        const bool take = gt || (eq && ties + rank < remain);
        warp_append_key(take, k, base_offset + i, lane, count_s, buf);
        ties += total;
        __syncthreads();
    }
    __syncthreads();
    sort_buf(need);
    for (int i = tid; i < need; i += 256) out[i] = buf[i];
}

template <int CAP>
__global__ void __launch_bounds__(256) topk_bits_k(
    const uint32_t * scores, uint64_t * out, int blocks, QsaPosSrc pos_src,
    int ratio, int need_cap, const int * d_dep = nullptr
) {
    const int t = int(blockIdx.x);
    const int complete = min(blocks, max(0, (pos_src.get() + (d_dep ? d_dep[t] : t) + 1) / ratio));
    const int need = min(complete, need_cap);
    constexpr int kStride = CAP <= kTopkCap ? kTopkCap : kTopkWide;
    topk_bits_range<CAP>(scores + int64_t(t) * blocks, complete, 0, need, out + int64_t(t) * kStride);
}

template <int CAP>
__global__ void __launch_bounds__(256) topk_bits_part_k(
    const uint32_t * scores, uint64_t * part, int blocks, QsaPosSrc pos_src,
    int ratio, int need_cap, const int * d_dep = nullptr
) {
    const int sp = int(blockIdx.x), t = int(blockIdx.y);
    const int complete = min(blocks, max(0, (pos_src.get() + (d_dep ? d_dep[t] : t) + 1) / ratio));
    const int need = min(complete, need_cap);
    if (need <= 0) return;
    const int per = ((complete + kTopkSplits - 1) / kTopkSplits + 3) & ~3;
    const int i0 = min(sp * per, complete), len = max(0, min(i0 + per, complete) - i0);
    const int need_c = min(len, need);
    topk_bits_range<CAP>(scores + int64_t(t) * blocks + i0, len, i0, need_c,
                         part + (int64_t(t) * kTopkSplits + sp) * CAP);
}

template <int CAP>
__global__ void __launch_bounds__(256) topk_bits_merge_k(
    const uint64_t * __restrict__ part, uint64_t * __restrict__ out,
    int blocks, QsaPosSrc pos_src, int ratio, int need_cap, const int * d_dep = nullptr
) {
    static_assert(kTopkSplits <= 32, "warp reduction assumes kTopkSplits <= 32");
    const int sp = int(blockIdx.x), t = int(blockIdx.y), tid = int(threadIdx.x);
    const int complete = min(blocks, max(0, (pos_src.get() + (d_dep ? d_dep[t] : t) + 1) / ratio));
    const int need = min(complete, need_cap);
    if (need <= 0) return;
    const int per = ((complete + kTopkSplits - 1) / kTopkSplits + 3) & ~3;
    const int i0 = min(sp * per, complete);
    const int ns = min(max(0, min(i0 + per, complete) - i0), need);
    if (ns <= 0) return;
    const uint64_t * pbase = part + int64_t(t) * kTopkSplits * CAP;
    const uint64_t * self = pbase + int64_t(sp) * CAP;

    __shared__ int len_s[kTopkSplits];
    __shared__ int k_sp_s;
    if (tid < kTopkSplits) {
        const int qi0 = min(tid * per, complete);
        len_s[tid] = min(max(0, min(qi0 + per, complete) - qi0), need);
    }
    __syncthreads();

    auto count_gt = [&](int q, uint64_t x) -> int {
        const uint64_t * aq = pbase + int64_t(q) * CAP;
        int lo = 0, hi = len_s[q];
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (aq[mid] > x) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };

    if (tid < 32) {
        int lo = 0, hi = ns;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const uint64_t x = self[mid];
            int c = tid < kTopkSplits ? (tid == sp ? mid : count_gt(tid, x)) : 0;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) c += shfl_xor(kWave32Mask, c, off);
            if (c < need) lo = mid + 1;
            else hi = mid;
        }
        if (tid == 0) k_sp_s = lo;
    }
    __syncthreads();

    const int k_sp = k_sp_s, grp = tid >> 4, l16 = tid & 15;
    constexpr int kStride = CAP <= kTopkCap ? kTopkCap : kTopkWide;
    uint64_t * dst = out + int64_t(t) * kStride;
    for (int i = grp; i < k_sp; i += 16) {
        const uint64_t x = self[i];
        int c = 0;
        for (int q = l16; q < kTopkSplits; q += 16) {
            if (q != sp && len_s[q] > 0) c += count_gt(q, x);
        }
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) c += shfl_xor(kWave32Mask, c, off);
        if (l16 == 0) dst[i + c] = x;
    }
}

template <int CAP>
void launch_topk_cap(const uint32_t * scores, uint64_t * out, int blocks, int tokens, QsaPosSrc pos_src,
                     int ratio, int need_cap, cudaStream_t s, const int * d_dep, uint64_t * part, int path) {
    if (path == 1) {
        topk_bits_part_k<CAP><<<dim3(kTopkSplits, unsigned(tokens)), 256, 0, s>>>(
            scores, part, blocks, pos_src, ratio, need_cap, d_dep);
        check_launch("topk_bits_part");
        topk_bits_merge_k<CAP><<<dim3(kTopkSplits, unsigned(tokens)), 256, 0, s>>>(
            part, out, blocks, pos_src, ratio, need_cap, d_dep);
        check_launch("topk_bits_merge");
    } else {
        topk_bits_k<CAP><<<unsigned(tokens), 256, 0, s>>>(scores, out, blocks, pos_src, ratio, need_cap, d_dep);
        check_launch("topk_bits");
    }
}

void launch_topk_bits(const uint32_t * scores, uint64_t * out, int blocks, int tokens, QsaPosSrc pos_src,
                      int ratio, int need_cap, cudaStream_t s, const int * d_dep = nullptr,
                      uint64_t * part = nullptr, int path = -1) {
    if (ratio <= 0 || need_cap < 0 || need_cap > kTopkWide) {
        throw std::invalid_argument("QSA topk_bits: invalid ratio or need_cap (max 2048)");
    }
    if (tokens <= 0 || blocks <= 0 || need_cap == 0) return;
    if (!scores || !out) throw std::invalid_argument("QSA topk_bits: null scores or output pointer");
    if (path < 0) path = (part && tokens <= 16 && blocks >= 2048) ? 1 : 0;
    if (path == 1 && !part) throw std::invalid_argument("QSA topk_bits: split path requires workspace");
    if (need_cap <= 513) launch_topk_cap<513>(scores, out, blocks, tokens, pos_src, ratio, need_cap, s, d_dep, part, path);
    else if (need_cap > kTopkCap) launch_topk_cap<kTopkWide>(scores, out, blocks, tokens, pos_src, ratio, need_cap, s, d_dep, part, path);
    else launch_topk_cap<kTopkCap>(scores, out, blocks, tokens, pos_src, ratio, need_cap, s, d_dep, part, path);
}

__global__ void __launch_bounds__(32) qsa_tree_extra_blocks_k(
    const float * raw, const float * raw_saved, const float * k_norm, const float * query,
    uint32_t * scores, const int * d_pos, const int * d_par, const float2 * tab,
    int blocks, int ratio, int dim, int ring, int rotary, float epsilon
) {
    constexpr int H = 4;
    const int t = int(blockIdx.x), lane = int(threadIdx.x);
    const int pos0 = *d_pos;
    __shared__ int path[16], plen_s;
    __shared__ float pool_sh[128];
    if (lane == 0) {
        int tmp[16], plen = 0;
        for (int a = t; a >= 0 && plen < 16; a = d_par[a]) tmp[plen++] = a;
        for (int i = 0; i < plen; ++i) path[i] = tmp[plen - 1 - i];
        plen_s = plen;
    }
    wmma::wave_lds_barrier();
    const int plen = plen_s;
    const int b0 = pos0 / ratio, b1 = (pos0 + plen) / ratio;
    const int half = rotary / 2;
    for (int b = b0; b < b1 && b < blocks; ++b) {
        for (int d = lane; d < dim; d += 32) {
            auto key_at = [&](int lp) {
                return lp < pos0 ? raw[int64_t(lp % ring) * dim + d] : raw_saved[int64_t(path[lp - pos0]) * dim + d];
            };
            float sum = key_at(b * ratio);
            for (int r = 1; r < ratio; ++r) sum = __fadd_rn(sum, key_at(b * ratio + r));
            pool_sh[d] = __fmul_rn(sum, 1.f / float(ratio));
        }
        wmma::wave_lds_barrier();
        float ss = 0.f;
        for (int d = lane; d < dim; d += 32) ss += pool_sh[d] * pool_sh[d];
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) ss += shfl_xor(kWave32Mask, ss, delta);
        const float inv = rsqrtf(ss / float(dim) + epsilon);
        float kreg[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d = lane + 32 * k;
            float val = __fmul_rn(__fmul_rn(pool_sh[d], inv), k_norm[d]);
            if (d < rotary) {
                const float2 cs = tab[int64_t(b) * ratio * half + d % half];
                const int other = d < half ? d + half : d - half;
                const float paired = __fmul_rn(__fmul_rn(pool_sh[other], inv), k_norm[other]);
                val = d < half ? val * cs.x - paired * cs.y : val * cs.x + paired * cs.y;
            }
            kreg[k] = val;
        }
        float total = 0.f;
        for (int h = 0; h < H; ++h) {
            const float * q = query + (int64_t(t) * H + h) * dim;
            float dot = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) dot = fmaf(kreg[k], q[lane + 32 * k], dot);
#pragma unroll
            for (int o = 16; o; o >>= 1) dot += shfl_xor(kWave32Mask, dot, o);
            if (lane == 0) total += fmaxf(dot, 0.f);
        }
        if (lane == 0) scores[int64_t(t) * blocks + b] = __float_as_uint(total == 0.f ? 0.f : total);
    }
}

bool unified_memory() {
    static const bool on = [] {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (cudaDeviceGetAttribute(&v, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return v != 0;
    }();
    return on;
}

std::vector<QsaRawKeyCache *> extract_raw_caches(const std::vector<QsaIndexer *> & indexers,
                                                 const float * key_norm, const char * where) {
    if (indexers.empty() || !key_norm || !indexers[0]) {
        throw std::invalid_argument(std::string(where) + ": invalid batch append");
    }
    std::vector<QsaRawKeyCache *> caches;
    caches.reserve(indexers.size());
    for (auto * ix : indexers) {
        if (!ix) throw std::invalid_argument(std::string(where) + ": null indexer");
        caches.push_back(&ix->keys());
    }
    return caches;
}

}  // namespace

// ---- QsaBatchScratch ----
QsaBatchScratch::QsaBatchScratch(int max_queries_, int max_cells, int ratio, int top_k)
    : max_queries(max_queries_), max_blocks(0), width_cap(0) {
    if (max_queries <= 0 || max_cells <= 0 || ratio <= 0 || top_k <= 0) {
        throw std::invalid_argument("QSA batch scratch: invalid dimensions");
    }
    max_blocks = std::max(1, max_cells / ratio);
    width_cap = int(std::min<int64_t>(max_cells, int64_t(top_k) + ratio - 1));
    const int need = (width_cap - 1) / ratio + 1;
    lean = need <= kTopkWide;
    topk_stride = qsa_topk_stride(need);
    if (lean) max_blocks = std::max(max_blocks, topk_stride);
    const size_t items = size_t(max_queries) * size_t(max_blocks);
    try {
        ck(cudaMalloc(&query, size_t(max_queries) * 4u * 128u * sizeof(float)));
        if (lean) {
            ck(cudaMalloc(&keys, items * sizeof(uint32_t)));
            ck(cudaMalloc(&sorted, size_t(max_queries) * size_t(topk_stride) * sizeof(uint64_t)));
            if (max_queries <= 64 && max_blocks >= 2048) {
                ck(cudaMalloc(&topk_part, size_t(std::min(max_queries, 16)) * size_t(kTopkSplits) *
                                              size_t(topk_stride) * sizeof(uint64_t)));
            }
        } else {
            ck(cudaMalloc(&keys, items * sizeof(uint64_t)));
            ck(cudaMalloc(&sorted, items * sizeof(uint64_t)));
            temp_bytes = radix_sort_u64_temp_bytes(max_queries, max_blocks);
            ck(cudaMalloc(&temp, std::max<size_t>(1u, temp_bytes)));
        }
        ck(cudaMalloc(&positions, size_t(max_queries) * size_t(width_cap) * sizeof(int32_t)));
        ck(cudaMalloc(&valid, size_t(max_queries) * size_t(width_cap)));
    } catch (...) {
        (void) cudaFree(valid);
        (void) cudaFree(positions);
        (void) cudaFree(temp);
        (void) cudaFree(topk_part);
        (void) cudaFree(sorted);
        (void) cudaFree(keys);
        (void) cudaFree(query);
        throw;
    }
}

void QsaBatchScratch::full() {
    if (!lean) return;
    const size_t items = size_t(max_queries) * size_t(max_blocks);
    const size_t need_temp = radix_sort_u64_temp_bytes(max_queries, max_blocks);
    ck(cudaDeviceSynchronize());
    uint64_t * next_keys = nullptr;
    uint64_t * next_sorted = nullptr;
    void * next_temp = nullptr;
    try {
        ck(cudaMalloc(&next_keys, items * sizeof(uint64_t)));
        ck(cudaMalloc(&next_sorted, items * sizeof(uint64_t)));
        ck(cudaMalloc(&next_temp, std::max<size_t>(1u, need_temp)));
    } catch (...) {
        (void) cudaFree(next_temp);
        (void) cudaFree(next_sorted);
        (void) cudaFree(next_keys);
        throw;
    }
    (void) cudaFree(keys);
    (void) cudaFree(sorted);
    (void) cudaFree(temp);
    keys = next_keys;
    sorted = next_sorted;
    temp = next_temp;
    temp_bytes = need_temp;
    lean = false;
}

QsaBatchScratch::~QsaBatchScratch() {
    // Note: `offsets` stays null on HIP (radix_sort_u64_desc uses uniform segment strides).
    (void) cudaFree(valid);
    (void) cudaFree(positions);
    (void) cudaFree(temp);
    (void) cudaFree(topk_part);
    (void) cudaFree(sorted);
    (void) cudaFree(keys);
    (void) cudaFree(query);
}

// ---- Public scoring / top-k entry points ----
void qsa_score_pack(const float * pooled_keys, const float * query, uint64_t * keys, int blocks, int first_position,
                    int ratio, int heads, int dim, int tokens, cudaStream_t stream, int fixed) {
    if (!pooled_keys || !query || !keys || blocks <= 0 || ratio <= 0 || heads <= 0 || dim <= 0 || tokens <= 0) {
        throw std::invalid_argument("QSA score_pack: invalid dimensions or pointer");
    }
    if (fixed < 0) fixed = 1;
    if (fixed && heads == 4 && dim == 128) {
        score_4x128_k<true, 4, 16, 8><<<dim3(unsigned((blocks + 31) / 32), unsigned((tokens + 15) / 16)), dim3(32, 8), 0, stream>>>(
            pooled_keys, query, keys, blocks, tokens, QsaPosSrc{first_position, nullptr}, ratio);
    } else {
        score_pack_batch<<<dim3(unsigned((blocks + 3) / 4), unsigned(tokens)), dim3(32, 4), 0, stream>>>(
            pooled_keys, query, keys, blocks, first_position, ratio, heads, dim);
    }
    check_launch("qsa_score_pack");
}

void qsa_score_blocks(const float * pooled_keys, const float * query, float * scores,
                      int blocks, int heads, int dim, cudaStream_t stream) {
    if (!pooled_keys || !query || !scores || blocks <= 0 || heads <= 0 || dim <= 0) {
        throw std::invalid_argument("QSA scores: invalid dimensions or pointer");
    }
    score_blocks<<<unsigned((blocks + 3) / 4), dim3(32, 4), 0, stream>>>(pooled_keys, query, scores, blocks, heads, dim);
    check_launch("qsa_score_blocks");
}

void qsa_score_bits(const float * pooled_keys, const float * query, uint32_t * scores, int blocks, int tokens,
                    int first_position, int ratio, cudaStream_t stream, int tc, void *, size_t) {
    if (!pooled_keys || !query || !scores || blocks <= 0 || tokens <= 0 || ratio <= 0) {
        throw std::invalid_argument("QSA score_bits: invalid dimensions or pointer");
    }
    const bool use_wmma = (tc < 0) ? (tokens >= kTcQ) : (tc != 0);
    if (!use_wmma) {
        score_4x128_k<false, 4, 16, 8><<<dim3(unsigned((blocks + 31) / 32), unsigned((tokens + 15) / 16)), dim3(32, 8), 0, stream>>>(
            pooled_keys, query, scores, blocks, tokens, QsaPosSrc{first_position, nullptr}, ratio);
    } else {
        score_bits_wmma_k<<<dim3(unsigned((blocks + kTcB - 1) / kTcB), unsigned((tokens + kTcQ - 1) / kTcQ)), 256, 0, stream>>>(
            pooled_keys, query, scores, blocks, tokens, first_position, ratio);
    }
    check_launch("qsa_score_bits");
}

void qsa_topk_bits(const uint32_t * scores, uint64_t * out, int blocks, int tokens, int first_position, int ratio,
                   int need_cap, cudaStream_t stream, uint64_t * part, int path) {
    launch_topk_bits(scores, out, blocks, tokens, QsaPosSrc{first_position, nullptr}, ratio, need_cap, stream,
                     nullptr, part, path);
}

// ---- QsaSelector ----
QsaSelector::QsaSelector(int max_cells, int ratio, int top_k)
    : max_cells_(max_cells), ratio_(ratio), top_k_(top_k) {
    if (max_cells <= 0 || ratio <= 0 || ratio > 64 || top_k <= 0 ||
        int64_t(top_k) + ratio - 1 > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("QSA selector: invalid dimensions");
    }
    const int blocks = int((int64_t(max_cells) + ratio - 1) / ratio);
    try {
        ck(cudaMalloc(&keys_, size_t(blocks) * sizeof(uint64_t)));
        ck(cudaMalloc(&sorted_, size_t(blocks) * sizeof(uint64_t)));
        temp_bytes_ = radix_sort_u64_temp_bytes(1, blocks);
        ck(cudaMalloc(&temp_, std::max<size_t>(1u, temp_bytes_)));
    } catch (...) {
        (void) cudaFree(temp_);
        (void) cudaFree(sorted_);
        (void) cudaFree(keys_);
        throw;
    }
}

QsaSelector::~QsaSelector() {
    (void) cudaFree(temp_);
    (void) cudaFree(sorted_);
    (void) cudaFree(keys_);
}

int QsaSelector::select(const float * block_scores, int cells, int query_position,
                        int32_t * positions, uint8_t * valid, cudaStream_t stream) {
    if (cells <= 0 || cells > max_cells_ || query_position < 0 || query_position >= cells ||
        !block_scores || !positions || !valid) {
        throw std::invalid_argument("QSA selector: invalid query or pointer");
    }
    const int complete = (query_position + 1) / ratio_;
    const int width = std::min(cells, top_k_ + ratio_ - 1);
    if (complete > 0) {
        pack_scores<<<unsigned((complete + 255) / 256), 256, 0, stream>>>(block_scores, keys_, complete);
        check_launch("pack_scores");
        radix_sort_u64_desc(keys_, sorted_, 1, complete, temp_, temp_bytes_, stream);
    }
    expand_selection_batch<<<dim3(unsigned((width + 255) / 256), 1u), 256, 0, stream>>>(
        sorted_, positions, valid, width, 0, complete, QsaPosSrc{query_position, nullptr}, ratio_);
    check_launch("expand_selection");
    return width;
}

// ---- QsaIndexer ----
QsaIndexer::QsaIndexer(int max_cells, int ratio, int top_k, int heads, int dim, int rotary,
                       float theta, float epsilon)
    : keys_(max_cells, ratio, dim, tqllm::qsa_key_ring_cells(unified_memory(), max_cells)),
      max_cells_(max_cells), ratio_(ratio), top_k_(top_k), heads_(heads), dim_(dim), rotary_(rotary),
      theta_(theta), epsilon_(epsilon) {
    if (max_cells <= 0 || ratio <= 0 || ratio > 64 || top_k <= 0 || heads <= 0 || dim <= 0 ||
        int64_t(top_k) + ratio - 1 > std::numeric_limits<int>::max() ||
        int64_t(heads) * dim > std::numeric_limits<int>::max() ||
        rotary < 2 || rotary > dim || (rotary % 2) != 0 || !std::isfinite(theta) || theta <= 0.f ||
        !std::isfinite(epsilon) || epsilon <= 0.f) {
        throw std::invalid_argument("QSA indexer: invalid query dimensions");
    }
}

void QsaIndexer::ensure_select() {
    if (selector_) return;
    selector_ = std::make_unique<QsaSelector>(max_cells_, ratio_, top_k_);
    const size_t width = size_t(std::min<int64_t>(max_cells_, int64_t(top_k_) + ratio_ - 1));
    try {
        ck(cudaMalloc(&query_, size_t(heads_) * size_t(dim_) * sizeof(float)));
        ck(cudaMalloc(&scores_, size_t(std::max(1, max_cells_ / ratio_)) * sizeof(float)));
        ck(cudaMalloc(&positions_, width * sizeof(int32_t)));
        ck(cudaMalloc(&valid_, width * sizeof(uint8_t)));
    } catch (...) {
        (void) cudaFree(valid_);
        (void) cudaFree(positions_);
        (void) cudaFree(scores_);
        (void) cudaFree(query_);
        valid_ = nullptr;
        positions_ = nullptr;
        scores_ = nullptr;
        query_ = nullptr;
        selector_.reset();
        throw;
    }
}

QsaIndexer::~QsaIndexer() {
    (void) cudaFree(valid_);
    (void) cudaFree(positions_);
    (void) cudaFree(scores_);
    (void) cudaFree(query_);
}

void QsaIndexer::append(const float * raw_keys, int tokens, const float * key_norm, cudaStream_t stream) {
    if (!key_norm) throw std::invalid_argument("QSA indexer: missing key norm");
    keys_.append(raw_keys, tokens, stream);
    keys_.normalize_new(key_norm, rotary_, theta_, epsilon_, stream);
    if (tokens >= 16 && !fn_rope_override_on()) prepare_rope(keys_.size() + 512, stream);
}

const float2 * QsaIndexer::prepare_rope(int max_pos, cudaStream_t stream) {
    return fn_rope_positions(int64_t(max_pos), rotary_, theta_, stream);
}

void QsaIndexer::append_dpos(const float * raw_keys, int tokens, const float * key_norm,
                             const int * d_pos, int max_pos, cudaStream_t stream) {
    if (!key_norm || !d_pos) throw std::invalid_argument("QSA indexer dpos: missing key norm or d_pos");
    keys_.append_norm_dpos(raw_keys, tokens, key_norm, rotary_, theta_, epsilon_, d_pos, max_pos, stream);
}

void QsaIndexer::append_multi(const std::vector<QsaIndexer *> & indexers, const float * raw_keys,
                              const std::vector<int> & off, const std::vector<int> & tokens,
                              const float * key_norm, cudaStream_t stream) {
    const auto caches = extract_raw_caches(indexers, key_norm, "QSA indexer");
    const QsaIndexer & a = *indexers[0];
    for (const auto * ix : indexers) {
        if (ix->rotary_ != a.rotary_ || ix->theta_ != a.theta_ || ix->epsilon_ != a.epsilon_) {
            throw std::invalid_argument("QSA indexer: mixed batch");
        }
    }
    QsaRawKeyCache::append_multi(caches, raw_keys, off, tokens, key_norm, a.rotary_, a.theta_, a.epsilon_, stream);
}

void QsaIndexer::append_multi_dpos(const std::vector<QsaIndexer *> & indexers, const float * raw_keys,
                                   const std::vector<int> & off, const std::vector<int> & tokens,
                                   const float * key_norm, const int * d_pos,
                                   const std::vector<int> & max_pos, cudaStream_t stream) {
    const auto caches = extract_raw_caches(indexers, key_norm, "QSA indexer dpos");
    const QsaIndexer & a = *indexers[0];
    for (const auto * ix : indexers) {
        if (ix->rotary_ != a.rotary_ || ix->theta_ != a.theta_ || ix->epsilon_ != a.epsilon_) {
            throw std::invalid_argument("QSA indexer: mixed batch");
        }
    }
    QsaRawKeyCache::append_multi_dpos(caches, raw_keys, off, tokens, key_norm, a.rotary_, a.theta_, a.epsilon_,
                                      d_pos, max_pos, stream);
}

QsaDeviceSelection QsaIndexer::select(const float * raw_query, const float * query_norm,
                                      int query_position, cudaStream_t stream) {
    if (!raw_query || !query_norm || query_position < 0 || query_position >= keys_.size()) {
        throw std::invalid_argument("QSA indexer: invalid query");
    }
    ensure_select();
    fn_norm_rope(raw_query, query_norm, query_, heads_, dim_, 1, query_position,
                 rotary_, theta_, epsilon_, false, stream);
    if (const int blocks = (query_position + 1) / ratio_; blocks > 0) {
        qsa_score_blocks(keys_.normalized(), query_, scores_, blocks, heads_, dim_, stream);
    }
    const int width = selector_->select(scores_, keys_.size(), query_position, positions_, valid_, stream);
    return {positions_, valid_, width};
}

QsaDeviceSelection QsaIndexer::select_batch(const float * raw_queries, const float * query_norm, int first_position,
                                            int tokens, QsaBatchScratch & scratch, cudaStream_t stream) {
    const int cells = keys_.size();
    if (!raw_queries || !query_norm || tokens <= 0 || tokens > scratch.max_queries || first_position < 0 ||
        int64_t(first_position) + tokens > cells || int64_t(heads_) * dim_ > 4 * 128) {
        throw std::invalid_argument("QSA indexer: invalid query batch");
    }
    if (!fn_rope_override_on()) prepare_rope(first_position + tokens + 512, stream);
    fn_norm_rope(raw_queries, query_norm, scratch.query, heads_, dim_, tokens, first_position,
                 rotary_, theta_, epsilon_, false, stream);
    const int blocks = int((int64_t(first_position) + tokens) / ratio_);
    if (blocks > scratch.max_blocks) throw std::invalid_argument("QSA indexer: batch exceeds its scratch");
    const int width = std::min(cells, scratch.width_cap);
    const int need_cap = (width - 1) / ratio_ + 1;
    static const bool check = tqllm::debug_cstr("qsa_check") != nullptr;
    const bool topk = heads_ == 4 && dim_ == 128 && need_cap <= kTopkCap &&
                      int64_t(tokens) * kTopkCap <= int64_t(scratch.max_queries) * scratch.max_blocks;
    int stride = blocks;
    if (blocks > 0 && topk) {
        uint32_t * bits = reinterpret_cast<uint32_t *>(scratch.keys);
        // Under qsa_check, force FP32 scores so top-k vs full-sort validates exact bit identity on identical inputs.
        qsa_score_bits(keys_.normalized(), scratch.query, bits, blocks, tokens, first_position, ratio_, stream,
                       check ? 0 : -1);
        launch_topk_bits(bits, scratch.sorted, blocks, tokens, QsaPosSrc{first_position, nullptr},
                         ratio_, need_cap, stream, nullptr, scratch.topk_part);
        static const bool tc_check = tqllm::debug_cstr("qsa_tc_check") != nullptr;
        if (tc_check) {
            static long long checked = 0, differ = 0;
            uint32_t * ref = nullptr;
            uint64_t * refk = nullptr;
            ck(cudaMallocAsync(reinterpret_cast<void **>(&ref), size_t(tokens) * size_t(blocks) * 4u, stream));
            ck(cudaMallocAsync(reinterpret_cast<void **>(&refk), size_t(tokens) * size_t(kTopkCap) * 8u, stream));
            qsa_score_bits(keys_.normalized(), scratch.query, ref, blocks, tokens, first_position, ratio_, stream, 0);
            launch_topk_bits(ref, refk, blocks, tokens, QsaPosSrc{first_position, nullptr}, ratio_, need_cap, stream);
            std::vector<uint64_t> a(size_t(tokens) * kTopkCap), b(a.size());
            ck(cudaMemcpyAsync(a.data(), scratch.sorted, a.size() * 8u, cudaMemcpyDeviceToHost, stream));
            ck(cudaMemcpyAsync(b.data(), refk, b.size() * 8u, cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream));
            ck(cudaFreeAsync(ref, stream));
            ck(cudaFreeAsync(refk, stream));
            int d = 0;
            for (int t = 0; t < tokens; ++t) {
                const int need = std::min((first_position + t + 1) / ratio_, need_cap);
                std::vector<uint32_t> x, y;
                x.reserve(size_t(need));
                y.reserve(size_t(need));
                for (int i = 0; i < need; ++i) {
                    x.push_back(uint32_t(a[size_t(t) * kTopkCap + i]));
                    y.push_back(uint32_t(b[size_t(t) * kTopkCap + i]));
                }
                std::sort(x.begin(), x.end());
                std::sort(y.begin(), y.end());
                d += (x != y);
            }
            checked += tokens;
            differ += d;
            std::fprintf(stderr,
                         "QSA_TC_CHECK first %d tokens %d blocks %d: %d queries select another set (total %lld of %lld)\n",
                         first_position, tokens, blocks, d, differ, checked);
        }
        stride = kTopkCap;
        if (check) {
            std::vector<uint64_t> fast(size_t(tokens) * kTopkCap);
            ck(cudaMemcpyAsync(fast.data(), scratch.sorted, fast.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream));
            scratch.full();
            qsa_score_pack(keys_.normalized(), scratch.query, scratch.keys, blocks, first_position,
                           ratio_, heads_, dim_, tokens, stream);
            radix_sort_u64_desc(scratch.keys, scratch.sorted, tokens, blocks, scratch.temp, scratch.temp_bytes, stream);
            std::vector<uint64_t> full(size_t(tokens) * size_t(blocks));
            ck(cudaMemcpyAsync(full.data(), scratch.sorted, full.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream));
            for (int t = 0; t < tokens; ++t) {
                const int need = std::min((first_position + t + 1) / ratio_, need_cap);
                for (int i = 0; i < need; ++i) {
                    if (fast[size_t(t) * kTopkCap + i] != full[size_t(t) * size_t(blocks) + i]) {
                        throw std::runtime_error("QSA top-k differs from the full sort at query " +
                                                 std::to_string(first_position + t));
                    }
                }
            }
            ck(cudaMemcpyAsync(scratch.sorted, fast.data(), fast.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            ck(cudaStreamSynchronize(stream));
        }
    } else if (blocks > 0) {
        scratch.full();
        qsa_score_pack(keys_.normalized(), scratch.query, scratch.keys, blocks, first_position,
                       ratio_, heads_, dim_, tokens, stream);
        radix_sort_u64_desc(scratch.keys, scratch.sorted, tokens, blocks, scratch.temp, scratch.temp_bytes, stream);
    }
    expand_selection_batch<<<dim3(unsigned((width + 255) / 256), unsigned(tokens)), 256, 0, stream>>>(
        scratch.sorted, scratch.positions, scratch.valid, width, stride, blocks, QsaPosSrc{first_position, nullptr}, ratio_);
    check_launch("expand_selection_batch");
    return {scratch.positions, scratch.valid, width};
}

namespace {
QsaDeviceSelection select_batch_dpos_impl(
    const QsaRawKeyCache & keys, int max_cells, int ratio, int heads, int dim, int rotary, float theta, float epsilon,
    const float * raw_queries, const float * query_norm, const float * raw_keys_saved,
    const int * d_pos, const int * d_dep, const int * d_par, const float * key_norm,
    int max_pos, int tokens, QsaBatchScratch & scratch, cudaStream_t stream
) {
    const bool tree = d_par != nullptr;
    const int64_t want_blocks64 = (max_pos >= 0 && tokens > 0) ? ((int64_t(max_pos) + tokens) / ratio) : -1;
    const int64_t key_blocks64 = (max_cells > 0 && ratio > 0) ? (int64_t(max_cells) / ratio) : 0;
    const int blocks = (want_blocks64 > 0 && scratch.max_blocks > 0 && key_blocks64 > 0)
                           ? int(std::min<int64_t>({int64_t(scratch.max_blocks), key_blocks64, want_blocks64}))
                           : 0;
    const int width = scratch.width_cap;
    const int need_cap = (width - 1) / ratio + 1;
    if (!raw_queries || !query_norm || !d_pos || max_pos < 0 || tokens <= 0 || tokens > scratch.max_queries ||
        (tree && (!raw_keys_saved || !d_dep || !key_norm || tokens > 16)) ||
        !scratch.lean || heads != 4 || dim != 128 || blocks <= 0 ||
        need_cap > scratch.topk_stride || need_cap > kTopkWide) {
        throw std::invalid_argument(tree ? "QSA indexer tree dpos: invalid query batch"
                                         : "QSA indexer dpos: invalid query batch");
    }
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + tokens, rotary, theta, stream);
    if (!tab) {
        throw std::runtime_error(tree ? "QSA indexer tree dpos: RoPE table unavailable inside capture"
                                      : "QSA indexer dpos: RoPE table unavailable inside capture");
    }
    const int rows = heads * tokens;
    qsa_query_norm_rope_dpos_k<<<unsigned((rows + 7) / 8), 256, 0, stream>>>(
        raw_queries, query_norm, scratch.query, tab, d_pos, rows, heads, dim, rotary, epsilon, d_dep);
    check_launch("qsa_query_norm_rope_dpos");
    uint32_t * bits = reinterpret_cast<uint32_t *>(scratch.keys);
    if (tokens <= 8) {
        score_4x128_k<false, 4, 8, 8><<<dim3(unsigned((blocks + 31) / 32), 1u), dim3(32, 8), 0, stream>>>(
            keys.normalized(), scratch.query, bits, blocks, tokens, QsaPosSrc{0, d_pos}, ratio, tree);
    } else {
        score_4x128_k<false, 4, 16, 8><<<dim3(unsigned((blocks + 31) / 32), unsigned((tokens + 15) / 16)), dim3(32, 8), 0, stream>>>(
            keys.normalized(), scratch.query, bits, blocks, tokens, QsaPosSrc{0, d_pos}, ratio, tree);
    }
    check_launch("qsa_score_bits_dpos");
    if (tree) {
        qsa_tree_extra_blocks_k<<<unsigned(tokens), 32, 0, stream>>>(
            keys.raw(), raw_keys_saved, key_norm, scratch.query, bits, d_pos, d_par, tab, blocks, ratio, dim,
            keys.ring(), rotary, epsilon);
        check_launch("qsa_tree_extra_blocks");
    }
    launch_topk_bits(bits, scratch.sorted, blocks, tokens, QsaPosSrc{0, d_pos}, ratio, need_cap, stream,
                     d_dep, scratch.topk_part);
    expand_selection_batch<<<dim3(unsigned((width + 255) / 256), unsigned(tokens)), 256, 0, stream>>>(
        scratch.sorted, scratch.positions, scratch.valid, width, scratch.topk_stride, blocks, QsaPosSrc{0, d_pos},
        ratio, d_dep, d_par);
    check_launch("expand_selection_batch");
    return {scratch.positions, scratch.valid, width};
}
}  // namespace

QsaDeviceSelection QsaIndexer::select_batch_dpos(const float * raw_queries, const float * query_norm, const int * d_pos,
                                                 int max_pos, int tokens, QsaBatchScratch & scratch, cudaStream_t stream) {
    return select_batch_dpos_impl(keys_, max_cells_, ratio_, heads_, dim_, rotary_, theta_, epsilon_,
                                  raw_queries, query_norm, nullptr, d_pos, nullptr, nullptr, nullptr,
                                  max_pos, tokens, scratch, stream);
}

QsaDeviceSelection QsaIndexer::select_batch_tree_dpos(const float * raw_queries, const float * query_norm,
                                                      const float * raw_keys_saved, const int * d_pos,
                                                      const int * d_dep, const int * d_par, const float * key_norm,
                                                      int max_pos, int tokens, QsaBatchScratch & scratch,
                                                      cudaStream_t stream) {
    if (!d_par) throw std::invalid_argument("QSA indexer tree dpos: missing d_par");
    return select_batch_dpos_impl(keys_, max_cells_, ratio_, heads_, dim_, rotary_, theta_, epsilon_,
                                  raw_queries, query_norm, raw_keys_saved, d_pos, d_dep, d_par, key_norm,
                                  max_pos, tokens, scratch, stream);
}

}  // namespace tqllm_cuda
