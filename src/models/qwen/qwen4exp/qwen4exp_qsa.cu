#include <cstdio>
#include <string>
#include <cstdlib>
#include <vector>
#include "debug.hpp"
#include "core/device_caps.hpp"
#include "device_free.hpp"
#include "qsa_host_pool.hpp"
#include "qwen4exp_kernels.cuh"
#include "moe_kernels.cuh"
#include "decode_rules.hpp"
#include "common.cuh"
#include <cub/block/block_scan.cuh>
#include <mma.h>
#include <cuda_bf16.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <climits>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tqllm_cuda {
namespace {
using tqllm_dev::butterfly_fold;
void ck(cudaError_t e, int line = __builtin_LINE()) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(cudaGetErrorString(e)) + " (qwen4exp_qsa.cu:" + std::to_string(line) + ")");
}

__global__ void pack_scores(const float * scores, uint64_t * keys, int blocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const float score = scores[b] == 0.f ? 0.f : scores[b];
    keys[b] = (uint64_t(__float_as_uint(score)) << 32) | uint32_t(~uint32_t(b));
}

__global__ void score_blocks(const float * pooled_keys, const float * query, float * scores,
                             int blocks, int heads, int dim) {
    const int block = blockIdx.x * 4 + threadIdx.y;
    if (block >= blocks) return;
    const int lane = threadIdx.x;
    float total = 0.f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.f;
        for (int d = lane; d < dim; d += 32)
            dot = fmaf(pooled_keys[int64_t(block) * dim + d], query[int64_t(h) * dim + d], dot);
        for (int delta = 16; delta; delta >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (lane == 0) total += fmaxf(dot, 0.f);
    }
    if (lane == 0) scores[block] = total;
}

__device__ __forceinline__ void pool_block(const float * raw, float * pooled, int b, int ratio, int dim, int ring, int pring) {
    auto at = [&](int64_t cell) { return (cell % ring) * dim; };  // raw keys live in a ring of the newest cells
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = raw[at(int64_t(b) * ratio) + d];
        for (int r = 1; r < ratio; ++r)
            sum = __fadd_rn(sum, raw[at(int64_t(b) * ratio + r) + d]);
        pooled[int64_t(pring ? b % pring : b) * dim + d] = __fmul_rn(sum, 1.f / ratio);
    }
}
__global__ void pool_raw_keys(const float * raw, float * pooled, int first_block,
                              int nblocks, int ratio, int dim, int ring, int pring) {
    if (blockIdx.x >= nblocks) return;
    pool_block(raw, pooled, first_block + blockIdx.x, ratio, dim, ring, pring);
}
// one cache per blockIdx.y
__global__ void pool_raw_keys_multi(const QsaBlockJobs jobs, int ratio, int dim) {
    const int j = blockIdx.y;
    if (int(blockIdx.x) >= jobs.blocks[j]) return;
    pool_block(jobs.in[j], jobs.out[j], jobs.first[j] + blockIdx.x, ratio, dim, jobs.ring[j], jobs.pring[j]);
}

// tab (optional): fn_rope_positions' table (the same floats as the FP64 expressions below)
__device__ __forceinline__ void norm_rope_block(const float * pooled, const float * weight, float * normalized,
                                                int block, int ratio, int dim, int rotary, float theta, float epsilon,
                                                const float2 * tab, int pring) {
    const int lane = threadIdx.x;
    const float * src = pooled + int64_t(pring ? block % pring : block) * dim;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int delta = 16; delta; delta >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, delta);
    const float inv = rsqrtf(ss / dim + epsilon);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float value = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const int pair = d % half;
            float cosine, sine;
            if (tab) { const float2 cs = tab[int64_t(block) * ratio * half + pair]; cosine = cs.x; sine = cs.y; }
            else {
                const double angle = double(int64_t(block) * ratio) / pow(double(theta), double(2 * pair) / rotary);
                cosine = float(cos(angle)); sine = float(sin(angle));
            }
            const int other = d < half ? d + half : d - half;
            const float paired = __fmul_rn(__fmul_rn(src[other], inv), weight[other]);
            value = d < half ? value * cosine - paired * sine : value * cosine + paired * sine;
        }
        normalized[int64_t(block) * dim + d] = value;
    }
}
__global__ void norm_rope_blocks(const float * pooled, const float * weight, float * normalized,
                                 int first_block, int ratio, int dim, int rotary,
                                 float theta, float epsilon, const float2 * tab, int pring) {
    norm_rope_block(pooled, weight, normalized, first_block + blockIdx.x, ratio, dim, rotary, theta, epsilon, tab, pring);
}
__global__ void norm_rope_blocks_multi(const QsaBlockJobs jobs, const float * weight, int ratio, int dim, int rotary,
                                       float theta, float epsilon, const float2 * tab) {
    const int j = blockIdx.y;
    if (int(blockIdx.x) >= jobs.blocks[j]) return;
    norm_rope_block(jobs.in[j], weight, jobs.out[j], jobs.first[j] + blockIdx.x, ratio, dim, rotary, theta, epsilon, tab, jobs.pring[j]);
}
__global__ void qsa_append_norm_dpos_k(const float * keys, float * raw, float * host_raw, float * pooled, const float * weight, float * normalized,
                                       const int * d_pos, int tokens, int ratio, int dim, int ring, int pring,
                                       int rotary, float theta, float epsilon, const float2 * tab) {
    const int lane = threadIdx.x, pos = *d_pos, end = pos + tokens;
    for (int t = 0; t < tokens; ++t) {
        const int64_t dst = int64_t((pos + t) % ring) * dim;
        const int64_t src = int64_t(t) * dim;
        for (int d = lane; d < dim; d += 32) {
            const float v = keys[src + d];
            raw[dst + d] = v;
            if (host_raw) host_raw[int64_t(pos + t) * dim + d] = v;
        }
    }
    __syncwarp();
    const int first = pos / ratio, count = end / ratio - first;
    for (int b = first; b < first + count; ++b) {
        pool_block(raw, pooled, b, ratio, dim, ring, pring);
        __syncwarp();
        norm_rope_block(pooled, weight, normalized, b, ratio, dim, rotary, theta, epsilon, tab, pring);
        __syncwarp();
    }
}

__global__ void expand_selection(const uint64_t * sorted, int32_t * positions, uint8_t * valid,
                                 int width, int complete, int tail, int ratio, int query_position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    if (i < tail) {
        positions[i] = complete * ratio + i;
        valid[i] = 1;
        return;
    }
    const int rank = i - tail;
    if (rank < complete * ratio) {
        const int block = int(~uint32_t(sorted[rank / ratio]));
        positions[i] = block * ratio + rank % ratio;
        valid[i] = 1;
        return;
    }
    positions[i] = query_position + 1 + rank - complete * ratio;
    valid[i] = 0;
}

__global__ void gather_flat_bf16(const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                                 const int32_t * positions, const uint8_t * valid,
                                 __nv_bfloat16 * gathered_keys, __nv_bfloat16 * gathered_values,
                                 int width, int cells, int row) {
    const int i = blockIdx.x;
    if (i >= width) return;
    const int pos = positions[i];
    const bool fetch = valid[i] && pos >= 0 && pos < cells;
    for (int j = threadIdx.x; j < row; j += blockDim.x) {
        const int64_t out = int64_t(i) * row + j;
        gathered_keys[out] = fetch ? keys[int64_t(pos) * row + j] : __float2bfloat16(0.f);
        gathered_values[out] = fetch ? values[int64_t(pos) * row + j] : __float2bfloat16(0.f);
    }
}

__global__ void attention_selected(const float * query, const __nv_bfloat16 * keys,
                                   const __nv_bfloat16 * values, const uint8_t * valid,
                                   float * output, int width, int heads, int kv_heads, int dim) {
    const int head = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_head = head / (heads / kv_heads);
    const float * q = query + int64_t(head) * dim;
    extern __shared__ float scores[];
    __shared__ float reduction[128];
    for (int row = warp; row < width; row += 4) {
        float dot = 0.f;
        if (valid[row])
            for (int d = lane; d < dim; d += 32)
                dot = fmaf(q[d], __bfloat162float(keys[(int64_t(row) * kv_heads + kv_head) * dim + d]), dot);
        for (int delta = 16; delta; delta >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (lane == 0) scores[row] = valid[row] ? dot * rsqrtf(float(dim)) : -INFINITY;
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int row = tid; row < width; row += 128) maximum = fmaxf(maximum, scores[row]);
    reduction[tid] = maximum;
    __syncthreads();
    for (int delta = 64; delta; delta >>= 1) {
        if (tid < delta) reduction[tid] = fmaxf(reduction[tid], reduction[tid + delta]);
        __syncthreads();
    }
    maximum = reduction[0];
    __syncthreads();
    if (!isfinite(maximum)) {
        for (int d = tid; d < dim; d += 128) output[int64_t(head) * dim + d] = 0.f;
        return;
    }
    float sum = 0.f;
    for (int row = tid; row < width; row += 128) {
        const float weight = valid[row] ? expf(scores[row] - maximum) : 0.f;
        scores[row] = weight;
        sum += weight;
    }
    reduction[tid] = sum;
    __syncthreads();
    for (int delta = 64; delta; delta >>= 1) {
        if (tid < delta) reduction[tid] += reduction[tid + delta];
        __syncthreads();
    }
    const float inv = 1.f / reduction[0];
    __syncthreads();
    for (int d = tid; d < dim; d += 128) {
        float value = 0.f;
        for (int row = 0; row < width; ++row)
            value = fmaf(scores[row], __bfloat162float(values[(int64_t(row) * kv_heads + kv_head) * dim + d]), value);
        output[int64_t(head) * dim + d] = value * inv;
    }
}
__global__ void score_pack_batch(const float * pooled_keys, const float * query, uint64_t * keys,
                                 int blocks, int first_position, int ratio, int heads, int dim) {
    const int block = blockIdx.x * 4 + threadIdx.y, t = blockIdx.y;
    if (block >= blocks) return;
    uint64_t * out = keys + int64_t(t) * blocks;
    if (block >= (first_position + t + 1) / ratio) {  // not complete for this query: sorts below every valid key
        if (threadIdx.x == 0) out[block] = 0;
        return;
    }
    const float * q = query + int64_t(t) * heads * dim;
    const int lane = threadIdx.x;
    float total = 0.f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.f;
        for (int d = lane; d < dim; d += 32)
            dot = fmaf(pooled_keys[int64_t(block) * dim + d], q[int64_t(h) * dim + d], dot);
        for (int delta = 16; delta; delta >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (lane == 0) total += fmaxf(dot, 0.f);
    }
    if (lane == 0) {
        const float score = total == 0.f ? 0.f : total;
        out[block] = (uint64_t(__float_as_uint(score)) << 32) | uint32_t(~uint32_t(block));
    }
}

// score_pack_batch for 4 indexer heads of 128: a CTA of W warps scores W * RB blocks for QT consecutive queries, the
// blocks' keys in registers and the queries staged once in shared memory (one key read per QT queries and one query read
// per W * RB blocks instead of one each per (query, block): at 128K the re-reads made this kernel 13 s of a 74 s prefill);
// the RB * 4 dots of a query reduce in a transposing butterfly (the pairs of the shfl_down tree; a + b == b + a) instead
// of 5 shuffles each. Same keys bit for bit.
template<int RB, int QT, int W>
__global__ void __launch_bounds__(32 * W) score_pack_fixed_k(const float * pooled_keys, const float * query, uint64_t * keys,
                                                            int blocks, int tokens, int first_position, int ratio) {
    constexpr int H = 4, DIM = 128, J = DIM / 32;
    static_assert(RB == 4, "lane mapping below assumes 16 values per lane");
    __shared__ float4 qs[QT][H][32];  // [query][head][lane] = the lane's 4 dims (lane + 32 j), one 16-byte read per head
    const int lane = threadIdx.x, t0 = blockIdx.y * QT, block0 = (blockIdx.x * W + threadIdx.y) * RB;
    const int nq = min(QT, tokens - t0);
    for (int i = threadIdx.y * 32 + lane; i < nq * H * 32; i += 32 * W) {  // float4 i of the group's queries, transposed
        const int qi = i / (H * 32), h = (i / 32) % H, m = i % 32;
        const float4 v = reinterpret_cast<const float4 *>(query + int64_t(t0 + qi) * H * DIM + h * DIM)[m];
        float * dst = reinterpret_cast<float *>(&qs[qi][h][0]);
        dst[((4 * m) % 32) * 4 + (4 * m) / 32] = v.x; dst[((4 * m + 1) % 32) * 4 + (4 * m + 1) / 32] = v.y;
        dst[((4 * m + 2) % 32) * 4 + (4 * m + 2) / 32] = v.z; dst[((4 * m + 3) % 32) * 4 + (4 * m + 3) / 32] = v.w;
    }
    __syncthreads();
    if (block0 >= blocks) return;
    float kv[RB][J];
    #pragma unroll
    for (int b = 0; b < RB; ++b) {
        const float * k = pooled_keys + int64_t(min(block0 + b, blocks - 1)) * DIM;
        #pragma unroll
        for (int j = 0; j < J; ++j) kv[b][j] = k[lane + 32 * j];
    }
    const int ob = block0 + (((lane >> 4) << 1) | ((lane >> 3) & 1));  // the block whose total lands on this lane
    int complete = (first_position + t0 + 1) / ratio, rem = (first_position + t0 + 1) % ratio;  // complete blocks of query t
    #pragma unroll 1
    for (int qi = 0; qi < QT; ++qi, complete += ++rem == ratio ? (rem = 0, 1) : 0) {
        const int t = t0 + qi;
        if (t >= tokens) return;
        uint64_t * out = keys + int64_t(t) * blocks;
        if (block0 >= complete) {  // no block of the group complete for this query: every key 0
            if ((lane & 7) == 0 && ob < blocks) out[ob] = 0;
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
        // 16 values: halve at offsets 16, 8, 4, 2; lane bits 4..1 then name (block, head) = (bit4 bit3, bit2 bit1)
        butterfly_fold<16, RB * H>(a, lane);
        const float dot = a[0] + __shfl_xor_sync(0xffffffffu, a[0], 1);
        // heads 1..3 of this lane's block sit 2, 4, 6 lanes up; the total adds them in head order as score_pack_batch does
        const float d1 = __shfl_down_sync(0xffffffffu, dot, 2), d2 = __shfl_down_sync(0xffffffffu, dot, 4), d3 = __shfl_down_sync(0xffffffffu, dot, 6);
        if ((lane & 7) == 0 && ob < blocks) {
            if (ob >= complete) { out[ob] = 0; continue; }
            float total = 0.f;
            total += fmaxf(dot, 0.f); total += fmaxf(d1, 0.f); total += fmaxf(d2, 0.f); total += fmaxf(d3, 0.f);
            const float score = total == 0.f ? 0.f : total;
            out[ob] = (uint64_t(__float_as_uint(score)) << 32) | uint32_t(~uint32_t(ob));
        }
    }
}

__global__ void segment_offsets(int * offsets, int segments, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= segments) offsets[i] = i * size;
}

struct QsaPosSrc {
    int fp;
    const int * dp;
    __device__ __forceinline__ int get() const { return dp ? *dp : fp; }
};

__global__ void qsa_query_norm_rope_dpos_k(const float * x, const float * weight, float * out, const float2 * tab,
                                           const int * d_pos, int rows, int heads, int dim, int rotary, float eps,
                                           const int * d_dep = nullptr) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int head = row % heads, token = row / heads, pos = *d_pos, tok_off = d_dep ? d_dep[token] : token;
    const float * src = x + (int64_t(token) * heads + head) * dim;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float v = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab[int64_t(pos + tok_off) * half + d % half];
            const float cosine = cs.x, sine = cs.y;
            const int od = d < half ? d + half : d - half;
            const float other = __fmul_rn(__fmul_rn(src[od], inv), weight[od]);
            v = d < half ? v * cosine - other * sine : v * cosine + other * sine;
        }
        out[int64_t(row) * dim + d] = v;
    }
}

__global__ void expand_selection_batch(const uint64_t * sorted, int32_t * positions, uint8_t * valid,
                                       int width, int sorted_stride, QsaPosSrc pos_src, int ratio,
                                       const int * d_dep = nullptr, const int * d_par = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    __shared__ int path[16];
    if (d_par && threadIdx.x == 0) {
        int tmp[16], plen = 0;
        for (int a = t; a >= 0 && plen < 16; a = d_par[a]) tmp[plen++] = a;
        for (int k = 0; k < plen; ++k) path[k] = tmp[plen - 1 - k];
    }
    if (d_par) __syncthreads();
    if (i >= width) return;
    const int pos0 = pos_src.get();
    const int query_position = pos0 + (d_dep ? d_dep[t] : t);
    const int complete = (query_position + 1) / ratio, tail = (query_position + 1) % ratio;
    auto map_pos = [&](int lp) { return (!d_par || lp < pos0) ? lp : (pos0 + path[lp - pos0]); };
    sorted += int64_t(t) * sorted_stride; positions += int64_t(t) * width; valid += int64_t(t) * width;
    if (i < tail) {
        positions[i] = map_pos(complete * ratio + i);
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

// Top `need` keys of each query's complete blocks, in descending order: radix select of the need-th largest key (keys are
// unique: score bits | inverted block), compaction, then a bitonic sort in shared memory. Same prefix as a full sort.
constexpr int kTopkCap = 1024;
__global__ void __launch_bounds__(1024) topk_sorted_k(const uint64_t * keys, uint64_t * out, int blocks, int first_position,
                                                     int ratio, int need_cap) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int complete = (first_position + t + 1) / ratio, need = min(complete, need_cap);
    if (need <= 0) return;
    keys += int64_t(t) * blocks; out += int64_t(t) * kTopkCap;
    __shared__ unsigned hist[256];
    __shared__ uint64_t prefix_s; __shared__ int remain_s;
    __shared__ uint64_t buf[kTopkCap];
    __shared__ int count_s;
    uint64_t prefix = 0, mask = 0; int remain = need;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < complete; i += 1024) {
            const uint64_t k = keys[i];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int r = remain, d = 255;
            for (; d > 0; --d) { if (int(hist[d]) >= r) break; r -= int(hist[d]); }
            prefix_s = prefix | (uint64_t(d) << shift); remain_s = r;
        }
        __syncthreads();
        prefix = prefix_s; remain = remain_s; mask |= uint64_t(255) << shift;
        __syncthreads();
    }
    // prefix is now the need-th largest key
    if (tid == 0) count_s = 0;
    for (int i = tid; i < kTopkCap; i += 1024) buf[i] = 0;
    __syncthreads();
    for (int i = tid; i < complete; i += 1024) {
        const uint64_t k = keys[i];
        if (k >= prefix) buf[atomicAdd(&count_s, 1)] = k;
    }
    __syncthreads();
    const int sort_n = need_cap <= 512 ? 512 : kTopkCap;
    for (int size = 2; size <= sort_n; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < sort_n) {
                const int j = tid ^ stride;
                if (j > tid) {
                    const bool desc = (tid & size) == 0;
                    const uint64_t a = buf[tid], b = buf[j];
                    if (desc ? a < b : a > b) { buf[tid] = b; buf[j] = a; }
                }
            }
            if (stride >= 32 || (stride == 1 && size >= 32 && size < sort_n)) __syncthreads();
            else __syncwarp();
        }
    if (tid < need) out[tid] = buf[tid];
}

// score_pack_fixed_k with the score bits only: the key's low word is ~block, i.e. the index
template<int RB, int QT, int W>
__global__ void __launch_bounds__(32 * W) score_bits_k(const float * pooled_keys, const float * query, uint32_t * scores,
                                                     int blocks, int tokens, QsaPosSrc pos_src, int ratio, bool committed_only = false) {
    constexpr int H = 4, DIM = 128, J = DIM / 32;
    __shared__ float4 qs[QT][H][32];
    const int lane = threadIdx.x, t0 = blockIdx.y * QT, block0 = (blockIdx.x * W + threadIdx.y) * RB;
    const int first_position = pos_src.get();
    const int active_blocks = pos_src.dp ? min(blocks, committed_only ? (first_position / ratio) : ((first_position + tokens) / ratio)) : blocks;
    const int nq = min(QT, tokens - t0);
    for (int i = threadIdx.y * 32 + lane; i < nq * H * 32; i += 32 * W) {
        const int qi = i / (H * 32), h = (i / 32) % H, m = i % 32;
        const float4 v = reinterpret_cast<const float4 *>(query + int64_t(t0 + qi) * H * DIM + h * DIM)[m];
        float * dst = reinterpret_cast<float *>(&qs[qi][h][0]);
        dst[((4 * m) % 32) * 4 + (4 * m) / 32] = v.x; dst[((4 * m + 1) % 32) * 4 + (4 * m + 1) / 32] = v.y;
        dst[((4 * m + 2) % 32) * 4 + (4 * m + 2) / 32] = v.z; dst[((4 * m + 3) % 32) * 4 + (4 * m + 3) / 32] = v.w;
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
    for (int qi = 0; qi < QT; ++qi, complete += ++rem == ratio ? (rem = 0, 1) : 0) {
        const int t = t0 + qi;
        if (t >= tokens) return;
        uint32_t * out = scores + int64_t(t) * blocks;
        if (block0 >= complete) continue;  // the top-k reads only complete blocks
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
        const float dot = a[0] + __shfl_xor_sync(0xffffffffu, a[0], 1);
        const float d1 = __shfl_down_sync(0xffffffffu, dot, 2), d2 = __shfl_down_sync(0xffffffffu, dot, 4), d3 = __shfl_down_sync(0xffffffffu, dot, 6);
        if ((lane & 7) == 0 && ob < active_blocks && ob < complete) {
            float total = 0.f;
            total += fmaxf(dot, 0.f); total += fmaxf(d1, 0.f); total += fmaxf(d2, 0.f); total += fmaxf(d3, 0.f);
            out[ob] = __float_as_uint(total == 0.f ? 0.f : total);
        }
    }
}
// score_bits_k on tensor cores: q (4 heads x 128) . k (128) with both sides split into bf16 hi + lo (three cross products:
// al*bh + ah*bl + ah*bh, fp32 accumulate: within ~2^-16 of the fp32 dot's magnitude), relu per head, summed in
// head order. A 64-query x 64-block tile per thread block: keys split once, each head's queries split in turn.
constexpr int kTcQ = 64, kTcB = 64, kTcLd = 136;  // ld: 128 + 8 bf16/half (row starts 16 B apart in the banks)
template <class T> __device__ __forceinline__ T tc_from_float(float x);
template <> __device__ __forceinline__ __nv_bfloat16 tc_from_float<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
template <class T> __device__ __forceinline__ float tc_to_float(T x);
template <> __device__ __forceinline__ float tc_to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
template <> __device__ __forceinline__ __half tc_from_float<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ float tc_to_float<__half>(__half x) { return __half2float(x); }
#endif
template <class T>
__device__ __forceinline__ void split_rows(const float * src, int64_t stride, int rows, int valid, T * hi, T * lo) {
    for (int i = threadIdx.x; i < rows * 32; i += blockDim.x) {
        const int r = i / 32, c = (i % 32) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < valid) v = *reinterpret_cast<const float4 *>(src + r * stride + c);
        const float x[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const T h = tc_from_float<T>(x[j]);
            hi[r * kTcLd + c + j] = h; lo[r * kTcLd + c + j] = tc_from_float<T>(x[j] - tc_to_float(h));
        }
    }
}
__global__ void __launch_bounds__(256) score_bits_tc_k(const float * pooled_keys, const float * query, uint32_t * scores,
                                                       int blocks, int tokens, int first_position, int ratio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
#if __CUDA_ARCH__ >= 800
    using TcT = __nv_bfloat16;
#else
    using TcT = __half;
#endif
    constexpr int H = 4, DIM = 128;
    extern __shared__ __align__(128) unsigned char tc_smem[];
    TcT * kh = reinterpret_cast<TcT *>(tc_smem), * kl = kh + kTcB * kTcLd, * qh = kl + kTcB * kTcLd, * ql = qh + kTcQ * kTcLd;
    const int t0 = blockIdx.y * kTcQ, n0 = blockIdx.x * kTcB;
    const int last = min(tokens, t0 + kTcQ) - 1;
    if (n0 >= min(blocks, (first_position + last + 1) / ratio)) return;
    split_rows(pooled_keys + int64_t(n0) * DIM, DIM, kTcB, min(kTcB, blocks - n0), kh, kl);
    const int warp = threadIdx.x / 32, wq = warp / 2, wb = (warp % 2) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> total[2];
    wmma::fill_fragment(total[0], 0.f); wmma::fill_fragment(total[1], 0.f);
    #pragma unroll 1
    for (int h = 0; h < H; ++h) {
        __syncthreads();
        split_rows(query + int64_t(t0) * H * DIM + h * DIM, H * DIM, kTcQ, min(kTcQ, tokens - t0), qh, ql);
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
        wmma::fill_fragment(acc[0], 0.f); wmma::fill_fragment(acc[1], 0.f);
        #pragma unroll
        for (int kk = 0; kk < DIM; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, TcT, wmma::row_major> ah, al;
            wmma::load_matrix_sync(ah, qh + wq * 16 * kTcLd + kk, kTcLd); wmma::load_matrix_sync(al, ql + wq * 16 * kTcLd + kk, kTcLd);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, TcT, wmma::col_major> bh, bl;
                wmma::load_matrix_sync(bh, kh + (wb + 16 * j) * kTcLd + kk, kTcLd); wmma::load_matrix_sync(bl, kl + (wb + 16 * j) * kTcLd + kk, kTcLd);
                wmma::mma_sync(acc[j], al, bh, acc[j]);
                wmma::mma_sync(acc[j], ah, bl, acc[j]);
                wmma::mma_sync(acc[j], ah, bh, acc[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int i = 0; i < acc[j].num_elements; ++i) total[j].x[i] += fmaxf(acc[j].x[i], 0.f);
    }
    __syncthreads();
    float * out = reinterpret_cast<float *>(tc_smem);
    constexpr int ol = kTcB + 4;
    #pragma unroll
    for (int j = 0; j < 2; ++j) wmma::store_matrix_sync(out + wq * 16 * ol + wb + 16 * j, total[j], ol, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < kTcQ * kTcB; i += blockDim.x) {
        const int qi = i / kTcB, b = n0 + i % kTcB, t = t0 + qi;
        if (t >= tokens || b >= blocks || b >= (first_position + t + 1) / ratio) continue;
        const float v = out[qi * ol + i % kTcB];
        scores[int64_t(t) * blocks + b] = __float_as_uint(v == 0.f ? 0.f : v);
    }
#endif
}

constexpr int kMmaQ = 64, kMmaB = 32;
__global__ void __launch_bounds__(256) split_swz_q_k(const float * __restrict__ query, __nv_bfloat16 * __restrict__ qh,
                                                    __nv_bfloat16 * __restrict__ ql, int rows) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(rows) * 32) return;
    const int r = int(i >> 5), c = int(i & 31) << 2, t = r >> 2;
    const float4 v = *reinterpret_cast<const float4 *>(query + int64_t(r) * 128 + c);
    const float x[4] = {v.x, v.y, v.z, v.w};
    const int cs = c ^ ((t & 7) << 3);
    __nv_bfloat16 h0[4], l0[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_bfloat16 hv = __float2bfloat16_rn(x[j]);
        h0[j] = hv; l0[j] = __float2bfloat16_rn(x[j] - __bfloat162float(hv));
    }
    *reinterpret_cast<uint2 *>(qh + int64_t(r) * 128 + cs) = *reinterpret_cast<const uint2 *>(h0);
    *reinterpret_cast<uint2 *>(ql + int64_t(r) * 128 + cs) = *reinterpret_cast<const uint2 *>(l0);
}
__global__ void __launch_bounds__(256) score_bits_tc_mma_k(const float * __restrict__ pooled_keys, const float * __restrict__ query,
                                                           const __nv_bfloat16 * __restrict__ qh_in, const __nv_bfloat16 * __restrict__ ql_in,
                                                           uint32_t * __restrict__ scores, int blocks, int tokens, int first_position, int ratio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int H = 4, DIM = 128;
    auto swz128 = [](int r, int col) { return col ^ ((r & 7) << 3); };
    extern __shared__ __align__(128) unsigned char tc_smem[];
    __nv_bfloat16 * kh = reinterpret_cast<__nv_bfloat16 *>(tc_smem);
    __nv_bfloat16 * kl = kh + kMmaB * DIM;
    __nv_bfloat16 * qh = kl + kMmaB * DIM;
    __nv_bfloat16 * ql = qh + kMmaQ * DIM;
    const int t0 = int(blockIdx.y) * kMmaQ, n0 = int(blockIdx.x) * kMmaB;
    const int last = min(tokens, t0 + kMmaQ) - 1;
    if (n0 >= min(blocks, (first_position + last + 1) / ratio)) return;
    auto split_swz = [&](const float * src, int64_t stride, int rows, int valid, __nv_bfloat16 * hi, __nv_bfloat16 * lo) {
        for (int i = threadIdx.x; i < rows * 32; i += 256) {
            const int r = i >> 5, c = (i & 31) << 2;
            const float4 v = r < valid ? *reinterpret_cast<const float4 *>(src + int64_t(r) * stride + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float x[4] = {v.x, v.y, v.z, v.w};
            const int cs = swz128(r, c);
            __nv_bfloat16 h0[4], l0[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat16 hv = __float2bfloat16_rn(x[j]);
                h0[j] = hv; l0[j] = __float2bfloat16_rn(x[j] - __bfloat162float(hv));
            }
            *reinterpret_cast<uint2 *>(hi + r * DIM + cs) = *reinterpret_cast<const uint2 *>(h0);
            *reinterpret_cast<uint2 *>(lo + r * DIM + cs) = *reinterpret_cast<const uint2 *>(l0);
        }
    };
    split_swz(pooled_keys + int64_t(n0) * DIM, DIM, kMmaB, min(kMmaB, blocks - n0), kh, kl);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mw = warp >> 1, nw = warp & 1;
    constexpr int kMmaMQ = kMmaQ / 64, kMmaNK = kMmaB / 16;
    float total[kMmaMQ][kMmaNK][4] = {};
    #pragma unroll 1
    for (int h = 0; h < H; ++h) {
        __syncthreads();
        if (qh_in) {
            const int valid_q = min(kMmaQ, tokens - t0);
            for (int i = threadIdx.x; i < kMmaQ * 16; i += 256) {
                const int r = i >> 4, c = (i & 15) << 3;
                const int row = t0 + r;
                if (r < valid_q) {
                    const int64_t off = (int64_t(row) * H + h) * DIM + c;
                    tqllm_dev::cp_async_cg16(qh + r * DIM + c, qh_in + off);
                    tqllm_dev::cp_async_cg16(ql + r * DIM + c, ql_in + off);
                } else {
                    *reinterpret_cast<uint4 *>(qh + r * DIM + c) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(ql + r * DIM + c) = make_uint4(0, 0, 0, 0);
                }
            }
            tqllm_dev::cp_async_commit();
            tqllm_dev::cp_async_wait<0>();
        } else {
            split_swz(query + int64_t(t0) * H * DIM + h * DIM, H * DIM, kMmaQ, min(kMmaQ, tokens - t0), qh, ql);
        }
        __syncthreads();
        float acc[kMmaMQ][kMmaNK][4] = {};
        const int acol_base = (lane >> 4) * 8, bcol_base = ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int kk = 0; kk < DIM; kk += 16) {
            uint32_t ah[kMmaMQ][4], al[kMmaMQ][4];
            const int acol = (kk + acol_base) ^ ((lane & 7) << 3);
            #pragma unroll
            for (int mq = 0; mq < kMmaMQ; ++mq) {
                const int arow = mw * (kMmaQ / 4) + mq * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                tqllm_dev::ldsm_r<4, false>(ah[mq][0], ah[mq][1], ah[mq][2], ah[mq][3], qh + arow * DIM + acol);
                tqllm_dev::ldsm_r<4, false>(al[mq][0], al[mq][1], al[mq][2], al[mq][3], ql + arow * DIM + acol);
            }
            const int bcol = (kk + bcol_base) ^ ((lane & 7) << 3);
            #pragma unroll
            for (int nk = 0; nk < kMmaNK; ++nk) {
                uint32_t bh0, bh1, bl0, bl1, t2, t3;
                const int brow = nw * (kMmaB / 2) + nk * 8 + (lane & 7);
                tqllm_dev::ldsm_r<2, false>(bh0, bh1, t2, t3, kh + brow * DIM + bcol);
                tqllm_dev::ldsm_r<2, false>(bl0, bl1, t2, t3, kl + brow * DIM + bcol);
                #pragma unroll
                for (int mq = 0; mq < kMmaMQ; ++mq) {
                    tqllm_dev::mma_bf16(acc[mq][nk], al[mq][0], al[mq][1], al[mq][2], al[mq][3], bh0, bh1);
                    tqllm_dev::mma_bf16(acc[mq][nk], ah[mq][0], ah[mq][1], ah[mq][2], ah[mq][3], bl0, bl1);
                    tqllm_dev::mma_bf16(acc[mq][nk], ah[mq][0], ah[mq][1], ah[mq][2], ah[mq][3], bh0, bh1);
                }
            }
        }
        #pragma unroll
        for (int mq = 0; mq < kMmaMQ; ++mq)
            #pragma unroll
            for (int nk = 0; nk < kMmaNK; ++nk)
                #pragma unroll
                for (int i = 0; i < 4; ++i) total[mq][nk][i] += fmaxf(acc[mq][nk][i], 0.f);
    }
    const int gr = lane >> 2, tq = (lane & 3) * 2;
    auto write_pair = [&](int t, int b, float v0, float v1) {
        if (t >= tokens) return;
        const int lim = min(blocks, (first_position + t + 1) / ratio);
        if (b < lim) scores[int64_t(t) * blocks + b] = __float_as_uint(v0 == 0.f ? 0.f : v0);
        if (b + 1 < lim) scores[int64_t(t) * blocks + b + 1] = __float_as_uint(v1 == 0.f ? 0.f : v1);
    };
    #pragma unroll
    for (int mq = 0; mq < kMmaMQ; ++mq)
        #pragma unroll
        for (int nk = 0; nk < kMmaNK; ++nk) {
            const int tr = t0 + mw * (kMmaQ / 4) + mq * 16 + gr, b = n0 + nw * (kMmaB / 2) + nk * 8 + tq;
            write_pair(tr, b, total[mq][nk][0], total[mq][nk][1]);
            write_pair(tr + 8, b, total[mq][nk][2], total[mq][nk][3]);
        }
#else
    (void)pooled_keys; (void)query; (void)qh_in; (void)ql_in; (void)scores; (void)blocks; (void)tokens; (void)first_position; (void)ratio;
#endif
}
__device__ __forceinline__ void hist_bin_warp(bool match, uint32_t bin, int lane, unsigned * hist) {
    const uint32_t active = __ballot_sync(0xffffffffu, match);
    if (match) {
        const uint32_t peers = __match_any_sync(active, bin);
        if (lane == __ffs(int(peers)) - 1) atomicAdd(&hist[bin], unsigned(__popc(peers)));
    }
}
// topk_sorted_k on score bits: 256-thread vectorized radix top-k (11, 11, 10 bits) + minimal bitonic sort.
constexpr int kTopkSplits = kQsaTopkSplits;

template<int CAP>
__device__ __forceinline__ void topk_bits_range(const uint32_t * scores, int len, int base_offset, int need, uint64_t * out) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage scan;
    const int tid = threadIdx.x, lane = tid & 31;
    if (need <= 0 || len <= 0) return;
    __shared__ unsigned hist[2048];
    __shared__ uint32_t prefix_s; __shared__ int remain_s, count_s, eq_count_s;
    __shared__ uint64_t buf[CAP];
    const bool aligned4 = (reinterpret_cast<uintptr_t>(scores) & 15) == 0;
    const int n4 = aligned4 ? (len >> 2) : 0;
    const int tail_start = n4 * 4;
    const uint4 * s4 = reinterpret_cast<const uint4 *>(scores);
    const bool reg_cached = aligned4 && n4 <= 512;
    const uint4 rv0 = reg_cached && tid < n4 ? s4[tid] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 rv1 = reg_cached && tid + 256 < n4 ? s4[tid + 256] : make_uint4(0u, 0u, 0u, 0u);
    auto load_s4 = [&](int i4) -> uint4 { return reg_cached ? (i4 < 256 ? rv0 : rv1) : s4[i4]; };
    uint32_t prefix = 0, mask = 0; int remain = need;
    unsigned eq_total = 0;
    bool fast2 = false;
    const int shifts[3] = {21, 10, 0}, bits[3] = {11, 11, 10};
    #pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p]; const uint32_t bm = (1u << bits[p]) - 1u; const int nb = int(bm) + 1;
        for (int i = tid; i < nb; i += 256) hist[i] = 0;
        __syncthreads();
        if (aligned4) {
            const int n4_pad = (n4 + 255) & ~255;
            for (int i4 = tid; i4 < n4_pad; i4 += 256) {
                const bool ok4 = i4 < n4;
                const uint4 v = ok4 ? load_s4(i4) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t ks[4] = {v.x, v.y, v.z, v.w};
                if (p == 0 || __any_sync(0xffffffffu, ok4 && (((ks[0] & mask) == prefix) || ((ks[1] & mask) == prefix) ||
                                                              ((ks[2] & mask) == prefix) || ((ks[3] & mask) == prefix)))) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) hist_bin_warp(ok4 && (ks[q] & mask) == prefix, (ks[q] >> shift) & bm, lane, hist);
                }
            }
        }
        for (int i = tail_start + tid; i < ((len - tail_start + 255) & ~255) + tail_start; i += 256) {
            const bool ok = i < len;
            const uint32_t k = ok ? scores[i] : 0u;
            hist_bin_warp(ok && (k & mask) == prefix, (k >> shift) & bm, lane, hist);
        }
        __syncthreads();
        const int bpt = nb >> 8;
        const int top_bin = nb - 1 - tid * bpt;
        int csum = 0;
        #pragma unroll
        for (int b = 0; b < 8; ++b) if (b < bpt) csum += int(hist[top_bin - b]);
        int before;
        Scan(scan).ExclusiveSum(csum, before);
        if (before < remain && before + csum >= remain) {
            int s = before;
            for (int b = 0; b < bpt; ++b) {
                const int bin = top_bin - b;
                const int cnt = int(hist[bin]);
                if (s + cnt >= remain) { prefix_s = prefix | (uint32_t(bin) << shift); remain_s = remain - s; break; }
                s += cnt;
            }
        }
        __syncthreads();
        prefix = prefix_s; remain = remain_s; mask |= bm << shift;
        if (p == 0) {
            eq_total = hist[prefix >> 21];
            fast2 = eq_total <= 1024u;
        }
        __syncthreads();
        if (fast2) break;
    }
    if (tid == 0) { count_s = 0; eq_count_s = 0; }
    for (int i = tid; i < CAP; i += 256) buf[i] = 0;
    uint64_t * eq_buf = reinterpret_cast<uint64_t *>(hist);
    if (fast2) for (int i = tid; i < 1024; i += 256) eq_buf[i] = 0;
    __syncthreads();
    auto bitonic_sort = [&](uint64_t * arr, int n_items, int max_cap) {
        int sn = 32;
        while (sn < n_items && sn < max_cap) sn <<= 1;
        for (int size = 2; size <= sn; size <<= 1)
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = tid; i < sn; i += 256) {
                    const int j = i ^ stride;
                    if (j > i) {
                        const bool desc = (i & size) == 0;
                        const uint64_t a = arr[i], b = arr[j];
                        if (desc ? a < b : a > b) { arr[i] = b; arr[j] = a; }
                    }
                }
                // a stride below 32 pairs lanes of one warp, but the next size's first strides pair other warps' elements
                // (and the caller reads the whole array): every size ends with a block barrier. The warp barrier alone at
                // size 32 let the size-64 merge read unsorted rows (qsa_topk_rank failed run to run; --exact text differed
                // after 4K+ prompts)
                if (stride >= 32 || size > 32 || stride == 1) __syncthreads();
                else __syncwarp();
            }
    };
    auto sort_buf = [&](int n_items) {
        if (n_items == 513) {
            __shared__ uint64_t min_val[8]; __shared__ int min_pos[8];
            uint64_t mv = ~0ull; int mp = -1;
            for (int i = tid; i < 513; i += 256) {
                const uint64_t v = buf[i];
                if (v < mv) { mv = v; mp = i; }
            }
            for (int off = 16; off >= 1; off >>= 1) {
                const uint64_t ov = __shfl_xor_sync(0xffffffffu, mv, off);
                const int op = __shfl_xor_sync(0xffffffffu, mp, off);
                if (ov < mv) { mv = ov; mp = op; }
            }
            if (lane == 0) { min_val[tid >> 5] = mv; min_pos[tid >> 5] = mp; }
            __syncthreads();
            if (tid == 0) {
                uint64_t bval = min_val[0]; int bpos = min_pos[0];
                for (int w = 1; w < 8; ++w) if (min_val[w] < bval) { bval = min_val[w]; bpos = min_pos[w]; }
                if (bpos != 512) { const uint64_t tmp = buf[512]; buf[512] = bval; buf[bpos] = tmp; }
            }
            __syncthreads();
            bitonic_sort(buf, 512, 512);
        } else {
            bitonic_sort(buf, n_items, CAP);
        }
    };
    if (fast2) {
        const uint32_t hi_bin = prefix >> 21;
        if (aligned4) {
            const int n4_pad = (n4 + 255) & ~255;
            for (int i4 = tid; i4 < n4_pad; i4 += 256) {
                const bool ok4 = i4 < n4;
                const uint4 v = ok4 ? load_s4(i4) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t ks[4] = {v.x, v.y, v.z, v.w};
                const int base_i = base_offset + i4 * 4;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t kb = ks[q] >> 21;
                    const bool is_gt = ok4 && kb > hi_bin, is_eq = ok4 && kb == hi_bin;
                    const uint32_t mg = __ballot_sync(0xffffffffu, is_gt);
                    if (mg) {
                        int wb = 0; if (lane == 0) wb = atomicAdd(&count_s, __popc(mg));
                        wb = __shfl_sync(0xffffffffu, wb, 0);
                        if (is_gt) buf[wb + __popc(mg & ((1u << lane) - 1u))] = (uint64_t(ks[q]) << 32) | uint32_t(~uint32_t(base_i + q));
                    }
                    const uint32_t me = __ballot_sync(0xffffffffu, is_eq);
                    if (me) {
                        int wb = 0; if (lane == 0) wb = atomicAdd(&eq_count_s, __popc(me));
                        wb = __shfl_sync(0xffffffffu, wb, 0);
                        if (is_eq) eq_buf[wb + __popc(me & ((1u << lane) - 1u))] = (uint64_t(ks[q]) << 32) | uint32_t(~uint32_t(base_i + q));
                    }
                }
            }
        }
        for (int i = tail_start + tid; i < ((len - tail_start + 255) & ~255) + tail_start; i += 256) {
            const bool ok = i < len;
            const uint32_t k = ok ? scores[i] : 0u;
            const uint32_t kb = k >> 21;
            const bool is_gt = ok && kb > hi_bin, is_eq = ok && kb == hi_bin;
            const uint32_t mg = __ballot_sync(0xffffffffu, is_gt);
            if (mg) {
                int wb = 0; if (lane == 0) wb = atomicAdd(&count_s, __popc(mg));
                wb = __shfl_sync(0xffffffffu, wb, 0);
                if (is_gt) buf[wb + __popc(mg & ((1u << lane) - 1u))] = (uint64_t(k) << 32) | uint32_t(~uint32_t(base_offset + i));
            }
            const uint32_t me = __ballot_sync(0xffffffffu, is_eq);
            if (me) {
                int wb = 0; if (lane == 0) wb = atomicAdd(&eq_count_s, __popc(me));
                wb = __shfl_sync(0xffffffffu, wb, 0);
                if (is_eq) eq_buf[wb + __popc(me & ((1u << lane) - 1u))] = (uint64_t(k) << 32) | uint32_t(~uint32_t(base_offset + i));
            }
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
            const uint4 v = ok4 ? load_s4(i4) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t ks[4] = {v.x, v.y, v.z, v.w};
            bool gt_m[4], eq_m[4];
            int eq_cnt = 0;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                gt_m[q] = ok4 && ks[q] > prefix;
                eq_m[q] = ok4 && ks[q] == prefix;
                if (eq_m[q]) ++eq_cnt;
            }
            int rank = 0, total = 0;
            if (__syncthreads_count(eq_cnt > 0) > 0) Scan(scan).ExclusiveSum(eq_cnt, rank, total);
            const int base_i = base_offset + i4 * 4;
            int eq_before = 0;
            uint32_t tmask = 0;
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
                const int n = __shfl_up_sync(0xffffffffu, w_incl, off);
                if (lane >= off) w_incl += n;
            }
            const int w_tot = __shfl_sync(0xffffffffu, w_incl, 31);
            int wbase = 0;
            if (lane == 0 && w_tot > 0) wbase = atomicAdd(&count_s, w_tot);
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            int pos = wbase + w_incl - my_cnt;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if ((tmask >> q) & 1u) buf[pos++] = (uint64_t(ks[q]) << 32) | uint32_t(~uint32_t(base_i + q));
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
        int rank = 0, total = 0;
        if (__syncthreads_count(eq) > 0) Scan(scan).ExclusiveSum(int(eq), rank, total);
        const bool take = gt || (eq && ties + rank < remain);
        const uint32_t m = __ballot_sync(0xffffffffu, take);
        const int wcnt = __popc(m);
        int wbase = 0;
        if (lane == 0 && wcnt > 0) wbase = atomicAdd(&count_s, wcnt);
        wbase = __shfl_sync(0xffffffffu, wbase, 0);
        if (take) buf[wbase + __popc(m & ((1u << lane) - 1u))] = (uint64_t(k) << 32) | uint32_t(~uint32_t(base_offset + i));
        ties += total;
        __syncthreads();
    }
    __syncthreads();
    sort_buf(need);
    for (int i = tid; i < need; i += 256) out[i] = buf[i];
}
template<int CAP>
__global__ void __launch_bounds__(256) topk_bits_k(const uint32_t * scores, uint64_t * out, int blocks, QsaPosSrc pos_src,
                                                   int ratio, int need_cap, const int * d_dep = nullptr) {
    const int t = blockIdx.x;
    const int complete = (pos_src.get() + (d_dep ? d_dep[t] : t) + 1) / ratio, need = min(complete, need_cap);
    topk_bits_range<CAP>(scores + int64_t(t) * blocks, complete, 0, need, out + int64_t(t) * kTopkCap);
}
template<int CAP>
__global__ void __launch_bounds__(256) topk_bits_part_k(const uint32_t * scores, uint64_t * part, int blocks, QsaPosSrc pos_src,
                                                        int ratio, int need_cap, const int * d_dep = nullptr) {
    const int sp = int(blockIdx.x), t = int(blockIdx.y);
    const int complete = (pos_src.get() + (d_dep ? d_dep[t] : t) + 1) / ratio;
    const int need = min(complete, need_cap);
    if (need <= 0) return;
    const int per = ((complete + kTopkSplits - 1) / kTopkSplits + 3) & ~3;
    const int i0 = min(sp * per, complete), len = max(0, min(i0 + per, complete) - i0);
    const int need_c = min(len, need);
    topk_bits_range<CAP>(scores + int64_t(t) * blocks + i0, len, i0, need_c, part + (int64_t(t) * kTopkSplits + sp) * CAP);
}
template<int CAP>
__global__ void __launch_bounds__(256) topk_bits_merge_k(const uint64_t * __restrict__ part, uint64_t * __restrict__ out,
                                                         QsaPosSrc pos_src, int ratio, int need_cap, const int * d_dep = nullptr) {
    static_assert(kTopkSplits <= 32, "warp reduction assumes kTopkSplits <= 32");
    const int sp = int(blockIdx.x), t = int(blockIdx.y), tid = int(threadIdx.x);
    const int complete = (pos_src.get() + (d_dep ? d_dep[t] : t) + 1) / ratio;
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
            if (__ldg(aq + mid) > x) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };

    if (tid < 32) {
        int lo = 0, hi = ns;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const uint64_t x = __ldg(self + mid);
            int c = tid < kTopkSplits ? (tid == sp ? mid : count_gt(tid, x)) : 0;
            for (int off = 16; off >= 1; off >>= 1) c += __shfl_xor_sync(0xffffffffu, c, off);
            if (c < need) lo = mid + 1;
            else hi = mid;
        }
        if (tid == 0) k_sp_s = lo;
    }
    __syncthreads();

    const int k_sp = k_sp_s, grp = tid >> 4, l16 = tid & 15;
    uint64_t * dst = out + int64_t(t) * kTopkCap;
    for (int i = grp; i < k_sp; i += 16) {
        const uint64_t x = __ldg(self + i);
        int c = 0;
        for (int q = l16; q < kTopkSplits; q += 16) {
            if (q != sp && len_s[q] > 0) c += count_gt(q, x);
        }
        for (int off = 8; off >= 1; off >>= 1) c += __shfl_xor_sync(0xffffffffu, c, off);
        if (l16 == 0) dst[i + c] = x;
    }
}
// path: -1 as decode picks, 0 one block per row, 1 the per-split sorts and their merge (tests/qsa_topk_rank.cu runs both)
inline void launch_topk_bits(const uint32_t * scores, uint64_t * out, int blocks, int tokens, QsaPosSrc pos_src,
                             int ratio, int need_cap, cudaStream_t s, const int * d_dep = nullptr, uint64_t * part = nullptr, int path = -1) {
    if (path < 0) path = part && tokens <= 16 && blocks >= 2048 ? 1 : 0;
    if (path == 1) {
        if (need_cap <= 512) {
            topk_bits_part_k<512><<<dim3(kTopkSplits, tokens), 256, 0, s>>>(scores, part, blocks, pos_src, ratio, need_cap, d_dep);
            topk_bits_merge_k<512><<<dim3(kTopkSplits, tokens), 256, 0, s>>>(part, out, pos_src, ratio, need_cap, d_dep);
        } else if (need_cap == 513) {
            topk_bits_part_k<513><<<dim3(kTopkSplits, tokens), 256, 0, s>>>(scores, part, blocks, pos_src, ratio, need_cap, d_dep);
            topk_bits_merge_k<513><<<dim3(kTopkSplits, tokens), 256, 0, s>>>(part, out, pos_src, ratio, need_cap, d_dep);
        } else {
            topk_bits_part_k<kTopkCap><<<dim3(kTopkSplits, tokens), 256, 0, s>>>(scores, part, blocks, pos_src, ratio, need_cap, d_dep);
            topk_bits_merge_k<kTopkCap><<<dim3(kTopkSplits, tokens), 256, 0, s>>>(part, out, pos_src, ratio, need_cap, d_dep);
        }
        return;
    }
    if (need_cap <= 512) topk_bits_k<512><<<tokens, 256, 0, s>>>(scores, out, blocks, pos_src, ratio, need_cap, d_dep);
    else if (need_cap == 513) topk_bits_k<513><<<tokens, 256, 0, s>>>(scores, out, blocks, pos_src, ratio, need_cap, d_dep);
    else topk_bits_k<kTopkCap><<<tokens, 256, 0, s>>>(scores, out, blocks, pos_src, ratio, need_cap, d_dep);
}
void qsa_score_bits_impl(const float * pooled_keys, const float * query, uint32_t * scores, int blocks, int tokens,
                         int first_position, int ratio, cudaStream_t stream, int tc, void * ws, size_t ws_bytes) {
    static const int tc_major = [] { int d = 0, m = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d); return m; }();
    const bool tc_ok = tc_major >= 7;
    if (tc < 0) tc = tc_ok && tokens >= kTcQ;
    if (!tc || !tc_ok) {
        score_bits_k<4, 16, 8><<<dim3(unsigned((blocks + 31) / 32), unsigned((tokens + 15) / 16)), dim3(32, 8), 0, stream>>>(
            pooled_keys, query, scores, blocks, tokens, QsaPosSrc{first_position, nullptr}, ratio);
        return;
    }
    static constexpr size_t mma_smem = size_t(2 * kMmaB + 2 * kMmaQ) * 128 * 2;
    static const bool mma_ok = [&] {
        if (tc_major < 8) return false;
        int d = 0, optin = 0; cudaGetDevice(&d);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, d);
        if (size_t(optin) < mma_smem) return false;
        if (mma_smem > 49152) ck(cudaFuncSetAttribute(score_bits_tc_mma_k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(mma_smem)));
        return true;
    }();
    if (mma_ok && tokens >= kMmaQ) {
        const __nv_bfloat16 * qh_in = nullptr, * ql_in = nullptr;
        const size_t q_elems = size_t(tokens) * 4 * 128;
        if (ws && ws_bytes >= q_elems * 4 && (reinterpret_cast<uintptr_t>(ws) & 15) == 0) {
            auto * qh = static_cast<__nv_bfloat16 *>(ws);
            auto * ql = qh + q_elems;
            split_swz_q_k<<<unsigned((q_elems / 4 + 255) / 256), 256, 0, stream>>>(query, qh, ql, tokens * 4);
            qh_in = qh; ql_in = ql;
        }
        score_bits_tc_mma_k<<<dim3(unsigned((blocks + kMmaB - 1) / kMmaB), unsigned((tokens + kMmaQ - 1) / kMmaQ)), 256, mma_smem, stream>>>(
            pooled_keys, query, qh_in, ql_in, scores, blocks, tokens, first_position, ratio);
        return;
    }
    static constexpr size_t smem = size_t(2 * kTcB + 2 * kTcQ) * kTcLd * 2;
    static const bool attr = [] { ck(cudaFuncSetAttribute(score_bits_tc_k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem))); return true; }();
    (void) attr;
    score_bits_tc_k<<<dim3(unsigned((blocks + kTcB - 1) / kTcB), unsigned((tokens + kTcQ - 1) / kTcQ)), 256, smem, stream>>>(
        pooled_keys, query, scores, blocks, tokens, first_position, ratio);
}

} // namespace

QsaBatchScratch::QsaBatchScratch(int max_queries_, int max_cells, int ratio, int top_k)
    : max_queries(max_queries_), max_blocks(std::max(1, max_cells / ratio)),
      width_cap(int(std::min<int64_t>(max_cells, int64_t(top_k) + ratio - 1))) {
    if (max_queries <= 0 || max_cells <= 0 || ratio <= 0 || top_k <= 0)
        throw std::invalid_argument("QSA batch scratch: invalid dimensions");
    const size_t items = size_t(max_queries) * max_blocks;
    lean = (width_cap - 1) / ratio + 1 <= kTopkCap && max_blocks >= kTopkCap;
    try {
        ck(cudaMalloc(&query, size_t(max_queries) * 4 * 128 * sizeof(float)));
        if (lean) {
            ck(cudaMalloc(&keys, items * sizeof(uint32_t)));
            ck(cudaMalloc(&sorted, size_t(max_queries) * kTopkCap * sizeof(uint64_t)));
            if (max_queries <= 32) ck(cudaMalloc(&topk_part, size_t(max_queries) * kTopkSplits * kTopkCap * sizeof(uint64_t)));
        } else {
            ck(cudaMalloc(&keys, items * sizeof(uint64_t)));
            ck(cudaMalloc(&sorted, items * sizeof(uint64_t)));
            ck(cudaMalloc(&offsets, size_t(max_queries + 1) * sizeof(int)));
            ck(cub::DeviceSegmentedRadixSort::SortKeysDescending(nullptr, temp_bytes, keys, sorted, int(items), max_queries,
                                                                 offsets, offsets + 1));
            ck(cudaMalloc(&temp, temp_bytes));
        }
        ck(cudaMalloc(&positions, size_t(max_queries) * width_cap * sizeof(int32_t)));
        ck(cudaMalloc(&valid, size_t(max_queries) * width_cap));
    } catch (...) {
        cudaFree(valid); cudaFree(positions); cudaFree(temp); cudaFree(offsets); cudaFree(topk_part); cudaFree(sorted); cudaFree(keys); cudaFree(query);
        throw;
    }
}

void QsaBatchScratch::full() {
    if (!lean) return;
    const size_t items = size_t(max_queries) * max_blocks;
    ck(cudaDeviceSynchronize()); cudaFree(keys); cudaFree(sorted); keys = sorted = nullptr;
    ck(cudaMalloc(&keys, items * sizeof(uint64_t)));
    ck(cudaMalloc(&sorted, items * sizeof(uint64_t)));
    ck(cudaMalloc(&offsets, size_t(max_queries + 1) * sizeof(int)));
    ck(cub::DeviceSegmentedRadixSort::SortKeysDescending(nullptr, temp_bytes, keys, sorted, int(items), max_queries, offsets, offsets + 1));
    ck(cudaMalloc(&temp, temp_bytes));
    lean = false;
}
QsaBatchScratch::~QsaBatchScratch() {
    cudaFree(valid); cudaFree(positions); cudaFree(temp); cudaFree(offsets); cudaFree(topk_part); cudaFree(sorted); cudaFree(keys); cudaFree(query);
}

void qsa_score_pack(const float * pooled_keys, const float * query, uint64_t * keys, int blocks, int first_position, int ratio,
                    int heads, int dim, int tokens, cudaStream_t stream, int fixed) {
    if (fixed < 0) fixed = 1;  // fixed-shape kernels (bitwise equal to the generic ones, test-qsa-pack-exact)
    if (fixed && heads == 4 && dim == 128)
        score_pack_fixed_k<4, 16, 8><<<dim3(unsigned((blocks + 31) / 32), unsigned((tokens + 15) / 16)), dim3(32, 8), 0, stream>>>(pooled_keys, query, keys, blocks, tokens, first_position, ratio);
    else
        score_pack_batch<<<dim3((blocks + 3) / 4, tokens), dim3(32, 4), 0, stream>>>(pooled_keys, query, keys, blocks, first_position, ratio, heads, dim);
    ck(cudaPeekAtLastError());
}

void qsa_score_blocks(const float * pooled_keys, const float * query, float * scores,
                      int blocks, int heads, int dim, cudaStream_t stream) {
    if (!pooled_keys || !query || !scores || blocks <= 0 || heads <= 0 || dim <= 0)
        throw std::invalid_argument("QSA scores: invalid dimensions or pointer");
    score_blocks<<<(blocks + 3) / 4, dim3(32, 4), 0, stream>>>(pooled_keys, query, scores,
                                                                blocks, heads, dim);
    ck(cudaPeekAtLastError());
}

void qsa_norm_rope_blocks(const float * pooled, const float * weight, float * normalized,
                          int first_block, int blocks, int ratio, int dim, int rotary,
                          float theta, float epsilon, cudaStream_t stream, int pooled_ring) {
    if (!pooled || !weight || !normalized || normalized == pooled || normalized == weight ||
        first_block < 0 || blocks <= 0 || ratio <= 0 || dim <= 0 ||
        rotary < 2 || rotary > dim || rotary % 2 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(epsilon) || epsilon <= 0.f ||
        (int64_t(first_block) + blocks - 1) * ratio > std::numeric_limits<int>::max())
        throw std::invalid_argument("QSA norm/RoPE: invalid dimensions or pointer");
    const float2 * tab = fn_rope_positions((int64_t(first_block) + blocks - 1) * ratio, rotary, theta, stream);
    norm_rope_blocks<<<blocks, 32, 0, stream>>>(pooled, weight, normalized, first_block,
                                                 ratio, dim, rotary, theta, epsilon, tab, pooled_ring);
    ck(cudaPeekAtLastError());
}

QsaRawKeyCache::QsaRawKeyCache(int max_cells, int ratio, int dim, int ring)
    : max_cells_(max_cells), ratio_(ratio), dim_(dim) {
    if (max_cells <= 0 || ratio <= 0 || ratio > 64 || dim <= 0 ||
        size_t(int64_t(max_cells) * dim) > std::numeric_limits<size_t>::max() / sizeof(float))
        throw std::invalid_argument("QSA raw-key cache: invalid dimensions");
    auto qsa_malloc = [](void ** ptr, size_t bytes) {
        cudaError_t e = cudaMalloc(ptr, bytes);
        if (e == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            int dev = 0;
            cudaMemPool_t pool = nullptr;
            if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
                cudaDeviceSynchronize();
                cudaMemPoolTrimTo(pool, 0);
            }
            e = cudaMalloc(ptr, bytes);
        }
        ck(e);
    };
    try {
        ring_ = std::min(max_cells, ring > 0 ? ring : 4096 + 2 * ratio + kRollback);
        qsa_malloc(reinterpret_cast<void **>(&raw_), size_t(ring_) * dim * sizeof(float));
        if (ring_ < max_cells) { host_raw_ = qsa_host_pool().alloc(size_t(max_cells) * dim * sizeof(float)); }
        if (max_cells >= ratio) {
            pooled_ring_ = std::max(1, std::min(max_cells / ratio, (ring_ + ratio - 1) / ratio));
            qsa_malloc(reinterpret_cast<void **>(&pooled_), size_t(pooled_ring_) * dim * sizeof(float));
        }
        if (max_cells >= ratio)
            qsa_malloc(reinterpret_cast<void **>(&normalized_), size_t(max_cells / ratio) * dim * sizeof(float));
    } catch (...) {
        cudaFree(normalized_); cudaFree(pooled_); cudaFree(raw_); if (host_raw_) qsa_host_pool().put(host_raw_);
        throw;
    }
}

QsaRawKeyCache::~QsaRawKeyCache() {
    if (host_raw_) qsa_host_pool().put(host_raw_);
    cudaFree(normalized_); cudaFree(pooled_); cudaFree(raw_);
}

void QsaRawKeyCache::normalize_new(const float * weight, int rotary, float theta,
                                   float epsilon, cudaStream_t stream) {
    const int count = complete_blocks() - normalized_blocks_;
    if (!count) return;
    qsa_norm_rope_blocks(pooled_, weight, normalized_, normalized_blocks_, count,
                         ratio_, dim_, rotary, theta, epsilon, stream, pooled_ring_);
    normalized_blocks_ += count;
}

void QsaRawKeyCache::reserve_dpos(int max_tokens, cudaStream_t stream) {
    reserve_ring(max_tokens + 3 * ratio_ + kRollback, stream);
    reserve_pooled(std::max(16, max_tokens / ratio_ + 4), stream);
}

void QsaRawKeyCache::append_norm_dpos(const float * keys, int tokens, const float * weight, int rotary, float theta,
                                      float epsilon, const int * d_pos, int max_pos, cudaStream_t stream) {
    if (!keys || !weight || !d_pos || tokens <= 0)
        throw std::invalid_argument("QSA raw-key cache dpos: invalid append");
    float * host_dev = nullptr;
    if (host_raw_) ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&host_dev), host_raw_, 0));
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + tokens, rotary, theta, stream);
    qsa_append_norm_dpos_k<<<1, 32, 0, stream>>>(keys, raw_, host_dev, pooled_, weight, normalized_, d_pos, tokens,
                                                 ratio_, dim_, ring_, pooled_ring_, rotary, theta, epsilon, tab);
    ck(cudaPeekAtLastError());
    size_ += tokens;
    normalized_blocks_ = size_ / ratio_;
}

// a larger ring keeps the cells a later pool or truncate may read: the newest (size % ratio + kRollback + ratio) cells
void QsaRawKeyCache::reserve_ring(int cells, cudaStream_t stream) {
    cells = std::min(cells, max_cells_);
    if (cells <= ring_) return;
    float * next = nullptr; ck(cudaMalloc(&next, size_t(cells) * dim_ * sizeof(float)));
    const int keep = std::min({size_, ring_, size_ % ratio_ + kRollback + ratio_});
    for (int c = size_ - keep; c < size_;) {  // contiguous runs in both rings
        const int run = std::min({size_ - c, ring_ - c % ring_, cells - c % cells});
        ck(cudaMemcpyAsync(next + int64_t(c % cells) * dim_, raw_ + int64_t(c % ring_) * dim_, size_t(run) * dim_ * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream));
        c += run;
    }
    ck(cudaStreamSynchronize(stream)); cudaFree(raw_); raw_ = next; ring_ = cells;
}

// the pooled ring holds every block not yet normalized: grown (keeping those blocks) before a pending set would not fit
void QsaRawKeyCache::reserve_pooled(int blocks, cudaStream_t stream) {
    blocks = std::min(blocks, max_cells_ / ratio_);
    if (!pooled_ || blocks <= pooled_ring_) return;
    const int cap = std::min(max_cells_ / ratio_, std::max(blocks, 2 * pooled_ring_));
    float * next = nullptr; ck(cudaMalloc(&next, size_t(cap) * dim_ * sizeof(float)));
    for (int b = normalized_blocks_; b < complete_blocks(); ++b)
        ck(cudaMemcpyAsync(next + int64_t(b % cap) * dim_, pooled_ + int64_t(b % pooled_ring_) * dim_, size_t(dim_) * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream));
    ck(cudaStreamSynchronize(stream)); cudaFree(pooled_); pooled_ = next; pooled_ring_ = cap;
}

void QsaRawKeyCache::append(const float * keys, int tokens, cudaStream_t stream) {
    if (!keys || tokens <= 0 || tokens > max_cells_ - size_)
        throw std::invalid_argument("QSA raw-key cache: invalid append");
    reserve_ring(tokens + size_ % ratio_ + 2 * ratio_ + kRollback, stream);
    const int end = size_ + tokens;
    for (int c = size_; c < end;) {  // into the ring, wrapping
        const int run = std::min(end - c, ring_ - c % ring_);
        ck(cudaMemcpyAsync(raw_ + int64_t(c % ring_) * dim_, keys + int64_t(c - size_) * dim_, size_t(run) * dim_ * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream));
        c += run;
    }
    if (host_raw_) ck(cudaMemcpyAsync(host_raw_ + int64_t(size_) * dim_, keys, size_t(tokens) * dim_ * sizeof(float), cudaMemcpyDeviceToHost, stream));
    const int first = size_ / ratio_;
    const int count = end / ratio_ - first;
    if (count > 0) {
        reserve_pooled(end / ratio_ - normalized_blocks_, stream);
        pool_raw_keys<<<count, 128, 0, stream>>>(raw_, pooled_, first, count, ratio_, dim_, ring_, pooled_ring_);
        ck(cudaPeekAtLastError());
    }
    size_ = end;
}

void QsaRawKeyCache::append_deferred(const float * keys, int tokens, std::vector<std::pair<const float *, float *>> & runs,
                                     std::vector<size_t> & bytes, QsaBlockJobs & pools, cudaStream_t stream) {
    if (!keys || tokens <= 0 || tokens > max_cells_ - size_)
        throw std::invalid_argument("QSA raw-key cache: invalid append");
    reserve_ring(tokens + size_ % ratio_ + 2 * ratio_ + kRollback, stream);
    const int end = size_ + tokens;
    for (int c = size_; c < end;) {
        const int run = std::min(end - c, ring_ - c % ring_);
        runs.push_back({keys + int64_t(c - size_) * dim_, raw_ + int64_t(c % ring_) * dim_}); bytes.push_back(size_t(run) * dim_ * sizeof(float));
        c += run;
    }
    if (host_raw_) ck(cudaMemcpyAsync(host_raw_ + int64_t(size_) * dim_, keys, size_t(tokens) * dim_ * sizeof(float), cudaMemcpyDeviceToHost, stream));
    const int first = size_ / ratio_, count = end / ratio_ - first;
    if (count > 0) {
        reserve_pooled(end / ratio_ - normalized_blocks_, stream);
        const int j = pools.count++;
        pools.in[j] = raw_; pools.out[j] = pooled_; pools.first[j] = first; pools.blocks[j] = count; pools.ring[j] = ring_; pools.pring[j] = pooled_ring_;
    }
    size_ = end;
}

void QsaRawKeyCache::normalize_deferred(QsaBlockJobs & norms) {
    const int count = complete_blocks() - normalized_blocks_;
    if (!count) return;
    const int j = norms.count++;
    norms.in[j] = pooled_; norms.out[j] = normalized_; norms.first[j] = normalized_blocks_; norms.blocks[j] = count; norms.pring[j] = pooled_ring_;
    normalized_blocks_ += count;
}

void QsaRawKeyCache::append_multi(const std::vector<QsaRawKeyCache *> & caches, const float * keys, const std::vector<int> & off,
                                  const std::vector<int> & tokens, const float * weight, int rotary, float theta, float epsilon,
                                  cudaStream_t stream) {
    if (caches.empty() || caches.size() > size_t(QsaBlockJobs::kMax) || off.size() != caches.size() || tokens.size() != caches.size() ||
        !weight || rotary < 2 || rotary % 2 || !std::isfinite(theta) || theta <= 0.f || !std::isfinite(epsilon) || epsilon <= 0.f)
        throw std::invalid_argument("QSA raw-key cache (multi): invalid batch");
    const int ratio = caches[0]->ratio_, dim = caches[0]->dim_;
    std::vector<std::pair<const float *, float *>> runs; std::vector<size_t> bytes; QsaBlockJobs pools, norms;
    for (size_t i = 0; i < caches.size(); ++i) {
        if (caches[i]->ratio_ != ratio || caches[i]->dim_ != dim || rotary > dim) throw std::invalid_argument("QSA raw-key cache (multi): mixed shapes");
        caches[i]->append_deferred(keys + int64_t(off[i]) * dim, tokens[i], runs, bytes, pools, stream);
    }
    std::vector<ScatterItem> items;
    for (size_t i = 0; i < runs.size(); ++i) items.push_back({reinterpret_cast<const char *>(runs[i].first), reinterpret_cast<char *>(runs[i].second), bytes[i]});
    if (!items.empty()) scatter_copy(items.data(), int(items.size()), stream);
    int most = 0; for (int j = 0; j < pools.count; ++j) most = std::max(most, pools.blocks[j]);
    if (pools.count) { pool_raw_keys_multi<<<dim3(most, pools.count), 128, 0, stream>>>(pools, ratio, dim); ck(cudaPeekAtLastError()); }
    for (auto * c : caches) c->normalize_deferred(norms);
    most = 0; for (int j = 0; j < norms.count; ++j) most = std::max(most, norms.blocks[j]);
    if (norms.count) {
        int64_t last = 0; for (int j = 0; j < norms.count; ++j) last = std::max(last, (int64_t(norms.first[j]) + norms.blocks[j] - 1) * ratio);
        const float2 * tab = fn_rope_positions(last, rotary, theta, stream);
        norm_rope_blocks_multi<<<dim3(most, norms.count), 32, 0, stream>>>(norms, weight, ratio, dim, rotary, theta, epsilon, tab); ck(cudaPeekAtLastError());
    }
}

void QsaIndexer::append_multi(const std::vector<QsaIndexer *> & indexers, const float * raw_keys, const std::vector<int> & off,
                              const std::vector<int> & tokens, const float * key_norm, cudaStream_t stream) {
    if (indexers.empty() || !key_norm) throw std::invalid_argument("QSA indexer: invalid batch append");
    std::vector<QsaRawKeyCache *> caches;
    for (auto * ix : indexers) caches.push_back(&ix->keys_);
    const QsaIndexer & a = *indexers[0];
    for (auto * ix : indexers)
        if (ix->rotary_ != a.rotary_ || ix->theta_ != a.theta_ || ix->epsilon_ != a.epsilon_) throw std::invalid_argument("QSA indexer: mixed batch");
    QsaRawKeyCache::append_multi(caches, raw_keys, off, tokens, key_norm, a.rotary_, a.theta_, a.epsilon_, stream);
}

void QsaRawKeyCache::export_cells(int cells, float * raw, float * pooled, float * normalized, cudaStream_t stream) const {
    if (cells < 0 || cells > size_) throw std::invalid_argument("QSA raw-key cache: invalid export");
    const size_t row = size_t(dim_) * sizeof(float);
    if (raw) {
        if (host_raw_) {  // every appended cell is mirrored: copy behind the mirror's own queued copies on this stream
            ck(cudaMemcpyAsync(raw, host_raw_, size_t(cells) * row, cudaMemcpyHostToHost, stream));
        } else {  // the ring holds every cell (ring_ == max_cells_, no wrap)
            ck(cudaMemcpyAsync(raw, raw_, size_t(cells) * row, cudaMemcpyDeviceToHost, stream));
        }
    }
    const int blocks = cells / ratio_, nb = std::min(normalized_blocks_, blocks);
    // pooled: only the blocks not yet normalized are read again (import_cells), at their rows of `pooled`
    if (pooled) for (int b = nb; b < blocks; ++b)
        ck(cudaMemcpyAsync(pooled + int64_t(b) * dim_, pooled_ + int64_t(b % pooled_ring_) * dim_, row, cudaMemcpyDeviceToHost, stream));
    if (nb && normalized) ck(cudaMemcpyAsync(normalized, normalized_, size_t(nb) * row, cudaMemcpyDeviceToHost, stream));
}
void QsaRawKeyCache::import_cells(int cells, int normalized_blocks, const float * raw, const float * pooled, const float * normalized, cudaStream_t stream) {
    const int blocks = cells / ratio_;
    if (size_ != 0 || cells < 0 || cells > max_cells_ || !raw || normalized_blocks < 0 || normalized_blocks > blocks)
        throw std::invalid_argument("QSA raw-key cache: invalid import");
    const size_t row = size_t(dim_) * sizeof(float);
    if (host_raw_) ck(cudaMemcpyAsync(host_raw_, raw, size_t(cells) * row, cudaMemcpyDefault, stream));
    for (int c = std::max(0, cells - ring_); c < cells;) {  // the ring keeps the last ring_ cells, as after the appends
        const int run = std::min(cells - c, ring_ - c % ring_);
        ck(cudaMemcpyAsync(raw_ + int64_t(c % ring_) * dim_, raw + int64_t(c) * dim_, size_t(run) * row, cudaMemcpyDefault, stream));
        c += run;
    }
    if (normalized_blocks) ck(cudaMemcpyAsync(normalized_, normalized, size_t(normalized_blocks) * row, cudaMemcpyDefault, stream));
    size_ = cells; normalized_blocks_ = normalized_blocks;
    reserve_pooled(blocks - normalized_blocks, stream);  // the pending blocks into the ring (the source holds them at their rows)
    if (pooled) for (int b = normalized_blocks; b < blocks; ++b)
        ck(cudaMemcpyAsync(pooled_ + int64_t(b % pooled_ring_) * dim_, pooled + int64_t(b) * dim_, row, cudaMemcpyDefault, stream));
}
void QsaRawKeyCache::import_from(const QsaRawKeyCache & o, int cells, cudaStream_t stream) {
    if (o.ratio_ != ratio_ || o.dim_ != dim_ || cells < 0 || cells > o.size_ || (!o.host_raw_ && o.ring_ < o.max_cells_))
        throw std::invalid_argument("QSA raw-key cache: invalid import from another cache");
    const int nb = std::min(o.normalized_blocks_, cells / ratio_);
    import_cells(cells, nb, o.host_raw_ ? o.host_raw_ : o.raw_, nullptr, o.normalized_, stream);
    for (int b = nb; b < cells / ratio_; ++b)  // the other's pending pooled blocks, from its ring
        ck(cudaMemcpyAsync(pooled_ + int64_t(b % pooled_ring_) * dim_, o.pooled_ + int64_t(b % o.pooled_ring_) * dim_, size_t(dim_) * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream));
}
void QsaRawKeyCache::truncate(int cells) {
    if (cells < 0 || cells > size_) throw std::invalid_argument("QSA raw-key cache: invalid truncate");
    if (host_raw_ && size_ - cells > kRollback && cells % ratio_) {  // the ring no longer holds that block's first cells
        ck(cudaDeviceSynchronize());  // the mirror's copies have landed
        for (int c = cells / ratio_ * ratio_; c < cells;) {
            const int run = std::min(cells - c, ring_ - c % ring_);
            ck(cudaMemcpy(raw_ + int64_t(c % ring_) * dim_, host_raw_ + int64_t(c) * dim_, size_t(run) * dim_ * sizeof(float), cudaMemcpyHostToDevice));
            c += run;
        }
    }
    size_ = cells;
    normalized_blocks_ = std::min(normalized_blocks_, cells / ratio_);
}

QsaSelector::QsaSelector(int max_cells, int ratio, int top_k)
    : max_cells_(max_cells), ratio_(ratio), top_k_(top_k) {
    if (max_cells <= 0 || ratio <= 0 || ratio > 64 || top_k <= 0 ||
        int64_t(top_k) + ratio - 1 > std::numeric_limits<int>::max())
        throw std::invalid_argument("QSA selector: invalid dimensions");
    const int blocks = int((int64_t(max_cells) + ratio - 1) / ratio);
    try {
        ck(cudaMalloc(&keys_, size_t(blocks) * sizeof(uint64_t)));
        ck(cudaMalloc(&sorted_, size_t(blocks) * sizeof(uint64_t)));
        ck(cub::DeviceRadixSort::SortKeysDescending(nullptr, temp_bytes_, keys_, sorted_, blocks));
        ck(cudaMalloc(&temp_, temp_bytes_));
    } catch (...) {
        cudaFree(temp_); cudaFree(sorted_); cudaFree(keys_);
        throw;
    }
}

QsaSelector::~QsaSelector() {
    cudaFree(temp_);
    cudaFree(sorted_);
    cudaFree(keys_);
}

int QsaSelector::select(const float * block_scores, int cells, int query_position,
                        int32_t * positions, uint8_t * valid, cudaStream_t stream) {
    if (cells <= 0 || cells > max_cells_ || query_position < 0 || query_position >= cells ||
        !block_scores || !positions || !valid)
        throw std::invalid_argument("QSA selector: invalid query or pointer");
    const int complete = (query_position + 1) / ratio_;
    const int tail = (query_position + 1) % ratio_;
    const int width = std::min(cells, top_k_ + ratio_ - 1);
    if (complete) {
        pack_scores<<<(complete + 255) / 256, 256, 0, stream>>>(block_scores, keys_, complete);
        ck(cudaPeekAtLastError());
        size_t needed = 0;
        ck(cub::DeviceRadixSort::SortKeysDescending(nullptr, needed, keys_, sorted_, complete, 0, 64, stream));
        if (needed > temp_bytes_) throw std::runtime_error("QSA selector: sort scratch is too small");
        size_t available = temp_bytes_;
        ck(cub::DeviceRadixSort::SortKeysDescending(temp_, available, keys_, sorted_, complete, 0, 64, stream));
    }
    expand_selection<<<(width + 255) / 256, 256, 0, stream>>>(sorted_, positions, valid,
                                                               width, complete, tail, ratio_, query_position);
    ck(cudaPeekAtLastError());
    return width;
}

void qsa_gather_flat_bf16(const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                          const QsaDeviceSelection & selected, __nv_bfloat16 * gathered_keys,
                          __nv_bfloat16 * gathered_values, int cells, int heads, int dim, cudaStream_t stream) {
    if (!keys || !values || !selected.positions || !selected.valid || !gathered_keys || !gathered_values ||
        selected.width <= 0 || cells <= 0 || heads <= 0 || dim <= 0 ||
        int64_t(heads) * dim > std::numeric_limits<int>::max())
        throw std::invalid_argument("QSA flat gather: invalid dimensions or pointer");
    gather_flat_bf16<<<selected.width, 256, 0, stream>>>(keys, values, selected.positions, selected.valid,
                                                          gathered_keys, gathered_values,
                                                          selected.width, cells, heads * dim);
    ck(cudaPeekAtLastError());
}

void qsa_attention_selected(const float * query, const __nv_bfloat16 * gathered_keys,
                            const __nv_bfloat16 * gathered_values, const uint8_t * valid,
                            float * output, int width, int heads, int kv_heads, int dim, cudaStream_t stream) {
    if (!query || !gathered_keys || !gathered_values || !valid || !output ||
        width <= 0 || width > 8192 || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
        dim <= 0 || dim > 256)
        throw std::invalid_argument("QSA selected attention: invalid dimensions or pointer");
    attention_selected<<<heads, 128, size_t(width) * sizeof(float), stream>>>(
        query, gathered_keys, gathered_values, valid, output, width, heads, kv_heads, dim);
    ck(cudaPeekAtLastError());
}

namespace {
bool unified_memory() {
    static const bool on = [] { int dev = 0, v = 0; cudaGetDevice(&dev);
        return cudaDeviceGetAttribute(&v, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) == cudaSuccess && v; }();
    return on;
}
}  // namespace

QsaIndexer::QsaIndexer(int max_cells, int ratio, int top_k, int heads, int dim, int rotary,
                       float theta, float epsilon)
    : keys_(max_cells, ratio, dim, tqllm::flashnext::qsa_key_ring_cells(unified_memory(), max_cells)),
      max_cells_(max_cells), ratio_(ratio), top_k_(top_k), heads_(heads), dim_(dim), rotary_(rotary),
      theta_(theta), epsilon_(epsilon) {
    if (max_cells <= 0 || ratio <= 0 || ratio > 64 || top_k <= 0 ||
        int64_t(top_k) + ratio - 1 > std::numeric_limits<int>::max())
        throw std::invalid_argument("QSA selector: invalid dimensions");
    if (heads <= 0 || dim <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() ||
        rotary < 2 || rotary > dim || rotary % 2 || !std::isfinite(theta) || theta <= 0.f ||
        !std::isfinite(epsilon) || epsilon <= 0.f)
        throw std::invalid_argument("QSA indexer: invalid query dimensions");
    if (tqllm::has_mma_m16n8()) ensure_select();
}

void QsaIndexer::ensure_select() {
    if (selector_) return;
    selector_ = std::make_unique<QsaSelector>(max_cells_, ratio_, top_k_);
    const size_t width = std::min<int64_t>(max_cells_, int64_t(top_k_) + ratio_ - 1);
    try {
        ck(cudaMalloc(&query_, size_t(heads_) * dim_ * sizeof(float)));
        ck(cudaMalloc(&scores_, size_t(std::max(1, max_cells_ / ratio_)) * sizeof(float)));
        ck(cudaMalloc(&positions_, width * sizeof(int32_t)));
        ck(cudaMalloc(&valid_, width * sizeof(uint8_t)));
    } catch (...) {
        cudaFree(valid_); cudaFree(positions_); cudaFree(scores_); cudaFree(query_);
        valid_ = nullptr; positions_ = nullptr; scores_ = nullptr; query_ = nullptr;
        selector_.reset();
        throw;
    }
}

QsaIndexer::~QsaIndexer() {
    cudaFree(valid_);
    cudaFree(positions_);
    cudaFree(scores_);
    cudaFree(query_);
}

void QsaIndexer::append(const float * raw_keys, int tokens, const float * key_norm, cudaStream_t stream) {
    if (!key_norm) throw std::invalid_argument("QSA indexer: missing key norm");
    keys_.append(raw_keys, tokens, stream);
    keys_.normalize_new(key_norm, rotary_, theta_, epsilon_, stream);
    if (tokens >= 16 && !fn_rope_override_on()) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs == cudaStreamCaptureStatusNone)
            prepare_rope(keys_.size() + 512, stream);
    }
}

const float2 * QsaIndexer::prepare_rope(int max_pos, cudaStream_t stream) {
    return fn_rope_positions(int64_t(max_pos), rotary_, theta_, stream);
}

void QsaIndexer::append_dpos(const float * raw_keys, int tokens, const float * key_norm, const int * d_pos, int max_pos, cudaStream_t stream) {
    if (!key_norm || !d_pos) throw std::invalid_argument("QSA indexer dpos: missing key norm or d_pos");
    keys_.append_norm_dpos(raw_keys, tokens, key_norm, rotary_, theta_, epsilon_, d_pos, max_pos, stream);
}

QsaDeviceSelection QsaIndexer::select(const float * raw_query, const float * query_norm,
                                      int query_position, cudaStream_t stream) {
    if (!raw_query || !query_norm || query_position < 0 || query_position >= keys_.size())
        throw std::invalid_argument("QSA indexer: invalid query");
    ensure_select();
    fn_norm_rope(raw_query, query_norm, query_, heads_, dim_, 1, query_position,
                 rotary_, theta_, epsilon_, false, stream);
    if (const int blocks = (query_position + 1) / ratio_; blocks > 0)
        qsa_score_blocks(keys_.normalized(), query_, scores_, blocks, heads_, dim_, stream);
    const int width = selector_->select(scores_, keys_.size(), query_position, positions_, valid_, stream);
    return {positions_, valid_, width};
}
QsaDeviceSelection QsaIndexer::select_batch(const float * raw_queries, const float * query_norm, int first_position,
                                            int tokens, QsaBatchScratch & scratch, cudaStream_t stream) {
    const int cells = keys_.size();
    if (!raw_queries || !query_norm || tokens <= 0 || tokens > scratch.max_queries || first_position < 0 ||
        first_position + tokens > cells || heads_ * dim_ > 4 * 128)
        throw std::invalid_argument("QSA indexer: invalid query batch");
    if (!fn_rope_override_on()) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs == cudaStreamCaptureStatusNone)
            prepare_rope(first_position + tokens + 512, stream);
    }
    fn_norm_rope(raw_queries, query_norm, scratch.query, heads_, dim_, tokens, first_position,
                 rotary_, theta_, epsilon_, false, stream);
    const int blocks = (first_position + tokens) / ratio_;  // complete blocks of the last query
    if (blocks > scratch.max_blocks) throw std::invalid_argument("QSA indexer: batch exceeds its scratch");
    const int width = std::min(cells, scratch.width_cap);
    // blocks a selection can reach: rank < width - tail, so block index <= (width - 1) / ratio
    const int need_cap = (width - 1) / ratio_ + 1;
    constexpr bool topk_on = true;  // top-k select instead of a full sort (TQLLM_DEBUG=qsa_check compares them)
    static const bool check = tqllm::debug_cstr("qsa_check") != nullptr;
    const bool topk = topk_on && need_cap <= kTopkCap && int64_t(tokens) * kTopkCap <= int64_t(scratch.max_queries) * scratch.max_blocks;
    int stride = blocks;
    if (blocks > 0 && topk) {
        if (heads_ == 4 && dim_ == 128) {  // score bits (4 B) and a 3-pass top-k: the same keys, 2.5x faster top-k at 122K positions
            uint32_t * bits = reinterpret_cast<uint32_t *>(scratch.keys);
            qsa_score_bits_impl(keys_.normalized(), scratch.query, bits, blocks, tokens, first_position, ratio_, stream, -1,
                                scratch.positions, size_t(scratch.max_queries) * scratch.width_cap * sizeof(int32_t));
            launch_topk_bits(bits, scratch.sorted, blocks, tokens, QsaPosSrc{first_position, nullptr}, ratio_, need_cap, stream, nullptr, scratch.topk_part);
            // TQLLM_DEBUG=qsa_tc_check: the same selection with the fp32 scores, sets compared per query (counts on stderr)
            static const bool tc_check = tqllm::debug_cstr("qsa_tc_check") != nullptr;
            if (tc_check) {
                static long long checked = 0, differ = 0;
                uint32_t * ref = nullptr; uint64_t * refk = nullptr;
                ck(cudaMallocAsync(reinterpret_cast<void **>(&ref), size_t(tokens) * blocks * 4, stream));
                ck(cudaMallocAsync(reinterpret_cast<void **>(&refk), size_t(tokens) * kTopkCap * 8, stream));
                qsa_score_bits(keys_.normalized(), scratch.query, ref, blocks, tokens, first_position, ratio_, stream, 0);
                launch_topk_bits(ref, refk, blocks, tokens, QsaPosSrc{first_position, nullptr}, ratio_, need_cap, stream);
                std::vector<uint64_t> a(size_t(tokens) * kTopkCap), b(a.size());
                ck(cudaMemcpyAsync(a.data(), scratch.sorted, a.size() * 8, cudaMemcpyDeviceToHost, stream));
                ck(cudaMemcpyAsync(b.data(), refk, b.size() * 8, cudaMemcpyDeviceToHost, stream));
                ck(cudaStreamSynchronize(stream)); ck(cudaFreeAsync(ref, stream)); ck(cudaFreeAsync(refk, stream));
                int d = 0;
                for (int t = 0; t < tokens; ++t) {
                    const int need = std::min((first_position + t + 1) / ratio_, need_cap);
                    std::vector<uint32_t> x, y;
                    for (int i = 0; i < need; ++i) { x.push_back(uint32_t(a[size_t(t) * kTopkCap + i])); y.push_back(uint32_t(b[size_t(t) * kTopkCap + i])); }
                    std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end()); d += x != y;
                }
                checked += tokens; differ += d;
                std::fprintf(stderr, "QSA_TC_CHECK first %d tokens %d blocks %d: %d queries select another set (total %lld of %lld)\n",
                             first_position, tokens, blocks, d, differ, checked);
            }
        } else {
            scratch.full();  // 64-bit keys
            qsa_score_pack(keys_.normalized(), scratch.query, scratch.keys, blocks, first_position, ratio_, heads_, dim_, tokens, stream);
            topk_sorted_k<<<tokens, 1024, 0, stream>>>(scratch.keys, scratch.sorted, blocks, first_position, ratio_, need_cap);
        }
        ck(cudaPeekAtLastError());
        stride = kTopkCap;
        if (check) {  // full sort into temp positions, compare the reachable prefix of every query
            std::vector<uint64_t> fast(size_t(tokens) * kTopkCap);
            ck(cudaMemcpyAsync(fast.data(), scratch.sorted, fast.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream)); scratch.full();  // the reference sort needs the full key buffers
            qsa_score_pack(keys_.normalized(), scratch.query, scratch.keys, blocks, first_position, ratio_, heads_, dim_, tokens, stream);  // full keys for the reference sort
            segment_offsets<<<(tokens + 256) / 256, 256, 0, stream>>>(scratch.offsets, tokens, blocks);
            size_t available = scratch.temp_bytes;
            ck(cub::DeviceSegmentedRadixSort::SortKeysDescending(scratch.temp, available, scratch.keys, scratch.sorted, tokens * blocks,
                                                                 tokens, scratch.offsets, scratch.offsets + 1, 0, 64, stream));
            std::vector<uint64_t> full(size_t(tokens) * blocks);
            ck(cudaMemcpyAsync(full.data(), scratch.sorted, full.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream));
            for (int t = 0; t < tokens; ++t) {
                const int need = std::min((first_position + t + 1) / ratio_, need_cap);
                for (int i = 0; i < need; ++i)
                    if (fast[size_t(t) * kTopkCap + i] != full[size_t(t) * blocks + i])
                        throw std::runtime_error("QSA top-k differs from the full sort at query " + std::to_string(first_position + t));
            }
            ck(cudaMemcpyAsync(scratch.sorted, fast.data(), fast.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            ck(cudaStreamSynchronize(stream));
        }
    } else if (blocks > 0) {
        scratch.full();
        qsa_score_pack(keys_.normalized(), scratch.query, scratch.keys, blocks, first_position, ratio_, heads_, dim_, tokens, stream);
        segment_offsets<<<(tokens + 256) / 256, 256, 0, stream>>>(scratch.offsets, tokens, blocks);
        ck(cudaPeekAtLastError());
        size_t needed = 0;
        ck(cub::DeviceSegmentedRadixSort::SortKeysDescending(nullptr, needed, scratch.keys, scratch.sorted, tokens * blocks, tokens,
                                                             scratch.offsets, scratch.offsets + 1, 0, 64, stream));
        if (needed > scratch.temp_bytes) throw std::runtime_error("QSA indexer: batch sort scratch is too small");
        size_t available = scratch.temp_bytes;
        ck(cub::DeviceSegmentedRadixSort::SortKeysDescending(scratch.temp, available, scratch.keys, scratch.sorted, tokens * blocks,
                                                             tokens, scratch.offsets, scratch.offsets + 1, 0, 64, stream));
    }
    expand_selection_batch<<<dim3((width + 255) / 256, tokens), 256, 0, stream>>>(
        scratch.sorted, scratch.positions, scratch.valid, width, stride, QsaPosSrc{first_position, nullptr}, ratio_);
    ck(cudaPeekAtLastError());
    return {scratch.positions, scratch.valid, width};
}
QsaDeviceSelection QsaIndexer::select_batch_dpos(const float * raw_queries, const float * query_norm, const int * d_pos,
                                                  int max_pos, int tokens, QsaBatchScratch & scratch, cudaStream_t stream) {
    const int blocks = std::min(scratch.max_blocks, (max_pos + tokens) / ratio_);
    const int width = scratch.width_cap;
    const int need_cap = (width - 1) / ratio_ + 1;
    if (!raw_queries || !query_norm || !d_pos || tokens <= 0 || tokens > scratch.max_queries ||
        !scratch.lean || heads_ != 4 || dim_ != 128 || blocks <= 0 || need_cap > kTopkCap)
        throw std::invalid_argument("QSA indexer dpos: invalid query batch");
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + tokens, rotary_, theta_, stream);
    if (!tab) throw std::runtime_error("QSA indexer dpos: RoPE table unavailable inside capture");
    const int rows = heads_ * tokens;
    qsa_query_norm_rope_dpos_k<<<(rows + 7) / 8, 256, 0, stream>>>(
        raw_queries, query_norm, scratch.query, tab, d_pos, rows, heads_, dim_, rotary_, epsilon_);
    uint32_t * bits = reinterpret_cast<uint32_t *>(scratch.keys);
    if (tokens <= 8)
        score_bits_k<4, 8, 8><<<dim3(unsigned((blocks + 31) / 32), 1), dim3(32, 8), 0, stream>>>(
            keys_.normalized(), scratch.query, bits, blocks, tokens, QsaPosSrc{0, d_pos}, ratio_);
    else
        score_bits_k<4, 16, 8><<<dim3(unsigned((blocks + 31) / 32), unsigned((tokens + 15) / 16)), dim3(32, 8), 0, stream>>>(
            keys_.normalized(), scratch.query, bits, blocks, tokens, QsaPosSrc{0, d_pos}, ratio_);
    launch_topk_bits(bits, scratch.sorted, blocks, tokens, QsaPosSrc{0, d_pos}, ratio_, need_cap, stream, nullptr, scratch.topk_part);
    expand_selection_batch<<<dim3((width + 255) / 256, tokens), 256, 0, stream>>>(
        scratch.sorted, scratch.positions, scratch.valid, width, kTopkCap, QsaPosSrc{0, d_pos}, ratio_);
    ck(cudaPeekAtLastError());
    return {scratch.positions, scratch.valid, width};
}

namespace {
__global__ void qsa_tree_extra_blocks_k(const float * raw, const float * raw_saved, const float * k_norm, const float * query,
                                        uint32_t * scores, const int * d_pos, const int * d_par, const float2 * tab,
                                        int blocks, int ratio, int dim, int ring, int rotary, float epsilon) {
    constexpr int H = 4;
    const int t = blockIdx.x, lane = threadIdx.x;
    const int pos0 = *d_pos;
    __shared__ int path[16], plen_s;
    __shared__ float pool_sh[128];
    if (lane == 0) {
        int tmp[16], plen = 0;
        for (int a = t; a >= 0 && plen < 16; a = d_par[a]) tmp[plen++] = a;
        for (int i = 0; i < plen; ++i) path[i] = tmp[plen - 1 - i];
        plen_s = plen;
    }
    __syncwarp();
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
            pool_sh[d] = __fmul_rn(sum, 1.f / ratio);
        }
        __syncwarp();
        float ss = 0.f;
        for (int d = lane; d < dim; d += 32) ss += pool_sh[d] * pool_sh[d];
        for (int delta = 16; delta; delta >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, delta);
        const float inv = rsqrtf(ss / dim + epsilon);
        float kreg[4];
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
            for (int k = 0; k < 4; ++k) dot = fmaf(kreg[k], q[lane + 32 * k], dot);
            for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) total += fmaxf(dot, 0.f);
        }
        if (lane == 0) scores[int64_t(t) * blocks + b] = __float_as_uint(total == 0.f ? 0.f : total);
    }
}
}  // namespace

QsaDeviceSelection QsaIndexer::select_batch_tree_dpos(const float * raw_queries, const float * query_norm,
                                                       const float * raw_keys_saved, const int * d_pos,
                                                       const int * d_dep, const int * d_par, const float * key_norm,
                                                       int max_pos, int tokens, QsaBatchScratch & scratch, cudaStream_t stream) {
    const int blocks = std::min(scratch.max_blocks, (max_pos + tokens) / ratio_);
    const int width = scratch.width_cap;
    const int need_cap = (width - 1) / ratio_ + 1;
    if (!raw_queries || !query_norm || !raw_keys_saved || !d_pos || !d_dep || !d_par || !key_norm ||
        tokens <= 0 || tokens > 16 || tokens > scratch.max_queries || !scratch.lean || heads_ != 4 || dim_ != 128 ||
        blocks <= 0 || need_cap > kTopkCap)
        throw std::invalid_argument("QSA indexer tree dpos: invalid query batch");
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + tokens, rotary_, theta_, stream);
    if (!tab) throw std::runtime_error("QSA indexer tree dpos: RoPE table unavailable inside capture");
    const int rows = heads_ * tokens;
    qsa_query_norm_rope_dpos_k<<<(rows + 7) / 8, 256, 0, stream>>>(
        raw_queries, query_norm, scratch.query, tab, d_pos, rows, heads_, dim_, rotary_, epsilon_, d_dep);
    uint32_t * bits = reinterpret_cast<uint32_t *>(scratch.keys);
    if (tokens <= 8)
        score_bits_k<4, 8, 8><<<dim3(unsigned((blocks + 31) / 32), 1), dim3(32, 8), 0, stream>>>(
            keys_.normalized(), scratch.query, bits, blocks, tokens, QsaPosSrc{0, d_pos}, ratio_, true);
    else
        score_bits_k<4, 16, 8><<<dim3(unsigned((blocks + 31) / 32), unsigned((tokens + 15) / 16)), dim3(32, 8), 0, stream>>>(
            keys_.normalized(), scratch.query, bits, blocks, tokens, QsaPosSrc{0, d_pos}, ratio_, true);
    qsa_tree_extra_blocks_k<<<tokens, 32, 0, stream>>>(
        keys_.raw(), raw_keys_saved, key_norm, scratch.query, bits, d_pos, d_par, tab, blocks, ratio_, dim_,
        keys_.ring(), rotary_, epsilon_);
    launch_topk_bits(bits, scratch.sorted, blocks, tokens, QsaPosSrc{0, d_pos}, ratio_, need_cap, stream, d_dep, scratch.topk_part);
    expand_selection_batch<<<dim3((width + 255) / 256, tokens), 256, 0, stream>>>(
        scratch.sorted, scratch.positions, scratch.valid, width, kTopkCap, QsaPosSrc{0, d_pos}, ratio_, d_dep, d_par);
    ck(cudaPeekAtLastError());
    return {scratch.positions, scratch.valid, width};
}

namespace {
__global__ void gather_mark_k(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                              int * flags, const int * d_pos, int d_pos_add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    if (valid[i] && pos >= 0 && pos < cut) flags[pos] = 1;
}
// one warp per cell: rows of the marked cells to their compact index (16-byte loads). A host cell (below host_cells) whose
// cache slot holds it is read from the device cache; a host cell that misses claims its slot (lowest cell wins) for the
// fill pass, which runs after every read of this call
__global__ void gather_rows_k(const int * flags, const int * map, int cells, const uint4 * keys, const uint4 * values,
                              uint4 * k_out, uint4 * v_out, int k_rv, int v_rv, int host_cells, int cache_rows, const int * tag,
                              int * claim, const uint4 * ck, const uint4 * cv, unsigned long long * counters) {
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (c >= cells || !flags[c]) return;
    const uint4 * ks = keys + int64_t(c) * k_rv, * vs = values + int64_t(c) * v_rv;
    bool hit = false;
    if (cache_rows > 0 && c < host_cells) {
        const int slot = c % cache_rows;
        hit = tag[slot] == c;
        if (hit) { ks = ck + int64_t(slot) * k_rv; vs = cv + int64_t(slot) * v_rv; }
        else if (lane == 0) atomicMin(claim + slot, c);
    }
    const int64_t dst = int64_t(map[c]);
    for (int j = lane; j < k_rv; j += 32) k_out[dst * k_rv + j] = ks[j];
    for (int j = lane; j < v_rv; j += 32) v_out[dst * v_rv + j] = vs[j];
    if (lane == 0 && c < host_cells) { atomicAdd(counters, 1ull); if (hit) atomicAdd(counters + 1, 1ull); }
}
// fill pass: each claimed slot takes its cell's row from the compact copy and its tag
__global__ void gather_fill_k(const int * map, int cells, int cache_rows, int * tag, int * claim, const uint4 * k_out,
                              const uint4 * v_out, uint4 * ck, uint4 * cv, int k_rv, int v_rv) {
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (slot >= cache_rows) return;
    const int c = claim[slot];
    if (c >= cells) return;  // unclaimed (INT_MAX) this call
    const int64_t src = int64_t(map[c]), dst = int64_t(slot);
    for (int j = lane; j < k_rv; j += 32) ck[dst * k_rv + j] = k_out[src * k_rv + j];
    for (int j = lane; j < v_rv; j += 32) cv[dst * v_rv + j] = v_out[src * v_rv + j];
    __syncwarp();
    if (lane == 0) { tag[slot] = c; claim[slot] = INT_MAX; }
}
__global__ void gather_remap_k(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                               const int * map, int32_t * out, const int * d_pos, int d_pos_add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    out[i] = valid[i] && pos >= 0 && pos < cut ? map[pos] : -1;
}
// O(selected) marking (no pass over every cell): a cell's stamp is the call's epoch once one of its picks claimed it; that
// pick appends the cell to the list (its compact index is its list index, in claim order: the attention reads each pick's
// row through the remapped position, so the order of the compact rows does not change what it reads)
__global__ void gather_begin_k(unsigned * ctl) { if (++ctl[0] == 0u) ctl[0] = 1u; ctl[1] = 0u; }
__global__ void gather_mark_list_k(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                                   unsigned * stamp, int * map, int * list, unsigned * ctl, const int * d_pos, int d_pos_add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    if (!valid[i] || pos < 0 || pos >= cut) return;
    const unsigned e = ctl[0];
    if (atomicExch(stamp + pos, e) != e) { const int j = int(atomicAdd(ctl + 1, 1u)); map[pos] = j; list[j] = pos; }
}
// gather_rows_k over the listed cells (one warp per entry)
__global__ void gather_rows_list_k(const int * list, const unsigned * ctl, const uint4 * keys, const uint4 * values,
                                   uint4 * k_out, uint4 * v_out, int k_rv, int v_rv, int host_cells, int cache_rows, const int * tag,
                                   int * claim, const uint4 * ck, const uint4 * cv, unsigned long long * counters) {
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (j >= int(ctl[1])) return;
    const int c = list[j];
    const uint4 * ks = keys + int64_t(c) * k_rv, * vs = values + int64_t(c) * v_rv;
    bool hit = false;
    if (cache_rows > 0 && c < host_cells) {
        const int slot = c % cache_rows;
        hit = tag[slot] == c;
        if (hit) { ks = ck + int64_t(slot) * k_rv; vs = cv + int64_t(slot) * v_rv; }
        else if (lane == 0) atomicMin(claim + slot, c);
    }
    const int64_t dst = int64_t(j);
    for (int x = lane; x < k_rv; x += 32) k_out[dst * k_rv + x] = ks[x];
    for (int x = lane; x < v_rv; x += 32) v_out[dst * v_rv + x] = vs[x];
    if (lane == 0 && c < host_cells) { atomicAdd(counters, 1ull); if (hit) atomicAdd(counters + 1, 1ull); }
}
}  // namespace

// the per-call buffers of a QsaGather; one set for every shared gather of the process (one GPU; grown, never shrunk; a grown
// set keeps the old buffers until exit: a captured decode graph may still name them)
static bool g_gather_scan = false;
void qsa_gather_set_scan(bool on) { g_gather_scan = on; }
struct QsaGather::Scratch {
    int cells = 0, rows = 0; size_t row_k_bytes = 0, row_v_bytes = 0, temp_bytes = 0; bool scan = false;
    int * flags = nullptr; int * map = nullptr; void * temp = nullptr; void * k = nullptr; void * v = nullptr; int32_t * pos = nullptr;
    int * list = nullptr; unsigned * ctl = nullptr;  // O(selected) marking: flags hold epochs (never cleared), list / ctl the claims
    std::vector<void *> retired; bool owned = false;
    ~Scratch() { if (owned) { for (void * p : retired) cudaFree(p); for (void * p : {static_cast<void *>(flags), static_cast<void *>(map), temp, k, v,
                                                    static_cast<void *>(pos), static_cast<void *>(list), static_cast<void *>(ctl)}) cudaFree(p); } }
    void drop(void * p) { if (!p) return; if (owned) cudaFree(p); else retired.push_back(p); }
    // sizes are recorded only once every buffer exists: a failed allocation (out of memory) must not leave cells / rows
    // claiming freed buffers (the next request failed "invalid dimensions" / illegal address)
    void need(int max_cells, int max_rows, size_t k_rb, size_t v_rb, cudaStream_t stream) {
        if ((row_k_bytes && k_rb != row_k_bytes) || (row_v_bytes && v_rb != row_v_bytes))
            throw std::invalid_argument("QSA gather: shared buffers need one row size");
        row_k_bytes = k_rb; row_v_bytes = v_rb;
        if (max_cells > cells) {
            if (stream) ck(cudaStreamSynchronize(stream));
            drop(flags); drop(map); drop(temp); flags = map = nullptr; temp = nullptr; cells = 0; temp_bytes = 0;
            size_t tb = 0;
            ck(cudaMalloc(&flags, size_t(max_cells) * sizeof(int))); ck(cudaMalloc(&map, size_t(max_cells) * sizeof(int)));
            if (scan) { ck(cub::DeviceScan::ExclusiveSum(nullptr, tb, flags, map, max_cells)); ck(cudaMalloc(&temp, tb)); }
            else {
                ck(cudaMemset(flags, 0, size_t(max_cells) * sizeof(int)));  // epoch 0: never a call's (gather_begin_k skips it)
                if (!ctl) { ck(cudaMalloc(&ctl, 2 * sizeof(unsigned))); ck(cudaMemset(ctl, 0, 2 * sizeof(unsigned))); }
            }
            cells = max_cells; temp_bytes = tb;
        }
        if (max_rows > rows) {
            if (stream) ck(cudaStreamSynchronize(stream));
            drop(k); drop(v); drop(pos); drop(list); k = v = nullptr; pos = nullptr; list = nullptr; rows = 0;
            ck(cudaMalloc(&k, size_t(max_rows) * row_k_bytes)); ck(cudaMalloc(&v, size_t(max_rows) * row_v_bytes));
            ck(cudaMalloc(&pos, size_t(max_rows) * sizeof(int32_t)));
            if (!scan) ck(cudaMalloc(&list, size_t(max_rows) * sizeof(int)));
            rows = max_rows;
        }
    }
};
static QsaGather::Scratch & shared_gather_scratch() { static QsaGather::Scratch g; return g; }

QsaGather::QsaGather(int max_cells, size_t row_k_bytes, size_t row_v_bytes, int cache_rows, int max_rows, bool shared)
    : row_k_bytes_(row_k_bytes), row_v_bytes_(row_v_bytes), cache_rows_(std::max(0, cache_rows)) {
    if (max_cells <= 0 || row_k_bytes == 0 || row_v_bytes == 0 || row_k_bytes % 16 || row_v_bytes % 16)
        throw std::invalid_argument("QSA gather: invalid shape");
    if (shared) sc_ = &shared_gather_scratch();
    else { own_ = std::make_unique<Scratch>(); own_->owned = true; own_->scan = g_gather_scan; sc_ = own_.get(); }
    ck(cudaMalloc(&counters_, 2 * sizeof(unsigned long long))); ck(cudaMemset(counters_, 0, 2 * sizeof(unsigned long long)));
    if (cache_rows_) {
        ck(cudaMalloc(&tag_, size_t(cache_rows_) * sizeof(int))); ck(cudaMemset(tag_, 0xff, size_t(cache_rows_) * sizeof(int)));  // -1: empty
        ck(cudaMalloc(&claim_, size_t(cache_rows_) * sizeof(int))); ck(cudaMemset(claim_, 0x7f, size_t(cache_rows_) * sizeof(int)));  // ~INT_MAX
        ck(cudaMalloc(&ck_, size_t(cache_rows_) * row_k_bytes_)); ck(cudaMalloc(&cv_, size_t(cache_rows_) * row_v_bytes_));
    }
    sc_->need(max_cells, max_rows, row_k_bytes_, row_v_bytes_, nullptr);
}
QsaGather::~QsaGather() { cudaFree(tag_); cudaFree(claim_); cudaFree(ck_); cudaFree(cv_); cudaFree(counters_); }
const void * QsaGather::keys() const { return sc_->k; }
const void * QsaGather::values() const { return sc_->v; }
const int32_t * QsaGather::positions() const { return sc_->pos; }
void QsaGather::reset_cache(const void * keys, cudaStream_t stream) {
    if (!cache_rows_) return;
    ck(cudaMemsetAsync(tag_, 0xff, size_t(cache_rows_) * sizeof(int), stream));
    cached_keys_ = keys;
    cached_below_ = 0;
}
void QsaGather::run(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                    const void * keys, const void * values, cudaStream_t stream, int host_cells, int written_from,
                    const int * d_pos, int d_pos_add) {
    const int cells = first_cells + tokens - 1;
    if (tokens <= 0 || width <= 0 || cells <= 0) throw std::invalid_argument("QSA gather: invalid call");
    Scratch & g = *sc_;
    g.need(cells, tokens * width, row_k_bytes_, row_v_bytes_, stream);  // the attention state is sized per request: a longer one grows the maps
    const int items = tokens * width;
    const int krv = int(row_k_bytes_ / 16), vrv = int(row_v_bytes_ / 16), cached = cache_rows_ ? std::min(host_cells, cells) : 0;
    // other K/V, or rows rewritten at or below a cell the cache may hold: start empty, never serve a stale row
    // when d_pos != nullptr (graph capture), caller resets cache outside capture before epoch/key switches
    if (!d_pos && cache_rows_ && (keys != cached_keys_ || written_from < cached_below_)) {
        reset_cache(keys, stream);
    }
    cached_below_ = std::max(cached_below_, cached);
    if (g.scan) {
        ck(cudaMemsetAsync(g.flags, 0, size_t(cells) * sizeof(int), stream));
        gather_mark_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells, g.flags, d_pos, d_pos_add);
        size_t tb = g.temp_bytes; ck(cub::DeviceScan::ExclusiveSum(g.temp, tb, g.flags, g.map, cells, stream));
        gather_rows_k<<<(int64_t(cells) * 32 + 255) / 256, 256, 0, stream>>>(g.flags, g.map, cells, static_cast<const uint4 *>(keys),
            static_cast<const uint4 *>(values), static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv, std::max(0, host_cells), cached ? cache_rows_ : 0,
            tag_, claim_, static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
    } else {
        gather_begin_k<<<1, 1, 0, stream>>>(g.ctl);
        gather_mark_list_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells,
            reinterpret_cast<unsigned *>(g.flags), g.map, g.list, g.ctl, d_pos, d_pos_add);
        gather_rows_list_k<<<(int64_t(items) * 32 + 255) / 256, 256, 0, stream>>>(g.list, g.ctl, static_cast<const uint4 *>(keys),
            static_cast<const uint4 *>(values), static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv, std::max(0, host_cells), cached ? cache_rows_ : 0,
            tag_, claim_, static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
    }
    if (cached) gather_fill_k<<<(int64_t(cache_rows_) * 32 + 255) / 256, 256, 0, stream>>>(g.map, cells, cache_rows_, tag_, claim_,
        static_cast<const uint4 *>(g.k), static_cast<const uint4 *>(g.v), static_cast<uint4 *>(ck_), static_cast<uint4 *>(cv_), krv, vrv);
    gather_remap_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells, g.map, g.pos, d_pos, d_pos_add);
    ck(cudaPeekAtLastError());
}
QsaGather::Stats QsaGather::stats() const {
    unsigned long long c[2] = {0, 0}; ck(cudaMemcpy(c, counters_, sizeof(c), cudaMemcpyDeviceToHost));
    return {c[0], c[1]};
}
// the indexer's block scores (4 heads x 128, uint32 score bits, complete blocks only); tensor cores on sm_70+ for 64+
// queries (score_bits_tc_k), else / with tc = 0 the fp32 CUDA-core kernel (score_bits_k)
void qsa_score_bits(const float * pooled_keys, const float * query, uint32_t * scores, int blocks, int tokens, int first_position,
                    int ratio, cudaStream_t stream, int tc, void * ws, size_t ws_bytes) {
    qsa_score_bits_impl(pooled_keys, query, scores, blocks, tokens, first_position, ratio, stream, tc, ws, ws_bytes);
}
void qsa_topk_bits(const uint32_t * scores, uint64_t * out, int blocks, int tokens, int first_position, int ratio, int need_cap,
                   cudaStream_t stream, uint64_t * part, int path) {
    launch_topk_bits(scores, out, blocks, tokens, QsaPosSrc{first_position, nullptr}, ratio, need_cap, stream, nullptr, part, path);
}
} // namespace tqllm_cuda
