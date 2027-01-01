// QSA selected attention (Flash-Next's sparse attention over the indexer's chosen positions) on BF16 K/V rows: the
// decode / verify kernels (direct, split + merge) and the prefill kernels (grouped scalar, tensor-core). Moved from the
// model folder so the KV formats own sparse attention (AGENTS.md rule 4); the arithmetic is unchanged.
#include "attn_route.hpp"
#include "common.cuh"  // tensor-core / async-copy helpers (Volta: sm70_compat.cuh)
#include <mma.h>
#include <string>
#include <cstdlib>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <algorithm>
#include "kv_qsa.cuh"
#include "kv_records.hpp"

namespace {
template <tqllm_cuda::QsaKvKind KIND>
__device__ __forceinline__ float load_kv_elem(const void * base, int64_t row_idx, int kv_heads, int kv_head, int d, int dim) {
    const int64_t hr = row_idx * kv_heads + kv_head;
    if constexpr (KIND == tqllm_cuda::QsaKvKind::Bf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(base)[hr * dim + d]);
    } else if constexpr (KIND == tqllm_cuda::QsaKvKind::Q8) {
        const auto & r = reinterpret_cast<const tqllm_cuda::Q8KV256 *>(base)[hr];
        return float(r.q[d]) * __half2float(r.d[d >> 5]);
    } else {
        const auto & r = reinterpret_cast<const tqllm_cuda::Q4KV256 *>(base)[hr];
        const uint8_t b = r.q[d >> 1];
        const int q = (d & 1) ? (b >> 4) : (b & 0x0f);
        return float(q - 8) * __half2float(r.d[d >> 5]);
    }
}
// 8 consecutive elements of a quantized K / V row (d0 % 8 == 0, inside one 32-element scale group) as BF16 into dst
// (16-byte aligned): the values load_kv_elem gives, one 8 / 4 byte load instead of eight byte loads
template <tqllm_cuda::QsaKvKind KIND>
__device__ __forceinline__ void stage_kv8(const void * base, int64_t row_idx, int kv_heads, int kv_head, int d0, __nv_bfloat16 * dst) {
    const int64_t hr = row_idx * kv_heads + kv_head;
    __align__(16) __nv_bfloat16 out[8];
    if constexpr (KIND == tqllm_cuda::QsaKvKind::Q8) {
        const auto & r = reinterpret_cast<const tqllm_cuda::Q8KV256 *>(base)[hr];
        const uint2 w = *reinterpret_cast<const uint2 *>(r.q + d0);
        const float sc = __half2float(r.d[d0 >> 5]);
        const int8_t * q = reinterpret_cast<const int8_t *>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = __float2bfloat16_rn(float(q[j]) * sc);
    } else {
        const auto & r = reinterpret_cast<const tqllm_cuda::Q4KV256 *>(base)[hr];
        const uint32_t w = *reinterpret_cast<const uint32_t *>(r.q + (d0 >> 1));
        const float sc = __half2float(r.d[d0 >> 5]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t b = (w >> (8 * (j >> 1))) & 0xffu;
            const int q = (j & 1) ? int(b >> 4) : int(b & 0x0f);
            out[j] = __float2bfloat16_rn(float(q - 8) * sc);
        }
    }
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(out);
}

__device__ __forceinline__ void stage_kv16_q8(const void * base, int64_t row_idx, int kv_heads, int kv_head, int d0, __nv_bfloat16 * dst) {
    const int64_t hr = row_idx * kv_heads + kv_head;
    const auto & r = reinterpret_cast<const tqllm_cuda::Q8KV256 *>(base)[hr];
    const uint4 w = __ldg(reinterpret_cast<const uint4 *>(r.q + d0));
    const float sc = __half2float(__ldg(&r.d[d0 >> 5]));
    const int8_t * q = reinterpret_cast<const int8_t *>(&w);
    uint32_t u[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __nv_bfloat162 p = __float22bfloat162_rn(make_float2(float(q[2 * j]) * sc, float(q[2 * j + 1]) * sc));
        u[j] = *reinterpret_cast<const uint32_t *>(&p);
    }
    *reinterpret_cast<uint4 *>(dst) = make_uint4(u[0], u[1], u[2], u[3]);
    *reinterpret_cast<uint4 *>(dst + 8) = make_uint4(u[4], u[5], u[6], u[7]);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <tqllm_cuda::QsaKvKind K, typename OutT, bool ZeroInvalid>
__device__ __forceinline__ void unpack_kv_block_to_smem(
    const void * src_base, OutT * dst_smem, int dst_stride, int rows_cnt, int kv_heads, int kv_head,
    const int * cell, int cell_base, int tid, int nthreads, int dim) {
    auto to_out = [](float v) -> OutT {
        if constexpr (std::is_same_v<OutT, __half>) return __float2half(v);
        else return __float2bfloat16_rn(v);
    };
    if constexpr (K == tqllm_cuda::QsaKvKind::Q8) {
        const auto * src = reinterpret_cast<const tqllm_cuda::Q8KV256 *>(src_base);
        const int h16 = dim >> 4;
        for (int i = tid; i < rows_cnt * h16; i += nthreads) {
            const int r = i / h16, h = i % h16, pos = cell[cell_base + r];
            if (!ZeroInvalid && pos < 0) continue;
            uint4 out[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
            if (pos >= 0) {
                const auto & rec = src[int64_t(pos) * kv_heads + kv_head];
                const float d = __half2float(__ldg(&rec.d[h >> 1]));
                const uint4 qv = __ldg(reinterpret_cast<const uint4 *>(rec.q + h * 16));
                const int8_t * qp = reinterpret_cast<const int8_t *>(&qv);
                OutT * ob = reinterpret_cast<OutT *>(out);
#pragma unroll
                for (int j = 0; j < 16; ++j) ob[j] = to_out(float(qp[j]) * d);
            }
            uint4 * dst = reinterpret_cast<uint4 *>(dst_smem + r * dst_stride + h * 16);
            dst[0] = out[0]; dst[1] = out[1];
        }
    } else if constexpr (K == tqllm_cuda::QsaKvKind::Q4) {
        const auto * src = reinterpret_cast<const tqllm_cuda::Q4KV256 *>(src_base);
        const int nb = dim >> 5;
        for (int i = tid; i < rows_cnt * nb; i += nthreads) {
            const int r = i / nb, b = i % nb, pos = cell[cell_base + r];
            if (!ZeroInvalid && pos < 0) continue;
            uint4 out[4] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0),
                            make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
            if (pos >= 0) {
                const auto & rec = src[int64_t(pos) * kv_heads + kv_head];
                const float d = __half2float(__ldg(&rec.d[b]));
                const uint4 qv = __ldg(reinterpret_cast<const uint4 *>(rec.q + b * 16));
                const uint8_t * qp = reinterpret_cast<const uint8_t *>(&qv);
                OutT * ob = reinterpret_cast<OutT *>(out);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = qp[j];
                    ob[2 * j] = to_out(float(int(byte & 0x0f) - 8) * d);
                    ob[2 * j + 1] = to_out(float(int(byte >> 4) - 8) * d);
                }
            }
            uint4 * dst = reinterpret_cast<uint4 *>(dst_smem + r * dst_stride + b * 32);
#pragma unroll
            for (int q = 0; q < 4; ++q) dst[q] = out[q];
        }
    } else {
        for (int i = tid; i < rows_cnt * dim; i += nthreads) {
            const int r = i / dim, d = i % dim, pos = cell[cell_base + r];
            if (ZeroInvalid || pos >= 0) dst_smem[r * dst_stride + d] = to_out(pos >= 0 ? load_kv_elem<K>(src_base, pos, kv_heads, kv_head, d, dim) : 0.f);
        }
    }
}
#endif
}  // namespace

namespace tqllm_cuda {
void qsa_grp_attr_g8();
bool qsa_launch_grp_g8(int q_grp, const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                       const int32_t * positions, const uint8_t * valid, float * output, int width,
                       int first_cells, int kv_heads, int tokens, cudaStream_t stream);
namespace {
void ck(cudaError_t e, int line = __builtin_LINE()) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(cudaGetErrorString(e)) + " (kv_qsa.cu:" + std::to_string(line) + ")");
}

__global__ void attention_direct(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                                 const int32_t * positions, const uint8_t * valid, float * output,
                                 int width, int first_cells, int heads, int kv_heads, int dim) {
    const int head = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_head = head / (heads / kv_heads), cells = first_cells + t;
    const float * q = query + (int64_t(t) * heads + head) * dim;
    positions += int64_t(t) * width; valid += int64_t(t) * width; output += (int64_t(t) * heads + head) * dim;
    extern __shared__ float scores[];
    int * cell = reinterpret_cast<int *>(scores + width);  // -1: not read (a zero row in the gathered layout)
    __shared__ float reduction[128];
    for (int row = tid; row < width; row += 128) {
        const int pos = positions[row];
        cell[row] = valid[row] && pos >= 0 && pos < cells ? pos : -1;
    }
    __syncthreads();
    for (int row = warp; row < width; row += 4) {
        float dot = 0.f;
        if (cell[row] >= 0)
            for (int d = lane; d < dim; d += 32)
                dot = fmaf(q[d], __bfloat162float(keys[(int64_t(cell[row]) * kv_heads + kv_head) * dim + d]), dot);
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
        for (int d = tid; d < dim; d += 128) output[d] = 0.f;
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
            if (cell[row] >= 0)  // skipped rows add fmaf(w, 0, value) == value in the gathered layout
                value = fmaf(scores[row], __bfloat162float(values[(int64_t(cell[row]) * kv_heads + kv_head) * dim + d]), value);
        output[d] = value * inv;
    }
}
// TQFN_QSA_SPLIT=S: decode attention split over the selected positions (flash-decoding): block (head, row, slice) scores its
// width / S positions and writes its max, its exp-sum and its weighted value sum; attention_merge combines the S slices.
// heads * rows blocks (72 at verify) leave most SMs idle; S = 8 gives 576. Not bit-identical to attention_direct (the
// softmax and value sums are split), a numeric flag.
__global__ void attention_split(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                                const int32_t * positions, const uint8_t * valid, float * part, int width, int first_cells,
                                int heads, int kv_heads, int dim, int splits) {
    const int head = blockIdx.x, t = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_head = head / (heads / kv_heads), cells = first_cells + t;
    const int per = (width + splits - 1) / splits, r0 = sp * per, r1 = min(width, r0 + per), nr = max(0, r1 - r0);
    const float * q = query + (int64_t(t) * heads + head) * dim;
    positions += int64_t(t) * width; valid += int64_t(t) * width;
    float * out = part + ((int64_t(t) * heads + head) * splits + sp) * (dim + 2);
    extern __shared__ float scores[];
    int * cell = reinterpret_cast<int *>(scores + per);
    __shared__ float reduction[128];
    for (int i = tid; i < nr; i += 128) {
        const int row = r0 + i, pos = positions[row];
        cell[i] = valid[row] && pos >= 0 && pos < cells ? pos : -1;
    }
    __syncthreads();
    float qreg[8];
    const int nd = (dim + 31) / 32;
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = i < nd && lane + 32 * i < dim ? q[lane + 32 * i] : 0.f;
    constexpr int R = 4;
    for (int i0 = warp * R; i0 < nr; i0 += 4 * R) {
        float dot[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            dot[j] = 0.f; const int i = i0 + j;
            if (i < nr && cell[i] >= 0) {
                const __nv_bfloat16 * kr = keys + (int64_t(cell[i]) * kv_heads + kv_head) * dim;
#pragma unroll
                for (int k = 0; k < 8; ++k) if (k < nd && lane + 32 * k < dim) dot[j] = fmaf(qreg[k], __bfloat162float(kr[lane + 32 * k]), dot[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < R; ++j) for (int delta = 16; delta; delta >>= 1) dot[j] += __shfl_down_sync(0xffffffffu, dot[j], delta);
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < R; ++j) { const int i = i0 + j; if (i < nr) scores[i] = valid[r0 + i] ? dot[j] * rsqrtf(float(dim)) : -INFINITY; }
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int i = tid; i < nr; i += 128) maximum = fmaxf(maximum, scores[i]);
    reduction[tid] = maximum;
    __syncthreads();
    for (int delta = 64; delta; delta >>= 1) { if (tid < delta) reduction[tid] = fmaxf(reduction[tid], reduction[tid + delta]); __syncthreads(); }
    maximum = reduction[0];
    __syncthreads();
    float sum = 0.f;
    if (isfinite(maximum))
        for (int i = tid; i < nr; i += 128) { const float w = valid[r0 + i] ? expf(scores[i] - maximum) : 0.f; scores[i] = w; sum += w; }
    reduction[tid] = sum;
    __syncthreads();
    for (int delta = 64; delta; delta >>= 1) { if (tid < delta) reduction[tid] += reduction[tid + delta]; __syncthreads(); }
    if (tid == 0) { out[dim] = maximum; out[dim + 1] = reduction[0]; }
    for (int d = tid; d < dim; d += 128) {
        float value = 0.f;
        if (isfinite(maximum)) {
            constexpr int U = 8; int i = 0;
            for (; i + U <= nr; i += U) {
                float v[U];
#pragma unroll
                for (int j = 0; j < U; ++j) { const int cr = cell[i + j]; v[j] = cr >= 0 ? __bfloat162float(values[(int64_t(cr) * kv_heads + kv_head) * dim + d]) : 0.f; }
#pragma unroll
                for (int j = 0; j < U; ++j) value = fmaf(scores[i + j], v[j], value);
            }
            for (; i < nr; ++i) if (cell[i] >= 0) value = fmaf(scores[i], __bfloat162float(values[(int64_t(cell[i]) * kv_heads + kv_head) * dim + d]), value);
        }
        out[d] = value;
    }
}
// attention_split for HG query heads of one kv head per block: the slice's K and V rows are staged in shared memory chunk by
// chunk and serve all HG heads (attention_split reads them once per query head: 12 reads of each row at the Flash-Next shape).
// Per head everything is attention_split's arithmetic: the same per-row dot (lane order, fmaf chain, shuffle-down sum), the
// same 128-thread max and exp-sum trees and the same value chain per output element (rows in order; past-the-cache rows add
// fmaf(w, 0, v) in the 8-row part and are skipped in the tail): bit-identical (test-qsa-split-grouped).
constexpr int kGrpRows = 64;  // K / V rows per staged chunk
// Specialized 8-head-per-KV-group kernel (DIM=256): 1 warp per head -> 256 threads = 8 warps.
// Reads each K/V row once per KV head (half the global loads vs HG=4 when group=8) with contiguous uint4 SMEM loads.
template<int DIM, tqllm_cuda::QsaKvKind KKind = tqllm_cuda::QsaKvKind::Bf16, tqllm_cuda::QsaKvKind VKind = tqllm_cuda::QsaKvKind::Bf16>
__global__ void __launch_bounds__(256) attention_split_grouped_8h_k(const float * __restrict__ query, const void * __restrict__ keys,
        const void * __restrict__ values, const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid,
        float * __restrict__ part, int width, int first_cells, int heads, int kv_heads, int splits) {
    static_assert(DIM == 256, "attention_split_grouped_8h_k requires DIM=256");
    constexpr int HG = 8, kRows8 = 32, V16 = DIM * 2 / 16;
    const int group = heads / kv_heads, hgs = group / HG;
    const int kv_head = blockIdx.x / hgs, t = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x;
    const int hl = tid >> 5, lane = tid & 31;
    const int head = kv_head * group + (blockIdx.x % hgs) * HG + hl, cells = first_cells + t;
    const int per = (width + splits - 1) / splits, r0 = sp * per, r1 = min(width, r0 + per), nr = max(0, r1 - r0);
    positions += int64_t(t) * width; valid += int64_t(t) * width;
    extern __shared__ __align__(16) unsigned char grp_smem[];
    __nv_bfloat16 * rows = reinterpret_cast<__nv_bfloat16 *>(grp_smem);
    float * scores = reinterpret_cast<float *>(rows + kRows8 * DIM);
    int * cell = reinterpret_cast<int *>(scores + HG * per);
    unsigned char * ok = reinterpret_cast<unsigned char *>(cell + per);
    float * sc = scores + hl * per;
    for (int i = tid; i < nr; i += 256) {
        const int row = r0 + i, pos = positions[row]; const bool v = valid[row];
        cell[i] = v && pos >= 0 && pos < cells ? pos : -1; ok[i] = v;
    }
    const float4 * q4 = reinterpret_cast<const float4 *>(query + (int64_t(t) * heads + head) * DIM);
    const float4 qa = q4[lane * 2], qb = q4[lane * 2 + 1];
    const float qr[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    __syncthreads();
    auto stage_side = [&](const void * src_base, auto kind_tag, int c0, int cn) {
        constexpr tqllm_cuda::QsaKvKind K = decltype(kind_tag)::value;
        if constexpr (K == tqllm_cuda::QsaKvKind::Bf16) {
            const __nv_bfloat16 * src = reinterpret_cast<const __nv_bfloat16 *>(src_base);
            for (int i = tid; i < cn * V16; i += 256) {
                const int r = i / V16, v = i % V16, cr = cell[c0 + r];
                if (cr >= 0) reinterpret_cast<uint4 *>(rows + r * DIM)[v] = reinterpret_cast<const uint4 *>(src + (int64_t(cr) * kv_heads + kv_head) * DIM)[v];
            }
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
            unpack_kv_block_to_smem<K, __nv_bfloat16, false>(src_base, rows, DIM, cn, kv_heads, kv_head, cell, c0, tid, 256, DIM);
#else
            if constexpr (K == tqllm_cuda::QsaKvKind::Q8 && (DIM % 16) == 0) {
                for (int i = tid; i < cn * (DIM / 16); i += 256) {
                    const int r = i / (DIM / 16), d0 = (i % (DIM / 16)) * 16, cr = cell[c0 + r];
                    if (cr >= 0) stage_kv16_q8(src_base, cr, kv_heads, kv_head, d0, rows + r * DIM + d0);
                }
            } else {
                for (int i = tid; i < cn * (DIM / 8); i += 256) {
                    const int r = i / (DIM / 8), d0 = (i % (DIM / 8)) * 8, cr = cell[c0 + r];
                    if (cr >= 0) stage_kv8<K>(src_base, cr, kv_heads, kv_head, d0, rows + r * DIM + d0);
                }
            }
#endif
        }
    };
    const float inv_sqrt_d = rsqrtf(float(DIM));
    for (int c0 = 0; c0 < nr; c0 += kRows8) {
        const int cn = min(kRows8, nr - c0);
        stage_side(keys, std::integral_constant<tqllm_cuda::QsaKvKind, KKind>{}, c0, cn);
        __syncthreads();
        for (int r = 0; r < cn; ++r) {
            const int i = c0 + r;
            float dot = 0.f;
            if (cell[i] >= 0) {
                const uint4 kv = reinterpret_cast<const uint4 *>(rows + r * DIM)[lane];
                const __nv_bfloat162 * kb = reinterpret_cast<const __nv_bfloat162 *>(&kv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 kf = __bfloat1622float2(kb[k]);
                    dot = fmaf(qr[2 * k], kf.x, dot);
                    dot = fmaf(qr[2 * k + 1], kf.y, dot);
                }
            }
            for (int delta = 16; delta; delta >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, delta);
            if (lane == 0) sc[i] = ok[i] ? dot * inv_sqrt_d : -INFINITY;
        }
        __syncthreads();
    }
    float maximum = -INFINITY;
    for (int i = lane; i < nr; i += 32) maximum = fmaxf(maximum, sc[i]);
    for (int delta = 16; delta; delta >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
    const bool finite = isfinite(maximum);
    float sum = 0.f;
    if (finite)
        for (int i = lane; i < nr; i += 32) { const float w = ok[i] ? expf(sc[i] - maximum) : 0.f; sc[i] = w; sum += w; }
    for (int delta = 16; delta; delta >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, delta);
    float * out = part + ((int64_t(t) * heads + head) * splits + sp) * (DIM + 2);
    if (lane == 0) { out[DIM] = maximum; out[DIM + 1] = sum; }
    float acc[8] = {};
    for (int c0 = 0; c0 < nr; c0 += kRows8) {
        const int cn = min(kRows8, nr - c0);
        __syncthreads();
        stage_side(values, std::integral_constant<tqllm_cuda::QsaKvKind, VKind>{}, c0, cn);
        __syncthreads();
        if (finite)
            for (int r = 0; r < cn; ++r) {
                const int i = c0 + r;
                if (cell[i] >= 0) {
                    const float w = sc[i];
                    const uint4 vv = reinterpret_cast<const uint4 *>(rows + r * DIM)[lane];
                    const __nv_bfloat162 * vb = reinterpret_cast<const __nv_bfloat162 *>(&vv);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 vf = __bfloat1622float2(vb[k]);
                        acc[2 * k] = fmaf(w, vf.x, acc[2 * k]);
                        acc[2 * k + 1] = fmaf(w, vf.y, acc[2 * k + 1]);
                    }
                }
            }
    }
    float2 * o2 = reinterpret_cast<float2 *>(out);
    o2[lane * 4]     = make_float2(acc[0], acc[1]);
    o2[lane * 4 + 1] = make_float2(acc[2], acc[3]);
    o2[lane * 4 + 2] = make_float2(acc[4], acc[5]);
    o2[lane * 4 + 3] = make_float2(acc[6], acc[7]);
}
template<int HG, int DIM, tqllm_cuda::QsaKvKind KKind = tqllm_cuda::QsaKvKind::Bf16, tqllm_cuda::QsaKvKind VKind = tqllm_cuda::QsaKvKind::Bf16>
__global__ void __launch_bounds__(128 * HG) attention_split_grouped_k(const float * __restrict__ query, const void * __restrict__ keys,
        const void * __restrict__ values, const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid,
        float * __restrict__ part, int width, int first_cells, int heads, int kv_heads, int splits) {
    constexpr int ND = DIM / 32, NV = DIM / 128, V16 = DIM * 2 / 16;
    const int group = heads / kv_heads, hgs = group / HG;
    const int kv_head = blockIdx.x / hgs, t = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x;
    const int hl = tid >> 7, ht = tid & 127, lane = tid & 31, hw = ht >> 5;
    const int head = kv_head * group + (blockIdx.x % hgs) * HG + hl, cells = first_cells + t;
    const int per = (width + splits - 1) / splits, r0 = sp * per, r1 = min(width, r0 + per), nr = max(0, r1 - r0);
    positions += int64_t(t) * width; valid += int64_t(t) * width;
    extern __shared__ __align__(16) unsigned char grp_smem[];
    __nv_bfloat16 * rows = reinterpret_cast<__nv_bfloat16 *>(grp_smem);
    float * scores = reinterpret_cast<float *>(rows + kGrpRows * DIM);
    float * reduction = scores + HG * per;
    int * cell = reinterpret_cast<int *>(reduction + HG * 128);
    unsigned char * ok = reinterpret_cast<unsigned char *>(cell + per);  // the slice's valid flags (read per row below)
    float * sc = scores + hl * per, * red = reduction + hl * 128;
    for (int i = tid; i < nr; i += 128 * HG) {
        const int row = r0 + i, pos = positions[row]; const bool v = valid[row];
        cell[i] = v && pos >= 0 && pos < cells ? pos : -1; ok[i] = v;
    }
    float qreg[ND];
    const float * q = query + (int64_t(t) * heads + head) * DIM;
#pragma unroll
    for (int i = 0; i < ND; ++i) qreg[i] = q[lane + 32 * i];
    __syncthreads();
    auto stage_side = [&](const void * src_base, auto kind_tag, int c0, int cn) {
        constexpr tqllm_cuda::QsaKvKind K = decltype(kind_tag)::value;
        if constexpr (K == tqllm_cuda::QsaKvKind::Bf16) {
            const __nv_bfloat16 * src = reinterpret_cast<const __nv_bfloat16 *>(src_base);
            for (int i = tid; i < cn * V16; i += 128 * HG) {
                const int r = i / V16, v = i % V16, cr = cell[c0 + r];
                if (cr >= 0) reinterpret_cast<uint4 *>(rows + r * DIM)[v] = reinterpret_cast<const uint4 *>(src + (int64_t(cr) * kv_heads + kv_head) * DIM)[v];
            }
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
            unpack_kv_block_to_smem<K, __nv_bfloat16, false>(src_base, rows, DIM, cn, kv_heads, kv_head, cell, c0, tid, 128 * HG, DIM);
#else
            if constexpr (K == tqllm_cuda::QsaKvKind::Q8 && (DIM % 16) == 0) {
                for (int i = tid; i < cn * (DIM / 16); i += 128 * HG) {
                    const int r = i / (DIM / 16), d0 = (i % (DIM / 16)) * 16, cr = cell[c0 + r];
                    if (cr >= 0) stage_kv16_q8(src_base, cr, kv_heads, kv_head, d0, rows + r * DIM + d0);
                }
            } else {
                for (int i = tid; i < cn * (DIM / 8); i += 128 * HG) {
                    const int r = i / (DIM / 8), d0 = (i % (DIM / 8)) * 8, cr = cell[c0 + r];
                    if (cr >= 0) stage_kv8<K>(src_base, cr, kv_heads, kv_head, d0, rows + r * DIM + d0);
                }
            }
#endif
        }
    };
    auto stage_k = [&](int c0, int cn) { stage_side(keys, std::integral_constant<tqllm_cuda::QsaKvKind, KKind>{}, c0, cn); };
    auto stage_v = [&](int c0, int cn) { stage_side(values, std::integral_constant<tqllm_cuda::QsaKvKind, VKind>{}, c0, cn); };
    for (int c0 = 0; c0 < nr; c0 += kGrpRows) {
        const int cn = min(kGrpRows, nr - c0);
        stage_k(c0, cn);
        __syncthreads();
        for (int r = hw; r < cn; r += 4) {
            const int i = c0 + r;
            float dot = 0.f;
            if (cell[i] >= 0) {
                const __nv_bfloat16 * kr = rows + r * DIM;
#pragma unroll
                for (int k = 0; k < ND; ++k) dot = fmaf(qreg[k], __bfloat162float(kr[lane + 32 * k]), dot);
            }
            for (int delta = 16; delta; delta >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, delta);
            if (lane == 0) sc[i] = ok[i] ? dot * rsqrtf(float(DIM)) : -INFINITY;
        }
        __syncthreads();
    }
    float maximum = -INFINITY;
    for (int i = ht; i < nr; i += 128) maximum = fmaxf(maximum, sc[i]);
    red[ht] = maximum;
    __syncthreads();
    for (int delta = 64; delta; delta >>= 1) { if (ht < delta) red[ht] = fmaxf(red[ht], red[ht + delta]); __syncthreads(); }
    maximum = red[0];
    __syncthreads();
    float sum = 0.f;
    const bool finite = isfinite(maximum);
    if (finite)
        for (int i = ht; i < nr; i += 128) { const float w = ok[i] ? expf(sc[i] - maximum) : 0.f; sc[i] = w; sum += w; }
    red[ht] = sum;
    __syncthreads();
    for (int delta = 64; delta; delta >>= 1) { if (ht < delta) red[ht] += red[ht + delta]; __syncthreads(); }
    float * out = part + ((int64_t(t) * heads + head) * splits + sp) * (DIM + 2);
    if (ht == 0) { out[DIM] = maximum; out[DIM + 1] = red[0]; }
    float acc[NV];
#pragma unroll
    for (int j = 0; j < NV; ++j) acc[j] = 0.f;
    const int unrolled = nr - nr % 8;  // attention_split's 8-row part
    for (int c0 = 0; c0 < nr; c0 += kGrpRows) {
        const int cn = min(kGrpRows, nr - c0);
        __syncthreads();  // the previous chunk is read
        stage_v(c0, cn);
        __syncthreads();
        if (finite)
            for (int r = 0; r < cn; ++r) {
                const int i = c0 + r, cr = cell[i]; const float w = sc[i];
#pragma unroll
                for (int j = 0; j < NV; ++j) {
                    if (i < unrolled) acc[j] = fmaf(w, cr >= 0 ? __bfloat162float(rows[r * DIM + ht + 128 * j]) : 0.f, acc[j]);
                    else if (cr >= 0) acc[j] = fmaf(w, __bfloat162float(rows[r * DIM + ht + 128 * j]), acc[j]);
                }
            }
    }
#pragma unroll
    for (int j = 0; j < NV; ++j) out[ht + 128 * j] = acc[j];
}
__global__ void attention_merge(const float * part, float * output, int heads, int dim, int splits) {
    const int head = blockIdx.x, t = blockIdx.y;
    const float * p = part + (int64_t(t) * heads + head) * splits * (dim + 2);
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, p[s * (dim + 2) + dim]);
    float * o = output + (int64_t(t) * heads + head) * dim;
    if (!isfinite(m)) { for (int d = threadIdx.x; d < dim; d += blockDim.x) o[d] = 0.f; return; }
    float l = 0.f;
    for (int s = 0; s < splits; ++s) { const float ms = p[s * (dim + 2) + dim]; if (isfinite(ms)) l += p[s * (dim + 2) + dim + 1] * expf(ms - m); }
    const float inv = 1.f / l;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = 0.f;
        for (int s = 0; s < splits; ++s) { const float ms = p[s * (dim + 2) + dim]; if (isfinite(ms)) v = fmaf(p[s * (dim + 2) + d], expf(ms - m), v); }
        o[d] = v * inv;
    }
}
// Grouped selected attention, three passes with the arithmetic of attention_direct (same dot order, same reductions):
// scores per kv head (K rows read once for every query head of the group), softmax per query head, values per kv head.
constexpr int kQsaMaxGroup = 16;
__global__ void grouped_scores_k(const float * query, const __nv_bfloat16 * keys, const int32_t * positions, const uint8_t * valid,
                                 float * scores, int width, int first_cells, int heads, int kv_heads, int dim) {
    const int kv_head = blockIdx.x, t = blockIdx.y, group = heads / kv_heads, lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5, cells = first_cells + t;
    __shared__ float q[kQsaMaxGroup * 256];
    for (int i = threadIdx.x; i < group * dim; i += blockDim.x)
        q[i] = query[(int64_t(t) * heads + kv_head * group) * dim + i];
    __syncthreads();
    positions += int64_t(t) * width; valid += int64_t(t) * width;
    for (int row = blockIdx.z * warps + warp; row < width; row += gridDim.z * warps) {
        const int pos = positions[row];
        const bool fetch = valid[row] && pos >= 0 && pos < cells;
        float dot[kQsaMaxGroup];  // registers: every loop over it is unrolled to the cap
        #pragma unroll
        for (int g = 0; g < kQsaMaxGroup; ++g) dot[g] = 0.f;
        if (fetch)
            for (int d = lane; d < dim; d += 32) {
                const float k = __bfloat162float(keys[(int64_t(pos) * kv_heads + kv_head) * dim + d]);
                #pragma unroll
                for (int g = 0; g < kQsaMaxGroup; ++g) if (g < group) dot[g] = fmaf(q[g * dim + d], k, dot[g]);
            }
        #pragma unroll
        for (int g = 0; g < kQsaMaxGroup; ++g) {
            if (g >= group) break;
            float v = dot[g];
            for (int delta = 16; delta; delta >>= 1) v += __shfl_down_sync(0xffffffffu, v, delta);
            if (lane == 0)
                scores[(int64_t(t) * heads + kv_head * group + g) * width + row] = valid[row] ? v * rsqrtf(float(dim)) : -INFINITY;
        }
    }
}

__global__ void grouped_softmax_k(float * scores, const uint8_t * valid, float * inv, int width, int heads) {
    const int head = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    float * s = scores + (int64_t(t) * heads + head) * width;
    valid += int64_t(t) * width;
    __shared__ float reduction[128];
    float maximum = -INFINITY;
    for (int row = tid; row < width; row += 128) maximum = fmaxf(maximum, s[row]);
    reduction[tid] = maximum;
    __syncthreads();
    for (int delta = 64; delta; delta >>= 1) {
        if (tid < delta) reduction[tid] = fmaxf(reduction[tid], reduction[tid + delta]);
        __syncthreads();
    }
    maximum = reduction[0];
    __syncthreads();
    const bool any = isfinite(maximum);
    float sum = 0.f;
    for (int row = tid; row < width; row += 128) {
        const float weight = any && valid[row] ? expf(s[row] - maximum) : 0.f;
        s[row] = weight;
        sum += weight;
    }
    reduction[tid] = sum;
    __syncthreads();
    for (int delta = 64; delta; delta >>= 1) {
        if (tid < delta) reduction[tid] += reduction[tid + delta];
        __syncthreads();
    }
    if (tid == 0) inv[int64_t(t) * heads + head] = any ? 1.f / reduction[0] : 0.f;
}

__global__ void grouped_values_k(const float * weights, const float * inv, const __nv_bfloat16 * values, const int32_t * positions,
                                 const uint8_t * valid, float * output, int width, int first_cells, int heads, int kv_heads, int dim) {
    const int kv_head = blockIdx.x, t = blockIdx.y, group = heads / kv_heads, cells = first_cells + t;
    positions += int64_t(t) * width; valid += int64_t(t) * width;
    const float * w = weights + (int64_t(t) * heads + kv_head * group) * width;
    constexpr int TILE = 128;
    __shared__ float tw[kQsaMaxGroup][TILE];
    __shared__ int tcell[TILE];
    const int d = threadIdx.x;  // blockDim.x == dim
    float acc[kQsaMaxGroup];
    for (int g = 0; g < kQsaMaxGroup; ++g) acc[g] = 0.f;
    for (int base = 0; base < width; base += TILE) {
        const int rows = min(TILE, width - base);
        __syncthreads();
        for (int i = threadIdx.x; i < rows; i += blockDim.x) {
            const int pos = positions[base + i];
            tcell[i] = valid[base + i] && pos >= 0 && pos < cells ? pos : -1;  // -1 adds fmaf(w, 0, acc) == acc
        }
        for (int i = threadIdx.x; i < group * rows; i += blockDim.x) tw[i / rows][i % rows] = w[int64_t(i / rows) * width + base + i % rows];
        __syncthreads();
        if (d < dim)
            for (int r = 0; r < rows; ++r) {
                const int pos = tcell[r];
                if (pos < 0) continue;
                const float v = __bfloat162float(values[(int64_t(pos) * kv_heads + kv_head) * dim + d]);
                #pragma unroll
                for (int g = 0; g < kQsaMaxGroup; ++g) if (g < group) acc[g] = fmaf(tw[g][r], v, acc[g]);
            }
    }
    if (d < dim)
        #pragma unroll
        for (int g = 0; g < kQsaMaxGroup; ++g) {
            if (g >= group) break;
            const int head = kv_head * group + g; const float iv = inv[int64_t(t) * heads + head];
            output[(int64_t(t) * heads + head) * dim + d] = iv == 0.f ? 0.f : acc[g] * iv;
        }
}

// grouped_scores_k / grouped_values_k with the group and head size fixed: same per-row arithmetic (each dot over d =
// lane, lane + 32, ... in order, the same shuffles), but a warp keeps RW rows in flight and reads each q value once for
// all of them; values take 4 rows per step and their weights as float4.
template<int G, int DIM, int RW>
__global__ void __launch_bounds__(256) grouped_scores_fixed_k(const float * query, const __nv_bfloat16 * keys, const int32_t * positions,
                                                              const uint8_t * valid, float * scores, int width, int first_cells, int kv_heads) {
    const int kv_head = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, heads = G * kv_heads;
    const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5, cells = first_cells + t;
    __shared__ float q[G * DIM];
    for (int i = threadIdx.x; i < G * DIM; i += blockDim.x) q[i] = query[(int64_t(t) * heads + kv_head * G) * DIM + i];
    __syncthreads();
    positions += int64_t(t) * width; valid += int64_t(t) * width;
    const float scale = rsqrtf(float(DIM));
    for (int row0 = (blockIdx.z * warps + warp) * RW; row0 < width; row0 += gridDim.z * warps * RW) {
        const __nv_bfloat16 * kr[RW]; bool fetch[RW]; unsigned okbits = 0;
        #pragma unroll
        for (int i = 0; i < RW; ++i) {
            const int row = row0 + i, pos = row < width ? positions[row] : -1;
            const bool ok = row < width && valid[row];
            okbits |= unsigned(ok) << i;
            fetch[i] = ok && pos >= 0 && pos < cells;
            kr[i] = keys + (int64_t(fetch[i] ? pos : 0) * kv_heads + kv_head) * DIM;
        }
        float dot[RW][G];
        #pragma unroll
        for (int i = 0; i < RW; ++i)
            #pragma unroll
            for (int g = 0; g < G; ++g) dot[i][g] = 0.f;
        #pragma unroll
        for (int d = lane; d < DIM; d += 32) {
            float k[RW];
            #pragma unroll
            for (int i = 0; i < RW; ++i) k[i] = fetch[i] ? __bfloat162float(kr[i][d]) : 0.f;
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const float qv = q[g * DIM + d];
                #pragma unroll
                for (int i = 0; i < RW; ++i) if (fetch[i]) dot[i][g] = fmaf(qv, k[i], dot[i][g]);
            }
        }
        // Transposing butterfly: each step pairs lanes l and l ^ off (the pairs of the shfl_down tree; a + b == b + a). While
        // a lane's count is even it keeps half and trades half, so RW * G sums take ~RW * G shuffles instead of 5 * RW * G.
        float * a = &dot[0][0];
        int base = 0, plain = 0, n = RW * G;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            if (n % 2 == 0) {
                const bool upper = lane & off; const int half = n / 2;
                #pragma unroll
                for (int j = 0; j < half; ++j) {
                    const float mine = upper ? a[j + half] : a[j], send = upper ? a[j] : a[j + half];
                    a[j] = mine + __shfl_xor_sync(0xffffffffu, send, off);
                }
                if (upper) base += half;
                n = half;
            } else {
                #pragma unroll
                for (int j = 0; j < n; ++j) a[j] += __shfl_xor_sync(0xffffffffu, a[j], off);
                plain |= off;
            }
        }
        if (!(lane & plain))
            #pragma unroll
            for (int j = 0; j < n; ++j) {
                const int idx = base + j, i = idx / G, g = idx % G;
                if (row0 + i < width) scores[(int64_t(t) * heads + kv_head * G + g) * width + row0 + i] = (okbits >> i) & 1 ? a[j] * scale : -INFINITY;
            }
    }
}

template<int G, int DIM>
__global__ void __launch_bounds__(DIM) grouped_values_fixed_k(const float * weights, const float * inv, const __nv_bfloat16 * values,
                                                              const int32_t * positions, const uint8_t * valid, float * output,
                                                              int width, int first_cells, int kv_heads) {
    static_assert(G % 4 == 0, "weights are read as float4");
    const int kv_head = blockIdx.x, t = blockIdx.y, heads = G * kv_heads, cells = first_cells + t;
    positions += int64_t(t) * width; valid += int64_t(t) * width;
    const float * w = weights + (int64_t(t) * heads + kv_head * G) * width;
    constexpr int TILE = 128;
    __shared__ __align__(16) float tw[TILE][G];
    __shared__ int tcell[TILE];
    const int d = threadIdx.x;  // blockDim.x == DIM
    float acc[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = 0.f;
    const __nv_bfloat16 * vcol = values + int64_t(kv_head) * DIM + d;
    for (int base = 0; base < width; base += TILE) {
        const int rows = min(TILE, width - base);
        __syncthreads();
        for (int i = threadIdx.x; i < TILE; i += DIM) {
            const int pos = i < rows ? positions[base + i] : -1;
            tcell[i] = i < rows && valid[base + i] && pos >= 0 && pos < cells ? pos : -1;  // -1 adds fmaf(w, 0, acc) == acc
        }
        for (int i = threadIdx.x; i < G * TILE; i += DIM) {
            const int g = i / TILE, r = i % TILE;
            tw[r][g] = r < rows ? w[int64_t(g) * width + base + r] : 0.f;
        }
        __syncthreads();
        for (int r0 = 0; r0 < rows; r0 += 4) {
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pos = tcell[r0 + j];
                v[j] = pos >= 0 ? __bfloat162float(vcol[int64_t(pos) * kv_heads * DIM]) : 0.f;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (tcell[r0 + j] < 0) continue;
                #pragma unroll
                for (int g4 = 0; g4 < G; g4 += 4) {
                    const float4 wq = *reinterpret_cast<const float4 *>(&tw[r0 + j][g4]);
                    acc[g4] = fmaf(wq.x, v[j], acc[g4]); acc[g4 + 1] = fmaf(wq.y, v[j], acc[g4 + 1]);
                    acc[g4 + 2] = fmaf(wq.z, v[j], acc[g4 + 2]); acc[g4 + 3] = fmaf(wq.w, v[j], acc[g4 + 3]);
                }
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const int head = kv_head * G + g; const float iv = inv[int64_t(t) * heads + head];
        output[(int64_t(t) * heads + head) * DIM + d] = iv == 0.f ? 0.f : acc[g] * iv;
    }
}

} // namespace

static int g_qsa_split = -1;  // -1: TQFN_QSA_SPLIT, else qsa_set_split()
static bool g_qsa_split_grouped = true;  // attention_split_grouped_k where the shape allows (tests compare it with attention_split)
void qsa_set_split_grouped(bool on) { g_qsa_split_grouped = on; }
constexpr int64_t kQsaSplitPart = int64_t(16) * 32 * 16 * (256 + 2);  // rows x heads x splits x (dim + 2)
void qsa_set_split(int splits) { g_qsa_split = splits; }
// TQFN_QSA_SPLIT (default 16; 0 or 1 = attention_direct): slices per decode attention row
static int qsa_split_count() {
    return g_qsa_split >= 0 ? g_qsa_split : 16;  // slices per decode QSA attention row (tests set g_qsa_split)
}
static float * g_qsa_split_part = nullptr;
static float * qsa_split_scratch(cudaStream_t stream) {
    if (!g_qsa_split_part) {
        cudaStreamCaptureStatus cs; cudaStreamIsCapturing(stream, &cs);
        if (cs != cudaStreamCaptureStatusNone) throw std::runtime_error("QSA split: scratch must be allocated outside capture");
        ck(cudaMalloc(&g_qsa_split_part, size_t(kQsaSplitPart) * sizeof(float)));
    }
    return g_qsa_split_part;
}
// at start-up, before the expert banks take the free memory (allocated mid-request it can fail on a full device)
void qsa_reserve_split_scratch() { if (qsa_split_count() > 1) qsa_split_scratch(nullptr); }
void qsa_attention_direct(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                          const QsaDeviceSelection & selected, float * output, int tokens, int first_cells,
                          int heads, int kv_heads, int dim, cudaStream_t stream, int block) {
    if (!query || !keys || !values || !selected.positions || !selected.valid || !output || tokens <= 0 || tokens > 65535 ||
        selected.width <= 0 || selected.width > 8192 || heads <= 0 || kv_heads <= 0 || heads % kv_heads || dim <= 0 || dim > 256)
        throw std::invalid_argument("QSA direct attention: invalid dimensions or pointer");
    const int splits = qsa_split_count();
    if (splits > 1 && dim <= 256 && int64_t(std::max(tokens, block)) * heads * splits * (dim + 2) <= kQsaSplitPart) {
        float * part = qsa_split_scratch(stream);
        const int per = (selected.width + splits - 1) / splits;
        const size_t smem8 = size_t(32) * 256 * sizeof(__nv_bfloat16) + size_t(8) * per * sizeof(float) + size_t(per) * (sizeof(int) + 1);
        if (g_qsa_split_grouped && dim == 256 && (heads / kv_heads) % 8 == 0 && smem8 <= (size_t(48) << 10)) {
            attention_split_grouped_8h_k<256><<<dim3(heads / 8, tokens, splits), 256, smem8, stream>>>(
                query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells, heads, kv_heads, splits);
            attention_merge<<<dim3(heads, tokens), 128, 0, stream>>>(part, output, heads, dim, splits);
            ck(cudaPeekAtLastError());
            return;
        }
        constexpr int HG = 4;
        const size_t smem = size_t(kGrpRows) * 256 * sizeof(__nv_bfloat16) + size_t(HG) * (per + 128) * sizeof(float) + size_t(per) * (sizeof(int) + 1);
        if (g_qsa_split_grouped && dim == 256 && (heads / kv_heads) % HG == 0 && smem <= (size_t(64) << 10)) {
            static tqllm_dev::PerDevice opt_in;
            opt_in.once([&] { ck(cudaFuncSetAttribute(attention_split_grouped_k<HG, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 << 10)); });
            attention_split_grouped_k<HG, 256><<<dim3(heads / HG, tokens, splits), 128 * HG, smem, stream>>>(
                query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells, heads, kv_heads, splits);
            attention_merge<<<dim3(heads, tokens), 128, 0, stream>>>(part, output, heads, dim, splits);
            ck(cudaPeekAtLastError());
            return;
        }
        attention_split<<<dim3(heads, tokens, splits), 128, size_t(per) * (sizeof(float) + sizeof(int)), stream>>>(
            query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells, heads, kv_heads, dim, splits);
        attention_merge<<<dim3(heads, tokens), 128, 0, stream>>>(part, output, heads, dim, splits);
        ck(cudaPeekAtLastError());
        return;
    }
    attention_direct<<<dim3(heads, tokens), 128, size_t(selected.width) * (sizeof(float) + sizeof(int)), stream>>>(
        query, keys, values, selected.positions, selected.valid, output, selected.width, first_cells, heads, kv_heads, dim);
    ck(cudaPeekAtLastError());
}

// Tensor-core prefill selected attention at the Flash-Next shape (12 query heads per kv head, dim 256) on the tensor cores.
// Block = (kv head, query token): the 12 heads' queries as one 16 x 256 bf16 tile; the token's selected keys / values are
// gathered 32 rows at a time into shared memory; S = Q K^T and O += P V are mma.m16n8k16 (bf16 in, fp32 out) with an
// online softmax between them (scores never leave the block). Numeric (bf16 Q and P), not bit-identical to the grouped path.
namespace qsatc {
constexpr int D = 256, TK = 32, QP = D + 8, KP = D + 8, PP = TK + 8;
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    tqllm_dev::mma_f32_bf16_k16r(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ uint32_t pack2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return uint32_t(__bfloat16_as_ushort(lo)) | (uint32_t(__bfloat16_as_ushort(hi)) << 16);
}
constexpr size_t smem_bytes() { return size_t(16 * QP + 2 * TK * KP + 16 * PP) * 2 + size_t(16 * TK + 3 * 16) * 4 + 2 * TK * 4; }
}  // namespace qsatc
// NW warps: 4 (each S / softmax / PV share as below) or 8 (two blocks per SM either way: the extra warps add gathers in
// flight; S stays on warps 0-3, softmax rows and PV output dims split 8 ways; every value is computed in the same order)
template<int NW, int G = 12, tqllm_cuda::QsaKvKind KKind = tqllm_cuda::QsaKvKind::Bf16, tqllm_cuda::QsaKvKind VKind = tqllm_cuda::QsaKvKind::Bf16>
__global__ void __launch_bounds__(NW * 32) qsa_prefill_tc_k(const float * __restrict__ query, const void * __restrict__ keys,
                                                           const void * __restrict__ values, const int32_t * __restrict__ positions,
                                                           const uint8_t * __restrict__ valid, float * __restrict__ output,
                                                           int width, int first_cells, int kv_heads) {
    using namespace qsatc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    using namespace nvcuda;
    using qsa_t = __half;
#else
    using qsa_t = __nv_bfloat16;
#endif
    extern __shared__ __align__(16) unsigned char sm_raw[];
    qsa_t * Qs = reinterpret_cast<qsa_t *>(sm_raw);
    qsa_t * Ks = Qs + 16 * QP, * Vs = Ks + TK * KP, * Ps = Vs + TK * KP;
    float * Ss = reinterpret_cast<float *>(Ps + 16 * PP), * mrow = Ss + 16 * TK, * lrow = mrow + 16, * arow = lrow + 16;
    int * cell = reinterpret_cast<int *>(arow + 16), * vflag = cell + TK;  // vflag: the row is valid (a score, 0 when not read)
    const int kv_head = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int heads = G * kv_heads, cells = first_cells + t;
    // positions null: dense causal attention over cells 0 .. cells - 1 (no selection lists; tiles past the cut are skipped)
    const bool dense = positions == nullptr;
    if (!dense) { positions += int64_t(t) * width; valid += int64_t(t) * width; }
    const int lim = dense ? min(width, cells) : width;
    const float scale = rsqrtf(float(D));
    constexpr int NTW = NW * 32, DW = D / NW, JT = DW / 8, RW = 16 / NW;  // threads, PV dims per warp, its n8 tiles, softmax rows
    for (int i = tid; i < 16 * D; i += NTW) {  // rows 12..15 zero
        const int r = i / D, d = i % D;
        const float qv = r < G ? query[(int64_t(t) * heads + kv_head * G + r) * D + d] * scale : 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        Qs[r * QP + d] = __float2half(qv);
#else
        Qs[r * QP + d] = __float2bfloat16(qv);
#endif
    }
    if (tid < 16) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int CPT = (16 * D) / NTW, DPT = D / CPT;
    const int o_row = tid / DPT, o_d0 = tid % DPT;
    float o_reg[CPT];
#pragma unroll
    for (int k = 0; k < CPT; ++k) o_reg[k] = 0.f;
#else
    float acc[JT][4];  // warp: output dims warp * DW .. + DW - 1 (JT n8 tiles), rows g / g + 8
#pragma unroll
    for (int j = 0; j < JT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#endif
    for (int base = 0; base < lim; base += TK) {
        __syncthreads();  // previous tile's K / V / P reads are done
        if (tid < TK) {
            const int row = base + tid;
            if (dense) { vflag[tid] = row < lim; cell[tid] = row < lim ? row : -1; }
            else {
                const int pos = row < width ? positions[row] : -1;
                vflag[tid] = row < width && valid[row];
                cell[tid] = vflag[tid] && pos >= 0 && pos < cells ? pos : -1;
            }
        }
        __syncthreads();
        if constexpr (KKind == tqllm_cuda::QsaKvKind::Bf16 && VKind == tqllm_cuda::QsaKvKind::Bf16) {
            const __nv_bfloat16 * kb = reinterpret_cast<const __nv_bfloat16 *>(keys);
            const __nv_bfloat16 * vb = reinterpret_cast<const __nv_bfloat16 *>(values);
            for (int i = tid; i < TK * (D / 8); i += NTW) {  // 16-byte pieces of the gathered rows (zero for unread rows)
                const int r = i / (D / 8), c8 = (i % (D / 8)) * 8, pos = cell[r];
                uint4 kk = make_uint4(0, 0, 0, 0), vv = kk;
                if (pos >= 0) {
                    kk = __ldg(reinterpret_cast<const uint4 *>(kb + (int64_t(pos) * kv_heads + kv_head) * D + c8));
                    vv = __ldg(reinterpret_cast<const uint4 *>(vb + (int64_t(pos) * kv_heads + kv_head) * D + c8));
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
                auto bf8_to_h8 = [](uint4 v) {
                    const __nv_bfloat16 * b = reinterpret_cast<const __nv_bfloat16 *>(&v);
                    uint4 o; __half * h = reinterpret_cast<__half *>(&o);
#pragma unroll
                    for (int j = 0; j < 8; ++j) h[j] = __float2half(__bfloat162float(b[j]));
                    return o;
                };
                *reinterpret_cast<uint4 *>(Ks + r * KP + c8) = pos >= 0 ? bf8_to_h8(kk) : kk;
                *reinterpret_cast<uint4 *>(Vs + r * KP + c8) = pos >= 0 ? bf8_to_h8(vv) : vv;
#else
                *reinterpret_cast<uint4 *>(Ks + r * KP + c8) = kk; *reinterpret_cast<uint4 *>(Vs + r * KP + c8) = vv;
#endif
            }
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
            unpack_kv_block_to_smem<KKind, qsa_t, true>(keys, Ks, KP, TK, kv_heads, kv_head, cell, 0, tid, NTW, D);
            unpack_kv_block_to_smem<VKind, qsa_t, true>(values, Vs, KP, TK, kv_heads, kv_head, cell, 0, tid, NTW, D);
#else
            // 8 elements per load (stage_kv8: the values load_kv_elem gives; zero for unread rows): the per-byte gathers made
            // this kernel 5x slower than the BF16 one (3090, 105K prompt, qsa-q8: 20 ms per 2048-query block)
            for (int i = tid; i < TK * (D / 8); i += NTW) {
                const int r = i / (D / 8), c8 = (i % (D / 8)) * 8, pos = cell[r];
                if (pos >= 0) {
                    stage_kv8<KKind>(keys, pos, kv_heads, kv_head, c8, Ks + r * KP + c8);
                    stage_kv8<VKind>(values, pos, kv_heads, kv_head, c8, Vs + r * KP + c8);
                } else {
                    *reinterpret_cast<uint4 *>(Ks + r * KP + c8) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(Vs + r * KP + c8) = make_uint4(0, 0, 0, 0);
                }
            }
#endif
        }
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        if (warp < 2) {  // S = Q K^T: warp 0/1 -> two 16x16 tiles
            const int n0 = warp * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.f);
#pragma unroll 4
            for (int k0 = 0; k0 < D; k0 += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, Qs + k0, QP);
                wmma::load_matrix_sync(b, Ks + n0 * KP + k0, KP);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(Ss + n0, c, TK, wmma::mem_row_major);
        }
#else
        if (warp < 4) {   // S = Q K^T: warp w -> keys w * 8 .. + 7 (one n8 tile), k over D
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const int n0 = warp * 8;
#pragma unroll 4
            for (int k0 = 0; k0 < D; k0 += 16) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t *>(Qs + g * QP + k0 + tq * 2);
                a[1] = *reinterpret_cast<const uint32_t *>(Qs + (g + 8) * QP + k0 + tq * 2);
                a[2] = *reinterpret_cast<const uint32_t *>(Qs + g * QP + k0 + tq * 2 + 8);
                a[3] = *reinterpret_cast<const uint32_t *>(Qs + (g + 8) * QP + k0 + tq * 2 + 8);
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(Ks + (n0 + g) * KP + k0 + tq * 2);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(Ks + (n0 + g) * KP + k0 + tq * 2 + 8);
                mma16816(c, a, b0, b1);
            }
            Ss[g * TK + n0 + tq * 2] = c[0]; Ss[g * TK + n0 + tq * 2 + 1] = c[1];
            Ss[(g + 8) * TK + n0 + tq * 2] = c[2]; Ss[(g + 8) * TK + n0 + tq * 2 + 1] = c[3];
        }
#endif
        __syncthreads();
        // online softmax: warp w -> rows RW w .. RW w + RW - 1, lane = key
#pragma unroll
        for (int rr = 0; rr < RW; ++rr) {
            const int r = warp * RW + rr;
            const float sv = !vflag[lane] ? -INFINITY : cell[lane] >= 0 ? Ss[r * TK + lane] : 0.f;  // as grouped_scores: valid, unread = 0
            float mx = sv;
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = mrow[r], m_new = fmaxf(m_old, mx);
            const float p = m_new == -INFINITY ? 0.f : __expf(sv - m_new);
            float sum = p;
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
            Ps[r * PP + lane] = __float2half(p);
#else
            Ps[r * PP + lane] = __float2bfloat16(p);
#endif
            __syncwarp();
            if (lane == 0) {
                const float alpha = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                arow[r] = alpha; lrow[r] = lrow[r] * alpha + sum; mrow[r] = m_new;
            }
        }
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        {   // O = alpha O + P V via FP16 wmma staged through Ks (free after S)
            float * pv_buf = reinterpret_cast<float *>(Ks);
            constexpr int TW = (D / 16) / NW;
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                const int n0 = (warp * TW + j) * 16;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv;
                wmma::fill_fragment(pv, 0.f);
#pragma unroll
                for (int k0 = 0; k0 < TK; k0 += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                    wmma::load_matrix_sync(a, Ps + k0, PP);
                    wmma::load_matrix_sync(b, Vs + k0 * KP + n0, KP);
                    wmma::mma_sync(pv, a, b, pv);
                }
                wmma::store_matrix_sync(pv_buf + n0, pv, D, wmma::mem_row_major);
            }
            __syncthreads();
            const float al = arow[o_row];
#pragma unroll
            for (int k = 0; k < CPT; ++k) o_reg[k] = o_reg[k] * al + pv_buf[o_row * D + o_d0 + k * DPT];
        }
#else
        {   // O = alpha O + P V: warp w -> output dims w * DW .. + DW - 1, k over the tile's keys
            const float al0 = arow[g], al1 = arow[g + 8];
#pragma unroll
            for (int j = 0; j < JT; ++j) { acc[j][0] *= al0; acc[j][1] *= al0; acc[j][2] *= al1; acc[j][3] *= al1; }
#pragma unroll
            for (int k0 = 0; k0 < TK; k0 += 16) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t *>(Ps + g * PP + k0 + tq * 2);
                a[1] = *reinterpret_cast<const uint32_t *>(Ps + (g + 8) * PP + k0 + tq * 2);
                a[2] = *reinterpret_cast<const uint32_t *>(Ps + g * PP + k0 + tq * 2 + 8);
                a[3] = *reinterpret_cast<const uint32_t *>(Ps + (g + 8) * PP + k0 + tq * 2 + 8);
#pragma unroll
                for (int j = 0; j < JT; ++j) {
                    const int n = warp * DW + j * 8 + g;  // B[k][n] = V[key k][dim n]
                    const uint32_t b0 = pack2(Vs[(k0 + tq * 2) * KP + n], Vs[(k0 + tq * 2 + 1) * KP + n]);
                    const uint32_t b1 = pack2(Vs[(k0 + tq * 2 + 8) * KP + n], Vs[(k0 + tq * 2 + 9) * KP + n]);
                    mma16816(acc[j], a, b0, b1);
                }
            }
        }
#endif
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if (o_row < G) {
        const float il = lrow[o_row] > 0.f ? 1.f / lrow[o_row] : 0.f;
        float * o = output + (int64_t(t) * heads + kv_head * G + o_row) * D;
#pragma unroll
        for (int k = 0; k < CPT; ++k) o[o_d0 + k * DPT] = o_reg[k] * il;
    }
#else
    const float il0 = lrow[g] > 0.f ? 1.f / lrow[g] : 0.f, il1 = lrow[g + 8] > 0.f ? 1.f / lrow[g + 8] : 0.f;
#pragma unroll
    for (int j = 0; j < JT; ++j) {
        const int d = warp * DW + j * 8 + tq * 2;
        if (g < G) {
            float * o = output + (int64_t(t) * heads + kv_head * G + g) * D + d;
            o[0] = acc[j][0] * il0; o[1] = acc[j][1] * il0;
        }
        if (g + 8 < G) {
            float * o = output + (int64_t(t) * heads + kv_head * G + g + 8) * D + d;
            o[0] = acc[j][2] * il1; o[1] = acc[j][3] * il1;
        }
    }
#endif
}
// qsa_prefill_tc_k<8> with the gathers overlapped (cp.async): K of tile i + 1 loads during tile i's softmax and PV, V of
// tile i + 1 during S of tile i + 1; the same shared buffers (only the cell lists are doubled) and every value computed in
// the same order, so the output is bit-identical (test qsa_tc)
namespace qsatc {
__device__ __forceinline__ void cp16(void * dst, const void * src, bool on) {
    tqllm_dev::cp_async_cg16(dst, src, on ? 16 : 0);
}
__device__ __forceinline__ void cp_commit() { tqllm_dev::cp_async_commit(); }
__device__ __forceinline__ void cp_wait1() { tqllm_dev::cp_async_wait<1>(); }
constexpr size_t smem_pipe_bytes() { return smem_bytes() + 2 * TK * 4; }
constexpr size_t smem_fast_bytes() { return smem_bytes() + 16 * TK * 4; }
}  // namespace qsatc

// Fast 8-warp TK=32 tensor-core QSA kernel (<=47KB SMEM -> 2 CTAs/SM): all 8 warps split QK^T along K,
// ldmatrix.x4 loads Q/K/P/V^T, skips dead heads when G<=8, and orders blocks (token, kv_head) for L2 locality.
template<int G = 12, tqllm_cuda::QsaKvKind KKind = tqllm_cuda::QsaKvKind::Bf16, tqllm_cuda::QsaKvKind VKind = tqllm_cuda::QsaKvKind::Bf16>
__global__ void __launch_bounds__(256) qsa_prefill_tc_fast_k(
    const float * __restrict__ query, const void * __restrict__ keys,
    const void * __restrict__ values, const int32_t * __restrict__ positions,
    const uint8_t * __restrict__ valid, float * __restrict__ output, int width, int first_cells, int kv_heads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace qsatc;
    constexpr int NW = 8, NTW = NW * 32, DW = D / NW, JT = DW / 8;
    extern __shared__ __align__(16) unsigned char sm_raw[];
    __nv_bfloat16 * Qs = reinterpret_cast<__nv_bfloat16 *>(sm_raw);
    __nv_bfloat16 * Ks = Qs + 16 * QP, * Vs = Ks + TK * KP, * Ps = Vs + TK * KP;
    float * Ss = reinterpret_cast<float *>(Ps + 16 * PP), * Ss_hi = Ss + 16 * TK;
    float * mrow = Ss_hi + 16 * TK, * lrow = mrow + 16, * arow = lrow + 16;
    int * cell = reinterpret_cast<int *>(arow + 16), * vflag = cell + TK;
    const int t = blockIdx.x, kv_head = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int heads = G * kv_heads, cells = first_cells + t;
    const bool dense = positions == nullptr;
    if (!dense) { positions += int64_t(t) * width; valid += int64_t(t) * width; }
    const int lim = dense ? min(width, cells) : width;
    const float scale = rsqrtf(float(D));
    for (int i = tid; i < 16 * D; i += NTW) {
        const int r = i / D, d = i % D;
        Qs[r * QP + d] = __float2bfloat16(r < G ? query[(int64_t(t) * heads + kv_head * G + r) * D + d] * scale : 0.f);
    }
    for (int i = tid; i < 16 * PP; i += NTW) Ps[i] = __float2bfloat16(0.f);
    if (tid < 16) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; arow[tid] = 0.f; }
    float acc[JT][4];
#pragma unroll
    for (int j = 0; j < JT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int base = 0; base < lim; base += TK) {
        __syncthreads();
        if (tid < TK) {
            const int row = base + tid;
            if (dense) { vflag[tid] = row < lim; cell[tid] = row < lim ? row : -1; }
            else {
                const int pos = row < width ? positions[row] : -1;
                vflag[tid] = row < width && valid[row];
                cell[tid] = vflag[tid] && pos >= 0 && pos < cells ? pos : -1;
            }
        }
        __syncthreads();
        if constexpr (KKind == tqllm_cuda::QsaKvKind::Bf16 && VKind == tqllm_cuda::QsaKvKind::Bf16) {
            const __nv_bfloat16 * kb = reinterpret_cast<const __nv_bfloat16 *>(keys);
            const __nv_bfloat16 * vb = reinterpret_cast<const __nv_bfloat16 *>(values);
            for (int i = tid; i < TK * (D / 8); i += NTW) {
                const int r = i >> 5, c8 = (i & 31) << 3, pos = cell[r];
                uint4 kk = make_uint4(0, 0, 0, 0), vv = kk;
                if (pos >= 0) {
                    const int64_t row_off = (int64_t(pos) * kv_heads + kv_head) * D + c8;
                    kk = __ldg(reinterpret_cast<const uint4 *>(kb + row_off));
                    vv = __ldg(reinterpret_cast<const uint4 *>(vb + row_off));
                }
                *reinterpret_cast<uint4 *>(Ks + r * KP + c8) = kk;
                *reinterpret_cast<uint4 *>(Vs + r * KP + c8) = vv;
            }
        } else if constexpr (KKind == tqllm_cuda::QsaKvKind::Q8 && VKind == tqllm_cuda::QsaKvKind::Q8) {
            for (int i = tid; i < TK * (D / 16); i += NTW) {
                const int r = i >> 4, c16 = (i & 15) << 4, pos = cell[r];
                if (pos >= 0) {
                    stage_kv16_q8(keys, pos, kv_heads, kv_head, c16, Ks + r * KP + c16);
                    stage_kv16_q8(values, pos, kv_heads, kv_head, c16, Vs + r * KP + c16);
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(Ks + r * KP + c16) = z;
                    *reinterpret_cast<uint4 *>(Ks + r * KP + c16 + 8) = z;
                    *reinterpret_cast<uint4 *>(Vs + r * KP + c16) = z;
                    *reinterpret_cast<uint4 *>(Vs + r * KP + c16 + 8) = z;
                }
            }
        } else {
            for (int i = tid; i < TK * (D / 8); i += NTW) {
                const int r = i >> 5, c8 = (i & 31) << 3, pos = cell[r];
                if (pos >= 0) {
                    stage_kv8<KKind>(keys, pos, kv_heads, kv_head, c8, Ks + r * KP + c8);
                    stage_kv8<VKind>(values, pos, kv_heads, kv_head, c8, Vs + r * KP + c8);
                } else {
                    *reinterpret_cast<uint4 *>(Ks + r * KP + c8) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(Vs + r * KP + c8) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();
        {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const int n0 = (warp & 3) * 8;
            const int k_start = (warp >> 2) * (D / 2);
            const __nv_bfloat16 * qp_base = Qs + ((lane & 7) + ((lane >> 3) & 1) * 8) * QP + (lane >> 4) * 8;
            const __nv_bfloat16 * kp_base = Ks + (n0 + (lane & 7)) * KP + ((lane >> 3) & 1) * 8;
#pragma unroll 4
            for (int k0 = k_start; k0 < k_start + D / 2; k0 += 16) {
                uint32_t a[4], b0, b1, t2, t3;
                tqllm_dev::ldsm_r<4, false>(a[0], a[1], a[2], a[3], qp_base + k0);
                tqllm_dev::ldsm_r<2, false>(b0, b1, t2, t3, kp_base + k0);
                mma16816(c, a, b0, b1);
            }
            float * Sdst = (warp < 4) ? Ss : Ss_hi;
            Sdst[g * TK + n0 + tq * 2] = c[0];
            Sdst[g * TK + n0 + tq * 2 + 1] = c[1];
            if constexpr (G > 8) {
                Sdst[(g + 8) * TK + n0 + tq * 2] = c[2];
                Sdst[(g + 8) * TK + n0 + tq * 2 + 1] = c[3];
            }
        }
        __syncthreads();
        auto do_soft = [&](int r) {
            const float sv = !vflag[lane] ? -INFINITY : cell[lane] >= 0 ? (Ss[r * TK + lane] + Ss_hi[r * TK + lane]) : 0.f;
            float mx = sv;
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = mrow[r], m_new = fmaxf(m_old, mx);
            const float p = m_new == -INFINITY ? 0.f : __expf(sv - m_new);
            float sum = p;
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            Ps[r * PP + lane] = __float2bfloat16(p);
            __syncwarp();
            if (lane == 0) {
                const float alpha = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                arow[r] = alpha; lrow[r] = lrow[r] * alpha + sum; mrow[r] = m_new;
            }
        };
        if (warp < G) do_soft(warp);
        if constexpr (G > 8) { if (warp + 8 < G) do_soft(warp + 8); }
        __syncthreads();
        {
            const float al0 = arow[g], al1 = (G > 8) ? arow[g + 8] : 0.f;
#pragma unroll
            for (int j = 0; j < JT; ++j) {
                acc[j][0] *= al0; acc[j][1] *= al0;
                if constexpr (G > 8) { acc[j][2] *= al1; acc[j][3] *= al1; }
            }
            const __nv_bfloat16 * pp_base = Ps + ((lane & 7) + ((lane >> 3) & 1) * 8) * PP + (lane >> 4) * 8;
            const __nv_bfloat16 * vp_base = Vs + (((lane >> 3) & 1) * 8 + (lane & 7)) * KP + warp * DW + (lane >> 4) * 8;
#pragma unroll
            for (int k0 = 0; k0 < TK; k0 += 16) {
                uint32_t a[4], b0, b1, b2, b3;
                tqllm_dev::ldsm_r<4, false>(a[0], a[1], a[2], a[3], pp_base + k0);
                tqllm_dev::ldsm_r<4, true>(b0, b1, b2, b3, vp_base + k0 * KP);
                mma16816(acc[0], a, b0, b1);
                mma16816(acc[1], a, b2, b3);
                tqllm_dev::ldsm_r<4, true>(b0, b1, b2, b3, vp_base + k0 * KP + 16);
                mma16816(acc[2], a, b0, b1);
                mma16816(acc[3], a, b2, b3);
            }
        }
    }
    __syncthreads();
    const float il0 = lrow[g] > 0.f ? 1.f / lrow[g] : 0.f;
    const float il1 = (G > 8 && lrow[g + 8] > 0.f) ? 1.f / lrow[g + 8] : 0.f;
#pragma unroll
    for (int j = 0; j < JT; ++j) {
        const int d = warp * DW + j * 8 + tq * 2;
        if (g < G) {
            float * o = output + (int64_t(t) * heads + kv_head * G + g) * D + d;
            o[0] = acc[j][0] * il0; o[1] = acc[j][1] * il0;
        }
        if constexpr (G > 8) {
            if (g + 8 < G) {
                float * o = output + (int64_t(t) * heads + kv_head * G + g + 8) * D + d;
                o[0] = acc[j][2] * il1; o[1] = acc[j][3] * il1;
            }
        }
    }
#else
    (void)query; (void)keys; (void)values; (void)positions; (void)valid; (void)output; (void)width; (void)first_cells; (void)kv_heads;
#endif
}
template<int G = 12> __global__ void __launch_bounds__(256) qsa_prefill_tc_pipe_k(const float * __restrict__ query, const __nv_bfloat16 * __restrict__ keys,
                                                            const __nv_bfloat16 * __restrict__ values, const int32_t * __restrict__ positions,
                                                            const uint8_t * __restrict__ valid, float * __restrict__ output,
                                                            int width, int first_cells, int kv_heads) {
    using namespace qsatc;
    constexpr int NW = 8;
    extern __shared__ __align__(16) unsigned char sm_raw[];
    __nv_bfloat16 * Qs = reinterpret_cast<__nv_bfloat16 *>(sm_raw);
    __nv_bfloat16 * Ks = Qs + 16 * QP, * Vs = Ks + TK * KP, * Ps = Vs + TK * KP;
    float * Ss = reinterpret_cast<float *>(Ps + 16 * PP), * mrow = Ss + 16 * TK, * lrow = mrow + 16, * arow = lrow + 16;
    int * cellb = reinterpret_cast<int *>(arow + 16), * vflagb = cellb + 2 * TK;  // [2][TK] each
    const int kv_head = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int heads = G * kv_heads, cells = first_cells + t;
    const bool dense = positions == nullptr;
    if (!dense) { positions += int64_t(t) * width; valid += int64_t(t) * width; }
    const int lim = dense ? min(width, cells) : width;
    const float scale = rsqrtf(float(D));
    constexpr int NTW = NW * 32, DW = D / NW, JT = DW / 8, RW = 16 / NW;
    for (int i = tid; i < 16 * D; i += NTW) {
        const int r = i / D, d = i % D;
        Qs[r * QP + d] = __float2bfloat16(r < G ? query[(int64_t(t) * heads + kv_head * G + r) * D + d] * scale : 0.f);
    }
    if (tid < 16) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
    float acc[JT][4];
#pragma unroll
    for (int j = 0; j < JT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    auto cells_of = [&](int base, int b) {  // threads < TK: the tile's cell list into buffer b
        if (tid < TK) {
            const int row = base + tid;
            int vf, cl;
            if (dense) { vf = row < lim; cl = row < lim ? row : -1; }
            else {
                const int pos = row < width ? positions[row] : -1;
                vf = row < width && valid[row];
                cl = vf && pos >= 0 && pos < cells ? pos : -1;
            }
            vflagb[b * TK + tid] = vf; cellb[b * TK + tid] = cl;
        }
    };
    auto issue = [&](__nv_bfloat16 * dst, const __nv_bfloat16 * src, int b) {  // the tile's rows of K or V (zero for unread rows)
        for (int i = tid; i < TK * (D / 8); i += NTW) {
            const int r = i / (D / 8), c8 = (i % (D / 8)) * 8, pos = cellb[b * TK + r];
            cp16(dst + r * KP + c8, src + (int64_t(pos >= 0 ? pos : 0) * kv_heads + kv_head) * D + c8, pos >= 0);
        }
        cp_commit();
    };
    if (lim > 0) { cells_of(0, 0); __syncthreads(); issue(Ks, keys, 0); issue(Vs, values, 0); }
    for (int base = 0, it = 0; base < lim; base += TK, ++it) {
        const int b = it & 1;
        cp_wait1(); __syncthreads();  // K of this tile landed (V may still be in flight)
        if (warp < 4) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const int n0 = warp * 8;
#pragma unroll 4
            for (int k0 = 0; k0 < D; k0 += 16) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t *>(Qs + g * QP + k0 + tq * 2);
                a[1] = *reinterpret_cast<const uint32_t *>(Qs + (g + 8) * QP + k0 + tq * 2);
                a[2] = *reinterpret_cast<const uint32_t *>(Qs + g * QP + k0 + tq * 2 + 8);
                a[3] = *reinterpret_cast<const uint32_t *>(Qs + (g + 8) * QP + k0 + tq * 2 + 8);
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(Ks + (n0 + g) * KP + k0 + tq * 2);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(Ks + (n0 + g) * KP + k0 + tq * 2 + 8);
                mma16816(c, a, b0, b1);
            }
            Ss[g * TK + n0 + tq * 2] = c[0]; Ss[g * TK + n0 + tq * 2 + 1] = c[1];
            Ss[(g + 8) * TK + n0 + tq * 2] = c[2]; Ss[(g + 8) * TK + n0 + tq * 2 + 1] = c[3];
        }
        const bool more = base + TK < lim;
        if (more) cells_of(base + TK, b ^ 1);
        __syncthreads();  // S done (Ks free), next cell list written
        if (more) issue(Ks, keys, b ^ 1); else cp_commit();  // an empty group keeps the wait count uniform
        const int * cell = cellb + b * TK; const int * vflag = vflagb + b * TK;
#pragma unroll
        for (int rr = 0; rr < RW; ++rr) {
            const int r = warp * RW + rr;
            const float sv = !vflag[lane] ? -INFINITY : cell[lane] >= 0 ? Ss[r * TK + lane] : 0.f;
            float mx = sv;
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = mrow[r], m_new = fmaxf(m_old, mx);
            const float p = m_new == -INFINITY ? 0.f : __expf(sv - m_new);
            float sum = p;
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            Ps[r * PP + lane] = __float2bfloat16(p);
            __syncwarp();
            if (lane == 0) {
                const float alpha = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                arow[r] = alpha; lrow[r] = lrow[r] * alpha + sum; mrow[r] = m_new;
            }
        }
        cp_wait1(); __syncthreads();  // V of this tile landed (the next K may still be in flight), P written
        {
            const float al0 = arow[g], al1 = arow[g + 8];
#pragma unroll
            for (int j = 0; j < JT; ++j) { acc[j][0] *= al0; acc[j][1] *= al0; acc[j][2] *= al1; acc[j][3] *= al1; }
#pragma unroll
            for (int k0 = 0; k0 < TK; k0 += 16) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t *>(Ps + g * PP + k0 + tq * 2);
                a[1] = *reinterpret_cast<const uint32_t *>(Ps + (g + 8) * PP + k0 + tq * 2);
                a[2] = *reinterpret_cast<const uint32_t *>(Ps + g * PP + k0 + tq * 2 + 8);
                a[3] = *reinterpret_cast<const uint32_t *>(Ps + (g + 8) * PP + k0 + tq * 2 + 8);
#pragma unroll
                for (int j = 0; j < JT; ++j) {
                    const int n = warp * DW + j * 8 + g;
                    const uint32_t b0 = pack2(Vs[(k0 + tq * 2) * KP + n], Vs[(k0 + tq * 2 + 1) * KP + n]);
                    const uint32_t b1 = pack2(Vs[(k0 + tq * 2 + 8) * KP + n], Vs[(k0 + tq * 2 + 9) * KP + n]);
                    mma16816(acc[j], a, b0, b1);
                }
            }
        }
        __syncthreads();  // PV done (Vs free)
        if (more) issue(Vs, values, b ^ 1); else cp_commit();
    }
    tqllm_dev::cp_async_wait_all();
    __syncthreads();
    const float il0 = lrow[g] > 0.f ? 1.f / lrow[g] : 0.f, il1 = lrow[g + 8] > 0.f ? 1.f / lrow[g + 8] : 0.f;
#pragma unroll
    for (int j = 0; j < JT; ++j) {
        const int d = warp * DW + j * 8 + tq * 2;
        if (g < G) {
            float * o = output + (int64_t(t) * heads + kv_head * G + g) * D + d;
            o[0] = acc[j][0] * il0; o[1] = acc[j][1] * il0;
        }
        if (g + 8 < G) {
            float * o = output + (int64_t(t) * heads + kv_head * G + g + 8) * D + d;
            o[0] = acc[j][2] * il1; o[1] = acc[j][3] * il1;
        }
    }
}
// tensor-core prefill attention at 8 warps (test qsa_tc, bit-identical to 4 warps: GB10 1.12-1.28x, RTX 3090 1.24-1.26x);
// qsa_set_tc(0 / 1 / 2 / 3): the scalar kernel / 4 / 8 warps / 8 warps with overlapped gathers (tests)
static int g_qsa_tc = 4;  // 4: 8 warps TK=64 ldmatrix (falls back to 2 if SMEM < smem_fast_bytes)
void qsa_set_tc(int on) { g_qsa_tc = on; }
static int qsa_tc_mode() { return g_qsa_tc; }

template<int G> static void qsa_tc_attr_g() {
    static tqllm_dev::PerDevice opt_in;
    opt_in.once([] {
        tqllm_dev::set_dyn_smem(qsa_prefill_tc_k<4, G>, int(qsatc::smem_bytes()), "qsa_prefill_tc_k<4>");
        tqllm_dev::set_dyn_smem(qsa_prefill_tc_k<8, G>, int(qsatc::smem_bytes()), "qsa_prefill_tc_k<8>");
        tqllm_dev::set_dyn_smem(qsa_prefill_tc_k<8, G, QsaKvKind::Q8, QsaKvKind::Q8>, int(qsatc::smem_bytes()), "qsa_prefill_tc_k<8,q8>");
        tqllm_dev::set_dyn_smem(qsa_prefill_tc_k<8, G, QsaKvKind::Q8, QsaKvKind::Q4>, int(qsatc::smem_bytes()), "qsa_prefill_tc_k<8,q8q4>");
        if (!tqllm_dev::attn_volta()) {
            tqllm_dev::set_dyn_smem(qsa_prefill_tc_pipe_k<G>, int(qsatc::smem_pipe_bytes()), "qsa_prefill_tc_pipe_k");
            if (tqllm_dev::smem_optin() >= qsatc::smem_fast_bytes()) {
                tqllm_dev::set_dyn_smem(qsa_prefill_tc_fast_k<G>, int(qsatc::smem_fast_bytes()), "qsa_prefill_tc_fast_k");
                tqllm_dev::set_dyn_smem(qsa_prefill_tc_fast_k<G, QsaKvKind::Q8, QsaKvKind::Q8>, int(qsatc::smem_fast_bytes()), "qsa_prefill_tc_fast_k<q8>");
                tqllm_dev::set_dyn_smem(qsa_prefill_tc_fast_k<G, QsaKvKind::Q8, QsaKvKind::Q4>, int(qsatc::smem_fast_bytes()), "qsa_prefill_tc_fast_k<q8q4>");
            }
        }
        if constexpr (G == 8) qsa_grp_attr_g8();
    });
}
template<int G> static void launch_qsa_tc(int tc, const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                                          const int32_t * positions, const uint8_t * valid, float * output, int width, int first_cells,
                                          int kv_heads, int tokens, cudaStream_t stream, bool allow_cp_async = true) {
    qsa_tc_attr_g<G>();
    if constexpr (G == 8) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone;
        if (!capturing && allow_cp_async &&
            ((tc == 4 && tokens >= 32 && !tqllm_dev::attn_volta()) ||
             (tc >= 2 && tokens >= 16 && tqllm_dev::attn_volta()))) {
            if (qsa_launch_grp_g8(4, query, keys, values, positions, valid, output, width, first_cells, kv_heads, tokens, stream)) return;
        }
    }
    if (tc == 4 && !tqllm_dev::attn_volta() && tqllm_dev::smem_optin() >= qsatc::smem_fast_bytes())
        qsa_prefill_tc_fast_k<G><<<dim3(tokens, kv_heads), 256, qsatc::smem_fast_bytes(), stream>>>(query, keys, values, positions, valid, output, width, first_cells, kv_heads);
    else if (allow_cp_async && tc == 3 && !tqllm_dev::attn_volta()) qsa_prefill_tc_pipe_k<G><<<dim3(kv_heads, tokens), 256, qsatc::smem_pipe_bytes(), stream>>>(query, keys, values, positions, valid, output, width, first_cells, kv_heads);
    else if (tc >= 2) qsa_prefill_tc_k<8, G><<<dim3(kv_heads, tokens), 256, qsatc::smem_bytes(), stream>>>(query, keys, values, positions, valid, output, width, first_cells, kv_heads);
    else qsa_prefill_tc_k<4, G><<<dim3(kv_heads, tokens), 128, qsatc::smem_bytes(), stream>>>(query, keys, values, positions, valid, output, width, first_cells, kv_heads);
    ck(cudaPeekAtLastError());
}
bool qsa_attention_dense_tc(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values, float * output,
                            int tokens, int first_cells, int heads, int kv_heads, int dim, cudaStream_t stream) {
    const int tc = tqllm_dev::attn_volta() ? (qsa_tc_mode() == 0 ? 0 : 2) : qsa_tc_mode();
    const int g = kv_heads > 0 && heads % kv_heads == 0 ? heads / kv_heads : 0;
    if (tc == 0 || (g != 12 && g != 8) || dim != 256 || tokens <= 0 || tokens > 65535 || first_cells <= 0) return false;
    if (!query || !keys || !values || !output) throw std::invalid_argument("QSA dense attention: null pointer");
    const int width = first_cells + tokens - 1;
    if (g == 12) launch_qsa_tc<12>(tc, query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads, tokens, stream);
    else launch_qsa_tc<8>(tc, query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads, tokens, stream);
    return true;
}
bool qsa_tc_ok(int heads, int kv_heads, int dim) {
    const int tc = tqllm_dev::attn_volta() ? (qsa_tc_mode() == 0 ? 0 : 2) : qsa_tc_mode();
    const int g = kv_heads > 0 && heads % kv_heads == 0 ? heads / kv_heads : 0;
    return tc != 0 && (g == 12 || g == 8) && dim == 256;
}
void qsa_attention_grouped(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                           const QsaDeviceSelection & selected, float * scores, float * inv, float * output, int tokens,
                           int first_cells, int heads, int kv_heads, int dim, cudaStream_t stream, bool any_host) {
    const int tc = tqllm_dev::attn_volta() ? (qsa_tc_mode() == 0 ? 0 : 2) : qsa_tc_mode(), g = heads / kv_heads;
    const bool tc_path = tc != 0 && (g == 12 || g == 8) && dim == 256;
    if (!query || !keys || !values || !selected.positions || !selected.valid || (!tc_path && (!scores || !inv)) || !output || tokens <= 0 ||
        tokens > 65535 || selected.width <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
        heads / kv_heads > kQsaMaxGroup || dim <= 0 || dim > 256)
        throw std::invalid_argument("QSA grouped attention: invalid dimensions or pointer");
    if (tc_path) {
        const bool allow_cp_async = !any_host && !scores;
        if (g == 12) launch_qsa_tc<12>(tc, query, keys, values, selected.positions, selected.valid, output, selected.width, first_cells, kv_heads, tokens, stream, allow_cp_async);
        else launch_qsa_tc<8>(tc, query, keys, values, selected.positions, selected.valid, output, selected.width, first_cells, kv_heads, tokens, stream, allow_cp_async);
        return;
    }
    if (heads / kv_heads == 12 && dim == 256) {  // fixed-shape kernel (bitwise equal to the generic one)
        constexpr int rw_env = 1;  // rows per warp (2 and 4 measured 2-4x slower on the 3090)
        const int RW = rw_env == 4 ? 4 : rw_env == 1 ? 1 : 2;
        const int blocks_z = std::max(1, std::min(8, (selected.width + 8 * RW * 8 - 1) / (8 * RW * 8)));
        const dim3 sg(kv_heads, tokens, blocks_z);
        if (RW == 4) grouped_scores_fixed_k<12, 256, 4><<<sg, 256, 0, stream>>>(query, keys, selected.positions, selected.valid, scores, selected.width, first_cells, kv_heads);
        else if (RW == 2) grouped_scores_fixed_k<12, 256, 2><<<sg, 256, 0, stream>>>(query, keys, selected.positions, selected.valid, scores, selected.width, first_cells, kv_heads);
        else grouped_scores_fixed_k<12, 256, 1><<<sg, 256, 0, stream>>>(query, keys, selected.positions, selected.valid, scores, selected.width, first_cells, kv_heads);
        ck(cudaPeekAtLastError());
        grouped_softmax_k<<<dim3(heads, tokens), 128, 0, stream>>>(scores, selected.valid, inv, selected.width, heads);
        ck(cudaPeekAtLastError());
        grouped_values_fixed_k<12, 256><<<dim3(kv_heads, tokens), 256, 0, stream>>>(
            scores, inv, values, selected.positions, selected.valid, output, selected.width, first_cells, kv_heads);
        ck(cudaPeekAtLastError());
        return;
    }
    const int row_blocks = std::max(1, std::min(32, (selected.width + 63) / 64));
    grouped_scores_k<<<dim3(kv_heads, tokens, row_blocks), 256, 0, stream>>>(query, keys, selected.positions, selected.valid, scores,
                                                                             selected.width, first_cells, heads, kv_heads, dim);
    ck(cudaPeekAtLastError());
    grouped_softmax_k<<<dim3(heads, tokens), 128, 0, stream>>>(scores, selected.valid, inv, selected.width, heads);
    ck(cudaPeekAtLastError());
    grouped_values_k<<<dim3(kv_heads, tokens), dim, 0, stream>>>(scores, inv, values, selected.positions, selected.valid, output,
                                                                 selected.width, first_cells, heads, kv_heads, dim);
    ck(cudaPeekAtLastError());
}

namespace {
template <QsaKvKind KKind, QsaKvKind VKind>
__global__ void qsa_quantize_kv_k(const __nv_bfloat16 * __restrict__ k_src, const __nv_bfloat16 * __restrict__ v_src,
                                  void * __restrict__ k_dst, void * __restrict__ v_dst, int kv_heads, int n, int pos0,
                                  const int * d_pos, __nv_bfloat16 * __restrict__ dense_k, __nv_bfloat16 * __restrict__ dense_v,
                                  int dense_cap) {
    const int row = blockIdx.x, tid = threadIdx.x, b = tid >> 5, lane = tid & 31;
    const int token = row / kv_heads, kv_head = row % kv_heads;
    const int pos = (d_pos ? *d_pos : pos0) + token;
    const int64_t dst_hr = int64_t(pos) * kv_heads + kv_head;
    const int d = b * 32 + lane;
    auto write_side = [&](const __nv_bfloat16 * src, void * dst, __nv_bfloat16 * d_dense, auto kind_tag) {
        constexpr QsaKvKind K = decltype(kind_tag)::value;
        const __nv_bfloat16 raw_b = src[int64_t(row) * 256 + d];
        if (d_dense && pos < dense_cap) d_dense[dst_hr * 256 + d] = raw_b;
        const float val = __bfloat162float(raw_b);
        if constexpr (K == QsaKvKind::Bf16) {
            reinterpret_cast<__nv_bfloat16 *>(dst)[dst_hr * 256 + d] = raw_b;
        } else {
            float amax = fabsf(val);
            for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if constexpr (K == QsaKvKind::Q8) {
                const float scale = amax > 0.f ? amax / 127.f : 1.f;
                int q = __float2int_rn(val / scale);
                q = max(-127, min(127, q));
                auto & out = reinterpret_cast<Q8KV256 *>(dst)[dst_hr];
                out.q[d] = int8_t(q);
                if (lane == 0) out.d[b] = __float2half_rn(scale);
            } else {
                const float scale = amax > 0.f ? amax / 7.f : 1.f;
                int q = __float2int_rn(val / scale) + 8;
                q = max(1, min(15, q));
                const int partner = __shfl_xor_sync(0xffffffffu, q, 1);
                auto & out = reinterpret_cast<Q4KV256 *>(dst)[dst_hr];
                if ((lane & 1) == 0) out.q[b * 16 + (lane >> 1)] = uint8_t(q | (partner << 4));
                if (lane == 0) out.d[b] = __float2half_rn(scale);
            }
        }
    };
    write_side(k_src, k_dst, dense_k, std::integral_constant<QsaKvKind, KKind>{});
    write_side(v_src, v_dst, dense_v, std::integral_constant<QsaKvKind, VKind>{});
}

template <QsaKvKind KKind, QsaKvKind VKind>
__global__ void qsa_quantize_kv_multi_k(const __nv_bfloat16 * __restrict__ k_src, const __nv_bfloat16 * __restrict__ v_src,
                                        const QsaQuantKvMulti seqs, int kv_heads) {
    const int row = blockIdx.x, tid = threadIdx.x, b = tid >> 5, lane = tid & 31;
    const int token = row / kv_heads, kv_head = row % kv_heads;
    int sq = 0;
    while (sq + 1 < seqs.count && token >= seqs.off[sq + 1]) ++sq;
    const int local_t = token - seqs.off[sq];
    const int pos = (seqs.d_pos ? seqs.d_pos[sq] : seqs.pos[sq]) + local_t;
    const int64_t dst_hr = int64_t(pos) * kv_heads + kv_head;
    const int d = b * 32 + lane;
    auto write_side = [&](const __nv_bfloat16 * src, void * dst, __nv_bfloat16 * d_dense, int dense_cap, auto kind_tag) {
        constexpr QsaKvKind K = decltype(kind_tag)::value;
        const __nv_bfloat16 raw_b = src[int64_t(row) * 256 + d];
        if (d_dense && pos < dense_cap) d_dense[dst_hr * 256 + d] = raw_b;
        const float val = __bfloat162float(raw_b);
        if constexpr (K == QsaKvKind::Bf16) {
            reinterpret_cast<__nv_bfloat16 *>(dst)[dst_hr * 256 + d] = raw_b;
        } else {
            float amax = fabsf(val);
            for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if constexpr (K == QsaKvKind::Q8) {
                const float scale = amax > 0.f ? amax / 127.f : 1.f;
                int q = __float2int_rn(val / scale);
                q = max(-127, min(127, q));
                auto & out = reinterpret_cast<Q8KV256 *>(dst)[dst_hr];
                out.q[d] = int8_t(q);
                if (lane == 0) out.d[b] = __float2half_rn(scale);
            } else {
                const float scale = amax > 0.f ? amax / 7.f : 1.f;
                int q = __float2int_rn(val / scale) + 8;
                q = max(1, min(15, q));
                const int partner = __shfl_xor_sync(0xffffffffu, q, 1);
                auto & out = reinterpret_cast<Q4KV256 *>(dst)[dst_hr];
                if ((lane & 1) == 0) out.q[b * 16 + (lane >> 1)] = uint8_t(q | (partner << 4));
                if (lane == 0) out.d[b] = __float2half_rn(scale);
            }
        }
    };
    write_side(k_src, seqs.k_dst[sq], seqs.dense_k[sq], seqs.dense_cap[sq], std::integral_constant<QsaKvKind, KKind>{});
    write_side(v_src, seqs.v_dst[sq], seqs.dense_v[sq], seqs.dense_cap[sq], std::integral_constant<QsaKvKind, VKind>{});
}

template <QsaKvKind KKind, QsaKvKind VKind>
__global__ void attention_split_quant_k(const float * query, const void * keys, const void * values,
                                        const int32_t * positions, const uint8_t * valid, float * part, int width,
                                        int first_cells, int heads, int kv_heads, int dim, int splits) {
    const int head = blockIdx.x, t = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = heads / kv_heads, kv_head = head / group, cells = first_cells + t;
    const int per = (width + splits - 1) / splits, r0 = sp * per, r1 = min(width, r0 + per), nr = max(0, r1 - r0);
    positions += int64_t(t) * width; valid += int64_t(t) * width;
    extern __shared__ __align__(16) unsigned char qsmem[];
    float * scores = reinterpret_cast<float *>(qsmem);
    int * cell = reinterpret_cast<int *>(scores + per);
    __shared__ float reduction[128];
    for (int i = tid; i < nr; i += 128) {
        const int row = r0 + i, pos = positions[row];
        cell[i] = valid[row] && pos >= 0 && pos < cells ? pos : -1;
    }
    const float * q = query + (int64_t(t) * heads + head) * dim;
    float * out = part + ((int64_t(t) * heads + head) * splits + sp) * (dim + 2);
    __syncthreads();
    float qreg[8];
    const int nd = (dim + 31) / 32;
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = i < nd && lane + 32 * i < dim ? q[lane + 32 * i] : 0.f;
    for (int i = warp; i < nr; i += 4) {
        float dot = 0.f;
        if (cell[i] >= 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (k < nd && lane + 32 * k < dim)
                    dot = fmaf(qreg[k], load_kv_elem<KKind>(keys, cell[i], kv_heads, kv_head, lane + 32 * k, dim), dot);
        }
        for (int delta = 16; delta; delta >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (lane == 0) scores[i] = valid[r0 + i] ? dot * rsqrtf(float(dim)) : -INFINITY;
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int i = tid; i < nr; i += 128) maximum = fmaxf(maximum, scores[i]);
    reduction[tid] = maximum; __syncthreads();
    for (int delta = 64; delta; delta >>= 1) { if (tid < delta) reduction[tid] = fmaxf(reduction[tid], reduction[tid + delta]); __syncthreads(); }
    maximum = reduction[0]; __syncthreads();
    float sum = 0.f;
    if (isfinite(maximum))
        for (int i = tid; i < nr; i += 128) { const float w = valid[r0 + i] ? expf(scores[i] - maximum) : 0.f; scores[i] = w; sum += w; }
    reduction[tid] = sum; __syncthreads();
    for (int delta = 64; delta; delta >>= 1) { if (tid < delta) reduction[tid] += reduction[tid + delta]; __syncthreads(); }
    if (tid == 0) { out[dim] = maximum; out[dim + 1] = reduction[0]; }
    for (int d = tid; d < dim; d += 128) {
        float value = 0.f;
        if (isfinite(maximum))
            for (int i = 0; i < nr; ++i)
                if (cell[i] >= 0) value = fmaf(scores[i], load_kv_elem<VKind>(values, cell[i], kv_heads, kv_head, d, dim), value);
        out[d] = value;
    }
}

template <QsaKvKind KKind, QsaKvKind VKind>
void qsa_attend_quant_impl(const float * query, const void * keys, const void * values, const QsaDeviceSelection & selected,
                           float * output, int tokens, int first_cells, int heads, int kv_heads, int dim, cudaStream_t stream, int block) {
    if (dim != 256 || !query || !keys || !values || !selected.positions || !selected.valid || !output || tokens <= 0 ||
        tokens > 65535 || selected.width <= 0 || selected.width > 8192 || heads <= 0 || kv_heads <= 0 || heads % kv_heads)
        throw std::invalid_argument("QSA quantized selected attention: invalid dimensions or pointer");
    const int g = heads / kv_heads;
    if (std::max(tokens, block) >= 32 && (g == 12 || g == 8)) {
        const int tc = tqllm_dev::attn_volta() ? 2 : qsa_tc_mode();
        const bool fast = tc == 4 && !tqllm_dev::attn_volta() && tqllm_dev::smem_optin() >= qsatc::smem_fast_bytes();
        if (g == 12) {
            qsa_tc_attr_g<12>();
            if (fast) qsa_prefill_tc_fast_k<12, KKind, VKind><<<dim3(tokens, kv_heads), 256, qsatc::smem_fast_bytes(), stream>>>(query, keys, values, selected.positions, selected.valid, output, selected.width, first_cells, kv_heads);
            else qsa_prefill_tc_k<8, 12, KKind, VKind><<<dim3(kv_heads, tokens), 256, qsatc::smem_bytes(), stream>>>(query, keys, values, selected.positions, selected.valid, output, selected.width, first_cells, kv_heads);
        } else {
            qsa_tc_attr_g<8>();
            if (fast) qsa_prefill_tc_fast_k<8, KKind, VKind><<<dim3(tokens, kv_heads), 256, qsatc::smem_fast_bytes(), stream>>>(query, keys, values, selected.positions, selected.valid, output, selected.width, first_cells, kv_heads);
            else qsa_prefill_tc_k<8, 8, KKind, VKind><<<dim3(kv_heads, tokens), 256, qsatc::smem_bytes(), stream>>>(query, keys, values, selected.positions, selected.valid, output, selected.width, first_cells, kv_heads);
        }
        ck(cudaPeekAtLastError());
        return;
    }
    const int splits = std::max(1, qsa_split_count());
    if (int64_t(tokens) * heads * splits * (dim + 2) <= kQsaSplitPart) {
        float * part = qsa_split_scratch(stream);
        const int per = (selected.width + splits - 1) / splits;
        const size_t smem8 = size_t(32) * 256 * sizeof(__nv_bfloat16) + size_t(8) * per * sizeof(float) + size_t(per) * (sizeof(int) + 1);
        if (g_qsa_split_grouped && g % 8 == 0 && smem8 <= (size_t(48) << 10)) {
            attention_split_grouped_8h_k<256, KKind, VKind><<<dim3(heads / 8, tokens, splits), 256, smem8, stream>>>(
                query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells, heads, kv_heads, splits);
            attention_merge<<<dim3(heads, tokens), 128, 0, stream>>>(part, output, heads, dim, splits);
            ck(cudaPeekAtLastError());
            return;
        }
        constexpr int HG = 4;
        const size_t smem = size_t(kGrpRows) * 256 * sizeof(__nv_bfloat16) + size_t(HG) * (per + 128) * sizeof(float) + size_t(per) * (sizeof(int) + 1);
        if (g_qsa_split_grouped && g % HG == 0 && smem <= (size_t(64) << 10)) {
            static tqllm_dev::PerDevice opt_in;
            opt_in.once([&] {
                ck(cudaFuncSetAttribute(attention_split_grouped_k<HG, 256, QsaKvKind::Q8, QsaKvKind::Q8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 << 10));
                ck(cudaFuncSetAttribute(attention_split_grouped_k<HG, 256, QsaKvKind::Q8, QsaKvKind::Q4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 << 10));
            });
            attention_split_grouped_k<HG, 256, KKind, VKind><<<dim3(heads / HG, tokens, splits), 128 * HG, smem, stream>>>(
                query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells, heads, kv_heads, splits);
            attention_merge<<<dim3(heads, tokens), 128, 0, stream>>>(part, output, heads, dim, splits);
            ck(cudaPeekAtLastError());
            return;
        }
        attention_split_quant_k<KKind, VKind><<<dim3(heads, tokens, splits), 128, size_t(per) * (sizeof(float) + sizeof(int)), stream>>>(
            query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells, heads, kv_heads, dim, splits);
        attention_merge<<<dim3(heads, tokens), 128, 0, stream>>>(part, output, heads, dim, splits);
        ck(cudaPeekAtLastError());
        return;
    }
    throw std::invalid_argument("QSA quantized attention: tokens exceed split scratch capacity");
}
}  // namespace

void qsa_quantize_kv(const __nv_bfloat16 * k_bf16, const __nv_bfloat16 * v_bf16, void * k_dst, void * v_dst,
                     int kv_heads, int dim, int n, int pos0, QsaKvKind k_kind, QsaKvKind v_kind,
                     cudaStream_t stream, const int * d_pos,
                     __nv_bfloat16 * dense_k, __nv_bfloat16 * dense_v, int dense_cap) {
    if (n <= 0) return;
    if (dim != 256 || !k_bf16 || !v_bf16 || !k_dst || !v_dst || kv_heads <= 0)
        throw std::invalid_argument("QSA quantize KV: invalid dimensions or pointer");
    const int rows = kv_heads * n;
    if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q8) {
        qsa_quantize_kv_k<QsaKvKind::Q8, QsaKvKind::Q8><<<rows, 256, 0, stream>>>(k_bf16, v_bf16, k_dst, v_dst, kv_heads, n, pos0, d_pos, dense_k, dense_v, dense_cap);
    } else if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q4) {
        qsa_quantize_kv_k<QsaKvKind::Q8, QsaKvKind::Q4><<<rows, 256, 0, stream>>>(k_bf16, v_bf16, k_dst, v_dst, kv_heads, n, pos0, d_pos, dense_k, dense_v, dense_cap);
    } else {
        throw std::invalid_argument("QSA quantize KV: unsupported format pair");
    }
    ck(cudaPeekAtLastError());
}

void qsa_quantize_kv_multi(const __nv_bfloat16 * k_bf16, const __nv_bfloat16 * v_bf16, const QsaQuantKvMulti & seqs,
                           int kv_heads, int dim, QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream) {
    if (seqs.count <= 0) return;
    if (dim != 256 || !k_bf16 || !v_bf16 || kv_heads <= 0 || seqs.count > QsaQuantKvMulti::kMax)
        throw std::invalid_argument("QSA quantize KV multi: invalid dimensions or pointer");
    int total_n = 0;
    for (int i = 0; i < seqs.count; ++i) total_n += seqs.n[i];
    if (total_n <= 0) return;
    const int rows = kv_heads * total_n;
    if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q8) {
        qsa_quantize_kv_multi_k<QsaKvKind::Q8, QsaKvKind::Q8><<<rows, 256, 0, stream>>>(k_bf16, v_bf16, seqs, kv_heads);
    } else if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q4) {
        qsa_quantize_kv_multi_k<QsaKvKind::Q8, QsaKvKind::Q4><<<rows, 256, 0, stream>>>(k_bf16, v_bf16, seqs, kv_heads);
    } else {
        throw std::invalid_argument("QSA quantize KV multi: unsupported format pair");
    }
    ck(cudaPeekAtLastError());
}

void qsa_attention_selected_fmt(const float * query, const void * keys, const void * values,
                                const QsaDeviceSelection & selected, float * scores, float * inv, float * output,
                                int tokens, int first_cells, int heads, int kv_heads, int dim,
                                QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream, int block) {
    if (k_kind == QsaKvKind::Bf16 && v_kind == QsaKvKind::Bf16) {
        const auto * kb = reinterpret_cast<const __nv_bfloat16 *>(keys);
        const auto * vb = reinterpret_cast<const __nv_bfloat16 *>(values);
        if (std::max(tokens, block) >= 32) qsa_attention_grouped(query, kb, vb, selected, scores, inv, output, tokens, first_cells, heads, kv_heads, dim, stream);
        else qsa_attention_direct(query, kb, vb, selected, output, tokens, first_cells, heads, kv_heads, dim, stream, block);
        return;
    }
    if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q8) {
        qsa_attend_quant_impl<QsaKvKind::Q8, QsaKvKind::Q8>(query, keys, values, selected, output, tokens, first_cells, heads, kv_heads, dim, stream, block);
        return;
    }
    if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q4) {
        qsa_attend_quant_impl<QsaKvKind::Q8, QsaKvKind::Q4>(query, keys, values, selected, output, tokens, first_cells, heads, kv_heads, dim, stream, block);
        return;
    }
    throw std::invalid_argument("QSA selected attention: unsupported format pair");
}

bool qsa_attention_dense_tc_fmt(const float * query, const void * keys, const void * values, float * output,
                                int tokens, int first_cells, int heads, int kv_heads, int dim,
                                QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream) {
    if (k_kind == QsaKvKind::Bf16 && v_kind == QsaKvKind::Bf16) {
        return qsa_attention_dense_tc(query, reinterpret_cast<const __nv_bfloat16 *>(keys), reinterpret_cast<const __nv_bfloat16 *>(values),
                                      output, tokens, first_cells, heads, kv_heads, dim, stream);
    }
    const int g = kv_heads > 0 && heads % kv_heads == 0 ? heads / kv_heads : 0;
    if (dim != 256 || (g != 12 && g != 8) || tokens <= 0 || tokens > 65535 || first_cells <= 0) return false;
    const int width = first_cells + tokens - 1;
    const int tc = tqllm_dev::attn_volta() ? 2 : qsa_tc_mode();
    const bool fast = tc == 4 && !tqllm_dev::attn_volta() && tqllm_dev::smem_optin() >= qsatc::smem_fast_bytes();
    if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q8) {
        if (g == 12) {
            qsa_tc_attr_g<12>();
            if (fast) qsa_prefill_tc_fast_k<12, QsaKvKind::Q8, QsaKvKind::Q8><<<dim3(tokens, kv_heads), 256, qsatc::smem_fast_bytes(), stream>>>(query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads);
            else qsa_prefill_tc_k<8, 12, QsaKvKind::Q8, QsaKvKind::Q8><<<dim3(kv_heads, tokens), 256, qsatc::smem_bytes(), stream>>>(query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads);
        } else {
            qsa_tc_attr_g<8>();
            if (fast) qsa_prefill_tc_fast_k<8, QsaKvKind::Q8, QsaKvKind::Q8><<<dim3(tokens, kv_heads), 256, qsatc::smem_fast_bytes(), stream>>>(query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads);
            else qsa_prefill_tc_k<8, 8, QsaKvKind::Q8, QsaKvKind::Q8><<<dim3(kv_heads, tokens), 256, qsatc::smem_bytes(), stream>>>(query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads);
        }
    } else if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q4) {
        if (g == 12) {
            qsa_tc_attr_g<12>();
            if (fast) qsa_prefill_tc_fast_k<12, QsaKvKind::Q8, QsaKvKind::Q4><<<dim3(tokens, kv_heads), 256, qsatc::smem_fast_bytes(), stream>>>(query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads);
            else qsa_prefill_tc_k<8, 12, QsaKvKind::Q8, QsaKvKind::Q4><<<dim3(kv_heads, tokens), 256, qsatc::smem_bytes(), stream>>>(query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads);
        } else {
            qsa_tc_attr_g<8>();
            if (fast) qsa_prefill_tc_fast_k<8, QsaKvKind::Q8, QsaKvKind::Q4><<<dim3(tokens, kv_heads), 256, qsatc::smem_fast_bytes(), stream>>>(query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads);
            else qsa_prefill_tc_k<8, 8, QsaKvKind::Q8, QsaKvKind::Q4><<<dim3(kv_heads, tokens), 256, qsatc::smem_bytes(), stream>>>(query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads);
        }
    } else {
        return false;
    }
    ck(cudaPeekAtLastError());
    return true;
}

} // namespace tqllm_cuda
