// Native AMD ROCm/HIP wave32 QSA selected/dense attention and Q8/Q4 KV quantization (kv_qsa.cuh)
// for RDNA3 / RDNA4 (gfx11xx / gfx12xx):
//   - Decode / verify: direct, flash-decoding split + merge, and grouped-head split (8h & 4h) for BF16, Q8, and Q4.
//   - Prefill (selected & dense causal): native wave32 BF16 WMMA (v_wmma_f32_16x16x16_bf16 via hip_wmma.cuh)
//     for G in {8, 12}, D = 256 across BF16, Q8, and Q4, plus general scalar grouped fallback.
//   - KV quantizers: qsa_quantize_kv and qsa_quantize_kv_multi (Q8KV256 & Q4KV256 + optional BF16 dense mirror).
#include "kv_qsa.cuh"
#include "core/attn_volta.cuh"
#include "kv_format.hpp"
#include "kv_records.hpp"
#include "hip_device.cuh"
#include "hip_wmma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace tqllm_cuda {
namespace {

namespace wmma = tqllm_hip::wmma;
using tqllm_hip::block128_max;
using tqllm_hip::block128_sum;
using tqllm_hip::check_hip;
using tqllm_hip::check_launch;
using tqllm_hip::kWave32Mask;
using tqllm_hip::shfl_down;
using tqllm_hip::shfl_xor;

__device__ __forceinline__ float2 unpack2_bf16_u32(uint32_t w) {
    return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

template <QsaKvKind Kind>
__device__ __forceinline__ float load_kv_elem(const void * base, int64_t row_idx, int kv_heads, int kv_head,
                                              int d, int dim) {
    const int64_t hr = row_idx * kv_heads + kv_head;
    if constexpr (Kind == QsaKvKind::Bf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(base)[hr * dim + d]);
    } else if constexpr (Kind == QsaKvKind::Q8) {
        const auto & r = reinterpret_cast<const Q8KV256 *>(base)[hr];
        return float(r.q[d]) * __half2float(r.d[d >> 5]);
    } else {
        const auto & r = reinterpret_cast<const Q4KV256 *>(base)[hr];
        const uint8_t b = r.q[d >> 1];
        const int q = (d & 1) ? (b >> 4) : (b & 0x0f);
        return float(q - 8) * __half2float(r.d[d >> 5]);
    }
}

// Stage `rows_cnt` rows (DIM = 256) of BF16, Q8KV256, or Q4KV256 into `dst_smem` (stride `dst_stride` uint16_t).
// Keeps all global pointer arithmetic in addrspace(1) (zero flat_load).
template <QsaKvKind Kind, bool ZeroInvalid>
__device__ __forceinline__ void stage_kv256_to_lds(
    const void * __restrict__ src_base, uint16_t * __restrict__ dst_smem, int dst_stride,
    int rows_cnt, int kv_heads, int kv_head, const int * __restrict__ cell, int cell_base,
    int tid, int nthreads
) {
    constexpr int kDim = 256;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (Kind == QsaKvKind::Bf16) {
        const auto * src = static_cast<const __nv_bfloat16 *>(src_base);
        constexpr int kV16 = kDim / 8;  // 32 uint4 per row
        for (int i = tid; i < rows_cnt * kV16; i += nthreads) {
            const int r = i >> 5;
            const int c8 = (i & 31) << 3;
            const int pos = cell[cell_base + r];
            if constexpr (!ZeroInvalid) {
                if (pos < 0) continue;
            }
            uint4 v = zero4;
            if (pos >= 0) {
                const int64_t hr = int64_t(pos) * kv_heads + kv_head;
                v = *reinterpret_cast<const uint4 *>(src + hr * kDim + c8);
            }
            *reinterpret_cast<uint4 *>(dst_smem + r * dst_stride + c8) = v;
        }
    } else if constexpr (Kind == QsaKvKind::Q8) {
        const auto * src = static_cast<const Q8KV256 *>(src_base);
        constexpr int kH16 = kDim / 16;  // 16 chunks of 16 elements per row
        for (int i = tid; i < rows_cnt * kH16; i += nthreads) {
            const int r = i >> 4;
            const int h = i & 15;
            const int pos = cell[cell_base + r];
            if constexpr (!ZeroInvalid) {
                if (pos < 0) continue;
            }
            uint4 o0 = zero4, o1 = zero4;
            if (pos >= 0) {
                const Q8KV256 & rec = src[int64_t(pos) * kv_heads + kv_head];
                const float sc = __half2float(rec.d[h >> 1]);
                const uint4 qv = *reinterpret_cast<const uint4 *>(rec.q + (h << 4));
                const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
                uint32_t u[8];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = words[w];
                    const float f0 = float(static_cast<int8_t>(v & 0xFFu)) * sc;
                    const float f1 = float(static_cast<int8_t>((v >> 8) & 0xFFu)) * sc;
                    const float f2 = float(static_cast<int8_t>((v >> 16) & 0xFFu)) * sc;
                    const float f3 = float(static_cast<int8_t>((v >> 24) & 0xFFu)) * sc;
                    u[2 * w + 0] = wmma::pack2_f32_to_bf16(f0, f1);
                    u[2 * w + 1] = wmma::pack2_f32_to_bf16(f2, f3);
                }
                o0 = make_uint4(u[0], u[1], u[2], u[3]);
                o1 = make_uint4(u[4], u[5], u[6], u[7]);
            }
            uint4 * dst = reinterpret_cast<uint4 *>(dst_smem + r * dst_stride + (h << 4));
            dst[0] = o0;
            dst[1] = o1;
        }
    } else {
        const auto * src = static_cast<const Q4KV256 *>(src_base);
        constexpr int kNb = kDim / 32;  // 8 blocks of 32 elements per row
        for (int i = tid; i < rows_cnt * kNb; i += nthreads) {
            const int r = i >> 3;
            const int b = i & 7;
            const int pos = cell[cell_base + r];
            if constexpr (!ZeroInvalid) {
                if (pos < 0) continue;
            }
            uint4 o[4] = {zero4, zero4, zero4, zero4};
            if (pos >= 0) {
                const Q4KV256 & rec = src[int64_t(pos) * kv_heads + kv_head];
                const float sc = __half2float(rec.d[b]);
                const uint4 qv = *reinterpret_cast<const uint4 *>(rec.q + (b << 4));
                const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = words[w];
                    uint32_t p[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t byte = (v >> (8 * k)) & 0xFFu;
                        const float f0 = float(int(byte & 0x0Fu) - 8) * sc;
                        const float f1 = float(int(byte >> 4) - 8) * sc;
                        p[k] = wmma::pack2_f32_to_bf16(f0, f1);
                    }
                    o[w] = make_uint4(p[0], p[1], p[2], p[3]);
                }
            }
            uint4 * dst = reinterpret_cast<uint4 *>(dst_smem + r * dst_stride + (b << 5));
#pragma unroll
            for (int w = 0; w < 4; ++w) dst[w] = o[w];
        }
    }
}

// ---- Direct selected attention (general dim <= 256, width <= 8192; dynamic SMEM = width * 4 B <= 32 KiB) ----
__global__ void __launch_bounds__(128) attention_direct_k(
    const float * __restrict__ query, const __nv_bfloat16 * __restrict__ keys,
    const __nv_bfloat16 * __restrict__ values, const int32_t * __restrict__ positions,
    const uint8_t * __restrict__ valid, float * __restrict__ output,
    int width, int first_cells, int heads, int kv_heads, int dim
) {
    const int head = int(blockIdx.x), t = int(blockIdx.y);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int kv_head = head / (heads / kv_heads);
    const int cells = first_cells + t;
    const float * q = query + (int64_t(t) * heads + head) * dim;
    positions += int64_t(t) * width;
    valid += int64_t(t) * width;
    output += (int64_t(t) * heads + head) * dim;
    extern __shared__ float scores[];
    __shared__ float wbuf[4];
    const float inv_sqrt_d = rsqrtf(float(dim));

    for (int row = warp; row < width; row += 4) {
        const int pos = positions[row];
        const bool v = valid[row] != 0;
        const bool fetch = v && pos >= 0 && pos < cells;
        float dot = 0.0f;
        if (fetch) {
            const __nv_bfloat16 * kr = keys + (int64_t(pos) * kv_heads + kv_head) * dim;
            for (int d = lane; d < dim; d += 32) dot = fmaf(q[d], __bfloat162float(kr[d]), dot);
        }
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) dot += shfl_down(kWave32Mask, dot, delta);
        if (lane == 0) scores[row] = v ? (dot * inv_sqrt_d) : -INFINITY;
    }
    __syncthreads();

    float maximum = -INFINITY;
    for (int row = tid; row < width; row += 128) maximum = fmaxf(maximum, scores[row]);
    maximum = block128_max(maximum, wbuf, warp, lane);
    if (!isfinite(maximum)) {
        for (int d = tid; d < dim; d += 128) output[d] = 0.0f;
        return;
    }

    float sum = 0.0f;
    for (int row = tid; row < width; row += 128) {
        const float weight = valid[row] ? expf(scores[row] - maximum) : 0.0f;
        scores[row] = weight;
        sum += weight;
    }
    const float inv = 1.0f / block128_sum(sum, wbuf, warp, lane);

    for (int d = tid; d < dim; d += 128) {
        float value = 0.0f;
        for (int row = 0; row < width; ++row) {
            const int pos = positions[row];
            if (valid[row] && pos >= 0 && pos < cells) {
                value = fmaf(scores[row], __bfloat162float(values[(int64_t(pos) * kv_heads + kv_head) * dim + d]), value);
            }
        }
        output[d] = value * inv;
    }
}

// ---- Flash-decoding split + merge (BF16 / Q8 / Q4; dynamic SMEM = per * 4 B <= 32 KiB) ----
template <QsaKvKind KKind, QsaKvKind VKind>
__global__ void __launch_bounds__(128) attention_split_k(
    const float * __restrict__ query, const void * __restrict__ keys, const void * __restrict__ values,
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid, float * __restrict__ part,
    int width, int first_cells, int heads, int kv_heads, int dim, int splits
) {
    const int head = int(blockIdx.x), t = int(blockIdx.y), sp = int(blockIdx.z);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int kv_head = head / (heads / kv_heads);
    const int cells = first_cells + t;
    const int per = (width + splits - 1) / splits;
    const int r0 = sp * per;
    const int r1 = min(width, r0 + per);
    const int nr = max(0, r1 - r0);
    const float * q = query + (int64_t(t) * heads + head) * dim;
    positions += int64_t(t) * width;
    valid += int64_t(t) * width;
    float * out = part + ((int64_t(t) * heads + head) * splits + sp) * (dim + 2);
    extern __shared__ float scores[];
    __shared__ float wbuf[4];

    float qreg[8];
    const int nd = (dim + 31) >> 5;
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = (i < nd && lane + 32 * i < dim) ? q[lane + 32 * i] : 0.0f;
    const float inv_sqrt_d = rsqrtf(float(dim));

    for (int i = warp; i < nr; i += 4) {
        const int row = r0 + i;
        const int pos = positions[row];
        const bool v = valid[row] != 0;
        float dot = 0.0f;
        if (v && pos >= 0 && pos < cells) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane + 32 * k;
                if (k < nd && d < dim) dot = fmaf(qreg[k], load_kv_elem<KKind>(keys, pos, kv_heads, kv_head, d, dim), dot);
            }
        }
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) dot += shfl_down(kWave32Mask, dot, delta);
        if (lane == 0) scores[i] = v ? (dot * inv_sqrt_d) : -INFINITY;
    }
    __syncthreads();

    float maximum = -INFINITY;
    for (int i = tid; i < nr; i += 128) maximum = fmaxf(maximum, scores[i]);
    maximum = block128_max(maximum, wbuf, warp, lane);
    float sum = 0.0f;
    const bool finite = isfinite(maximum);
    if (finite) {
        for (int i = tid; i < nr; i += 128) {
            const float w = valid[r0 + i] ? expf(scores[i] - maximum) : 0.0f;
            scores[i] = w;
            sum += w;
        }
    }
    const float total_sum = block128_sum(sum, wbuf, warp, lane);
    if (tid == 0) {
        out[dim] = maximum;
        out[dim + 1] = total_sum;
    }
    for (int d = tid; d < dim; d += 128) {
        float value = 0.0f;
        if (finite) {
            for (int i = 0; i < nr; ++i) {
                const int row = r0 + i;
                const int pos = positions[row];
                if (valid[row] && pos >= 0 && pos < cells) {
                    value = fmaf(scores[i], load_kv_elem<VKind>(values, pos, kv_heads, kv_head, d, dim), value);
                }
            }
        }
        out[d] = value;
    }
}

// Grouped 8-head-per-KV-group split decode kernel (DIM = 256, 256 threads = 8 wave32s, 1 wave per query head).
// Stages each K/V row once per KV head in BF16 LDS and serves all 8 query heads concurrently.
constexpr int kRows8 = 32;
template <QsaKvKind KKind, QsaKvKind VKind>
__global__ void __launch_bounds__(256) attention_split_grouped_8h_k(
    const float * __restrict__ query, const void * __restrict__ keys, const void * __restrict__ values,
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid, float * __restrict__ part,
    int width, int first_cells, int heads, int kv_heads, int splits
) {
    constexpr int kDim = 256, kHg = 8;
    const int group = heads / kv_heads;
    const int hgs = group / kHg;
    const int kv_head = int(blockIdx.x) / hgs;
    const int t = int(blockIdx.y), sp = int(blockIdx.z), tid = int(threadIdx.x);
    const int hl = tid >> 5, lane = tid & 31;
    const int head = kv_head * group + (int(blockIdx.x) % hgs) * kHg + hl;
    const int cells = first_cells + t;
    const int per = (width + splits - 1) / splits;
    const int r0 = sp * per;
    const int r1 = min(width, r0 + per);
    const int nr = max(0, r1 - r0);
    positions += int64_t(t) * width;
    valid += int64_t(t) * width;

    extern __shared__ __align__(16) unsigned char grp_smem[];
    uint16_t * rows = reinterpret_cast<uint16_t *>(grp_smem);
    float * scores = reinterpret_cast<float *>(rows + kRows8 * kDim);
    int * cell = reinterpret_cast<int *>(scores + kHg * per);
    unsigned char * ok = reinterpret_cast<unsigned char *>(cell + per);
    float * sc = scores + hl * per;

    for (int i = tid; i < nr; i += 256) {
        const int row = r0 + i;
        const int pos = positions[row];
        const bool v = valid[row] != 0;
        cell[i] = (v && pos >= 0 && pos < cells) ? pos : -1;
        ok[i] = v ? 1u : 0u;
    }
    const float4 * q4 = reinterpret_cast<const float4 *>(query + (int64_t(t) * heads + head) * kDim);
    const float4 qa = q4[lane * 2 + 0], qb = q4[lane * 2 + 1];
    const float qr[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    __syncthreads();

    const float inv_sqrt_d = rsqrtf(float(kDim));
    for (int c0 = 0; c0 < nr; c0 += kRows8) {
        const int cn = min(kRows8, nr - c0);
        stage_kv256_to_lds<KKind, false>(keys, rows, kDim, cn, kv_heads, kv_head, cell, c0, tid, 256);
        __syncthreads();
        for (int r = 0; r < cn; ++r) {
            const int i = c0 + r;
            float dot = 0.0f;
            if (cell[i] >= 0) {
                const uint4 kv = reinterpret_cast<const uint4 *>(rows + r * kDim)[lane];
                const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 kf = unpack2_bf16_u32(kw[k]);
                    dot = fmaf(qr[2 * k + 0], kf.x, dot);
                    dot = fmaf(qr[2 * k + 1], kf.y, dot);
                }
            }
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) dot += shfl_xor(kWave32Mask, dot, delta);
            if (lane == 0) sc[i] = ok[i] ? (dot * inv_sqrt_d) : -INFINITY;
        }
        __syncthreads();
    }

    float maximum = -INFINITY;
    for (int i = lane; i < nr; i += 32) maximum = fmaxf(maximum, sc[i]);
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) maximum = fmaxf(maximum, shfl_xor(kWave32Mask, maximum, delta));
    const bool finite = isfinite(maximum);
    float sum = 0.0f;
    if (finite) {
        for (int i = lane; i < nr; i += 32) {
            const float w = ok[i] ? expf(sc[i] - maximum) : 0.0f;
            sc[i] = w;
            sum += w;
        }
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) sum += shfl_xor(kWave32Mask, sum, delta);
    float * out = part + ((int64_t(t) * heads + head) * splits + sp) * (kDim + 2);
    if (lane == 0) {
        out[kDim] = maximum;
        out[kDim + 1] = sum;
    }

    float acc[8] = {};
    for (int c0 = 0; c0 < nr; c0 += kRows8) {
        const int cn = min(kRows8, nr - c0);
        __syncthreads();
        stage_kv256_to_lds<VKind, false>(values, rows, kDim, cn, kv_heads, kv_head, cell, c0, tid, 256);
        __syncthreads();
        if (finite) {
            for (int r = 0; r < cn; ++r) {
                const int i = c0 + r;
                if (cell[i] >= 0) {
                    const float w = sc[i];
                    const uint4 vv = reinterpret_cast<const uint4 *>(rows + r * kDim)[lane];
                    const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 vf = unpack2_bf16_u32(vw[k]);
                        acc[2 * k + 0] = fmaf(w, vf.x, acc[2 * k + 0]);
                        acc[2 * k + 1] = fmaf(w, vf.y, acc[2 * k + 1]);
                    }
                }
            }
        }
    }
    // Each record is (kDim + 2) = 258 floats = 1032 bytes (8-byte aligned on odd slices; use float2, not float4).
    float2 * o2 = reinterpret_cast<float2 *>(out);
    o2[lane * 4 + 0] = make_float2(acc[0], acc[1]);
    o2[lane * 4 + 1] = make_float2(acc[2], acc[3]);
    o2[lane * 4 + 2] = make_float2(acc[4], acc[5]);
    o2[lane * 4 + 3] = make_float2(acc[6], acc[7]);
}

// Grouped 4-head-per-KV-group split decode kernel (DIM = 256, 512 threads = 4 heads x 128 threads; serves G = 12).
constexpr int kGrpRows = 64;
template <QsaKvKind KKind, QsaKvKind VKind>
__global__ void __launch_bounds__(512) attention_split_grouped_4h_k(
    const float * __restrict__ query, const void * __restrict__ keys, const void * __restrict__ values,
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid, float * __restrict__ part,
    int width, int first_cells, int heads, int kv_heads, int splits
) {
    constexpr int kDim = 256, kHg = 4, kNd = kDim / 32, kNv = kDim / 128;
    const int group = heads / kv_heads;
    const int hgs = group / kHg;
    const int kv_head = int(blockIdx.x) / hgs;
    const int t = int(blockIdx.y), sp = int(blockIdx.z), tid = int(threadIdx.x);
    const int hl = tid >> 7, ht = tid & 127, lane = tid & 31, hw = ht >> 5;
    const int head = kv_head * group + (int(blockIdx.x) % hgs) * kHg + hl;
    const int cells = first_cells + t;
    const int per = (width + splits - 1) / splits;
    const int r0 = sp * per;
    const int r1 = min(width, r0 + per);
    const int nr = max(0, r1 - r0);
    positions += int64_t(t) * width;
    valid += int64_t(t) * width;

    extern __shared__ __align__(16) unsigned char grp_smem[];
    uint16_t * rows = reinterpret_cast<uint16_t *>(grp_smem);
    float * scores = reinterpret_cast<float *>(rows + kGrpRows * kDim);
    int * cell = reinterpret_cast<int *>(scores + kHg * per);
    unsigned char * ok = reinterpret_cast<unsigned char *>(cell + per);
    __shared__ float wbuf[kHg][4];
    float * sc = scores + hl * per;

    for (int i = tid; i < nr; i += 512) {
        const int row = r0 + i;
        const int pos = positions[row];
        const bool v = valid[row] != 0;
        cell[i] = (v && pos >= 0 && pos < cells) ? pos : -1;
        ok[i] = v ? 1u : 0u;
    }
    float qreg[kNd];
    const float * q = query + (int64_t(t) * heads + head) * kDim;
#pragma unroll
    for (int i = 0; i < kNd; ++i) qreg[i] = q[lane + 32 * i];
    __syncthreads();

    const float inv_sqrt_d = rsqrtf(float(kDim));
    for (int c0 = 0; c0 < nr; c0 += kGrpRows) {
        const int cn = min(kGrpRows, nr - c0);
        stage_kv256_to_lds<KKind, false>(keys, rows, kDim, cn, kv_heads, kv_head, cell, c0, tid, 512);
        __syncthreads();
        for (int r = hw; r < cn; r += 4) {
            const int i = c0 + r;
            float dot = 0.0f;
            if (cell[i] >= 0) {
                const uint16_t * kr = rows + r * kDim;
#pragma unroll
                for (int k = 0; k < kNd; ++k) {
                    dot = fmaf(qreg[k], __bfloat162float(__builtin_bit_cast(__nv_bfloat16, kr[lane + 32 * k])), dot);
                }
            }
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) dot += shfl_down(kWave32Mask, dot, delta);
            if (lane == 0) sc[i] = ok[i] ? (dot * inv_sqrt_d) : -INFINITY;
        }
        __syncthreads();
    }

    float maximum = -INFINITY;
    for (int i = ht; i < nr; i += 128) maximum = fmaxf(maximum, sc[i]);
    maximum = block128_max(maximum, wbuf[hl], hw, lane);

    float sum = 0.0f;
    const bool finite = isfinite(maximum);
    if (finite) {
        for (int i = ht; i < nr; i += 128) {
            const float w = ok[i] ? expf(sc[i] - maximum) : 0.0f;
            sc[i] = w;
            sum += w;
        }
    }
    const float total_sum = block128_sum(sum, wbuf[hl], hw, lane);
    float * out = part + ((int64_t(t) * heads + head) * splits + sp) * (kDim + 2);
    if (ht == 0) {
        out[kDim] = maximum;
        out[kDim + 1] = total_sum;
    }

    float acc[kNv] = {};
    for (int c0 = 0; c0 < nr; c0 += kGrpRows) {
        const int cn = min(kGrpRows, nr - c0);
        __syncthreads();
        stage_kv256_to_lds<VKind, false>(values, rows, kDim, cn, kv_heads, kv_head, cell, c0, tid, 512);
        __syncthreads();
        if (finite) {
            for (int r = 0; r < cn; ++r) {
                const int i = c0 + r;
                if (cell[i] >= 0) {
                    const float w = sc[i];
#pragma unroll
                    for (int j = 0; j < kNv; ++j) {
                        const float vv = __bfloat162float(__builtin_bit_cast(__nv_bfloat16, rows[r * kDim + ht + 128 * j]));
                        acc[j] = fmaf(w, vv, acc[j]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kNv; ++j) out[ht + 128 * j] = acc[j];
}

__global__ void __launch_bounds__(128) attention_merge_k(
    const float * __restrict__ part, float * __restrict__ output, int heads, int dim, int splits
) {
    const int head = int(blockIdx.x), t = int(blockIdx.y);
    const float * p = part + (int64_t(t) * heads + head) * splits * (dim + 2);
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, p[s * (dim + 2) + dim]);
    float * o = output + (int64_t(t) * heads + head) * dim;
    if (!isfinite(m)) {
        for (int d = int(threadIdx.x); d < dim; d += int(blockDim.x)) o[d] = 0.0f;
        return;
    }
    float l = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ms = p[s * (dim + 2) + dim];
        if (isfinite(ms)) l += p[s * (dim + 2) + dim + 1] * expf(ms - m);
    }
    const float inv = 1.0f / l;
    for (int d = int(threadIdx.x); d < dim; d += int(blockDim.x)) {
        float v = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float ms = p[s * (dim + 2) + dim];
            if (isfinite(ms)) v = fmaf(p[s * (dim + 2) + d], expf(ms - m), v);
        }
        o[d] = v * inv;
    }
}

// ---- Native wave32 BF16 WMMA prefill / selected & dense causal attention (G in {8, 12}, DIM = 256) ----
// 256 threads (8 wave32s), TK = 32, 34.4 KiB static LDS (2 CTAs/CU on RDNA3/RDNA4), 0% bank conflicts on WMMA loads.
//   - QK^T: 8 waves = 4 K-splits (64 dims/wave) x 2 N-tiles (16 keys/wave) -> partial scores in sS[4][16][32].
//   - Softmax + V staging overlapped between barrier #2 and barrier #3 (only 3 barriers per 32-key tile).
//   - PV: 8 waves = 8 output-dim chunks (32 dims/wave = 2 x 16 WMMA tiles) using transposed load_bf16_frag_col<264>.
template <int G, QsaKvKind KKind, QsaKvKind VKind>
__global__ void __launch_bounds__(256) qsa_prefill_wmma_k(
    const float * __restrict__ query, const void * __restrict__ keys, const void * __restrict__ values,
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid, float * __restrict__ output,
    int width, int first_cells, int kv_heads
) {
    static_assert(G == 8 || G == 12, "qsa_prefill_wmma_k supports G in {8, 12}");
    constexpr int kD = 256, kTk = 32, kLd = kD + 8, kPLd = kTk + 8;
    alignas(16) __shared__ uint16_t sQ[16][kLd];
    alignas(16) __shared__ uint16_t sKV[kTk][kLd];
    alignas(16) __shared__ uint16_t sP[16][kPLd];
    alignas(16) __shared__ float sS[4][16][kTk];
    __shared__ float mrow[16];
    __shared__ float lrow[16];
    __shared__ float arow[16];
    __shared__ int cell[kTk];
    __shared__ int vflag[kTk];

    const int t = int(blockIdx.x);
    const int kv_head = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int heads = G * kv_heads;
    const int cells = first_cells + t;
    if (positions) {
        positions += int64_t(t) * width;
        valid += int64_t(t) * width;
    }
    const bool dense = (positions == nullptr);
    const int lim = dense ? min(width, cells) : width;
    const float scale = rsqrtf(float(kD));

    // Load scaled BF16 queries into sQ[16][kLd] (rows G..15 zeroed).
    for (int i = tid; i < 16 * (kD / 8); i += 256) {
        const int r = i >> 5;
        const int c8 = (i & 31) << 3;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (r < G) {
            const float * qp = query + (int64_t(t) * heads + kv_head * G + r) * kD + c8;
            const float4 f0 = *reinterpret_cast<const float4 *>(qp + 0);
            const float4 f1 = *reinterpret_cast<const float4 *>(qp + 4);
            qv = make_uint4(wmma::pack2_f32_to_bf16(f0.x * scale, f0.y * scale),
                            wmma::pack2_f32_to_bf16(f0.z * scale, f0.w * scale),
                            wmma::pack2_f32_to_bf16(f1.x * scale, f1.y * scale),
                            wmma::pack2_f32_to_bf16(f1.z * scale, f1.w * scale));
        }
        *reinterpret_cast<uint4 *>(&sQ[r][c8]) = qv;
    }
    for (int i = tid; i < 16 * kPLd; i += 256) sP[i / kPLd][i % kPLd] = 0u;
    if (tid < 16) {
        mrow[tid] = -INFINITY;
        lrow[tid] = 0.0f;
        arow[tid] = 0.0f;
    }

    wmma::F32Acc acc[2];
    acc[0] = wmma::zero_f32();
    acc[1] = wmma::zero_f32();

    const int k_split = int(warp >> 1);
    const int n_tile = int(warp & 1u);
    const int k0_base = k_split * 64;
    const int d_warp = int(warp) * 32;

    for (int base = 0; base < lim; base += kTk) {
        if (tid < kTk) {
            const int row = base + tid;
            if (dense) {
                vflag[tid] = (row < lim) ? 1 : 0;
                cell[tid] = (row < lim) ? row : -1;
            } else {
                const int pos = (row < width) ? positions[row] : -1;
                const int vf = (row < width && valid[row]) ? 1 : 0;
                vflag[tid] = vf;
                cell[tid] = (vf && pos >= 0 && pos < cells) ? pos : -1;
            }
        }
        __syncthreads();

        stage_kv256_to_lds<KKind, true>(keys, &sKV[0][0], kLd, kTk, kv_heads, kv_head, cell, 0, tid, 256);
        __syncthreads();

        // QK^T: s_acc[q_row = out_a_idx(lane, i)][k_pos = n_tile*16 + r_lane]
        wmma::F32Acc s_acc = wmma::zero_f32();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma::BF16Frag fq = wmma::load_bf16_frag_row(&sQ[r_lane][k0_base + ks * 16], lane);
            const wmma::BF16Frag fk = wmma::load_bf16_frag_row(&sKV[n_tile * 16 + r_lane][k0_base + ks * 16], lane);
            s_acc = wmma::mma_bf16(fq, fk, s_acc);
        }
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            sS[k_split][wmma::out_a_idx(lane, i)][n_tile * 16 + r_lane] = s_acc[i];
        }
        __syncthreads();

        // Online softmax (reads sS/cell/vflag, writes sP/mrow/lrow/arow) + V staging (reads cell, writes sKV).
        auto do_soft = [&](int r) {
            const float sum_s = (sS[0][r][lane] + sS[1][r][lane]) + (sS[2][r][lane] + sS[3][r][lane]);
            const float sv = !vflag[lane] ? -INFINITY : (cell[lane] >= 0 ? sum_s : 0.0f);
            float mx = sv;
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, shfl_xor(kWave32Mask, mx, o));
            const float m_old = mrow[r];
            const float m_new = fmaxf(m_old, mx);
            const float p = (m_new == -INFINITY) ? 0.0f : expf(sv - m_new);
            float psum = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) psum += shfl_xor(kWave32Mask, psum, o);
            sP[r][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
            if (lane == 0u) {
                const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                arow[r] = alpha;
                lrow[r] = lrow[r] * alpha + psum;
                mrow[r] = m_new;
            }
        };
        if (int(warp) < G) do_soft(int(warp));
        if constexpr (G > 8) {
            if (int(warp) + 8 < G) do_soft(int(warp) + 8);
        }
        stage_kv256_to_lds<VKind, true>(values, &sKV[0][0], kLd, kTk, kv_heads, kv_head, cell, 0, tid, 256);
        __syncthreads();

        // O = alpha * O + P * V (each wave owns 32 output dims = 2 x 16 tiles).
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const float al = arow[wmma::out_a_idx(lane, i)];
            acc[0][i] *= al;
            acc[1][i] *= al;
        }
#pragma unroll
        for (int kk = 0; kk < kTk; kk += 16) {
            const wmma::BF16Frag fp = wmma::load_bf16_frag_row(&sP[r_lane][kk], lane);
            const wmma::BF16Frag fv0 = wmma::load_bf16_frag_col<kLd>(&sKV[kk][d_warp + 0], lane);
            const wmma::BF16Frag fv1 = wmma::load_bf16_frag_col<kLd>(&sKV[kk][d_warp + 16], lane);
            acc[0] = wmma::mma_bf16(fp, fv0, acc[0]);
            acc[1] = wmma::mma_bf16(fp, fv1, acc[1]);
        }
        if (base + kTk < lim) __syncthreads();
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int q_row = wmma::out_a_idx(lane, i);
        if (q_row < G) {
            const float il = (lrow[q_row] > 0.0f) ? (1.0f / lrow[q_row]) : 0.0f;
            float * o_row = output + (int64_t(t) * heads + kv_head * G + q_row) * kD + d_warp;
            o_row[0 + r_lane] = acc[0][i] * il;
            o_row[16 + r_lane] = acc[1][i] * il;
        }
    }
}

// ---- Native wave32 BF16 WMMA dense prefill attention for volta_prefill (DIM = 256, arbitrary G >= 1) ----
// Packs 16 consecutive (query, head_in_group) rows per CTA for one KV head -> 100% WMMA M-tile utilization across
// any G (including G = 8, 12, 4, 16, 1) with 34.5 KiB static LDS and zero host sync (reads *dseq0 on device).
template <bool CAUSAL>
__global__ void __launch_bounds__(256) volta_prefill_bf16_wmma_k(
    const __nv_bfloat16 * __restrict__ q, const __nv_bfloat16 * __restrict__ kc, const __nv_bfloat16 * __restrict__ vc,
    __nv_bfloat16 * __restrict__ y, const int * __restrict__ dseq0, int nq, int heads, int kv_heads, float scale
) {
    constexpr int kD = 256, kTk = 32, kLd = kD + 8, kPLd = kTk + 8;
    alignas(16) __shared__ uint16_t sQ[16][kLd];
    alignas(16) __shared__ uint16_t sKV[kTk][kLd];
    alignas(16) __shared__ uint16_t sP[16][kPLd];
    alignas(16) __shared__ float sS[4][16][kTk];
    __shared__ float mrow[16];
    __shared__ float lrow[16];
    __shared__ float arow[16];
    __shared__ int lim[16];

    const int kv_head = int(blockIdx.y);
    const int g = heads / kv_heads;
    const int total_rows = nq * g;
    const int r0 = int(blockIdx.x) * 16;
    if (r0 >= total_rows) return;

    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);
    const int seq0 = *dseq0;
    const int last_rr = (r0 + 15 < total_rows) ? (r0 + 15) : (total_rows - 1);
    const int key_end = max(0, CAUSAL ? (seq0 + last_rr / g) : (seq0 + nq - 1));

    // Load scaled BF16 queries into sQ[16][kLd] (rows >= total_rows zeroed).
    for (int i = tid; i < 16 * (kD / 8); i += 256) {
        const int r = i >> 5;
        const int c8 = (i & 31) << 3;
        const int rr = r0 + r;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (rr < total_rows) {
            const int qi = rr / g;
            const int hi = rr - qi * g;
            const uint4 raw = *reinterpret_cast<const uint4 *>(q + (int64_t(qi) * heads + kv_head * g + hi) * kD + c8);
            const float2 f0 = unpack2_bf16_u32(raw.x);
            const float2 f1 = unpack2_bf16_u32(raw.y);
            const float2 f2 = unpack2_bf16_u32(raw.z);
            const float2 f3 = unpack2_bf16_u32(raw.w);
            qv = make_uint4(wmma::pack2_f32_to_bf16(f0.x * scale, f0.y * scale),
                            wmma::pack2_f32_to_bf16(f1.x * scale, f1.y * scale),
                            wmma::pack2_f32_to_bf16(f2.x * scale, f2.y * scale),
                            wmma::pack2_f32_to_bf16(f3.x * scale, f3.y * scale));
        }
        *reinterpret_cast<uint4 *>(&sQ[r][c8]) = qv;
    }
    for (int i = tid; i < 16 * kPLd; i += 256) sP[i / kPLd][i % kPLd] = 0u;
    if (tid < 16) {
        const int rr = r0 + tid;
        lim[tid] = (rr < total_rows) ? max(0, CAUSAL ? (seq0 + rr / g) : (seq0 + nq - 1)) : 0;
        mrow[tid] = -INFINITY;
        lrow[tid] = 0.0f;
        arow[tid] = 0.0f;
    }
    __syncthreads();

    wmma::F32Acc acc[2];
    acc[0] = wmma::zero_f32();
    acc[1] = wmma::zero_f32();

    const int k_split = int(warp >> 1);
    const int n_tile = int(warp & 1u);
    const int k0_base = k_split * 64;
    const int d_warp = int(warp) * 32;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int base = 0; base < key_end; base += kTk) {
        for (int i = tid; i < kTk * (kD / 8); i += 256) {
            const int r = i >> 5;
            const int c8 = (i & 31) << 3;
            const int pos = base + r;
            const uint4 v = (pos < key_end)
                                ? *reinterpret_cast<const uint4 *>(kc + (int64_t(pos) * kv_heads + kv_head) * kD + c8)
                                : zero4;
            *reinterpret_cast<uint4 *>(&sKV[r][c8]) = v;
        }
        __syncthreads();

        wmma::F32Acc s_acc = wmma::zero_f32();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma::BF16Frag fq = wmma::load_bf16_frag_row(&sQ[r_lane][k0_base + ks * 16], lane);
            const wmma::BF16Frag fk = wmma::load_bf16_frag_row(&sKV[n_tile * 16 + r_lane][k0_base + ks * 16], lane);
            s_acc = wmma::mma_bf16(fq, fk, s_acc);
        }
#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            sS[k_split][wmma::out_a_idx(lane, i)][n_tile * 16 + r_lane] = s_acc[i];
        }
        __syncthreads();

        auto do_soft = [&](int r) {
            const int kpos = base + int(lane);
            const float sum_s = (sS[0][r][lane] + sS[1][r][lane]) + (sS[2][r][lane] + sS[3][r][lane]);
            const float sv = (kpos < lim[r]) ? sum_s : -INFINITY;
            float mx = sv;
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, shfl_xor(kWave32Mask, mx, o));
            const float m_old = mrow[r];
            const float m_new = fmaxf(m_old, mx);
            const float p = (m_new == -INFINITY) ? 0.0f : expf(sv - m_new);
            float psum = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) psum += shfl_xor(kWave32Mask, psum, o);
            sP[r][lane] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
            if (lane == 0u) {
                const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                arow[r] = alpha;
                lrow[r] = lrow[r] * alpha + psum;
                mrow[r] = m_new;
            }
        };
        do_soft(int(warp));
        do_soft(int(warp) + 8);

        for (int i = tid; i < kTk * (kD / 8); i += 256) {
            const int r = i >> 5;
            const int c8 = (i & 31) << 3;
            const int pos = base + r;
            const uint4 v = (pos < key_end)
                                ? *reinterpret_cast<const uint4 *>(vc + (int64_t(pos) * kv_heads + kv_head) * kD + c8)
                                : zero4;
            *reinterpret_cast<uint4 *>(&sKV[r][c8]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < wmma::kAccRegs; ++i) {
            const float al = arow[wmma::out_a_idx(lane, i)];
            acc[0][i] *= al;
            acc[1][i] *= al;
        }
#pragma unroll
        for (int kk = 0; kk < kTk; kk += 16) {
            const wmma::BF16Frag fp = wmma::load_bf16_frag_row(&sP[r_lane][kk], lane);
            const wmma::BF16Frag fv0 = wmma::load_bf16_frag_col<kLd>(&sKV[kk][d_warp + 0], lane);
            const wmma::BF16Frag fv1 = wmma::load_bf16_frag_col<kLd>(&sKV[kk][d_warp + 16], lane);
            acc[0] = wmma::mma_bf16(fp, fv0, acc[0]);
            acc[1] = wmma::mma_bf16(fp, fv1, acc[1]);
        }
        if (base + kTk < key_end) __syncthreads();
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < wmma::kAccRegs; ++i) {
        const int q_row = wmma::out_a_idx(lane, i);
        const int rr = r0 + q_row;
        if (rr < total_rows) {
            const float il = (lrow[q_row] > 0.0f) ? (1.0f / lrow[q_row]) : 0.0f;
            const int qi = rr / g;
            const int hi = rr - qi * g;
            __nv_bfloat16 * o_row = y + (int64_t(qi) * heads + kv_head * g + hi) * kD + d_warp;
            o_row[0 + r_lane] = __float2bfloat16_rn(acc[0][i] * il);
            o_row[16 + r_lane] = __float2bfloat16_rn(acc[1][i] * il);
        }
    }
}

// ---- Scalar grouped selected attention fallback (general G <= 16, dim <= 256, or qsa_set_tc(0)) ----
constexpr int kQsaMaxGroup = 16;

__global__ void __launch_bounds__(256) grouped_scores_k(
    const float * __restrict__ query, const __nv_bfloat16 * __restrict__ keys,
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid,
    float * __restrict__ scores, int width, int first_cells, int heads, int kv_heads, int dim
) {
    const int kv_head = int(blockIdx.x), t = int(blockIdx.y);
    const int group = heads / kv_heads;
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int warps = int(blockDim.x) >> 5;
    const int cells = first_cells + t;
    __shared__ float q[kQsaMaxGroup * 256];
    for (int i = int(threadIdx.x); i < group * dim; i += int(blockDim.x)) {
        q[i] = query[(int64_t(t) * heads + kv_head * group) * dim + i];
    }
    __syncthreads();
    positions += int64_t(t) * width;
    valid += int64_t(t) * width;
    const float inv_sqrt_d = rsqrtf(float(dim));
    for (int row = int(blockIdx.z) * warps + warp; row < width; row += int(gridDim.z) * warps) {
        const int pos = positions[row];
        const bool ok = valid[row] != 0;
        const bool fetch = ok && pos >= 0 && pos < cells;
        float dot[kQsaMaxGroup];
#pragma unroll
        for (int g = 0; g < kQsaMaxGroup; ++g) dot[g] = 0.0f;
        if (fetch) {
            const __nv_bfloat16 * kr = keys + (int64_t(pos) * kv_heads + kv_head) * dim;
            for (int d = lane; d < dim; d += 32) {
                const float k = __bfloat162float(kr[d]);
#pragma unroll
                for (int g = 0; g < kQsaMaxGroup; ++g) {
                    if (g < group) dot[g] = fmaf(q[g * dim + d], k, dot[g]);
                }
            }
        }
        for (int g = 0; g < group; ++g) {
            float v = dot[g];
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) v += shfl_down(kWave32Mask, v, delta);
            if (lane == 0) {
                scores[(int64_t(t) * heads + kv_head * group + g) * width + row] = ok ? (v * inv_sqrt_d) : -INFINITY;
            }
        }
    }
}

__global__ void __launch_bounds__(128) grouped_softmax_k(
    float * __restrict__ scores, const uint8_t * __restrict__ valid, float * __restrict__ inv,
    int width, int heads
) {
    const int head = int(blockIdx.x), t = int(blockIdx.y);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    float * s = scores + (int64_t(t) * heads + head) * width;
    valid += int64_t(t) * width;
    __shared__ float wbuf[4];
    float maximum = -INFINITY;
    for (int row = tid; row < width; row += 128) maximum = fmaxf(maximum, s[row]);
    maximum = block128_max(maximum, wbuf, warp, lane);
    const bool any = isfinite(maximum);
    float sum = 0.0f;
    for (int row = tid; row < width; row += 128) {
        const float weight = (any && valid[row]) ? expf(s[row] - maximum) : 0.0f;
        s[row] = weight;
        sum += weight;
    }
    const float total_sum = block128_sum(sum, wbuf, warp, lane);
    if (tid == 0) inv[int64_t(t) * heads + head] = any ? (1.0f / total_sum) : 0.0f;
}

__global__ void __launch_bounds__(256) grouped_values_k(
    const float * __restrict__ weights, const float * __restrict__ inv,
    const __nv_bfloat16 * __restrict__ values, const int32_t * __restrict__ positions,
    const uint8_t * __restrict__ valid, float * __restrict__ output,
    int width, int first_cells, int heads, int kv_heads, int dim
) {
    const int kv_head = int(blockIdx.x), t = int(blockIdx.y);
    const int group = heads / kv_heads;
    const int cells = first_cells + t;
    positions += int64_t(t) * width;
    valid += int64_t(t) * width;
    const float * w = weights + (int64_t(t) * heads + kv_head * group) * width;
    constexpr int kTile = 128;
    __shared__ float tw[kQsaMaxGroup][kTile];
    __shared__ int tcell[kTile];
    const int d = int(threadIdx.x);
    float acc[kQsaMaxGroup];
#pragma unroll
    for (int g = 0; g < kQsaMaxGroup; ++g) acc[g] = 0.0f;
    for (int base = 0; base < width; base += kTile) {
        const int rows = min(kTile, width - base);
        __syncthreads();
        for (int i = int(threadIdx.x); i < rows; i += int(blockDim.x)) {
            const int pos = positions[base + i];
            tcell[i] = (valid[base + i] && pos >= 0 && pos < cells) ? pos : -1;
        }
        for (int i = int(threadIdx.x); i < group * rows; i += int(blockDim.x)) {
            tw[i / rows][i % rows] = w[int64_t(i / rows) * width + base + (i % rows)];
        }
        __syncthreads();
        if (d < dim) {
            for (int r = 0; r < rows; ++r) {
                const int pos = tcell[r];
                if (pos < 0) continue;
                const float v = __bfloat162float(values[(int64_t(pos) * kv_heads + kv_head) * dim + d]);
#pragma unroll
                for (int g = 0; g < kQsaMaxGroup; ++g) {
                    if (g < group) acc[g] = fmaf(tw[g][r], v, acc[g]);
                }
            }
        }
    }
    if (d < dim) {
#pragma unroll
        for (int g = 0; g < kQsaMaxGroup; ++g) {
            if (g >= group) break;
            const int head = kv_head * group + g;
            const float iv = inv[int64_t(t) * heads + head];
            output[(int64_t(t) * heads + head) * dim + d] = (iv == 0.0f) ? 0.0f : (acc[g] * iv);
        }
    }
}

// ---- Q8 / Q4 KV quantizers ----
template <QsaKvKind Kind>
__device__ __forceinline__ void quantize_kv_side(
    const __nv_bfloat16 * __restrict__ src, void * __restrict__ dst,
    __nv_bfloat16 * __restrict__ d_dense, int dense_cap,
    int row, int pos, int64_t dst_hr, int b, int lane
) {
    static_assert(Kind == QsaKvKind::Q8 || Kind == QsaKvKind::Q4, "QSA KV quantizer supports Q8 and Q4");
    const int d = (b << 5) + lane;
    const __nv_bfloat16 raw_b = src[int64_t(row) * 256 + d];
    if (d_dense && pos < dense_cap) d_dense[dst_hr * 256 + d] = raw_b;
    const float val = __bfloat162float(raw_b);
    float amax = fabsf(val);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, shfl_xor(kWave32Mask, amax, o));
    if constexpr (Kind == QsaKvKind::Q8) {
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const int q = max(-127, min(127, __float2int_rn(val / scale)));
        auto & out = static_cast<Q8KV256 *>(dst)[dst_hr];
        out.q[d] = int8_t(q);
        if (lane == 0) out.d[b] = __float2half_rn(scale);
    } else {
        const float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        const int q = max(1, min(15, __float2int_rn(val / scale) + 8));
        const int partner = shfl_xor(kWave32Mask, q, 1);
        auto & out = static_cast<Q4KV256 *>(dst)[dst_hr];
        if ((lane & 1) == 0) out.q[(b << 4) + (lane >> 1)] = uint8_t(q | (partner << 4));
        if (lane == 0) out.d[b] = __float2half_rn(scale);
    }
}

template <QsaKvKind VKind>
__global__ void __launch_bounds__(256) qsa_quantize_kv_k(
    const __nv_bfloat16 * __restrict__ k_src, const __nv_bfloat16 * __restrict__ v_src,
    void * __restrict__ k_dst, void * __restrict__ v_dst, int kv_heads, int pos0,
    const int * __restrict__ d_pos, __nv_bfloat16 * __restrict__ dense_k,
    __nv_bfloat16 * __restrict__ dense_v, int dense_cap
) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x), b = tid >> 5, lane = tid & 31;
    const int token = row / kv_heads, kv_head = row % kv_heads;
    const int pos = (d_pos ? *d_pos : pos0) + token;
    const int64_t dst_hr = int64_t(pos) * kv_heads + kv_head;
    quantize_kv_side<QsaKvKind::Q8>(k_src, k_dst, dense_k, dense_cap, row, pos, dst_hr, b, lane);
    quantize_kv_side<VKind>(v_src, v_dst, dense_v, dense_cap, row, pos, dst_hr, b, lane);
}

template <QsaKvKind VKind>
__global__ void __launch_bounds__(256) qsa_quantize_kv_multi_k(
    const __nv_bfloat16 * __restrict__ k_src, const __nv_bfloat16 * __restrict__ v_src,
    const QsaQuantKvMulti seqs, int kv_heads
) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x), b = tid >> 5, lane = tid & 31;
    const int token = row / kv_heads, kv_head = row % kv_heads;
    int sq = 0;
    while (sq + 1 < seqs.count && token >= seqs.off[sq + 1]) ++sq;
    const int local_t = token - seqs.off[sq];
    int pos_base = seqs.pos[sq];
    if (seqs.d_pos) pos_base = seqs.d_pos[sq];
    const int pos = pos_base + local_t;
    const int64_t dst_hr = int64_t(pos) * kv_heads + kv_head;
    quantize_kv_side<QsaKvKind::Q8>(k_src, seqs.k_dst[sq], seqs.dense_k[sq], seqs.dense_cap[sq], row, pos, dst_hr, b, lane);
    quantize_kv_side<VKind>(v_src, seqs.v_dst[sq], seqs.dense_v[sq], seqs.dense_cap[sq], row, pos, dst_hr, b, lane);
}

// ---- Host state, per-(device, stream) RAII split scratch, & launchers ----
int g_qsa_split = -1;
bool g_qsa_split_grouped = true;
int g_qsa_tc = 4;
constexpr int64_t kQsaSplitPart = int64_t(16) * 32 * 16 * (256 + 2);

int qsa_split_count() { return g_qsa_split >= 0 ? g_qsa_split : 16; }

struct SplitScratchPool {
    static constexpr size_t kMaxBoundPerDevice = 8;
    struct Key {
        int dev;
        cudaStream_t stream;
        std::thread::id owner;  // only for the per-thread default stream, which differs per host thread
        bool operator<(const Key & o) const noexcept {
            return std::tie(dev, stream, owner) < std::tie(o.dev, o.stream, o.owner);
        }
    };
    struct Entry {
        float * ptr = nullptr;
        uint64_t last_use = 0;
        bool captured = false;  // a graph holds this address: never evict
    };
    std::mutex mu;
    std::map<Key, Entry> bound;
    uint64_t tick = 0;
    std::map<int, std::vector<float *>> reserved;

    static Key key_of(int dev, cudaStream_t stream) {
        stream = tqllm_hip_shim::normalize_stream(stream);
        return {dev, stream, stream == hipStreamPerThread ? std::this_thread::get_id() : std::thread::id{}};
    }

    void evict_locked(int dev) {
        for (;;) {
            size_t count = 0;
            auto victim = bound.end();
            for (auto it = bound.begin(); it != bound.end(); ++it) {
                if (it->first.dev != dev) continue;
                ++count;
                if (!it->second.captured &&
                    (victim == bound.end() || it->second.last_use < victim->second.last_use)) {
                    victim = it;
                }
            }
            if (count < kMaxBoundPerDevice || victim == bound.end()) return;
            float * p = victim->second.ptr;
            bound.erase(victim);
            tqllm_hip_shim::ScopedRelaxedCapture relaxed;
            (void) cudaDeviceSynchronize();  // victim stream may already be destroyed; never dereference its handle
            (void) cudaFree(p);
        }
    }

    template <class Fn>
    void with_scratch(cudaStream_t stream, Fn && fn) {
        int dev = 0;
        check_hip(cudaGetDevice(&dev), "qsa_split_scratch(getDevice)");
        std::lock_guard<std::mutex> lk(mu);
        const Key key = key_of(dev, stream);
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool capturing =
            cudaStreamIsCapturing(key.stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
        if (auto it = bound.find(key); it != bound.end()) {
            it->second.last_use = ++tick;
            if (capturing) it->second.captured = true;
            fn(it->second.ptr);
            return;
        }
        float * p = nullptr;
        auto rit = reserved.find(dev);
        if (rit != reserved.end() && !rit->second.empty()) {
            p = rit->second.back();
            rit->second.pop_back();
        }
        if (!capturing) evict_locked(dev);
        if (!p) {
            if (capturing) throw std::runtime_error("QSA split: scratch must be allocated outside capture");
            tqllm_hip_shim::ScopedRelaxedCapture relaxed;
            check_hip(cudaMalloc(&p, size_t(kQsaSplitPart) * sizeof(float)), "qsa_split_scratch(malloc)");
        }
        bound.emplace(key, Entry{p, ++tick, capturing});
        fn(p);
    }

    void reserve() {
        int dev = 0;
        check_hip(cudaGetDevice(&dev), "qsa_reserve_split_scratch(getDevice)");
        std::lock_guard<std::mutex> lk(mu);
        auto rit = reserved.find(dev);
        if (rit != reserved.end() && !rit->second.empty()) return;
        tqllm_hip_shim::ScopedRelaxedCapture relaxed;
        float * p = nullptr;
        check_hip(cudaMalloc(&p, size_t(kQsaSplitPart) * sizeof(float)), "qsa_reserve_split_scratch(malloc)");
        reserved[dev].push_back(p);
    }
};

SplitScratchPool & split_scratch_pool() {
    // Intentionally leaked: freeing HIP allocations in a static destructor can run after the runtime is gone.
    static SplitScratchPool * pool = new SplitScratchPool;
    return *pool;
}

template <class Fn>
void dispatch_quant_pair(QsaKvKind k_kind, QsaKvKind v_kind, const char * where, Fn && fn) {
    if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q8) {
        fn.template operator()<QsaKvKind::Q8, QsaKvKind::Q8>();
    } else if (k_kind == QsaKvKind::Q8 && v_kind == QsaKvKind::Q4) {
        fn.template operator()<QsaKvKind::Q8, QsaKvKind::Q4>();
    } else {
        throw std::invalid_argument(std::string(where) + ": unsupported format pair");
    }
}

template <QsaKvKind KKind, QsaKvKind VKind>
void launch_prefill_wmma(int g, const float * query, const void * keys, const void * values,
                         const int32_t * positions, const uint8_t * valid, float * output,
                         int width, int first_cells, int kv_heads, int tokens, cudaStream_t stream) {
    if (g == 12) {
        qsa_prefill_wmma_k<12, KKind, VKind><<<dim3(unsigned(tokens), unsigned(kv_heads)), 256, 0, stream>>>(
            query, keys, values, positions, valid, output, width, first_cells, kv_heads);
    } else {
        qsa_prefill_wmma_k<8, KKind, VKind><<<dim3(unsigned(tokens), unsigned(kv_heads)), 256, 0, stream>>>(
            query, keys, values, positions, valid, output, width, first_cells, kv_heads);
    }
    check_launch("qsa_prefill_wmma");
}

template <QsaKvKind KKind, QsaKvKind VKind>
void launch_split_decode(const float * query, const void * keys, const void * values,
                         const QsaDeviceSelection & selected, float * output, int tokens, int first_cells,
                         int heads, int kv_heads, int dim, int splits, cudaStream_t stream) {
    split_scratch_pool().with_scratch(stream, [&](float * part) {
        const int per = (selected.width + splits - 1) / splits;
        const int g = heads / kv_heads;
        const size_t smem8 = size_t(kRows8) * 256 * sizeof(uint16_t) + size_t(8) * size_t(per) * sizeof(float) +
                             size_t(per) * (sizeof(int) + 1);
        const size_t smem4 = size_t(kGrpRows) * 256 * sizeof(uint16_t) + size_t(4) * size_t(per) * sizeof(float) +
                             size_t(per) * (sizeof(int) + 1);
        const size_t smem_s = size_t(per) * sizeof(float);
        const char * tag = nullptr;
        if (g_qsa_split_grouped && dim == 256 && (g % 8) == 0 && smem8 <= (size_t(48) << 10)) {
            attention_split_grouped_8h_k<KKind, VKind><<<dim3(unsigned(heads / 8), unsigned(tokens), unsigned(splits)),
                                                         256, smem8, stream>>>(
                query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells,
                heads, kv_heads, splits);
            tag = "qsa_split_grouped_8h";
        } else if (g_qsa_split_grouped && dim == 256 && (g % 4) == 0 && smem4 <= (size_t(60) << 10)) {
            attention_split_grouped_4h_k<KKind, VKind><<<dim3(unsigned(heads / 4), unsigned(tokens), unsigned(splits)),
                                                         512, smem4, stream>>>(
                query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells,
                heads, kv_heads, splits);
            tag = "qsa_split_grouped_4h";
        } else if (smem_s <= (size_t(60) << 10)) {
            attention_split_k<KKind, VKind><<<dim3(unsigned(heads), unsigned(tokens), unsigned(splits)),
                                              128, smem_s, stream>>>(
                query, keys, values, selected.positions, selected.valid, part, selected.width, first_cells,
                heads, kv_heads, dim, splits);
            tag = "qsa_split";
        } else {
            throw std::invalid_argument("QSA split attention: per-split width exceeds LDS limit");
        }
        check_launch(tag);
        attention_merge_k<<<dim3(unsigned(heads), unsigned(tokens)), 128, 0, stream>>>(
            part, output, heads, dim, splits);
        check_launch("qsa_split_merge");
    });
}

template <QsaKvKind KKind, QsaKvKind VKind>
void qsa_attend_quant_impl(const float * query, const void * keys, const void * values,
                           const QsaDeviceSelection & selected, float * output, int tokens, int first_cells,
                           int heads, int kv_heads, int dim, cudaStream_t stream, int block) {
    if (dim != 256 || !query || !keys || !values || !selected.positions || !selected.valid || !output ||
        tokens <= 0 || tokens > 65535 || selected.width <= 0 || selected.width > 8192 ||
        heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0) {
        throw std::invalid_argument("QSA quantized selected attention: invalid dimensions or pointer");
    }
    const int g = heads / kv_heads;
    if (std::max(tokens, block) >= 32 && (g == 12 || g == 8)) {
        launch_prefill_wmma<KKind, VKind>(g, query, keys, values, selected.positions, selected.valid, output,
                                          selected.width, first_cells, kv_heads, tokens, stream);
        return;
    }
    const int splits = std::max(1, qsa_split_count());
    const int64_t per_tok = int64_t(heads) * splits * (dim + 2);
    const int max_tok = int(kQsaSplitPart / per_tok);
    if (max_tok <= 0) {
        throw std::invalid_argument("QSA quantized attention: heads * splits exceed split scratch capacity");
    }
    for (int t0 = 0; t0 < tokens; t0 += max_tok) {
        const int nt = std::min(max_tok, tokens - t0);
        const QsaDeviceSelection sub{
            selected.positions + int64_t(t0) * selected.width,
            selected.valid + int64_t(t0) * selected.width,
            selected.width,
        };
        launch_split_decode<KKind, VKind>(
            query + int64_t(t0) * heads * dim, keys, values, sub,
            output + int64_t(t0) * heads * dim, nt, first_cells + t0,
            heads, kv_heads, dim, splits, stream);
    }
}

}  // namespace

void qsa_set_split(int splits) { g_qsa_split = splits; }
void qsa_set_split_grouped(bool on) { g_qsa_split_grouped = on; }
void qsa_set_tc(int on) { g_qsa_tc = on; }
void qsa_reserve_split_scratch() { split_scratch_pool().reserve(); }

bool qsa_tc_ok(int heads, int kv_heads, int dim) {
    const int g = (kv_heads > 0 && (heads % kv_heads) == 0) ? (heads / kv_heads) : 0;
    return g_qsa_tc != 0 && (g == 12 || g == 8) && dim == 256;
}

void qsa_attention_direct(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                          const QsaDeviceSelection & selected, float * output, int tokens, int first_cells,
                          int heads, int kv_heads, int dim, cudaStream_t stream, int block) {
    if (!query || !keys || !values || !selected.positions || !selected.valid || !output ||
        tokens <= 0 || tokens > 65535 || selected.width <= 0 || selected.width > 8192 ||
        heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0 || dim <= 0 || dim > 256) {
        throw std::invalid_argument("QSA direct attention: invalid dimensions or pointer");
    }
    const int splits = qsa_split_count();
    if (splits > 1 && int64_t(std::max(tokens, block)) * heads * splits * (dim + 2) <= kQsaSplitPart) {
        launch_split_decode<QsaKvKind::Bf16, QsaKvKind::Bf16>(
            query, keys, values, selected, output, tokens, first_cells, heads, kv_heads, dim, splits, stream);
        return;
    }
    attention_direct_k<<<dim3(unsigned(heads), unsigned(tokens)), 128, size_t(selected.width) * sizeof(float), stream>>>(
        query, keys, values, selected.positions, selected.valid, output, selected.width, first_cells, heads, kv_heads, dim);
    check_launch("qsa_attention_direct");
}

bool qsa_attention_dense_tc(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                            float * output, int tokens, int first_cells, int heads, int kv_heads, int dim,
                            cudaStream_t stream) {
    if (!qsa_tc_ok(heads, kv_heads, dim) || tokens <= 0 || tokens > 65535 || first_cells <= 0) return false;
    if (!query || !keys || !values || !output) throw std::invalid_argument("QSA dense attention: null pointer");
    const int width = first_cells + tokens - 1;
    launch_prefill_wmma<QsaKvKind::Bf16, QsaKvKind::Bf16>(
        heads / kv_heads, query, keys, values, nullptr, nullptr, output, width, first_cells, kv_heads, tokens, stream);
    return true;
}

void qsa_attention_grouped(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                           const QsaDeviceSelection & selected, float * scores, float * inv, float * output,
                           int tokens, int first_cells, int heads, int kv_heads, int dim,
                           cudaStream_t stream, bool /*any_host*/) {
    const int g = (kv_heads > 0 && (heads % kv_heads) == 0) ? (heads / kv_heads) : 0;
    const bool tc_path = g_qsa_tc != 0 && (g == 12 || g == 8) && dim == 256;
    if (!query || !keys || !values || !selected.positions || !selected.valid || (!tc_path && (!scores || !inv)) ||
        !output || tokens <= 0 || tokens > 65535 || selected.width <= 0 || heads <= 0 || kv_heads <= 0 ||
        (heads % kv_heads) != 0 || g > kQsaMaxGroup || dim <= 0 || dim > 256) {
        throw std::invalid_argument("QSA grouped attention: invalid dimensions or pointer");
    }
    if (tc_path) {
        launch_prefill_wmma<QsaKvKind::Bf16, QsaKvKind::Bf16>(
            g, query, keys, values, selected.positions, selected.valid, output,
            selected.width, first_cells, kv_heads, tokens, stream);
        return;
    }
    const int row_blocks = std::max(1, std::min(32, (selected.width + 63) / 64));
    grouped_scores_k<<<dim3(unsigned(kv_heads), unsigned(tokens), unsigned(row_blocks)), 256, 0, stream>>>(
        query, keys, selected.positions, selected.valid, scores, selected.width, first_cells, heads, kv_heads, dim);
    check_launch("qsa_grouped_scores");
    grouped_softmax_k<<<dim3(unsigned(heads), unsigned(tokens)), 128, 0, stream>>>(
        scores, selected.valid, inv, selected.width, heads);
    check_launch("qsa_grouped_softmax");
    const unsigned v_threads = unsigned(((dim + 31) / 32) * 32);
    grouped_values_k<<<dim3(unsigned(kv_heads), unsigned(tokens)), v_threads, 0, stream>>>(
        scores, inv, values, selected.positions, selected.valid, output,
        selected.width, first_cells, heads, kv_heads, dim);
    check_launch("qsa_grouped_values");
}

void qsa_quantize_kv(const __nv_bfloat16 * k_bf16, const __nv_bfloat16 * v_bf16, void * k_dst, void * v_dst,
                     int kv_heads, int dim, int n, int pos0, QsaKvKind k_kind, QsaKvKind v_kind,
                     cudaStream_t stream, const int * d_pos,
                     __nv_bfloat16 * dense_k, __nv_bfloat16 * dense_v, int dense_cap) {
    if (n <= 0) return;
    if (dim != 256 || !k_bf16 || !v_bf16 || !k_dst || !v_dst || kv_heads <= 0) {
        throw std::invalid_argument("QSA quantize KV: invalid dimensions or pointer");
    }
    const int rows = kv_heads * n;
    dispatch_quant_pair(k_kind, v_kind, "QSA quantize KV", [&]<QsaKvKind, QsaKvKind VK>() {
        qsa_quantize_kv_k<VK><<<unsigned(rows), 256, 0, stream>>>(
            k_bf16, v_bf16, k_dst, v_dst, kv_heads, pos0, d_pos, dense_k, dense_v, dense_cap);
    });
    check_launch("qsa_quantize_kv");
}

void qsa_quantize_kv_multi(const __nv_bfloat16 * k_bf16, const __nv_bfloat16 * v_bf16, const QsaQuantKvMulti & seqs,
                           int kv_heads, int dim, QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream) {
    if (seqs.count <= 0) return;
    if (dim != 256 || !k_bf16 || !v_bf16 || kv_heads <= 0 || seqs.count > QsaQuantKvMulti::kMax) {
        throw std::invalid_argument("QSA quantize KV multi: invalid dimensions or pointer");
    }
    int total_n = 0;
    for (int i = 0; i < seqs.count; ++i) total_n += seqs.n[i];
    if (total_n <= 0) return;
    const int rows = kv_heads * total_n;
    dispatch_quant_pair(k_kind, v_kind, "QSA quantize KV multi", [&]<QsaKvKind, QsaKvKind VK>() {
        qsa_quantize_kv_multi_k<VK><<<unsigned(rows), 256, 0, stream>>>(k_bf16, v_bf16, seqs, kv_heads);
    });
    check_launch("qsa_quantize_kv_multi");
}

void qsa_attention_selected_fmt(const float * query, const void * keys, const void * values,
                                const QsaDeviceSelection & selected, float * scores, float * inv, float * output,
                                int tokens, int first_cells, int heads, int kv_heads, int dim,
                                QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream, int block) {
    if (k_kind == QsaKvKind::Bf16 && v_kind == QsaKvKind::Bf16) {
        const auto * kb = static_cast<const __nv_bfloat16 *>(keys);
        const auto * vb = static_cast<const __nv_bfloat16 *>(values);
        if (std::max(tokens, block) >= 32) {
            qsa_attention_grouped(query, kb, vb, selected, scores, inv, output, tokens, first_cells,
                                  heads, kv_heads, dim, stream);
        } else {
            qsa_attention_direct(query, kb, vb, selected, output, tokens, first_cells,
                                 heads, kv_heads, dim, stream, block);
        }
        return;
    }
    dispatch_quant_pair(k_kind, v_kind, "QSA selected attention", [&]<QsaKvKind KK, QsaKvKind VK>() {
        qsa_attend_quant_impl<KK, VK>(query, keys, values, selected, output,
                                      tokens, first_cells, heads, kv_heads, dim, stream, block);
    });
}

bool qsa_attention_dense_tc_fmt(const float * query, const void * keys, const void * values, float * output,
                                int tokens, int first_cells, int heads, int kv_heads, int dim,
                                QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream) {
    if (k_kind == QsaKvKind::Bf16 && v_kind == QsaKvKind::Bf16) {
        return qsa_attention_dense_tc(query, static_cast<const __nv_bfloat16 *>(keys),
                                      static_cast<const __nv_bfloat16 *>(values), output,
                                      tokens, first_cells, heads, kv_heads, dim, stream);
    }
    const int g = (kv_heads > 0 && (heads % kv_heads) == 0) ? (heads / kv_heads) : 0;
    if (dim != 256 || (g != 12 && g != 8) || tokens <= 0 || tokens > 65535 || first_cells <= 0) return false;
    if (!query || !keys || !values || !output) throw std::invalid_argument("QSA dense attention: null pointer");
    if (k_kind != QsaKvKind::Q8 || (v_kind != QsaKvKind::Q8 && v_kind != QsaKvKind::Q4)) return false;
    const int width = first_cells + tokens - 1;
    dispatch_quant_pair(k_kind, v_kind, "QSA dense attention", [&]<QsaKvKind KK, QsaKvKind VK>() {
        launch_prefill_wmma<KK, VK>(g, query, keys, values, nullptr, nullptr, output,
                                    width, first_cells, kv_heads, tokens, stream);
    });
    return true;
}

void volta_prefill(const __nv_bfloat16 * q, const void * kc, const void * vc, __nv_bfloat16 * y, const int * dseq0, int nq,
                   int heads, int kvheads, float scale, bool causal, VoltaKv kv, cudaStream_t s) {
    if (!q || !kc || !vc || !y || !dseq0 || heads <= 0 || kvheads <= 0 || (heads % kvheads) != 0 || nq <= 0 ||
        kv != VoltaKv::bf16) {
        throw std::invalid_argument("volta_prefill: invalid shape, pointer, or unsupported KV kind");
    }
    const int64_t total_rows = int64_t(nq) * int64_t(heads / kvheads);
    const int64_t tiles = (total_rows + 15) / 16;
    if (total_rows <= 0 || total_rows > int64_t(INT32_MAX) || tiles > int64_t(UINT32_MAX / 256u) || kvheads > 65535) {
        throw std::invalid_argument("volta_prefill: grid dimensions exceed HIP launch limits");
    }
    const auto * kcb = static_cast<const __nv_bfloat16 *>(kc);
    const auto * vcb = static_cast<const __nv_bfloat16 *>(vc);
    const dim3 grid(unsigned(tiles), unsigned(kvheads), 1u);
    if (causal) {
        volta_prefill_bf16_wmma_k<true><<<grid, 256, 0, s>>>(q, kcb, vcb, y, dseq0, nq, heads, kvheads, scale);
    } else {
        volta_prefill_bf16_wmma_k<false><<<grid, 256, 0, s>>>(q, kcb, vcb, y, dseq0, nq, heads, kvheads, scale);
    }
    check_launch("volta_prefill");
}

}  // namespace tqllm_cuda

// ---- HIP KV format registration (selected-position BF16, Q8/Q8, and Q8/Q4) ----
// Keeps BF16 step-attention (write_and_attend / qsa_ok / tree_ok) accurately advertised as false
// and refuses before mutating KV buffers until step-attention engines are ported.
namespace tqllm::formats {
namespace {

struct KvBf16Hip final : KvFormat {
    const char * name() const override { return "bf16"; }
    KvCodecs codecs() const override { return {{KvCodecId::Bf16, KvBasis::Raw}, {KvCodecId::Bf16, KvBasis::Raw}}; }
    KvFormatInfo info() const override {
        return {"bf16", codecs(), KvLossKind::Lossless, {true}, {{KvModelFamily::Qwen4, true, 0}}};
    }
    bool selected_ok() const override { return true; }
    void attend_selected(const KvSelected & a) const override {
        const auto * k = static_cast<const __nv_bfloat16 *>(a.keys);
        const auto * v = static_cast<const __nv_bfloat16 *>(a.values);
        const tqllm_cuda::QsaDeviceSelection sel{a.positions, a.valid, a.width};
        if ((a.scores && a.inv) || (a.kernel_tokens() >= 32 && tqllm_cuda::qsa_tc_ok(a.heads, a.kvheads, a.head_dim))) {
            tqllm_cuda::qsa_attention_grouped(a.query, k, v, sel, a.scores, a.inv, a.output, a.tokens, a.first_cells,
                                              a.heads, a.kvheads, a.head_dim, a.stream, a.any_host);
        } else {
            tqllm_cuda::qsa_attention_direct(a.query, k, v, sel, a.output, a.tokens, a.first_cells,
                                             a.heads, a.kvheads, a.head_dim, a.stream, a.kernel_tokens());
        }
    }
    KvProvenance provenance() const override { return {"BF16 K and V (reference format for QSA selected attention)"}; }
    bool compressed() const override { return false; }
    size_t key_bytes(int64_t c, int kvh, int hd) const override { return size_t(c) * kvh * hd * 2; }
    size_t value_bytes(int64_t c, int kvh, int hd) const override { return size_t(c) * kvh * hd * 2; }
    void write_and_attend(const KvStep &) const override {
        throw std::runtime_error("KV format bf16 step write_and_attend is not supported on the HIP backend yet");
    }
};

class KvQsaQuantHip final : public KvFormat {
    std::string name_, summary_;
    tqllm_cuda::QsaKvKind k_kind_, v_kind_;
public:
    KvQsaQuantHip(std::string n, std::string s, tqllm_cuda::QsaKvKind kk, tqllm_cuda::QsaKvKind vk)
        : name_(std::move(n)), summary_(std::move(s)), k_kind_(kk), v_kind_(vk) {}
    const char * name() const override { return name_.c_str(); }
    KvCodecs codecs() const override {  // as in src/formats/kv/kv_dense.cpp: an unknown codec is refused by Flash-Next
        auto side = [](tqllm_cuda::QsaKvKind k) -> KvSideCodec {
            switch (k) {
                case tqllm_cuda::QsaKvKind::Bf16: return {KvCodecId::Bf16, KvBasis::Raw};
                case tqllm_cuda::QsaKvKind::Q8: return {KvCodecId::RawQ8, KvBasis::Raw};
                case tqllm_cuda::QsaKvKind::Q4: return {KvCodecId::RawQ4, KvBasis::Raw};
            }
            return {};
        };
        return {side(k_kind_), side(v_kind_)};
    }
    KvFormatInfo info() const override {
        KvFormatInfo out{name_, codecs(), KvLossKind::Measured, {true}, {}};
        if (name_ == "qsa-q8") {
            out.quality = {{KvModelFamily::Qwen4, true, 1}};
        } else if (name_ == "qsa-q8q4") {
            out.quality = {{KvModelFamily::Qwen4, true, 2}};
        }
        return out;
    }
    KvProvenance provenance() const override { return {summary_.c_str(), "TQLLM", "tqllm", "Apache-2.0", "own"}; }
    size_t key_bytes(int64_t context, int kvheads, int head_dim) const override {
        const size_t blk = size_t(std::max(1, head_dim)) / 32;
        return size_t(context) * size_t(kvheads) * blk * (k_kind_ == tqllm_cuda::QsaKvKind::Q8 ? 34 : 18);
    }
    size_t value_bytes(int64_t context, int kvheads, int head_dim) const override {
        const size_t blk = size_t(std::max(1, head_dim)) / 32;
        return size_t(context) * size_t(kvheads) * blk * (v_kind_ == tqllm_cuda::QsaKvKind::Q8 ? 34 : 18);
    }
    void write_and_attend(const KvStep &) const override {
        throw std::runtime_error("KV format " + name_ + " is for QSA selected attention only");
    }
    bool selected_ok() const override { return true; }
    void attend_selected(const KvSelected & a) const override {
        tqllm_cuda::QsaDeviceSelection sel{a.positions, a.valid, a.width};
        tqllm_cuda::qsa_attention_selected_fmt(a.query, a.keys, a.values, sel, a.scores, a.inv, a.output,
                                               a.tokens, a.first_cells, a.heads, a.kvheads, a.head_dim,
                                               k_kind_, v_kind_, a.stream, a.kernel_tokens());
    }
};

}  // namespace

void register_kv_dense() {
    register_kv_format("bf16", std::make_unique<KvBf16Hip>());
    register_kv_format("qsa-q8", std::make_unique<KvQsaQuantHip>(
        "qsa-q8", "Unrotated per-32 Q8 (272 B/head) for QSA selected attention",
        tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8));
    register_kv_format("qsa-q8q4", std::make_unique<KvQsaQuantHip>(
        "qsa-q8q4", "Unrotated per-32 Q8 K (272 B) + Q4 V (144 B) for QSA selected attention",
        tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4));
}

}  // namespace tqllm::formats
