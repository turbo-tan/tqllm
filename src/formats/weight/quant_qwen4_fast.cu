#include "quant_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstring>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ float2 u32_to_h2f2(uint32_t u) {
    __half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return __half22float2(h);
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    __half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ float chunk4_i8_h2(uint32_t w4, uint32_t xa, uint32_t xb, __half2 n1152) {
    const uint32_t u = w4 ^ 0x80808080u;
    const __half2 q01 = __hadd2(u32_to_h2(__byte_perm(u, 0x64646464u, 0x5140u)), n1152);
    const __half2 q23 = __hadd2(u32_to_h2(__byte_perm(u, 0x64646464u, 0x5342u)), n1152);
    const __half2 p = __hfma2(q23, u32_to_h2(xb), __hmul2(q01, u32_to_h2(xa)));
    const float2 f = __half22float2(p);
    return f.x + f.y;
}

template <bool SMEM_X>
__device__ __forceinline__ float dot16_i8(const uint8_t * w8_row, const __half * sc_row, const __half * xp, int idx16) {
    const uint4 wq = __ldg(reinterpret_cast<const uint4 *>(w8_row) + idx16);
    const float d = __half2float(__ldg(sc_row + idx16));
    uint4 xq0, xq1;
    if constexpr (SMEM_X) {
        xq0 = reinterpret_cast<const uint4 *>(xp)[idx16 * 2];
        xq1 = reinterpret_cast<const uint4 *>(xp)[idx16 * 2 + 1];
    } else {
        xq0 = __ldg(reinterpret_cast<const uint4 *>(xp) + idx16 * 2);
        xq1 = __ldg(reinterpret_cast<const uint4 *>(xp) + idx16 * 2 + 1);
    }
    const __half2 n1152 = u32_to_h2(0xE480E480u);
    return d * (chunk4_i8_h2(wq.x, xq0.x, xq0.y, n1152) + chunk4_i8_h2(wq.y, xq0.z, xq0.w, n1152) +
                chunk4_i8_h2(wq.z, xq1.x, xq1.y, n1152) + chunk4_i8_h2(wq.w, xq1.z, xq1.w, n1152));
}

template <class OUT>
__device__ __forceinline__ void write_out(OUT * y, int idx, float v) {
    if constexpr (sizeof(OUT) == 4) y[idx] = v;
    else y[idx] = __float2bfloat16_rn(v);
}

template <int NC>
__global__ void __launch_bounds__(256) i8h_fast_split_256_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    __half * __restrict__ lowh, float * __restrict__ inject, int lr, int streams, int k) {
    const int r = int(blockIdx.x);
    if (r >= lr + streams) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nb16 = k >> 4;
    const uint8_t * wr = reinterpret_cast<const uint8_t *>(w8) + int64_t(r) * k;
    const __half * sr = sc + int64_t(r) * nb16;
    const __half2 n1152 = u32_to_h2(0xE480E480u);
    float acc[NC] = {};
    for (int idx = tid; idx < nb16; idx += 256) {
        const uint4 wq = __ldg(reinterpret_cast<const uint4 *>(wr) + idx);
        const float d = __half2float(__ldg(sr + idx));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const __half * xc = xh + int64_t(c) * k;
            const uint4 xq0 = __ldg(reinterpret_cast<const uint4 *>(xc) + idx * 2);
            const uint4 xq1 = __ldg(reinterpret_cast<const uint4 *>(xc) + idx * 2 + 1);
            acc[c] += d * (chunk4_i8_h2(wq.x, xq0.x, xq0.y, n1152) + chunk4_i8_h2(wq.y, xq0.z, xq0.w, n1152) +
                           chunk4_i8_h2(wq.z, xq1.x, xq1.y, n1152) + chunk4_i8_h2(wq.w, xq1.z, xq1.w, n1152));
        }
    }
    __shared__ float ws[NC][8];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float w = warp_sum(acc[c]);
        if (lane == 0) ws[c][warp] = w;
    }
    __syncthreads();
    if (warp == 0 && lane < 8) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float tot = ws[c][lane];
            tot += __shfl_xor_sync(0xffffffffu, tot, 4);
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            if (lane == 0) {
                if (r < lr) {
                    const float x = tot / float(streams);
                    lowh[int64_t(c) * lr + r] = __float2half_rn(x / (1.f + expf(-x)));
                } else {
                    inject[int64_t(c) * streams + (r - lr)] = tot;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) i8h_fast_split_1col_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    __half * __restrict__ lowh, float * __restrict__ inject, int lr, int streams, int k) {
    const int r = int(blockIdx.x);
    if (r >= lr + streams) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint8_t * wr = reinterpret_cast<const uint8_t *>(w8) + int64_t(r) * k;
    const __half * sr = sc + int64_t(r) * (k >> 4);
    const int nb16 = k >> 4;
    float acc = 0.f;
    for (int idx = tid; idx < nb16; idx += 256) acc += dot16_i8<false>(wr, sr, xh, idx);
    acc = warp_sum(acc);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? ws[lane] : 0.f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) {
            if (r < lr) {
                const float x = tot / float(streams);
                lowh[r] = __float2half_rn(x / (1.f + expf(-x)));
            } else {
                inject[r - lr] = tot;
            }
        }
    }
}

__global__ void __launch_bounds__(128) i8h_fast_swiglu_1col_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ sg,
    const int8_t * __restrict__ wu, const __half * __restrict__ su,
    const __half * __restrict__ xh, float * __restrict__ y, __half * __restrict__ yh, int rows, int k) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb16 = k >> 4;
    const uint8_t * wgr = reinterpret_cast<const uint8_t *>(wg) + int64_t(r) * k;
    const uint8_t * wur = reinterpret_cast<const uint8_t *>(wu) + int64_t(r) * k;
    const __half * sgr = sg + int64_t(r) * nb16;
    const __half * sur = su + int64_t(r) * nb16;
    const __half2 n1152 = u32_to_h2(0xE480E480u);
    float ag = 0.f, au = 0.f;
    for (int idx = tid; idx < nb16; idx += 128) {
        const uint4 xq0 = __ldg(reinterpret_cast<const uint4 *>(xh) + idx * 2);
        const uint4 xq1 = __ldg(reinterpret_cast<const uint4 *>(xh) + idx * 2 + 1);
        const uint4 qg = __ldg(reinterpret_cast<const uint4 *>(wgr) + idx);
        const uint4 qu = __ldg(reinterpret_cast<const uint4 *>(wur) + idx);
        const float dg = __half2float(__ldg(sgr + idx));
        const float du = __half2float(__ldg(sur + idx));
        ag += dg * (chunk4_i8_h2(qg.x, xq0.x, xq0.y, n1152) + chunk4_i8_h2(qg.y, xq0.z, xq0.w, n1152) +
                    chunk4_i8_h2(qg.z, xq1.x, xq1.y, n1152) + chunk4_i8_h2(qg.w, xq1.z, xq1.w, n1152));
        au += du * (chunk4_i8_h2(qu.x, xq0.x, xq0.y, n1152) + chunk4_i8_h2(qu.y, xq0.z, xq0.w, n1152) +
                    chunk4_i8_h2(qu.z, xq1.x, xq1.y, n1152) + chunk4_i8_h2(qu.w, xq1.z, xq1.w, n1152));
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    __shared__ float wsg[4], wsu[4];
    if (lane == 0) { wsg[warp] = ag; wsu[warp] = au; }
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float tg = wsg[lane], tu = wsu[lane];
        tg += __shfl_xor_sync(0xffffffffu, tg, 2); tg += __shfl_xor_sync(0xffffffffu, tg, 1);
        tu += __shfl_xor_sync(0xffffffffu, tu, 2); tu += __shfl_xor_sync(0xffffffffu, tu, 1);
        if (lane == 0) {
            const float val = (tg / (1.f + expf(-tg))) * tu;
            y[r] = val;
            if (yh) yh[r] = __float2half_rn(val);
        }
    }
}

template <class OUT>
__global__ void __launch_bounds__(128) i8h_fast_1row_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    OUT * __restrict__ y, int rows, int k) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb16 = k >> 4;
    const uint8_t * wr = reinterpret_cast<const uint8_t *>(w8) + int64_t(r) * k;
    const __half * sr = sc + int64_t(r) * nb16;
    float acc = 0.f;
    for (int idx = tid; idx < nb16; idx += 128) acc += dot16_i8<false>(wr, sr, xh, idx);
    acc = warp_sum(acc);
    __shared__ float ws[4];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float tot = ws[lane];
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) write_out(y, r, tot);
    }
}

template <class OUT>
__global__ void __launch_bounds__(128) i8h_fast_4warp_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    OUT * __restrict__ y, int rows, int k) {
    extern __shared__ __align__(16) uint4 xs_u4[];
    __half * xs = reinterpret_cast<__half *>(xs_u4);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < (k >> 3); i += 128) xs_u4[i] = __ldg(reinterpret_cast<const uint4 *>(xh) + i);
    __syncthreads();
    const int r = int(blockIdx.x) * 4 + warp;
    if (r >= rows) return;
    const int nb16 = k >> 4;
    const uint8_t * wr = reinterpret_cast<const uint8_t *>(w8) + int64_t(r) * k;
    const __half * sr = sc + int64_t(r) * nb16;
    float acc = 0.f;
    int idx = lane;
    for (; idx + 32 < nb16; idx += 64) {
        acc += dot16_i8<true>(wr, sr, xs, idx);
        acc += dot16_i8<true>(wr, sr, xs, idx + 32);
    }
    if (idx < nb16) acc += dot16_i8<true>(wr, sr, xs, idx);
    acc = warp_sum(acc);
    if (lane == 0) write_out(y, r, acc);
}

template <class OUT>
__global__ void __launch_bounds__(128) i8h_fast_2row_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    OUT * __restrict__ y, int rows, int k) {
    extern __shared__ __align__(16) uint4 xs_u4[];
    __half * xs = reinterpret_cast<__half *>(xs_u4);
    const int tid = threadIdx.x, row_in_blk = tid >> 6, sub = tid & 63, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < (k >> 3); i += 128) xs_u4[i] = __ldg(reinterpret_cast<const uint4 *>(xh) + i);
    __syncthreads();
    const int r = int(blockIdx.x) * 2 + row_in_blk;
    float acc = 0.f;
    if (r < rows) {
        const int nb16 = k >> 4;
        const uint8_t * wr = reinterpret_cast<const uint8_t *>(w8) + int64_t(r) * k;
        const __half * sr = sc + int64_t(r) * nb16;
        for (int idx = sub; idx < nb16; idx += 64) acc += dot16_i8<true>(wr, sr, xs, idx);
    }
    acc = warp_sum(acc);
    __shared__ float ws[4];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (sub == 0 && r < rows) write_out(y, r, ws[row_in_blk * 2] + ws[row_in_blk * 2 + 1]);
}

__device__ __forceinline__ void k4_sm_f32(uint4 hdr, int j, float & sc_f, float & mn_f) {
    const uint8_t * b = reinterpret_cast<const uint8_t *>(&hdr);
    const float d = __half2float(*reinterpret_cast<const __half *>(b));
    const float dm = __half2float(*reinterpret_cast<const __half *>(b + 2));
    const uint8_t * q = b + 4;
    int sc, m;
    if (j < 4) sc = q[j] & 63, m = q[j + 4] & 63;
    else sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    sc_f = __half2float(__float2half_rn(d * float(sc)));
    mn_f = __half2float(__float2half_rn(-dm * float(m)));
}

template <class OUT, bool IS_K6>
__global__ void __launch_bounds__(128) kxt_fast_1col_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ rec, const __half * __restrict__ xh,
    OUT * __restrict__ y, int rows, int k) {
    extern __shared__ __align__(16) uint4 xs_u4[];
    __half * xs = reinterpret_cast<__half *>(xs_u4);
    const int tid = threadIdx.x;
    for (int i = tid; i < (k >> 3); i += 128) xs_u4[i] = __ldg(reinterpret_cast<const uint4 *>(xh) + i);
    __syncthreads();

    const int half_cta = tid >> 6, slot = tid & 63;
    const int row = (int(blockIdx.x) * 2 + half_cta) * 16 + (slot >> 2);
    if (row >= rows) return;
    const int s_in_tile = slot & 3, nb = k >> 5, ntiles_s = nb >> 2, nsb = k >> 8;
    float acc = 0.f;

    for (int st = 0; st < ntiles_s; ++st) {
        const int sblk = st * 4 + s_in_tile;
        if constexpr (!IS_K6) {
            const int64_t tb = (int64_t(row >> 4) * ntiles_s + st) * 1280;
            const uint4 b_all = __ldg(reinterpret_cast<const uint4 *>(w + tb + slot * 16));
            const uint32_t hi_all = __ldg(reinterpret_cast<const uint32_t *>(w + tb + 1024 + slot * 4));
            const uint4 hdr = __ldg(reinterpret_cast<const uint4 *>(rec) + int64_t(row) * nsb + (sblk >> 3));
            float sc_f, mn_f;
            k4_sm_f32(hdr, sblk & 7, sc_f, mn_f);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t b0 = h ? b_all.z : b_all.x, b1 = h ? b_all.w : b_all.y;
                const uint32_t hi = hi_all >> (16 * h);
                const uint32_t * x2 = reinterpret_cast<const uint32_t *>(xs + sblk * 32 + h * 16);
                float sum_qx = 0.f, sum_x = 0.f;
                const float2 xf0 = u32_to_h2f2(x2[0]), xf1 = u32_to_h2f2(x2[1]);
                const float2 xf2 = u32_to_h2f2(x2[2]), xf3 = u32_to_h2f2(x2[3]);
                const float2 xf4 = u32_to_h2f2(x2[4]), xf5 = u32_to_h2f2(x2[5]);
                const float2 xf6 = u32_to_h2f2(x2[6]), xf7 = u32_to_h2f2(x2[7]);
                sum_x = (xf0.x + xf0.y) + (xf1.x + xf1.y) + (xf2.x + xf2.y) + (xf3.x + xf3.y) +
                        (xf4.x + xf4.y) + (xf5.x + xf5.y) + (xf6.x + xf6.y) + (xf7.x + xf7.y);
                sum_qx += float(((b0 >> 0) & 0xF) | (((hi >> 0) & 1) << 4)) * xf0.x
                        + float(((b0 >> 8) & 0xF) | (((hi >> 1) & 1) << 4)) * xf0.y
                        + float(((b0 >> 16) & 0xF) | (((hi >> 2) & 1) << 4)) * xf1.x
                        + float(((b0 >> 24) & 0xF) | (((hi >> 3) & 1) << 4)) * xf1.y
                        + float(((b0 >> 4) & 0xF) | (((hi >> 4) & 1) << 4)) * xf2.x
                        + float(((b0 >> 12) & 0xF) | (((hi >> 5) & 1) << 4)) * xf2.y
                        + float(((b0 >> 20) & 0xF) | (((hi >> 6) & 1) << 4)) * xf3.x
                        + float(((b0 >> 28) & 0xF) | (((hi >> 7) & 1) << 4)) * xf3.y
                        + float(((b1 >> 0) & 0xF) | (((hi >> 8) & 1) << 4)) * xf4.x
                        + float(((b1 >> 8) & 0xF) | (((hi >> 9) & 1) << 4)) * xf4.y
                        + float(((b1 >> 16) & 0xF) | (((hi >> 10) & 1) << 4)) * xf5.x
                        + float(((b1 >> 24) & 0xF) | (((hi >> 11) & 1) << 4)) * xf5.y
                        + float(((b1 >> 4) & 0xF) | (((hi >> 12) & 1) << 4)) * xf6.x
                        + float(((b1 >> 12) & 0xF) | (((hi >> 13) & 1) << 4)) * xf6.y
                        + float(((b1 >> 20) & 0xF) | (((hi >> 14) & 1) << 4)) * xf7.x
                        + float(((b1 >> 28) & 0xF) | (((hi >> 15) & 1) << 4)) * xf7.y;
                acc += sc_f * sum_qx + mn_f * sum_x;
            }
        } else {
            const int64_t tb = (int64_t(row >> 4) * ntiles_s + st) * 1536;
            const uint2 * p2 = reinterpret_cast<const uint2 *>(w + tb + slot * 24);
            const uint2 q0 = __ldg(p2), q1 = __ldg(p2 + 1), qhi = __ldg(p2 + 2);
            const uint8_t * rc = rec + (int64_t(row) * nsb + (sblk >> 3)) * 20;
            const float d = __half2float(__ldg(reinterpret_cast<const __half *>(rc + 16)));
            const uint16_t sp = __ldg(reinterpret_cast<const uint16_t *>(rc + (sblk & 7) * 2));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t b0 = h ? q1.x : q0.x, b1 = h ? q1.y : q0.y, hi = h ? qhi.y : qhi.x;
                const float f = d * float(static_cast<int8_t>(sp >> (8 * h)));
                const uint32_t * x2 = reinterpret_cast<const uint32_t *>(xs + sblk * 32 + h * 16);
                float sum_qx = 0.f, sum_x = 0.f;
                const float2 xf0 = u32_to_h2f2(x2[0]), xf1 = u32_to_h2f2(x2[1]);
                const float2 xf2 = u32_to_h2f2(x2[2]), xf3 = u32_to_h2f2(x2[3]);
                const float2 xf4 = u32_to_h2f2(x2[4]), xf5 = u32_to_h2f2(x2[5]);
                const float2 xf6 = u32_to_h2f2(x2[6]), xf7 = u32_to_h2f2(x2[7]);
                sum_x = (xf0.x + xf0.y) + (xf1.x + xf1.y) + (xf2.x + xf2.y) + (xf3.x + xf3.y) +
                        (xf4.x + xf4.y) + (xf5.x + xf5.y) + (xf6.x + xf6.y) + (xf7.x + xf7.y);
                sum_qx += float(((b0 >> 0) & 0xF) | (((hi >> 0) & 3) << 4)) * xf0.x
                        + float(((b0 >> 8) & 0xF) | (((hi >> 2) & 3) << 4)) * xf0.y
                        + float(((b0 >> 16) & 0xF) | (((hi >> 4) & 3) << 4)) * xf1.x
                        + float(((b0 >> 24) & 0xF) | (((hi >> 6) & 3) << 4)) * xf1.y
                        + float(((b0 >> 4) & 0xF) | (((hi >> 8) & 3) << 4)) * xf2.x
                        + float(((b0 >> 12) & 0xF) | (((hi >> 10) & 3) << 4)) * xf2.y
                        + float(((b0 >> 20) & 0xF) | (((hi >> 12) & 3) << 4)) * xf3.x
                        + float(((b0 >> 28) & 0xF) | (((hi >> 14) & 3) << 4)) * xf3.y
                        + float(((b1 >> 0) & 0xF) | (((hi >> 16) & 3) << 4)) * xf4.x
                        + float(((b1 >> 8) & 0xF) | (((hi >> 18) & 3) << 4)) * xf4.y
                        + float(((b1 >> 16) & 0xF) | (((hi >> 20) & 3) << 4)) * xf5.x
                        + float(((b1 >> 24) & 0xF) | (((hi >> 22) & 3) << 4)) * xf5.y
                        + float(((b1 >> 4) & 0xF) | (((hi >> 24) & 3) << 4)) * xf6.x
                        + float(((b1 >> 12) & 0xF) | (((hi >> 26) & 3) << 4)) * xf6.y
                        + float(((b1 >> 20) & 0xF) | (((hi >> 28) & 3) << 4)) * xf7.x
                        + float(((b1 >> 28) & 0xF) | (((hi >> 30) & 3) << 4)) * xf7.y;
                acc += f * (sum_qx - 32.f * sum_x);
            }
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (s_in_tile == 0) write_out(y, row, acc);
}

}  // namespace

void i8h_fast_split_1col(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                         int lr, int streams, int k, cudaStream_t s) {
    const int rows = lr + streams;
    if (k % 16 || rows <= 0) throw std::invalid_argument("i8h_fast_split_1col: invalid shape");
    i8h_fast_split_1col_k<<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k);
}

void i8h_fast_split_256(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                        int lr, int streams, int k, int ncols, cudaStream_t s) {
    const int rows = lr + streams;
    if (k % 16 || rows <= 0 || ncols < 1 || ncols > 8) throw std::invalid_argument("i8h_fast_split_256: invalid shape");
    switch (ncols) {
        case 1: i8h_fast_split_256_k<1><<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 2: i8h_fast_split_256_k<2><<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 3: i8h_fast_split_256_k<3><<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 4: i8h_fast_split_256_k<4><<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 5: i8h_fast_split_256_k<5><<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 6: i8h_fast_split_256_k<6><<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 7: i8h_fast_split_256_k<7><<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 8: i8h_fast_split_256_k<8><<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
    }
}

void i8h_fast_swiglu_1col(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                          float * y, __half * yh, int rows, int k, cudaStream_t s) {
    if (k % 16 || rows <= 0) throw std::invalid_argument("i8h_fast_swiglu_1col: invalid shape");
    i8h_fast_swiglu_1col_k<<<unsigned(rows), 128, 0, s>>>(wg, sg, wu, su, xh, y, yh, rows, k);
}

void i8h_fast_matvec_1col_f32(const int8_t * w8, const __half * sc, const __half * xh, float * y,
                              int rows, int k, cudaStream_t s) {
    if (k % 16 || k > 8192 || rows <= 0) throw std::invalid_argument("i8h_fast_matvec_1col_f32: invalid shape");
    if (rows < 256) i8h_fast_1row_k<float><<<unsigned(rows), 128, 0, s>>>(w8, sc, xh, y, rows, k);
    else if (rows < 2048) i8h_fast_2row_k<float><<<unsigned((rows + 1) / 2), 128, size_t(k) * sizeof(__half), s>>>(w8, sc, xh, y, rows, k);
    else i8h_fast_4warp_k<float><<<unsigned((rows + 3) / 4), 128, size_t(k) * sizeof(__half), s>>>(w8, sc, xh, y, rows, k);
}

void i8h_fast_matvec_1col_bf16(const int8_t * w8, const __half * sc, const __half * xh, __nv_bfloat16 * y,
                               int rows, int k, cudaStream_t s) {
    if (k % 16 || k > 8192 || rows <= 0) throw std::invalid_argument("i8h_fast_matvec_1col_bf16: invalid shape");
    if (rows < 256) i8h_fast_1row_k<__nv_bfloat16><<<unsigned(rows), 128, 0, s>>>(w8, sc, xh, y, rows, k);
    else if (rows < 2048) i8h_fast_2row_k<__nv_bfloat16><<<unsigned((rows + 1) / 2), 128, size_t(k) * sizeof(__half), s>>>(w8, sc, xh, y, rows, k);
    else i8h_fast_4warp_k<__nv_bfloat16><<<unsigned((rows + 3) / 4), 128, size_t(k) * sizeof(__half), s>>>(w8, sc, xh, y, rows, k);
}

void kxt_fast_matvec_1col_f32(int fmt, const uint8_t * w, const void * rec, const __half * xh, float * y,
                              int rows, int k, cudaStream_t s) {
    if (rows % 16 || k % 256 || k > 8192 || rows <= 0) throw std::invalid_argument("kxt_fast_matvec_1col_f32: invalid shape");
    const unsigned grid = unsigned((rows + 31) / 32);
    const size_t smem = size_t(k) * sizeof(__half);
    if (fmt == 6) kxt_fast_1col_k<float, false><<<grid, 128, smem, s>>>(w, static_cast<const uint8_t *>(rec), xh, y, rows, k);
    else if (fmt == 7) kxt_fast_1col_k<float, true><<<grid, 128, smem, s>>>(w, static_cast<const uint8_t *>(rec), xh, y, rows, k);
    else throw std::invalid_argument("kxt_fast_matvec_1col_f32: bad fmt");
}

void kxt_fast_matvec_1col_bf16(int fmt, const uint8_t * w, const void * rec, const __half * xh, __nv_bfloat16 * y,
                               int rows, int k, cudaStream_t s) {
    if (rows % 16 || k % 256 || k > 8192 || rows <= 0) throw std::invalid_argument("kxt_fast_matvec_1col_bf16: invalid shape");
    const unsigned grid = unsigned((rows + 31) / 32);
    const size_t smem = size_t(k) * sizeof(__half);
    if (fmt == 6) kxt_fast_1col_k<__nv_bfloat16, false><<<grid, 128, smem, s>>>(w, static_cast<const uint8_t *>(rec), xh, y, rows, k);
    else if (fmt == 7) kxt_fast_1col_k<__nv_bfloat16, true><<<grid, 128, smem, s>>>(w, static_cast<const uint8_t *>(rec), xh, y, rows, k);
    else throw std::invalid_argument("kxt_fast_matvec_1col_bf16: bad fmt");
}

namespace {
template <int BLOCK>
__device__ __forceinline__ void smem_quant16_x(const __half * __restrict__ xh, int8_t * xq_s, float * xd_s, int k) {
    const int tid = threadIdx.x, g = tid >> 4, sub = tid & 15, n_hw = BLOCK >> 4, nb16 = k >> 4;
    for (int idx = g; idx < nb16; idx += n_hw) {
        const float xv = __half2float(__ldg(xh + idx * 16 + sub));
        float am = fabsf(xv);
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const float id = am > 0.f ? 127.f / am : 0.f;
        xq_s[idx * 16 + sub] = static_cast<int8_t>(__float2int_rn(xv * id));
        if (sub == 0) xd_s[idx] = am / 127.f;
    }
    __syncthreads();
}

__device__ __forceinline__ int dp4a16(uint4 wq, uint4 xq) {
    int s = __dp4a(int(wq.x), int(xq.x), 0);
    s = __dp4a(int(wq.y), int(xq.y), s);
    s = __dp4a(int(wq.z), int(xq.z), s);
    return __dp4a(int(wq.w), int(xq.w), s);
}

__global__ void __launch_bounds__(256) i8h_dp4a_split_1col_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    __half * __restrict__ lowh, float * __restrict__ inject, int lr, int streams, int k) {
    __shared__ __align__(16) int8_t xq_s[8192];
    __shared__ float xd_s[512];
    smem_quant16_x<256>(xh, xq_s, xd_s, k);
    const int r = int(blockIdx.x);
    if (r >= lr + streams) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nb16 = k >> 4;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w8 + int64_t(r) * k);
    const __half * sr = sc + int64_t(r) * nb16;
    const uint4 * xq4 = reinterpret_cast<const uint4 *>(xq_s);
    float acc = 0.f;
    for (int idx = tid; idx < nb16; idx += 256) {
        acc = fmaf(__half2float(__ldg(sr + idx)) * xd_s[idx], float(dp4a16(__ldg(wr + idx), xq4[idx])), acc);
    }
    acc = warp_sum(acc);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float tot = ws[lane];
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) {
            if (r < lr) {
                const float x = tot / float(streams);
                lowh[r] = __float2half_rn(x / (1.f + expf(-x)));
            } else {
                inject[r - lr] = tot;
            }
        }
    }
}

__global__ void __launch_bounds__(128) i8h_dp4a_swiglu_1col_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ sg,
    const int8_t * __restrict__ wu, const __half * __restrict__ su,
    const __half * __restrict__ xh, float * __restrict__ y, __half * __restrict__ yh, int rows, int k) {
    __shared__ __align__(16) int8_t xq_s[8192];
    __shared__ float xd_s[512];
    smem_quant16_x<128>(xh, xq_s, xd_s, k);
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nb16 = k >> 4;
    const uint4 * wgr = reinterpret_cast<const uint4 *>(wg + int64_t(r) * k);
    const uint4 * wur = reinterpret_cast<const uint4 *>(wu + int64_t(r) * k);
    const __half * sgr = sg + int64_t(r) * nb16;
    const __half * sur = su + int64_t(r) * nb16;
    const uint4 * xq4 = reinterpret_cast<const uint4 *>(xq_s);
    float ag = 0.f, au = 0.f;
    for (int idx = tid; idx < nb16; idx += 128) {
        const uint4 xq = xq4[idx];
        const float dx = xd_s[idx];
        ag = fmaf(__half2float(__ldg(sgr + idx)) * dx, float(dp4a16(__ldg(wgr + idx), xq)), ag);
        au = fmaf(__half2float(__ldg(sur + idx)) * dx, float(dp4a16(__ldg(wur + idx), xq)), au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    __shared__ float wsg[4], wsu[4];
    if (lane == 0) { wsg[warp] = ag; wsu[warp] = au; }
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float tg = wsg[lane], tu = wsu[lane];
        tg += __shfl_xor_sync(0xffffffffu, tg, 2); tg += __shfl_xor_sync(0xffffffffu, tg, 1);
        tu += __shfl_xor_sync(0xffffffffu, tu, 2); tu += __shfl_xor_sync(0xffffffffu, tu, 1);
        if (lane == 0) {
            const float val = (tg / (1.f + expf(-tg))) * tu;
            y[r] = val;
            if (yh) yh[r] = __float2half_rn(val);
        }
    }
}

__global__ void __launch_bounds__(128) i8h_dp4a_4warp_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    float * __restrict__ y, int rows, int k) {
    __shared__ __align__(16) int8_t xq_s[8192];
    __shared__ float xd_s[512];
    smem_quant16_x<128>(xh, xq_s, xd_s, k);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = int(blockIdx.x) * 4 + warp;
    if (r >= rows) return;
    const int nb16 = k >> 4;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w8 + int64_t(r) * k);
    const __half * sr = sc + int64_t(r) * nb16;
    const uint4 * xq4 = reinterpret_cast<const uint4 *>(xq_s);
    float acc = 0.f;
    for (int idx = lane; idx < nb16; idx += 32) {
        acc = fmaf(__half2float(__ldg(sr + idx)) * xd_s[idx], float(dp4a16(__ldg(wr + idx), xq4[idx])), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}
__global__ void __launch_bounds__(128) i8h_quant_x16_1col_k(
    const __half * __restrict__ xh, int8_t * __restrict__ xq, float * __restrict__ xd, int k) {
    const int tid = blockIdx.x * 128 + threadIdx.x;
    const int idx = tid >> 4, sub = tid & 15;
    if (idx >= (k >> 4)) return;
    const float xv = __half2float(__ldg(xh + idx * 16 + sub));
    float am = fabsf(xv);
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float id = am > 0.f ? 127.f / am : 0.f;
    xq[idx * 16 + sub] = static_cast<int8_t>(__float2int_rn(xv * id));
    if (sub == 0) xd[idx] = am / 127.f;
}

__global__ void __launch_bounds__(128) i8h_dp4a_l2_4warp_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc,
    const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ y, int rows, int k) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = int(blockIdx.x) * 4 + warp;
    if (r >= rows) return;
    const int nb16 = k >> 4;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w8 + int64_t(r) * k);
    const __half * sr = sc + int64_t(r) * nb16;
    const uint4 * xq4 = reinterpret_cast<const uint4 *>(xq);
    float acc = 0.f;
    int idx = lane;
    for (; idx + 32 < nb16; idx += 64) {
        const uint4 w0 = __ldg(wr + idx), w1 = __ldg(wr + idx + 32);
        const uint4 x0 = __ldg(xq4 + idx), x1 = __ldg(xq4 + idx + 32);
        const float d0 = __half2float(__ldg(sr + idx)) * __ldg(xd + idx);
        const float d1 = __half2float(__ldg(sr + idx + 32)) * __ldg(xd + idx + 32);
        acc = fmaf(d0, float(dp4a16(w0, x0)), acc);
        acc = fmaf(d1, float(dp4a16(w1, x1)), acc);
    }
    if (idx < nb16) {
        acc = fmaf(__half2float(__ldg(sr + idx)) * __ldg(xd + idx), float(dp4a16(__ldg(wr + idx), __ldg(xq4 + idx))), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}
}  // namespace

void i8h_quant_x16_1col(const __half * xh, int8_t * xq, float * xd, int k, cudaStream_t s) {
    if (k % 16 || k <= 0) throw std::invalid_argument("i8h_quant_x16_1col: invalid k");
    const unsigned blocks = unsigned((k + 127) / 128);
    i8h_quant_x16_1col_k<<<blocks, 128, 0, s>>>(xh, xq, xd, k);
}

void i8h_dp4a_l2_1col_f32(const int8_t * w8, const __half * sc, const int8_t * xq, const float * xd,
                          float * y, int rows, int k, cudaStream_t s) {
    if (k % 16 || rows <= 0) throw std::invalid_argument("i8h_dp4a_l2_1col_f32: invalid shape");
    i8h_dp4a_l2_4warp_k<<<unsigned((rows + 3) / 4), 128, 0, s>>>(w8, sc, xq, xd, y, rows, k);
}

void i8h_dp4a_split_1col(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                         int lr, int streams, int k, cudaStream_t s) {
    const int rows = lr + streams;
    if (k % 16 || k > 8192 || rows <= 0) throw std::invalid_argument("i8h_dp4a_split_1col: invalid shape");
    i8h_dp4a_split_1col_k<<<unsigned(rows), 256, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k);
}

void i8h_dp4a_swiglu_1col(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                          float * y, __half * yh, int rows, int k, cudaStream_t s) {
    if (k % 16 || k > 8192 || rows <= 0) throw std::invalid_argument("i8h_dp4a_swiglu_1col: invalid shape");
    i8h_dp4a_swiglu_1col_k<<<unsigned(rows), 128, 0, s>>>(wg, sg, wu, su, xh, y, yh, rows, k);
}

void i8h_dp4a_matvec_1col_f32(const int8_t * w8, const __half * sc, const __half * xh, float * y,
                              int rows, int k, cudaStream_t s) {
    if (k % 16 || k > 8192 || rows <= 0) throw std::invalid_argument("i8h_dp4a_matvec_1col_f32: invalid shape");
    i8h_dp4a_4warp_k<<<unsigned((rows + 3) / 4), 128, 0, s>>>(w8, sc, xh, y, rows, k);
}

}  // namespace tqllm_cuda
