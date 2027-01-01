// Native AMD ROCm/HIP wave32 Q8_0 / Q8E dense weight kernels and load-time BF16/F16 -> Q8E requantizer
// (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// One wave32 per row (or 4 warps/row splitk4 for small rows with wide K), exact FP16-input dot product via native
// v_dot2_f32_f16 / v_dot2acc_f32_f16 with FP32 accumulation, and RDNA4 512-multiple grid.x cliff padding. Each column
// keeps its own accumulator, lane walk, and reduction tree so output bits are independent of batch width.
#include "hip_device.cuh"
#include "q8_hip.cuh"
#include "mxfp8_hip.cuh"
#include "nvfp4_hip.cuh"
#include "device_caps.hpp"
#include "gguf.hpp"
#include "parallel_blocks.hpp"
#include "quant_kernels.cuh"
#include "formats/weight/volta_gemv.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kIdQ8e = 1020u;

using tqllm_hip::dispatch_col_tiles;
using tqllm_hip::dispatch_matvec_tiles;
using tqllm_hip::dot16_h2_scalar;
using tqllm_hip::dot16_h2_vec;
using tqllm_hip::f16x2;
using tqllm_hip::pad_grid_x;
using tqllm_hip::q8::unpack_i8_16_to_f16x2;
using tqllm_hip::to_f;

// Max FP16 scale d = 515.5 ensures 127 * d = 65468.5 < 65520 so every dequantized FP16 weight is finite
// (F16 65504 would otherwise round scale to 516 -> 127 * 516 = 65532 -> +Inf; huge BF16 / +/-Inf -> +Inf * 0 = NaN).
constexpr float kMaxQ8Finite = 127.0f * 515.5f;

template <typename SrcT>
__global__ void __launch_bounds__(256) dense_requant_q8e_row_k(
    const SrcT * __restrict__ src, uint8_t * __restrict__ dst_w, __half * __restrict__ dst_aux,
    int r0, int rows, int k
) {
    const int r = r0 + int(blockIdx.x);
    if (r >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = k >> 5;
    const SrcT * wr = src + size_t(r) * size_t(k);
    uint8_t * dr = dst_w + size_t(r) * size_t(k);
    __half * ar = dst_aux + size_t(r) * size_t(nb);
    for (int b = warp; b < nb; b += 8) {
        const float v_raw = to_f(wr[size_t(b) * 32u + size_t(lane)]);
        const float v = isnan(v_raw) ? 0.0f : fminf(kMaxQ8Finite, fmaxf(-kMaxQ8Finite, v_raw));
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, amax, o));
        const __half dh = __float2half_rn(amax / 127.0f);
        const float d = __half2float(dh);
        const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        const float scaled = fminf(127.0f, fmaxf(-127.0f, v * inv));
        const int q = __float2int_rn(scaled);
        dr[size_t(b) * 32u + size_t(lane)] = uint8_t(int8_t(q));
        if (lane == 0) ar[b] = dh;
    }
}

__global__ void __launch_bounds__(256) q8e_dequant_h_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, __half * __restrict__ out, int64_t ngroups
) {
    const bool vec16 = ((reinterpret_cast<uintptr_t>(w8) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u;
    for (int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; g < ngroups;
         g += int64_t(gridDim.x) * blockDim.x) {
        const float s = __half2float(sc[g >> 1]);
        if (vec16) {
            const uint4 raw = reinterpret_cast<const uint4 *>(w8)[g];
            int8_t q[16];
            std::memcpy(q, &raw, sizeof(q));
            __align__(16) __half v[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) v[e] = __float2half_rn(float(q[e]) * s);
            uint4 o0, o1;
            std::memcpy(&o0, v, sizeof(o0));
            std::memcpy(&o1, v + 8, sizeof(o1));
            reinterpret_cast<uint4 *>(out)[g * 2] = o0;
            reinterpret_cast<uint4 *>(out)[g * 2 + 1] = o1;
        } else {
            const int8_t * q = w8 + g * 16;
            __half * dst = out + g * 16;
#pragma unroll
            for (int e = 0; e < 16; ++e) dst[e] = __float2half_rn(float(q[e]) * s);
        }
    }
}

template <int N, bool F32>
__device__ __forceinline__ void q8e_matvec_body(
    const int8_t * __restrict__ w, const __half * __restrict__ sc, const __half * __restrict__ x,
    void * __restrict__ y, int rows, int k, int ldy
) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int n_half = k >> 4;
    const int8_t * wr = w + size_t(row) * size_t(k);
    const __half * sr = sc + size_t(row) * size_t(k >> 5);
    float acc[N] = {};
    const bool vec16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (vec16) {
        const uint4 * wr4 = reinterpret_cast<const uint4 *>(wr);
        for (int hb = lane; hb < n_half; hb += 32) {
            f16x2 wh[8];
            unpack_i8_16_to_f16x2(wr4[hb], wh);
            const float s = __half2float(sr[hb >> 1]);
            const size_t col = size_t(hb) << 4;
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const float dot = dot16_h2_vec(wh, x + size_t(c) * size_t(k) + col);
                acc[c] = fmaf(dot, s, acc[c]);
            }
        }
    } else {
        for (int hb = lane; hb < n_half; hb += 32) {
            const size_t col = size_t(hb) << 4;
            int8_t qb[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) qb[e] = wr[col + size_t(e)];
            f16x2 wh[8];
            unpack_i8_16_to_f16x2(qb, wh);
            const float s = __half2float(sr[hb >> 1]);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const float dot = dot16_h2_scalar(wh, x + size_t(c) * size_t(k) + col);
                acc[c] = fmaf(dot, s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) {
            const size_t idx = (col0 + size_t(c)) * size_t(ldy) + size_t(row);
            if constexpr (F32) static_cast<float *>(y)[idx] = v;
            else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(v);
        }
    }
}

template <int N, bool F32>
__device__ __forceinline__ void q8e_matvec_splitk4_body(
    const int8_t * __restrict__ w, const __half * __restrict__ sc, const __half * __restrict__ x,
    void * __restrict__ y, int rows, int k, int ldy
) {
    __shared__ float sm[4][N];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int n_half = k >> 4;
    const uint4 * wr4 = reinterpret_cast<const uint4 *>(w + size_t(row) * size_t(k));
    const __half * sr = sc + size_t(row) * size_t(k >> 5);
    float acc[N] = {};
    for (int hb = warp * 32 + lane; hb < n_half; hb += 128) {
        f16x2 wh[8];
        unpack_i8_16_to_f16x2(wr4[hb], wh);
        const float s = __half2float(sr[hb >> 1]);
        const size_t col = size_t(hb) << 4;
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const float dot = dot16_h2_vec(wh, x + size_t(c) * size_t(k) + col);
            acc[c] = fmaf(dot, s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) sm[warp][c] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
        const float s = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
        const size_t idx = (col0 + size_t(lane)) * size_t(ldy) + size_t(row);
        if constexpr (F32) static_cast<float *>(y)[idx] = s;
        else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(s);
    }
}

template <int N, bool F32>
__global__ void __launch_bounds__(128) q8e_matvec_k(
    const int8_t * __restrict__ w, const __half * __restrict__ sc, const __half * __restrict__ x,
    void * __restrict__ y, int rows, int k, int ldy
) {
    q8e_matvec_body<N, F32>(w, sc, x, y, rows, k, ldy);
}

template <int N, bool F32>
__global__ void __launch_bounds__(128) q8e_matvec_splitk4_k(
    const int8_t * __restrict__ w, const __half * __restrict__ sc, const __half * __restrict__ x,
    void * __restrict__ y, int rows, int k, int ldy
) {
    q8e_matvec_splitk4_body<N, F32>(w, sc, x, y, rows, k, ldy);
}

template <bool F32>
void launch_q8e_matvec(const int8_t * w, const __half * sc, const __half * x, void * y,
                       int rows, int k, int n, cudaStream_t s, int ldy = 0) {
    tqllm::require_bf16("q8e_matvec");
    if (n < 1) throw std::invalid_argument("q8e_matvec: n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("q8e_matvec: k must be a multiple of 32");
    if (!w || !sc || !x || !y) throw std::invalid_argument("q8e_matvec: null pointer");
    if (ldy < 0 || (ldy > 0 && ldy < rows)) throw std::invalid_argument("q8e_matvec: invalid ldy");
    if (!ldy) ldy = rows;
    dispatch_matvec_tiles<F32>(n, k, ldy, x, y, "q8e_matvec",
                               [&]<int N>(const __half * xt, void * yt, unsigned gy) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(xt)) & 15u) == 0u;
        const bool splitk4 = aligned16 && rows <= 2048 && k >= 2048;
        const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, "q8e_matvec");
        if (splitk4) {
            q8e_matvec_splitk4_k<N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, sc, xt, yt, rows, k, ldy);
        } else {
            q8e_matvec_k<N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, sc, xt, yt, rows, k, ldy);
        }
        tqllm_hip::check_launch("q8e_matvec");
    });
}

void launch_q8e_dequant(const int8_t * w8, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    tqllm::require_bf16("q8e_dequant_h");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("q8e_dequant_h: k must be a multiple of 32");
    if (!w8 || !sc || !out) throw std::invalid_argument("q8e_dequant_h: null pointer");
    const int64_t ng = int64_t(rows) * int64_t(k) / 16;
    const unsigned grid = unsigned(std::min<int64_t>((ng + 255) / 256, 65535));
    q8e_dequant_h_k<<<grid, 256, 0, s>>>(w8, sc, out, ng);
    tqllm_hip::check_launch("q8e_dequant_h");
}

template <int N>
__global__ void __launch_bounds__(128) q8e_gate_up_swiglu_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ sg,
    const int8_t * __restrict__ wu, const __half * __restrict__ su,
    const __half * __restrict__ x, float * __restrict__ y, __half * __restrict__ yh,
    int rows, int k
) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int n_half = k >> 4;
    const int8_t * wrg = wg + size_t(row) * size_t(k);
    const int8_t * wru = wu + size_t(row) * size_t(k);
    const __half * srg = sg + size_t(row) * size_t(k >> 5);
    const __half * sru = su + size_t(row) * size_t(k >> 5);
    float ag[N] = {};
    float au[N] = {};
    const bool vec16 = ((reinterpret_cast<uintptr_t>(wrg) | reinterpret_cast<uintptr_t>(wru) |
                         reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (vec16) {
        const uint4 * wrg4 = reinterpret_cast<const uint4 *>(wrg);
        const uint4 * wru4 = reinterpret_cast<const uint4 *>(wru);
        for (int hb = lane; hb < n_half; hb += 32) {
            f16x2 whg[8], whu[8];
            unpack_i8_16_to_f16x2(wrg4[hb], whg);
            unpack_i8_16_to_f16x2(wru4[hb], whu);
            const float dg = __half2float(srg[hb >> 1]);
            const float du = __half2float(sru[hb >> 1]);
            const size_t col = size_t(hb) << 4;
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const __half * xc = x + size_t(c) * size_t(k) + col;
                ag[c] = fmaf(dot16_h2_vec(whg, xc), dg, ag[c]);
                au[c] = fmaf(dot16_h2_vec(whu, xc), du, au[c]);
            }
        }
    } else {
        for (int hb = lane; hb < n_half; hb += 32) {
            const size_t col = size_t(hb) << 4;
            int8_t qg[16], qu[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                qg[e] = wrg[col + size_t(e)];
                qu[e] = wru[col + size_t(e)];
            }
            f16x2 whg[8], whu[8];
            unpack_i8_16_to_f16x2(qg, whg);
            unpack_i8_16_to_f16x2(qu, whu);
            const float dg = __half2float(srg[hb >> 1]);
            const float du = __half2float(sru[hb >> 1]);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const __half * xc = x + size_t(c) * size_t(k) + col;
                ag[c] = fmaf(dot16_h2_scalar(whg, xc), dg, ag[c]);
                au[c] = fmaf(dot16_h2_scalar(whu, xc), du, au[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float vg = ag[c], vu = au[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            vg += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, vg, o);
            vu += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, vu, o);
        }
        if (lane == 0) {
            const float v = (vg / (1.0f + expf(-vg))) * vu;
            const size_t idx = (col0 + size_t(c)) * size_t(rows) + size_t(row);
            y[idx] = v;
            if (yh) yh[idx] = __float2half_rn(v);
        }
    }
}

template <int N>
__global__ void __launch_bounds__(128) q8e_gate_up_swiglu_splitk4_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ sg,
    const int8_t * __restrict__ wu, const __half * __restrict__ su,
    const __half * __restrict__ x, float * __restrict__ y, __half * __restrict__ yh,
    int rows, int k
) {
    __shared__ float smg[4][N];
    __shared__ float smu[4][N];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int n_half = k >> 4;
    const uint4 * wrg4 = reinterpret_cast<const uint4 *>(wg + size_t(row) * size_t(k));
    const uint4 * wru4 = reinterpret_cast<const uint4 *>(wu + size_t(row) * size_t(k));
    const __half * srg = sg + size_t(row) * size_t(k >> 5);
    const __half * sru = su + size_t(row) * size_t(k >> 5);
    float ag[N] = {};
    float au[N] = {};
    for (int hb = warp * 32 + lane; hb < n_half; hb += 128) {
        f16x2 whg[8], whu[8];
        unpack_i8_16_to_f16x2(wrg4[hb], whg);
        unpack_i8_16_to_f16x2(wru4[hb], whu);
        const float dg = __half2float(srg[hb >> 1]);
        const float du = __half2float(sru[hb >> 1]);
        const size_t col = size_t(hb) << 4;
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const __half * xc = x + size_t(c) * size_t(k) + col;
            ag[c] = fmaf(dot16_h2_vec(whg, xc), dg, ag[c]);
            au[c] = fmaf(dot16_h2_vec(whu, xc), du, au[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float vg = ag[c], vu = au[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            vg += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, vg, o);
            vu += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, vu, o);
        }
        if (lane == 0) {
            smg[warp][c] = vg;
            smu[warp][c] = vu;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
        const float vg = smg[0][lane] + smg[1][lane] + smg[2][lane] + smg[3][lane];
        const float vu = smu[0][lane] + smu[1][lane] + smu[2][lane] + smu[3][lane];
        const float v = (vg / (1.0f + expf(-vg))) * vu;
        const size_t idx = (col0 + size_t(lane)) * size_t(rows) + size_t(row);
        y[idx] = v;
        if (yh) yh[idx] = __float2half_rn(v);
    }
}

template <int N>
__global__ void __launch_bounds__(128) q8e_split_k(
    const int8_t * __restrict__ w, const __half * __restrict__ sc, const __half * __restrict__ x,
    __half * __restrict__ lowh, float * __restrict__ inject, int lr, int streams, int k
) {
    __shared__ float sm[4][N];
    const int row = int(blockIdx.x);
    const int rows = lr + streams;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int n_half = k >> 4;
    const int8_t * wr = w + size_t(row) * size_t(k);
    const __half * sr = sc + size_t(row) * size_t(k >> 5);
    float acc[N] = {};
    const bool vec16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (vec16) {
        const uint4 * wr4 = reinterpret_cast<const uint4 *>(wr);
        for (int hb = warp * 32 + lane; hb < n_half; hb += 128) {
            f16x2 wh[8];
            unpack_i8_16_to_f16x2(wr4[hb], wh);
            const float s = __half2float(sr[hb >> 1]);
            const size_t col = size_t(hb) << 4;
#pragma unroll
            for (int c = 0; c < N; ++c) {
                acc[c] = fmaf(dot16_h2_vec(wh, x + size_t(c) * size_t(k) + col), s, acc[c]);
            }
        }
    } else {
        for (int hb = warp * 32 + lane; hb < n_half; hb += 128) {
            const size_t col = size_t(hb) << 4;
            int8_t qb[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) qb[e] = wr[col + size_t(e)];
            f16x2 wh[8];
            unpack_i8_16_to_f16x2(qb, wh);
            const float s = __half2float(sr[hb >> 1]);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                acc[c] = fmaf(dot16_h2_scalar(wh, x + size_t(c) * size_t(k) + col), s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) sm[warp][c] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
        const float v = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
        const size_t col = col0 + size_t(lane);
        if (row < lr) {
            const float xv = v / float(streams);
            lowh[col * size_t(lr) + size_t(row)] = __float2half_rn(xv / (1.0f + expf(-xv)));
        } else {
            inject[col * size_t(streams) + size_t(row - lr)] = v;
        }
    }
}

template <int N>
__global__ void __launch_bounds__(128) q8e_pair_k(
    const int8_t * __restrict__ wa, const __half * __restrict__ sa,
    const int8_t * __restrict__ wb, const __half * __restrict__ sb,
    const __half * __restrict__ x, float * __restrict__ ya, float * __restrict__ yb,
    int rows, int k
) {
    q8e_matvec_body<N, true>(blockIdx.z ? wb : wa, blockIdx.z ? sb : sa, x, blockIdx.z ? yb : ya, rows, k, rows);
}

template <int N>
__global__ void __launch_bounds__(128) q8e_pair_splitk4_k(
    const int8_t * __restrict__ wa, const __half * __restrict__ sa,
    const int8_t * __restrict__ wb, const __half * __restrict__ sb,
    const __half * __restrict__ x, float * __restrict__ ya, float * __restrict__ yb,
    int rows, int k
) {
    q8e_matvec_splitk4_body<N, true>(blockIdx.z ? wb : wa, blockIdx.z ? sb : sa, x, blockIdx.z ? yb : ya, rows, k, rows);
}

void launch_q8e_gate_up_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su,
                               const __half * xh, float * y, __half * yh, int rows, int k, int ncols, cudaStream_t s) {
    tqllm::require_bf16("q8e_gate_up_swiglu");
    if (ncols < 1) throw std::invalid_argument("q8e_gate_up_swiglu: ncols must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("q8e_gate_up_swiglu: k must be a multiple of 32");
    if (!wg || !sg || !wu || !su || !xh || !y) throw std::invalid_argument("q8e_gate_up_swiglu: null pointer");
    dispatch_col_tiles(ncols, "q8e_gate_up_swiglu", [&]<int N>(int c0, unsigned gy) {
        const __half * xt = xh + size_t(c0) * size_t(k);
        float * yt = y + size_t(c0) * size_t(rows);
        __half * yht = yh ? yh + size_t(c0) * size_t(rows) : nullptr;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(wg) | reinterpret_cast<uintptr_t>(wu) |
                                 reinterpret_cast<uintptr_t>(xt)) & 15u) == 0u;
        const bool splitk4 = aligned16 && rows <= 2048 && k >= 2048;
        const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, "q8e_gate_up_swiglu");
        if (splitk4) {
            q8e_gate_up_swiglu_splitk4_k<N><<<dim3{gx, gy, 1u}, 128, 0, s>>>(wg, sg, wu, su, xt, yt, yht, rows, k);
        } else {
            q8e_gate_up_swiglu_k<N><<<dim3{gx, gy, 1u}, 128, 0, s>>>(wg, sg, wu, su, xt, yt, yht, rows, k);
        }
        tqllm_hip::check_launch("q8e_gate_up_swiglu");
    });
}

void launch_q8e_split(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                      int lr, int streams, int k, int ncols, cudaStream_t s) {
    tqllm::require_bf16("q8e_split");
    if (ncols < 1) throw std::invalid_argument("q8e_split: ncols must be >= 1");
    if (lr <= 0 || streams <= 0 || k <= 0) throw std::invalid_argument("q8e_split: invalid shape");
    if ((k & 31) != 0) throw std::invalid_argument("q8e_split: k must be a multiple of 32");
    if (!w8 || !sc || !xh || !lowh || !inject) throw std::invalid_argument("q8e_split: null pointer");
    const unsigned gx = pad_grid_x(uint64_t(lr + streams), "q8e_split");
    dispatch_col_tiles(ncols, "q8e_split", [&]<int N>(int c0, unsigned gy) {
        q8e_split_k<N><<<dim3{gx, gy, 1u}, 128, 0, s>>>(
            w8, sc, xh + size_t(c0) * size_t(k), lowh + size_t(c0) * size_t(lr),
            inject + size_t(c0) * size_t(streams), lr, streams, k);
        tqllm_hip::check_launch("q8e_split");
    });
}

void launch_q8e_pair(const int8_t * wa, const __half * sa, const int8_t * wb, const __half * sb,
                     const __half * xh, float * ya, float * yb, int rows, int k, int ncols, cudaStream_t s) {
    tqllm::require_bf16("q8e_pair");
    if (ncols < 1) throw std::invalid_argument("q8e_pair: ncols must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("q8e_pair: k must be a multiple of 32");
    if (!wa || !sa || !wb || !sb || !xh || !ya || !yb) throw std::invalid_argument("q8e_pair: null pointer");
    dispatch_col_tiles(ncols, "q8e_pair", [&]<int N>(int c0, unsigned gy) {
        const __half * xt = xh + size_t(c0) * size_t(k);
        float * yat = ya + size_t(c0) * size_t(rows);
        float * ybt = yb + size_t(c0) * size_t(rows);
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(wb) |
                                 reinterpret_cast<uintptr_t>(xt)) & 15u) == 0u;
        const bool splitk4 = aligned16 && rows <= 2048 && k >= 2048;
        const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, "q8e_pair");
        if (splitk4) {
            q8e_pair_splitk4_k<N><<<dim3{gx, gy, 2u}, 128, 0, s>>>(wa, sa, wb, sb, xt, yat, ybt, rows, k);
        } else {
            q8e_pair_k<N><<<dim3{gx, gy, 2u}, 128, 0, s>>>(wa, sa, wb, sb, xt, yat, ybt, rows, k);
        }
        tqllm_hip::check_launch("q8e_pair");
    });
}

}  // namespace

namespace tqllm_cuda {

void dense_requant_from_fp(bool src_bf16, int dst_fmt, const void * src_dev, uint8_t * dst_w, void * dst_aux,
                           int rows, int k, cudaStream_t s) {
    if (dst_fmt < 0 || dst_fmt > 2)
        throw std::invalid_argument("dense_requant_from_fp: dst_fmt must be 0 (Q8E), 1 (MXFP8), or 2 (NVF4)");
    if (dst_fmt == 1) {
        tqllm_hip::dense_requant_mxfp8_from_fp(src_bf16, src_dev, dst_w, rows, k, s);
        return;
    }
    if (dst_fmt == 2) {
        tqllm_hip::dense_requant_nvfp4_from_fp(src_bf16, src_dev, dst_w, dst_aux, rows, k, s);
        return;
    }
    tqllm::require_bf16("dense_requant_from_fp");
    if (!src_dev || !dst_w || !dst_aux || rows <= 0 || k <= 0 || (k % 64) != 0)
        throw std::invalid_argument("dense_requant_from_fp: invalid shape or pointer for Q8E");
    auto * aux_h = static_cast<__half *>(dst_aux);
    for (int r0 = 0; r0 < rows; ) {
        const int nr = std::min(65535, rows - r0);
        if (src_bf16) {
            dense_requant_q8e_row_k<__nv_bfloat16><<<unsigned(nr), 256, 0, s>>>(
                static_cast<const __nv_bfloat16 *>(src_dev), dst_w, aux_h, r0, rows, k);
        } else {
            dense_requant_q8e_row_k<__half><<<unsigned(nr), 256, 0, s>>>(
                static_cast<const __half *>(src_dev), dst_w, aux_h, r0, rows, k);
        }
        tqllm_hip::check_launch("dense_requant_from_fp");
        r0 += nr;
    }
}

// On HIP, GGML_Q8_0 dense weights load directly as compact Q8E (1 FP16 scale per 32 weights),
// so these i8h_* / volta::kq_i8h_* FlashNext entry points bind to Q8E's k/32 scale layout.
void i8h_gate_up_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                        float * y, __half * yh, int rows, int k, int ncols, cudaStream_t s) {
    launch_q8e_gate_up_swiglu(wg, sg, wu, su, xh, y, yh, rows, k, ncols, s);
}

void i8h_matvec_fast_split(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                           int lr, int streams, int k, int ncols, cudaStream_t s) {
    launch_q8e_split(w8, sc, xh, lowh, inject, lr, streams, k, ncols, s);
}

void i8h_matvec_fast_pair(const int8_t * wa, const __half * sa, const int8_t * wb, const __half * sb,
                          const __half * xh, float * ya, float * yb, int rows, int k, int ncols, cudaStream_t s) {
    launch_q8e_pair(wa, sa, wb, sb, xh, ya, yb, rows, k, ncols, s);
}

namespace volta {

bool kq_i8h_split(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                  int lr, int streams, int k, int ncols, cudaStream_t s) {
    if (!w8 || !sc || !xh || !lowh || !inject || lr <= 0 || streams <= 0 || k <= 0 || (k & 31) != 0 || ncols < 1)
        return false;
    launch_q8e_split(w8, sc, xh, lowh, inject, lr, streams, k, ncols, s);
    return true;
}

bool kq_i8h_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                   float * out, __half * out_h, int rows, int k, int ncols, cudaStream_t s) {
    if (!wg || !sg || !wu || !su || !xh || !out || rows <= 0 || k <= 0 || (k & 31) != 0 || ncols < 1)
        return false;
    launch_q8e_gate_up_swiglu(wg, sg, wu, su, xh, out, out_h, rows, k, ncols, s);
    return true;
}

}  // namespace volta

}  // namespace tqllm_cuda

namespace tqllm::formats {
namespace {

// Compact Q8E (engine id 1020): int8 per weight + 1 FP16 scale per 32 weights (34 B/32).
// Handles dense matrices and routed MoE experts natively on wave32 HIP without I8H scale duplication.
struct Q8eHip final : ContiguousRowsWeightFormat {
    const char * name() const override { return "Q8E"; }
    void check_expert_support() const override { tqllm::require_bf16("Q8E weights"); }
    int max_exact_cols() const override { return 16; }
    int max_batch_cols() const override { return 16; }
    bool has_matvec_ld() const override { return true; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    bool has_expert_matvec() const override { return true; }
    bool has_expert_matvec2() const override { return true; }
    bool can_expert_matvec2(const Mat & a, const Mat & b, int rows) const override {
        return WeightFormat::can_expert_matvec2(a, b, rows) && rows > 0 && a.rows == b.rows && a.rows >= rows;
    }
    bool has_expert_matvec2_swiglu() const override { return true; }
    bool has_expert_dedup() const override { return true; }
    bool has_expert_matvec_dedup2_swiglu() const override { return true; }
    bool has_expert_gemm() const override { return true; }
    size_t row_bytes(int cols) const override {
        return (cols > 0 && (cols % 32) == 0) ? size_t(cols) : 0u;
    }
    size_t aux_row_bytes(int cols) const override {
        return (cols > 0 && (cols % 32) == 0) ? (size_t(cols) / 32u * sizeof(__half)) : 0u;
    }
    Basis basis() const override { return Basis::Plain; }
    static void copy_q8_block(const char * blk, void * dst_q, void * dst_sc) noexcept {
        std::memcpy(dst_sc, blk, 2u);
        std::memcpy(dst_q, blk + 2u, 32u);
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        if (!raw || !dst_p || !dst_aux || rows <= 0 || cols <= 0 || (cols % 32) != 0) return false;
        const uint64_t nb = (uint64_t(rows) * uint64_t(cols)) / 32u;
        if (nb > std::numeric_limits<size_t>::max() / 34u) return false;
        if (raw_bytes != size_t(nb) * 34u || dst_bytes != size_t(nb) * 32u || aux_bytes != size_t(nb) * 2u)
            return false;
        auto * q = static_cast<char *>(dst_p);
        auto * sc = static_cast<char *>(dst_aux);
        for (uint64_t b = 0; b < nb; ++b) {
            copy_q8_block(raw + size_t(b) * 34u, q + size_t(b) * 32u, sc + size_t(b) * 2u);
        }
        out = {dst_p, kIdQ8e, rows, cols, dst_aux, this};
        return true;
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        if (rows <= 0 || cols <= 0 || (cols % 32) != 0)
            throw std::invalid_argument("Q8E: invalid matrix shape");
        const uint64_t nb = (uint64_t(rows) * uint64_t(cols)) / 32u;
        if (nb > std::numeric_limits<size_t>::max() / 34u || raw.size() != size_t(nb) * 34u)
            throw std::invalid_argument("Q8E: invalid matrix byte count");
        std::vector<int8_t> q(static_cast<size_t>(nb) * 32u);
        std::vector<__half> sc(static_cast<size_t>(nb));
        tqllm::parallel_blocks(int64_t(nb), [&](int64_t b) {
            copy_q8_block(raw.data() + size_t(b) * 34u, q.data() + size_t(b) * 32u, &sc[size_t(b)]);
        });
        const void * p = up(q.data(), q.size());
        const void * a = up(sc.data(), sc.size() * sizeof(__half));
        return {p, kIdQ8e, rows, cols, a, this};
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        launch_q8e_matvec<false>(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux),
                                 x, y, m.rows, m.cols, n, s);
    }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        launch_q8e_matvec<false>(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux),
                                 x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        launch_q8e_matvec<true>(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux),
                                x, y, m.rows, m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        launch_q8e_dequant(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux),
                           out, m.rows, m.cols, s);
    }
    static void check_expert_bank(const char * op, const Mat & m, int rows, int experts, int capacity) {
        if (experts < 0 || capacity < 0)
            throw std::invalid_argument(std::string("Q8E: ") + op + " negative experts or capacity");
        if (experts > 0 && capacity > 0 && (rows <= 0 || int64_t(experts) * int64_t(rows) > int64_t(m.rows)))
            throw std::invalid_argument(std::string("Q8E: ") + op + " rows exceed matrix bank");
    }
    static int check_matvec_bank(const char * op, const Mat & m, int rows) {
        if (rows <= 0 || m.rows < rows)
            throw std::invalid_argument(std::string("Q8E: ") + op + " rows exceed matrix bank");
        return m.rows / rows;
    }
    int check_paired_banks(const char * op, const Mat & a, const Mat & b, int rows) const {
        if (a.fmt != this || b.fmt != this)
            throw std::invalid_argument(std::string("Q8E: ") + op + " requires Q8E paired matrices");
        if (a.cols != b.cols)
            throw std::runtime_error(std::string("Q8E: ") + op + " paired experts need equal columns");
        if (a.rows != b.rows || rows <= 0 || a.rows < rows)
            throw std::invalid_argument(std::string("Q8E: ") + op + " paired bank rows mismatch or undersized");
        return a.rows / rows;
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_slot_input, cudaStream_t s) const override {
        check_expert_bank("expert_gemm", m, rows, experts, capacity);
        tqllm_hip::q8::expert_gemm(m.p, m.aux, x, y, rows, m.cols, counts, groups, capacity, experts, topk,
                                   per_slot_input, s);
        return true;
    }
    bool expert_gemm_with_host_counts(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                                      const int * counts, const int * host_counts, const int * groups,
                                      int capacity, int experts, int topk, bool per_slot_input,
                                      cudaStream_t s) const override {
        check_expert_bank("expert_gemm_with_host_counts", m, rows, experts, capacity);
        tqllm_hip::q8::expert_gemm_with_host_counts(m.p, m.aux, x, y, rows, m.cols, counts, host_counts, groups,
                                                    capacity, experts, topk, per_slot_input, s);
        return true;
    }
    bool expert_gemm_clamped_relu_sqr_h(const Mat & m, const __half * x, __half * y, int rows, float clamp_scale,
                                        const int * counts, const int * host_counts, const int * groups,
                                        int capacity, int experts, int topk, bool per_slot_input,
                                        cudaStream_t s) const override {
        check_expert_bank("expert_gemm_clamped_relu_sqr_h", m, rows, experts, capacity);
        tqllm_hip::q8::expert_gemm_clamped_relu_sqr_h(m.p, m.aux, x, y, rows, m.cols, clamp_scale, counts,
                                                      host_counts, groups, capacity, experts, topk,
                                                      per_slot_input, s);
        return true;
    }
    bool expert_gemm_gateup(const Mat & g, const Mat & u, const __half * x, __half * y, int rows,
                            const int * counts, const int * groups, int capacity, int experts,
                            int topk, cudaStream_t s) const override {
        if (g.fmt != this || u.fmt != this || g.cols != u.cols || g.rows != u.rows) return false;
        check_expert_bank("expert_gemm_gateup", g, rows, experts, capacity);
        tqllm_hip::q8::expert_gemm_gateup(g.p, g.aux, u.p, u.aux, x, y, rows, g.cols, counts, groups,
                                          capacity, experts, topk, s);
        return true;
    }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) const override {
        const int max_experts = check_matvec_bank("expert_matvec", m, rows);
        tqllm_hip::q8::expert_matvec(m.p, m.aux, x, y, rows, m.cols, max_experts, ids, n, topk,
                                     per_expert_input, s);
    }
    void expert_matvec2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                        int rows, const int * ids, int n, int topk, cudaStream_t s) const override {
        const int max_experts = check_paired_banks("expert_matvec2", a, b, rows);
        tqllm_hip::q8::expert_matvec2(a.p, a.aux, b.p, b.aux, x, ya, yb, rows, a.cols, max_experts, ids, n, topk, s);
    }
    void expert_matvec2_swiglu(const Mat & g, const Mat & u, const __half * x, __half * ax,
                               int rows, const int * ids, int n, int topk, cudaStream_t s) const override {
        const int max_experts = check_paired_banks("expert_matvec2_swiglu", g, u, rows);
        tqllm_hip::q8::expert_matvec2_swiglu(g.p, g.aux, u.p, u.aux, x, ax, rows, g.cols, max_experts,
                                             ids, n, topk, s);
    }
    void expert_matvec_dedup(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                             const int * dmap, int groups, cudaStream_t s) const override {
        const int max_experts = check_matvec_bank("expert_matvec_dedup", m, rows);
        tqllm_hip::q8::expert_matvec_dedup(m.p, m.aux, x, y, rows, m.cols, max_experts, dmap, groups, s);
    }
    void expert_matvec_dedup2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                              int rows, const int * dmap, int groups, cudaStream_t s) const override {
        const int max_experts = check_paired_banks("expert_matvec_dedup2", a, b, rows);
        tqllm_hip::q8::expert_matvec_dedup2(a.p, a.aux, b.p, b.aux, x, ya, yb, rows, a.cols, max_experts,
                                            dmap, groups, s);
    }
    void expert_matvec_dedup2_swiglu(const Mat & g, const Mat & u, const __half * x, __half * ax,
                                     int rows, const int * dmap, int groups, cudaStream_t s) const override {
        const int max_experts = check_paired_banks("expert_matvec_dedup2_swiglu", g, u, rows);
        tqllm_hip::q8::expert_matvec_dedup2_swiglu(g.p, g.aux, u.p, u.aux, x, ax, rows, g.cols, max_experts,
                                                   dmap, groups, s);
    }
};

// GGUF Q8_0 (type 8) loader: stores dense matrices directly in compact Q8E (34 B/32).
struct Q8_0Hip final : WeightFormat {
    const char * name() const override { return "Q8_0"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * expert_format() const override { return weight_format(kIdQ8e); }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        const WeightFormat * q8e = weight_format(kIdQ8e);
        if (!q8e) throw std::logic_error("Q8_0: Q8E format not registered");
        return q8e->load(raw, rows, cols, up, s);
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q8_0 is a loader; matrices run as Q8E");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q8_0 is a loader; matrices run as Q8E");
    }
};

}  // namespace

void register_i8h() {
    register_weight_format(kIdQ8e, std::make_unique<Q8eHip>());
    register_weight_format(GGML_Q8_0, std::make_unique<Q8_0Hip>());
}

}  // namespace tqllm::formats
