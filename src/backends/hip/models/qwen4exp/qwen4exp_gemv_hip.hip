// Native AMD ROCm/HIP wave32 FlashNext BF16 / F32 GEMV and fused decode HC GEMV kernels
// (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Every (row, token) sum keeps fixed lane/warp accumulation order independent of row-blocking factor R.
#include "hip_device.cuh"
#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

using tqllm_hip::kWave32Mask;
using tqllm_hip::load_bf16_8;
using tqllm_hip::shfl_xor;

__device__ __forceinline__ float f32_round_bf16(float f) {
    return __bfloat162float(__float2bfloat16_rn(f));
}

__device__ __forceinline__ void load_f32_round_bf16_8(const float * ptr, float (&out)[8]) {
    const float4 a = reinterpret_cast<const float4 *>(ptr)[0];
    const float4 b = reinterpret_cast<const float4 *>(ptr)[1];
    out[0] = f32_round_bf16(a.x);
    out[1] = f32_round_bf16(a.y);
    out[2] = f32_round_bf16(a.z);
    out[3] = f32_round_bf16(a.w);
    out[4] = f32_round_bf16(b.x);
    out[5] = f32_round_bf16(b.y);
    out[6] = f32_round_bf16(b.z);
    out[7] = f32_round_bf16(b.w);
}

template <int T>
__global__ void fn_gemv_bf16_multi_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const int nv = cols >> 3;
    float sum[T] = {};
    for (int v = lane; v < nv; v += 32) {
        float wv[8];
        load_bf16_8(w + int64_t(row) * cols + int64_t(v) * 8, wv);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float xv[8];
            load_f32_round_bf16_8(x + int64_t(t) * cols + int64_t(v) * 8, xv);
#pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] = fmaf(wv[k], xv[k], sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 16; d; d >>= 1) sum[t] += shfl_xor(kWave32Mask, sum[t], d);
        if (!lane) y[int64_t(t) * rows + row] = sum[t];
    }
}

template <int T>
__global__ void fn_gemv_bf16_short_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols,
                                     int tokens = T) {
    const bool tiled = tokens > T;
    const int rb = int(tiled ? blockIdx.y : blockIdx.x), t0 = tiled ? int(blockIdx.x) * T : 0;
    const int row = (rb * int(blockDim.x) + int(threadIdx.x)) >> 3, sub = int(threadIdx.x) & 7;
    const bool live = row < rows;
    x += int64_t(t0) * cols;
    y += int64_t(t0) * rows;
    const int nv = cols >> 3;
    float sum[T] = {};
    for (int v = sub; live && v < nv; v += 8) {
        float wv[8];
        load_bf16_8(w + int64_t(row) * cols + int64_t(v) * 8, wv);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int tt = min(t, tokens - 1 - t0);
            float xv[8];
            load_f32_round_bf16_8(x + int64_t(tt) * cols + int64_t(v) * 8, xv);
#pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] = fmaf(wv[k], xv[k], sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 4; d; d >>= 1) sum[t] += shfl_xor(kWave32Mask, sum[t], d);
        if (live && !sub && t0 + t < tokens) y[int64_t(t) * rows + row] = sum[t];
    }
}

// Block-per-R-rows BF16 GEMV (R in {1, 2, 4}, T in {1..8}; InBf16 selects FP32 vs pre-rounded BF16 input).
template <int R, int T, bool InBf16, bool TF = false>
__global__ void __launch_bounds__(256) fn_gemv_bf16_tiles_k(
    const __nv_bfloat16 * __restrict__ w, const void * __restrict__ x_raw, float * __restrict__ y,
    int rows, int cols, int tokens, int64_t ldy
) {
    const int row0 = int(TF ? blockIdx.y : blockIdx.x) * R;
    const int t0 = int(TF ? blockIdx.x : blockIdx.y) * T;
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int nv = cols >> 3;
    float sum[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
    for (int v = int(threadIdx.x); v < nv; v += int(blockDim.x)) {
        float xs[T][8];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int tt = min(t0 + t, tokens - 1);
            if constexpr (InBf16) {
                load_bf16_8(static_cast<const __nv_bfloat16 *>(x_raw) + int64_t(tt) * cols + int64_t(v) * 8, xs[t]);
            } else {
                load_f32_round_bf16_8(static_cast<const float *>(x_raw) + int64_t(tt) * cols + int64_t(v) * 8, xs[t]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float wv[8];
            load_bf16_8(w + int64_t(min(row0 + r, rows - 1)) * cols + int64_t(v) * 8, wv);
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] = fmaf(wv[k], xs[t][k], sum[r][t]);
        }
    }
    __shared__ float part[R * T][8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += shfl_xor(kWave32Mask, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    }
    __syncthreads();
    const int nwarps = int(blockDim.x) >> 5;
    for (int i = int(threadIdx.x); i < R * T; i += int(blockDim.x)) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows || t0 + t >= tokens) continue;
        float s = 0.f;
        for (int k = 0; k < nwarps; ++k) s += part[i][k];
        y[int64_t(t0 + t) * ldy + row0 + r] = s;
    }
}

struct SegPick {
    const __nv_bfloat16 * w;
    float * y;
    int64_t ld;
    int rows;
    int base_block;
};

template <int R>
__device__ __forceinline__ SegPick seg_pick(const GemvSegs & g) {
    SegPick p{g.w[0], g.y[0], g.ld[0], g.start[1] - g.start[0], 0};
    int base = (g.start[1] - g.start[0] + R - 1) / R;
#pragma unroll
    for (int s = 1; s < kGemvSegs; ++s) {
        if (s < g.n && int(blockIdx.x) >= base) {
            p = SegPick{g.w[s], g.y[s], g.ld[s], g.start[s + 1] - g.start[s], base};
            base += (g.start[s + 1] - g.start[s] + R - 1) / R;
        }
    }
    return p;
}

template <int R, int T>
__global__ void __launch_bounds__(256) fn_gemv_bf16_seg_rows_k(GemvSegs g, const float * __restrict__ x, int cols) {
    const SegPick sp = seg_pick<R>(g);
    const int rows = sp.rows, row0 = (int(blockIdx.x) - sp.base_block) * R;
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int nv = cols >> 3;
    float sum[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
    for (int v = int(threadIdx.x); v < nv; v += int(blockDim.x)) {
        float xs[T][8];
#pragma unroll
        for (int t = 0; t < T; ++t) load_f32_round_bf16_8(x + int64_t(t) * cols + int64_t(v) * 8, xs[t]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float wv[8];
            load_bf16_8(sp.w + int64_t(min(row0 + r, rows - 1)) * cols + int64_t(v) * 8, wv);
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] = fmaf(wv[k], xs[t][k], sum[r][t]);
        }
    }
    __shared__ float part[R * T][8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += shfl_xor(kWave32Mask, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    }
    __syncthreads();
    const int nwarps = int(blockDim.x) >> 5;
    for (int i = int(threadIdx.x); i < R * T; i += int(blockDim.x)) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows) continue;
        float s = 0.f;
        for (int k = 0; k < nwarps; ++k) s += part[i][k];
        sp.y[int64_t(t) * sp.ld + row0 + r] = s;
    }
}

template <int R, int T>
__global__ void __launch_bounds__(256) hc_down_inject_k(
    const __nv_bfloat16 * __restrict__ wd, const __nv_bfloat16 * __restrict__ wi,
    const __nv_bfloat16 * __restrict__ x, float * __restrict__ low, __nv_bfloat16 * __restrict__ lowb,
    float * __restrict__ inject, int low_rows, int streams, int cols, int c
) {
    const int nb0 = (low_rows + R - 1) / R, seg = int(blockIdx.x) >= nb0;
    const int rows = seg ? streams : low_rows, row0 = (seg ? int(blockIdx.x) - nb0 : int(blockIdx.x)) * R;
    const __nv_bfloat16 * w = seg ? wi : wd;
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int nv = cols >> 3;
    float sum[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) sum[r][t] = 0.f;
    for (int v = int(threadIdx.x); v < nv; v += int(blockDim.x)) {
        float xs[T][8];
#pragma unroll
        for (int t = 0; t < T; ++t) load_bf16_8(x + int64_t(t) * cols + int64_t(v) * 8, xs[t]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float wv[8];
            load_bf16_8(w + int64_t(min(row0 + r, rows - 1)) * cols + int64_t(v) * 8, wv);
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int k = 0; k < 8; ++k) sum[r][t] = fmaf(wv[k], xs[t][k], sum[r][t]);
        }
    }
    __shared__ float part[R * T][8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = sum[r][t];
            for (int d = 16; d; d >>= 1) s += shfl_xor(kWave32Mask, s, d);
            if (!lane) part[r * T + t][warp] = s;
        }
    }
    __syncthreads();
    const int nwarps = int(blockDim.x) >> 5;
    for (int i = int(threadIdx.x); i < R * T; i += int(blockDim.x)) {
        const int r = i / T, t = i % T;
        if (row0 + r >= rows) continue;
        float s = 0.f;
        for (int k = 0; k < nwarps; ++k) s += part[i][k];
        if (seg) {
            inject[int64_t(t) * streams + row0 + r] = s;
        } else {
            const int64_t at = int64_t(t) * low_rows + row0 + r;
            const float v = s / c;
            const float yv = v / (1.f + expf(-v));
            low[at] = yv;
            lowb[at] = __float2bfloat16_rn(yv);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) hc_up_mix_k(const __nv_bfloat16 * w, const float * x, const float * norm,
                                                   float * out, __half * outh, __nv_bfloat16 * outb, int h, int cols) {
    constexpr int c = 4;
    const int g = int(threadIdx.x) >> 3, sub = int(threadIdx.x) & 7, stream = g >> 3;
    const int j0 = int(blockIdx.x) * 8, row = stream * h + j0 + (g & 7);
    const int nv = cols >> 3;
    float sum[T] = {};
    for (int v = sub; v < nv; v += 8) {
        float wv[8];
        load_bf16_8(w + int64_t(row) * cols + int64_t(v) * 8, wv);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float xv[8];
            load_f32_round_bf16_8(x + int64_t(t) * cols + int64_t(v) * 8, xv);
#pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] = fmaf(wv[k], xv[k], sum[t]);
        }
    }
    __shared__ float lg[T][c][8];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 4; d; d >>= 1) sum[t] += shfl_xor(kWave32Mask, sum[t], d);
        if (!sub) lg[t][stream][g & 7] = sum[t];
    }
    __syncthreads();
    if (int(threadIdx.x) >= T * 8) return;
    const int t = int(threadIdx.x) >> 3, jj = int(threadIdx.x) & 7, j = j0 + jj;
    float acc = 0.f;
    for (int st = 0; st < c; ++st) {
        const int64_t at = (int64_t(t) * c + st) * h + j;
        const float gate = 1.f / (1.f + expf(-lg[t][st][jj]));
        acc = __fadd_rn(acc, __fmul_rn(norm[at], gate));
    }
    const float v = acc / c;
    const int64_t o = int64_t(t) * h + j;
    out[o] = v;
    if (outh) outh[o] = __float2half_rn(v);
    if (outb) outb[o] = __float2bfloat16_rn(v);
}

__global__ void __launch_bounds__(128) hc_up_mix_r4_k(const __nv_bfloat16 * w, const float * x, const float * norm,
                                                      float * out, __half * outh, __nv_bfloat16 * outb, int h, int cols) {
    constexpr int c = 4;
    const int g = int(threadIdx.x) >> 3, sub = int(threadIdx.x) & 7, stream = g >> 2;
    const int j0 = int(blockIdx.x) * 4, row = stream * h + j0 + (g & 3);
    const int nv = cols >> 3;
    float sum = 0.f;
    for (int v = sub; v < nv; v += 8) {
        float wv[8], xv[8];
        load_bf16_8(w + int64_t(row) * cols + int64_t(v) * 8, wv);
        load_f32_round_bf16_8(x + int64_t(v) * 8, xv);
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = fmaf(wv[k], xv[k], sum);
    }
    __shared__ float lg[c][4];
    for (int d = 4; d; d >>= 1) sum += shfl_xor(kWave32Mask, sum, d);
    if (!sub) lg[stream][g & 3] = sum;
    __syncthreads();
    if (int(threadIdx.x) >= 4) return;
    const int jj = int(threadIdx.x), j = j0 + jj;
    float acc = 0.f;
    for (int st = 0; st < c; ++st) {
        const int64_t at = int64_t(st) * h + j;
        const float gate = 1.f / (1.f + expf(-lg[st][jj]));
        acc = __fadd_rn(acc, __fmul_rn(norm[at], gate));
    }
    const float v = acc / c;
    out[j] = v;
    if (outh) outh[j] = __float2half_rn(v);
    if (outb) outb[j] = __float2bfloat16_rn(v);
}

template <int T>
__global__ void __launch_bounds__(256) fn_gemv_f32_k(
    const float * __restrict__ w, const float * __restrict__ w_extra, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, int tokens, int64_t ldy
) {
    __shared__ float red[8][T];
    const int r = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const float * wr = r < rows ? w + int64_t(r) * cols : w_extra;
    float acc[T] = {};
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (cols == 2048 && aligned16) {
        const float4 * wr4 = reinterpret_cast<const float4 *>(wr);
        const float4 w0 = wr4[tid], w1 = wr4[tid + 256];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tokens) {
                const float4 * xp = reinterpret_cast<const float4 *>(x + int64_t(t) * cols);
                const float4 x0 = xp[tid];
                acc[t] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w;
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tokens) {
                const float4 * xp = reinterpret_cast<const float4 *>(x + int64_t(t) * cols);
                const float4 x1 = xp[tid + 256];
                acc[t] += w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
            }
        }
    } else if ((cols & 3) == 0 && aligned16) {
        const float4 * wr4 = reinterpret_cast<const float4 *>(wr);
        for (int c = tid, c4 = cols >> 2; c < c4; c += 256) {
            const float4 wv = wr4[c];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t < tokens) {
                    const float4 xv = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[c];
                    acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const float wv = wr[c];
            for (int t = 0; t < T; ++t) {
                if (t < tokens) acc[t] += wv * x[int64_t(t) * cols + c];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        for (int d = 16; d; d >>= 1) v += shfl_xor(kWave32Mask, v, d);
        if (!lane) red[warp][t] = v;
    }
    __syncthreads();
    if (tid < T && tid < tokens) {
        float v = 0.f;
        for (int k = 0; k < 8; ++k) v += red[k][tid];
        y[int64_t(tid) * ldy + r] = v;
    }
}

inline bool is_few_rows(int rows, int cols) noexcept {
    return rows <= 16 || (rows <= 1024 && cols >= 1024);
}

inline int gemv_threads(int cols) noexcept {
    return std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
}

inline bool aligned16_pair(const void * a, const void * b) noexcept {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0u;
}

inline int normalize_rpb(int pin) noexcept {
    return pin >= 4 ? 4 : (pin >= 2 ? 2 : 1);
}

// Cap R <= 4 on wave32 RDNA to keep VGPR pressure spill-free across T = 1..8 (R never changes output bits).
int gemv_rows_per_block(int blocks_at_one_row, int tokens, int pin, int thr = 256) {
    if (pin > 0) return normalize_rpb(pin);
    const int need = tokens <= 2 ? 128 : 24 * 256 / thr;
    int r = 4;
    while (r > 1 && (blocks_at_one_row + r - 1) / r < need) r /= 2;
    return r;
}

int gemv_seg_blocks(const GemvSegs & g, int r) {
    int b = 0;
    for (int s = 0; s < g.n; ++s) b += (g.start[s + 1] - g.start[s] + r - 1) / r;
    return b;
}

template <class Fn>
void dispatch_tok8(int k, Fn && fn) {
    switch (k) {
        case 1: fn.template operator()<1>(); return;
        case 2: fn.template operator()<2>(); return;
        case 3: fn.template operator()<3>(); return;
        case 4: fn.template operator()<4>(); return;
        case 5: fn.template operator()<5>(); return;
        case 6: fn.template operator()<6>(); return;
        case 7: fn.template operator()<7>(); return;
        default: fn.template operator()<8>(); return;
    }
}

template <int R, bool InBf16>
void launch_tiles_by_t(int k, unsigned gx, unsigned gy, int thr, cudaStream_t s, const __nv_bfloat16 * w,
                       const void * x, float * y, int rows, int cols, int tokens, int64_t ldy) {
    const dim3 grid(gx, gy);
    dispatch_tok8(k, [&]<int T>() {
        fn_gemv_bf16_tiles_k<R, T, InBf16><<<grid, thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
    });
    tqllm_hip::check_launch("fn_gemv_bf16_tiles");
}

template <int R>
void launch_seg_by_t(int k, int blocks, int thr, cudaStream_t s, const GemvSegs & g, const float * x, int cols) {
    dispatch_tok8(k, [&]<int T>() {
        fn_gemv_bf16_seg_rows_k<R, T><<<unsigned(blocks), thr, 0, s>>>(g, x, cols);
    });
    tqllm_hip::check_launch("fn_gemv_bf16_seg");
}

template <int R>
void launch_down_inject_by_t(int k, unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * wd,
                             const __nv_bfloat16 * wi, const __nv_bfloat16 * x, float * low, __nv_bfloat16 * lowb,
                             float * inject, int lr, int st, int cols, int c) {
    dispatch_tok8(k, [&]<int T>() {
        hc_down_inject_k<R, T><<<g, thr, 0, s>>>(wd, wi, x, low, lowb, inject, lr, st, cols, c);
    });
    tqllm_hip::check_launch("hc_down_inject_bf16x");
}

void bf16_few_launch(int k, int rows, int cols, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x,
                     float * y, int64_t ldy, int pin) {
    const int r = gemv_rows_per_block(rows, k, pin, thr);
    const unsigned gx = unsigned((rows + r - 1) / r);
    if (r == 4) launch_tiles_by_t<4, false>(k, gx, 1u, thr, s, w, x, y, rows, cols, k, ldy);
    else if (r == 2) launch_tiles_by_t<2, false>(k, gx, 1u, thr, s, w, x, y, rows, cols, k, ldy);
    else launch_tiles_by_t<1, false>(k, unsigned(rows), 1u, thr, s, w, x, y, rows, cols, k, ldy);
}

bool bf16_tiles_one_launch(bool few, bool shrt, int tokens, int rows, int cols, int thr, cudaStream_t s,
                           const __nv_bfloat16 * w, const float * x, float * y, int64_t ldy, int pin) {
    if (tokens <= 8) return false;
    constexpr int T = 8;
    const unsigned tiles = unsigned((tokens + T - 1) / T);
    if (few) {
        int r = pin > 0 ? normalize_rpb(pin) : 4;
        while (pin <= 0 && r > 1 && int64_t((rows + r - 1) / r) * tiles < 24) r /= 2;
        const unsigned rb = unsigned((rows + r - 1) / r);
        if (rb > 65535u) return false;
        if (r == 4) fn_gemv_bf16_tiles_k<4, T, false, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        else if (r == 2) fn_gemv_bf16_tiles_k<2, T, false, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        else fn_gemv_bf16_tiles_k<1, T, false, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
        tqllm_hip::check_launch("fn_gemv_bf16_tiles_tf");
        return true;
    }
    if (shrt && ldy == rows) {
        const unsigned gy = unsigned((int64_t(rows) * 8 + 255) / 256);
        if (gy > 65535u) return false;
        fn_gemv_bf16_short_k<T><<<dim3(tiles, gy), 256, 0, s>>>(w, x, y, rows, cols, tokens);
        tqllm_hip::check_launch("fn_gemv_bf16_short_tiled");
        return true;
    }
    return false;
}

}  // namespace

void fn_gemv_bf16_tokens(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens,
                         cudaStream_t s, int rpb) {
    if (rows <= 0 || cols <= 0 || (cols % 8) != 0 || tokens <= 0 || !w || !x || !y || !aligned16_pair(w, x)) {
        throw std::invalid_argument("Flash-Next bf16 gemv: invalid shape, alignment, or pointer");
    }
    const int warps = 8, blocks = (rows + warps - 1) / warps;
    const bool few = is_few_rows(rows, cols);
    const bool shrt = !few && cols <= 512 && rows >= 2048;
    const int thr = gemv_threads(cols);
    if (bf16_tiles_one_launch(few, shrt, tokens, rows, cols, thr, s, w, x, y, int64_t(rows), rpb)) return;
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int k = std::min(8, tokens - t0);
        const float * xt = x + int64_t(t0) * cols;
        float * yt = y + int64_t(t0) * rows;
        if (few) {
            bf16_few_launch(k, rows, cols, thr, s, w, xt, yt, int64_t(rows), rpb);
        } else if (shrt) {
            const unsigned g = unsigned((int64_t(rows) * 8 + 255) / 256);
            dispatch_tok8(k, [&]<int T>() {
                fn_gemv_bf16_short_k<T><<<g, 256, 0, s>>>(w, xt, yt, rows, cols);
            });
            tqllm_hip::check_launch("fn_gemv_bf16_short");
        } else {
            dispatch_tok8(k, [&]<int T>() {
                fn_gemv_bf16_multi_k<T><<<unsigned(blocks), warps * 32, 0, s>>>(w, xt, yt, rows, cols);
            });
            tqllm_hip::check_launch("fn_gemv_bf16_multi");
        }
    }
}

bool fn_gemv_bf16x_tokens(const __nv_bfloat16 * w, const __nv_bfloat16 * xb, float * y, int rows, int cols, int tokens,
                          cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || (cols % 8) != 0 || tokens <= 0 || tokens > 8 || !w || !xb || !y ||
        !is_few_rows(rows, cols) || !aligned16_pair(w, xb)) {
        return false;
    }
    const int thr = gemv_threads(cols);
    const int r = std::max(1, gemv_rows_per_block(rows, tokens, 0, thr) / 2);  // r in {1, 2}
    const unsigned g = unsigned((rows + r - 1) / r);
    if (r == 2) launch_tiles_by_t<2, true>(tokens, g, 1u, thr, s, w, xb, y, rows, cols, tokens, int64_t(rows));
    else launch_tiles_by_t<1, true>(tokens, g, 1u, thr, s, w, xb, y, rows, cols, tokens, int64_t(rows));
    return true;
}

void fn_gemv_bf16_tokens_ld(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens,
                            int64_t ldy, cudaStream_t s, int rpb) {
    if (rows <= 0 || cols <= 0 || (cols % 8) != 0 || tokens <= 0 || ldy < rows || !w || !x || !y || !aligned16_pair(w, x)) {
        throw std::invalid_argument("Flash-Next bf16 strided gemv: invalid shape, alignment, or pointer");
    }
    if (!is_few_rows(rows, cols)) {
        throw std::invalid_argument("Flash-Next bf16 strided gemv: rows take the warp-per-row path");
    }
    const int thr = gemv_threads(cols);
    if (bf16_tiles_one_launch(true, false, tokens, rows, cols, thr, s, w, x, y, ldy, rpb)) return;
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int k = std::min(8, tokens - t0);
        const float * xt = x + int64_t(t0) * cols;
        float * yt = y + int64_t(t0) * ldy;
        bf16_few_launch(k, rows, cols, thr, s, w, xt, yt, ldy, rpb);
    }
}

void fn_gemv_bf16_chunk_bx(const __nv_bfloat16 * w, const __nv_bfloat16 * x, float * y, int rows, int cols, int tokens,
                           int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || (cols % 8) != 0 || tokens <= 0 || ldy < rows || !w || !x || !y || !aligned16_pair(w, x)) {
        throw std::invalid_argument("Flash-Next bf16 chunk gemv: invalid shape, alignment, or pointer");
    }
    if (!is_few_rows(rows, cols)) {
        throw std::invalid_argument("Flash-Next bf16 chunk gemv: rows take the warp-per-row path");
    }
    const int thr = gemv_threads(cols);
    constexpr int T = 8;
    const unsigned tiles = unsigned((tokens + T - 1) / T);
    if (tiles > 65535u) {
        throw std::invalid_argument("Flash-Next bf16 chunk gemv: token tiles exceed grid.y limit");
    }
    if (rows >= 4) {
        fn_gemv_bf16_tiles_k<4, T, true><<<dim3(unsigned((rows + 3) / 4), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
    } else {
        fn_gemv_bf16_tiles_k<1, T, true><<<dim3(unsigned(rows), tiles), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy);
    }
    tqllm_hip::check_launch("fn_gemv_bf16_chunk_bx");
}

void fn_gemv_bf16_segments(const GemvSegs & g, const float * x, int cols, int tokens, cudaStream_t s, int rpb) {
    if (g.n <= 0 || g.n > kGemvSegs || cols <= 0 || (cols % 8) != 0 || tokens <= 0 || tokens > 8 || !x ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0u || g.start[0] != 0) {
        throw std::invalid_argument("bf16 gemv segments: invalid shape or alignment");
    }
    for (int i = 0; i < g.n; ++i) {
        const int seg_rows = g.start[i + 1] - g.start[i];
        if (seg_rows <= 0 || !g.w[i] || !g.y[i] || g.ld[i] < seg_rows ||
            (reinterpret_cast<uintptr_t>(g.w[i]) & 15u) != 0u) {
            throw std::invalid_argument("bf16 gemv segments: invalid segment descriptor");
        }
    }
    const int thr = gemv_threads(cols);
    const int total = g.start[g.n];
    const int r = gemv_rows_per_block(total, tokens, rpb, thr);
    if (r == 4) launch_seg_by_t<4>(tokens, gemv_seg_blocks(g, 4), thr, s, g, x, cols);
    else if (r == 2) launch_seg_by_t<2>(tokens, gemv_seg_blocks(g, 2), thr, s, g, x, cols);
    else launch_seg_by_t<1>(tokens, total, thr, s, g, x, cols);
}

void fn_gemv_f32_tokens_ld(const float * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy,
                           cudaStream_t s, const float * w_extra) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || ldy < rows + (w_extra ? 1 : 0) || !w || !x || !y) {
        throw std::invalid_argument("Flash-Next f32 gemv: invalid shape or pointer");
    }
    const unsigned blocks = unsigned(rows + (w_extra ? 1 : 0));
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int n = std::min(8, tokens - t0);
        const float * xt = x + int64_t(t0) * cols;
        float * yt = y + int64_t(t0) * ldy;
        dispatch_tok8(n, [&]<int T>() {
            fn_gemv_f32_k<T><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy);
        });
        tqllm_hip::check_launch("fn_gemv_f32_tokens_ld");
    }
}

void fn_gemv_f32_tokens(const float * w, const float * x, float * y, int rows, int cols, int tokens, cudaStream_t s) {
    fn_gemv_f32_tokens_ld(w, x, y, rows, cols, tokens, rows, s);
}

bool hc_down_inject_bf16x(const __nv_bfloat16 * wd, const __nv_bfloat16 * wi, const __nv_bfloat16 * xb, float * low,
                          __nv_bfloat16 * lowb, float * inject, int low_rows, int streams, int cols, int tokens,
                          int c, cudaStream_t s) {
    if (!wd || !wi || !xb || !low || !lowb || !inject || low_rows <= 0 || streams <= 0 || c <= 0 ||
        cols <= 0 || (cols % 8) != 0 || tokens <= 0 || tokens > 8 ||
        !is_few_rows(low_rows, cols) || !is_few_rows(streams, cols) ||
        !aligned16_pair(wd, xb) || (reinterpret_cast<uintptr_t>(wi) & 15u) != 0u) {
        return false;
    }
    const int thr = gemv_threads(cols);
    const int r = std::max(1, gemv_rows_per_block(low_rows, tokens, 0, thr) / 2);  // r in {1, 2}
    const unsigned g = unsigned((low_rows + r - 1) / r + (streams + r - 1) / r);
    if (r == 2) launch_down_inject_by_t<2>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c);
    else launch_down_inject_by_t<1>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c);
    return true;
}

bool hc_up_mix_bf16(const __nv_bfloat16 * w, const float * low, const float * norm, float * mixed, __half * mixed_h,
                    __nv_bfloat16 * mixed_b, int h, int c, int low_rows, int tokens, cudaStream_t s) {
    const int rows = h * c;
    if (!w || !low || !norm || !mixed || c != 4 || h <= 0 || (h % 8) != 0 || low_rows <= 0 || (low_rows % 8) != 0 ||
        low_rows > 512 || rows < 2048 || tokens <= 0 || tokens > 8 || !aligned16_pair(w, low)) {
        return false;
    }
    if (tokens == 1) {
        hc_up_mix_r4_k<<<unsigned(h / 4), 128, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows);
    } else {
        const unsigned g = unsigned(h / 8);
        dispatch_tok8(tokens, [&]<int T>() {
            hc_up_mix_k<T><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows);
        });
    }
    tqllm_hip::check_launch("hc_up_mix_bf16");
    return true;
}

}  // namespace tqllm_cuda
