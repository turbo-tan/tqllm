#include "common.cuh"
#include "quant_kernels.cuh"
#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {

static __device__ __forceinline__ void i8h_unpack16(const int4 & wv, float wf[16]) {
    const int32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t v = w[i];
        wf[4 * i + 0] = float(int8_t(v & 0xFF));
        wf[4 * i + 1] = float(int8_t((v >> 8) & 0xFF));
        wf[4 * i + 2] = float(int8_t((v >> 16) & 0xFF));
        wf[4 * i + 3] = float(int8_t(v >> 24));
    }
}

static __device__ __forceinline__ float i8h_dot16_f(const float wf[16], const uint4 & x0, const uint4 & x1) {
    const __half2 * hx0 = reinterpret_cast<const __half2 *>(&x0);
    const __half2 * hx1 = reinterpret_cast<const __half2 *>(&x1);
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h0 = i < 2 ? hx0[2 * i] : hx1[2 * (i - 2)];
        const __half2 h1 = i < 2 ? hx0[2 * i + 1] : hx1[2 * (i - 2) + 1];
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        d0 = fmaf(wf[4 * i + 0], f0.x, d0);
        d1 = fmaf(wf[4 * i + 1], f0.y, d1);
        d0 = fmaf(wf[4 * i + 2], f1.x, d0);
        d1 = fmaf(wf[4 * i + 3], f1.y, d1);
    }
    return d0 + d1;
}

template <int N, bool ONE_ROW>
__global__ void __launch_bounds__(128) i8h_matvec_fast_k(const int8_t * __restrict__ w8, const __half * __restrict__ sc,
                                                         const __half * __restrict__ xh, float * __restrict__ y,
                                                         int rows, int k, int64_t ldy) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = ONE_ROW ? blockIdx.x : blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const int ng = k >> 4;
    const int4 * wr = reinterpret_cast<const int4 *>(w8 + int64_t(r) * k);
    const __half * sr = sc + int64_t(r) * ng;
    const int step = ONE_ROW ? 128 : 32;
    const int g0 = ONE_ROW ? tid : lane;
    float acc[N] = {};
    for (int g = g0; g < ng; g += step) {
        float wf[16];
        i8h_unpack16(__ldg(wr + g), wf);
        const float s = __half2float(__ldg(sr + g));
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + (g << 4));
            acc[t] = fmaf(s, i8h_dot16_f(wf, __ldg(xp), __ldg(xp + 1)), acc[t]);
        }
    }
    if constexpr (ONE_ROW) {
        __shared__ float red[4][N];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float v = acc[t];
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (!lane) red[warp][t] = v;
        }
        __syncthreads();
        if (tid < N) {
            y[int64_t(tid) * ldy + r] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        }
    } else {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float v = acc[t];
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (!lane) y[int64_t(t) * ldy + r] = v;
        }
    }
}

// Multi-row-per-warp exact FP32 wide matvec (ncols > 8, !ONE_ROW): each warp computes R rows x B columns
// simultaneously, sharing each xh load and __half22float2 conversion across all R rows (R-fold fewer xh loads
// and HADD2.F32 conversions, zero SMEM, zero __syncthreads()). blockIdx.x is the column tile and blockIdx.y is
// the row block so tiles sharing weight rows hit L2. Bit-identical per (row, col) to i8h_matvec_fast_k.
template <int R, int B>
__global__ void __launch_bounds__(128) i8h_matvec_fast_mr_k(const int8_t * __restrict__ w8, const __half * __restrict__ sc,
                                                               const __half * __restrict__ xh, float * __restrict__ y,
                                                               int rows, int k, int ncols, int64_t ldy) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int(blockIdx.y) * 4 + warp) * R;
    const int t0 = int(blockIdx.x) * B;
    if (r0 >= rows || t0 >= ncols) return;
    const int nt = min(B, ncols - t0);
    const int ng = k >> 4;
    const int4 * wr0 = reinterpret_cast<const int4 *>(w8 + int64_t(r0) * k);
    const __half * sr0 = sc + int64_t(r0) * ng;
    const int max_u = rows - 1 - r0;
    float acc[R][B];
#pragma unroll
    for (int u = 0; u < R; ++u)
#pragma unroll
        for (int t = 0; t < B; ++t) acc[u][t] = 0.f;
    for (int g = lane; g < ng; g += 32) {
        float wf[R][16];
        float s[R];
#pragma unroll
        for (int u = 0; u < R; ++u) {
            const int64_t ro = int64_t(min(u, max_u)) * ng + g;
            i8h_unpack16(__ldg(wr0 + ro), wf[u]);
            s[u] = __half2float(__ldg(sr0 + ro));
        }
        const int off = g << 4;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(min(t0 + t, ncols - 1)) * k + off);
            const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            const __half2 * hx0 = reinterpret_cast<const __half2 *>(&x0);
            const __half2 * hx1 = reinterpret_cast<const __half2 *>(&x1);
            float d0[R], d1[R];
#pragma unroll
            for (int u = 0; u < R; ++u) { d0[u] = 0.f; d1[u] = 0.f; }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __half22float2(i < 2 ? hx0[2 * i] : hx1[2 * (i - 2)]);
                const float2 f1 = __half22float2(i < 2 ? hx0[2 * i + 1] : hx1[2 * (i - 2) + 1]);
#pragma unroll
                for (int u = 0; u < R; ++u) {
                    d0[u] = fmaf(wf[u][4 * i + 0], f0.x, d0[u]);
                    d1[u] = fmaf(wf[u][4 * i + 1], f0.y, d1[u]);
                    d0[u] = fmaf(wf[u][4 * i + 2], f1.x, d0[u]);
                    d1[u] = fmaf(wf[u][4 * i + 3], f1.y, d1[u]);
                }
            }
#pragma unroll
            for (int u = 0; u < R; ++u) acc[u][t] = fmaf(s[u], d0[u] + d1[u], acc[u][t]);
        }
    }
#pragma unroll
    for (int u = 0; u < R; ++u) {
        if (r0 + u < rows) {
#pragma unroll
            for (int t = 0; t < B; ++t) {
                float v = acc[u][t];
                for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                if (!lane && t < nt) y[int64_t(t0 + t) * ldy + r0 + u] = v;
            }
        }
    }
}

template <int B>
__global__ void __launch_bounds__(128) i8h_matvec_fast_wide_1row_k(const int8_t * __restrict__ w8, const __half * __restrict__ sc,
                                                                   const __half * __restrict__ xh, float * __restrict__ y,
                                                                   int rows, int k, int ncols, int64_t ldy) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = int(blockIdx.y);
    const int t0 = int(blockIdx.x) * B;
    if (r >= rows || t0 >= ncols) return;
    const int nt = min(B, ncols - t0);
    const int ng = k >> 4;
    const int4 * wr = reinterpret_cast<const int4 *>(w8 + int64_t(r) * k);
    const __half * sr = sc + int64_t(r) * ng;
    float acc[B] = {};
    for (int g = tid; g < ng; g += 128) {
        float wf[16];
        i8h_unpack16(__ldg(wr + g), wf);
        const float s = __half2float(__ldg(sr + g));
        const int off = g << 4;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(min(t0 + t, ncols - 1)) * k + off);
            acc[t] = fmaf(s, i8h_dot16_f(wf, __ldg(xp), __ldg(xp + 1)), acc[t]);
        }
    }
    __shared__ float red[4][B];
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float v = acc[t];
        for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (!lane) red[warp][t] = v;
    }
    __syncthreads();
    if (tid < nt) {
        y[int64_t(t0 + tid) * ldy + r] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
    }
}

static void launch_i8h_fast(const int8_t * w8, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                            cudaStream_t s, int ldy) {
    if (k % 64) throw std::invalid_argument("i8h_matvec_fast: k must be a multiple of 64");
    if (ncols < 1) throw std::invalid_argument("i8h_matvec_fast: ncols must be >= 1");
    const int64_t ld = ldy ? ldy : rows;
    const bool one_row = (rows < 1024 && k >= 4096) || rows < 256;
    if (!one_row && rows >= 512 && ncols >= 3) {
        constexpr int R = 4;
        const int grid_r = (rows + 4 * R - 1) / (4 * R);
        if (grid_r <= 65535) {
            if (ncols > 8) {
                constexpr int B = 8;
                const unsigned tiles = unsigned((ncols + B - 1) / B);
                i8h_matvec_fast_mr_k<R, B><<<dim3(tiles, unsigned(grid_r)), 128, 0, s>>>(w8, sc, xh, y, rows, k, ncols, ld);
                return;
            }
            auto launch_mr = [&](auto tag) {
                constexpr int B = decltype(tag)::value;
                i8h_matvec_fast_mr_k<R, B><<<dim3(1u, unsigned(grid_r)), 128, 0, s>>>(w8, sc, xh, y, rows, k, ncols, ld);
            };
            switch (ncols) {
                case 3: launch_mr(std::integral_constant<int, 3>{}); return;
                case 4: launch_mr(std::integral_constant<int, 4>{}); return;
                case 5: launch_mr(std::integral_constant<int, 5>{}); return;
                case 6: launch_mr(std::integral_constant<int, 6>{}); return;
                case 7: launch_mr(std::integral_constant<int, 7>{}); return;
                case 8: launch_mr(std::integral_constant<int, 8>{}); return;
            }
        }
    }
    if (ncols > 8) {
        if (one_row && rows <= 65535) {
            constexpr int B = 8;
            const unsigned tiles = unsigned((ncols + B - 1) / B);
            i8h_matvec_fast_wide_1row_k<B><<<dim3(tiles, unsigned(rows)), 128, 0, s>>>(w8, sc, xh, y, rows, k, ncols, ld);
            return;
        }
        if (!one_row) {
            constexpr int R = 4, B = 8;
            const int grid_r = (rows + 4 * R - 1) / (4 * R);
            if (grid_r <= 65535) {
                const unsigned tiles = unsigned((ncols + B - 1) / B);
                i8h_matvec_fast_mr_k<R, B><<<dim3(tiles, unsigned(grid_r)), 128, 0, s>>>(w8, sc, xh, y, rows, k, ncols, ld);
                return;
            }
        }
    }
    const int grid = one_row ? rows : (rows + 3) / 4;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        const __half * xc = xh + int64_t(c0) * k;
        float * yc = y + int64_t(c0) * ld;
        auto launch = [&](auto tag) {
            constexpr int N = decltype(tag)::value;
            if (one_row) i8h_matvec_fast_k<N, true><<<grid, 128, 0, s>>>(w8, sc, xc, yc, rows, k, ld);
            else i8h_matvec_fast_k<N, false><<<grid, 128, 0, s>>>(w8, sc, xc, yc, rows, k, ld);
        };
        switch (nc) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
        }
    }
}

void i8h_matvec_fast_ld(const int8_t * w8, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                        cudaStream_t s, int ldy) {
    launch_i8h_fast(w8, sc, xh, y, rows, k, ncols, s, ldy);
}

void i8h_matvec_fast(const int8_t * w8, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                     cudaStream_t s) {
    launch_i8h_fast(w8, sc, xh, y, rows, k, ncols, s, 0);
}

static __device__ __forceinline__ float i8h_dot16_raw(const int4 & wv, const uint4 & x0, const uint4 & x1) {
    const int32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
    const __half2 * hx0 = reinterpret_cast<const __half2 *>(&x0);
    const __half2 * hx1 = reinterpret_cast<const __half2 *>(&x1);
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t v = w[i];
        const __half2 h0 = i < 2 ? hx0[2 * i] : hx1[2 * (i - 2)];
        const __half2 h1 = i < 2 ? hx0[2 * i + 1] : hx1[2 * (i - 2) + 1];
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        d0 = fmaf(float(int8_t(v & 0xFF)), f0.x, d0);
        d1 = fmaf(float(int8_t((v >> 8) & 0xFF)), f0.y, d1);
        d0 = fmaf(float(int8_t((v >> 16) & 0xFF)), f1.x, d0);
        d1 = fmaf(float(int8_t(v >> 24)), f1.y, d1);
    }
    return d0 + d1;
}

template <int N, bool ONE_ROW>
__global__ void __launch_bounds__(ONE_ROW ? 64 : 128) i8h_gate_up_swiglu_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ sg,
    const int8_t * __restrict__ wu, const __half * __restrict__ su,
    const __half * __restrict__ xh, float * __restrict__ y, __half * __restrict__ yh,
    int rows, int k) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = ONE_ROW ? blockIdx.x : blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const int ng = k >> 4;
    const int4 * wrg = reinterpret_cast<const int4 *>(wg + int64_t(r) * k);
    const int4 * wru = reinterpret_cast<const int4 *>(wu + int64_t(r) * k);
    const __half * srg = sg + int64_t(r) * ng;
    const __half * sru = su + int64_t(r) * ng;
    const int step = ONE_ROW ? 64 : 32;
    const int g0 = ONE_ROW ? tid : lane;
    float ag[N] = {}, au[N] = {};
    for (int g = g0; g < ng; g += step) {
        const int4 wvg = __ldg(wrg + g);
        const float scg = __half2float(__ldg(srg + g));
        const int4 wvu = __ldg(wru + g);
        const float scu = __half2float(__ldg(sru + g));
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + (g << 4));
            const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            ag[t] = fmaf(scg, i8h_dot16_raw(wvg, x0, x1), ag[t]);
            au[t] = fmaf(scu, i8h_dot16_raw(wvu, x0, x1), au[t]);
        }
    }
    if constexpr (ONE_ROW) {
        __shared__ float rg[2][N], ru[2][N];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float vg = ag[t], vu = au[t];
            for (int d = 16; d; d >>= 1) {
                vg += __shfl_xor_sync(0xffffffffu, vg, d);
                vu += __shfl_xor_sync(0xffffffffu, vu, d);
            }
            if (!lane) { rg[warp][t] = vg; ru[warp][t] = vu; }
        }
        __syncthreads();
        if (tid < N) {
            const float vg = rg[0][tid] + rg[1][tid], vu = ru[0][tid] + ru[1][tid];
            const float v = (vg / (1.f + expf(-vg))) * vu;
            const int64_t idx = int64_t(tid) * rows + r;
            y[idx] = v;
            if (yh) yh[idx] = __float2half(v);
        }
    } else {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float vg = ag[t], vu = au[t];
            for (int d = 16; d; d >>= 1) {
                vg += __shfl_xor_sync(0xffffffffu, vg, d);
                vu += __shfl_xor_sync(0xffffffffu, vu, d);
            }
            if (!lane) {
                const float v = (vg / (1.f + expf(-vg))) * vu;
                const int64_t idx = int64_t(t) * rows + r;
                y[idx] = v;
                if (yh) yh[idx] = __float2half(v);
            }
        }
    }
}

template <int R, int N>
__global__ void __launch_bounds__(128) i8h_gate_up_swiglu_mr_k(
    const int8_t * __restrict__ wg, const __half * __restrict__ sg,
    const int8_t * __restrict__ wu, const __half * __restrict__ su,
    const __half * __restrict__ xh, float * __restrict__ y, __half * __restrict__ yh,
    int rows, int k) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int(blockIdx.x) * 4 + warp) * R;
    if (r0 >= rows) return;
    const int ng = k >> 4;
    const int4 * wrg0 = reinterpret_cast<const int4 *>(wg + int64_t(r0) * k);
    const int4 * wru0 = reinterpret_cast<const int4 *>(wu + int64_t(r0) * k);
    const __half * srg0 = sg + int64_t(r0) * ng;
    const __half * sru0 = su + int64_t(r0) * ng;
    const int max_u = rows - 1 - r0;
    float ag[R][N], au[R][N];
#pragma unroll
    for (int u = 0; u < R; ++u)
#pragma unroll
        for (int t = 0; t < N; ++t) { ag[u][t] = 0.f; au[u][t] = 0.f; }
    for (int g = lane; g < ng; g += 32) {
        float wfg[R][16], wfu[R][16];
        float scg[R], scu[R];
#pragma unroll
        for (int u = 0; u < R; ++u) {
            const int64_t ro = int64_t(min(u, max_u)) * ng + g;
            i8h_unpack16(__ldg(wrg0 + ro), wfg[u]);
            scg[u] = __half2float(__ldg(srg0 + ro));
            i8h_unpack16(__ldg(wru0 + ro), wfu[u]);
            scu[u] = __half2float(__ldg(sru0 + ro));
        }
        const int off = g << 4;
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + off);
            const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            const __half2 * hx0 = reinterpret_cast<const __half2 *>(&x0);
            const __half2 * hx1 = reinterpret_cast<const __half2 *>(&x1);
            float dg0[R], dg1[R], du0[R], du1[R];
#pragma unroll
            for (int u = 0; u < R; ++u) { dg0[u] = 0.f; dg1[u] = 0.f; du0[u] = 0.f; du1[u] = 0.f; }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __half22float2(i < 2 ? hx0[2 * i] : hx1[2 * (i - 2)]);
                const float2 f1 = __half22float2(i < 2 ? hx0[2 * i + 1] : hx1[2 * (i - 2) + 1]);
#pragma unroll
                for (int u = 0; u < R; ++u) {
                    dg0[u] = fmaf(wfg[u][4 * i + 0], f0.x, dg0[u]);
                    dg1[u] = fmaf(wfg[u][4 * i + 1], f0.y, dg1[u]);
                    dg0[u] = fmaf(wfg[u][4 * i + 2], f1.x, dg0[u]);
                    dg1[u] = fmaf(wfg[u][4 * i + 3], f1.y, dg1[u]);
                    du0[u] = fmaf(wfu[u][4 * i + 0], f0.x, du0[u]);
                    du1[u] = fmaf(wfu[u][4 * i + 1], f0.y, du1[u]);
                    du0[u] = fmaf(wfu[u][4 * i + 2], f1.x, du0[u]);
                    du1[u] = fmaf(wfu[u][4 * i + 3], f1.y, du1[u]);
                }
            }
#pragma unroll
            for (int u = 0; u < R; ++u) {
                ag[u][t] = fmaf(scg[u], dg0[u] + dg1[u], ag[u][t]);
                au[u][t] = fmaf(scu[u], du0[u] + du1[u], au[u][t]);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < R; ++u) {
        if (r0 + u < rows) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
                float vg = ag[u][t], vu = au[u][t];
                for (int d = 16; d; d >>= 1) {
                    vg += __shfl_xor_sync(0xffffffffu, vg, d);
                    vu += __shfl_xor_sync(0xffffffffu, vu, d);
                }
                if (!lane) {
                    const float v = (vg / (1.f + expf(-vg))) * vu;
                    const int64_t idx = int64_t(t) * rows + r0 + u;
                    y[idx] = v;
                    if (yh) yh[idx] = __float2half(v);
                }
            }
        }
    }
}

void i8h_gate_up_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                        float * y, __half * yh, int rows, int k, int ncols, cudaStream_t s) {
    if (k % 64) throw std::invalid_argument("i8h_gate_up_swiglu: k must be a multiple of 64");
    if (ncols < 1) throw std::invalid_argument("i8h_gate_up_swiglu: ncols must be >= 1");
    const bool one_row = rows < 1024;
    for (int c0 = 0; c0 < ncols;) {
        const int rem = ncols - c0;
        const int nc = (one_row && (rem == 12 || rem >= 16)) ? (rem == 12 ? 12 : 16) : std::min(8, rem);
        const __half * xc = xh + int64_t(c0) * k;
        float * yc = y + int64_t(c0) * rows;
        __half * yhc = yh ? yh + int64_t(c0) * rows : nullptr;
        c0 += nc;
        if (!one_row && nc >= 3) {
            constexpr int R = 2;
            const int grid_r = (rows + 4 * R - 1) / (4 * R);
            auto launch_mr = [&](auto tag) {
                constexpr int N = decltype(tag)::value;
                i8h_gate_up_swiglu_mr_k<R, N><<<grid_r, 128, 0, s>>>(wg, sg, wu, su, xc, yc, yhc, rows, k);
            };
            switch (nc) {
                case 3: launch_mr(std::integral_constant<int, 3>{}); continue;
                case 4: launch_mr(std::integral_constant<int, 4>{}); continue;
                case 5: launch_mr(std::integral_constant<int, 5>{}); continue;
                case 6: launch_mr(std::integral_constant<int, 6>{}); continue;
                case 7: launch_mr(std::integral_constant<int, 7>{}); continue;
                case 8: launch_mr(std::integral_constant<int, 8>{}); continue;
            }
        }
        const int grid = one_row ? rows : (rows + 3) / 4;
        auto launch = [&](auto tag) {
            constexpr int N = decltype(tag)::value;
            if (one_row) i8h_gate_up_swiglu_k<N, true><<<grid, 64, 0, s>>>(wg, sg, wu, su, xc, yc, yhc, rows, k);
            else i8h_gate_up_swiglu_k<N, false><<<grid, 128, 0, s>>>(wg, sg, wu, su, xc, yc, yhc, rows, k);
        };
        switch (nc) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
            case 12: launch(std::integral_constant<int, 12>{}); break;
            case 16: launch(std::integral_constant<int, 16>{}); break;
        }
    }
}

template <int N>
__global__ void __launch_bounds__(128, N > 8 ? 4 : 6) i8h_matvec_fast_split_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    __half * __restrict__ lowh, float * __restrict__ inject, int lr, int streams, int k) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = blockIdx.x, rows = lr + streams;
    if (r >= rows) return;
    const int ng = k >> 4;
    const int4 * wr = reinterpret_cast<const int4 *>(w8 + int64_t(r) * k);
    const __half * sr = sc + int64_t(r) * ng;
    float acc[N] = {};
    int4 wcur = tid < ng ? __ldg(wr + tid) : make_int4(0, 0, 0, 0);
    __half scur = tid < ng ? __ldg(sr + tid) : __half(0);
    for (int g = tid; g < ng; g += 128) {
        const int gn = g + 128;
        const int4 wnext = gn < ng ? __ldg(wr + gn) : make_int4(0, 0, 0, 0);
        const __half snext = gn < ng ? __ldg(sr + gn) : __half(0);
        float wf[16];
        i8h_unpack16(wcur, wf);
        const float s = __half2float(scur);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + (g << 4));
            acc[t] = fmaf(s, i8h_dot16_f(wf, __ldg(xp), __ldg(xp + 1)), acc[t]);
        }
        wcur = wnext;
        scur = snext;
    }
    __shared__ float red[4][N];
#pragma unroll
    for (int t = 0; t < N; ++t) {
        float v = acc[t];
        for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (!lane) red[warp][t] = v;
    }
    __syncthreads();
    if (tid < N) {
        const float v = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        if (r < lr) {
            const float x = v / streams;
            lowh[int64_t(tid) * lr + r] = __float2half_rn(x / (1.f + expf(-x)));
        } else {
            inject[int64_t(tid) * streams + (r - lr)] = v;
        }
    }
}

void i8h_matvec_fast_split(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                           int lr, int streams, int k, int ncols, cudaStream_t s) {
    if (k % 64) throw std::invalid_argument("i8h_matvec_fast_split: k must be a multiple of 64");
    if (ncols < 1) throw std::invalid_argument("i8h_matvec_fast_split: ncols must be >= 1");
    const int grid = lr + streams;
    for (int c0 = 0; c0 < ncols;) {
        const int rem = ncols - c0;
        const int nc = (rem == 12 || rem >= 16) ? (rem == 12 ? 12 : 16) : std::min(8, rem);
        const __half * xc = xh + int64_t(c0) * k;
        __half * lc = lowh + int64_t(c0) * lr;
        float * ic = inject + int64_t(c0) * streams;
        c0 += nc;
        switch (nc) {
            case 1: i8h_matvec_fast_split_k<1><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 2: i8h_matvec_fast_split_k<2><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 3: i8h_matvec_fast_split_k<3><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 4: i8h_matvec_fast_split_k<4><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 5: i8h_matvec_fast_split_k<5><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 6: i8h_matvec_fast_split_k<6><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 7: i8h_matvec_fast_split_k<7><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 8: i8h_matvec_fast_split_k<8><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 12: i8h_matvec_fast_split_k<12><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
            case 16: i8h_matvec_fast_split_k<16><<<grid, 128, 0, s>>>(w8, sc, xc, lc, ic, lr, streams, k); break;
        }
    }
}

template <int N, bool ONE_ROW>
__global__ void __launch_bounds__(128) i8h_matvec_fast_pair_k(
    const int8_t * __restrict__ wa, const __half * __restrict__ sa,
    const int8_t * __restrict__ wb, const __half * __restrict__ sb,
    const __half * __restrict__ xh, float * __restrict__ ya, float * __restrict__ yb, int rows, int k) {
    const int8_t * w8 = blockIdx.y ? wb : wa;
    const __half * sc = blockIdx.y ? sb : sa;
    float * y = blockIdx.y ? yb : ya;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = ONE_ROW ? blockIdx.x : blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const int ng = k >> 4;
    const int4 * wr = reinterpret_cast<const int4 *>(w8 + int64_t(r) * k);
    const __half * sr = sc + int64_t(r) * ng;
    const int step = ONE_ROW ? 128 : 32;
    const int g0 = ONE_ROW ? tid : lane;
    float acc[N] = {};
    for (int g = g0; g < ng; g += step) {
        float wf[16];
        i8h_unpack16(__ldg(wr + g), wf);
        const float s = __half2float(__ldg(sr + g));
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + (g << 4));
            acc[t] = fmaf(s, i8h_dot16_f(wf, __ldg(xp), __ldg(xp + 1)), acc[t]);
        }
    }
    if constexpr (ONE_ROW) {
        __shared__ float red[4][N];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float v = acc[t];
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (!lane) red[warp][t] = v;
        }
        __syncthreads();
        if (tid < N) y[int64_t(tid) * rows + r] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
    } else {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float v = acc[t];
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (!lane) y[int64_t(t) * rows + r] = v;
        }
    }
}

template <int R, int N>
__global__ void __launch_bounds__(128) i8h_matvec_fast_pair_mr_k(
    const int8_t * __restrict__ wa, const __half * __restrict__ sa,
    const int8_t * __restrict__ wb, const __half * __restrict__ sb,
    const __half * __restrict__ xh, float * __restrict__ ya, float * __restrict__ yb, int rows, int k) {
    const int8_t * w8 = blockIdx.y ? wb : wa;
    const __half * sc = blockIdx.y ? sb : sa;
    float * y = blockIdx.y ? yb : ya;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int(blockIdx.x) * 4 + warp) * R;
    if (r0 >= rows) return;
    const int ng = k >> 4;
    const int4 * wr0 = reinterpret_cast<const int4 *>(w8 + int64_t(r0) * k);
    const __half * sr0 = sc + int64_t(r0) * ng;
    const int max_u = rows - 1 - r0;
    float acc[R][N];
#pragma unroll
    for (int u = 0; u < R; ++u)
#pragma unroll
        for (int t = 0; t < N; ++t) acc[u][t] = 0.f;
    for (int g = lane; g < ng; g += 32) {
        float wf[R][16];
        float s[R];
#pragma unroll
        for (int u = 0; u < R; ++u) {
            const int64_t ro = int64_t(min(u, max_u)) * ng + g;
            i8h_unpack16(__ldg(wr0 + ro), wf[u]);
            s[u] = __half2float(__ldg(sr0 + ro));
        }
        const int off = g << 4;
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + off);
            const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            const __half2 * hx0 = reinterpret_cast<const __half2 *>(&x0);
            const __half2 * hx1 = reinterpret_cast<const __half2 *>(&x1);
            float d0[R], d1[R];
#pragma unroll
            for (int u = 0; u < R; ++u) { d0[u] = 0.f; d1[u] = 0.f; }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __half22float2(i < 2 ? hx0[2 * i] : hx1[2 * (i - 2)]);
                const float2 f1 = __half22float2(i < 2 ? hx0[2 * i + 1] : hx1[2 * (i - 2) + 1]);
#pragma unroll
                for (int u = 0; u < R; ++u) {
                    d0[u] = fmaf(wf[u][4 * i + 0], f0.x, d0[u]);
                    d1[u] = fmaf(wf[u][4 * i + 1], f0.y, d1[u]);
                    d0[u] = fmaf(wf[u][4 * i + 2], f1.x, d0[u]);
                    d1[u] = fmaf(wf[u][4 * i + 3], f1.y, d1[u]);
                }
            }
#pragma unroll
            for (int u = 0; u < R; ++u) acc[u][t] = fmaf(s[u], d0[u] + d1[u], acc[u][t]);
        }
    }
#pragma unroll
    for (int u = 0; u < R; ++u) {
        if (r0 + u < rows) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
                float v = acc[u][t];
                for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                if (!lane) y[int64_t(t) * rows + r0 + u] = v;
            }
        }
    }
}

void i8h_matvec_fast_pair(const int8_t * wa, const __half * sa, const int8_t * wb, const __half * sb,
                          const __half * xh, float * ya, float * yb, int rows, int k, int ncols, cudaStream_t s) {
    if (k % 64) throw std::invalid_argument("i8h_matvec_fast_pair: k must be a multiple of 64");
    if (ncols < 1) throw std::invalid_argument("i8h_matvec_fast_pair: ncols must be >= 1");
    const bool one_row = rows < 1024;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        const __half * xc = xh + int64_t(c0) * k;
        float * yac = ya + int64_t(c0) * rows;
        float * ybc = yb + int64_t(c0) * rows;
        if (!one_row && rows >= 512 && nc >= 3) {
            constexpr int R = 4;
            const dim3 grid(unsigned((rows + 4 * R - 1) / (4 * R)), 2u);
            auto launch_mr = [&](auto tag) {
                constexpr int N = decltype(tag)::value;
                i8h_matvec_fast_pair_mr_k<R, N><<<grid, 128, 0, s>>>(wa, sa, wb, sb, xc, yac, ybc, rows, k);
            };
            switch (nc) {
                case 3: launch_mr(std::integral_constant<int, 3>{}); continue;
                case 4: launch_mr(std::integral_constant<int, 4>{}); continue;
                case 5: launch_mr(std::integral_constant<int, 5>{}); continue;
                case 6: launch_mr(std::integral_constant<int, 6>{}); continue;
                case 7: launch_mr(std::integral_constant<int, 7>{}); continue;
                case 8: launch_mr(std::integral_constant<int, 8>{}); continue;
            }
        }
        const dim3 grid(unsigned(one_row ? rows : (rows + 3) / 4), 2u);
        auto launch = [&](auto tag) {
            constexpr int N = decltype(tag)::value;
            if (one_row) i8h_matvec_fast_pair_k<N, true><<<grid, 128, 0, s>>>(wa, sa, wb, sb, xc, yac, ybc, rows, k);
            else i8h_matvec_fast_pair_k<N, false><<<grid, 128, 0, s>>>(wa, sa, wb, sb, xc, yac, ybc, rows, k);
        };
        switch (nc) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
        }
    }
}

template <int N, bool TILED>
__global__ void __launch_bounds__(128) k6_hc_up_mix_rs_k(
    const uint8_t * __restrict__ w6, const uint8_t * __restrict__ kr, const __half * __restrict__ lowh,
    const float * __restrict__ rs_x, const float * __restrict__ rs, const float * __restrict__ rs_gamma,
    float * __restrict__ mixed, __half * __restrict__ mixed_h, int h) {
    __shared__ __half sm_x[N * 256];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint4 * src_x = reinterpret_cast<const uint4 *>(lowh);
    uint4 * dst_x = reinterpret_cast<uint4 *>(sm_x);
    for (int i = tid; i < N * 32; i += 128) dst_x[i] = __ldg(src_x + i);
    __syncthreads();
    const int j = blockIdx.x * 4 + warp;
    if (j >= h) return;
    const int stream = lane >> 3, s = lane & 7;
    const int r = stream * h + j;
    const int64_t off = TILED
        ? ((((int64_t(r >> 4) * 2 + (s >> 2)) * 16 + (r & 15)) * 4 + (s & 3)) * 24)
        : ((int64_t(r) * 8 + s) * 24);
    const uint2 * wp = reinterpret_cast<const uint2 *>(w6 + off);
    const uint2 a0 = __ldg(wp), a1 = __ldg(wp + 1), a2 = __ldg(wp + 2);
    const uint8_t * rca = kr + int64_t(r) * 20;
    const float da = __half2float(__ldg(reinterpret_cast<const __half *>(rca + 16)));
    const uint16_t sca = __ldg(reinterpret_cast<const uint16_t *>(rca + s * 2));
    const float fa[2] = {da * float(int8_t(sca & 0xFF)), da * float(int8_t(sca >> 8))};
    auto spread2 = [](uint32_t v) {
        return ((v & 3u) | ((v & 0xCu) << 6) | ((v & 0x30u) << 12) | ((v & 0xC0u) << 18)) << 4;
    };
    uint32_t q[2][4];
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const uint32_t w0 = grp ? a1.x : a0.x, w1 = grp ? a1.y : a0.y, hi = grp ? a2.y : a2.x;
        q[grp][0] = (w0 & 0x0F0F0F0Fu) | spread2(hi & 0xFFu);
        q[grp][1] = ((w0 >> 4) & 0x0F0F0F0Fu) | spread2((hi >> 8) & 0xFFu);
        q[grp][2] = (w1 & 0x0F0F0F0Fu) | spread2((hi >> 16) & 0xFFu);
        q[grp][3] = ((w1 >> 4) & 0x0F0F0F0Fu) | spread2((hi >> 24) & 0xFFu);
    }
    float wf[2][16];
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t qw = q[grp][u];
            wf[grp][4 * u + 0] = float(int(qw & 0xFFu) - 32);
            wf[grp][4 * u + 1] = float(int((qw >> 8) & 0xFFu) - 32);
            wf[grp][4 * u + 2] = float(int((qw >> 16) & 0xFFu) - 32);
            wf[grp][4 * u + 3] = float(int((qw >> 24) & 0xFFu) - 32);
        }
    }
    float acc[N] = {};
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const __half2 * xh2 = reinterpret_cast<const __half2 *>(sm_x + t * 256 + s * 32);
        float sum_t = 0.f;
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 f0 = __half22float2(xh2[grp * 8 + 2 * u]);
                const float2 f1 = __half22float2(xh2[grp * 8 + 2 * u + 1]);
                d0 = fmaf(wf[grp][4 * u + 0], f0.x, d0);
                d1 = fmaf(wf[grp][4 * u + 1], f0.y, d1);
                d0 = fmaf(wf[grp][4 * u + 2], f1.x, d0);
                d1 = fmaf(wf[grp][4 * u + 3], f1.y, d1);
            }
            sum_t = fmaf(fa[grp], d0 + d1, sum_t);
        }
        acc[t] = sum_t;
    }
    const float g_val = rs_gamma[int64_t(stream) * h + j];
#pragma unroll
    for (int t = 0; t < N; ++t) {
        float v = acc[t];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        float prod = 0.f;
        if ((lane & 7) == 0) {
            const float gate = 1.f / (1.f + expf(-v));
            const int64_t at = (int64_t(t) * 4 + stream) * h + j;
            const float normed = __fmul_rn(__fmul_rn(rs_x[at], rs[t * 4 + stream]), g_val);
            prod = __fmul_rn(normed, gate);
        }
        prod += __shfl_xor_sync(0xffffffffu, prod, 8);
        prod += __shfl_xor_sync(0xffffffffu, prod, 16);
        if (lane == 0) {
            const float out_v = prod * 0.25f;
            mixed[int64_t(t) * h + j] = out_v;
            if (mixed_h) mixed_h[int64_t(t) * h + j] = __float2half_rn(out_v);
        }
    }
}

void k6_hc_up_mix_rs(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * lowh,
                     const float * rs_x, const float * rs, const float * rs_gamma,
                     float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t s) {
    const int grid = (h + 3) / 4;
    auto launch = [&](auto tag) {
        constexpr int N = decltype(tag)::value;
        if (tiled) k6_hc_up_mix_rs_k<N, true><<<grid, 128, 0, s>>>(w6, kr, lowh, rs_x, rs, rs_gamma, mixed, mixed_h, h);
        else k6_hc_up_mix_rs_k<N, false><<<grid, 128, 0, s>>>(w6, kr, lowh, rs_x, rs, rs_gamma, mixed, mixed_h, h);
    };
    switch (ncols) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: throw std::invalid_argument("k6_hc_up_mix_rs: 1..8 columns");
    }
}

namespace {
__global__ void k5_dense_tile_k(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, int rows, int nb) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(rows) * nb;
    if (id >= total) return;
    const int r = int(id / nb), s = int(id % nb);
    const int64_t soff = (int64_t(r) * nb + s) * 20;
    const int64_t tb = (int64_t(r >> 4) * (nb >> 2) + (s >> 2)) * 1280;
    const int slot = ((r & 15) << 2) | (s & 3);
    const uint32_t * sp = reinterpret_cast<const uint32_t *>(src + soff);
    uint32_t * dp = reinterpret_cast<uint32_t *>(dst + tb + slot * 16);
    dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2]; dp[3] = sp[3];
    *reinterpret_cast<uint32_t *>(dst + tb + 1024 + slot * 4) = sp[4];
}
}  // namespace

void k5_dense_tile_device(void * w, int rows, int k, cudaStream_t s) {
    if (!w || rows % 16 || k % 128) throw std::invalid_argument("k5_dense_tile_device: invalid shape");
    const int nb = k / 32;
    const int64_t total = int64_t(rows) * nb;
    const size_t bytes = size_t(total) * 20;
    uint8_t * tmp = nullptr;
    if (cudaMallocAsync(&tmp, bytes, s) != cudaSuccess) throw std::runtime_error("k5_dense_tile_device: out of memory");
    k5_dense_tile_k<<<unsigned((total + 255) / 256), 256, 0, s>>>(static_cast<const uint8_t *>(w), tmp, rows, nb);
    cudaMemcpyAsync(w, tmp, bytes, cudaMemcpyDeviceToDevice, s);
    cudaFreeAsync(tmp, s);
}

}  // namespace tqllm_cuda
