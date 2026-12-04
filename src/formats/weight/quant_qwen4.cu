#include "quant_kernels.cuh"
#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {

static __device__ __forceinline__ float i8h_dot16(const int4 & wv, const uint4 & x0, const uint4 & x1) {
    const int32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
    const __half2 * hx0 = reinterpret_cast<const __half2 *>(&x0);
    const __half2 * hx1 = reinterpret_cast<const __half2 *>(&x1);
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h0 = i < 2 ? hx0[2 * i] : hx1[2 * (i - 2)];
        const __half2 h1 = i < 2 ? hx0[2 * i + 1] : hx1[2 * (i - 2) + 1];
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const int32_t v = w[i];
        d0 = fmaf(float(int8_t(v & 0xFF)), f0.x, d0);
        d1 = fmaf(float(int8_t((v >> 8) & 0xFF)), f0.y, d1);
        d0 = fmaf(float(int8_t((v >> 16) & 0xFF)), f1.x, d0);
        d1 = fmaf(float(int8_t(v >> 24)), f1.y, d1);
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
        const int4 wv = __ldg(wr + g);
        const float s = __half2float(__ldg(sr + g));
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + (g << 4));
            acc[t] = fmaf(s, i8h_dot16(wv, __ldg(xp), __ldg(xp + 1)), acc[t]);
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

static void launch_i8h_fast(const int8_t * w8, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                            cudaStream_t s, int ldy) {
    if (k % 64) throw std::invalid_argument("i8h_matvec_fast: k must be a multiple of 64");
    const int64_t ld = ldy ? ldy : rows;
    const bool one_row = (rows < 1024 && k >= 4096) || rows < 256;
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
    if (ncols < 1 || ncols > 8) throw std::invalid_argument("i8h_matvec_fast: 1..8 columns");
    launch_i8h_fast(w8, sc, xh, y, rows, k, ncols, s, 0);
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
            ag[t] = fmaf(scg, i8h_dot16(wvg, x0, x1), ag[t]);
            au[t] = fmaf(scu, i8h_dot16(wvu, x0, x1), au[t]);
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

void i8h_gate_up_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                        float * y, __half * yh, int rows, int k, int ncols, cudaStream_t s) {
    if (k % 64) throw std::invalid_argument("i8h_gate_up_swiglu: k must be a multiple of 64");
    const bool one_row = rows < 1024;
    const int grid = one_row ? rows : (rows + 3) / 4;
    auto launch = [&](auto tag) {
        constexpr int N = decltype(tag)::value;
        if (one_row) i8h_gate_up_swiglu_k<N, true><<<grid, 64, 0, s>>>(wg, sg, wu, su, xh, y, yh, rows, k);
        else i8h_gate_up_swiglu_k<N, false><<<grid, 128, 0, s>>>(wg, sg, wu, su, xh, y, yh, rows, k);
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
        default: throw std::invalid_argument("i8h_gate_up_swiglu: 1..8 columns");
    }
}

template <int N>
__global__ void __launch_bounds__(128) i8h_matvec_fast_split_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, const __half * __restrict__ xh,
    __half * __restrict__ lowh, float * __restrict__ inject, int lr, int streams, int k) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = blockIdx.x, rows = lr + streams;
    if (r >= rows) return;
    const int ng = k >> 4;
    const int4 * wr = reinterpret_cast<const int4 *>(w8 + int64_t(r) * k);
    const __half * sr = sc + int64_t(r) * ng;
    float acc[N] = {};
    for (int g = tid; g < ng; g += 128) {
        const int4 wv = __ldg(wr + g);
        const float s = __half2float(__ldg(sr + g));
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + (g << 4));
            acc[t] = fmaf(s, i8h_dot16(wv, __ldg(xp), __ldg(xp + 1)), acc[t]);
        }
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
    const int grid = lr + streams;
    switch (ncols) {
        case 1: i8h_matvec_fast_split_k<1><<<grid, 128, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 2: i8h_matvec_fast_split_k<2><<<grid, 128, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 3: i8h_matvec_fast_split_k<3><<<grid, 128, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 4: i8h_matvec_fast_split_k<4><<<grid, 128, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 5: i8h_matvec_fast_split_k<5><<<grid, 128, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 6: i8h_matvec_fast_split_k<6><<<grid, 128, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 7: i8h_matvec_fast_split_k<7><<<grid, 128, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        case 8: i8h_matvec_fast_split_k<8><<<grid, 128, 0, s>>>(w8, sc, xh, lowh, inject, lr, streams, k); break;
        default: throw std::invalid_argument("i8h_matvec_fast_split: 1..8 columns");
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
        const int4 wv = __ldg(wr + g);
        const float s = __half2float(__ldg(sr + g));
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(t) * k + (g << 4));
            acc[t] = fmaf(s, i8h_dot16(wv, __ldg(xp), __ldg(xp + 1)), acc[t]);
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

void i8h_matvec_fast_pair(const int8_t * wa, const __half * sa, const int8_t * wb, const __half * sb,
                          const __half * xh, float * ya, float * yb, int rows, int k, int ncols, cudaStream_t s) {
    if (k % 64) throw std::invalid_argument("i8h_matvec_fast_pair: k must be a multiple of 64");
    const bool one_row = rows < 256;
    const dim3 grid(unsigned(one_row ? rows : (rows + 3) / 4), 2u);
    auto launch = [&](auto tag) {
        constexpr int N = decltype(tag)::value;
        if (one_row) i8h_matvec_fast_pair_k<N, true><<<grid, 128, 0, s>>>(wa, sa, wb, sb, xh, ya, yb, rows, k);
        else i8h_matvec_fast_pair_k<N, false><<<grid, 128, 0, s>>>(wa, sa, wb, sb, xh, ya, yb, rows, k);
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
        default: throw std::invalid_argument("i8h_matvec_fast_pair: 1..8 columns");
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
                const uint32_t qw = q[grp][u];
                const float2 f0 = __half22float2(xh2[grp * 8 + 2 * u]);
                const float2 f1 = __half22float2(xh2[grp * 8 + 2 * u + 1]);
                d0 = fmaf(float(int(qw & 0xFFu) - 32), f0.x, d0);
                d1 = fmaf(float(int((qw >> 8) & 0xFFu) - 32), f0.y, d1);
                d0 = fmaf(float(int((qw >> 16) & 0xFFu) - 32), f1.x, d0);
                d1 = fmaf(float(int((qw >> 24) & 0xFFu) - 32), f1.y, d1);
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

}  // namespace tqllm_cuda
