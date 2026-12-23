#include "quant_u4h_launch.cuh"  // split from quant.cu: dense u4h_launch for UD type 12, IQ4_NL / IQ4_XS family (13, 14), i8h (15), 16

namespace {
template <int NW, int PASSES>
__global__ void __launch_bounds__(NW * 32, NW == 2 ? 12 : NW == 4 ? 6 : 4) i8h_mma_swiglu_k(
    const uint8_t * wg, const __half2 * smg, const uint8_t * wu, const __half2 * smu,
    const __half * xh, float * y, __half * yh, int rows, int k, int nc) {
    __shared__ float redg[NW][32][4], redu[NW][32][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16, nb = k / 32;
    const uint32_t NEG1024 = 0xE400E400u;
    float cg[PASSES][4] = {}, cu[PASSES][4] = {};
    for (int s0 = warp * 4; s0 < nb; s0 += NW * 4) {
        const int s = s0 + t;
        const bool ok = s < nb;
        uint4 x[PASSES][4];
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
#pragma unroll
            for (int i = 0; i < 4; ++i) x[p][i] = make_uint4(0, 0, 0, 0);
            const int col_x = p * 8 + g;
            if (ok && col_x < nc) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(col_x) * k + int64_t(s) * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) x[p][i] = __ldg(&xp[i]);
            }
        }
        const int ra = min(row0 + g, rows - 1), rb = min(row0 + g + 8, rows - 1);
        U4hTile<15, false, false> qg, qu;
        qg.load(wg, smg, k, ra, rb, s, nb, ok);
        qu.load(wu, smu, k, ra, rb, s, nb, ok);
        auto deq = [&](uint32_t w, uint32_t sel, uint32_t su, uint32_t mu) {
            return hfma2u(hadd2u(__byte_perm(w, 0x64646464u, sel), NEG1024), su, mu);
        };
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t wag[4], wbg[4], wau[4], wbu[4];
            qg.codes(h, s, ok, nullptr, wag, wbg);
            qu.codes(h, s, ok, nullptr, wau, wbu);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t g0 = deq(wag[u], 0x5140, qg.sa[h], qg.ma[h]), g1 = deq(wbg[u], 0x5140, qg.sb[h], qg.mb[h]),
                               g2 = deq(wag[u], 0x5342, qg.sa[h], qg.ma[h]), g3 = deq(wbg[u], 0x5342, qg.sb[h], qg.mb[h]);
                const uint32_t u0 = deq(wau[u], 0x5140, qu.sa[h], qu.ma[h]), u1 = deq(wbu[u], 0x5140, qu.sb[h], qu.mb[h]),
                               u2 = deq(wau[u], 0x5342, qu.sa[h], qu.ma[h]), u3 = deq(wbu[u], 0x5342, qu.sb[h], qu.mb[h]);
#pragma unroll
                for (int p = 0; p < PASSES; ++p) {
                    const uint4 xa = x[p][2 * h], xb = x[p][2 * h + 1];
                    const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    mma_f16(cg[p], g0, g1, g2, g3, xw[2 * u], xw[2 * u + 1]);
                    mma_f16(cu[p], u0, u1, u2, u3, xw[2 * u], xw[2 * u + 1]);
                }
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        if (p > 0) __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            redg[warp][lane][i] = cg[p][i];
            redu[warp][lane][i] = cu[p][i];
        }
        __syncthreads();
        if (warp == 0) {
            float vg[4] = {}, vu[4] = {};
            for (int w2 = 0; w2 < NW; ++w2) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vg[i] += redg[w2][lane][i];
                    vu[i] += redu[w2][lane][i];
                }
            }
            const int n0 = p * 8 + 2 * t, n1 = n0 + 1, r = row0 + g;
            auto emit = [&](int64_t idx, float ag, float au) {
                const float v = (ag / (1.f + expf(-ag))) * au;
                y[idx] = v;
                if (yh) yh[idx] = __float2half_rn(v);
            };
            if (r < rows) {
                if (n0 < nc) emit(int64_t(n0) * rows + r, vg[0], vu[0]);
                if (n1 < nc) emit(int64_t(n1) * rows + r, vg[1], vu[1]);
            }
            if (r + 8 < rows) {
                if (n0 < nc) emit(int64_t(n0) * rows + r + 8, vg[2], vu[2]);
                if (n1 < nc) emit(int64_t(n1) * rows + r + 8, vg[3], vu[3]);
            }
        }
    }
}

constexpr int kSplitMaxTiles = 64;
__device__ __align__(16) float g_i8h_split_part[kSplitMaxTiles][8][32][8];
__device__ unsigned int g_i8h_split_cnt[kSplitMaxTiles];

template <int PASSES>
__global__ void __launch_bounds__(128, 6) i8h_mma_split_k4_k(
    const uint8_t * w8, const __half2 * sc, const __half * xh,
    __half * lowh, float * inject, int lr, int streams, int k, int nc) {
    __shared__ float sm_red[4][32][PASSES * 4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int bx = int(blockIdx.x), split = int(blockIdx.y), gw = split * 4 + warp;
    const int row0 = bx * 16, rows = lr + streams, nb = k / 32;
    const uint32_t NEG1024 = 0xE400E400u;
    float c[PASSES][4] = {};
    for (int s0 = gw * 4; s0 < nb; s0 += 128) {
        const int s = s0 + t;
        const bool ok = s < nb;
        uint4 x[PASSES][4];
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
#pragma unroll
            for (int i = 0; i < 4; ++i) x[p][i] = make_uint4(0, 0, 0, 0);
            const int col_x = p * 8 + g;
            if (ok && col_x < nc) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(col_x) * k + int64_t(s) * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) x[p][i] = __ldg(&xp[i]);
            }
        }
        const int ra = min(row0 + g, rows - 1), rb = min(row0 + g + 8, rows - 1);
        U4hTile<15, false, false> q;
        q.load(w8, sc, k, ra, rb, s, nb, ok);
        auto deq = [&](uint32_t wq, uint32_t sel, uint32_t su, uint32_t mu) {
            return hfma2u(hadd2u(__byte_perm(wq, 0x64646464u, sel), NEG1024), su, mu);
        };
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t wa4[4], wb4[4];
            q.codes(h, s, ok, nullptr, wa4, wb4);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t d0 = deq(wa4[u], 0x5140, q.sa[h], q.ma[h]), d1 = deq(wb4[u], 0x5140, q.sb[h], q.mb[h]),
                               d2 = deq(wa4[u], 0x5342, q.sa[h], q.ma[h]), d3 = deq(wb4[u], 0x5342, q.sb[h], q.mb[h]);
#pragma unroll
                for (int p = 0; p < PASSES; ++p) {
                    const uint4 xa = x[p][2 * h], xb = x[p][2 * h + 1];
                    const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    mma_f16(c[p], d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
                }
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PASSES; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) sm_red[warp][lane][p * 4 + i] = c[p][i];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            float4 outv;
            outv.x = sm_red[0][lane][p * 4 + 0] + sm_red[1][lane][p * 4 + 0] + sm_red[2][lane][p * 4 + 0] + sm_red[3][lane][p * 4 + 0];
            outv.y = sm_red[0][lane][p * 4 + 1] + sm_red[1][lane][p * 4 + 1] + sm_red[2][lane][p * 4 + 1] + sm_red[3][lane][p * 4 + 1];
            outv.z = sm_red[0][lane][p * 4 + 2] + sm_red[1][lane][p * 4 + 2] + sm_red[2][lane][p * 4 + 2] + sm_red[3][lane][p * 4 + 2];
            outv.w = sm_red[0][lane][p * 4 + 3] + sm_red[1][lane][p * 4 + 3] + sm_red[2][lane][p * 4 + 3] + sm_red[3][lane][p * 4 + 3];
            *reinterpret_cast<float4 *>(&g_i8h_split_part[bx][split][lane][p * 4]) = outv;
        }
    }
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(&g_i8h_split_cnt[bx], 1u) == 7u) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    float v[PASSES][4] = {};
    for (int w2 = warp; w2 < 8; w2 += 4) {
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            float4 val;
            asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w)
                         : "l"(&g_i8h_split_part[bx][w2][lane][p * 4]));
            v[p][0] += val.x; v[p][1] += val.y; v[p][2] += val.z; v[p][3] += val.w;
        }
    }
#pragma unroll
    for (int p = 0; p < PASSES; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) sm_red[warp][lane][p * 4 + i] = v[p][i];
    __syncthreads();
    if (warp < PASSES) {
        const int p = warp;
        float s[4] = {
            sm_red[0][lane][p * 4 + 0] + sm_red[1][lane][p * 4 + 0] + sm_red[2][lane][p * 4 + 0] + sm_red[3][lane][p * 4 + 0],
            sm_red[0][lane][p * 4 + 1] + sm_red[1][lane][p * 4 + 1] + sm_red[2][lane][p * 4 + 1] + sm_red[3][lane][p * 4 + 1],
            sm_red[0][lane][p * 4 + 2] + sm_red[1][lane][p * 4 + 2] + sm_red[2][lane][p * 4 + 2] + sm_red[3][lane][p * 4 + 2],
            sm_red[0][lane][p * 4 + 3] + sm_red[1][lane][p * 4 + 3] + sm_red[2][lane][p * 4 + 3] + sm_red[3][lane][p * 4 + 3]};
        const int r = row0 + g;
        auto emit = [&](int col, int row, float val) {
            if (row < lr) {
                const float x = val / streams;
                lowh[int64_t(col) * lr + row] = __float2half_rn(x / (1.f + expf(-x)));
            } else {
                inject[int64_t(col) * streams + (row - lr)] = val;
            }
        };
        const int n0 = p * 8 + 2 * t, n1 = n0 + 1;
        if (r < rows) {
            if (n0 < nc) emit(n0, r, s[0]);
            if (n1 < nc) emit(n1, r, s[1]);
        }
        if (r + 8 < rows) {
            if (n0 < nc) emit(n0, r + 8, s[2]);
            if (n1 < nc) emit(n1, r + 8, s[3]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) atomicExch(&g_i8h_split_cnt[bx], 0u);
}
} // namespace

namespace tqllm_cuda {
TQ_U4H_BOTH(12);
TQ_U4H_BOTH(13);
TQ_U4H_BOTH(14);
TQ_U4H_BOTH(15);
TQ_U4H_LAUNCH(float, 15, true);
TQ_U4H_LAUNCH(__nv_bfloat16, 15, true);
TQ_U4H_BOTH(16);
TQ_U4H_LAUNCH(float, 16, true);
TQ_U4H_LAUNCH(__nv_bfloat16, 16, true);
TQ_U4H_BOTH(18);
TQ_U4H_LAUNCH(float, 18, true);
TQ_U4H_LAUNCH(__nv_bfloat16, 18, true);

void i8h_mma_pair(const int8_t * wa, const __half * sa, const int8_t * wb, const __half * sb,
                  const __half * xh, float * ya, float * yb, int rows, int k, int ncols, cudaStream_t s) {
    if (k % 64 || ncols < 1) throw std::invalid_argument("i8h_mma_pair: invalid shape");
    const dim3 grid((rows + 15) / 16, 1, 2);
    const auto * pa = reinterpret_cast<const uint8_t *>(wa);
    const auto * pb = reinterpret_cast<const uint8_t *>(wb);
    const auto * ha = reinterpret_cast<const __half2 *>(sa);
    const auto * hb = reinterpret_cast<const __half2 *>(sb);
    for (int c0 = 0; c0 < ncols;) {
        const int rem = ncols - c0;
        const int nc = (k > 512 && rem > 8) ? std::min(16, rem) : std::min(8, rem);
        const __half * xc = xh + int64_t(c0) * k;
        float * yac = ya + int64_t(c0) * rows, * ybc = yb + int64_t(c0) * rows;
        if (nc > 8)
            u4h_matvec_k<16, float, 1, 15, 0, false, 1, false, 8><<<grid, 256, 0, s>>>(pa, ha, xc, yac, rows, k, nc, nullptr, 0, nullptr, 1, false, pb, hb, ybc);
        else if (k <= 256)
            u4h_matvec_k<8, float, 1, 15, 0, false, 1, false, 2><<<grid, 64, 0, s>>>(pa, ha, xc, yac, rows, k, nc, nullptr, 0, nullptr, 1, false, pb, hb, ybc);
        else if (k <= 512)
            u4h_matvec_k<8, float, 1, 15, 0, false, 1, false, 4><<<grid, 128, 0, s>>>(pa, ha, xc, yac, rows, k, nc, nullptr, 0, nullptr, 1, false, pb, hb, ybc);
        else
            u4h_matvec_k<8, float, 1, 15, 0, false, 1, false, 8><<<grid, 256, 0, s>>>(pa, ha, xc, yac, rows, k, nc, nullptr, 0, nullptr, 1, false, pb, hb, ybc);
        c0 += nc;
    }
}

void i8h_mma_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                    float * y, __half * yh, int rows, int k, int ncols, cudaStream_t s) {
    if (k % 64 || ncols < 1) throw std::invalid_argument("i8h_mma_swiglu: invalid shape");
    const int grid = (rows + 15) / 16;
    const auto * pg = reinterpret_cast<const uint8_t *>(wg);
    const auto * pu = reinterpret_cast<const uint8_t *>(wu);
    const auto * hg = reinterpret_cast<const __half2 *>(sg);
    const auto * hu = reinterpret_cast<const __half2 *>(su);
    for (int c0 = 0; c0 < ncols;) {
        const int nc = std::min(16, ncols - c0);
        const __half * xc = xh + int64_t(c0) * k;
        float * yc = y + int64_t(c0) * rows;
        __half * yhc = yh ? yh + int64_t(c0) * rows : nullptr;
        auto launch = [&](auto ptag) {
            constexpr int PASSES = decltype(ptag)::value;
            if (k <= 256)
                i8h_mma_swiglu_k<2, PASSES><<<grid, 64, 0, s>>>(pg, hg, pu, hu, xc, yc, yhc, rows, k, nc);
            else if (k <= 512)
                i8h_mma_swiglu_k<4, PASSES><<<grid, 128, 0, s>>>(pg, hg, pu, hu, xc, yc, yhc, rows, k, nc);
            else
                i8h_mma_swiglu_k<8, PASSES><<<grid, 256, 0, s>>>(pg, hg, pu, hu, xc, yc, yhc, rows, k, nc);
        };
        if (nc <= 8) launch(std::integral_constant<int, 1>{});
        else launch(std::integral_constant<int, 2>{});
        c0 += nc;
    }
}

void i8h_mma_split_k4(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                      int lr, int streams, int k, int ncols, cudaStream_t s) {
    const int rows = lr + streams, tiles = (rows + 15) / 16;
    if (k % 64 || ncols < 1 || tiles > kSplitMaxTiles)
        throw std::invalid_argument("i8h_mma_split_k4: invalid shape");
    const dim3 grid(tiles, 8);
    for (int c0 = 0; c0 < ncols;) {
        const int nc = std::min(16, ncols - c0);
        if (nc <= 8)
            i8h_mma_split_k4_k<1><<<grid, 128, 0, s>>>(reinterpret_cast<const uint8_t *>(w8),
                                                       reinterpret_cast<const __half2 *>(sc), xh + int64_t(c0) * k,
                                                       lowh + int64_t(c0) * lr, inject + int64_t(c0) * streams, lr, streams, k, nc);
        else
            i8h_mma_split_k4_k<2><<<grid, 128, 0, s>>>(reinterpret_cast<const uint8_t *>(w8),
                                                       reinterpret_cast<const __half2 *>(sc), xh + int64_t(c0) * k,
                                                       lowh + int64_t(c0) * lr, inject + int64_t(c0) * streams, lr, streams, k, nc);
        c0 += nc;
    }
}
} // namespace tqllm_cuda
