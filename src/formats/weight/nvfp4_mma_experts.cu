// Native SM120/SM121 (Blackwell / GB10) W4A4 mma_nvfp4 grouped MoE kernels for Nvf4 (u4h FMT 16) expert banks.
// Uses mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 directly on tiled/untiled Nvf4 weights,
// fusing Gate + Up + SwiGLU -> NVFP4 down-activation quantization in one pass with active-tile compaction.
#include "nvfp4_mma_experts.cuh"
#include "common.cuh"
#include "fp4_mma.cuh"

#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace tqllm_cuda {
namespace {

inline void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

constexpr int BM = 64, F4S = 2;

__constant__ uint16_t kE2m1H[16] = {
    0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
    0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
};

__device__ __forceinline__ float e4m3f(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return float(v);
}

__device__ __forceinline__ uint8_t fp32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0;
    const __nv_fp8_e4m3 v(x);
    return v.__x;
}

__device__ __forceinline__ int64_t nvf4_off(int r, int k0, int cols, bool tiled) {
    if (!tiled) return int64_t(r) * (cols >> 1) + (k0 >> 1);
    const int s = k0 >> 5;
    const int nb = cols >> 5;
    return (((int64_t(r >> 4) * (nb >> 2) + (s >> 2)) * 16 + (r & 15)) * 4 + (s & 3)) * 16;
}

__device__ __forceinline__ void quant16_ep(const float * v, uint8_t * d, uint8_t * sc) {
    __nv_bfloat16 b[16];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        b[j] = __float2bfloat16(v[j]);
        amax = fmaxf(amax, fabsf(__bfloat162float(b[j])));
    }
    uint8_t s = fp32_to_ue4m3(amax / 6.0f);
    if (s > 0x7e) s = 0x7e;
    const float sd = e4m3f(s);
    const float is = sd > 0.0f ? 1.0f / sd : 0.0f;
    uint16_t * d16 = reinterpret_cast<uint16_t *>(d);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_fp4x4_e2m1 q(make_float4(__bfloat162float(b[4 * j + 0]) * is,
                                            __bfloat162float(b[4 * j + 1]) * is,
                                            __bfloat162float(b[4 * j + 2]) * is,
                                            __bfloat162float(b[4 * j + 3]) * is));
        d16[j] = q.__x;
    }
    *sc = s;
}

__device__ __forceinline__ void load_a16x64(tqllm_fp4_mma::tile<16, 8, int> & t, const int * xs0, int stride) {
    const int lane = threadIdx.x & 31;
    const int * xs = xs0 + (lane & 15) * stride + (lane >> 4) * 4;
    tqllm_dev::ldsm_r<4, false>(t.x[0], t.x[1], t.x[2], t.x[3], xs);
}

__device__ __forceinline__ void load_b8x64(tqllm_fp4_mma::tile<8, 8, int> & t, const int * xs0, int stride) {
    const int lane = threadIdx.x & 31;
    const int row = lane >> 2, col0 = lane & 3;
    t.x[0] = xs0[row * stride + col0];
    t.x[1] = xs0[row * stride + 4 + col0];
}

__global__ void fp4_probe_k(int * out) {
#if defined(TQLLM_FP4_MMA)
    *out = 1;
#else
    *out = 0;
#endif
}

__global__ void __launch_bounds__(256) nvfp4_quantize_act_h_k(const __half * __restrict__ x, int rows, int cols,
                                                              uint8_t * __restrict__ codes,
                                                              uint8_t * __restrict__ scales,
                                                              float * __restrict__ row_scale) {
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (r >= rows) return;
    const __half * xr = x + int64_t(r) * cols;
    float amax = 0.0f;
    for (int c = tid * 2; c < cols; c += blockDim.x * 2) {
        const __half2 h2 = *reinterpret_cast<const __half2 *>(xr + c);
        const float2 f2 = __half22float2(h2);
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float wmax[8], r_scale_s;
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, wmax[w]);
        const float rs = m > 0.0f ? m / 128.0f : 1.0f;
        r_scale_s = rs;
        row_scale[r] = rs;
    }
    __syncthreads();
    const float inv_rs = 1.0f / r_scale_s;
    const int ng = cols >> 4;
    uint8_t * cr = codes + int64_t(r) * (cols >> 1);
    uint8_t * sr = scales + int64_t(r) * ng;
    for (int g = tid; g < ng; g += blockDim.x) {
        const uint4 * gp = reinterpret_cast<const uint4 *>(xr + g * 16);
        const uint4 v0 = gp[0], v1 = gp[1];
        const __half * hs0 = reinterpret_cast<const __half *>(&v0);
        const __half * hs1 = reinterpret_cast<const __half *>(&v1);
        float vals[16];
        float gm = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[k] = __half2float(hs0[k]) * inv_rs;
            vals[k + 8] = __half2float(hs1[k]) * inv_rs;
            gm = fmaxf(gm, fmaxf(fabsf(vals[k]), fabsf(vals[k + 8])));
        }
        uint8_t s = fp32_to_ue4m3(gm / 6.0f);
        if (s > 0x7e) s = 0x7e;
        const float sd = e4m3f(s);
        const float is = sd > 0.0f ? 1.0f / sd : 0.0f;
        uint16_t out16[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_fp4x4_e2m1 q(make_float4(vals[4 * j + 0] * is, vals[4 * j + 1] * is,
                                                vals[4 * j + 2] * is, vals[4 * j + 3] * is));
            out16[j] = q.__x;
        }
        *reinterpret_cast<uint64_t *>(cr + g * 8) = *reinterpret_cast<const uint64_t *>(out16);
        sr[g] = s;
    }
}

__global__ void __launch_bounds__(256) nvfp4_build_slot_tiles_k(const int * __restrict__ counts, int W, int bn,
                                                                int * __restrict__ tile_slot,
                                                                int * __restrict__ tile_j0,
                                                                int * __restrict__ tile_total) {
    const int tid = threadIdx.x;
    __shared__ int s_tot;
    if (tid == 0) s_tot = 0;
    __syncthreads();
    for (int z = tid; z < W; z += blockDim.x) {
        const int c = counts[z];
        const int nt = (c + bn - 1) / bn;
        if (nt > 0) {
            const int base = atomicAdd(&s_tot, nt);
            for (int t = 0; t < nt; ++t) {
                tile_slot[base + t] = z;
                tile_j0[base + t] = t * bn;
            }
        }
    }
    __syncthreads();
    if (tid == 0) *tile_total = s_tot;
}

template <bool GU, int BN_T, int M_TILES, int BK_T>
union Nvfp4Smem {
    struct {
        __align__(16) uint8_t sAg[F4S * BM * M_TILES][BK_T / 2];
        __align__(16) uint8_t sAu[GU ? F4S * BM * M_TILES : 1][BK_T / 2];
        __align__(16) uint8_t sB[F4S * BN_T][BK_T / 2];
        uint32_t sAscg[F4S][BM * M_TILES][BK_T / 64];
        uint32_t sAscu[GU ? F4S : 1][BM * M_TILES][BK_T / 64];
        uint32_t sBsc[F4S][BN_T][BK_T / 64];
    } ab;
    struct {
        __align__(16) float sC[BN_T][BM + 4];
    } ep;
};

template <bool GU, int BN_T = 128, int M_TILES = 1, int BK_T = 64, bool DENSE = false>
__global__ void __launch_bounds__((BN_T == 8 ? 128 : 256)) nvfp4_grouped_k(const uint8_t * __restrict__ wg, const uint8_t * __restrict__ auxg,
                                                       const uint8_t * __restrict__ wu, const uint8_t * __restrict__ auxu,
                                                       int rows, int cols, bool tiled,
                                                       const uint8_t * __restrict__ xcodes,
                                                       const uint8_t * __restrict__ xscales,
                                                       const float * __restrict__ xrow, int topk,
                                                       const int * __restrict__ counts,
                                                       const int * __restrict__ groups, int cap,
                                                       const int * __restrict__ tile_slot,
                                                       const int * __restrict__ tile_j0,
                                                       const int * __restrict__ tile_total,
                                                       uint8_t * __restrict__ acodes,
                                                       uint8_t * __restrict__ ascales,
                                                       void * __restrict__ y_raw) {
#if !defined(TQLLM_FP4_MMA)
    __trap();
#else
    using namespace tqllm_fp4_mma;
    static_assert(!DENSE || !GU, "nvfp4_grouped_k: DENSE requires GU == false");
    static_assert(BN_T == 8 || BN_T == 16 || BN_T == 32 || BN_T == 64 || BN_T == 128,
                  "BN_T supported in {8, 16, 32, 64, 128}");
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES supported in {1, 2}");
    static_assert(BK_T == 64 || BK_T == 128, "BK_T supported in {64, 128}");
    constexpr int N_WARPS = (BN_T == 8) ? 1 : 2;
    constexpr int THREADS = 4 * N_WARPS * 32;
    constexpr int K_SUBS = BK_T / 64, BK_BYTES = BK_T / 2, BK_LOADS = BK_BYTES / 16, SMEM_INT_LD = BK_BYTES / 4;
    constexpr int BM_CTA = BM * M_TILES;
    constexpr int NWARP_COLS = (BN_T == 8) ? 1 : (BN_T / 16);
    const int tile_idx = int(blockIdx.y);
    if constexpr (!DENSE) {
        if (tile_idx >= *tile_total) return;
    }
    const int e = DENSE ? 0 : tile_slot[tile_idx];
    const int j0 = DENSE ? (tile_idx * BN_T) : tile_j0[tile_idx];
    const int cnt = min(BN_T, (DENSE ? cap : counts[e]) - j0);
    if (cnt <= 0) return;
    const int r0 = blockIdx.x * BM_CTA;
    if (r0 >= rows) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rb16 = (N_WARPS == 1 ? warp : (warp >> 1)) * 16;
    const int cb = (N_WARPS == 1) ? 0 : (warp & 1) * (BN_T / 2);
    const int aux_stride = (cols >> 4) + 4;
    const int64_t w_exp_bytes = int64_t(rows) * (cols >> 1);
    const int64_t aux_exp_bytes = int64_t(rows) * aux_stride;
    const uint8_t * wg_e = wg + int64_t(e) * w_exp_bytes;
    const uint8_t * auxg_e = auxg + int64_t(e) * aux_exp_bytes;
    const uint8_t * wu_e = GU ? wu + int64_t(e) * w_exp_bytes : nullptr;
    const uint8_t * auxu_e = GU ? auxu + int64_t(e) * aux_exp_bytes : nullptr;

    using SmemUnion = Nvfp4Smem<GU, BN_T, M_TILES, BK_T>;
    extern __shared__ __align__(128) unsigned char sm_raw[];
    SmemUnion & sm = *reinterpret_cast<SmemUnion *>(sm_raw);
    __shared__ int arow[BN_T], atoks[BN_T];
    __shared__ float xrscale[BN_T], wg_g[BM_CTA], wg_u[GU ? BM_CTA : 1];

    for (int i = tid; i < BN_T; i += THREADS) {
        const int a = i < cnt ? (DENSE ? (j0 + i) : groups[int64_t(e) * cap + j0 + i]) : -1;
        const int row_id = a >= 0 ? ((GU && !DENSE) ? a / topk : a) : -1;
        arow[i] = a;
        atoks[i] = row_id;
        xrscale[i] = (row_id >= 0 && xrow) ? xrow[row_id] : 1.0f;
    }
    for (int m = tid; m < BM_CTA; m += THREADS) {
        wg_g[m] = (!DENSE || r0 + m < rows) ? *reinterpret_cast<const float *>(auxg_e + int64_t(r0 + m) * aux_stride + (cols >> 4)) : 0.0f;
        if constexpr (GU) {
            wg_u[m] = (!DENSE || r0 + m < rows) ? *reinterpret_cast<const float *>(auxu_e + int64_t(r0 + m) * aux_stride + (cols >> 4)) : 0.0f;
        }
    }
    __syncthreads();

    tile<16, 8, float> cg[M_TILES][NWARP_COLS], cu[GU ? M_TILES : 1][GU ? NWARP_COLS : 1];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int n = 0; n < NWARP_COLS; ++n)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                cg[mt][n].x[k] = 0.0f;
                if constexpr (GU) cu[mt][n].x[k] = 0.0f;
            }

    auto stage = [&](int st, int k0) {
        if constexpr (GU) {
            for (int idx = tid; idx < BM_CTA * BK_LOADS; idx += THREADS) {
                const int m = idx / BK_LOADS, h16 = (idx % BK_LOADS) * 16;
                const int64_t off = nvf4_off(r0 + m, k0, cols, tiled) + h16;
                tqllm_dev::cp_async_cg16(&sm.ab.sAg[st * BM_CTA + m][h16], wg_e + off);
                tqllm_dev::cp_async_cg16(&sm.ab.sAu[st * BM_CTA + m][h16], wu_e + off);
            }
        } else {
            for (int idx = tid; idx < BM_CTA * BK_LOADS; idx += THREADS) {
                const int m = idx / BK_LOADS, h16 = (idx % BK_LOADS) * 16;
                if (!DENSE || r0 + m < rows) {
                    tqllm_dev::cp_async_cg16(&sm.ab.sAg[st * BM_CTA + m][h16],
                                             wg_e + nvf4_off(r0 + m, k0, cols, tiled) + h16);
                } else {
                    *reinterpret_cast<uint4 *>(&sm.ab.sAg[st * BM_CTA + m][h16]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        for (int idx = tid; idx < BN_T * BK_LOADS; idx += THREADS) {
            const int j = idx / BK_LOADS, h16 = (idx % BK_LOADS) * 16;
            const int rid = atoks[j];
            if (rid >= 0) {
                tqllm_dev::cp_async_cg16(&sm.ab.sB[st * BN_T + j][h16],
                                         xcodes + int64_t(rid) * (cols >> 1) + (k0 >> 1) + h16);
            } else {
                *reinterpret_cast<uint4 *>(&sm.ab.sB[st * BN_T + j][h16]) = make_uint4(0, 0, 0, 0);
            }
        }
        for (int m = tid; m < BM_CTA; m += THREADS) {
            const bool row_ok = !DENSE || (r0 + m < rows);
#pragma unroll
            for (int ks = 0; ks < K_SUBS; ++ks) {
                sm.ab.sAscg[st][m][ks] = row_ok
                    ? *reinterpret_cast<const uint32_t *>(auxg_e + int64_t(r0 + m) * aux_stride + ((k0 + ks * 64) >> 4))
                    : 0u;
                if constexpr (GU) {
                    sm.ab.sAscu[st][m][ks] = row_ok
                        ? *reinterpret_cast<const uint32_t *>(auxu_e + int64_t(r0 + m) * aux_stride + ((k0 + ks * 64) >> 4))
                        : 0u;
                }
            }
        }
        for (int j = tid; j < BN_T; j += THREADS) {
            const int rid = atoks[j];
#pragma unroll
            for (int ks = 0; ks < K_SUBS; ++ks) {
                sm.ab.sBsc[st][j][ks] = rid >= 0 ? *reinterpret_cast<const uint32_t *>(xscales + int64_t(rid) * (cols >> 4) + ((k0 + ks * 64) >> 4)) : 0u;
            }
        }
    };

    stage(0, 0);
    tqllm_dev::cp_async_commit();

    for (int k0 = 0, step = 0; k0 < cols; k0 += BK_T, ++step) {
        const int st = step & 1;
        if (k0 + BK_T < cols) {
            stage(st ^ 1, k0 + BK_T);
            tqllm_dev::cp_async_commit();
            tqllm_dev::cp_async_wait<1>();
        } else {
            tqllm_dev::cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < K_SUBS; ++ks) {
            const int b_off = ks * 32;
            tile<16, 8, int> Ag[M_TILES], Au[GU ? M_TILES : 1];
            uint32_t sag[M_TILES], sau[GU ? M_TILES : 1];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                load_a16x64(Ag[mt], reinterpret_cast<const int *>(&sm.ab.sAg[st * BM_CTA + mt * BM + rb16][b_off]), SMEM_INT_LD);
                sag[mt] = sm.ab.sAscg[st][mt * BM + rb16 + (lane >> 2) + (lane & 1) * 8][ks];
                if constexpr (GU) {
                    load_a16x64(Au[mt], reinterpret_cast<const int *>(&sm.ab.sAu[st * BM_CTA + mt * BM + rb16][b_off]), SMEM_INT_LD);
                    sau[mt] = sm.ab.sAscu[st][mt * BM + rb16 + (lane >> 2) + (lane & 1) * 8][ks];
                }
            }
#pragma unroll
            for (int n = 0; n < NWARP_COLS; ++n) {
                tile<8, 8, int> B;
                load_b8x64(B, reinterpret_cast<const int *>(&sm.ab.sB[st * BN_T + cb + n * 8][b_off]), SMEM_INT_LD);
                const uint32_t sb = sm.ab.sBsc[st][cb + n * 8 + (lane >> 2)][ks];
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    mma_nvfp4(cg[mt][n], Ag[mt], B, sag[mt], sb);
                    if constexpr (GU) mma_nvfp4(cu[mt][n], Au[mt], B, sau[mt], sb);
                }
            }
        }
        __syncthreads();
    }

    const int r_lo = rb16 + (lane >> 2), r_hi = r_lo + 8, c0 = (lane & 3) * 2;
    constexpr int EP_GROUPS = (BN_T * BM) / 16;
    constexpr int EP_PASSES = (EP_GROUPS + THREADS - 1) / THREADS;
    if constexpr (GU) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt > 0) __syncthreads();
#pragma unroll
            for (int n = 0; n < NWARP_COLS; ++n) {
                const int j_base = cb + n * 8 + c0;
                sm.ep.sC[j_base + 0][r_lo] = cg[mt][n].x[0];
                sm.ep.sC[j_base + 1][r_lo] = cg[mt][n].x[1];
                sm.ep.sC[j_base + 0][r_hi] = cg[mt][n].x[2];
                sm.ep.sC[j_base + 1][r_hi] = cg[mt][n].x[3];
            }
            __syncthreads();
            float g[EP_PASSES][16];
#pragma unroll
            for (int p = 0; p < EP_PASSES; ++p) {
                const int idx = tid + p * THREADS;
                if (idx < EP_GROUPS) {
                    const int j = idx >> 2, grp = idx & 3, m0 = grp * 16;
                    const float xs = xrscale[j];
#pragma unroll
                    for (int k = 0; k < 16; ++k) g[p][k] = sm.ep.sC[j][m0 + k] * (wg_g[mt * BM + m0 + k] * xs);
                }
            }
            __syncthreads();
#pragma unroll
            for (int n = 0; n < NWARP_COLS; ++n) {
                const int j_base = cb + n * 8 + c0;
                sm.ep.sC[j_base + 0][r_lo] = cu[mt][n].x[0];
                sm.ep.sC[j_base + 1][r_lo] = cu[mt][n].x[1];
                sm.ep.sC[j_base + 0][r_hi] = cu[mt][n].x[2];
                sm.ep.sC[j_base + 1][r_hi] = cu[mt][n].x[3];
            }
            __syncthreads();
#pragma unroll
            for (int p = 0; p < EP_PASSES; ++p) {
                const int idx = tid + p * THREADS;
                if (idx >= EP_GROUPS) continue;
                const int j = idx >> 2, grp = idx & 3, m0 = grp * 16;
                const int a = arow[j];
                if (a < 0) continue;
                const float xs = xrscale[j];
                float act[16];
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float u = sm.ep.sC[j][m0 + k] * (wg_u[mt * BM + m0 + k] * xs);
                    const float gv = g[p][k];
                    act[k] = (gv / (1.0f + expf(-gv))) * u;
                }
                quant16_ep(act, acodes + int64_t(a) * (rows >> 1) + ((r0 + mt * BM + m0) >> 1),
                           ascales + int64_t(a) * (rows >> 4) + ((r0 + mt * BM + m0) >> 4));
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt > 0) __syncthreads();
#pragma unroll
            for (int n = 0; n < NWARP_COLS; ++n) {
                const int j_base = cb + n * 8 + c0;
                sm.ep.sC[j_base + 0][r_lo] = cg[mt][n].x[0];
                sm.ep.sC[j_base + 1][r_lo] = cg[mt][n].x[1];
                sm.ep.sC[j_base + 0][r_hi] = cg[mt][n].x[2];
                sm.ep.sC[j_base + 1][r_hi] = cg[mt][n].x[3];
            }
            __syncthreads();
#pragma unroll
            for (int p = 0; p < EP_PASSES; ++p) {
                const int idx = tid + p * THREADS;
                if (idx >= EP_GROUPS) continue;
                const int j = idx >> 2, grp = idx & 3, m0 = grp * 16;
                const int a = arow[j];
                if (a < 0) continue;
                const float xs = xrscale[j];
                if constexpr (DENSE) {
                    float * yf = static_cast<float *>(y_raw);
                    float o[16];
#pragma unroll
                    for (int k = 0; k < 16; ++k) o[k] = sm.ep.sC[j][m0 + k] * (wg_g[mt * BM + m0 + k] * xs);
                    if (r0 + mt * BM + m0 + 16 <= rows) {
                        float4 * dst = reinterpret_cast<float4 *>(yf + int64_t(a) * rows + r0 + mt * BM + m0);
                        const float4 * src = reinterpret_cast<const float4 *>(o);
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[2] = src[2];
                        dst[3] = src[3];
                    } else {
                        for (int k = 0; k < 16; ++k) {
                            const int rm = r0 + mt * BM + m0 + k;
                            if (rm < rows) yf[int64_t(a) * rows + rm] = o[k];
                        }
                    }
                } else {
                    __nv_bfloat16 * y = static_cast<__nv_bfloat16 *>(y_raw);
                    __nv_bfloat162 o[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float g0 = sm.ep.sC[j][m0 + 2 * k] * (wg_g[mt * BM + m0 + 2 * k] * xs);
                        const float g1 = sm.ep.sC[j][m0 + 2 * k + 1] * (wg_g[mt * BM + m0 + 2 * k + 1] * xs);
                        o[k] = __floats2bfloat162_rn(g0, g1);
                    }
                    uint4 * dst = reinterpret_cast<uint4 *>(y + int64_t(a) * rows + r0 + mt * BM + m0);
                    const uint4 * src = reinterpret_cast<const uint4 *>(o);
                    dst[0] = src[0];
                    dst[1] = src[1];
                }
            }
        }
    }
#endif
}

}  // namespace

bool nvfp4_mma_available() {
    static const int ok = [] {
        int dev = 0, ma = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
            return 0;
        if (ma < 10) return 0;
        int * d = nullptr;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return 0;
        fp4_probe_k<<<1, 1>>>(d);
        int h = 0;
        if (cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) h = 0;
        cudaFree(d);
        cudaGetLastError();
        return h;
    }();
    return ok != 0;
}

void nvfp4_quantize_act_h(const __half * x, int rows, int cols, uint8_t * codes, uint8_t * scales,
                          float * row_scale, cudaStream_t s) {
    if (rows <= 0) return;
    if (!x || !codes || !scales || !row_scale || cols <= 0 || cols % 64)
        throw std::invalid_argument("nvfp4_quantize_act_h: invalid arguments");
    nvfp4_quantize_act_h_k<<<unsigned(rows), 256, 0, s>>>(x, rows, cols, codes, scales, row_scale);
    ck(cudaPeekAtLastError());
}

void nvfp4_build_slot_tiles(const int * counts, int W, int bn, int * tile_slot, int * tile_j0,
                            int * tile_total, cudaStream_t s) {
    if (!counts || W <= 0 || bn <= 0 || !tile_slot || !tile_j0 || !tile_total)
        throw std::invalid_argument("nvfp4_build_slot_tiles: invalid arguments");
    nvfp4_build_slot_tiles_k<<<1, 256, 0, s>>>(counts, W, bn, tile_slot, tile_j0, tile_total);
    ck(cudaPeekAtLastError());
}

template <bool GU, int BN_T, int M_TILES, int BK_T, bool DENSE = false>
void launch_nvfp4_grouped(const uint8_t * wg, const uint8_t * auxg, const uint8_t * wu, const uint8_t * auxu,
                          int rows, int cols, bool tiled, const uint8_t * xcodes, const uint8_t * xscales,
                          const float * xrow, int topk, const int * counts, const int * groups, int cap,
                          const int * tile_slot, const int * tile_j0, int max_tiles, const int * tile_total,
                          uint8_t * acodes, uint8_t * ascales, void * y_raw, cudaStream_t s) {
    constexpr int threads = (BN_T == 8) ? 128 : 256;
    constexpr size_t smem = sizeof(Nvfp4Smem<GU, BN_T, M_TILES, BK_T>);
    static const bool attr = [] {
        tqllm_dev::set_dyn_smem(nvfp4_grouped_k<GU, BN_T, M_TILES, BK_T, DENSE>, sizeof(Nvfp4Smem<GU, BN_T, M_TILES, BK_T>),
                                "nvfp4_grouped_k");
        return true;
    }();
    (void) attr;
    const unsigned gx = unsigned((rows + BM * M_TILES - 1) / (BM * M_TILES));
    const unsigned gy = DENSE ? unsigned((cap + BN_T - 1) / BN_T) : unsigned(max_tiles);
    nvfp4_grouped_k<GU, BN_T, M_TILES, BK_T, DENSE><<<dim3(gx, gy), threads, smem, s>>>(
        wg, auxg, wu, auxu, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap,
        tile_slot, tile_j0, tile_total, acodes, ascales, y_raw);
}

void nvfp4_grouped_gateup_q(const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu,
                            int rows, int cols, bool tiled, const uint8_t * xcodes, const uint8_t * xscales,
                            const float * xrow, int topk, const int * counts, const int * groups, int cap, int W,
                            const int * tile_slot, const int * tile_j0, int max_tiles, const int * tile_total,
                            uint8_t * acodes, uint8_t * ascales, cudaStream_t s, int bn) {
    if (max_tiles <= 0 || rows <= 0) return;
    if (!wg || !auxg || !wu || !auxu || !xcodes || !xscales || !counts || !groups || !tile_slot || !tile_j0 || !tile_total ||
        !acodes || !ascales || rows % 64 || cols % 128 || topk <= 0 || cap <= 0 || W <= 0)
        throw std::invalid_argument("nvfp4_grouped_gateup_q: invalid shape or pointer");
    const auto * ag = static_cast<const uint8_t *>(auxg), * au = static_cast<const uint8_t *>(auxu);
    if (bn == 8) {
        launch_nvfp4_grouped<true, 8, 1, 128>(wg, ag, wu, au, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, acodes, ascales, nullptr, s);
    } else if (bn == 16) {
        launch_nvfp4_grouped<true, 16, 1, 128>(wg, ag, wu, au, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, acodes, ascales, nullptr, s);
    } else if (bn == 32) {
        if (rows % (BM * 2) == 0)
            launch_nvfp4_grouped<true, 32, 2, 128>(wg, ag, wu, au, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, acodes, ascales, nullptr, s);
        else
            launch_nvfp4_grouped<true, 32, 1, 64>(wg, ag, wu, au, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, acodes, ascales, nullptr, s);
    } else if (bn == 64) {
        if (rows % (BM * 2) == 0)
            launch_nvfp4_grouped<true, 64, 2, 128>(wg, ag, wu, au, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, acodes, ascales, nullptr, s);
        else
            launch_nvfp4_grouped<true, 64, 1, 128>(wg, ag, wu, au, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, acodes, ascales, nullptr, s);
    } else if (rows % (BM * 2) == 0) {
        launch_nvfp4_grouped<true, 128, 2, 128>(wg, ag, wu, au, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, acodes, ascales, nullptr, s);
    } else {
        launch_nvfp4_grouped<true, 128, 1, 64>(wg, ag, wu, au, rows, cols, tiled, xcodes, xscales, xrow, topk, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, acodes, ascales, nullptr, s);
    }
    ck(cudaPeekAtLastError());
}

void nvfp4_grouped_down(const uint8_t * wd, const void * auxd, int rows, int cols, bool tiled,
                        const uint8_t * xcodes, const uint8_t * xscales, const float * xrow,
                        const int * counts, const int * groups, int cap, int W,
                        const int * tile_slot, const int * tile_j0, int max_tiles, const int * tile_total,
                        __nv_bfloat16 * y, cudaStream_t s, int bn) {
    if (max_tiles <= 0 || rows <= 0) return;
    if (!wd || !auxd || !xcodes || !xscales || !counts || !groups || !tile_slot || !tile_j0 || !tile_total || !y ||
        rows % 64 || cols % 128 || cap <= 0 || W <= 0)
        throw std::invalid_argument("nvfp4_grouped_down: invalid shape or pointer");
    const auto * ad = static_cast<const uint8_t *>(auxd);
    if (bn == 8) {
        launch_nvfp4_grouped<false, 8, 1, 128>(wd, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, nullptr, nullptr, y, s);
    } else if (bn == 16) {
        launch_nvfp4_grouped<false, 16, 1, 128>(wd, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, nullptr, nullptr, y, s);
    } else if (bn == 32) {
        if (rows % (BM * 2) == 0)
            launch_nvfp4_grouped<false, 32, 2, 128>(wd, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, nullptr, nullptr, y, s);
        else
            launch_nvfp4_grouped<false, 32, 1, 64>(wd, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, nullptr, nullptr, y, s);
    } else if (bn == 64) {
        if (rows % (BM * 2) == 0)
            launch_nvfp4_grouped<false, 64, 2, 128>(wd, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, nullptr, nullptr, y, s);
        else
            launch_nvfp4_grouped<false, 64, 1, 128>(wd, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, nullptr, nullptr, y, s);
    } else if (rows % (BM * 2) == 0) {
        launch_nvfp4_grouped<false, 128, 2, 128>(wd, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, nullptr, nullptr, y, s);
    } else {
        launch_nvfp4_grouped<false, 128, 1, 64>(wd, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, counts, groups, cap, tile_slot, tile_j0, max_tiles, tile_total, nullptr, nullptr, y, s);
    }
    ck(cudaPeekAtLastError());
}

__device__ __forceinline__ uint32_t nvfp4_byte_h2(uint8_t b, uint32_t sc_h2) {
    const uint32_t lo = kE2m1H[b & 15], hi = kE2m1H[b >> 4];
    uint32_t h2 = lo | (hi << 16);
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(h2), "r"(sc_h2));
    return h2;
}

template <int BNF>
__global__ void __launch_bounds__(256) nvfp4_fp16_grouped_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    int rows, int cols, bool tiled, const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
    const int * __restrict__ counts, const int * __restrict__ groups, int cap, int topk, bool per_expert_input,
    const int * __restrict__ tile_slot, const int * __restrict__ tile_j0, const int * __restrict__ tile_total) {
    static_assert(BNF == 16 || BNF == 64, "nvfp4_fp16_grouped_k supports BNF in {16, 64}");
    constexpr int NT = BNF / 16;
    const int total = *tile_total;
    const int r0 = blockIdx.x * BM;
    if (r0 >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int mw = warp >> 1, nw = warp & 1;
    const int g = lane >> 2, t = lane & 3;
    const int aux_stride = (cols >> 4) + 4;
    const int64_t w_exp_bytes = int64_t(rows) * (cols >> 1);
    const int64_t aux_exp_bytes = int64_t(rows) * aux_stride;

    __shared__ __align__(16) __half sX[BNF][40];
    __shared__ int arow[BNF], atoks[BNF];
    __shared__ float wg_s[BM];

    for (int tile_idx = int(blockIdx.y); tile_idx < total; tile_idx += int(gridDim.y)) {
        const int e = tile_slot[tile_idx], j0 = tile_j0[tile_idx], cnt = min(BNF, counts[e] - j0);
        if (cnt <= 0) continue;
        const uint8_t * w_e = w + int64_t(e) * w_exp_bytes;
        const uint8_t * aux_e = aux + int64_t(e) * aux_exp_bytes;
        if (tid < BNF) {
            const int a = tid < cnt ? groups[int64_t(e) * cap + j0 + tid] : -1;
            arow[tid] = a;
            atoks[tid] = a >= 0 ? (per_expert_input ? a : a / topk) : -1;
        }
        if (tid >= BNF && tid < BNF + BM) {
            const int m = tid - BNF;
            wg_s[m] = (r0 + m < rows) ? *reinterpret_cast<const float *>(aux_e + int64_t(r0 + m) * aux_stride + (cols >> 4)) : 0.f;
        }
        __syncthreads();

        float c[NT][4] = {};
        const int ra = r0 + mw * 16 + g, rb = ra + 8;
        const bool va = ra < rows, vb = rb < rows;
        for (int k0 = 0; k0 < cols; k0 += 32) {
            if (tid < BNF * 4) {
                const int j = tid >> 2, h8 = (tid & 3) * 8, rid = atoks[j];
                *reinterpret_cast<uint4 *>(&sX[j][h8]) = rid >= 0
                    ? __ldg(reinterpret_cast<const uint4 *>(x + int64_t(rid) * cols + k0 + h8))
                    : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            const uint4 wa = va ? __ldg(reinterpret_cast<const uint4 *>(w_e + nvf4_off(ra, k0, cols, tiled))) : make_uint4(0, 0, 0, 0);
            const uint4 wb = vb ? __ldg(reinterpret_cast<const uint4 *>(w_e + nvf4_off(rb, k0, cols, tiled))) : make_uint4(0, 0, 0, 0);
            const uint16_t sca = va ? __ldg(reinterpret_cast<const uint16_t *>(aux_e + int64_t(ra) * aux_stride + (k0 >> 4))) : 0;
            const uint16_t scb = vb ? __ldg(reinterpret_cast<const uint16_t *>(aux_e + int64_t(rb) * aux_stride + (k0 >> 4))) : 0;

#pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                const uint16_t sah = __half_as_ushort(__float2half_rn(e4m3f(uint8_t((sca >> (k16 * 8)) & 0xff))));
                const uint16_t sbh = __half_as_ushort(__float2half_rn(e4m3f(uint8_t((scb >> (k16 * 8)) & 0xff))));
                const uint32_t sah2 = uint32_t(sah) | (uint32_t(sah) << 16);
                const uint32_t sbh2 = uint32_t(sbh) | (uint32_t(sbh) << 16);
                const uint32_t wa_lo = k16 ? wa.z : wa.x, wa_hi = k16 ? wa.w : wa.y;
                const uint32_t wb_lo = k16 ? wb.z : wb.x, wb_hi = k16 ? wb.w : wb.y;
                const uint32_t a0 = nvfp4_byte_h2(uint8_t((wa_lo >> (t * 8)) & 0xff), sah2);
                const uint32_t a1 = nvfp4_byte_h2(uint8_t((wb_lo >> (t * 8)) & 0xff), sbh2);
                const uint32_t a2 = nvfp4_byte_h2(uint8_t((wa_hi >> (t * 8)) & 0xff), sah2);
                const uint32_t a3 = nvfp4_byte_h2(uint8_t((wb_hi >> (t * 8)) & 0xff), sbh2);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const __half * xb = &sX[nw * (BNF / 2) + nt * 8 + g][k16 * 16];
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(xb + 2 * t);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(xb + 8 + 2 * t);
                    tqllm_dev::mma_f32_f16_k16r(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        const float ga = wg_s[mw * 16 + g], gb = wg_s[mw * 16 + 8 + g];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c0 = nw * (BNF / 2) + nt * 8 + 2 * t;
            if (c0 < cnt) {
                const int a0_idx = arow[c0];
                if (va) y[int64_t(a0_idx) * rows + ra] = __float2bfloat16_rn(c[nt][0] * ga);
                if (vb) y[int64_t(a0_idx) * rows + rb] = __float2bfloat16_rn(c[nt][2] * gb);
            }
            if (c0 + 1 < cnt) {
                const int a1_idx = arow[c0 + 1];
                if (va) y[int64_t(a1_idx) * rows + ra] = __float2bfloat16_rn(c[nt][1] * ga);
                if (vb) y[int64_t(a1_idx) * rows + rb] = __float2bfloat16_rn(c[nt][3] * gb);
            }
        }
        __syncthreads();
    }
}

struct Fp16TileWs {
    int * slot = nullptr;
    int * j0 = nullptr;
    int * total = nullptr;
    int cap = 0;
};

Fp16TileWs & fp16_tile_ws(int need) {
    static std::mutex mu;
    static std::unordered_map<int, Fp16TileWs> by_dev;
    int dev = 0;
    ck(cudaGetDevice(&dev));
    std::lock_guard<std::mutex> lk(mu);
    auto & w = by_dev[dev];
    if (w.cap < need) {
        if (w.cap) ck(cudaDeviceSynchronize());
        cudaFree(w.slot);
        cudaFree(w.j0);
        if (!w.total) ck(cudaMalloc(&w.total, sizeof(int)));
        const int ncap = std::max(need, 512);
        ck(cudaMalloc(&w.slot, size_t(ncap) * sizeof(int)));
        ck(cudaMalloc(&w.j0, size_t(ncap) * sizeof(int)));
        w.cap = ncap;
    }
    return w;
}

void nvfp4_fp16_grouped(const uint8_t * w, const void * aux, int rows, int cols, bool tiled,
                        const __half * x, __nv_bfloat16 * y,
                        const int * counts, const int * groups, int cap, int experts,
                        int topk, bool per_expert_input, cudaStream_t s,
                        int * tile_slot, int * tile_j0, int * tile_total) {
    if (!w || !aux || !x || !y || !counts || !groups || rows <= 0 || cols <= 0 || cols % (tiled ? 128 : 64) ||
        cap <= 0 || experts <= 0 || topk <= 0)
        throw std::invalid_argument("nvfp4_fp16_grouped: invalid shape or pointer");
    const int bnf = cap <= 16 ? 16 : 64;
    const int max_tiles = experts * ((cap + bnf - 1) / bnf);
    int * ts = tile_slot;
    int * tj = tile_j0;
    int * tt = tile_total;
    if (!ts || !tj || !tt) {
        auto & ws = fp16_tile_ws(max_tiles);
        ts = ws.slot; tj = ws.j0; tt = ws.total;
    }
    nvfp4_build_slot_tiles_k<<<1, 256, 0, s>>>(counts, experts, bnf, ts, tj, tt);
    ck(cudaPeekAtLastError());
    const unsigned gy = unsigned(std::min(max_tiles, 512));
    if (bnf == 16)
        nvfp4_fp16_grouped_k<16><<<dim3(unsigned((rows + BM - 1) / BM), gy), 256, 0, s>>>(
            w, static_cast<const uint8_t *>(aux), rows, cols, tiled, x, y, counts, groups, cap, topk, per_expert_input,
            ts, tj, tt);
    else
        nvfp4_fp16_grouped_k<64><<<dim3(unsigned((rows + BM - 1) / BM), gy), 256, 0, s>>>(
            w, static_cast<const uint8_t *>(aux), rows, cols, tiled, x, y, counts, groups, cap, topk, per_expert_input,
            ts, tj, tt);
    ck(cudaPeekAtLastError());
}

void nvfp4_dense_mma_f32(const uint8_t * w, const void * aux, int rows, int cols, bool tiled,
                         const uint8_t * xcodes, const uint8_t * xscales, const float * xrow,
                         int n, float * y, cudaStream_t s) {
    if (n <= 0 || rows <= 0) return;
    if (!w || !aux || !xcodes || !xscales || !y || (rows % 16) != 0 || (cols % 128) != 0)
        throw std::invalid_argument("nvfp4_dense_mma_f32: invalid shape or pointer");
    const auto * ad = static_cast<const uint8_t *>(aux);
    const bool m2 = (rows >= 128 && (rows % 128) == 0);
    if (n <= 16) {
        launch_nvfp4_grouped<false, 16, 1, 128, true>(
            w, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1,
            nullptr, nullptr, n, nullptr, nullptr, 0, nullptr, nullptr, nullptr, y, s);
    } else if (n <= 32) {
        if (m2) launch_nvfp4_grouped<false, 32, 2, 128, true>(w, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, nullptr, nullptr, n, nullptr, nullptr, 0, nullptr, nullptr, nullptr, y, s);
        else launch_nvfp4_grouped<false, 32, 1, 128, true>(w, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, nullptr, nullptr, n, nullptr, nullptr, 0, nullptr, nullptr, nullptr, y, s);
    } else if (n <= 64) {
        if (m2) launch_nvfp4_grouped<false, 64, 2, 128, true>(w, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, nullptr, nullptr, n, nullptr, nullptr, 0, nullptr, nullptr, nullptr, y, s);
        else launch_nvfp4_grouped<false, 64, 1, 128, true>(w, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, nullptr, nullptr, n, nullptr, nullptr, 0, nullptr, nullptr, nullptr, y, s);
    } else {
        if (m2) launch_nvfp4_grouped<false, 128, 2, 128, true>(w, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, nullptr, nullptr, n, nullptr, nullptr, 0, nullptr, nullptr, nullptr, y, s);
        else launch_nvfp4_grouped<false, 128, 1, 128, true>(w, ad, nullptr, nullptr, rows, cols, tiled, xcodes, xscales, xrow, 1, nullptr, nullptr, n, nullptr, nullptr, 0, nullptr, nullptr, nullptr, y, s);
    }
    ck(cudaPeekAtLastError());
}

}  // namespace tqllm_cuda
