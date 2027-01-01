// GGML_MXFP4 (type 39) routed-expert matvec, dedup, and grouped GEMM CUDA kernels (sm_80+, guarded via require_mma).
#include "mxfp4_common.cuh"
#include "common.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

using namespace tqllm_cuda::mxfp4_detail;

template <int kW>
__global__ void __launch_bounds__(128) mxfp4_expert_matvec_k(
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
        const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
        const __half * __restrict__ x,
        __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
        int rows, int k, const int * __restrict__ ids, int topk, bool per_expert) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    const int a = blockIdx.y;
    const int row = blockIdx.x * (128 / kW) + (threadIdx.x / kW);
    const int lane = threadIdx.x & (kW - 1);
    const int e = ids[a];
    if (row >= rows || e < 0) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    unsigned smask = 0xffffffffu;
    if constexpr (kW < 32) {
        smask = ((1u << kW) - 1u) << ((threadIdx.x & 31) & ~(kW - 1));
    }
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
    const uint8_t * sr = aux + row_idx * size_t(nb);
    const __half * xr = x + size_t(per_expert ? a : a / topk) * size_t(k);
    float acc = 0.f;
    for (int b = lane; b < nb; b += kW) {
        const uint4 q = __ldg(wr + b);
        const float d = e8m0(__ldg(sr + b));
        acc += dot32(q, d, xr + (b << 5));
    }
#pragma unroll
    for (int o = kW >> 1; o; o >>= 1) acc += __shfl_xor_sync(smask, acc, o, kW);
    if (lane == 0) y[size_t(a) * size_t(rows) + size_t(row)] = __float2bfloat16(acc);
#endif
}

constexpr int kDedupRowTile = 4;

#if !TQLLM_SM70_PATH
__device__ __forceinline__ float4 decode4_lut(uint32_t raw, const float * __restrict__ lut) {
    return make_float4(lut[raw & 15u], lut[(raw >> 8) & 15u], lut[(raw >> 16) & 15u], lut[(raw >> 24) & 15u]);
}

// 2D register-tiled 32-weight MXFP4 dot across R output rows x c_act activation columns (<= C).
// Shares FP16 activation loads and conversions across R rows while preserving dot32's exact FMA order.
// USE_LUT=false uses pure-INT32 decode4_f32 (0 LDS, optimal for nc=1,2); USE_LUT=true uses s_lut[16]
// (1:4 LDS:FFMA ratio on Ampere for C=4, keeping 0 register spills in 128 regs).
template <int R, int C, bool USE_LUT>
__device__ __forceinline__ void dot32_rc(
        const uint4 (&q)[R],
        const __half * __restrict__ x, const int (&xrow)[C], int c_act, int k, int col,
        const float * __restrict__ s_lut, float (&s)[R][C]) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) s[r][c] = 0.f;
    }
    auto step8 = [&](int pair, int sh, int off) {
        uint4 xv[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            if (c < c_act) xv[c] = __ldg(reinterpret_cast<const uint4 *>(x + size_t(xrow[c]) * size_t(k) + size_t(col + off)));
        }
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            float4 xf[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                if (c < c_act) xf[c] = hi ? unpack_h4_f4(xv[c].z, xv[c].w) : unpack_h4_f4(xv[c].x, xv[c].y);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t qw = hi ? ((pair == 0) ? q[r].y : q[r].w) : ((pair == 0) ? q[r].x : q[r].z);
                const float4 w4 = USE_LUT ? decode4_lut(qw >> sh, s_lut) : decode4_f32(qw >> sh);
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    if (c < c_act) s[r][c] = fma4_exact(w4, xf[c], s[r][c]);
                }
            }
        }
    };
    if constexpr (C > 2) {
        // Keep the 4-stage loop rolled for C=4 so sm_120+ schedulers do not hoist all 16 uint4 loads and spill.
#pragma unroll 1
        for (int st = 0; st < 4; ++st) step8(st & 1, (st & 2) ? 4 : 0, st << 3);
    } else {
        step8(0, 0, 0);
        step8(1, 0, 8);
        step8(0, 4, 16);
        step8(1, 4, 24);
    }
}
#endif

// Deduplicated expert matvec across up to kDedupCols (8) tokens sharing the same expert.
// Bit-identical to mxfp4_expert_matvec_k<kW>: same per-lane block walk, FMA order, and warp reduction.
// Tiles kDedupRowTile (4) output rows per subwarp x up to 4 columns per register tile, loading each
// MXFP4 weight block once from HBM even for nc = 5..8 with zero register spills on sm_86.
template <int kW>
__global__ void __launch_bounds__(128, 4) mxfp4_expert_matvec_dedup_k(
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
        const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
        const __half * __restrict__ x,
        __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
        int rows, int k, const int * __restrict__ dmap, int groups) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    __shared__ float s_lut[16];
    __shared__ float s_acc[tqllm_cuda::kDedupCols][kDedupRowTile][128];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = e2m1(threadIdx.x);
    __syncthreads();

    const int64_t row0_64 = (int64_t(blockIdx.x) * (128 / kW) + int64_t(threadIdx.x / kW)) * kDedupRowTile;
    const int lane = int(threadIdx.x) & (kW - 1);
    if (row0_64 >= rows) return;
    const int row0 = int(row0_64);
    const int r_act = min(kDedupRowTile, rows - row0);
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    unsigned smask = 0xffffffffu;
    if constexpr (kW < 32) {
        smask = ((1u << kW) - 1u) << ((threadIdx.x & 31) & ~(kW - 1));
    }
    auto reduce_store = [&](int out_row, int r, float v) {
#pragma unroll
        for (int o = kW >> 1; o; o >>= 1) v += __shfl_xor_sync(smask, v, o, kW);
        if (lane == 0 && r < r_act) {
            y[size_t(out_row) * size_t(rows) + size_t(row0 + r)] = __float2bfloat16(v);
        }
    };
    for (int gi = int(blockIdx.y); gi < groups; gi += int(gridDim.y)) {
        const int * rec = dmap + int64_t(gi) * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0) continue;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const size_t ri0 = size_t(e) * size_t(rows) + size_t(row0);
        const uint4 * wr0 = reinterpret_cast<const uint4 *>(w + ri0 * (size_t(k) >> 1));
        const uint8_t * sr0 = aux + ri0 * size_t(nb);

        auto load_q = [&](int b, uint4 (&q)[kDedupRowTile], float (&d)[kDedupRowTile]) {
#pragma unroll
            for (int r = 0; r < kDedupRowTile; ++r) {
                const bool ok = (r < r_act);
                const size_t off = size_t(r) * size_t(nb) + size_t(b);
                q[r] = ok ? __ldg(wr0 + off) : make_uint4(0u, 0u, 0u, 0u);
                d[r] = ok ? e8m0(__ldg(sr0 + off)) : 0.f;
            }
        };

        if (nc == 1) {
            const int xrow[1] = {rec[2]};
            float acc[kDedupRowTile][1] = {};
            for (int b = lane; b < nb; b += kW) {
                uint4 q[kDedupRowTile];
                float d[kDedupRowTile];
                load_q(b, q, d);
                float s[kDedupRowTile][1];
                dot32_rc<kDedupRowTile, 1, false>(q, x, xrow, 1, k, b << 5, s_lut, s);
#pragma unroll
                for (int r = 0; r < kDedupRowTile; ++r) acc[r][0] += s[r][0] * d[r];
            }
            const int out_row = rec[2 + tqllm_cuda::kDedupCols];
#pragma unroll
            for (int r = 0; r < kDedupRowTile; ++r) reduce_store(out_row, r, acc[r][0]);
            continue;
        }
        if (nc == 2) {
            const int xrow[2] = {rec[2], rec[3]};
            float acc[kDedupRowTile][2] = {};
            for (int b = lane; b < nb; b += kW) {
                uint4 q[kDedupRowTile];
                float d[kDedupRowTile];
                load_q(b, q, d);
                float s[kDedupRowTile][2];
                dot32_rc<kDedupRowTile, 2, false>(q, x, xrow, 2, k, b << 5, s_lut, s);
#pragma unroll
                for (int r = 0; r < kDedupRowTile; ++r) {
                    acc[r][0] += s[r][0] * d[r];
                    acc[r][1] += s[r][1] * d[r];
                }
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int out_row = rec[2 + tqllm_cuda::kDedupCols + c];
#pragma unroll
                for (int r = 0; r < kDedupRowTile; ++r) reduce_store(out_row, r, acc[r][c]);
            }
            continue;
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
#pragma unroll
            for (int r = 0; r < kDedupRowTile; ++r) s_acc[c][r][threadIdx.x] = 0.f;
        }
        for (int b = lane; b < nb; b += kW) {
            uint4 q[kDedupRowTile];
            float d[kDedupRowTile];
            load_q(b, q, d);
            const int col = b << 5;
#pragma unroll 1
            for (int cb = 0; cb < nc; cb += 4) {
                const int c_act = min(4, nc - cb);
                int xrow[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) xrow[c] = (c < c_act) ? rec[2 + cb + c] : 0;
                float s[kDedupRowTile][4];
                dot32_rc<kDedupRowTile, 4, true>(q, x, xrow, c_act, k, col, s_lut, s);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < c_act) {
#pragma unroll
                        for (int r = 0; r < kDedupRowTile; ++r) {
                            s_acc[cb + c][r][threadIdx.x] += s[r][c] * d[r];
                        }
                    }
                }
            }
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            const int out_row = rec[2 + tqllm_cuda::kDedupCols + c];
#pragma unroll
            for (int r = 0; r < kDedupRowTile; ++r) reduce_store(out_row, r, s_acc[c][r][threadIdx.x]);
        }
    }
#endif
}

// High-throughput double-buffered Ampere+ grouped MXFP4 GEMM:
// - 128 output rows x 64 token assignments x 64 K (2 MXFP4 blocks per stage, contiguous 32 B sectors),
//   256 threads (8 warps) with dynamic in-CTA warp layout:
//     * tile_cnt <= 32: 8x1 warps (16 rows x 32 cols per warp, M_ITERS=1) -> 100% warp utilization on narrow tiles
//     * tile_cnt >  32: 4x2 warps (32 rows x 32 cols per warp, M_ITERS=2) -> single weight read for up to 64 tokens
// - Stages raw 4-bit weights via cp.async into bank-free Wraw[2][2][128][16] (16 B/row = 4 banks -> 0 conflicts
//   across g=0..7) and XOR-swizzled FP16 activations via cp.async + ldmatrix.x4, decoding E2M1 nibbles in registers
//   with exact FP32-accumulated mma.m16n8k16 and per-block FP32 e8m0 scaling (overflow/underflow-proof).
// - Static SMEM = 25.0 KiB (25,600 B <= 48 KiB, zero opt-in needed; 2 CTAs/SM on sm_86 and sm_120, STACK:0).
constexpr int kMxfp4Gm = 128, kMxfp4Gn = 64, kMxfp4Gk = 64;
constexpr int kMxfp4KChunks = kMxfp4Gk / 8;
[[maybe_unused]] constexpr int kMxfp4SwzMask = kMxfp4KChunks - 1;
constexpr int kMxfp4Cld = kMxfp4Gm + 8;

struct Mxfp4TileBatch {
    static constexpr int kMax = 256;  // 256 * 12 B = 3072 B < 4 KiB CUDA kernel param limit
    struct Tile { int e, j0, cnt; };
    Tile tiles[kMax];
    static Tile pack(int e, int j0, int cnt) noexcept { return {e, j0, cnt}; }
    __device__ static void unpack(const Tile & t, int & e, int & j0, int & cnt) noexcept {
        e = t.e;
        j0 = t.j0;
        cnt = t.cnt;
    }
};

struct Mxfp4PackedTileBatch {
    static_assert(kMxfp4Gn == 64, "Mxfp4PackedTileBatch assumes 64-column tiles");
    static constexpr int kMax = 768;  // 768 * 4 B = 3072 B < 4 KiB CUDA kernel param limit
    static constexpr int kMaxExperts = 16384;
    static constexpr int kMaxCapacity = 262144;  // (j0 >> 6) fits in 12 bits for j0 <= 262080
    uint32_t tiles[kMax];
    static uint32_t pack(int e, int j0, int cnt) noexcept {
        return (uint32_t(e) & 0x3FFFu) |
               ((uint32_t(j0 >> 6) & 0xFFFu) << 14) |
               ((uint32_t(cnt - 1) & 0x3Fu) << 26);
    }
    __device__ static void unpack(uint32_t v, int & e, int & j0, int & cnt) noexcept {
        e = int(v & 0x3FFFu);
        j0 = int((v >> 14) & 0xFFFu) << 6;
        cnt = int((v >> 26) & 0x3Fu) + 1;
    }
};

struct Mxfp4PipeSmem {
    __align__(128) uint8_t Wraw[2][2][kMxfp4Gm][16];
    __align__(128) __half Xs[2][kMxfp4Gn * kMxfp4Gk];
    __align__(16) uint8_t Waux[2][2][kMxfp4Gm];
};

union Mxfp4GemmSmem {
    Mxfp4PipeSmem p;
    __align__(128) uint16_t sC[kMxfp4Gn][kMxfp4Cld];
};

static_assert(sizeof(Mxfp4PipeSmem) >= sizeof(uint16_t) * kMxfp4Gn * kMxfp4Cld,
              "Mxfp4GemmSmem epilogue alias must fit inside pipeline SMEM");

#if !TQLLM_SM70_PATH
// Decode 4 packed MXFP4 bytes' low nibbles -> (lo_a, lo_b) and high nibbles -> (hi_a, hi_b) as packed __half2 u32s.
__device__ __forceinline__ void decode4_u32(uint32_t packed,
                                            uint32_t & lo_a, uint32_t & lo_b,
                                            uint32_t & hi_a, uint32_t & hi_b) {
    __half2 h_la, h_lb, h_ha, h_hb;
    decode4(packed, h_la, h_lb, h_ha, h_hb);
    lo_a = *reinterpret_cast<const uint32_t *>(&h_la);
    lo_b = *reinterpret_cast<const uint32_t *>(&h_lb);
    hi_a = *reinterpret_cast<const uint32_t *>(&h_ha);
    hi_b = *reinterpret_cast<const uint32_t *>(&h_hb);
}

template <bool FUSED_ACT>
__device__ __forceinline__ uint16_t pack_mxfp4_gemm_out(float acc, float clamp_scale) {
    const __nv_bfloat16 bv = __float2bfloat16(acc);
    if constexpr (FUSED_ACT) {
        const float bx = __bfloat162float(bv);
        float act = 0.0f;
        if (bx > 0.0f) {
            const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(bx / clamp_scale)) : bx;
            act = c * c;
        }
        return __half_as_ushort(__float2half(act));
    } else {
        return __bfloat16_as_ushort(bv);
    }
}
#endif

template <bool FUSED_ACT>
__device__ __forceinline__ void mxfp4_gemm_run_tile(
        const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
        const __half * __restrict__ x, uint16_t * __restrict__ y16,
        int rows, int k, const int * __restrict__ groups, int capacity,
        int topk, bool per_expert, int r0, int e, int j0, int tile_cnt, float clamp_scale,
        Mxfp4GemmSmem & sm, int * arow, int * xrow_s) {
#if TQLLM_SM70_PATH
    (void)w; (void)aux; (void)x; (void)y16; (void)rows; (void)k; (void)groups; (void)capacity;
    (void)topk; (void)per_expert; (void)r0; (void)e; (void)j0; (void)tile_cnt; (void)clamp_scale;
    (void)sm; (void)arow; (void)xrow_s;
    tqllm_dev::sm70::no_tensor_mma();
#else
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nb = k >> 5;

    // Callers guarantee 1 <= tile_cnt <= 64, so n_act is always in [1, 4] for every warp.
    const bool is_narrow = (tile_cnt <= 32);
    const int wm = is_narrow ? (warp * 16) : ((warp & 3) * 32);
    const int wn = is_narrow ? 0 : ((warp >> 2) * 32);
    const int m_iters = is_narrow ? 1 : 2;
    const int n_act = min(4, (tile_cnt - wn + 7) >> 3);
    const int pad8 = min(kMxfp4Gn, (tile_cnt + 7) & ~7);

    if (tid < kMxfp4Gn) {
        const int a = (tid < tile_cnt) ? groups[size_t(e) * size_t(capacity) + size_t(j0) + size_t(tid)] : -1;
        arow[tid] = a;
        xrow_s[tid] = (a >= 0) ? (per_expert ? a : (a / topk)) : -1;
    }
    __syncthreads();

    auto xs_ptr = [&](int st, int r, int c) -> __half * {
        return &sm.p.Xs[st][r * kMxfp4Gk + ((c ^ (r & kMxfp4SwzMask)) << 3)];
    };
    const size_t w_row_stride = size_t(k) >> 1;
    const size_t e_row_base = size_t(e) * size_t(rows);

    auto stage_all = [&](int st, int b_base) {
        const int rw = tid >> 1;
        const int sb = tid & 1;
        const int blk = b_base + sb;
        const bool ok = (r0 + rw < rows) && (blk < nb);
        const size_t ri = e_row_base + size_t(ok ? (r0 + rw) : 0);
        const void * wsrc = ok ? (w + ri * w_row_stride + size_t(blk) * 16u) : w;
        tqllm_dev::cp_async_cg16(&sm.p.Wraw[st][sb][rw][0], wsrc, ok ? 16 : 0);
        sm.p.Waux[st][sb][rw] = ok ? __ldg(aux + ri * size_t(nb) + size_t(blk)) : 0u;

        const int tot_x = pad8 * kMxfp4KChunks;
        for (int idx = tid; idx < tot_x; idx += 256) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int xblk = b_base + (c >> 2);
            const int xr = xrow_s[r];
            const bool xok = (xr >= 0) && (xblk < nb);
            const __half * xsrc = xok ? (x + size_t(xr) * size_t(k) + size_t(b_base) * 32u + size_t(c) * 8u) : x;
            tqllm_dev::cp_async_cg16(xs_ptr(st, r, c), xsrc, xok ? 16 : 0);
        }
        tqllm_dev::cp_async_commit();
    };

    float acc[2][4][4] = {};

    stage_all(0, 0);
    tqllm_dev::cp_async_wait<0>();
    __syncthreads();

    const int n_stages = (nb + 1) >> 1;
    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        const int nxt = cur ^ 1;
        const int b0 = st * 2;
        if (st + 1 < n_stages) stage_all(nxt, b0 + 2);

#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            if (b0 + sb >= nb) break;
            const int c_off = sb * 4;
            uint32_t bfrag[4][4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (ni < n_act) {
                    const int r = wn + ni * 8 + (lane & 7);
                    const int c = c_off + (lane >> 3);
                    tqllm_dev::ldsm_x4(bfrag[ni], xs_ptr(cur, r, c));
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (mi >= m_iters) break;
                const int rr0 = wm + mi * 16 + g;
                const int rr1 = rr0 + 8;
                const uint16_t * p0_16 = reinterpret_cast<const uint16_t *>(&sm.p.Wraw[cur][sb][rr0][0]);
                const uint16_t * p1_16 = reinterpret_cast<const uint16_t *>(&sm.p.Wraw[cur][sb][rr1][0]);
                const uint32_t pk0 = uint32_t(p0_16[t]) | (uint32_t(p0_16[t + 4]) << 16);
                const uint32_t pk1 = uint32_t(p1_16[t]) | (uint32_t(p1_16[t + 4]) << 16);
                uint32_t a00, a02, a10, a12, a01, a03, a11, a13;
                decode4_u32(pk0, a00, a02, a10, a12);
                decode4_u32(pk1, a01, a03, a11, a13);
                const float fs0 = e8m0(sm.p.Waux[cur][sb][rr0]);
                const float fs1 = e8m0(sm.p.Waux[cur][sb][rr1]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_act) {
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        tqllm_dev::mma_f16(d, a00, a01, a02, a03, bfrag[ni][0], bfrag[ni][1]);
                        tqllm_dev::mma_f16(d, a10, a11, a12, a13, bfrag[ni][2], bfrag[ni][3]);
                        acc[mi][ni][0] = fmaf(fs0, d[0], acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(fs0, d[1], acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(fs1, d[2], acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(fs1, d[3], acc[mi][ni][3]);
                    }
                }
            }
        }

        if (st + 1 < n_stages) {
            tqllm_dev::cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Coalesced 16-bit epilogue reusing PipeSmem (25,088 B >= 64 * 136 * 2 = 17,408 B).
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        if (mi >= m_iters) break;
        const int rr0 = wm + mi * 16 + g;
        const int rr1 = rr0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (ni < n_act) {
                const int cc0 = wn + ni * 8 + 2 * t;
                sm.sC[cc0][rr0]     = pack_mxfp4_gemm_out<FUSED_ACT>(acc[mi][ni][0], clamp_scale);
                sm.sC[cc0 + 1][rr0] = pack_mxfp4_gemm_out<FUSED_ACT>(acc[mi][ni][1], clamp_scale);
                sm.sC[cc0][rr1]     = pack_mxfp4_gemm_out<FUSED_ACT>(acc[mi][ni][2], clamp_scale);
                sm.sC[cc0 + 1][rr1] = pack_mxfp4_gemm_out<FUSED_ACT>(acc[mi][ni][3], clamp_scale);
            }
        }
    }
    __syncthreads();

    const bool fast_vec = (r0 + kMxfp4Gm <= rows) && ((rows & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(y16) & 7u) == 0u);
    for (int c = warp; c < tile_cnt; c += 8) {
        const int a = arow[c];
        if (a < 0) continue;
        uint16_t * ydst = y16 + size_t(a) * size_t(rows) + size_t(r0);
        if (fast_vec) {
            reinterpret_cast<uint2 *>(ydst)[lane] = reinterpret_cast<const uint2 *>(&sm.sC[c][0])[lane];
        } else {
            for (int r = lane; r < kMxfp4Gm; r += 32) {
                if (r0 + r < rows) ydst[r] = sm.sC[c][r];
            }
        }
    }
    __syncthreads();
#endif
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256, 2) mxfp4_expert_gemm_k(
        const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
        const __half * __restrict__ x, uint16_t * __restrict__ y16,
        int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
        int capacity, int tiles, int64_t total_y, int topk, bool per_expert, float clamp_scale) {
    __shared__ Mxfp4GemmSmem sm;
    __shared__ int arow[kMxfp4Gn];
    __shared__ int xrow_s[kMxfp4Gn];

    const int r0 = int(blockIdx.x) * kMxfp4Gm;
    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kMxfp4Gn;
        const int tile_cnt = min(min(counts[e], capacity) - j0, kMxfp4Gn);
        if (tile_cnt <= 0) continue;
        mxfp4_gemm_run_tile<FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity, topk, per_expert,
                                       r0, e, j0, tile_cnt, clamp_scale, sm, arow, xrow_s);
    }
}

template <bool FUSED_ACT, class Batch>
__global__ void __launch_bounds__(256, 2) mxfp4_expert_gemm_batch_k(
        const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
        const __half * __restrict__ x, uint16_t * __restrict__ y16,
        int rows, int k, const int * __restrict__ groups,
        int capacity, Batch batch, int n_tiles, int topk, bool per_expert, float clamp_scale) {
    __shared__ Mxfp4GemmSmem sm;
    __shared__ int arow[kMxfp4Gn];
    __shared__ int xrow_s[kMxfp4Gn];

    const int y_idx = int(blockIdx.y);
    if (y_idx >= n_tiles) return;
    int e, j0, tile_cnt;
    Batch::unpack(batch.tiles[y_idx], e, j0, tile_cnt);
    if (tile_cnt <= 0) return;
    const int r0 = int(blockIdx.x) * kMxfp4Gm;
    mxfp4_gemm_run_tile<FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity, topk, per_expert,
                                   r0, e, j0, tile_cnt, clamp_scale, sm, arow, xrow_s);
}

template <bool FUSED_ACT, class Batch>
void launch_mxfp4_expert_gemm_batched(unsigned gx, const void * w, const void * aux, const __half * x,
                                      uint16_t * y16, int rows, int k, const int * host_counts,
                                      const int * groups, int capacity, int experts, int topk,
                                      bool per_expert_input, float clamp_scale, cudaStream_t s) {
    Batch batch{};
    int n_tiles = 0;
    auto flush = [&]() {
        if (n_tiles <= 0) return;
        const dim3 grid(gx, unsigned(n_tiles), 1u);
        mxfp4_expert_gemm_batch_k<FUSED_ACT, Batch><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y16, rows, k, groups, capacity, batch, n_tiles, topk, per_expert_input, clamp_scale);
        n_tiles = 0;
    };
    for (int e = 0; e < experts; ++e) {
        const int64_t c = int64_t(std::min(host_counts[e], capacity));
        for (int64_t j0 = 0; j0 < c; j0 += kMxfp4Gn) {
            const int tc = int(std::min<int64_t>(c - j0, kMxfp4Gn));
            batch.tiles[n_tiles++] = Batch::pack(e, int(j0), tc);
            if (n_tiles == Batch::kMax) flush();
        }
    }
    flush();
}

template <bool FUSED_ACT>
void launch_mxfp4_expert_gemm(const char * name, const void * w, const void * aux, const __half * x,
                              uint16_t * y16, int rows, int k, const int * counts, const int * host_counts,
                              const int * groups, int capacity, int experts, int topk,
                              bool per_expert_input, float clamp_scale, cudaStream_t s) {
    tqllm::require_mma(name);
    if (experts <= 0 || capacity <= 0) return;
    if (!w || !aux || !x || !y16 || (!host_counts && !counts) || !groups || rows <= 0 || k <= 0 || (k & 31) || topk <= 0)
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    const unsigned gx = unsigned((int64_t(rows) + kMxfp4Gm - 1) / kMxfp4Gm);
    if (!host_counts) {
        const int tiles = int((int64_t(capacity) + kMxfp4Gn - 1) / kMxfp4Gn);
        const int64_t total_y = int64_t(experts) * int64_t(tiles);
        const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
        mxfp4_expert_gemm_k<FUSED_ACT><<<dim3(gx, gy, 1u), 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y16, rows, k, counts, groups, capacity, tiles, total_y, topk, per_expert_input, clamp_scale);
        return;
    }
    if (experts <= Mxfp4PackedTileBatch::kMaxExperts && capacity <= Mxfp4PackedTileBatch::kMaxCapacity) {
        launch_mxfp4_expert_gemm_batched<FUSED_ACT, Mxfp4PackedTileBatch>(
            gx, w, aux, x, y16, rows, k, host_counts, groups, capacity, experts, topk, per_expert_input, clamp_scale, s);
    } else {
        launch_mxfp4_expert_gemm_batched<FUSED_ACT, Mxfp4TileBatch>(
            gx, w, aux, x, y16, rows, k, host_counts, groups, capacity, experts, topk, per_expert_input, clamp_scale, s);
    }
}

void validate_mxfp4_expert_args(const char * name, const void * wa, const void * auxa,
                                const void * wb, const void * auxb, const __half * x,
                                const __nv_bfloat16 * ya, const __nv_bfloat16 * yb,
                                bool paired, int rows, int k, bool extra_ok) {
    tqllm::require_mma(name);
    if (!wa || !auxa || !x || !ya || !extra_ok || (paired && (!wb || !auxb || !yb)) ||
        rows <= 0 || k <= 0 || (k & 31))
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    if ((reinterpret_cast<uintptr_t>(wa) & 15u) != 0 ||
        (paired && (reinterpret_cast<uintptr_t>(wb) & 15u) != 0) ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
}

template <class Fn>
void dispatch_mxfp4_kw(int k, Fn && fn) {
    if ((k >> 5) <= 24) fn(std::integral_constant<int, 8>{});
    else if ((k >> 5) <= 64) fn(std::integral_constant<int, 16>{});
    else fn(std::integral_constant<int, 32>{});
}

void launch_mxfp4_expert_matvec(const char * name, const void * wa, const void * auxa,
                                const void * wb, const void * auxb, const __half * x,
                                __nv_bfloat16 * ya, __nv_bfloat16 * yb, bool paired,
                                int rows, int k, const int * ids, int n, int topk,
                                bool per_expert_input, cudaStream_t s) {
    validate_mxfp4_expert_args(name, wa, auxa, wb, auxb, x, ya, yb, paired, rows, k, ids && n > 0 && topk > 0);
    if (int64_t(n) * topk > 65535)
        throw std::invalid_argument(std::string(name) + ": n * topk exceeds the grid limit");
    const unsigned gy = unsigned(n * topk);
    const unsigned gz = paired ? 2u : 1u;
    dispatch_mxfp4_kw(k, [&](auto kw_tag) {
        constexpr int kW = decltype(kw_tag)::value;
        constexpr int rpb = 128 / kW;
        const dim3 grid(unsigned((int64_t(rows) + rpb - 1) / rpb), gy, gz);
        mxfp4_expert_matvec_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, ids, topk, per_expert_input);
    });
}

void launch_mxfp4_expert_matvec_dedup(const char * name, const void * wa, const void * auxa,
                                      const void * wb, const void * auxb, const __half * x,
                                      __nv_bfloat16 * ya, __nv_bfloat16 * yb, bool paired,
                                      int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    validate_mxfp4_expert_args(name, wa, auxa, wb, auxb, x, ya, yb, paired, rows, k, dmap && groups > 0);
    const unsigned gy = unsigned(groups < tqllm_cuda::kDedupGridGroups ? groups : tqllm_cuda::kDedupGridGroups);
    const unsigned gz = paired ? 2u : 1u;
    dispatch_mxfp4_kw(k, [&](auto kw_tag) {
        constexpr int kW = decltype(kw_tag)::value;
        constexpr int rpb = (128 / kW) * kDedupRowTile;
        const dim3 grid(unsigned((int64_t(rows) + rpb - 1) / rpb), gy, gz);
        mxfp4_expert_matvec_dedup_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, dmap, groups);
    });
}

}  // namespace

namespace tqllm_cuda {

void mxfp4_expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) {
    launch_mxfp4_expert_matvec("mxfp4_expert_matvec", w, aux, nullptr, nullptr, x, y, nullptr, false,
                               rows, k, ids, n, topk, per_expert_input, s);
}

void mxfp4_expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, const int * ids, int n, int topk, cudaStream_t s) {
    launch_mxfp4_expert_matvec("mxfp4_expert_matvec2", wa, auxa, wb, auxb, x, ya, yb, true,
                               rows, k, ids, n, topk, false, s);
}

void mxfp4_expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                               int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    launch_mxfp4_expert_matvec_dedup("mxfp4_expert_matvec_dedup", w, aux, nullptr, nullptr, x, y, nullptr, false,
                                     rows, k, dmap, groups, s);
}

void mxfp4_expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                                const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    launch_mxfp4_expert_matvec_dedup("mxfp4_expert_matvec_dedup2", wa, auxa, wb, auxb, x, ya, yb, true,
                                     rows, k, dmap, groups, s);
}

void mxfp4_expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                       int rows, int k, const int * counts, const int * groups, int capacity,
                       int experts, int topk, bool per_expert_input, cudaStream_t s) {
    launch_mxfp4_expert_gemm<false>("mxfp4_expert_gemm", w, aux, x, reinterpret_cast<uint16_t *>(y),
                                    rows, k, counts, nullptr, groups, capacity, experts, topk,
                                    per_expert_input, 0.0f, s);
}

void mxfp4_expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                        int rows, int k, const int * counts, const int * host_counts,
                                        const int * groups, int capacity, int experts, int topk,
                                        bool per_expert_input, cudaStream_t s) {
    launch_mxfp4_expert_gemm<false>("mxfp4_expert_gemm_with_host_counts", w, aux, x,
                                    reinterpret_cast<uint16_t *>(y), rows, k, counts, host_counts,
                                    groups, capacity, experts, topk, per_expert_input, 0.0f, s);
}

void mxfp4_expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                          int rows, int k, float clamp_scale, const int * counts,
                                          const int * host_counts, const int * groups, int capacity,
                                          int experts, int topk, bool per_expert_input, cudaStream_t s) {
    launch_mxfp4_expert_gemm<true>("mxfp4_expert_gemm_clamped_relu_sqr_h", w, aux, x,
                                   reinterpret_cast<uint16_t *>(y), rows, k, counts, host_counts,
                                   groups, capacity, experts, topk, per_expert_input, clamp_scale, s);
}

}  // namespace tqllm_cuda
