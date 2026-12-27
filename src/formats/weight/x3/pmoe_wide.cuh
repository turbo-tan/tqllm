#pragma once
// pmoe_wide.cuh: register-direct wide K-tiled prompt-chunk MoE GEMV for X3 codecs (BN = 64 and BN = 128).
//
// Each CTA owns one 128-output-column group (8 warps x 16 cols, WNT = 1) and tiles K in K_TILE slices
// (K_TILE = 8 for BN = 64; K_TILE = 4 for BN = 128) using a double-buffered 32 KiB static shared-memory
// activation stage (`s_a`) loaded via `cp.async.cg` with XOR-swizzled bank-conflict-free `ldmatrix.x4`
// reads (compile-time compatible with `< sm_80` via `sm70_compat.cuh`; runtime requires `sm_80+`).
//
// Trellis weights are decoded directly in registers two K-slices at a time (one FOLD = 2 pair) and swept
// across BN/16 pairs of 16 tokens with only 4 live half2 accumulator registers (`ch0`, `ch1`), keeping
// static SMEM at ~32.1 KiB (`32,880 B`, no dynamic opt-in needed) and avoiding any `s_w` staging or spill.
// Exact bit-for-bit parity with narrow `xw_pmoe_gemv` is preserved for both:
//   - `FUSED_OUT = true` (`kparts == 1`): reuses `s_a` in 32-token waves (padded stride 132) to compute
//     `H128(acc) * svh` and write BF16 straight to `y`, eliminating `P` global traffic and `xw_pmoe_out`;
//   - `FUSED_OUT = false` (`kparts > 1`): writes per-kpart FP32 partials to `P` for `xw_pmoe_out`.
#include "x3_dispatch_internal.cuh"
#include "gemv_window.cuh"

namespace tqllm {
namespace x3 {

__device__ __forceinline__ int xw_pmoe_swiz_c4(int row, int c4) { return c4 ^ (row & 7); }

template <int K_TILE>
__device__ __forceinline__ void xw_pmoe_load_a_pair(const uint32_t* s_a, int n_base, int ks_local, int lane,
                                                    uint32_t (&a_reg)[4]) {
    constexpr int ROW_U32 = K_TILE * 8;
    const int row = n_base + ((lane >> 4) & 1) * 8 + (lane & 7);
    const int c4 = ks_local * 2 + ((lane >> 3) & 1);
    const int sc4 = xw_pmoe_swiz_c4(row, c4);
    tqllm_dev::ldsm_x4(a_reg, s_a + row * ROW_U32 + sc4 * 4);
}

// Keep register usage within the 2-CTA/SM occupancy ceiling (32.1 KiB static SMEM already caps sm_86/89/120
// at 2 CTAs/SM) without forcing heavy K5/K6 codecs to spill.
template <class Codec, int BN>
constexpr int xw_pmoe_reg_min_blocks() {
    if constexpr (BN == 128) return Codec::u32words <= 40 ? 2 : 1;
    return Codec::u32words <= 32 ? 2 : 1;
}

template <class Codec, int BN, int K_TILE, bool FUSED_OUT>
__device__ __forceinline__ void xw_pmoe_reg_kloop(const XwPart& P, int group, int kp, int cols, uint32_t* s_a,
                                                  float2 (&acc)[BN / 8][2]) {
    constexpr int N_PAIRS = BN / 16;
    constexpr int ROW_U4 = K_TILE * 2;
    constexpr int ROW_U32 = K_TILE * 8;
    constexpr int STAGE_U32 = BN * ROW_U32;
    constexpr int TOT_U4 = BN * ROW_U4;
    constexpr bool PACKED = Codec::packed_wnt(1);
    constexpr int TWORDS = Codec::u32words;
    constexpr int RAW_LOADS = Codec::loads(1);
    constexpr int LOADS = (RAW_LOADS > 0) ? RAW_LOADS : 1;
    constexpr int LD_LANES = (RAW_LOADS > 0) ? Codec::ld_lanes_wnt(1) : TWORDS;
    constexpr int LSTRIDE = (RAW_LOADS > 0) ? Codec::ld_stride_wnt(1) : TWORDS;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const typename Codec::Lane codec(lane);
    const half2 hzero = __half2half2(__ushort_as_half(0));
    const int col_u4 = cols >> 3;
    const int ntiles = P.rows >> 4;
    const int k_slices = FUSED_OUT ? (cols >> 4) : ((cols >> 4) / P.kparts);
    const int n_tiles_k = (k_slices + K_TILE - 1) / K_TILE;
    const int ks0 = FUSED_OUT ? 0 : (kp * k_slices);
    const size_t slice_stride = (size_t) ntiles * TWORDS;
    const uint32_t* bp = P.B + (size_t) x3_tile_offset(ks0, group * 8 + warp, ntiles) * TWORDS + lane;
    const int nv = P.nv;
    const uint4* a_src_base = reinterpret_cast<const uint4*>(P.A) + (size_t) ks0 * 2;

    auto ld_b = [&](int ks, int l) -> uint32_t {
        if constexpr (LD_LANES < 32)
            return lane < LD_LANES ? __ldcs(bp + (size_t) ks * slice_stride + l * LSTRIDE) : 0u;
        else
            return __ldcs(bp + (size_t) ks * slice_stride + l * LSTRIDE);
    };
    auto stage_a = [&](int kt, int buf_idx) {
        uint32_t* dst = s_a + buf_idx * STAGE_U32;
        const int ks_base = kt * K_TILE;
        const int cur_u4 = min(K_TILE, k_slices - ks_base) * 2;
        const uint4* src = a_src_base + (size_t) ks_base * 2;
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOT_U4; idx += 256) {
            const int r = idx / ROW_U4;
            const int c4 = idx % ROW_U4;
            const int sc4 = xw_pmoe_swiz_c4(r, c4);
            void* dp = dst + r * ROW_U32 + sc4 * 4;
            if (r < nv && c4 < cur_u4) tqllm_dev::cp_async_cg16(dp, src + (size_t) r * col_u4 + c4, 16);
            else tqllm_dev::cp_async_cg16(dp, src, 0);
        }
        tqllm_dev::cp_async_commit();
    };

    if (n_tiles_k > 0) stage_a(0, 0);
    uint32_t bw0[LOADS], bw1[LOADS];
    if (k_slices > 0) {
        #pragma unroll
        for (int l = 0; l < LOADS; ++l) bw0[l] = ld_b(0, l);
        if (k_slices > 1) {
            #pragma unroll
            for (int l = 0; l < LOADS; ++l) bw1[l] = ld_b(1, l);
        }
    }
    if (n_tiles_k > 0) {
        tqllm_dev::cp_async_wait<0>();
        __syncthreads();
    }

    for (int kt = 0; kt < n_tiles_k; ++kt) {
        const int cur_buf = kt & 1;
        const int ks_base = kt * K_TILE;
        const int cur_ks = min(K_TILE, k_slices - ks_base);
        const uint32_t* sa_cur = s_a + cur_buf * STAGE_U32;

        if (kt + 1 < n_tiles_k) stage_a(kt + 1, cur_buf ^ 1);

        #pragma unroll
        for (int p = 0; p < K_TILE; p += 2) {
            if (p >= cur_ks) break;
            const int ks_cur = ks_base + p;
            const bool has_p1 = (p + 1 < cur_ks);
            const bool has_next_pair = (ks_cur + 2 < k_slices);

            FragB f0_a, f1_a, f0_b, f1_b;
            codec.template tile<PACKED>(bw0, 0, f0_a, f1_a);
            if (has_p1) codec.template tile<PACKED>(bw1, 0, f0_b, f1_b);

            if (has_next_pair) {
                #pragma unroll
                for (int l = 0; l < LOADS; ++l) bw0[l] = ld_b(ks_cur + 2, l);
                if (ks_cur + 3 < k_slices) {
                    #pragma unroll
                    for (int l = 0; l < LOADS; ++l) bw1[l] = ld_b(ks_cur + 3, l);
                }
            }

            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                uint32_t a0[4];
                xw_pmoe_load_a_pair<K_TILE>(sa_cur, np * 16, p, lane, a0);
                FragCh ch0, ch1;
                ch0[0] = ch0[1] = hzero;
                ch1[0] = ch1[1] = hzero;
                xw_mma(f0_a, f1_a, a0[0], a0[1], ch0);
                xw_mma(f0_a, f1_a, a0[2], a0[3], ch1);
                if (has_p1) {
                    uint32_t a1[4];
                    xw_pmoe_load_a_pair<K_TILE>(sa_cur, np * 16, p + 1, lane, a1);
                    xw_mma(f0_b, f1_b, a1[0], a1[1], ch0);
                    xw_mma(f0_b, f1_b, a1[2], a1[3], ch1);
                }
                acc[np * 2 + 0][0].x += __low2float(ch0[0]);
                acc[np * 2 + 0][0].y += __high2float(ch0[0]);
                acc[np * 2 + 0][1].x += __low2float(ch0[1]);
                acc[np * 2 + 0][1].y += __high2float(ch0[1]);
                acc[np * 2 + 1][0].x += __low2float(ch1[0]);
                acc[np * 2 + 1][0].y += __high2float(ch1[0]);
                acc[np * 2 + 1][1].x += __low2float(ch1[1]);
                acc[np * 2 + 1][1].y += __high2float(ch1[1]);
            }
        }

        if (kt + 1 < n_tiles_k) {
            tqllm_dev::cp_async_wait<0>();
            __syncthreads();
        }
    }
}

template <class Codec, int BN, int K_TILE, bool FUSED_OUT>
__global__ void __launch_bounds__(256, xw_pmoe_reg_min_blocks<Codec, BN>())
xw_pmoe_reg_gemv(const XwPmoeList* __restrict__ Lg, __nv_bfloat16* __restrict__ y_out) {
    static_assert((BN == 64 && K_TILE == 8) || (BN == 128 && K_TILE == 4),
                  "xw_pmoe_reg_gemv supports (BN=64, K_TILE=8) or (BN=128, K_TILE=4)");
    static_assert((K_TILE % XwGeom::FOLD) == 0, "K_TILE must align with FOLD = 2 cadence");
    constexpr int COLS_BLK = XW_PMOE_WIDE_COLS;   // 128 output columns per CTA (8 warps x 16)
    constexpr int NB = BN / 8;                    // 8 (BN = 64) or 16 (BN = 128)
    constexpr int ROW_U32 = K_TILE * 8;
    constexpr int STAGE_U32 = BN * ROW_U32;       // 4096 uint32 = 16 KiB per stage
    constexpr int STAGES_A = 2;                   // 32 KiB static SMEM
    constexpr int O_STRIDE = 132;                 // +4 float skew -> conflict-free 32 x 128 epilogue
    static_assert(STAGES_A * STAGE_U32 >= 32 * O_STRIDE, "s_a must fit the 32-token fused epilogue staging tile");
    constexpr bool MIXED = Codec::is_mixed;

    __shared__ XwPart P;
    __shared__ int s_group, s_kp;
    __shared__ __align__(16) uint32_t s_a[STAGES_A * STAGE_U32];

    const int items = Lg->items;
    const int cols = Lg->cols;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        if (threadIdx.x == 0) {
            int lo = 0, hi = Lg->count - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (Lg->p[mid].item0 <= item) lo = mid;
                else hi = mid - 1;
            }
            P = Lg->p[lo];
            const int litem = item - P.item0;
            if constexpr (FUSED_OUT) {
                s_group = litem;
                s_kp = 0;
            } else {
                const int groups = P.rows / COLS_BLK;
                s_group = litem % groups;
                s_kp = litem / groups;
            }
        }
        __syncthreads();

        const int group = s_group;
        const int kp = FUSED_OUT ? 0 : s_kp;
        float2 acc[NB][2];
        #pragma unroll
        for (int h = 0; h < NB; ++h) acc[h][0] = acc[h][1] = make_float2(0.f, 0.f);

        if constexpr (MIXED) {
            switch (P.out_off) {
                case 16: xw_pmoe_reg_kloop<Mul1Codec<2>, BN, K_TILE, FUSED_OUT>(P, group, kp, cols, s_a, acc); break;
                case 24: xw_pmoe_reg_kloop<Mul1Codec<3>, BN, K_TILE, FUSED_OUT>(P, group, kp, cols, s_a, acc); break;
                case 32: xw_pmoe_reg_kloop<Mul1Codec<4>, BN, K_TILE, FUSED_OUT>(P, group, kp, cols, s_a, acc); break;
                case 40: xw_pmoe_reg_kloop<Mul1Codec<5>, BN, K_TILE, FUSED_OUT>(P, group, kp, cols, s_a, acc); break;
                case 48: xw_pmoe_reg_kloop<Mul1Codec<6>, BN, K_TILE, FUSED_OUT>(P, group, kp, cols, s_a, acc); break;
                case 56: xw_pmoe_reg_kloop<Mul1Codec<7>, BN, K_TILE, FUSED_OUT>(P, group, kp, cols, s_a, acc); break;
                default: xw_pmoe_reg_kloop<Mul1Codec<8>, BN, K_TILE, FUSED_OUT>(P, group, kp, cols, s_a, acc); break;
            }
        } else {
            xw_pmoe_reg_kloop<Codec, BN, K_TILE, FUSED_OUT>(P, group, kp, cols, s_a, acc);
        }

        const int g = lane >> 2, q2 = (lane & 3) * 2;
        const int ep_group = s_group, ep_rows = P.rows, ep_nv = P.nv;
        if constexpr (FUSED_OUT) {
            __syncthreads();
            float* s_out = reinterpret_cast<float*>(s_a);
            const int col0_blk = ep_group * COLS_BLK;
            constexpr int WAVES = BN / 32;  // 2 (BN = 64) or 4 (BN = 128)
            #pragma unroll
            for (int wave = 0; wave < WAVES; ++wave) {
                const int t_base = wave * 32;
                if (t_base >= ep_nv) break;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int hh = wave * 4 + h;
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        const int col = warp * 16 + f * 8 + g;
                        const int r = h * 8 + q2;
                        s_out[r * O_STRIDE + col] = acc[hh][f].x;
                        s_out[(r + 1) * O_STRIDE + col] = acc[hh][f].y;
                    }
                }
                __syncthreads();
                const half2* sv_ptr = reinterpret_cast<const half2*>(P.svh + col0_blk + lane * 4);
                const half2 sa = sv_ptr[0], sb = sv_ptr[1];
                const int t_cnt = min(32, ep_nv - t_base);
                for (int tr = warp; tr < t_cnt; tr += 8) {
                    const float4 v0 = *reinterpret_cast<const float4*>(s_out + tr * O_STRIDE + lane * 4);
                    const float s0 = v0.x + v0.y, d0 = v0.x - v0.y, s1 = v0.z + v0.w, d1 = v0.z - v0.w;
                    float vx = s0 + s1, vy = d0 + d1, vz = s0 - s1, vw = d0 - d1;
                    shuffle_had_f2x32(vx, vy, lane);
                    shuffle_had_f2x32(vz, vw, lane);
                    const int a = P.gsrc[t_base + tr];
                    __nv_bfloat16* o = y_out + (size_t) a * ep_rows + col0_blk + lane * 4;
                    o[0] = __float2bfloat16((vx * kRScale) * __low2float(sa));
                    o[1] = __float2bfloat16((vy * kRScale) * __high2float(sa));
                    o[2] = __float2bfloat16((vz * kRScale) * __low2float(sb));
                    o[3] = __float2bfloat16((vw * kRScale) * __high2float(sb));
                }
                if (wave + 1 < WAVES && t_base + 32 < ep_nv) __syncthreads();
            }
        } else {
            float* out = P.P + (size_t) s_kp * BN * ep_rows + (ep_group * 8 + warp) * 16;
            #pragma unroll
            for (int h = 0; h < NB; ++h)
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const int col = f * 8 + g, r = 8 * h + q2;
                    if (r < ep_nv) out[(size_t) r * ep_rows + col] = acc[h][f].x;
                    if (r + 1 < ep_nv) out[(size_t) (r + 1) * ep_rows + col] = acc[h][f].y;
                }
        }
        if (item + gridDim.x < items) __syncthreads();
    }
}

template <class Codec, int BN, int K_TILE>
void xw_pmoe_reg_matvec(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x,
                        __nv_bfloat16* y, cudaStream_t s) {
    const int items = parts * (rows / XW_PMOE_WIDE_COLS) * kparts;
    if (items <= 0) return;
    const int dev = xw_current_device();
    const int sms = xw_device_sms(dev);
    x3_pmoe_had_in(L, parts, BN, cols, x, s);
    if (kparts == 1) {
        static XwOccCache occ_fused[kXwMaxDevices];
        const int resident = occ_fused[dev].resident(xw_pmoe_reg_gemv<Codec, BN, K_TILE, true>, 0, sms);
        xw_pmoe_reg_gemv<Codec, BN, K_TILE, true><<<min(items, resident), 256, 0, s>>>(L, y);
    } else {
        static XwOccCache occ_std[kXwMaxDevices];
        const int resident = occ_std[dev].resident(xw_pmoe_reg_gemv<Codec, BN, K_TILE, false>, 0, sms);
        xw_pmoe_reg_gemv<Codec, BN, K_TILE, false><<<min(items, resident), 256, 0, s>>>(L, nullptr);
        x3_pmoe_out(L, parts, BN, rows, y, s);
    }
}

}  // namespace x3
}  // namespace tqllm
