// Dedicated T=1 vector-dot grouped expert matvec for IQ1_S (FMT 11) and IQ2_XXS (FMT 8).
// Split into its own translation unit for parallel compilation (AGENTS.md rule 12).
// Avoids 7/8 wasted MMA N-columns on single-token decode while reusing x[4] in registers across
// multiple rows (and across gate+up when paired). Paired launches execute the exact same per-row
// reduction order as two single launches (bitwise expert_matvec2 == 2x expert_matvec parity) and
// handle both tiled (16x4) and untiled expert bank layouts identically.
#include "device_caps.hpp"
#include "quant_common.cuh"
#include "iq_half_decode.cuh"

#include <cstdint>

namespace tqllm_cuda {
namespace {

__device__ __align__(16) const uint64_t kIq1sGridVec[2048] = {
#include "iq1s_grid.inc"
};
__device__ __align__(16) const uint64_t kIq2xxsGridVec[256] = {
#include "iq2xxs_grid.inc"
};

#if !TQLLM_SM70_PATH

__device__ __forceinline__ __half2 iq_u2h2(uint32_t u) { return *reinterpret_cast<const __half2 *>(&u); }
__device__ __forceinline__ uint32_t iq_h2u2(__half2 h) { return *reinterpret_cast<const uint32_t *>(&h); }

__device__ __forceinline__ int64_t iq_block_off(int r, int s, int nb, int bpb, int tiled) {
    if (!tiled) return (int64_t(r) * nb + s) * bpb;
    return (((int64_t(r >> 4) * (nb >> 2) + (s >> 2)) * 16 + (r & 15)) * 4 + (s & 3)) * bpb;
}

__device__ __forceinline__ float iq_sum32_h(const uint4 x[4]) {
    const uint32_t * xp = reinterpret_cast<const uint32_t *>(x);
    __half2 s0 = __hadd2(iq_u2h2(xp[0]), iq_u2h2(xp[1]));
    __half2 s1 = __hadd2(iq_u2h2(xp[2]), iq_u2h2(xp[3]));
    __half2 s2 = __hadd2(iq_u2h2(xp[4]), iq_u2h2(xp[5]));
    __half2 s3 = __hadd2(iq_u2h2(xp[6]), iq_u2h2(xp[7]));
    __half2 s4 = __hadd2(iq_u2h2(xp[8]), iq_u2h2(xp[9]));
    __half2 s5 = __hadd2(iq_u2h2(xp[10]), iq_u2h2(xp[11]));
    __half2 s6 = __hadd2(iq_u2h2(xp[12]), iq_u2h2(xp[13]));
    __half2 s7 = __hadd2(iq_u2h2(xp[14]), iq_u2h2(xp[15]));
    s0 = __hadd2(s0, s1); s2 = __hadd2(s2, s3); s4 = __hadd2(s4, s5); s6 = __hadd2(s6, s7);
    s0 = __hadd2(s0, s2); s4 = __hadd2(s4, s6);
    const float2 f0 = __half22float2(s0), f4 = __half22float2(s4);
    float sum = (f0.x + f0.y) + (f4.x + f4.y);
    if (!isfinite(sum)) {
        sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float2 f = __half22float2(iq_u2h2(xp[i]));
            sum += f.x + f.y;
        }
    }
    return sum;
}

// 32-weight IQ1_S dot product: w_j = dl * (g_j + delta), g_j in {-1, 0, +1}, delta = +-0.125.
// Converts 4 trit bytes {0xFF, 0x00, 0x01} directly into FP16 {-1, 0, +1} high bytes {0xBC, 0x00, 0x3C}.
__device__ __forceinline__ float iq1s_dot32(uint32_t qs, uint32_t qh, float d,
                                            const uint4 x[4], float xsum, const uint2 * grid64) {
    const float dl = d * float(2 * ((qh >> 12) & 7u) + 1);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const uint32_t * xp = reinterpret_cast<const uint32_t *>(x);
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
        const uint2 g2 = __ldg(grid64 + idx);
        const uint32_t h0 = ((g2.x & 0x01010101u) * 0x3Cu) | (g2.x & 0x80808080u);
        const uint32_t h1 = ((g2.y & 0x01010101u) * 0x3Cu) | (g2.y & 0x80808080u);
        __half2 gacc = __hmul2(iq_u2h2(__byte_perm(h0, 0u, 0x1404u)), iq_u2h2(xp[4 * l + 0]));
        gacc = __hfma2(iq_u2h2(__byte_perm(h0, 0u, 0x3424u)), iq_u2h2(xp[4 * l + 1]), gacc);
        gacc = __hfma2(iq_u2h2(__byte_perm(h1, 0u, 0x1404u)), iq_u2h2(xp[4 * l + 2]), gacc);
        gacc = __hfma2(iq_u2h2(__byte_perm(h1, 0u, 0x3424u)), iq_u2h2(xp[4 * l + 3]), gacc);
        const float2 a2 = __half22float2(gacc);
        dot += a2.x + a2.y;
    }
    if (!isfinite(dot)) {
        dot = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
            const uint2 g2 = __ldg(grid64 + idx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __half22float2(iq_u2h2(xp[4 * l + j]));
                const uint32_t gw = (j < 2) ? g2.x : g2.y;
                const int sh = (j & 1) * 16;
                dot = fmaf(float(int8_t((gw >> sh) & 0xFFu)), xf.x, dot);
                dot = fmaf(float(int8_t((gw >> (sh + 8)) & 0xFFu)), xf.y, dot);
            }
        }
    }
    return dl * fmaf(delta, xsum, dot);
}

// 32-weight IQ2_XXS dot product: w_j = d * (0.5 + sc) * 0.25 * (+-mag_j).
// x is range-scaled once per tile (1.0 when max|x| <= 256 to prevent underflow on tiny activations,
// 1/64 otherwise so mag * x stays below FP16 max); fallback to FP32 on non-finite overflow.
__device__ __forceinline__ float iq2xxs_dot32(uint2 w01, float d, const uint4 x_sc[4], float scale_back,
                                              const __half * xg_block, const uint2 * grid64) {
    const float db = d * (0.5f + float(w01.y >> 28)) * 0.25f;
    const uint32_t * xp = reinterpret_cast<const uint32_t *>(x_sc);
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 raw = __ldg(grid64 + ((w01.x >> (8 * l)) & 0xFFu));
        const uint2 lo = iqh_mag_pairs(raw.x);
        const uint2 hi = iqh_mag_pairs(raw.y);
        const uint32_t i7 = (w01.y >> (7 * l)) & 127u;
        const uint32_t sg = i7 | ((__popc(i7) & 1u) << 7);
        const uint32_t m0 = (((sg & 0x0Fu) * ((1u << 15) + (1u << 30))) & 0x80008000u);
        const uint32_t m1 = (((sg & 0x0Fu) * ((1u << 13) + (1u << 28))) & 0x80008000u);
        const uint32_t m2 = (((sg & 0xF0u) * ((1u << 11) + (1u << 26))) & 0x80008000u);
        const uint32_t m3 = (((sg & 0xF0u) * ((1u <<  9) + (1u << 24))) & 0x80008000u);
        __half2 gacc = __hmul2(iq_u2h2(lo.x ^ m0), iq_u2h2(xp[4 * l + 0]));
        gacc = __hfma2(iq_u2h2(lo.y ^ m1), iq_u2h2(xp[4 * l + 1]), gacc);
        gacc = __hfma2(iq_u2h2(hi.x ^ m2), iq_u2h2(xp[4 * l + 2]), gacc);
        gacc = __hfma2(iq_u2h2(hi.y ^ m3), iq_u2h2(xp[4 * l + 3]), gacc);
        const float2 a2 = __half22float2(gacc);
        dot += a2.x + a2.y;
    }
    dot *= scale_back;
    if (!isfinite(dot)) {
        dot = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 raw = __ldg(grid64 + ((w01.x >> (8 * l)) & 0xFFu));
            const uint32_t i7 = (w01.y >> (7 * l)) & 127u;
            const uint32_t sg = i7 | ((__popc(i7) & 1u) << 7);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t word = (j < 4) ? raw.x : raw.y;
                const float mag = float((word >> (8 * (j & 3))) & 0xFFu);
                const float signed_mag = (sg & (1u << j)) ? -mag : mag;
                dot = fmaf(signed_mag, __half2float(__ldg(xg_block + 8 * l + j)), dot);
            }
        }
    }
    return db * dot;
}

#endif

template <int NW, int MT, bool PAIR_FUSED>
__global__ void __launch_bounds__(NW * 32)
iq1s_vec_k(const uint8_t * __restrict__ wa, const void * __restrict__ auxa,
           const uint8_t * __restrict__ wb, const void * __restrict__ auxb,
           const __half * __restrict__ xh,
           __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
           int rows, int k, const int * __restrict__ ids, int topk,
           bool per_expert_input, int tiled) {
#if TQLLM_SM70_PATH
    __trap();
#else
    const int group = int(blockIdx.y);
    const int e = ids[group];
    if (e < 0) return;

    const uint8_t * aux = static_cast<const uint8_t *>(auxa);
    const uint8_t * aux2 = static_cast<const uint8_t *>(auxb);
    const __half * xg = xh + int64_t(per_expert_input ? group : (group / topk)) * k;
    ya += int64_t(group) * rows;
    if constexpr (PAIR_FUSED) yb += int64_t(group) * rows;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = int(blockIdx.x) * (16 * MT);
    const int nb = k >> 5;
    const int nq = nb >> 2;
    const int nsb = k >> 8;
    const uint2 * grid64 = reinterpret_cast<const uint2 *>(kIq1sGridVec);

    float acc_a[MT][2] = {};
    float acc_b[PAIR_FUSED ? MT : 1][2] = {};

    for (int q = warp; q < nq; q += NW) {
        const int s = (q << 2) + t;
        const uint4 * xp4 = reinterpret_cast<const uint4 *>(xg + int64_t(s) * 32);
        uint4 x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __ldg(xp4 + i);
        const float xsum = iq_sum32_h(x);
        const int sb = s >> 3;
        const int ib = s & 7;

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int ra = e * rows + min(row0 + 16 * m + g, rows - 1);
            const int rb = e * rows + min(row0 + 16 * m + g + 8, rows - 1);
            const uint32_t qsa = __ldg(reinterpret_cast<const uint32_t *>(wa + iq_block_off(ra, s, nb, 4, tiled)));
            const uint32_t qsb = __ldg(reinterpret_cast<const uint32_t *>(wa + iq_block_off(rb, s, nb, 4, tiled)));
            const uint8_t * rca = aux + (int64_t(ra) * nsb + sb) * 20;
            const uint8_t * rcb = aux + (int64_t(rb) * nsb + sb) * 20;
            const float da = __half2float(__ldg(reinterpret_cast<const __half *>(rca)));
            const float db = __half2float(__ldg(reinterpret_cast<const __half *>(rcb)));
            const uint32_t qha = __ldg(reinterpret_cast<const uint16_t *>(rca + 2) + ib);
            const uint32_t qhb = __ldg(reinterpret_cast<const uint16_t *>(rcb + 2) + ib);
            acc_a[m][0] += iq1s_dot32(qsa, qha, da, x, xsum, grid64);
            acc_a[m][1] += iq1s_dot32(qsb, qhb, db, x, xsum, grid64);

            if constexpr (PAIR_FUSED) {
                const uint32_t qsa2 = __ldg(reinterpret_cast<const uint32_t *>(wb + iq_block_off(ra, s, nb, 4, tiled)));
                const uint32_t qsb2 = __ldg(reinterpret_cast<const uint32_t *>(wb + iq_block_off(rb, s, nb, 4, tiled)));
                const uint8_t * rca2 = aux2 + (int64_t(ra) * nsb + sb) * 20;
                const uint8_t * rcb2 = aux2 + (int64_t(rb) * nsb + sb) * 20;
                const float da2 = __half2float(__ldg(reinterpret_cast<const __half *>(rca2)));
                const float db2 = __half2float(__ldg(reinterpret_cast<const __half *>(rcb2)));
                const uint32_t qha2 = __ldg(reinterpret_cast<const uint16_t *>(rca2 + 2) + ib);
                const uint32_t qhb2 = __ldg(reinterpret_cast<const uint16_t *>(rcb2 + 2) + ib);
                acc_b[m][0] += iq1s_dot32(qsa2, qha2, da2, x, xsum, grid64);
                acc_b[m][1] += iq1s_dot32(qsb2, qhb2, db2, x, xsum, grid64);
            }
        }
    }

    __shared__ float red_a[NW][MT * 16];
    __shared__ float red_b[PAIR_FUSED ? NW : 1][PAIR_FUSED ? MT * 16 : 1];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = acc_a[m][0], v1 = acc_a[m][1];
        v0 += __shfl_xor_sync(0xffffffffu, v0, 2); v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 2); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
        if (t == 0) { red_a[warp][16 * m + g] = v0; red_a[warp][16 * m + g + 8] = v1; }
        if constexpr (PAIR_FUSED) {
            float u0 = acc_b[m][0], u1 = acc_b[m][1];
            u0 += __shfl_xor_sync(0xffffffffu, u0, 2); u0 += __shfl_xor_sync(0xffffffffu, u0, 1);
            u1 += __shfl_xor_sync(0xffffffffu, u1, 2); u1 += __shfl_xor_sync(0xffffffffu, u1, 1);
            if (t == 0) { red_b[warp][16 * m + g] = u0; red_b[warp][16 * m + g + 8] = u1; }
        }
    }
    __syncthreads();
    if (tid < MT * 16) {
        const int r = row0 + tid;
        if (r < rows) {
            float va = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < NW; ++w2) va += red_a[w2][tid];
            ya[r] = __float2bfloat16_rn(va);
            if constexpr (PAIR_FUSED) {
                float vb = 0.0f;
#pragma unroll
                for (int w2 = 0; w2 < NW; ++w2) vb += red_b[w2][tid];
                yb[r] = __float2bfloat16_rn(vb);
            }
        }
    }
#endif
}

template <int NW, int MT, bool PAIR_FUSED>
__global__ void __launch_bounds__(NW * 32)
iq2xxs_vec_k(const uint8_t * __restrict__ wa, const void * __restrict__ auxa,
             const uint8_t * __restrict__ wb, const void * __restrict__ auxb,
             const __half * __restrict__ xh,
             __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
             int rows, int k, const int * __restrict__ ids, int topk,
             bool per_expert_input, int tiled) {
#if TQLLM_SM70_PATH
    __trap();
#else
    const int group = int(blockIdx.y);
    const int e = ids[group];
    if (e < 0) return;

    const uint8_t * aux = static_cast<const uint8_t *>(auxa);
    const uint8_t * aux2 = static_cast<const uint8_t *>(auxb);
    const __half * xg = xh + int64_t(per_expert_input ? group : (group / topk)) * k;
    ya += int64_t(group) * rows;
    if constexpr (PAIR_FUSED) yb += int64_t(group) * rows;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = int(blockIdx.x) * (16 * MT);
    const int nb = k >> 5;
    const int nq = nb >> 2;
    const int nsb = k >> 8;
    const uint2 * grid64 = reinterpret_cast<const uint2 *>(kIq2xxsGridVec);
    const __half2 sc64 = __floats2half2_rn(0.015625f, 0.015625f);

    float acc_a[MT][2] = {};
    float acc_b[PAIR_FUSED ? MT : 1][2] = {};

    for (int q = warp; q < nq; q += NW) {
        const int s = (q << 2) + t;
        const __half * xg_blk = xg + int64_t(s) * 32;
        const uint4 * xp4 = reinterpret_cast<const uint4 *>(xg_blk);
        uint4 x[4];
        __half2 vmax2 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = __ldg(xp4 + i);
            vmax2 = __hmax2(vmax2, __habs2(iq_u2h2(x[i].x)));
            vmax2 = __hmax2(vmax2, __habs2(iq_u2h2(x[i].y)));
            vmax2 = __hmax2(vmax2, __habs2(iq_u2h2(x[i].z)));
            vmax2 = __hmax2(vmax2, __habs2(iq_u2h2(x[i].w)));
        }
        const float2 vm = __half22float2(vmax2);
        const bool need_scale = fmaxf(vm.x, vm.y) > 256.0f;
        const float scale_back = need_scale ? 64.0f : 1.0f;
        if (need_scale) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i].x = iq_h2u2(__hmul2(iq_u2h2(x[i].x), sc64));
                x[i].y = iq_h2u2(__hmul2(iq_u2h2(x[i].y), sc64));
                x[i].z = iq_h2u2(__hmul2(iq_u2h2(x[i].z), sc64));
                x[i].w = iq_h2u2(__hmul2(iq_u2h2(x[i].w), sc64));
            }
        }
        const int sb = s >> 3;

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int ra = e * rows + min(row0 + 16 * m + g, rows - 1);
            const int rb = e * rows + min(row0 + 16 * m + g + 8, rows - 1);
            const uint2 w01a = __ldg(reinterpret_cast<const uint2 *>(wa + iq_block_off(ra, s, nb, 8, tiled)));
            const uint2 w01b = __ldg(reinterpret_cast<const uint2 *>(wa + iq_block_off(rb, s, nb, 8, tiled)));
            const float da = __half2float(__ldg(reinterpret_cast<const __half *>(aux + (int64_t(ra) * nsb + sb) * 4)));
            const float db = __half2float(__ldg(reinterpret_cast<const __half *>(aux + (int64_t(rb) * nsb + sb) * 4)));
            acc_a[m][0] += iq2xxs_dot32(w01a, da, x, scale_back, xg_blk, grid64);
            acc_a[m][1] += iq2xxs_dot32(w01b, db, x, scale_back, xg_blk, grid64);

            if constexpr (PAIR_FUSED) {
                const uint2 w01a2 = __ldg(reinterpret_cast<const uint2 *>(wb + iq_block_off(ra, s, nb, 8, tiled)));
                const uint2 w01b2 = __ldg(reinterpret_cast<const uint2 *>(wb + iq_block_off(rb, s, nb, 8, tiled)));
                const float da2 = __half2float(__ldg(reinterpret_cast<const __half *>(aux2 + (int64_t(ra) * nsb + sb) * 4)));
                const float db2 = __half2float(__ldg(reinterpret_cast<const __half *>(aux2 + (int64_t(rb) * nsb + sb) * 4)));
                acc_b[m][0] += iq2xxs_dot32(w01a2, da2, x, scale_back, xg_blk, grid64);
                acc_b[m][1] += iq2xxs_dot32(w01b2, db2, x, scale_back, xg_blk, grid64);
            }
        }
    }

    __shared__ float red_a[NW][MT * 16];
    __shared__ float red_b[PAIR_FUSED ? NW : 1][PAIR_FUSED ? MT * 16 : 1];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = acc_a[m][0], v1 = acc_a[m][1];
        v0 += __shfl_xor_sync(0xffffffffu, v0, 2); v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 2); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
        if (t == 0) { red_a[warp][16 * m + g] = v0; red_a[warp][16 * m + g + 8] = v1; }
        if constexpr (PAIR_FUSED) {
            float u0 = acc_b[m][0], u1 = acc_b[m][1];
            u0 += __shfl_xor_sync(0xffffffffu, u0, 2); u0 += __shfl_xor_sync(0xffffffffu, u0, 1);
            u1 += __shfl_xor_sync(0xffffffffu, u1, 2); u1 += __shfl_xor_sync(0xffffffffu, u1, 1);
            if (t == 0) { red_b[warp][16 * m + g] = u0; red_b[warp][16 * m + g + 8] = u1; }
        }
    }
    __syncthreads();
    if (tid < MT * 16) {
        const int r = row0 + tid;
        if (r < rows) {
            float va = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < NW; ++w2) va += red_a[w2][tid];
            ya[r] = __float2bfloat16_rn(va);
            if constexpr (PAIR_FUSED) {
                float vb = 0.0f;
#pragma unroll
                for (int w2 = 0; w2 < NW; ++w2) vb += red_b[w2][tid];
                yb[r] = __float2bfloat16_rn(vb);
            }
        }
    }
#endif
}

#if !TQLLM_SM70_PATH

__device__ __forceinline__ void iq1s_unpack_h2(uint32_t qs, uint32_t qh, const uint2 * grid64, uint32_t wh2[16]) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
        const uint2 g2 = __ldg(grid64 + idx);
        const uint32_t h0 = ((g2.x & 0x01010101u) * 0x3Cu) | (g2.x & 0x80808080u);
        const uint32_t h1 = ((g2.y & 0x01010101u) * 0x3Cu) | (g2.y & 0x80808080u);
        wh2[4 * l + 0] = __byte_perm(h0, 0u, 0x1404u);
        wh2[4 * l + 1] = __byte_perm(h0, 0u, 0x3424u);
        wh2[4 * l + 2] = __byte_perm(h1, 0u, 0x1404u);
        wh2[4 * l + 3] = __byte_perm(h1, 0u, 0x3424u);
    }
}

__device__ __forceinline__ float iq1s_dot32_unpacked(const uint32_t wh2[16], uint32_t qs, uint32_t qh, float d,
                                                     const uint32_t xp[16], float xsum, const uint2 * grid64) {
    const float dl = d * float(2 * ((qh >> 12) & 7u) + 1);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        __half2 gacc = __hmul2(iq_u2h2(wh2[4 * l + 0]), iq_u2h2(xp[4 * l + 0]));
        gacc = __hfma2(iq_u2h2(wh2[4 * l + 1]), iq_u2h2(xp[4 * l + 1]), gacc);
        gacc = __hfma2(iq_u2h2(wh2[4 * l + 2]), iq_u2h2(xp[4 * l + 2]), gacc);
        gacc = __hfma2(iq_u2h2(wh2[4 * l + 3]), iq_u2h2(xp[4 * l + 3]), gacc);
        const float2 a2 = __half22float2(gacc);
        dot += a2.x + a2.y;
    }
    if (!isfinite(dot)) {
        dot = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
            const uint2 g2 = __ldg(grid64 + idx);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __half22float2(iq_u2h2(xp[4 * l + j]));
                const uint32_t gw = (j < 2) ? g2.x : g2.y;
                const int sh = (j & 1) * 16;
                dot = fmaf(float(int8_t((gw >> sh) & 0xFFu)), xf.x, dot);
                dot = fmaf(float(int8_t((gw >> (sh + 8)) & 0xFFu)), xf.y, dot);
            }
        }
    }
    return dl * fmaf(delta, xsum, dot);
}

__device__ __forceinline__ void iq2xxs_unpack_h2(uint2 w01, const uint2 * grid64, uint32_t wh2[16]) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 raw = __ldg(grid64 + ((w01.x >> (8 * l)) & 0xFFu));
        const uint2 lo = iqh_mag_pairs(raw.x);
        const uint2 hi = iqh_mag_pairs(raw.y);
        const uint32_t i7 = (w01.y >> (7 * l)) & 127u;
        const uint32_t sg = i7 | ((__popc(i7) & 1u) << 7);
        const uint32_t m0 = (((sg & 0x0Fu) * ((1u << 15) + (1u << 30))) & 0x80008000u);
        const uint32_t m1 = (((sg & 0x0Fu) * ((1u << 13) + (1u << 28))) & 0x80008000u);
        const uint32_t m2 = (((sg & 0xF0u) * ((1u << 11) + (1u << 26))) & 0x80008000u);
        const uint32_t m3 = (((sg & 0xF0u) * ((1u <<  9) + (1u << 24))) & 0x80008000u);
        wh2[4 * l + 0] = lo.x ^ m0;
        wh2[4 * l + 1] = lo.y ^ m1;
        wh2[4 * l + 2] = hi.x ^ m2;
        wh2[4 * l + 3] = hi.y ^ m3;
    }
}

__device__ __forceinline__ float iq2xxs_dot32_unpacked(const uint32_t wh2[16], uint2 w01, float d,
                                                       const uint32_t xp[16], float scale_back,
                                                       const __half * xg_block, const uint2 * grid64) {
    const float db = d * (0.5f + float(w01.y >> 28)) * 0.25f;
    float dot = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        __half2 gacc = __hmul2(iq_u2h2(wh2[4 * l + 0]), iq_u2h2(xp[4 * l + 0]));
        gacc = __hfma2(iq_u2h2(wh2[4 * l + 1]), iq_u2h2(xp[4 * l + 1]), gacc);
        gacc = __hfma2(iq_u2h2(wh2[4 * l + 2]), iq_u2h2(xp[4 * l + 2]), gacc);
        gacc = __hfma2(iq_u2h2(wh2[4 * l + 3]), iq_u2h2(xp[4 * l + 3]), gacc);
        const float2 a2 = __half22float2(gacc);
        dot += a2.x + a2.y;
    }
    dot *= scale_back;
    if (!isfinite(dot)) {
        dot = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 raw = __ldg(grid64 + ((w01.x >> (8 * l)) & 0xFFu));
            const uint32_t i7 = (w01.y >> (7 * l)) & 127u;
            const uint32_t sg = i7 | ((__popc(i7) & 1u) << 7);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t word = (j < 4) ? raw.x : raw.y;
                const float mag = float((word >> (8 * (j & 3))) & 0xFFu);
                const float signed_mag = (sg & (1u << j)) ? -mag : mag;
                dot = fmaf(signed_mag, __half2float(__ldg(xg_block + 8 * l + j)), dot);
            }
        }
    }
    return db * dot;
}

#endif

template <int NW, bool PAIR_FUSED>
__global__ void __launch_bounds__(NW * 32)
iq1s_vec_dedup_k(const uint8_t * __restrict__ wa, const void * __restrict__ auxa,
                 const uint8_t * __restrict__ wb, const void * __restrict__ auxb,
                 const __half * __restrict__ xh,
                 __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
                 int rows, int k, const int * __restrict__ dmaps, int ngroups, int tiled) {
#if TQLLM_SM70_PATH
    __trap();
#else
    if (dmaps[int64_t(blockIdx.y) * kDedupStride] < 0) return;
    __shared__ float red_a[NW][kDedupCols][16];
    __shared__ float red_b[PAIR_FUSED ? NW : 1][PAIR_FUSED ? kDedupCols : 1][PAIR_FUSED ? 16 : 1];

    const uint8_t * aux = static_cast<const uint8_t *>(auxa);
    const uint8_t * aux2 = static_cast<const uint8_t *>(auxb);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = int(blockIdx.x) * 16;
    const int nb = k >> 5;
    const int nq = nb >> 2;
    const int nsb = k >> 8;
    const uint2 * grid64 = reinterpret_cast<const uint2 *>(kIq1sGridVec);

    for (int gi = int(blockIdx.y); gi < ngroups; gi += int(gridDim.y)) {
        const int * dmap = dmaps + int64_t(gi) * kDedupStride;
        const int e = dmap[0];
        if (e < 0) return;
        if (gi != int(blockIdx.y)) __syncthreads();
        const int nc = min(dmap[1], kDedupCols);
        if (nc <= 0) continue;

        const __half * my_xg = (g < nc) ? (xh + int64_t(dmap[2 + g]) * k) : nullptr;
        float acc_a[kDedupCols][2] = {};
        float acc_b[PAIR_FUSED ? kDedupCols : 1][2] = {};

        const int ra = e * rows + min(row0 + g, rows - 1);
        const int rb = e * rows + min(row0 + g + 8, rows - 1);

        for (int q = warp; q < nq; q += NW) {
            const int s = (q << 2) + t;
            uint4 my_x[4] = {};
            float my_xsum = 0.0f;
            if (g < nc) {
                const uint4 * xp4 = reinterpret_cast<const uint4 *>(my_xg + int64_t(s) * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) my_x[i] = __ldg(xp4 + i);
                my_xsum = iq_sum32_h(my_x);
            }
            const uint32_t * my_xp = reinterpret_cast<const uint32_t *>(my_x);
            const int sb = s >> 3;
            const int ib = s & 7;

            const uint32_t qsa = __ldg(reinterpret_cast<const uint32_t *>(wa + iq_block_off(ra, s, nb, 4, tiled)));
            const uint32_t qsb = __ldg(reinterpret_cast<const uint32_t *>(wa + iq_block_off(rb, s, nb, 4, tiled)));
            const uint8_t * rca = aux + (int64_t(ra) * nsb + sb) * 20;
            const uint8_t * rcb = aux + (int64_t(rb) * nsb + sb) * 20;
            const float da = __half2float(__ldg(reinterpret_cast<const __half *>(rca)));
            const float db = __half2float(__ldg(reinterpret_cast<const __half *>(rcb)));
            const uint32_t qha = __ldg(reinterpret_cast<const uint16_t *>(rca + 2) + ib);
            const uint32_t qhb = __ldg(reinterpret_cast<const uint16_t *>(rcb + 2) + ib);
            uint32_t wa_h2[16], wb_h2[16];
            iq1s_unpack_h2(qsa, qha, grid64, wa_h2);
            iq1s_unpack_h2(qsb, qhb, grid64, wb_h2);

            uint32_t qsa2 = 0, qsb2 = 0, qha2 = 0, qhb2 = 0;
            float da2 = 0.0f, db2 = 0.0f;
            uint32_t wa2_h2[PAIR_FUSED ? 16 : 1], wb2_h2[PAIR_FUSED ? 16 : 1];
            if constexpr (PAIR_FUSED) {
                qsa2 = __ldg(reinterpret_cast<const uint32_t *>(wb + iq_block_off(ra, s, nb, 4, tiled)));
                qsb2 = __ldg(reinterpret_cast<const uint32_t *>(wb + iq_block_off(rb, s, nb, 4, tiled)));
                const uint8_t * rca2 = aux2 + (int64_t(ra) * nsb + sb) * 20;
                const uint8_t * rcb2 = aux2 + (int64_t(rb) * nsb + sb) * 20;
                da2 = __half2float(__ldg(reinterpret_cast<const __half *>(rca2)));
                db2 = __half2float(__ldg(reinterpret_cast<const __half *>(rcb2)));
                qha2 = __ldg(reinterpret_cast<const uint16_t *>(rca2 + 2) + ib);
                qhb2 = __ldg(reinterpret_cast<const uint16_t *>(rcb2 + 2) + ib);
                iq1s_unpack_h2(qsa2, qha2, grid64, wa2_h2);
                iq1s_unpack_h2(qsb2, qhb2, grid64, wb2_h2);
            }

            for (int c = 0; c < nc; ++c) {
                const int src_lane = (c << 2) | t;
                uint32_t xp[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) xp[i] = __shfl_sync(0xffffffffu, my_xp[i], src_lane);
                const float xsum = __shfl_sync(0xffffffffu, my_xsum, src_lane);
                acc_a[c][0] += iq1s_dot32_unpacked(wa_h2, qsa, qha, da, xp, xsum, grid64);
                acc_a[c][1] += iq1s_dot32_unpacked(wb_h2, qsb, qhb, db, xp, xsum, grid64);
                if constexpr (PAIR_FUSED) {
                    acc_b[c][0] += iq1s_dot32_unpacked(wa2_h2, qsa2, qha2, da2, xp, xsum, grid64);
                    acc_b[c][1] += iq1s_dot32_unpacked(wb2_h2, qsb2, qhb2, db2, xp, xsum, grid64);
                }
            }
        }

        for (int c = 0; c < nc; ++c) {
            float v0 = acc_a[c][0], v1 = acc_a[c][1];
            v0 += __shfl_xor_sync(0xffffffffu, v0, 2); v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 2); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
            if (t == 0) { red_a[warp][c][g] = v0; red_a[warp][c][g + 8] = v1; }
            if constexpr (PAIR_FUSED) {
                float u0 = acc_b[c][0], u1 = acc_b[c][1];
                u0 += __shfl_xor_sync(0xffffffffu, u0, 2); u0 += __shfl_xor_sync(0xffffffffu, u0, 1);
                u1 += __shfl_xor_sync(0xffffffffu, u1, 2); u1 += __shfl_xor_sync(0xffffffffu, u1, 1);
                if (t == 0) { red_b[warp][c][g] = u0; red_b[warp][c][g + 8] = u1; }
            }
        }
        __syncthreads();
        if (tid < nc * 16) {
            const int c = tid >> 4;
            const int rr = tid & 15;
            const int r = row0 + rr;
            if (r < rows) {
                const int64_t out_row = dmap[2 + kDedupCols + c];
                float va = 0.0f;
#pragma unroll
                for (int w2 = 0; w2 < NW; ++w2) va += red_a[w2][c][rr];
                ya[out_row * rows + r] = __float2bfloat16_rn(va);
                if constexpr (PAIR_FUSED) {
                    float vb = 0.0f;
#pragma unroll
                    for (int w2 = 0; w2 < NW; ++w2) vb += red_b[w2][c][rr];
                    yb[out_row * rows + r] = __float2bfloat16_rn(vb);
                }
            }
        }
    }
#endif
}

template <int NW, bool PAIR_FUSED>
__global__ void __launch_bounds__(NW * 32)
iq2xxs_vec_dedup_k(const uint8_t * __restrict__ wa, const void * __restrict__ auxa,
                   const uint8_t * __restrict__ wb, const void * __restrict__ auxb,
                   const __half * __restrict__ xh,
                   __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
                   int rows, int k, const int * __restrict__ dmaps, int ngroups, int tiled) {
#if TQLLM_SM70_PATH
    __trap();
#else
    if (dmaps[int64_t(blockIdx.y) * kDedupStride] < 0) return;
    __shared__ float red_a[NW][kDedupCols][16];
    __shared__ float red_b[PAIR_FUSED ? NW : 1][PAIR_FUSED ? kDedupCols : 1][PAIR_FUSED ? 16 : 1];

    const uint8_t * aux = static_cast<const uint8_t *>(auxa);
    const uint8_t * aux2 = static_cast<const uint8_t *>(auxb);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = int(blockIdx.x) * 16;
    const int nb = k >> 5;
    const int nq = nb >> 2;
    const int nsb = k >> 8;
    const uint2 * grid64 = reinterpret_cast<const uint2 *>(kIq2xxsGridVec);
    const __half2 sc64 = __floats2half2_rn(0.015625f, 0.015625f);

    for (int gi = int(blockIdx.y); gi < ngroups; gi += int(gridDim.y)) {
        const int * dmap = dmaps + int64_t(gi) * kDedupStride;
        const int e = dmap[0];
        if (e < 0) return;
        if (gi != int(blockIdx.y)) __syncthreads();
        const int nc = min(dmap[1], kDedupCols);
        if (nc <= 0) continue;

        const __half * my_xg = (g < nc) ? (xh + int64_t(dmap[2 + g]) * k) : nullptr;
        float acc_a[kDedupCols][2] = {};
        float acc_b[PAIR_FUSED ? kDedupCols : 1][2] = {};

        const int ra = e * rows + min(row0 + g, rows - 1);
        const int rb = e * rows + min(row0 + g + 8, rows - 1);

        for (int q = warp; q < nq; q += NW) {
            const int s = (q << 2) + t;
            uint4 my_x[4] = {};
            float my_scale_back = 1.0f;
            if (g < nc) {
                const uint4 * xp4 = reinterpret_cast<const uint4 *>(my_xg + int64_t(s) * 32);
                __half2 vmax2 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    my_x[i] = __ldg(xp4 + i);
                    vmax2 = __hmax2(vmax2, __habs2(iq_u2h2(my_x[i].x)));
                    vmax2 = __hmax2(vmax2, __habs2(iq_u2h2(my_x[i].y)));
                    vmax2 = __hmax2(vmax2, __habs2(iq_u2h2(my_x[i].z)));
                    vmax2 = __hmax2(vmax2, __habs2(iq_u2h2(my_x[i].w)));
                }
                const float2 vm = __half22float2(vmax2);
                const bool need_scale = fmaxf(vm.x, vm.y) > 256.0f;
                my_scale_back = need_scale ? 64.0f : 1.0f;
                if (need_scale) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        my_x[i].x = iq_h2u2(__hmul2(iq_u2h2(my_x[i].x), sc64));
                        my_x[i].y = iq_h2u2(__hmul2(iq_u2h2(my_x[i].y), sc64));
                        my_x[i].z = iq_h2u2(__hmul2(iq_u2h2(my_x[i].z), sc64));
                        my_x[i].w = iq_h2u2(__hmul2(iq_u2h2(my_x[i].w), sc64));
                    }
                }
            }
            const uint32_t * my_xp = reinterpret_cast<const uint32_t *>(my_x);
            const int sb = s >> 3;

            const uint2 w01a = __ldg(reinterpret_cast<const uint2 *>(wa + iq_block_off(ra, s, nb, 8, tiled)));
            const uint2 w01b = __ldg(reinterpret_cast<const uint2 *>(wa + iq_block_off(rb, s, nb, 8, tiled)));
            const float da = __half2float(__ldg(reinterpret_cast<const __half *>(aux + (int64_t(ra) * nsb + sb) * 4)));
            const float db = __half2float(__ldg(reinterpret_cast<const __half *>(aux + (int64_t(rb) * nsb + sb) * 4)));
            uint32_t wa_h2[16], wb_h2[16];
            iq2xxs_unpack_h2(w01a, grid64, wa_h2);
            iq2xxs_unpack_h2(w01b, grid64, wb_h2);

            uint2 w01a2{}, w01b2{};
            float da2 = 0.0f, db2 = 0.0f;
            uint32_t wa2_h2[PAIR_FUSED ? 16 : 1], wb2_h2[PAIR_FUSED ? 16 : 1];
            if constexpr (PAIR_FUSED) {
                w01a2 = __ldg(reinterpret_cast<const uint2 *>(wb + iq_block_off(ra, s, nb, 8, tiled)));
                w01b2 = __ldg(reinterpret_cast<const uint2 *>(wb + iq_block_off(rb, s, nb, 8, tiled)));
                da2 = __half2float(__ldg(reinterpret_cast<const __half *>(aux2 + (int64_t(ra) * nsb + sb) * 4)));
                db2 = __half2float(__ldg(reinterpret_cast<const __half *>(aux2 + (int64_t(rb) * nsb + sb) * 4)));
                iq2xxs_unpack_h2(w01a2, grid64, wa2_h2);
                iq2xxs_unpack_h2(w01b2, grid64, wb2_h2);
            }

            for (int c = 0; c < nc; ++c) {
                const int src_lane = (c << 2) | t;
                uint32_t xp[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) xp[i] = __shfl_sync(0xffffffffu, my_xp[i], src_lane);
                const float sb_c = __shfl_sync(0xffffffffu, my_scale_back, src_lane);
                const __half * xg_blk_c = xh + int64_t(dmap[2 + c]) * k + int64_t(s) * 32;
                acc_a[c][0] += iq2xxs_dot32_unpacked(wa_h2, w01a, da, xp, sb_c, xg_blk_c, grid64);
                acc_a[c][1] += iq2xxs_dot32_unpacked(wb_h2, w01b, db, xp, sb_c, xg_blk_c, grid64);
                if constexpr (PAIR_FUSED) {
                    acc_b[c][0] += iq2xxs_dot32_unpacked(wa2_h2, w01a2, da2, xp, sb_c, xg_blk_c, grid64);
                    acc_b[c][1] += iq2xxs_dot32_unpacked(wb2_h2, w01b2, db2, xp, sb_c, xg_blk_c, grid64);
                }
            }
        }

        for (int c = 0; c < nc; ++c) {
            float v0 = acc_a[c][0], v1 = acc_a[c][1];
            v0 += __shfl_xor_sync(0xffffffffu, v0, 2); v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 2); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
            if (t == 0) { red_a[warp][c][g] = v0; red_a[warp][c][g + 8] = v1; }
            if constexpr (PAIR_FUSED) {
                float u0 = acc_b[c][0], u1 = acc_b[c][1];
                u0 += __shfl_xor_sync(0xffffffffu, u0, 2); u0 += __shfl_xor_sync(0xffffffffu, u0, 1);
                u1 += __shfl_xor_sync(0xffffffffu, u1, 2); u1 += __shfl_xor_sync(0xffffffffu, u1, 1);
                if (t == 0) { red_b[warp][c][g] = u0; red_b[warp][c][g + 8] = u1; }
            }
        }
        __syncthreads();
        if (tid < nc * 16) {
            const int c = tid >> 4;
            const int rr = tid & 15;
            const int r = row0 + rr;
            if (r < rows) {
                const int64_t out_row = dmap[2 + kDedupCols + c];
                float va = 0.0f;
#pragma unroll
                for (int w2 = 0; w2 < NW; ++w2) va += red_a[w2][c][rr];
                ya[out_row * rows + r] = __float2bfloat16_rn(va);
                if constexpr (PAIR_FUSED) {
                    float vb = 0.0f;
#pragma unroll
                    for (int w2 = 0; w2 < NW; ++w2) vb += red_b[w2][c][rr];
                    yb[out_row * rows + r] = __float2bfloat16_rn(vb);
                }
            }
        }
    }
#endif
}

}  // namespace

bool k_iq_vec_matvec(int fmt, const uint8_t * w, const void * aux, const __half * x,
                     __nv_bfloat16 * y, int rows, int cols, const int * ids, int n, int topk,
                     bool per_expert_input, bool tiled, cudaStream_t stream) {
    if ((fmt != 11 && fmt != 8) || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 ||
        cols < 1024 || (cols % 256) != 0 || !tqllm::has_mma_m16n8())
        return false;
    const int groups = n * topk;
    const int use_tiled = (tiled && (rows % 16) == 0) ? 1 : 0;
    if (fmt == 11) {
        if (per_expert_input && (rows % 32) == 0) {
            const dim3 grid(unsigned(rows / 32), unsigned(groups));
            iq1s_vec_k<4, 2, false><<<grid, 128, 0, stream>>>(
                w, aux, nullptr, nullptr, x, y, nullptr, rows, cols, ids, topk, true, use_tiled);
        } else {
            const dim3 grid(unsigned((rows + 15) / 16), unsigned(groups));
            iq1s_vec_k<8, 1, false><<<grid, 256, 0, stream>>>(
                w, aux, nullptr, nullptr, x, y, nullptr, rows, cols, ids, topk, per_expert_input, use_tiled);
        }
        return true;
    }
    const dim3 grid(unsigned((rows + 15) / 16), unsigned(groups));
    iq2xxs_vec_k<8, 1, false><<<grid, 256, 0, stream>>>(
        w, aux, nullptr, nullptr, x, y, nullptr, rows, cols, ids, topk, per_expert_input, use_tiled);
    return true;
}

bool k_iq_vec_matvec2(int fmt, const uint8_t * wa, const void * auxa,
                      const uint8_t * wb, const void * auxb, const __half * x,
                      __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols,
                      const int * ids, int n, int topk, bool tiled, cudaStream_t stream) {
    if ((fmt != 11 && fmt != 8) || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 ||
        cols < 1024 || (cols % 256) != 0 || !tqllm::has_mma_m16n8())
        return false;
    const int groups = n * topk;
    const int use_tiled = (tiled && (rows % 16) == 0) ? 1 : 0;
    const dim3 grid(unsigned((rows + 15) / 16), unsigned(groups));
    if (fmt == 11) {
        iq1s_vec_k<8, 1, true><<<grid, 256, 0, stream>>>(
            wa, auxa, wb, auxb, x, ya, yb, rows, cols, ids, topk, false, use_tiled);
    } else {
        iq2xxs_vec_k<8, 1, true><<<grid, 256, 0, stream>>>(
            wa, auxa, wb, auxb, x, ya, yb, rows, cols, ids, topk, false, use_tiled);
    }
    return true;
}

bool k_iq_vec_matvec_dedup(int fmt, const uint8_t * w, const void * aux, const __half * x,
                           __nv_bfloat16 * y, int rows, int cols, const int * dmap, int groups,
                           bool tiled, cudaStream_t stream) {
    if ((fmt != 11 && fmt != 8) || groups <= 0 || groups > 65535 ||
        cols < 1024 || (cols % 256) != 0 || !tqllm::has_mma_m16n8())
        return false;
    const int use_tiled = (tiled && (rows % 16) == 0) ? 1 : 0;
    const dim3 grid(unsigned((rows + 15) / 16), unsigned(std::min(groups, kDedupGridGroups)));
    if (fmt == 11) {
        iq1s_vec_dedup_k<8, false><<<grid, 256, 0, stream>>>(
            w, aux, nullptr, nullptr, x, y, nullptr, rows, cols, dmap, groups, use_tiled);
        return true;
    }
    iq2xxs_vec_dedup_k<8, false><<<grid, 256, 0, stream>>>(
        w, aux, nullptr, nullptr, x, y, nullptr, rows, cols, dmap, groups, use_tiled);
    return true;
}

bool k_iq_vec_matvec_dedup2(int fmt, const uint8_t * wa, const void * auxa,
                            const uint8_t * wb, const void * auxb, const __half * x,
                            __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols,
                            const int * dmap, int groups, bool tiled, cudaStream_t stream) {
    if ((fmt != 11 && fmt != 8) || groups <= 0 || groups > 65535 ||
        cols < 1024 || (cols % 256) != 0 || !tqllm::has_mma_m16n8())
        return false;
    const int use_tiled = (tiled && (rows % 16) == 0) ? 1 : 0;
    const dim3 grid(unsigned((rows + 15) / 16), unsigned(std::min(groups, kDedupGridGroups)));
    if (fmt == 11) {
        iq1s_vec_dedup_k<8, true><<<grid, 256, 0, stream>>>(
            wa, auxa, wb, auxb, x, ya, yb, rows, cols, dmap, groups, use_tiled);
    } else {
        iq2xxs_vec_dedup_k<8, true><<<grid, 256, 0, stream>>>(
            wa, auxa, wb, auxb, x, ya, yb, rows, cols, dmap, groups, use_tiled);
    }
    return true;
}

}  // namespace tqllm_cuda
