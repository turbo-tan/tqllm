#include "zero_copy_guard.hpp"
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "dflash_kernels.cuh"
#include "common_kernels.cuh"
#include "gumbel.hpp"

#include <math_constants.h>

namespace {

__constant__ float Q_SIGNS[32] = {+1, -1, +1, -1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, -1, +1,
                                  -1, -1, +1, -1, +1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, +1};
__constant__ float Q_CB[8] = {-1.996684f, -1.291398f, -0.740341f, -0.247508f,
                              0.230106f,  0.725222f,  1.277503f,  1.988943f};
__constant__ float Q_BOUND[7] = {-1.644041f, -1.015870f, -0.493924f, -0.008701f, 0.477664f, 1.001362f, 1.633223f};

__device__ __forceinline__ float grp8_sum(float v) {  // sum over the 8 lanes of an aligned group
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t choose(float v) {
    uint32_t idx = 0;
#pragma unroll
    for (int b = 0; b < 7; ++b) idx += v > Q_BOUND[b] ? 1u : 0u;
    return idx;
}

__device__ uint32_t encode_e3m5(float val) {
    if (!(val > 0.f)) return 0;
    int e = int(floorf(log2f(val))) + 9;
    e = e < 0 ? 0 : (e > 7 ? 7 : e);
    const float mant = val / ldexpf(1.f, e - 9) - 1.f;
    int m = int(rintf(mant * 32.f));
    m = m < 0 ? 0 : (m > 31 ? 31 : m);
    return uint32_t((e << 5) | m);
}

// One warp per 32-weight block, lane = element.
__global__ void tq3_quantize_k(const float * x, uint4 * out, int64_t nblocks) {
    const int64_t b = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (b >= nblocks) return;
    float v = x[b * 32 + lane] * Q_SIGNS[lane];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? o - v : v + o;
    }
    v *= 0.17677669529663687f;
    float scale = fmaxf(sqrtf(grp8_sum(v * v) / 8.f), 1e-10f);
    uint32_t idx = 0;
    for (int it = 0; it < 4; ++it) {
        idx = choose(v / fmaxf(scale, 1e-10f));
        const float c = Q_CB[idx];
        const float numer = grp8_sum(v * c), denom = grp8_sum(c * c);
        if (denom > 1e-12f) scale = fmaxf(numer / denom, 1e-10f);
    }
    // the reference keeps the indices of the last refinement pass (not re-chosen for the final scale)
    const int g = lane / 8, j = lane % 8;
    uint32_t word = idx << (3 * j);  // 24-bit group word
    word |= __shfl_xor_sync(0xffffffffu, word, 1);
    word |= __shfl_xor_sync(0xffffffffu, word, 2);
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    const uint32_t sb = encode_e3m5(scale) << (8 * g);
    const uint32_t g0 = __shfl_sync(0xffffffffu, word, 0), g1 = __shfl_sync(0xffffffffu, word, 8);
    const uint32_t g2 = __shfl_sync(0xffffffffu, word, 16), g3 = __shfl_sync(0xffffffffu, word, 24);
    const uint32_t scales = __shfl_sync(0xffffffffu, sb, 0) | __shfl_sync(0xffffffffu, sb, 8) |
                            __shfl_sync(0xffffffffu, sb, 16) | __shfl_sync(0xffffffffu, sb, 24);
    if (lane == 0) out[b] = make_uint4(scales, g0 | (g1 << 24), (g1 >> 8) | (g2 << 16), (g2 >> 16) | (g3 << 8));
}

__global__ void dflash_conv_k(const __nv_bfloat16 * h, const __nv_bfloat16 * dyn, int ds, const float * base, int side,
                              __nv_bfloat16 * y, const __nv_bfloat16 * residual, int C, int group, int block) {
    const int t = blockIdx.y, tb = block > 0 ? t % block : t, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int G = C / group, gi = c / group;
    float acc = 0.f;
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        if (tb - tap < 0) continue;
        const int ci = tap + 2 * side;
        const float w = __bfloat162float(dyn[int64_t(t) * ds + gi + G * ci]) + base[c + int64_t(C) * ci];
        acc += w * __bfloat162float(h[int64_t(t - tap) * C + c]);
    }
    __nv_bfloat16 out = __float2bfloat16_rn(acc);
    if (residual) {
        out = __float2bfloat16_rn(__bfloat162float(out) + __bfloat162float(residual[int64_t(t) * C + c]));
    }
    y[int64_t(t) * C + c] = out;
}

struct alignas(8) DflFq4ActGrp {
    float sx;
    int32_t xsum;
};
static_assert(sizeof(DflFq4ActGrp) == 8, "DflFq4ActGrp size mismatch");

__device__ __forceinline__ void dfl_zero_fq4_pad_grp(uint2 * __restrict__ x_tiles, int tok, int grp, int C) {
    const int lane = int(threadIdx.x) & 31;
    const int nb32 = C >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    const size_t b32 = size_t(grp) * 8u + size_t(u_step);
    x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(0u, 0u);
}

__device__ __forceinline__ void dfl_warp_quant_fq4_grp256(
    const __nv_bfloat16 ob[8],
    uint32_t sm_w_warp[64],
    uint2 * __restrict__ x_tiles,
    DflFq4ActGrp * __restrict__ meta,
    int tok,
    int grp,
    int C
) {
    const int lane = int(threadIdx.x) & 31;
    const int ng = C >> 8;
    const int nb32 = C >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    const size_t b32 = size_t(grp) * 8u + size_t(u_step);

    float fv[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        fv[j] = __bfloat162float(ob[j]);
        amax = fmaxf(amax, fabsf(fv[j]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sx = fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f);
    const float inv = 1.0f / sx;

    uint32_t p_lo = 0u, p_hi = 0u;
    int s_lane = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q0 = __float2int_rn(fv[j] * inv);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        s_lane += q0;
        p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q1 = __float2int_rn(fv[4 + j] * inv);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        s_lane += q1;
        p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
    }
    if (lane == 0) {
        meta[size_t(tok) * size_t(ng) + size_t(grp)] = DflFq4ActGrp{sx, s_lane};
    }
    reinterpret_cast<uint2 *>(sm_w_warp)[lane] = make_uint2(p_lo, p_hi);
    __syncwarp();
    const uint32_t b0 = sm_w_warp[u_step * 8 + t];
    const uint32_t b1 = sm_w_warp[u_step * 8 + 4 + t];
    x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(b0, b1);
    __syncwarp();
}

__global__ void __launch_bounds__(128) dflash_conv_v8_fq4_k(
    const __nv_bfloat16 * __restrict__ h,
    const __nv_bfloat16 * __restrict__ dyn,
    int ds,
    const float * __restrict__ base,
    int side,
    __nv_bfloat16 * __restrict__ y,
    uint2 * __restrict__ fq4_xt,
    DflFq4ActGrp * __restrict__ fq4_meta,
    int valid_n,
    int C,
    int group
) {
    __shared__ __align__(16) uint32_t sm_w[4][64];
    const int t = int(blockIdx.y);
    const int c0 = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 8;
    if (c0 >= C) return;
    const int grp = c0 >> 8;
    if (t >= valid_n) {
        dfl_zero_fq4_pad_grp(fq4_xt, t, grp, C);
        return;
    }
    const int G = C / group;
    const int gi = c0 / group;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        if (t - tap < 0) continue;
        const int ci = tap + 2 * side;
        const float dyn_w = __bfloat162float(__ldg(dyn + int64_t(t) * ds + gi + G * ci));
        const float4 b0 = __ldg(reinterpret_cast<const float4 *>(base + int64_t(C) * ci + c0));
        const float4 b1 = __ldg(reinterpret_cast<const float4 *>(base + int64_t(C) * ci + c0 + 4));
        const uint4 hv = __ldg(reinterpret_cast<const uint4 *>(h + int64_t(t - tap) * C + c0));
        const __nv_bfloat16 * hb = reinterpret_cast<const __nv_bfloat16 *>(&hv);
        const float bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] += (dyn_w + bw[j]) * __bfloat162float(hb[j]);
        }
    }
    uint4 out_u{};
    __nv_bfloat16 * ob = reinterpret_cast<__nv_bfloat16 *>(&out_u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        ob[j] = __float2bfloat16_rn(acc[j]);
    }
    if (y) {
        *reinterpret_cast<uint4 *>(y + int64_t(t) * C + c0) = out_u;
    }
    dfl_warp_quant_fq4_grp256(ob, sm_w[threadIdx.x >> 5], fq4_xt, fq4_meta, t, grp, C);
}

__global__ void __launch_bounds__(128) dflash_conv_v8_k(
    const __nv_bfloat16 * __restrict__ h,
    const __nv_bfloat16 * __restrict__ dyn,
    int ds,
    const float * __restrict__ base,
    int side,
    __nv_bfloat16 * __restrict__ y,
    const __nv_bfloat16 * __restrict__ residual,
    int C,
    int group,
    int block
) {
    const int t = int(blockIdx.y);
    const int tb = block > 0 ? (t % block) : t;
    const int c0 = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 8;
    if (c0 >= C) return;
    const int G = C / group;
    const int gi = c0 / group;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        if (tb - tap < 0) continue;
        const int ci = tap + 2 * side;
        const float dyn_w = __bfloat162float(__ldg(dyn + int64_t(t) * ds + gi + G * ci));
        const float4 b0 = __ldg(reinterpret_cast<const float4 *>(base + int64_t(C) * ci + c0));
        const float4 b1 = __ldg(reinterpret_cast<const float4 *>(base + int64_t(C) * ci + c0 + 4));
        const uint4 hv = __ldg(reinterpret_cast<const uint4 *>(h + int64_t(t - tap) * C + c0));
        const __nv_bfloat16 * hb = reinterpret_cast<const __nv_bfloat16 *>(&hv);
        const float bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] += (dyn_w + bw[j]) * __bfloat162float(hb[j]);
        }
    }
    uint4 out_u{};
    __nv_bfloat16 * ob = reinterpret_cast<__nv_bfloat16 *>(&out_u);
    if (residual) {
        const uint4 rv = __ldg(reinterpret_cast<const uint4 *>(residual + int64_t(t) * C + c0));
        const __nv_bfloat16 * rb = reinterpret_cast<const __nv_bfloat16 *>(&rv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __nv_bfloat16 cv = __float2bfloat16_rn(acc[j]);
            ob[j] = __float2bfloat16_rn(__bfloat162float(cv) + __bfloat162float(rb[j]));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ob[j] = __float2bfloat16_rn(acc[j]);
        }
    }
    *reinterpret_cast<uint4 *>(y + int64_t(t) * C + c0) = out_u;
}

// One block per row; 16 selection rounds, each an argmax over values strictly below the previous pick.
__global__ void topk16_k(const float * x, int len, float * vals, uint32_t * idx) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float last_v;
    __shared__ uint32_t last_i;
    const float * xr = x + int64_t(blockIdx.x) * len;
    if (threadIdx.x == 0) {
        last_v = CUDART_INF_F;
        last_i = 0xffffffffu;
    }
    __syncthreads();
    for (int r = 0; r < 16; ++r) {
        float bv = -CUDART_INF_F;
        uint32_t bi = 0xffffffffu;
        const float lv = last_v;
        const uint32_t li = last_i;
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            const float v = xr[i];
            const bool below = v < lv || (v == lv && uint32_t(i) > li);  // strictly after the last pick
            if (below && (v > bv || (v == bv && uint32_t(i) < bi))) {
                bv = v;
                bi = i;
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (threadIdx.x % 32 == 0) {
            sv[threadIdx.x / 32] = bv;
            si[threadIdx.x / 32] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < 8; ++w)
                if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                    bv = sv[w];
                    bi = si[w];
                }
            vals[blockIdx.x * 16 + r] = bv;
            idx[blockIdx.x * 16 + r] = bi;
            last_v = bv;
            last_i = bi;
        }
        __syncthreads();
    }
}

// Element r of vocabulary row `row` of a [vocab][rank] selector table, as the BF16 value the drafter scores with.
// Q4_K rows stay in their 144-byte blocks (one per 256 values) and are decoded here with the operations of the host
// reference (dequant.cpp q4k: d * sc, dmin * m, then d1 * q - m1, no FMA) and rounded to BF16, so the values are the
// ones the BF16 table expanded at load held.
template <bool Q4K>
__device__ __forceinline__ float sel_at(const void * t, uint32_t row, int rank, int r) {
    if constexpr (!Q4K) {
        return __bfloat162float(static_cast<const __nv_bfloat16 *>(t)[int64_t(row) * rank + r]);
    } else {
        const uint8_t * b = static_cast<const uint8_t *>(t) + (int64_t(row) * (rank / 256) + r / 256) * 144;
        const int e = r % 256, j = e / 32;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(b)));
        const float mn = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(b + 2)));
        const uint8_t * sc = b + 4;
        int s, m;
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
        const int q = (b[16 + (e / 64) * 32 + e % 32] >> ((j & 1) * 4)) & 0xF;
        const float v = __fsub_rn(__fmul_rn(__fmul_rn(d, float(s)), float(q)), __fmul_rn(mn, float(m)));
        return __bfloat162float(__float2bfloat16_rn(v));
    }
}

// grid (n - 1 positions, 16 predecessors), block = rank threads (256). Writes score[i][j][k] for positions i >= 1.
template <bool Q4K>
__global__ void dflash_lattice_k(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate, int gs,
                                 const void * next, const void * prev, uint32_t anchor,
                                 const uint32_t * anchor_dev, int rank,
                                 float * score, int cand_seq_stride = 0, int gate_seq_stride = 0,
                                 int score_seq_stride = 0) {
    __shared__ float red[32];
    const int a = blockIdx.z;
    if (a) {
        cand += int64_t(a) * cand_seq_stride;
        unary += int64_t(a) * cand_seq_stride;
        gate += int64_t(a) * gate_seq_stride;
        score += int64_t(a) * score_seq_stride;
        if (anchor_dev) anchor_dev += a;
    }
    const int i = blockIdx.x + 1, j = blockIdx.y, r = threadIdx.x;
    const bool act = r < rank;
    const uint32_t p = i == 1 ? (anchor_dev ? *anchor_dev : anchor) : cand[(i - 1) * 16 + j];
    const bool p_ok = act && p != 0xffffffffu;
    const float cond = p_ok ? sel_at<Q4K>(prev, p, rank, r) * __bfloat162float(gate[int64_t(i) * gs + r]) : 0.f;
    const int nwarps = (rank + 31) / 32;
    for (int k = 0; k < 16; ++k) {
        const uint32_t ck = cand[i * 16 + k];
        const bool c_ok = ck != 0xffffffffu;
        float v = (p_ok && c_ok) ? sel_at<Q4K>(next, ck, rank, r) * cond : 0.f;
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (r % 32 == 0) red[r / 32] = v;
        __syncthreads();
        if (r == 0) {
            float t = 0.f;
            for (int w = 0; w < nwarps; ++w) t += red[w];
            score[(int64_t(i) * 16 + j) * 16 + k] = c_ok ? (t + unary[i * 16 + k]) : -CUDART_INF_F;
        }
        __syncthreads();
    }
}

} // namespace

namespace {
__global__ void gather_rows_k(const uint8_t * src, uint8_t * dst, const uint32_t * ids, int64_t row_bytes) {
    const int64_t r = blockIdx.x;
    const uint8_t * s = src + int64_t(ids[r]) * row_bytes;
    uint8_t * d = dst + r * row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
}
__global__ void map_ids_k(uint32_t * idx, const uint32_t * ids, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t id = idx[i];
        idx[i] = (id != 0xffffffffu) ? ids[id] : 0xffffffffu;
    }
}
} // namespace

namespace tqllm_cuda {

void tq3_quantize(const float * x, void * out, int64_t nblocks, cudaStream_t s) {
    tq3_quantize_k<<<int((nblocks * 32 + 255) / 256), 256, 0, s>>>(x, static_cast<uint4 *>(out), nblocks);
}

void dflash_conv(const __nv_bfloat16 * h, const __nv_bfloat16 * dyn, int dyn_stride, const float * base, int side,
                 __nv_bfloat16 * y, int n, int channels, int group, cudaStream_t s, int block,
                 const __nv_bfloat16 * residual, void * fq4_xt, void * fq4_meta) {
    if (n <= 0 || channels <= 0) return;
    if (fq4_xt && fq4_meta && block == 0 && !residual && n <= 16 &&
        (channels & 255) == 0 && (group & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(h) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(base) & 15) == 0 &&
        (!y || (reinterpret_cast<uintptr_t>(y) & 15) == 0)) {
        const int c8 = channels >> 3;
        const unsigned pad_b = (n <= 8) ? 8u : 16u;
        dflash_conv_v8_fq4_k<<<dim3(unsigned((c8 + 127) / 128), pad_b), 128, 0, s>>>(
            h, dyn, dyn_stride, base, side, y,
            static_cast<uint2 *>(fq4_xt), static_cast<DflFq4ActGrp *>(fq4_meta),
            n, channels, group);
        return;
    }
    if ((channels & 7) == 0 && (group & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(h) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(base) & 15) == 0 &&
        y && (reinterpret_cast<uintptr_t>(y) & 15) == 0 &&
        (!residual || (reinterpret_cast<uintptr_t>(residual) & 15) == 0)) {
        const int c8 = channels >> 3;
        dflash_conv_v8_k<<<dim3(unsigned((c8 + 127) / 128), unsigned(n)), 128, 0, s>>>(
            h, dyn, dyn_stride, base, side, y, residual, channels, group, block);
        return;
    }
    dflash_conv_k<<<dim3((channels + 255) / 256, n), 256, 0, s>>>(
        h, dyn, dyn_stride, base, side, y, residual, channels, group, block);
}

void topk16(const float * x, int len, int rows, float * vals, uint32_t * idx, cudaStream_t s) {
    topk16_k<<<rows, 256, 0, s>>>(x, len, vals, idx);
}

void dflash_lattice(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate, int gate_stride,
                    SelTable next, SelTable prev, uint32_t anchor, int n, int rank,
                    float * score, cudaStream_t s, const uint32_t * anchor_dev) {
    if (n < 2) return;
    if (next.q4k != prev.q4k) throw std::runtime_error("dflash_lattice: selector tables in different formats");
    if (rank <= 0 || rank > 1024 || (next.q4k && (rank % 256) != 0) ||
        !cand || !unary || !gate || !next.p || !prev.p || !score)
        throw std::invalid_argument("dflash_lattice: invalid rank or pointer");
    const dim3 grid(n - 1, 16);
    const unsigned threads = unsigned(((rank + 31) / 32) * 32);
    if (next.q4k)
        dflash_lattice_k<true><<<grid, threads, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, anchor, anchor_dev,
                                                        rank, score);
    else
        dflash_lattice_k<false><<<grid, threads, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, anchor, anchor_dev,
                                                         rank, score);
}

void dflash_lattice_multi(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate,
                          int cand_seq_stride, int gate_seq_stride, int score_seq_stride, int gate_stride,
                          SelTable next, SelTable prev, int n, int rank, float * score,
                          const uint32_t * anchor_dev, int S, cudaStream_t s) {
    if (n < 2 || S <= 0) return;
    if (next.q4k != prev.q4k) throw std::runtime_error("dflash_lattice_multi: selector tables in different formats");
    if (rank <= 0 || rank > 1024 || (next.q4k && (rank % 256) != 0) ||
        !cand || !unary || !gate || !next.p || !prev.p || !score)
        throw std::invalid_argument("dflash_lattice_multi: invalid rank or pointer");
    const dim3 grid(unsigned(n - 1), 16u, unsigned(S));
    const unsigned threads = unsigned(((rank + 31) / 32) * 32);
    if (next.q4k)
        dflash_lattice_k<true><<<grid, threads, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, 0, anchor_dev,
                                                        rank, score, cand_seq_stride, gate_seq_stride, score_seq_stride);
    else
        dflash_lattice_k<false><<<grid, threads, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, 0, anchor_dev,
                                                         rank, score, cand_seq_stride, gate_seq_stride, score_seq_stride);
}

namespace {
// One block per descriptor: row d <- row cols[d] for d = 1 .. k - 1 in order (cols[d] >= d, so no source row is
// overwritten before it is read); rows start at base + (use_pos ? pos : 0) * row_bytes.
__global__ void gather_path_k(const tqllm_cuda::PathGather * g, const int * cols, int k, int pos) {
    const auto & dsc = g[blockIdx.x];
    uint8_t * base = static_cast<uint8_t *>(dsc.base) + (dsc.use_pos ? int64_t(pos) * dsc.row_bytes : 0);
    for (int d = 1; d < k; ++d) {
        const int c = cols[d];
        if (c != d) {
            const uint4 * s = reinterpret_cast<const uint4 *>(base + int64_t(c) * dsc.row_bytes);
            uint4 * t = reinterpret_cast<uint4 *>(base + int64_t(d) * dsc.row_bytes);
            for (int64_t i = threadIdx.x; i < dsc.row_bytes / 16; i += blockDim.x) t[i] = s[i];
        }
        __syncthreads();
    }
}
}  // namespace

namespace {
// Max finite score across non-sentinel candidates in a 16-entry lattice row.
__device__ __forceinline__ bool row_max_finite(const float * row, const uint32_t * ids, float & mx) {
    mx = -CUDART_INF_F;
    bool any = false;
    for (int k = 0; k < 16; ++k) {
        if (ids[k] != 0xffffffffu && isfinite(row[k])) {
            mx = any ? fmaxf(mx, row[k]) : row[k];
            any = true;
        }
    }
    return any;
}

// A lattice row of a sampled request: val[k] = log softmax over its 16 candidates of sharp * (score / T + noise), the noise
// of the target's own draw at output index `index`; -inf for a candidate below the cut. Returns the best candidate, or -1 if none survives.
__device__ int coupled_row(const float * row, const uint32_t * ids, const TreeNoise & w, uint32_t index, float sharp, float * val) {
    float mx = -CUDART_INF_F;
    if (!row_max_finite(row, ids, mx)) {
        for (int k = 0; k < 16; ++k) val[k] = -CUDART_INF_F;
        return -1;
    }
    const uint64_t key = tqllm::gumbel_key(w.seed, index);
    int b = -1;
    for (int k = 0; k < 16; ++k) {
        val[k] = -CUDART_INF_F;
        if (ids[k] == 0xffffffffu || !isfinite(row[k])) continue;
        const float l = (row[k] - mx) * w.inv_temp;
        if (!isfinite(l) || l < w.log_cut) continue;
        const float u = (float(tqllm::gumbel_bits(key, ids[k])) + 0.5f) * tqllm::kGumbelUnit;
        val[k] = l - logf(-logf(u));
        if (b < 0 || val[k] > val[b] || (val[k] == val[b] && ids[k] < ids[b])) b = k;
    }
    if (b < 0) return -1;
    const float top = val[b];
    const float sc = fmaxf(sharp, 0.f);
    float z = 0.f;
    for (int k = 0; k < 16; ++k) {
        if (!isfinite(val[k])) { val[k] = -CUDART_INF_F; continue; }
        val[k] = (val[k] - top) * sc;
        z += expf(val[k]);
    }
    const float lz = logf(z);
    for (int k = 0; k < 16; ++k) {
        if (isfinite(val[k])) val[k] -= lz;
    }
    return b;
}
// Best-first token tree over the DFlash2 lattice, on the device (one thread): node = (depth d, candidate c, parent);
// log p(c | parent's candidate) = softmax of score[d][parent cand][.] (d == 1: the anchor row 0). Writes the verify
// block: tok[0] = anchor, then budget nodes parent-before-child, with parents and depths.
__global__ void dflash_tree_k(const uint32_t * idx, const float * score, const uint32_t * anchor, int B, int budget,
                              uint32_t * tok, int * par, int * dep, float inv_temp, float min_prob,
                              float * path_prob, uint32_t * chain_tok, float * chain_prob, TreeNoise noise) {
    if (threadIdx.x || blockIdx.x) return;
    constexpr int MAXN = 16, POOL = 256;
    // Shared memory, not the stack: CUDA reserves a kernel's stack for every thread the GPU can hold, so 4 KB here took
    // hundreds of MB at the first launch, and on a full card the launch was refused.
    __shared__ float nlp[MAXN], plp[POOL], val[16];
    __shared__ int ncand[MAXN], ndep[MAXN], pd[POOL], pc[POOL], pp[POOL];
    int np = 0, n = 1;
    const uint32_t anc = *anchor;
    tok[0] = anc, par[0] = -1, dep[0] = 0, nlp[0] = 0.f, ncand[0] = 0, ndep[0] = 0;
    if (path_prob) path_prob[0] = 1.f;
    for (int i = 1; i <= budget && i < MAXN; ++i) {
        tok[i] = 0u;
        par[i] = 0;
        dep[i] = -1;
        if (path_prob) path_prob[i] = 0.f;
    }
    auto push = [&](int node) {
        const int d = ndep[node] + 1;
        if (d >= B) return;
        const float * row = score + (int64_t(d) * 16 + (d == 1 ? 0 : ncand[node])) * 16;
        if (noise.on) {
            if (coupled_row(row, idx + d * 16, noise, noise.base + uint32_t(d - 1), inv_temp, val) < 0) return;
            for (int k = 0; k < 16 && np < POOL; ++k) {
                if (!isfinite(val[k])) continue;
                plp[np] = nlp[node] + val[k];
                pd[np] = d, pc[np] = k, pp[np] = node, ++np;
            }
            return;
        }
        float mx = -CUDART_INF_F;
        if (!row_max_finite(row, idx + d * 16, mx)) return;
        float z = 0.f;
        for (int k = 0; k < 16; ++k)
            if (idx[d * 16 + k] != 0xffffffffu && isfinite(row[k])) z += expf((row[k] - mx) * inv_temp);
        const float lz = logf(z);
        for (int k = 0; k < 16 && np < POOL; ++k) {
            if (idx[d * 16 + k] == 0xffffffffu || !isfinite(row[k])) continue;
            plp[np] = nlp[node] + (row[k] - mx) * inv_temp - lz;
            pd[np] = d, pc[np] = k, pp[np] = node, ++np;
        }
    };
    if (budget > 0) push(0);
    const float log_min = min_prob > 0.f ? logf(min_prob) : -1e30f;
    while (n < budget + 1 && n < MAXN && np > 0) {
        int b = -1;
        for (int i = 0; i < np; ++i)
            if (b < 0 || plp[i] > plp[b] ||
                (noise.on && plp[i] == plp[b] && idx[pd[i] * 16 + pc[i]] < idx[pd[b] * 16 + pc[b]])) b = i;
        if (n >= 2 && plp[b] < log_min) break;
        tok[n] = idx[pd[b] * 16 + pc[b]], par[n] = pp[b], dep[n] = pd[b];
        nlp[n] = plp[b], ncand[n] = pc[b], ndep[n] = pd[b];
        if (path_prob) path_prob[n] = expf(plp[b]);
        --np, plp[b] = plp[np], pd[b] = pd[np], pc[b] = pc[np], pp[b] = pp[np];
        push(n++);
    }
    if (chain_tok || chain_prob) {
        const int max_c = (budget < B - 1) ? budget : (B - 1);
        if (chain_tok) chain_tok[0] = anc;
        if (chain_prob) chain_prob[0] = 1.f;
        int pred = 0;
        float cum_lp = 0.f;
        for (int d = 1; d <= max_c && d < MAXN; ++d) {
            int first_valid = -1;
            for (int k = 0; k < 16; ++k) {
                if (idx[d * 16 + k] != 0xffffffffu) { first_valid = k; break; }
            }
            if (first_valid < 0) {
                // Empty sentinel row: zero-fill remaining chain entries instead of leaving stale/sentinel tokens.
                for (int d2 = d; d2 <= max_c && d2 < MAXN; ++d2) {
                    if (chain_tok) chain_tok[d2] = 0u;
                    if (chain_prob) chain_prob[d2] = 0.f;
                }
                break;
            }
            const float * row = score + (int64_t(d) * 16 + pred) * 16;
            int best = -1;
            if (noise.on) {
                best = coupled_row(row, idx + d * 16, noise, noise.base + uint32_t(d - 1), inv_temp, val);
                if (best < 0) break;
                cum_lp += val[best];
            } else {
                for (int k = 0; k < 16; ++k) {
                    if (idx[d * 16 + k] == 0xffffffffu || !isfinite(row[k])) continue;
                    if (best < 0 || row[k] > row[best]) best = k;
                }
                if (best >= 0) {
                    const float mx = row[best];
                    float z = 0.f;
                    for (int k = 0; k < 16; ++k)
                        if (idx[d * 16 + k] != 0xffffffffu && isfinite(row[k])) z += expf((row[k] - mx) * inv_temp);
                    cum_lp += -logf(z);
                } else {
                    // Valid IDs exist, but every score is non-finite: pick first non-sentinel ID with prob 0.
                    best = first_valid;
                    cum_lp = -CUDART_INF_F;
                }
            }
            if (chain_tok) chain_tok[d] = idx[d * 16 + best];
            if (chain_prob) chain_prob[d] = expf(cum_lp);
            pred = best;
        }
    }
}
// Greedy chain through the DFlash2 lattice (dflash_draft_batch's host chain, on the device): tok[i - 1], i = 1..want,
// is the first highest-scoring candidate in the row of the previous pick.
__global__ void dflash_chain_k(const uint32_t * idx, const float * score, int want, uint32_t * tok,
                               int idx_stride = 0, int score_stride = 0) {
    if (threadIdx.x) return;
    const int a = blockIdx.x;
    if (a) {
        idx += int64_t(a) * idx_stride;
        score += int64_t(a) * score_stride;
        tok += int64_t(a) * want;
    }
    int pred = 0;
    for (int i = 1; i <= want; ++i) {
        const float * row = score + (int64_t(i) * 16 + pred) * 16;
        int b = -1;
        for (int k = 0; k < 16; ++k) {
            if (idx[i * 16 + k] == 0xffffffffu) continue;
            if (b < 0 || row[b] < row[k]) b = k;
        }
        pred = (b >= 0) ? b : 0;
        tok[i - 1] = (b >= 0) ? idx[i * 16 + b] : 0u;
    }
}
}  // namespace

namespace {
__global__ void dflash_chain_coupled_k(const uint32_t * idx, const float * score, int want, uint32_t * tok, uint64_t seed,
                                       uint32_t base, float inv_temp, float log_cut) {
    if (threadIdx.x) return;
    int pred = 0;
    for (int i = 1; i <= want; ++i) {
        const float * row = score + (int64_t(i) * 16 + pred) * 16;
        float top = -CUDART_INF_F;
        const bool any_fin = row_max_finite(row, idx + i * 16, top);
        const uint64_t key = tqllm::gumbel_key(seed, base + uint32_t(i - 1));
        int b = -1; float best = -CUDART_INF_F;
        if (any_fin) {
            for (int k = 0; k < 16; ++k) {
                const uint32_t t = idx[i * 16 + k];
                if (t == 0xffffffffu || !isfinite(row[k])) continue;
                const float l = (row[k] - top) * inv_temp;
                if (!isfinite(l) || l < log_cut) continue;  // the cut stands in for the target's top-k / top-p (decode_rules coupled_draft_log_cut)
                const float u = (float(tqllm::gumbel_bits(key, t)) + 0.5f) * tqllm::kGumbelUnit;
                const float v = l - logf(-logf(u));
                if (isfinite(v) && (b < 0 || v > best || (v == best && t < idx[i * 16 + b]))) best = v, b = k;
            }
        }
        if (b < 0) {
            for (int k = 0; k < 16; ++k) {
                if (idx[i * 16 + k] != 0xffffffffu) { b = k; break; }
            }
        }
        pred = (b >= 0) ? b : 0;
        tok[i - 1] = (b >= 0) ? idx[i * 16 + b] : 0u;
    }
}
}  // namespace

void dflash_chain_coupled(const uint32_t * idx, const float * score, int want, uint32_t * tok, uint64_t seed, uint32_t base,
                          float inv_temp, float log_cut, cudaStream_t s) {
    if (want > 0) dflash_chain_coupled_k<<<1, 32, 0, s>>>(idx, score, want, tok, seed, base, inv_temp, log_cut);
}

void dflash_chain(const uint32_t * idx, const float * score, int want, uint32_t * tok, cudaStream_t s) {
    if (want > 0) dflash_chain_k<<<1, 32, 0, s>>>(idx, score, want, tok);
}

void dflash_chain_multi(const uint32_t * idx, const float * score, int idx_stride, int score_stride, int want,
                        uint32_t * tok, int S, cudaStream_t s) {
    if (want > 0 && S > 0) dflash_chain_k<<<unsigned(S), 32, 0, s>>>(idx, score, want, tok, idx_stride, score_stride);
}

namespace {
__global__ void dflash_set_int_k(int * dst, int v) {
    *dst = v;
}

__global__ void dflash_set_anchor_pos_k(uint32_t * dst_anchor, uint32_t anchor, int * dst_pos, int pos) {
    *dst_anchor = anchor;
    *dst_pos = pos;
}

__global__ void dflash_pack_drafts_k(uint32_t anchor, const uint32_t * __restrict__ tok, int want,
                                     uint32_t * __restrict__ dst_block_dev0,
                                     uint32_t * __restrict__ dst_drafts_map,
                                     uint32_t * __restrict__ dst_block_sysmem_map) {
    const int lane = int(threadIdx.x);
    if (lane <= want) {
        const uint32_t v = (lane == 0) ? anchor : tok[lane - 1];
        dst_block_dev0[lane] = v;
        if (dst_block_sysmem_map) {
            __stwt(dst_block_sysmem_map + lane, v);
        }
        if (lane > 0 && dst_drafts_map) {
            __stwt(dst_drafts_map + (lane - 1), v);
        }
    }
}
}  // namespace

void dflash_set_int(int * dst, int v, cudaStream_t s) {
    dflash_set_int_k<<<1, 1, 0, s>>>(dst, v);
}

void dflash_set_anchor_pos(uint32_t * dst_anchor, uint32_t anchor, int * dst_pos, int pos, cudaStream_t s) {
    dflash_set_anchor_pos_k<<<1, 1, 0, s>>>(dst_anchor, anchor, dst_pos, pos);
}

void dflash_pack_drafts(uint32_t anchor, const uint32_t * tok, int want,
                        uint32_t * dst_block_dev0, uint32_t * dst_drafts_map,
                        uint32_t * dst_block_sysmem_map, cudaStream_t s) {
    if (want > 0) {
        dflash_pack_drafts_k<<<1, 32, 0, s>>>(anchor, tok, want, dst_block_dev0, dst_drafts_map, dst_block_sysmem_map);
    }
}

void dflash_tree(const uint32_t * idx, const float * score, const uint32_t * anchor, int B, int budget, uint32_t * tok,
                 int * par, int * dep, cudaStream_t s, float inv_temp, float min_prob,
                 float * path_prob, uint32_t * chain_tok, float * chain_prob, const TreeNoise & noise) {
    dflash_tree_k<<<1, 32, 0, s>>>(idx, score, anchor, B, budget, tok, par, dep, inv_temp, min_prob,
                                   path_prob, chain_tok, chain_prob, noise);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("dflash_tree: ") + cudaGetErrorString(e));
}

void gather_path(const PathGather * descs, int n, const int * cols, int k, int pos, cudaStream_t s) {
    if (n > 0 && k > 1) gather_path_k<<<n, 256, 0, s>>>(descs, cols, k, pos);
}

void gather_rows(const void * src, void * dst, const uint32_t * ids, int n, int64_t row_bytes, cudaStream_t s) {
    require_device_memory(src, "gather_rows source"); require_device_memory(dst, "gather_rows destination");
    gather_rows_k<<<n, 256, 0, s>>>(static_cast<const uint8_t *>(src), static_cast<uint8_t *>(dst), ids, row_bytes);
}

void map_ids(uint32_t * idx, const uint32_t * ids, int n, cudaStream_t s) {
    map_ids_k<<<(n + 255) / 256, 256, 0, s>>>(idx, ids, n);
}

} // namespace tqllm_cuda

// ---- DFlash2 drafter layer primitives (src/spec/dflash2_drafter.cpp): the drafter's own copies of the norm / rope /
// cache / activation steps, same arithmetic as the 27B's (no RoPE scaling: the drafter GGUF has none), so the module
// depends on no model's kernels or constants ----
namespace {
__device__ float dfl_block_sum(float v, float * sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = (blockDim.x + 31) / 32;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}
__global__ void __launch_bounds__(32) dfl_rms_128_v8_k(const __nv_bfloat16 * x, int xts, int xrs,
                                                       const float * __restrict__ w, __nv_bfloat16 * y,
                                                       int yts, int yrs, int rows, float eps) {
    const int i = int(blockIdx.x) / rows, r = int(blockIdx.x) % rows, lane = int(threadIdx.x);
    const __nv_bfloat16 * xr = x + int64_t(i) * xts + int64_t(r) * xrs;
    __nv_bfloat16 * yr = y + int64_t(i) * yts + int64_t(r) * yrs;
    float v[4];
    float ss = 0.f;
    if (lane < 16) {
        const uint4 ux = reinterpret_cast<const uint4 *>(xr)[lane];
        const __nv_bfloat16 * bx = reinterpret_cast<const __nv_bfloat16 *>(&ux);
        const float4 w0 = __ldg(reinterpret_cast<const float4 *>(w) + lane * 2);
        const float4 w1 = __ldg(reinterpret_cast<const float4 *>(w) + lane * 2 + 1);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float xf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xf[j] = __bfloat162float(bx[j]);
            ss += xf[j] * xf[j];
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, o);
        const float inv = rsqrtf(ss * (1.f / 128.f) + eps);
        uint4 uo{};
        __nv_bfloat16 * bo = reinterpret_cast<__nv_bfloat16 *>(&uo);
#pragma unroll
        for (int j = 0; j < 8; ++j) bo[j] = __float2bfloat16_rn(xf[j] * inv * wf[j]);
        reinterpret_cast<uint4 *>(yr)[lane] = uo;
    }
    (void)v;
}
__global__ void __launch_bounds__(256) dfl_rms_v8_fq4_k(
    const __nv_bfloat16 * __restrict__ x,
    int xts,
    const float * __restrict__ w,
    __nv_bfloat16 * __restrict__ y,
    int yts,
    uint2 * __restrict__ fq4_xt,
    DflFq4ActGrp * __restrict__ fq4_meta,
    int valid_n,
    int len,
    float eps
) {
    __shared__ float sh[8];
    __shared__ __align__(16) uint32_t sm_w[8][64];
    const int i = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    if (i >= valid_n) {
        const int ng = len >> 8;
        for (int grp = warp; grp < ng; grp += 8) {
            dfl_zero_fq4_pad_grp(fq4_xt, i, grp, len);
        }
        return;
    }
    const auto * xv = reinterpret_cast<const uint4 *>(x + int64_t(i) * xts);
    auto * yv = y ? reinterpret_cast<uint4 *>(y + int64_t(i) * yts) : nullptr;
    const auto * wv = reinterpret_cast<const float4 *>(w);
    const int n8 = len >> 3;
    float ss = 0.f;
    for (int j = tid; j < n8; j += 256) {
        const uint4 ux = __ldg(xv + j);
        const __nv_bfloat16 * bx = reinterpret_cast<const __nv_bfloat16 *>(&ux);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = __bfloat162float(bx[k]);
            ss += v * v;
        }
    }
    const float inv = rsqrtf(dfl_block_sum(ss, sh) / float(len) + eps);
    for (int j = tid; j < n8; j += 256) {
        const uint4 ux = __ldg(xv + j);
        const __nv_bfloat16 * bx = reinterpret_cast<const __nv_bfloat16 *>(&ux);
        const float4 w0 = __ldg(wv + j * 2);
        const float4 w1 = __ldg(wv + j * 2 + 1);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        uint4 uo{};
        __nv_bfloat16 * bo = reinterpret_cast<__nv_bfloat16 *>(&uo);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            bo[k] = __float2bfloat16_rn(__bfloat162float(bx[k]) * inv * wf[k]);
        }
        if (yv) {
            yv[j] = uo;
        }
        dfl_warp_quant_fq4_grp256(bo, sm_w[warp], fq4_xt, fq4_meta, i, j >> 5, len);
    }
}

__global__ void __launch_bounds__(256) dfl_rms_v8_k(const __nv_bfloat16 * x, int xts, int xrs,
                                                    const float * __restrict__ w, __nv_bfloat16 * y,
                                                    int yts, int yrs, int len, int rows, float eps) {
    __shared__ float sh[8];
    const int i = int(blockIdx.x) / rows, r = int(blockIdx.x) % rows, tid = int(threadIdx.x);
    const auto * xv = reinterpret_cast<const uint4 *>(x + int64_t(i) * xts + int64_t(r) * xrs);
    auto * yv = reinterpret_cast<uint4 *>(y + int64_t(i) * yts + int64_t(r) * yrs);
    const auto * wv = reinterpret_cast<const float4 *>(w);
    const int n8 = len >> 3;
    float ss = 0.f;
    for (int j = tid; j < n8; j += 256) {
        const uint4 ux = xv[j];
        const __nv_bfloat16 * bx = reinterpret_cast<const __nv_bfloat16 *>(&ux);
#pragma unroll
        for (int k = 0; k < 8; ++k) { const float v = __bfloat162float(bx[k]); ss += v * v; }
    }
    const float inv = rsqrtf(dfl_block_sum(ss, sh) / float(len) + eps);
    for (int j = tid; j < n8; j += 256) {
        const uint4 ux = xv[j];
        const __nv_bfloat16 * bx = reinterpret_cast<const __nv_bfloat16 *>(&ux);
        const float4 w0 = __ldg(wv + j * 2);
        const float4 w1 = __ldg(wv + j * 2 + 1);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        uint4 uo{};
        __nv_bfloat16 * bo = reinterpret_cast<__nv_bfloat16 *>(&uo);
#pragma unroll
        for (int k = 0; k < 8; ++k) bo[k] = __float2bfloat16_rn(__bfloat162float(bx[k]) * inv * wf[k]);
        yv[j] = uo;
    }
}
__global__ void dfl_rms_k(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts, int yrs,
                          int len, int rows, float eps) {
    __shared__ float sh[32];
    const int i = blockIdx.x / rows, r = blockIdx.x % rows;
    const __nv_bfloat16 * xr = x + int64_t(i) * xts + int64_t(r) * xrs;
    __nv_bfloat16 * yr = y + int64_t(i) * yts + int64_t(r) * yrs;
    float ss = 0.f;
    for (int j = threadIdx.x; j < len; j += blockDim.x) { const float v = __bfloat162float(xr[j]); ss += v * v; }
    const float inv = rsqrtf(dfl_block_sum(ss, sh) / len + eps);
    for (int j = threadIdx.x; j < len; j += blockDim.x) yr[j] = __float2bfloat16_rn(__bfloat162float(xr[j]) * inv * w[j]);
}
__global__ void dfl_rope_k(__nv_bfloat16 * x, int ts, int heads, int dim, int rot, const int * dpos0, float theta) {
    const int tkn = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x, half = rot / 2;
    if (i >= heads * half) return;
    const int h = i / half, d = i % half;
    const int p = *dpos0 + tkn;
    const float ang = float(p) * (1.f / powf(theta, float(2 * d) / float(rot)) * (1.f + 0.f));
    const float c = __bfloat162float(__float2bfloat16_rn(cosf(ang) * 1.f));
    const float s = __bfloat162float(__float2bfloat16_rn(sinf(ang) * 1.f));
    __nv_bfloat16 * xh = x + int64_t(tkn) * ts + int64_t(h) * dim;
    const float a = __bfloat162float(xh[d]), b = __bfloat162float(xh[d + half]);
    xh[d] = __float2bfloat16_rn(a * c - b * s);
    xh[d + half] = __float2bfloat16_rn(b * c + a * s);
}
__global__ void dfl_rope_multi_k(__nv_bfloat16 * x, int seq_stride, int ts, int heads, int dim, int rot,
                                 const int * dpos0, const int * doff, const int * dn, float theta) {
    const int a = blockIdx.z, tkn = blockIdx.y;
    if (dn && tkn >= dn[a]) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x, half = rot / 2;
    if (i >= heads * half) return;
    const int h = i / half, d = i % half;
    const int p = dpos0[a] + tkn;
    const float ang = float(p) * (1.f / powf(theta, float(2 * d) / float(rot)) * (1.f + 0.f));
    const float c = __bfloat162float(__float2bfloat16_rn(cosf(ang) * 1.f));
    const float s = __bfloat162float(__float2bfloat16_rn(sinf(ang) * 1.f));
    const int64_t row_off = int64_t(a) * seq_stride + (doff ? int64_t(doff[a]) * ts : 0);
    __nv_bfloat16 * xh = x + row_off + int64_t(tkn) * ts + int64_t(h) * dim;
    const float u = __bfloat162float(xh[d]), b = __bfloat162float(xh[d + half]);
    xh[d] = __float2bfloat16_rn(u * c - b * s);
    xh[d + half] = __float2bfloat16_rn(b * c + u * s);
}
__global__ void dfl_cache_write_v8_k(const __nv_bfloat16 * __restrict__ k0, const __nv_bfloat16 * __restrict__ v0,
                                     int ts, __nv_bfloat16 * __restrict__ kc, __nv_bfloat16 * __restrict__ vc,
                                     const int * __restrict__ dpos0, int width8, int ring) {
    const int pos0 = *dpos0, tkn = int(blockIdx.y), i8 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i8 >= width8) return;
    const int64_t dst8 = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width8 + i8;
    const int64_t src = int64_t(tkn) * ts + i8 * 8;
    reinterpret_cast<uint4 *>(kc)[dst8] = __ldg(reinterpret_cast<const uint4 *>(k0 + src));
    reinterpret_cast<uint4 *>(vc)[dst8] = __ldg(reinterpret_cast<const uint4 *>(v0 + src));
}
__global__ void dfl_cache_write_k(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, __nv_bfloat16 * kc,
                                  __nv_bfloat16 * vc, const int * dpos0, int width, int ring) {
    const int pos0 = *dpos0, tkn = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int64_t dst = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width + i;
    kc[dst] = k0[int64_t(tkn) * ts + i];
    vc[dst] = v0[int64_t(tkn) * ts + i];
}
__global__ void dfl_cache_write_multi_k(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int seq_stride, int ts,
                                        __nv_bfloat16 * const * kc_ptrs, __nv_bfloat16 * const * vc_ptrs,
                                        const int * dpos0, const int * doff, const int * dn, int width, int ring) {
    const int a = blockIdx.z, tkn = blockIdx.y;
    if (dn && tkn >= dn[a]) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int pos0 = dpos0[a];
    const int64_t dst = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width + i;
    const int64_t src = int64_t(a) * seq_stride + (doff ? int64_t(doff[a]) * ts : 0) + int64_t(tkn) * ts + i;
    kc_ptrs[a][dst] = k0[src];
    vc_ptrs[a][dst] = v0[src];
}
__global__ void __launch_bounds__(256) dfl_swiglu_v8_fq4_k(
    const __nv_bfloat16 * __restrict__ gu,
    int F8,
    __nv_bfloat16 * __restrict__ act,
    uint2 * __restrict__ fq4_xt,
    DflFq4ActGrp * __restrict__ fq4_meta,
    int valid_n
) {
    __shared__ __align__(16) uint32_t sm_w[8][64];
    const int tkn = int(blockIdx.y);
    const int f8 = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (f8 >= F8) return;
    const int C = F8 * 8;
    const int grp = f8 >> 5;
    if (tkn >= valid_n) {
        dfl_zero_fq4_pad_grp(fq4_xt, tkn, grp, C);
        return;
    }
    const auto * gv_p = reinterpret_cast<const uint4 *>(gu + int64_t(tkn) * 2 * C);
    const uint4 gv = __ldg(gv_p + f8);
    const uint4 uv = __ldg(gv_p + F8 + f8);
    const __nv_bfloat16 * gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);
    const __nv_bfloat16 * ub = reinterpret_cast<const __nv_bfloat16 *>(&uv);
    uint4 ov{};
    __nv_bfloat16 * ob = reinterpret_cast<__nv_bfloat16 *>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = __bfloat162float(gb[j]), u = __bfloat162float(ub[j]);
        ob[j] = __float2bfloat16_rn((a / (1.f + expf(-a))) * u);
    }
    if (act) {
        reinterpret_cast<uint4 *>(act + int64_t(tkn) * C)[f8] = ov;
    }
    dfl_warp_quant_fq4_grp256(ob, sm_w[threadIdx.x >> 5], fq4_xt, fq4_meta, tkn, grp, C);
}

__global__ void dfl_swiglu_v8_k(const __nv_bfloat16 * __restrict__ gu, int F8, __nv_bfloat16 * __restrict__ act) {
    const int tkn = int(blockIdx.y), f8 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (f8 >= F8) return;
    const auto * gv_p = reinterpret_cast<const uint4 *>(gu + int64_t(tkn) * 2 * (F8 * 8));
    const uint4 gv = __ldg(gv_p + f8);
    const uint4 uv = __ldg(gv_p + F8 + f8);
    const __nv_bfloat16 * gb = reinterpret_cast<const __nv_bfloat16 *>(&gv);
    const __nv_bfloat16 * ub = reinterpret_cast<const __nv_bfloat16 *>(&uv);
    uint4 ov{};
    __nv_bfloat16 * ob = reinterpret_cast<__nv_bfloat16 *>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = __bfloat162float(gb[j]), u = __bfloat162float(ub[j]);
        ob[j] = __float2bfloat16_rn((a / (1.f + expf(-a))) * u);
    }
    reinterpret_cast<uint4 *>(act + int64_t(tkn) * (F8 * 8))[f8] = ov;
}
__global__ void dfl_swiglu_k(const __nv_bfloat16 * gu, int F, __nv_bfloat16 * act) {
    const int tkn = blockIdx.y, f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    const float a = __bfloat162float(gu[int64_t(tkn) * 2 * F + f]), u = __bfloat162float(gu[int64_t(tkn) * 2 * F + F + f]);
    act[int64_t(tkn) * F + f] = __float2bfloat16_rn(a / (1.f + expf(-a)) * u);
}
__global__ void dfl_gather_multi_v8_k(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                                      __nv_bfloat16 * dst, int width) {
    const int a = int(blockIdx.z), tkn = int(blockIdx.y);
    if (tkn >= dn[a]) return;
    const int i8 = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 8;
    if (i8 >= width) return;
    const __nv_bfloat16 * sp = src_ptrs[a] + int64_t(tkn) * width + i8;
    __nv_bfloat16 * dp = dst + (int64_t(doff[a]) + tkn) * width + i8;
    if ((reinterpret_cast<uintptr_t>(sp) & 15) == 0) {
        *reinterpret_cast<uint4 *>(dp) = *reinterpret_cast<const uint4 *>(sp);
    } else {
        for (int k = 0; k < 8; ++k) dp[k] = sp[k];
    }
}
__global__ void dfl_gather_multi_k(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                                   __nv_bfloat16 * dst, int width) {
    const int a = int(blockIdx.z), tkn = int(blockIdx.y);
    if (tkn >= dn[a]) return;
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < width) dst[(int64_t(doff[a]) + tkn) * width + i] = src_ptrs[a][int64_t(tkn) * width + i];
}
}  // namespace

namespace tqllm_cuda {
void dflash_rms(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts, int yrs, int len,
                int rows, int n, float eps, cudaStream_t s, void * fq4_xt, void * fq4_meta) {
    if (rows <= 0 || n <= 0 || len <= 0) return;
    const bool aligned = ((len & 7) == 0) && ((xts & 7) == 0) && ((xrs & 7) == 0) && ((yts & 7) == 0) && ((yrs & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15) == 0) && (!y || ((reinterpret_cast<uintptr_t>(y) & 15) == 0)) &&
                         ((reinterpret_cast<uintptr_t>(w) & 15) == 0);
    if (fq4_xt && fq4_meta && aligned && rows == 1 && n <= 16 && (len & 255) == 0) {
        const unsigned pad_b = (n <= 8) ? 8u : 16u;
        dfl_rms_v8_fq4_k<<<pad_b, 256, 0, s>>>(
            x, xts, w, y, yts, static_cast<uint2 *>(fq4_xt), static_cast<DflFq4ActGrp *>(fq4_meta), n, len, eps);
        return;
    }
    if (aligned && y && len == 128) {
        dfl_rms_128_v8_k<<<unsigned(rows * n), 32, 0, s>>>(x, xts, xrs, w, y, yts, yrs, rows, eps);
        return;
    }
    if (aligned && y) {
        dfl_rms_v8_k<<<unsigned(rows * n), 256, 0, s>>>(x, xts, xrs, w, y, yts, yrs, len, rows, eps);
        return;
    }
    dfl_rms_k<<<rows * n, 256, 0, s>>>(x, xts, xrs, w, y, yts, yrs, len, rows, eps);
}
void dflash_rope(__nv_bfloat16 * x, int ts, int n, int heads, int dim, int rot, const int * dpos0, float theta, cudaStream_t s) {
    dfl_rope_k<<<dim3((heads * rot / 2 + 127) / 128, n), 128, 0, s>>>(x, ts, heads, dim, rot, dpos0, theta);
}
void dflash_rope_multi(__nv_bfloat16 * x, int seq_stride, int ts, int max_n, int heads, int dim, int rot,
                       const int * dpos0, const int * doff, const int * dn, int S, float theta, cudaStream_t s) {
    if (S > 0 && max_n > 0)
        dfl_rope_multi_k<<<dim3(unsigned((heads * rot / 2 + 127) / 128), unsigned(max_n), unsigned(S)), 128, 0, s>>>(
            x, seq_stride, ts, heads, dim, rot, dpos0, doff, dn, theta);
}
void dflash_cache_write(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, __nv_bfloat16 * kc,
                        __nv_bfloat16 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t s, int ring) {
    const int width = kvheads * dim;
    if ((width & 7) == 0 && (ts & 7) == 0 && (reinterpret_cast<uintptr_t>(k0) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(v0) & 15) == 0 && (reinterpret_cast<uintptr_t>(kc) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(vc) & 15) == 0) {
        const int width8 = width >> 3;
        dfl_cache_write_v8_k<<<dim3(unsigned((width8 + 127) / 128), unsigned(n)), 128, 0, s>>>(
            k0, v0, ts, kc, vc, dpos0, width8, ring);
        return;
    }
    dfl_cache_write_k<<<dim3((width + 255) / 256, n), 256, 0, s>>>(k0, v0, ts, kc, vc, dpos0, width, ring);
}
void dflash_cache_write_multi(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int seq_stride, int ts, int max_n,
                              __nv_bfloat16 * const * kc_ptrs, __nv_bfloat16 * const * vc_ptrs,
                              const int * dpos0, const int * doff, const int * dn, int kvheads, int dim,
                              int S, cudaStream_t s, int ring) {
    const int width = kvheads * dim;
    if (S > 0 && max_n > 0)
        dfl_cache_write_multi_k<<<dim3(unsigned((width + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
            k0, v0, seq_stride, ts, kc_ptrs, vc_ptrs, dpos0, doff, dn, width, ring);
}
void dflash_swiglu(const __nv_bfloat16 * gu, int n, int F, __nv_bfloat16 * act, cudaStream_t s,
                   void * fq4_xt, void * fq4_meta) {
    if (n <= 0 || F <= 0) return;
    if (fq4_xt && fq4_meta && n <= 16 && (F & 255) == 0 &&
        (reinterpret_cast<uintptr_t>(gu) & 15) == 0 &&
        (!act || (reinterpret_cast<uintptr_t>(act) & 15) == 0)) {
        const int F8 = F >> 3;
        const unsigned pad_b = (n <= 8) ? 8u : 16u;
        dfl_swiglu_v8_fq4_k<<<dim3(unsigned((F8 + 255) / 256), pad_b), 256, 0, s>>>(
            gu, F8, act, static_cast<uint2 *>(fq4_xt), static_cast<DflFq4ActGrp *>(fq4_meta), n);
        return;
    }
    if ((F & 7) == 0 && (reinterpret_cast<uintptr_t>(gu) & 15) == 0 && act && (reinterpret_cast<uintptr_t>(act) & 15) == 0) {
        const int F8 = F >> 3;
        dfl_swiglu_v8_k<<<dim3(unsigned((F8 + 255) / 256), unsigned(n)), 256, 0, s>>>(gu, F8, act);
        return;
    }
    dfl_swiglu_k<<<dim3((F + 255) / 256, n), 256, 0, s>>>(gu, F, act);
}
void dflash_residual(__nv_bfloat16 * x, const __nv_bfloat16 * y, int n, cudaStream_t s) {
    tqllm_cuda::common::residual_add_bf16(x, y, int64_t(n), s);
}
void dflash_gather_multi(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                         __nv_bfloat16 * dst, int width, int max_n, int S, cudaStream_t s) {
    if (S <= 0 || max_n <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        dfl_gather_multi_v8_k<<<dim3(unsigned(((width >> 3) + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
            src_ptrs, doff, dn, dst, width);
        return;
    }
    dfl_gather_multi_k<<<dim3(unsigned((width + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
        src_ptrs, doff, dn, dst, width);
}

namespace {
__global__ void __launch_bounds__(256) dfl_tp_stage_bf16_k(const uint4 * __restrict__ src_v, uint4 * __restrict__ dst_v, int n_vec, int n_u16) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < n_vec) __stwt(dst_v + idx, __ldg(src_v + idx));
    const int rem = n_vec * 8 + idx;
    if (rem < n_u16) __stwt(reinterpret_cast<uint16_t *>(dst_v) + rem, __ldg(reinterpret_cast<const uint16_t *>(src_v) + rem));
}

__global__ void __launch_bounds__(256) dfl_tp_load_bf16_k(const uint4 * __restrict__ src_v, uint4 * __restrict__ dst_v, int n_vec, int n_u16) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < n_vec) dst_v[idx] = __ldcv(src_v + idx);
    const int rem = n_vec * 8 + idx;
    if (rem < n_u16) reinterpret_cast<uint16_t *>(dst_v)[rem] = __ldcv(reinterpret_cast<const uint16_t *>(src_v) + rem);
}

__global__ void __launch_bounds__(256) dfl_tp_sum_bf16_k(const uint4 * __restrict__ a0_v, const uint4 * __restrict__ a1_v,
                                                         uint4 * __restrict__ dst_v, int n_vec, int n_u16, bool sys0, bool sys1) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < n_vec) {
        const uint4 u0 = sys0 ? __ldcv(a0_v + idx) : __ldg(a0_v + idx);
        const uint4 u1 = sys1 ? __ldcv(a1_v + idx) : __ldg(a1_v + idx);
        const __nv_bfloat16 * b0 = reinterpret_cast<const __nv_bfloat16 *>(&u0);
        const __nv_bfloat16 * b1 = reinterpret_cast<const __nv_bfloat16 *>(&u1);
        uint4 out{};
        __nv_bfloat16 * bo = reinterpret_cast<__nv_bfloat16 *>(&out);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bo[j] = __float2bfloat16_rn(__bfloat162float(b0[j]) + __bfloat162float(b1[j]));
        }
        dst_v[idx] = out;
    }
    const int rem = n_vec * 8 + idx;
    if (rem < n_u16) {
        const uint16_t x0 = sys0 ? __ldcv(reinterpret_cast<const uint16_t *>(a0_v) + rem) : __ldg(reinterpret_cast<const uint16_t *>(a0_v) + rem);
        const uint16_t x1 = sys1 ? __ldcv(reinterpret_cast<const uint16_t *>(a1_v) + rem) : __ldg(reinterpret_cast<const uint16_t *>(a1_v) + rem);
        const float f0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16 *>(&x0));
        const float f1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16 *>(&x1));
        reinterpret_cast<__nv_bfloat16 *>(dst_v)[rem] = __float2bfloat16_rn(f0 + f1);
    }
}
}  // namespace

void dflash_tp_stage_bf16(const __nv_bfloat16 * src, __nv_bfloat16 * dst_sysmem, int n_bf16, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    const int n_vec = n_bf16 >> 3;
    const int blocks = (std::max(n_vec, n_bf16 - n_vec * 8) + 255) / 256;
    dfl_tp_stage_bf16_k<<<unsigned(std::max(1, blocks)), 256, 0, s>>>(
        reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst_sysmem), n_vec, n_bf16);
}

void dflash_tp_load_bf16(const __nv_bfloat16 * src_sysmem, __nv_bfloat16 * dst_local, int n_bf16, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    const int n_vec = n_bf16 >> 3;
    const int blocks = (std::max(n_vec, n_bf16 - n_vec * 8) + 255) / 256;
    dfl_tp_load_bf16_k<<<unsigned(std::max(1, blocks)), 256, 0, s>>>(
        reinterpret_cast<const uint4 *>(src_sysmem), reinterpret_cast<uint4 *>(dst_local), n_vec, n_bf16);
}

void dflash_tp_sum_bf16(const __nv_bfloat16 * a0, const __nv_bfloat16 * a1, __nv_bfloat16 * dst,
                        int n_bf16, bool sys0, bool sys1, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    const int n_vec = n_bf16 >> 3;
    const int blocks = (std::max(n_vec, n_bf16 - n_vec * 8) + 255) / 256;
    dfl_tp_sum_bf16_k<<<unsigned(std::max(1, blocks)), 256, 0, s>>>(
        reinterpret_cast<const uint4 *>(a0), reinterpret_cast<const uint4 *>(a1),
        reinterpret_cast<uint4 *>(dst), n_vec, n_bf16, sys0, sys1);
}

namespace {
__device__ __forceinline__ void dfl_pack_bfp10_8(const __nv_bfloat16 * b, uint2 & lo8, uint32_t & hi16, uint32_t & code8) {
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        f[j] = __bfloat162float(b[j]);
        amax = fmaxf(amax, fabsf(f[j]));
    }
    if (!(amax > 0.0f)) {
        lo8 = make_uint2(0u, 0u);
        hi16 = 0u;
        code8 = 0u;
        return;
    }
    const uint32_t u_raw = __float_as_uint(amax * (1.0f / 511.0f));
    if (u_raw >= 0x7F800000u) {
        lo8 = make_uint2(0u, 0u);
        hi16 = 0u;
        code8 = 0u;
        return;
    }
    const uint32_t u_ceil = (u_raw + 0x001FFFFFu) & 0xFFE00000u;
    const int exp_sc = int((u_ceil >> 23) & 0xFFu);
    if (exp_sc < 85) {
        lo8 = make_uint2(0u, 0u);
        hi16 = 0u;
        code8 = 0u;
        return;
    }
    const uint32_t e6 = (exp_sc > 147) ? 63u : uint32_t(exp_sc - 84);
    const uint32_t m2 = (exp_sc > 147) ? 3u : ((u_ceil >> 21) & 3u);
    code8 = (e6 << 2) | m2;
    const float sc = __uint_as_float(((e6 + 84u) << 23) | (m2 << 21));
    const float inv = 1.0f / sc;
    uint32_t w0 = 0u, w1 = 0u, h16 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qi = __float2int_rn(f[j] * inv);
        qi = qi < -511 ? -511 : (qi > 511 ? 511 : qi);
        const uint32_t u = uint32_t(qi + 512) & 0x3FFu;
        w0 |= (u & 0xFFu) << (8 * j);
        h16 |= (u >> 8) << (2 * j);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qi = __float2int_rn(f[4 + j] * inv);
        qi = qi < -511 ? -511 : (qi > 511 ? 511 : qi);
        const uint32_t u = uint32_t(qi + 512) & 0x3FFu;
        w1 |= (u & 0xFFu) << (8 * j);
        h16 |= (u >> 8) << (8 + 2 * j);
    }
    lo8 = make_uint2(w0, w1);
    hi16 = h16;
}

__device__ __forceinline__ void dfl_unpack_bfp10_v8(const uint8_t * peer_bytes, size_t g_tot, int v, float out[8]) {
    const auto * lo_u2 = reinterpret_cast<const uint2 *>(peer_bytes);
    const auto * hi_u32 = reinterpret_cast<const uint32_t *>(peer_bytes + g_tot * 16u);
    const auto * exp_u32 = reinterpret_cast<const uint32_t *>(peer_bytes + g_tot * 20u);
    const uint32_t code8 = (__ldcv(exp_u32 + (v >> 2)) >> ((v & 3) * 8)) & 0xFFu;
    if (code8 == 0u) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = 0.0f;
        }
        return;
    }
    const uint2 lo8 = __ldcv(lo_u2 + v);
    const uint32_t hi16 = (__ldcv(hi_u32 + (v >> 1)) >> ((v & 1) * 16)) & 0xFFFFu;
    const float sc = __uint_as_float((((code8 >> 2) + 84u) << 23) | ((code8 & 3u) << 21));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u0 = ((lo8.x >> (8 * j)) & 0xFFu) | (((hi16 >> (2 * j)) & 3u) << 8);
        out[j] = float(int(u0) - 512) * sc;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u1 = ((lo8.y >> (8 * j)) & 0xFFu) | (((hi16 >> (8 + 2 * j)) & 3u) << 8);
        out[4 + j] = float(int(u1) - 512) * sc;
    }
}

__global__ void __launch_bounds__(128) dfl_tp_stage_bfp10_k(const uint4 * __restrict__ src_v, uint8_t * __restrict__ dst_bytes, size_t g_tot) {
    const size_t g = size_t(blockIdx.x) * 128u + size_t(threadIdx.x);
    const int lane = int(threadIdx.x) & 31;
    const size_t warp_g0 = size_t(blockIdx.x) * 128u + (size_t(threadIdx.x) & ~size_t(31u));
    auto * lo_u4 = reinterpret_cast<uint4 *>(dst_bytes);
    auto * hi_u32 = reinterpret_cast<uint32_t *>(dst_bytes + g_tot * 16u);
    auto * exp_u32 = reinterpret_cast<uint32_t *>(dst_bytes + g_tot * 20u);
    uint32_t e16 = 0u;
    if (g < g_tot) {
        const uint4 u0 = __ldg(src_v + 2u * g);
        const uint4 u1 = __ldg(src_v + 2u * g + 1u);
        uint2 lo0, lo1;
        uint32_t hi0, hi1, c0, c1;
        dfl_pack_bfp10_8(reinterpret_cast<const __nv_bfloat16 *>(&u0), lo0, hi0, c0);
        dfl_pack_bfp10_8(reinterpret_cast<const __nv_bfloat16 *>(&u1), lo1, hi1, c1);
        __stwt(lo_u4 + g, make_uint4(lo0.x, lo0.y, lo1.x, lo1.y));
        __stwt(hi_u32 + g, hi0 | (hi1 << 16));
        e16 = c0 | (c1 << 8);
    }
    const uint32_t e_lo = __shfl_sync(0xffffffffu, e16, (lane << 1) & 31);
    const uint32_t e_hi = __shfl_sync(0xffffffffu, e16, ((lane << 1) + 1) & 31);
    const size_t pair_g = warp_g0 + size_t(lane << 1);
    if (lane < 16 && pair_g < g_tot) {
        __stwt(exp_u32 + (pair_g >> 1), e_lo | (e_hi << 16));
    }
}

__global__ void __launch_bounds__(256) dfl_tp_sum_bfp10_k(const uint4 * __restrict__ local_v, const uint8_t * __restrict__ peer_bytes,
                                                          uint4 * __restrict__ dst_v, size_t g_tot, int n_vec) {
    const int v = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (v < n_vec) {
        const uint4 ul = __ldg(local_v + v);
        const __nv_bfloat16 * bl = reinterpret_cast<const __nv_bfloat16 *>(&ul);
        float pf8[8];
        dfl_unpack_bfp10_v8(peer_bytes, g_tot, v, pf8);
        uint4 out{};
        __nv_bfloat16 * bo = reinterpret_cast<__nv_bfloat16 *>(&out);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bo[j] = __float2bfloat16_rn(__bfloat162float(bl[j]) + pf8[j]);
        }
        dst_v[v] = out;
    }
}
}  // namespace

void dflash_tp_stage_bfp10(const __nv_bfloat16 * src, __nv_bfloat16 * dst_sysmem, int n_bf16, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    if ((n_bf16 & 31) != 0) {
        dflash_tp_stage_bf16(src, dst_sysmem, n_bf16, s);
        return;
    }
    const size_t g_tot = size_t(n_bf16) >> 4;
    dfl_tp_stage_bfp10_k<<<unsigned((g_tot + 127u) / 128u), 128, 0, s>>>(
        reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint8_t *>(dst_sysmem), g_tot);
}

void dflash_tp_sum_bfp10(const __nv_bfloat16 * a0, const __nv_bfloat16 * a1, __nv_bfloat16 * dst,
                         int n_bf16, bool sys0, bool sys1, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    if ((n_bf16 & 31) != 0 || (sys0 == sys1)) {
        dflash_tp_sum_bf16(a0, a1, dst, n_bf16, sys0, sys1, s);
        return;
    }
    const uint4 * local_v = reinterpret_cast<const uint4 *>(sys0 ? a1 : a0);
    const uint8_t * peer_bytes = reinterpret_cast<const uint8_t *>(sys0 ? a0 : a1);
    const size_t g_tot = size_t(n_bf16) >> 4;
    const int n_vec = n_bf16 >> 3;
    dfl_tp_sum_bfp10_k<<<unsigned((n_vec + 255) / 256), 256, 0, s>>>(
        local_v, peer_bytes, reinterpret_cast<uint4 *>(dst), g_tot, n_vec);
}
}  // namespace tqllm_cuda
