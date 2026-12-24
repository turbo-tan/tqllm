#include "ds41_kernels.cuh"
#include "ds41_fp4_kv.cuh"
#include "common_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm_cuda {
namespace {

constexpr int kMaxHc = 16;

__device__ __forceinline__ double warp_sum_f64(double v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double block_sum_f64(double v, double * red) {
    v = warp_sum_f64(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    double t = lane < nw ? red[lane] : 0.0;
    return warp_sum_f64(t);
}

__device__ __forceinline__ float round_e4m3fn_dev(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au >= 0x7F800000u) return x;  // NaN / Inf
    const uint32_t sign = u & 0x80000000u;
    if (au >= 0x43E00000u) return __uint_as_float(sign | 0x43E00000u);  // clamp to +-448.0f
    if (au >= 0x3C800000u) {
        // Normal E4M3 range [2^-6, 448): round mantissa to 3 bits (ties-to-even); carry increments exponent cleanly.
        uint32_t rounded = (au + 0x0007FFFFu + ((au >> 20) & 1u)) & 0xFFF00000u;
        if (rounded > 0x43E00000u) rounded = 0x43E00000u;
        return __uint_as_float(sign | rounded);
    }
    const float best = rintf(__uint_as_float(au) * 512.0f) * 0.001953125f;
    return __uint_as_float(sign | __float_as_uint(best));
}

// Exact E8M0 power-of-2 ceiling scale s = 2^ceil(log2(q)) and exact reciprocal inv_s = 1/s
// for finite positive normal floats q in [2^-126, 2^126) (covers every finite amax in FP8/FP4 quantization).
__device__ __forceinline__ void ceil_pow2_scale_inv(float q, float & s, float & inv_s) {
    const uint32_t qu = __float_as_uint(q);
    if (qu >= 0x00800000u && qu < 0x7E800000u) {
        const uint32_t su = (qu + 0x007FFFFFu) & 0x7F800000u;
        s = __uint_as_float(su);
        inv_s = __uint_as_float(0x7F000000u - su);
    } else {
        s = exp2f(ceilf(log2f(q)));
        inv_s = 1.0f / s;
    }
}

// Branchless nearest-even E2M1 magnitude index for a = |x| on {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
__device__ __forceinline__ int e2m1_idx_dev(float a) {
    return int(a > 0.25f) + int(a >= 0.75f) + int(a > 1.25f) + int(a >= 1.75f) +
           int(a > 2.50f) + int(a >= 3.50f) + int(a > 5.00f);
}

__device__ __forceinline__ float round_e2m1_dev(float x) {
    static constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return copysignf(kGrid[e2m1_idx_dev(fabsf(x))], x);
}

__device__ __forceinline__ uint8_t encode_e2m1_dev(float x) {
    const uint32_t best = uint32_t(e2m1_idx_dev(fabsf(x)));
    const uint32_t sign = (__float_as_uint(x) >> 31) & 1u;
    return uint8_t((sign << 3) | best);
}

__device__ __forceinline__ uint8_t encode_e4m3_pos_dev(float s) {
    if (!isfinite(s)) return 127u;
    if (s < ldexpf(1.0f, -6)) return uint8_t(rintf(ldexpf(s, 9)));
    const uint32_t u = __float_as_uint(s);
    const uint32_t e = ((u >> 23) & 0xffu) - 120u;
    const uint32_t m = (u >> 20) & 7u;
    return uint8_t((e << 3) | m);
}

__global__ void k_init_pre(float * pre, int hc, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * hc) return;
    pre[idx] = (idx % hc) == 0 ? 1.0f : 0.0f;
}

__global__ void k_broadcast_embed(const float * __restrict__ src, float * __restrict__ dst, int hc, int H, int T) {
    const size_t total = size_t(T) * size_t(hc) * size_t(H);
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t d = i % size_t(H);
    const size_t t = i / (size_t(hc) * size_t(H));
    dst[i] = src[t * size_t(H) + d];
}

__global__ void k_hc_pre(const float * h, const float * pre, float * out, int hc, int H, int T) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(T) * H) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx % size_t(H));
    const float * pt = pre + size_t(t) * hc;
    const float * ht = h + size_t(t) * hc * H + d;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) acc += pt[s] * ht[size_t(s) * H];
    out[idx] = acc;
}

template <int HC>
__global__ void k_hc_pre_f4(const float4 * h, const float * __restrict__ pre, float4 * out, int hc_in, int H4) {
    const int d4 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (d4 >= H4) return;
    const int t = int(blockIdx.y);
    const int hc = HC > 0 ? HC : hc_in;
    const float * pt = pre + size_t(t) * size_t(hc);
    const float4 * ht = h + size_t(t) * size_t(hc) * size_t(H4) + size_t(d4);
    float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
    if constexpr (HC > 0) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float ps = pt[s];
            const float4 v = ht[size_t(s) * size_t(H4)];
            ax += ps * v.x;
            ay += ps * v.y;
            az += ps * v.z;
            aw += ps * v.w;
        }
    } else {
        for (int s = 0; s < hc; ++s) {
            const float ps = pt[s];
            const float4 v = ht[size_t(s) * size_t(H4)];
            ax += ps * v.x;
            ay += ps * v.y;
            az += ps * v.z;
            aw += ps * v.w;
        }
    }
    out[size_t(t) * size_t(H4) + size_t(d4)] = make_float4(ax, ay, az, aw);
}

constexpr unsigned kHc4Mask = 0xffffu;

// Gather in the scalar loop's order, including its initial zero or epsilon.
__device__ __forceinline__ float hc_sum4(float v, int first, int stride, float sum) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) sum += __shfl_sync(kHc4Mask, v, first + j * stride);
    return sum;
}

template <bool HC4>
__global__ void k_hc_mixes(const float * h, const float * raw_mix, const float * scale, const float * base,
                           float * pre_out, float * post_out, float * comb_out,
                           int hc_in, int H, int iters, float rms_eps, float hc_eps) {
    __shared__ double red[32];
    const int hc = HC4 ? 4 : hc_in;
    const int t = blockIdx.x;
    const size_t hc_dim = size_t(hc) * H;
    const float * ht = h + size_t(t) * hc_dim;
    float ss_f = 0.0f;
    if ((hc_dim & 3u) == 0u && (reinterpret_cast<uintptr_t>(ht) & 15u) == 0u) {
        const float4 * ht4 = reinterpret_cast<const float4 *>(ht);
        const size_t n4 = hc_dim >> 2;
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = ht4[i];
            ss_f = __fmaf_rn(v.x, v.x, ss_f);
            ss_f = __fmaf_rn(v.y, v.y, ss_f);
            ss_f = __fmaf_rn(v.z, v.z, ss_f);
            ss_f = __fmaf_rn(v.w, v.w, ss_f);
        }
    } else {
        for (size_t i = threadIdx.x; i < hc_dim; i += blockDim.x) {
            const float v = ht[i];
            ss_f = __fmaf_rn(v, v, ss_f);
        }
    }
    double ss = block_sum_f64(double(ss_f), red);
    constexpr int workers = HC4 ? 16 : 1;
    const int k = threadIdx.x;
    if (k >= workers) return;
    if constexpr (HC4) ss = __shfl_sync(kHc4Mask, ss, 0);

    const float inv = float(1.0 / sqrt(ss / double(hc_dim) + double(rms_eps)));
    const int mix_dim = (2 + hc) * hc;
    const float * mt = raw_mix + size_t(t) * mix_dim;
    float * pre = pre_out + size_t(t) * hc;
    float * post = post_out + size_t(t) * hc;
    float * comb = comb_out + size_t(t) * hc * hc;

    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
    for (int i = k; i < hc; i += workers) {
        pre[i] = common::sigm(mt[i] * inv * s0 + base[i]) + hc_eps;
        post[i] = 2.0f * common::sigm(mt[hc + i] * inv * s1 + base[hc + i]);
    }

    if constexpr (HC4) {
        // One matrix entry per lane, row-major. The initial softmax adds epsilon after division.
        const int col = k % 4, row = k - col;
        float v = mt[8 + k] * inv * s2 + base[8 + k];
        float m = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float u = __shfl_sync(kHc4Mask, v, row + j);
            if (u > m) m = u;
        }
        v = expf(v - m);
        v = v / hc_sum4(v, row, 1, 0.0f) + hc_eps;
        v /= hc_sum4(v, col, 4, hc_eps);
        #pragma unroll 1
        for (int it = 1; it < iters; ++it) {
            v /= hc_sum4(v, row, 1, hc_eps);
            v /= hc_sum4(v, col, 4, hc_eps);
        }
        comb[k] = v;
    } else {
        float cmat[kMaxHc * kMaxHc];
        for (int r = 0; r < hc; ++r) {
            float m = -INFINITY;
            for (int c = 0; c < hc; ++c) {
                const float v = mt[2 * hc + r * hc + c] * inv * s2 + base[2 * hc + r * hc + c];
                cmat[r * hc + c] = v;
                if (v > m) m = v;
            }
            float sum = 0.0f;
            for (int c = 0; c < hc; ++c) {
                cmat[r * hc + c] = expf(cmat[r * hc + c] - m);
                sum += cmat[r * hc + c];
            }
            for (int c = 0; c < hc; ++c) cmat[r * hc + c] = cmat[r * hc + c] / sum + hc_eps;
        }

        auto col_norm = [&]() {
            for (int c = 0; c < hc; ++c) {
                float sum = hc_eps;
                for (int r = 0; r < hc; ++r) sum += cmat[r * hc + c];
                for (int r = 0; r < hc; ++r) cmat[r * hc + c] /= sum;
            }
        };
        auto row_norm = [&]() {
            for (int r = 0; r < hc; ++r) {
                float sum = hc_eps;
                for (int c = 0; c < hc; ++c) sum += cmat[r * hc + c];
                for (int c = 0; c < hc; ++c) cmat[r * hc + c] /= sum;
            }
        };
        col_norm();
        for (int it = 1; it < iters; ++it) {
            row_norm();
            col_norm();
        }
        for (int i = 0; i < hc * hc; ++i) comb[i] = cmat[i];
    }
}

template <int HC>
__global__ void k_hc_post_fixed(const float * y, const float * res, const float * post, const float * comb,
                                float * out, int H, int T) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(T) * size_t(H);
    if (idx >= total) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    const float yd = y[idx];
    const float * pt = post + size_t(t) * HC;
    const float * ct = comb + size_t(t) * HC * HC;
    const float * rt = res + size_t(t) * HC * size_t(H) + d;
    float rv[HC];
#pragma unroll
    for (int r = 0; r < HC; ++r) rv[r] = rt[size_t(r) * size_t(H)];
    float * ot = out + size_t(t) * HC * size_t(H) + d;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float acc = pt[c] * yd;
#pragma unroll
        for (int r = 0; r < HC; ++r) acc += ct[r * HC + c] * rv[r];
        ot[size_t(c) * size_t(H)] = acc;
    }
}

template <int HC>
__global__ void k_hc_post_fixed_f4(const float4 * y, const float4 * res, const float * __restrict__ post,
                                   const float * __restrict__ comb, float4 * out, int H4) {
    const int d4 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (d4 >= H4) return;
    const int t = int(blockIdx.y);
    const float4 yd = y[size_t(t) * size_t(H4) + size_t(d4)];
    const float * pt = post + size_t(t) * HC;
    const float * ct = comb + size_t(t) * HC * HC;
    const float4 * rt = res + size_t(t) * HC * size_t(H4) + size_t(d4);
    float4 rv[HC];
#pragma unroll
    for (int r = 0; r < HC; ++r) rv[r] = rt[size_t(r) * size_t(H4)];
    float4 * ot = out + size_t(t) * HC * size_t(H4) + size_t(d4);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float pc = pt[c];
        float ax = pc * yd.x, ay = pc * yd.y, az = pc * yd.z, aw = pc * yd.w;
#pragma unroll
        for (int r = 0; r < HC; ++r) {
            const float cr = ct[r * HC + c];
            ax += cr * rv[r].x;
            ay += cr * rv[r].y;
            az += cr * rv[r].z;
            aw += cr * rv[r].w;
        }
        ot[size_t(c) * size_t(H4)] = make_float4(ax, ay, az, aw);
    }
}

__global__ void k_hc_post_gen(const float * y, const float * res, const float * post, const float * comb,
                              float * out, int hc, int H, int T) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(T) * size_t(H);
    if (idx >= total) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    const float yd = y[idx];
    const float * pt = post + size_t(t) * size_t(hc);
    const float * ct = comb + size_t(t) * size_t(hc) * size_t(hc);
    const float * rt = res + size_t(t) * size_t(hc) * size_t(H) + d;
    float rv[kMaxHc];
    for (int r = 0; r < hc; ++r) rv[r] = rt[size_t(r) * size_t(H)];
    float * ot = out + size_t(t) * size_t(hc) * size_t(H) + d;
    for (int c = 0; c < hc; ++c) {
        float acc = pt[c] * yd;
        for (int r = 0; r < hc; ++r) acc += ct[r * hc + c] * rv[r];
        ot[size_t(c) * size_t(H)] = acc;
    }
}

template <int HC>
__global__ void k_hc_post_from_bf16_fixed_f4(const float4 * y, const uint2 * res_bf16,
                                             const float * __restrict__ post,
                                             const float * __restrict__ comb, float4 * out, int H4) {
    const int d4 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (d4 >= H4) return;
    const int t = int(blockIdx.y);
    const float4 yd = y[size_t(t) * size_t(H4) + size_t(d4)];
    const float * pt = post + size_t(t) * HC;
    const float * ct = comb + size_t(t) * HC * HC;
    const uint2 * rt = res_bf16 + size_t(t) * HC * size_t(H4) + size_t(d4);
    float4 rv[HC];
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        const uint2 packed = rt[size_t(r) * size_t(H4)];
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162 *>(&packed.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162 *>(&packed.y);
        const float2 f0 = __bfloat1622float2(lo);
        const float2 f1 = __bfloat1622float2(hi);
        rv[r] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    float4 * ot = out + size_t(t) * HC * size_t(H4) + size_t(d4);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float pc = pt[c];
        float ax = pc * yd.x, ay = pc * yd.y, az = pc * yd.z, aw = pc * yd.w;
#pragma unroll
        for (int r = 0; r < HC; ++r) {
            const float cr = ct[r * HC + c];
            ax += cr * rv[r].x;
            ay += cr * rv[r].y;
            az += cr * rv[r].z;
            aw += cr * rv[r].w;
        }
        ot[size_t(c) * size_t(H4)] = make_float4(ax, ay, az, aw);
    }
}

__global__ void k_hc_post_from_bf16_gen(const float * y, const __nv_bfloat16 * res_bf16,
                                        const float * post, const float * comb,
                                        float * out, int hc, int H, int T) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(T) * size_t(H);
    if (idx >= total) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    const float yd = y[idx];
    const float * pt = post + size_t(t) * size_t(hc);
    const float * ct = comb + size_t(t) * size_t(hc) * size_t(hc);
    const __nv_bfloat16 * rt = res_bf16 + size_t(t) * size_t(hc) * size_t(H) + d;
    float rv[kMaxHc];
    for (int r = 0; r < hc; ++r) rv[r] = __bfloat162float(rt[size_t(r) * size_t(H)]);
    float * ot = out + size_t(t) * size_t(hc) * size_t(H) + d;
    for (int c = 0; c < hc; ++c) {
        float acc = pt[c] * yd;
        for (int r = 0; r < hc; ++r) acc += ct[r * hc + c] * rv[r];
        ot[size_t(c) * size_t(H)] = acc;
    }
}

__global__ void k_rope_tail(float * v, int rows_per_tok, int stride_d, int rd, const float * freqs,
                            int pos0, int pos_step, float sgn, int T, const int * d_pos, int div_ratio) {
    const int half = rd / 2;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(T) * rows_per_tok * half;
    if (idx >= total) return;
    const int i = int(idx % size_t(half));
    const size_t tr = idx / size_t(half);
    const int t = int(tr / size_t(rows_per_tok));
    const int p0 = d_pos ? (div_ratio > 1 ? ((*d_pos) / div_ratio) * div_ratio : *d_pos) : pos0;
    const float ang = float(p0 + t * pos_step) * freqs[i];
    float sv = 0.0f, cv = 0.0f;
    sincosf(ang, &sv, &cv);
    sv *= sgn;
    float * tail = v + tr * size_t(stride_d) + (stride_d - rd);
    const float x0 = tail[2 * i], x1 = tail[2 * i + 1];
    tail[2 * i] = x0 * cv - x1 * sv;
    tail[2 * i + 1] = x0 * sv + x1 * cv;
}

__global__ void k_fp8_round(float * data, size_t total_blocks) {
    const size_t b = size_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    float * p = data + b * 32;
    const float x = p[lane];
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    amax = fmaxf(amax, 1e-4f);
    float s = 0.0f, inv_s = 0.0f;
    ceil_pow2_scale_inv(amax / 448.0f, s, inv_s);
    p[lane] = round_e4m3fn_dev(fminf(fmaxf(x * inv_s, -448.0f), 448.0f)) * s;
}

__global__ void k_fp8_round_to_half(const float * __restrict__ in, __half * __restrict__ out, size_t total_blocks) {
    const size_t b = size_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const size_t idx = b * 32 + size_t(lane);
    const float x = in[idx];
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    amax = fmaxf(amax, 1e-4f);
    float s = 0.0f, inv_s = 0.0f;
    ceil_pow2_scale_inv(amax / 448.0f, s, inv_s);
    out[idx] = __float2half_rn(round_e4m3fn_dev(fminf(fmaxf(x * inv_s, -448.0f), 448.0f)) * s);
}

__global__ void k_fp4_round(float * data, size_t total_blocks, int blk, bool e4m3_scale) {
    const int blocks_per_warp = 32 / blk;
    const size_t warp_id = size_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int sub = lane / blk;
    const int off = lane % blk;
    const size_t b = warp_id * size_t(blocks_per_warp) + size_t(sub);
    const unsigned active = __ballot_sync(0xffffffffu, b < total_blocks);
    if (b >= total_blocks) return;
    float * p = data + b * size_t(blk);
    const float x = p[off];
    float amax = fabsf(x);
    for (int o = blk >> 1; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(active, amax, o, blk));
    float s = 0.0f, scaled = 0.0f;
    if (e4m3_scale) {
        s = round_e4m3fn_dev(fmaxf(amax, ldexpf(6.0f, -9)) / 6.0f);
        scaled = x / s;
    } else {
        float inv_s = 0.0f;
        ceil_pow2_scale_inv(fmaxf(amax, ldexpf(6.0f, -126)) / 6.0f, s, inv_s);
        scaled = x * inv_s;
    }
    p[off] = round_e2m1_dev(fminf(fmaxf(scaled, -6.0f), 6.0f)) * s;
}

template <int BLK, bool E4M3>
__global__ void k_fp4_pack_rows(const float * __restrict__ src, uint8_t * __restrict__ dst,
                                int dim, int dst_row0, int n_rows, const int * d_pos, int ratio) {
    constexpr int blocks_per_warp = 32 / BLK;
    const size_t blocks_per_row = size_t(dim / BLK);
    const size_t total_blocks = size_t(n_rows) * blocks_per_row;
    const size_t warp_id = size_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int sub = lane / BLK;
    const int off = lane % BLK;
    const size_t b = warp_id * size_t(blocks_per_warp) + size_t(sub);
    const unsigned active = __ballot_sync(0xffffffffu, b < total_blocks);
    if (b >= total_blocks) return;

    const size_t row = b / blocks_per_row;
    const size_t blk_in_row = b % blocks_per_row;
    const float x = src[row * size_t(dim) + blk_in_row * size_t(BLK) + size_t(off)];
    float amax = fabsf(x);
    #pragma unroll
    for (int o = BLK >> 1; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(active, amax, o, BLK));

    float s = 0.0f, scaled = 0.0f;
    if constexpr (E4M3) {
        s = round_e4m3fn_dev(fmaxf(amax, ldexpf(6.0f, -9)) / 6.0f);
        scaled = x / s;
    } else {
        float inv_s = 0.0f;
        ceil_pow2_scale_inv(fmaxf(amax, ldexpf(6.0f, -126)) / 6.0f, s, inv_s);
        scaled = x * inv_s;
    }
    const uint8_t scale_byte = E4M3 ? encode_e4m3_pos_dev(s) : uint8_t(__float_as_uint(s) >> 23);
    const uint32_t code = encode_e2m1_dev(fminf(fmaxf(scaled, -6.0f), 6.0f));
    const uint32_t hi_code = __shfl_down_sync(active, code, 1, BLK);

    const size_t row_bytes = ds41_fp4_row_bytes(dim, BLK);
    const int row0 = d_pos ? (*d_pos / ratio) : dst_row0;
    uint8_t * dst_row = dst + size_t(row0 + row) * row_bytes;
    if ((off & 1) == 0) {
        dst_row[blk_in_row * size_t(BLK / 2) + size_t(off >> 1)] = uint8_t(code | (hi_code << 4));
    }
    if (off == 0) {
        uint8_t * scales = dst_row + size_t(dim >> 1);
        scales[blk_in_row] = scale_byte;
        if (blk_in_row + 1 == blocks_per_row) {
            const size_t pad_end = ds41_fp4_scales_padded(dim, BLK);
            for (size_t p = blocks_per_row; p < pad_end; ++p) scales[p] = 0;
        }
    }
}

__global__ void k_compress_pairs(const float * kvc, const float * sc, const float * pend_kvc, const float * pend_sc,
                                 int has_pend, float * out, int D, int n_pairs) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(n_pairs) * D) return;
    const int p = int(idx / size_t(D));
    const int d = int(idx % size_t(D));
    const int i0 = 2 * p;
    const int i1 = 2 * p + 1;
    const float k0 = (has_pend && i0 == 0) ? pend_kvc[d] : kvc[size_t(i0 - has_pend) * D + d];
    const float s0 = (has_pend && i0 == 0) ? pend_sc[d] : sc[size_t(i0 - has_pend) * D + d];
    const float k1 = kvc[size_t(i1 - has_pend) * D + d];
    const float s1 = sc[size_t(i1 - has_pend) * D + d];
    const float m = fmaxf(s0, s1);
    const float e0 = expf(s0 - m), e1 = expf(s1 - m);
    out[idx] = (e0 * k0 + e1 * k1) / (e0 + e1);
}

__global__ void k_engram_apply(float * h, const float * kv, const float * egate,
                               int hc, int H, float rms_eps, float inv_sqrt_h,
                               const uint8_t * skip_tok) {
    __shared__ double red[32];
    const int ts = blockIdx.x;
    const int t = ts / hc;
    if (skip_tok && skip_tok[t]) return;
    const int s = ts % hc;
    float * hs = h + size_t(ts) * H;
    const float * kvt = kv + size_t(t) * (hc + 1) * H;
    const float * ks = kvt + size_t(s) * H;
    const float * val = kvt + size_t(hc) * H;
    const float * wg = egate + size_t(s) * H;

    double sh = 0.0, sk = 0.0, dot = 0.0;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const double hd = double(hs[d]);
        const double kd = double(ks[d]);
        sh += hd * hd;
        sk += kd * kd;
        dot += hd * double(wg[d]) * kd;
    }
    sh = block_sum_f64(sh, red);
    sk = block_sum_f64(sk, red);
    dot = block_sum_f64(dot, red);

    const double rstd = (1.0 / sqrt(sh / double(H) + double(rms_eps))) *
                        (1.0 / sqrt(sk / double(H) + double(rms_eps)));
    const float dval = float(dot * rstd * double(inv_sqrt_h));
    const float gate = common::sigm(copysignf(sqrtf(fmaxf(fabsf(dval), 1e-6f)), dval));

    for (int d = threadIdx.x; d < H; d += blockDim.x) hs[d] += gate * val[d];
}

__device__ __forceinline__ float swiglu_clamp_val(float g, float u, float limit) {
    if (limit > 1e-6f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

__global__ void k_swiglu_clamp_f32_to_f32(const float * g, const float * u, float * out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = swiglu_clamp_val(g[i], u[i], limit);
}

__global__ void k_swiglu_clamp_f32_to_half(const float * g, const float * u, __half * out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(swiglu_clamp_val(g[i], u[i], limit));
}

__global__ void __launch_bounds__(256) k_swiglu_clamp_i32_to_half(
        const int32_t * __restrict__ g, const int32_t * __restrict__ u,
        const float * __restrict__ sw_g, const float * __restrict__ sw_u,
        const float * __restrict__ sx_in, __half * __restrict__ out_h,
        int rows, int width, float limit) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= width) return;
    const float sg = sw_g[c], su = sw_u[c];
    for (int m = int(blockIdx.y); m < rows; m += int(gridDim.y)) {
        const size_t idx = size_t(m) * size_t(width) + size_t(c);
        const float xm = sx_in[m];
        out_h[idx] = __float2half(swiglu_clamp_val(float(g[idx]) * sg * xm, float(u[idx]) * su * xm, limit));
    }
}

__global__ void k_scale_f32(float * x, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

__global__ void k_scatter_cols(const float * in, int width, int total_out, int col_off, int T, float * out) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(T) * width) return;
    const int t = int(idx / size_t(width));
    const int j = int(idx % size_t(width));
    out[size_t(t) * total_out + col_off + j] = in[idx];
}

__global__ void k_gather_rows_h(const __half * src, const int * row_ids, __half * dst, int rows, int width) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * width) return;
    const int r = int(idx / size_t(width));
    const int c = int(idx % size_t(width));
    dst[idx] = src[size_t(row_ids[r]) * width + c];
}

__global__ void k_gather_rows_h8(const uint4 * src, const int * row_ids, uint4 * dst, int rows, int width8) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * width8) return;
    const int r = int(idx / size_t(width8));
    const int c = int(idx % size_t(width8));
    dst[idx] = src[size_t(row_ids[r]) * width8 + c];
}

__global__ void k_scatter_rows_bf16(const __nv_bfloat16 * src, const int * row_ids, __nv_bfloat16 * dst,
                                    int rows, int width) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * width) return;
    const int r = int(idx / size_t(width));
    const int dst_r = row_ids[r];
    if (dst_r < 0) return;
    const int c = int(idx % size_t(width));
    dst[size_t(dst_r) * width + c] = src[idx];
}

__global__ void k_scatter_rows_bf16x8(const uint4 * src, const int * row_ids, uint4 * dst, int rows, int width8) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * width8) return;
    const int r = int(idx / size_t(width8));
    const int dst_r = row_ids[r];
    if (dst_r < 0) return;
    const int c = int(idx % size_t(width8));
    dst[size_t(dst_r) * width8 + c] = src[idx];
}

__global__ void k_scatter_rows_f16_to_bf16(const __half * src, const int * row_ids, __nv_bfloat16 * dst,
                                           int rows, int width) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * width) return;
    const int r = int(idx / size_t(width));
    const int dst_r = row_ids[r];
    if (dst_r < 0) return;
    const int c = int(idx % size_t(width));
    dst[size_t(dst_r) * width + c] = __float2bfloat16_rn(__half2float(src[idx]));
}

__global__ void k_scatter_rows_f16x8_to_bf16x8(const uint4 * src, const int * row_ids, uint4 * dst,
                                               int rows, int width8) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * width8) return;
    const int r = int(idx / size_t(width8));
    const int dst_r = row_ids[r];
    if (dst_r < 0) return;
    const int c = int(idx % size_t(width8));
    const uint4 v = src[idx];
    const __half2 * h = reinterpret_cast<const __half2 *>(&v);
    __nv_bfloat162 b[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(h[k]);
        b[k] = __floats2bfloat162_rn(f.x, f.y);
    }
    dst[size_t(dst_r) * width8 + c] = *reinterpret_cast<const uint4 *>(b);
}

__global__ void k_weighted_scatter_add_bf16_f32(const __nv_bfloat16 * __restrict__ src,
                                              const int * __restrict__ asg_ids,
                                              const float * __restrict__ weights,
                                              float * __restrict__ dst, int rows, int width, int top_k) {
    const int c = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= width) return;
    for (int r = int(blockIdx.y); r < rows; r += int(gridDim.y)) {
        const int a = asg_ids[r];
        if (a < 0) continue;
        const int tok = a / top_k;
        atomicAdd(&dst[size_t(tok) * width + c], weights[a] * __bfloat162float(src[size_t(r) * width + c]));
    }
}

__global__ void k_weighted_scatter_add_f16_f32(const __half * __restrict__ src,
                                             const int * __restrict__ asg_ids,
                                             const float * __restrict__ weights,
                                             float * __restrict__ dst, int rows, int width, int top_k) {
    const int c = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= width) return;
    for (int r = int(blockIdx.y); r < rows; r += int(gridDim.y)) {
        const int a = asg_ids[r];
        if (a < 0) continue;
        const int tok = a / top_k;
        atomicAdd(&dst[size_t(tok) * width + c], weights[a] * __half2float(src[size_t(r) * width + c]));
    }
}

__global__ void k_weighted_scatter_add_f16_f32_unique_f4(const uint2 * __restrict__ src4,
                                                         const int * __restrict__ asg_ids,
                                                         const float * __restrict__ weights,
                                                         float4 * __restrict__ dst4,
                                                         int rows, int width4, int top_k) {
    const int c4 = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= width4) return;
    for (int r = int(blockIdx.y); r < rows; r += int(gridDim.y)) {
        const int a = asg_ids[r];
        if (a < 0) continue;
        const int tok = a / top_k;
        const float w = weights[a];
        const uint2 u = src4[size_t(r) * width4 + c4];
        const __half2 * h = reinterpret_cast<const __half2 *>(&u);
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        const size_t di = size_t(tok) * width4 + c4;
        float4 cur = dst4[di];
        cur.x += w * f0.x;
        cur.y += w * f0.y;
        cur.z += w * f1.x;
        cur.w += w * f1.y;
        dst4[di] = cur;
    }
}

__global__ void k_f32_to_bf16_vec4(const float4 * __restrict__ src, uint2 * __restrict__ dst, size_t n4) {
    const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
    for (size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x); i < n4; i += stride) {
        const float4 v = src[i];
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const unsigned int *>(&lo);
        out.y = *reinterpret_cast<const unsigned int *>(&hi);
        dst[i] = out;
    }
}

__global__ void k_f32_to_bf16(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, size_t n) {
    const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
    for (size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x); i < n; i += stride) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void k_bf16_to_f32_vec4(const uint2 * __restrict__ src, float4 * __restrict__ dst, size_t n4) {
    const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
    for (size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x); i < n4; i += stride) {
        const uint2 in = src[i];
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162 *>(&in.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162 *>(&in.y);
        const float2 f0 = __bfloat1622float2(lo);
        const float2 f1 = __bfloat1622float2(hi);
        dst[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void k_bf16_to_f32(const __nv_bfloat16 * __restrict__ src, float * __restrict__ dst, size_t n) {
    const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
    for (size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x); i < n; i += stride) {
        dst[i] = __bfloat162float(src[i]);
    }
}

__global__ void k_hc_mixes_hc4_pre_ss(const double * __restrict__ h_ss, const float * __restrict__ raw_mix,
                                      const float * __restrict__ scale, const float * __restrict__ base,
                                      float * __restrict__ pre_out, float * __restrict__ post_out,
                                      float * __restrict__ comb_out, int hc_dim, int iters, float rms_eps,
                                      float hc_eps, int T) {
    const int warp = int(threadIdx.x) >> 5;
    const int k = int(threadIdx.x) & 31;
    const int t = int(blockIdx.x) * 8 + warp;
    if (t >= T || k >= 16) return;
    const float inv = float(1.0 / sqrt(h_ss[t] / double(hc_dim) + double(rms_eps)));
    const float * mt = raw_mix + size_t(t) * 24u;
    float * pre = pre_out + size_t(t) * 4u;
    float * post = post_out + size_t(t) * 4u;
    float * comb = comb_out + size_t(t) * 16u;
    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
    if (k < 4) {
        pre[k] = common::sigm(mt[k] * inv * s0 + base[k]) + hc_eps;
        post[k] = 2.0f * common::sigm(mt[4 + k] * inv * s1 + base[4 + k]);
    }
    const int col = k & 3, row = k - col;
    float v = mt[8 + k] * inv * s2 + base[8 + k];
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float u = __shfl_sync(kHc4Mask, v, row + j);
        if (u > m) m = u;
    }
    v = expf(v - m);
    v = v / hc_sum4(v, row, 1, 0.0f) + hc_eps;
    v /= hc_sum4(v, col, 4, hc_eps);
#pragma unroll 1
    for (int it = 1; it < iters; ++it) {
        v /= hc_sum4(v, row, 1, hc_eps);
        v /= hc_sum4(v, col, 4, hc_eps);
    }
    comb[k] = v;
}

}  // namespace

void ds41_init_pre(float * pre, int hc, int T, cudaStream_t s) {
    const int n = T * hc;
    if (n <= 0) return;
    k_init_pre<<<(n + 255) / 256, 256, 0, s>>>(pre, hc, T);
}

void ds41_broadcast_embed(const float * src, float * dst, int hc, int H, int T, cudaStream_t s) {
    const size_t total = size_t(T) * size_t(hc) * size_t(H);
    if (!total || hc <= 0 || H <= 0 || T <= 0) return;
    k_broadcast_embed<<<unsigned((total + 255) / 256), 256, 0, s>>>(src, dst, hc, H, T);
}

void ds41_hc_pre(const float * h, const float * pre, float * out, int hc, int H, int T, cudaStream_t s) {
    const size_t n = size_t(T) * H;
    if (!n || hc <= 0) return;
    if (T <= 65535 && (H & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(h) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        const int H4 = H >> 2;
        const size_t n4 = size_t(T) * size_t(H4);
        const unsigned blk = n4 <= 16384u ? 64u : 256u;
        const dim3 grd(unsigned((size_t(H4) + blk - 1u) / blk), unsigned(T));
        if (hc == 4) {
            k_hc_pre_f4<4><<<grd, blk, 0, s>>>(reinterpret_cast<const float4 *>(h), pre,
                                               reinterpret_cast<float4 *>(out), 4, H4);
        } else {
            k_hc_pre_f4<0><<<grd, blk, 0, s>>>(reinterpret_cast<const float4 *>(h), pre,
                                               reinterpret_cast<float4 *>(out), hc, H4);
        }
        return;
    }
    k_hc_pre<<<unsigned((n + 255) / 256), 256, 0, s>>>(h, pre, out, hc, H, T);
}

void ds41_hc_mixes(const float * h, const float * raw_mix, const float * scale, const float * base,
                   float * pre_out, float * post_out, float * comb_out,
                   int hc, int H, int iters, float rms_eps, float hc_eps, int T, cudaStream_t s,
                   const double * h_ss_in) {
    if (T <= 0) return;
    if (hc < 1 || hc > kMaxHc) throw std::runtime_error("ds41_hc_mixes: hc out of range");
    if (hc == 4 && h_ss_in != nullptr) {
        k_hc_mixes_hc4_pre_ss<<<unsigned((T + 7) / 8), 256, 0, s>>>(
            h_ss_in, raw_mix, scale, base, pre_out, post_out, comb_out, hc * H, iters, rms_eps, hc_eps, T);
        return;
    }
    if (hc == 4) {
        k_hc_mixes<true><<<unsigned(T), 256, 0, s>>>(h, raw_mix, scale, base, pre_out, post_out, comb_out,
                                                     hc, H, iters, rms_eps, hc_eps);
    } else {
        k_hc_mixes<false><<<unsigned(T), 256, 0, s>>>(h, raw_mix, scale, base, pre_out, post_out, comb_out,
                                                      hc, H, iters, rms_eps, hc_eps);
    }
}

void ds41_hc_post(const float * y, const float * res, const float * post, const float * comb,
                  float * out, int hc, int H, int T, cudaStream_t s) {
    const size_t n = size_t(T) * size_t(H);
    if (!n || hc <= 0) return;
    if (hc > kMaxHc) throw std::runtime_error("ds41_hc_post: hc out of range");
    if (hc == 4 && T <= 65535 && (H & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(y) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(res) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        const int H4 = H >> 2;
        const size_t n4 = size_t(T) * size_t(H4);
        const unsigned blk = n4 <= 16384u ? 64u : 256u;
        const dim3 grd(unsigned((size_t(H4) + blk - 1u) / blk), unsigned(T));
        k_hc_post_fixed_f4<4><<<grd, blk, 0, s>>>(reinterpret_cast<const float4 *>(y),
                                                  reinterpret_cast<const float4 *>(res),
                                                  post, comb, reinterpret_cast<float4 *>(out), H4);
        return;
    }
    const unsigned blk = n <= 16384u ? 64u : 256u;
    const unsigned grd = unsigned((n + blk - 1u) / blk);
    if (hc == 4) {
        k_hc_post_fixed<4><<<grd, blk, 0, s>>>(y, res, post, comb, out, H, T);
    } else {
        k_hc_post_gen<<<grd, blk, 0, s>>>(y, res, post, comb, out, hc, H, T);
    }
}

void ds41_hc_post_from_bf16(const float * y, const __nv_bfloat16 * res_bf16, const float * post,
                            const float * comb, float * out, int hc, int H, int T, cudaStream_t s) {
    const size_t n = size_t(T) * size_t(H);
    if (!n || hc <= 0) return;
    if (hc > kMaxHc) throw std::runtime_error("ds41_hc_post_from_bf16: hc out of range");
    if (hc == 4 && T <= 65535 && (H & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(y) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(res_bf16) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        const int H4 = H >> 2;
        const size_t n4 = size_t(T) * size_t(H4);
        const unsigned blk = n4 <= 16384u ? 64u : 256u;
        const dim3 grd(unsigned((size_t(H4) + blk - 1u) / blk), unsigned(T));
        k_hc_post_from_bf16_fixed_f4<4><<<grd, blk, 0, s>>>(
            reinterpret_cast<const float4 *>(y), reinterpret_cast<const uint2 *>(res_bf16),
            post, comb, reinterpret_cast<float4 *>(out), H4);
        return;
    }
    const unsigned blk = n <= 16384u ? 64u : 256u;
    const unsigned grd = unsigned((n + blk - 1u) / blk);
    k_hc_post_from_bf16_gen<<<grd, blk, 0, s>>>(y, res_bf16, post, comb, out, hc, H, T);
}

void ds41_rope_tail(float * v, int rows_per_tok, int stride_d, int rd, const float * freqs,
                    int pos0, int pos_step, bool inverse, int T, cudaStream_t s,
                    const int * d_pos, int div_ratio) {
    const size_t n = size_t(T) * rows_per_tok * (rd / 2);
    if (!n) return;
    k_rope_tail<<<unsigned((n + 255) / 256), 256, 0, s>>>(v, rows_per_tok, stride_d, rd, freqs,
                                                          pos0, pos_step, inverse ? -1.0f : 1.0f, T,
                                                          d_pos, div_ratio);
}

void ds41_fp8_round(float * data, int rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    if (width % 32 != 0) throw std::runtime_error("ds41_fp8_round: width must be a multiple of 32");
    const size_t blocks = size_t(rows) * size_t(width / 32);
    const int warps_per_cta = 8;
    k_fp8_round<<<unsigned((blocks + warps_per_cta - 1) / warps_per_cta), warps_per_cta * 32, 0, s>>>(data, blocks);
}

void ds41_fp8_round_to_half(const float * in, __half * out, int rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    if (width % 32 != 0) throw std::runtime_error("ds41_fp8_round_to_half: width must be a multiple of 32");
    const size_t blocks = size_t(rows) * size_t(width / 32);
    const int warps_per_cta = 8;
    k_fp8_round_to_half<<<unsigned((blocks + warps_per_cta - 1) / warps_per_cta), warps_per_cta * 32, 0, s>>>(in, out, blocks);
}

void ds41_fp4_round(float * data, int rows, int width, int blk, bool e4m3_scale, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    if ((blk != 16 && blk != 32) || width % blk != 0)
        throw std::runtime_error("ds41_fp4_round: unsupported block size or unaligned width");
    const size_t blocks = size_t(rows) * size_t(width / blk);
    const int blocks_per_warp = 32 / blk;
    const size_t warps = (blocks + size_t(blocks_per_warp) - 1) / size_t(blocks_per_warp);
    const int warps_per_cta = 8;
    k_fp4_round<<<unsigned((warps + warps_per_cta - 1) / warps_per_cta), warps_per_cta * 32, 0, s>>>(data, blocks, blk, e4m3_scale);
}

void ds41_ckv_write_fp4(const float * ckv, const float * ik, void * ckv_dst, void * ik_dst,
                        int D, int idx_d, int dst_row0, int n_rows, cudaStream_t s,
                        const int * d_pos, int ratio) {
    if (n_rows <= 0) return;
    constexpr int warps_per_cta = 8;
    if (ckv && ckv_dst && D > 0) {
        if (D % 32 != 0) throw std::runtime_error("ds41_ckv_write_fp4: D must be a multiple of 32");
        const size_t blocks = size_t(n_rows) * size_t(D / 16);
        const size_t warps = (blocks + 1) / 2;
        k_fp4_pack_rows<16, true><<<unsigned((warps + warps_per_cta - 1) / warps_per_cta), warps_per_cta * 32, 0, s>>>(
            ckv, static_cast<uint8_t *>(ckv_dst), D, dst_row0, n_rows, d_pos, ratio);
    }
    if (ik && ik_dst && idx_d > 0) {
        if (idx_d % 32 != 0) throw std::runtime_error("ds41_ckv_write_fp4: idx_d must be a multiple of 32");
        const size_t warps = size_t(n_rows) * size_t(idx_d / 32);
        k_fp4_pack_rows<32, false><<<unsigned((warps + warps_per_cta - 1) / warps_per_cta), warps_per_cta * 32, 0, s>>>(
            ik, static_cast<uint8_t *>(ik_dst), idx_d, dst_row0, n_rows, d_pos, ratio);
    }
}

void ds41_compress_pairs(const float * kvc, const float * sc, const float * pend_kvc, const float * pend_sc,
                         bool has_pend, float * out, int D, int T, cudaStream_t s) {
    if (T <= 0) return;
    const int total = (has_pend ? 1 : 0) + T;
    const int n_pairs = total / 2;
    if (n_pairs > 0) {
        const size_t n = size_t(n_pairs) * D;
        k_compress_pairs<<<unsigned((n + 255) / 256), 256, 0, s>>>(kvc, sc, pend_kvc, pend_sc,
                                                                   has_pend ? 1 : 0, out, D, n_pairs);
    }
}

void ds41_engram_apply(float * h, const float * kv, const float * egate,
                       int hc, int H, float rms_eps, int T, cudaStream_t s,
                       const uint8_t * skip_tok) {
    if (T <= 0 || hc <= 0) return;
    k_engram_apply<<<unsigned(T * hc), 256, 0, s>>>(h, kv, egate, hc, H, rms_eps, 1.0f / std::sqrt(float(H)), skip_tok);
}

void ds41_swiglu_clamp_f32_to_f32(const float * g, const float * u, float * out,
                                  int n, float limit, cudaStream_t s) {
    if (n <= 0) return;
    k_swiglu_clamp_f32_to_f32<<<unsigned((n + 255) / 256), 256, 0, s>>>(g, u, out, n, limit);
}

void ds41_swiglu_clamp_f32_to_half(const float * g, const float * u, __half * out,
                                   int n, float limit, cudaStream_t s) {
    if (n <= 0) return;
    k_swiglu_clamp_f32_to_half<<<unsigned((n + 255) / 256), 256, 0, s>>>(g, u, out, n, limit);
}

void ds41_swiglu_clamp_i32_to_half(const int32_t * g, const int32_t * u, const float * sw_g, const float * sw_u,
                                   const float * sx_in, __half * out_h,
                                   int rows, int width, float limit, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const dim3 grid(unsigned((width + 255) / 256), unsigned(std::min(rows, 65535)));
    k_swiglu_clamp_i32_to_half<<<grid, 256, 0, s>>>(g, u, sw_g, sw_u, sx_in, out_h, rows, width, limit);
}

void ds41_scale_f32(float * x, float scale, int n, cudaStream_t s) {
    if (n <= 0) return;
    k_scale_f32<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, scale, n);
}

void ds41_scatter_cols(const float * in, int width, int total_out, int col_off, int T, float * out, cudaStream_t s) {
    const size_t n = size_t(T) * width;
    if (!n) return;
    k_scatter_cols<<<unsigned((n + 255) / 256), 256, 0, s>>>(in, width, total_out, col_off, T, out);
}

void ds41_gather_rows_h(const __half * src, const int * row_ids, __half * dst, int rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        const int w8 = width / 8;
        const size_t n = size_t(rows) * w8;
        k_gather_rows_h8<<<unsigned((n + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const uint4 *>(src), row_ids, reinterpret_cast<uint4 *>(dst), rows, w8);
        return;
    }
    const size_t n = size_t(rows) * width;
    k_gather_rows_h<<<unsigned((n + 255) / 256), 256, 0, s>>>(src, row_ids, dst, rows, width);
}

void ds41_scatter_rows_bf16(const __nv_bfloat16 * src, const int * row_ids, __nv_bfloat16 * dst,
                            int rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        const int w8 = width / 8;
        const size_t n = size_t(rows) * w8;
        k_scatter_rows_bf16x8<<<unsigned((n + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const uint4 *>(src), row_ids, reinterpret_cast<uint4 *>(dst), rows, w8);
        return;
    }
    const size_t n = size_t(rows) * width;
    k_scatter_rows_bf16<<<unsigned((n + 255) / 256), 256, 0, s>>>(src, row_ids, dst, rows, width);
}

void ds41_scatter_rows_f16_to_bf16(const __half * src, const int * row_ids, __nv_bfloat16 * dst,
                                   int rows, int width, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        const int w8 = width / 8;
        const size_t n = size_t(rows) * w8;
        k_scatter_rows_f16x8_to_bf16x8<<<unsigned((n + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const uint4 *>(src), row_ids, reinterpret_cast<uint4 *>(dst), rows, w8);
        return;
    }
    const size_t n = size_t(rows) * width;
    k_scatter_rows_f16_to_bf16<<<unsigned((n + 255) / 256), 256, 0, s>>>(src, row_ids, dst, rows, width);
}

void ds41_weighted_scatter_add_bf16_f32(const __nv_bfloat16 * src, const int * asg_ids, const float * weights,
                                        float * dst, int rows, int width, int top_k, cudaStream_t s) {
    if (rows <= 0 || width <= 0 || top_k <= 0) return;
    const dim3 grid(unsigned((width + 255) / 256), unsigned(std::min(rows, 65535)));
    k_weighted_scatter_add_bf16_f32<<<grid, 256, 0, s>>>(src, asg_ids, weights, dst, rows, width, top_k);
}

void ds41_weighted_scatter_add_f16_f32(const __half * src, const int * asg_ids, const float * weights,
                                       float * dst, int rows, int width, int top_k, cudaStream_t s) {
    if (rows <= 0 || width <= 0 || top_k <= 0) return;
    const dim3 grid(unsigned((width + 255) / 256), unsigned(std::min(rows, 65535)));
    k_weighted_scatter_add_f16_f32<<<grid, 256, 0, s>>>(src, asg_ids, weights, dst, rows, width, top_k);
}

void ds41_weighted_scatter_add_f16_f32_unique(const __half * src, const int * asg_ids, const float * weights,
                                              float * dst, int rows, int width, int top_k, cudaStream_t s) {
    if (rows <= 0 || width <= 0 || top_k <= 0) return;
    if ((width & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
        const int w4 = width >> 2;
        const dim3 grid(unsigned((w4 + 255) / 256), unsigned(std::min(rows, 65535)));
        k_weighted_scatter_add_f16_f32_unique_f4<<<grid, 256, 0, s>>>(
            reinterpret_cast<const uint2 *>(src), asg_ids, weights, reinterpret_cast<float4 *>(dst), rows, w4, top_k);
        return;
    }
    ds41_weighted_scatter_add_f16_f32(src, asg_ids, weights, dst, rows, width, top_k, s);
}

void ds41_f32_to_bf16(const float * src, __nv_bfloat16 * dst, size_t n, cudaStream_t s) {
    if (!n) return;
    if ((n & 3u) == 0 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
        const size_t n4 = n >> 2;
        const unsigned grid = unsigned(std::min<size_t>((n4 + 255u) / 256u, 8192u));
        k_f32_to_bf16_vec4<<<grid, 256, 0, s>>>(
            reinterpret_cast<const float4 *>(src), reinterpret_cast<uint2 *>(dst), n4);
        return;
    }
    const unsigned grid = unsigned(std::min<size_t>((n + 255u) / 256u, 8192u));
    k_f32_to_bf16<<<grid, 256, 0, s>>>(src, dst, n);
}

void ds41_bf16_to_f32(const __nv_bfloat16 * src, float * dst, size_t n, cudaStream_t s) {
    if (!n) return;
    if ((n & 3u) == 0 && (reinterpret_cast<uintptr_t>(src) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
        const size_t n4 = n >> 2;
        const unsigned grid = unsigned(std::min<size_t>((n4 + 255u) / 256u, 8192u));
        k_bf16_to_f32_vec4<<<grid, 256, 0, s>>>(
            reinterpret_cast<const uint2 *>(src), reinterpret_cast<float4 *>(dst), n4);
        return;
    }
    const unsigned grid = unsigned(std::min<size_t>((n + 255u) / 256u, 8192u));
    k_bf16_to_f32<<<grid, 256, 0, s>>>(src, dst, n);
}

namespace {

template <int MAX_ITERS>
__global__ void k_hc_pre_rmsnorm_ss_hc4(const float4 * __restrict__ h, const float * __restrict__ pre,
                                        const float4 * __restrict__ norm_w, float4 * __restrict__ x_out,
                                        uint2 * __restrict__ x_h_out, double * __restrict__ h_ss_out,
                                        int H, int H4, float rms_eps) {
    __shared__ double red_d[32];
    __shared__ float red_f[8];
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.x);
    const float * pt = pre + size_t(t) * 4u;
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    const float4 * ht = h + size_t(t) * 4u * size_t(H4);

    float4 xv[MAX_ITERS];
    float h_ss_f = 0.0f;
    float x_ss_f = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int d4 = it * 256 + tid;
        if (d4 < H4) {
            const float4 v0 = ht[size_t(d4)];
            const float4 v1 = ht[size_t(H4) + size_t(d4)];
            const float4 v2 = ht[size_t(2) * size_t(H4) + size_t(d4)];
            const float4 v3 = ht[size_t(3) * size_t(H4) + size_t(d4)];
            h_ss_f = __fmaf_rn(v0.x, v0.x, h_ss_f);
            h_ss_f = __fmaf_rn(v0.y, v0.y, h_ss_f);
            h_ss_f = __fmaf_rn(v0.z, v0.z, h_ss_f);
            h_ss_f = __fmaf_rn(v0.w, v0.w, h_ss_f);
            h_ss_f = __fmaf_rn(v1.x, v1.x, h_ss_f);
            h_ss_f = __fmaf_rn(v1.y, v1.y, h_ss_f);
            h_ss_f = __fmaf_rn(v1.z, v1.z, h_ss_f);
            h_ss_f = __fmaf_rn(v1.w, v1.w, h_ss_f);
            h_ss_f = __fmaf_rn(v2.x, v2.x, h_ss_f);
            h_ss_f = __fmaf_rn(v2.y, v2.y, h_ss_f);
            h_ss_f = __fmaf_rn(v2.z, v2.z, h_ss_f);
            h_ss_f = __fmaf_rn(v2.w, v2.w, h_ss_f);
            h_ss_f = __fmaf_rn(v3.x, v3.x, h_ss_f);
            h_ss_f = __fmaf_rn(v3.y, v3.y, h_ss_f);
            h_ss_f = __fmaf_rn(v3.z, v3.z, h_ss_f);
            h_ss_f = __fmaf_rn(v3.w, v3.w, h_ss_f);
            float4 s;
            s.x = p0 * v0.x + p1 * v1.x + p2 * v2.x + p3 * v3.x;
            s.y = p0 * v0.y + p1 * v1.y + p2 * v2.y + p3 * v3.y;
            s.z = p0 * v0.z + p1 * v1.z + p2 * v2.z + p3 * v3.z;
            s.w = p0 * v0.w + p1 * v1.w + p2 * v2.w + p3 * v3.w;
            xv[it] = s;
            x_ss_f += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
        }
    }
    const double h_ss = block_sum_f64(double(h_ss_f), red_d);
    if (tid == 0) h_ss_out[t] = h_ss;

#pragma unroll
    for (int o = 16; o; o >>= 1) x_ss_f += __shfl_xor_sync(0xffffffffu, x_ss_f, o);
    if ((tid & 31) == 0) red_f[tid >> 5] = x_ss_f;
    __syncthreads();
    float x_ss = (tid < 8) ? red_f[tid] : 0.0f;
    if (tid < 32) {
#pragma unroll
        for (int o = 4; o; o >>= 1) x_ss += __shfl_xor_sync(0xffffffffu, x_ss, o);
        if (tid == 0) red_f[0] = rsqrtf(x_ss / float(H) + rms_eps);
    }
    __syncthreads();
    const float inv_x = red_f[0];

    float4 * xo4 = x_out ? (x_out + size_t(t) * size_t(H4)) : nullptr;
    uint2 * xho4 = x_h_out ? (x_h_out + size_t(t) * size_t(H4)) : nullptr;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int d4 = it * 256 + tid;
        if (d4 < H4) {
            const float4 wv = norm_w ? norm_w[d4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 yv = make_float4(xv[it].x * inv_x * wv.x, xv[it].y * inv_x * wv.y,
                                          xv[it].z * inv_x * wv.z, xv[it].w * inv_x * wv.w);
            if (xo4) xo4[d4] = yv;
            if (xho4) {
                const __half2 lo = __floats2half2_rn(yv.x, yv.y);
                const __half2 hi = __floats2half2_rn(yv.z, yv.w);
                xho4[d4] = make_uint2(*reinterpret_cast<const unsigned int *>(&lo),
                                      *reinterpret_cast<const unsigned int *>(&hi));
            }
        }
    }
}

__global__ void k_pack_cand_bits(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst_bits,
                                 int rows, int src_stride, int dst_stride, bool aligned_u64) {
    const int c8 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c8 >= dst_stride) return;
    const int col0 = c8 * 8;
    for (int r = int(blockIdx.y); r < rows; r += int(gridDim.y)) {
        const uint8_t * srow = src + size_t(r) * size_t(src_stride);
        uint8_t out = 0u;
        if (aligned_u64 && col0 + 8 <= src_stride) {
            uint64_t v = *reinterpret_cast<const uint64_t *>(srow + col0);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if ((v & 0xffu) != 0u) out |= uint8_t(1u << b);
                v >>= 8;
            }
        } else {
            const int rem = min(8, src_stride - col0);
            for (int b = 0; b < rem; ++b) {
                if (srow[col0 + b] != 0u) out |= uint8_t(1u << b);
            }
        }
        dst_bits[size_t(r) * size_t(dst_stride) + size_t(c8)] = out;
    }
}

__global__ void k_unpack_cand_bits(const uint8_t * __restrict__ src_bits, uint8_t * __restrict__ dst,
                                   int rows, int src_stride, int dst_stride, bool aligned_u64) {
    const int c8 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c8 >= src_stride) return;
    const int col0 = c8 * 8;
    if (col0 >= dst_stride) return;
    for (int r = int(blockIdx.y); r < rows; r += int(gridDim.y)) {
        const uint8_t byte = src_bits[size_t(r) * size_t(src_stride) + size_t(c8)];
        uint8_t * drow = dst + size_t(r) * size_t(dst_stride);
        if (aligned_u64 && col0 + 8 <= dst_stride) {
            uint64_t out = 0u;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                out |= uint64_t((byte >> b) & 1u) << (b * 8);
            }
            *reinterpret_cast<uint64_t *>(drow + col0) = out;
        } else {
            const int rem = min(8, dst_stride - col0);
            for (int b = 0; b < rem; ++b) drow[col0 + b] = uint8_t((byte >> b) & 1u);
        }
    }
}

}  // namespace

bool ds41_hc_pre_rmsnorm_ss(const float * h, const float * pre, const float * norm_w,
                            float * x_out, __half * x_h_out, double * h_ss_out,
                            int hc, int H, float rms_eps, int T, cudaStream_t s) {
    if (T <= 0 || H <= 0 || hc != 4 || !h_ss_out || (H & 3) != 0) return false;
    const int H4 = H >> 2;
    if (H4 > 2048) return false;
    if ((reinterpret_cast<uintptr_t>(h) & 15u) != 0u ||
        (norm_w && (reinterpret_cast<uintptr_t>(norm_w) & 15u) != 0u) ||
        (x_out && (reinterpret_cast<uintptr_t>(x_out) & 15u) != 0u) ||
        (x_h_out && (reinterpret_cast<uintptr_t>(x_h_out) & 7u) != 0u))
        return false;
    const auto * h4 = reinterpret_cast<const float4 *>(h);
    const auto * w4 = reinterpret_cast<const float4 *>(norm_w);
    auto * xo4 = reinterpret_cast<float4 *>(x_out);
    auto * xho4 = reinterpret_cast<uint2 *>(x_h_out);
    if (H4 <= 1280) {
        k_hc_pre_rmsnorm_ss_hc4<5><<<unsigned(T), 256, 0, s>>>(h4, pre, w4, xo4, xho4, h_ss_out, H, H4, rms_eps);
    } else {
        k_hc_pre_rmsnorm_ss_hc4<8><<<unsigned(T), 256, 0, s>>>(h4, pre, w4, xo4, xho4, h_ss_out, H, H4, rms_eps);
    }
    return true;
}

void ds41_pack_cand_bits(const uint8_t * src, uint8_t * dst_bits, int rows, int src_stride, int dst_stride, cudaStream_t s) {
    if (rows <= 0 || src_stride <= 0 || dst_stride <= 0) return;
    if (dst_stride < (src_stride + 7) / 8)
        throw std::runtime_error("ds41_pack_cand_bits: dst_stride smaller than packed row width");
    const bool aligned_u64 = (src_stride % 8 == 0) && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u);
    const dim3 grid(unsigned((dst_stride + 255) / 256), unsigned(std::min(rows, 65535)));
    k_pack_cand_bits<<<grid, 256, 0, s>>>(src, dst_bits, rows, src_stride, dst_stride, aligned_u64);
}

void ds41_unpack_cand_bits(const uint8_t * src_bits, uint8_t * dst, int rows, int src_stride, int dst_stride, cudaStream_t s) {
    if (rows <= 0 || src_stride <= 0 || dst_stride <= 0) return;
    const bool aligned_u64 = (dst_stride % 8 == 0) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
    const dim3 grid(unsigned((src_stride + 255) / 256), unsigned(std::min(rows, 65535)));
    k_unpack_cand_bits<<<grid, 256, 0, s>>>(src_bits, dst, rows, src_stride, dst_stride, aligned_u64);
}

}  // namespace tqllm_cuda
