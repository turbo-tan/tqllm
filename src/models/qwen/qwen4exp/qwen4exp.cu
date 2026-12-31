#include "common.cuh"  // tensor-core / async-copy helpers (Volta: sm70_compat.cuh)
#include "common_kernels.cuh"
#include "decode_rules.hpp"
#include "gumbel.hpp"
#include "device_caps.hpp"
#include "mxfp8_quant.cuh"
#include <algorithm>
#include "qwen4exp_kernels.cuh"
#include <cuda_bf16.h>
#include <mma.h>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <stdexcept>
#include <vector>
#include <map>
#include <mutex>
#include <tuple>
#include "qwen4exp_gemv.cuh"

namespace tqllm_cuda {
namespace {
void shape(int hidden, int streams, int tokens) { hc_shape(hidden, streams, tokens); }
__global__ void init_k(const float * embedding, float * residual, int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) residual[i] = embedding[int64_t(i / (c * h)) * h + i % h];
}
__global__ void norm_k(const float * x, const float * gamma, float * out, int h, int c, float eps) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float * src = x + int64_t(row) * h;
    float sum = 0.f;
    for (int j = tid; j < h; j += blockDim.x) sum += src[j] * src[j];
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
    for (int j = tid; j < h; j += blockDim.x)
        out[int64_t(row) * h + j] = __fmul_rn(__fmul_rn(src[j], inv), gamma[(row % c) * h + j]);
}
// norm_k with the BF16 image of its output (what f32_to_bf16 of `out` gives) for the BF16 projections that read it
// a row of up to kNormKept values per thread stays in registers: its loads are issued together (the strided loop issued one
// dependent load per value: 7.8 us for a 4 x 2560 decode row block on GB10) and the row is read once; same sums, same order
constexpr int kNormKept = 16;

// the images of a normalized value (null: not wanted)
__device__ __forceinline__ void norm_images(__nv_bfloat16 * outb, __half * outh, int64_t at, float v) {
    if (outb) outb[at] = f32_to_bf16_fast(v);
    if (outh) outh[at] = __float2half_rn(v);
}
__global__ void norm_bf16_k(const float * x, const float * gamma, float * out, __nv_bfloat16 * outb, __half * outh, int h, int c, float eps) {
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const float * src = x + int64_t(row) * h;
    const bool kept = h <= kNormKept * nt;
    float kv[kNormKept], gv[kNormKept];  // gamma is loaded with the row (its latency overlaps the reduction)
    float sum = 0.f;
    if (kept) {
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) { const int j = tid + nt * k; kv[k] = j < h ? src[j] : 0.f; gv[k] = j < h ? gamma[(row % c) * h + j] : 0.f; }
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) if (tid + nt * k < h) sum += kv[k] * kv[k];
    } else
        for (int j = tid; j < h; j += nt) sum += src[j] * src[j];
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride >= 32; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid < 32) {
        float ws = partial[tid];
        for (int d = 16; d; d >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, d);
        if (!tid) partial[0] = ws;
    }
    __syncthreads();
    const float inv = rsqrtf(partial[0] / h + eps);
    if (kept) {
#pragma unroll
        for (int k = 0; k < kNormKept; ++k) {
            const int j = tid + nt * k;
            if (j < h) {
                const float v = __fmul_rn(__fmul_rn(kv[k], inv), gv[k]);
                out[int64_t(row) * h + j] = v; norm_images(outb, outh, int64_t(row) * h + j, v);
            }
        }
        return;
    }
    for (int j = tid; j < h; j += nt) {
        const float v = __fmul_rn(__fmul_rn(src[j], inv), gamma[(row % c) * h + j]);
        out[int64_t(row) * h + j] = v; norm_images(outb, outh, int64_t(row) * h + j, v);
    }
}
// norm_bf16_k without the fp32 output (row scale + BF16 image only); mix_rs_k recomputes the normalized value
// from the residual, the row scale and gamma with norm_k's two roundings, so its result equals mix_k on norm_k's output
__global__ void mix_rs_k(const float * x, const float * rs, const float * gamma, const float * logits, float * out, int h, int c, int count, __half * outh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int token = i / h, j = i % h;
    float sum = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float normed = __fmul_rn(__fmul_rn(x[at], rs[token * c + stream]), gamma[stream * h + j]);
        const float gate = 1.f / (1.f + expf(-logits[at]));
        sum = __fadd_rn(sum, __fmul_rn(normed, gate));
    }
    const float v = sum / c; out[i] = v; if (outh) outh[i] = __float2half_rn(v);
}
// mix_rs_k with FP16 gate logits (the mixer's up projection writes them in FP16)
template<class R> __global__ void mix_rs_h_k(const R * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c,
                                             int count, __half * outh, __nv_bfloat16 * outb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int token = i / h, j = i % h;
    float sum = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float normed = __fmul_rn(__fmul_rn(rdf(x[at]), rs[token * c + stream]), gamma[stream * h + j]);
        const float gate = 1.f / (1.f + expf(-__half2float(logits[at])));
        sum = __fadd_rn(sum, __fmul_rn(normed, gate));
    }
    const float v = sum / c;
    if (out) out[i] = v;
    if (outh) outh[i] = __float2half_rn(v);  // the FP16 / BF16 images a conversion of `out` gives
    if (outb) outb[i] = __float2bfloat16_rn(v);
}
template<class R> __global__ void mix_rs_h_v4_k(const R * __restrict__ x, const float * __restrict__ rs, const float * __restrict__ gamma,
                                                const __half * __restrict__ logits, float * __restrict__ out, int h, int c,
                                                int count4, __half * __restrict__ outh, __nv_bfloat16 * __restrict__ outb) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= count4) return;
    const int n4 = h >> 2, token = i4 / n4, j = (i4 % n4) << 2;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float rsv = rs[token * c + stream];
        const float4 gm = *reinterpret_cast<const float4 *>(gamma + stream * h + j);
        const uint2 lgp = *reinterpret_cast<const uint2 *>(logits + at);
        const __half * lgh = reinterpret_cast<const __half *>(&lgp);
        float4 xv;
        if constexpr (std::is_same_v<R, float>) {
            xv = *reinterpret_cast<const float4 *>(x + at);
        } else {
            const uint2 xp = *reinterpret_cast<const uint2 *>(x + at);
            const __nv_bfloat16 * xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
            xv = make_float4(rdf(xb[0]), rdf(xb[1]), rdf(xb[2]), rdf(xb[3]));
        }
        s0 = __fadd_rn(s0, __fmul_rn(__fmul_rn(__fmul_rn(xv.x, rsv), gm.x), 1.f / (1.f + expf(-__half2float(lgh[0])))));
        s1 = __fadd_rn(s1, __fmul_rn(__fmul_rn(__fmul_rn(xv.y, rsv), gm.y), 1.f / (1.f + expf(-__half2float(lgh[1])))));
        s2 = __fadd_rn(s2, __fmul_rn(__fmul_rn(__fmul_rn(xv.z, rsv), gm.z), 1.f / (1.f + expf(-__half2float(lgh[2])))));
        s3 = __fadd_rn(s3, __fmul_rn(__fmul_rn(__fmul_rn(xv.w, rsv), gm.w), 1.f / (1.f + expf(-__half2float(lgh[3])))));
    }
    const float v0 = s0 / c, v1 = s1 / c, v2 = s2 / c, v3 = s3 / c;
    const int64_t o4 = int64_t(i4) << 2;
    if (out) *reinterpret_cast<float4 *>(out + o4) = make_float4(v0, v1, v2, v3);
    if (outh) {
        const __half oh[4] = {__float2half_rn(v0), __float2half_rn(v1), __float2half_rn(v2), __float2half_rn(v3)};
        *reinterpret_cast<uint2 *>(outh + o4) = *reinterpret_cast<const uint2 *>(oh);
    }
    if (outb) {
        const __nv_bfloat16 ob[4] = {__float2bfloat16_rn(v0), __float2bfloat16_rn(v1), __float2bfloat16_rn(v2), __float2bfloat16_rn(v3)};
        *reinterpret_cast<uint2 *>(outb + o4) = *reinterpret_cast<const uint2 *>(ob);
    }
}
__global__ void __launch_bounds__(256) hc_up_mix_rs_h_k(const __half * __restrict__ up_w, const __half * __restrict__ lowh,
                                                        const __nv_bfloat16 * __restrict__ residual, const float * __restrict__ rs,
                                                        const float * __restrict__ gamma, int h, int c, int lr, int n,
                                                        __half * __restrict__ outh, __nv_bfloat16 * __restrict__ outb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void)up_w; (void)lowh; (void)residual; (void)rs; (void)gamma; (void)h; (void)c; (void)lr; (void)n; (void)outh; (void)outb;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int NT = 32, NH = 64, LX = 264, LW = 136, LL = 68;
    __shared__ __align__(16) __half sX[NT][LX];
    __shared__ __align__(16) union {
        __half sW[NH][LW];
        float sLogit[NT][LL];
    } sm;
    const int tid = threadIdx.x, warp = tid >> 5, wq = warp >> 2, wc = (warp & 3) * 16;
    const int t0 = int(blockIdx.y) * NT, c0 = int(blockIdx.x) * NH;
    const int n_x8 = lr >> 3;
    for (int i = tid; i < NT * n_x8; i += 256) {
        const int dt = i / n_x8, k8 = (i % n_x8) << 3;
        reinterpret_cast<uint4 *>(&sX[dt][k8])[0] = (t0 + dt < n)
            ? *reinterpret_cast<const uint4 *>(lowh + int64_t(t0 + dt) * lr + k8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    const int tr = tid >> 4, c4 = tid & 15;
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int stream = 0; stream < c; ++stream) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> lacc;
        wmma::fill_fragment(lacc, 0.f);
        for (int k0 = 0; k0 < lr; k0 += 128) {
            const int valid_k = min(128, lr - k0), vk8 = valid_k >> 3;
            __syncthreads();
            for (int i = tid; i < NH * vk8; i += 256) {
                const int r = i / vk8, k8 = (i % vk8) << 3;
                reinterpret_cast<uint4 *>(&sm.sW[r][k8])[0] =
                    *reinterpret_cast<const uint4 *>(up_w + int64_t(stream * h + c0 + r) * lr + k0 + k8);
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                if (kk >= valid_k) break;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, &sX[wq * 16][k0 + kk], LX);
                wmma::load_matrix_sync(b, &sm.sW[wc][kk], LW);
                wmma::mma_sync(lacc, a, b, lacc);
            }
        }
        __syncthreads();
        wmma::store_matrix_sync(&sm.sLogit[wq * 16][wc], lacc, LL, wmma::mem_row_major);
        __syncthreads();
        const float4 gm = *reinterpret_cast<const float4 *>(gamma + stream * h + c0 + c4 * 4);
        if (t0 + tr < n) {
            const int t = t0 + tr;
            const int64_t at = (int64_t(t) * c + stream) * h + c0 + c4 * 4;
            const uint2 xp = *reinterpret_cast<const uint2 *>(residual + at);
            const __nv_bfloat16 * xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
            const float rs_v = rs[t * c + stream];
            const float4 lg = *reinterpret_cast<const float4 *>(&sm.sLogit[tr][c4 * 4]);
            acc0[0] = __fadd_rn(acc0[0], __fmul_rn(__fmul_rn(__fmul_rn(rdf(xb[0]), rs_v), gm.x), 1.f / (1.f + expf(-lg.x))));
            acc0[1] = __fadd_rn(acc0[1], __fmul_rn(__fmul_rn(__fmul_rn(rdf(xb[1]), rs_v), gm.y), 1.f / (1.f + expf(-lg.y))));
            acc0[2] = __fadd_rn(acc0[2], __fmul_rn(__fmul_rn(__fmul_rn(rdf(xb[2]), rs_v), gm.z), 1.f / (1.f + expf(-lg.z))));
            acc0[3] = __fadd_rn(acc0[3], __fmul_rn(__fmul_rn(__fmul_rn(rdf(xb[3]), rs_v), gm.w), 1.f / (1.f + expf(-lg.w))));
        }
        if (t0 + tr + 16 < n) {
            const int t = t0 + tr + 16;
            const int64_t at = (int64_t(t) * c + stream) * h + c0 + c4 * 4;
            const uint2 xp = *reinterpret_cast<const uint2 *>(residual + at);
            const __nv_bfloat16 * xb = reinterpret_cast<const __nv_bfloat16 *>(&xp);
            const float rs_v = rs[t * c + stream];
            const float4 lg = *reinterpret_cast<const float4 *>(&sm.sLogit[tr + 16][c4 * 4]);
            acc1[0] = __fadd_rn(acc1[0], __fmul_rn(__fmul_rn(__fmul_rn(rdf(xb[0]), rs_v), gm.x), 1.f / (1.f + expf(-lg.x))));
            acc1[1] = __fadd_rn(acc1[1], __fmul_rn(__fmul_rn(__fmul_rn(rdf(xb[1]), rs_v), gm.y), 1.f / (1.f + expf(-lg.y))));
            acc1[2] = __fadd_rn(acc1[2], __fmul_rn(__fmul_rn(__fmul_rn(rdf(xb[2]), rs_v), gm.z), 1.f / (1.f + expf(-lg.z))));
            acc1[3] = __fadd_rn(acc1[3], __fmul_rn(__fmul_rn(__fmul_rn(rdf(xb[3]), rs_v), gm.w), 1.f / (1.f + expf(-lg.w))));
        }
    }
    const float inv_c = 1.f / float(c);
    auto write_vec4 = [&](int t, const float * a) {
        if (t >= n) return;
        const float v0 = a[0] * inv_c, v1 = a[1] * inv_c, v2 = a[2] * inv_c, v3 = a[3] * inv_c;
        const int64_t dst = int64_t(t) * h + c0 + c4 * 4;
        if (outh) {
            const __half oh[4] = {__float2half_rn(v0), __float2half_rn(v1), __float2half_rn(v2), __float2half_rn(v3)};
            *reinterpret_cast<uint2 *>(outh + dst) = *reinterpret_cast<const uint2 *>(oh);
        }
        if (outb) {
            const __nv_bfloat16 ob[4] = {__float2bfloat16_rn(v0), __float2bfloat16_rn(v1), __float2bfloat16_rn(v2), __float2bfloat16_rn(v3)};
            *reinterpret_cast<uint2 *>(outb + dst) = *reinterpret_cast<const uint2 *>(ob);
        }
    };
    write_vec4(t0 + tr, acc0);
    write_vec4(t0 + tr + 16, acc1);
#else
    (void)up_w; (void)lowh; (void)residual; (void)rs; (void)gamma; (void)h; (void)c; (void)lr; (void)n; (void)outh; (void)outb;
#endif
}

__global__ void __launch_bounds__(256, 2) hc_up_mix_rs_h_mma_k(const __half * __restrict__ up_w,
                                                                const __half * __restrict__ lowh,
                                                                const __nv_bfloat16 * __restrict__ residual,
                                                                const float * __restrict__ rs,
                                                                const float * __restrict__ gamma, int h, int c, int lr, int n,
                                                                __half * __restrict__ outh, __nv_bfloat16 * __restrict__ outb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 64, NH = 64, KS = 64;
    extern __shared__ __align__(16) __half hc_sm[];
    __half (*sX)[256] = reinterpret_cast<__half (*)[256]>(hc_sm);
    __half (*sW)[NH][64] = reinterpret_cast<__half (*)[NH][64]>(hc_sm + NT * 256);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_t = warp >> 2, warp_h = warp & 3;
    const int t0 = int(blockIdx.y) * NT, c0 = int(blockIdx.x) * NH;
    const int n_x8 = lr >> 3;
    for (int i = tid; i < NT * n_x8; i += 256) {
        const int dt = i / n_x8, k = (i % n_x8) << 3;
        const int k_swz = k ^ ((dt & 7) << 3);
        tqllm_dev::cp_async_cg16(&sX[dt][k_swz], lowh + int64_t(t0 + dt) * lr + k, (t0 + dt < n) ? 16 : 0);
    }
    auto stage_w = [&](int st, int stream, int k0) {
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 256;
            const int r = idx >> 3, k = (idx & 7) << 3;
            const int k_swz = k ^ ((r & 7) << 3);
            tqllm_dev::cp_async_cg16(&sW[st][r][k_swz], up_w + int64_t(stream * h + c0 + r) * lr + k0 + k,
                                     (k0 + k < lr) ? 16 : 0);
        }
    };
    int st = 0;
    stage_w(0, 0, 0);
    tqllm_dev::cp_async_commit();
    tqllm_dev::cp_async_wait<0>();
    __syncthreads();

    float acc[2][2][4] = {};
    const int gr = lane >> 2, tq = (lane & 3) * 2;
    const int k_chunks = (lr + KS - 1) / KS;
    #pragma unroll 1
    for (int stream = 0; stream < c; ++stream) {
        float logit[2][2][4] = {};
        for (int kc = 0; kc < k_chunks; ++kc) {
            const int k0 = kc * KS;
            const int next_kc = (kc + 1 < k_chunks) ? (kc + 1) : 0;
            const int next_s = (kc + 1 < k_chunks) ? stream : (stream + 1);
            const bool has_next = next_s < c;
            if (has_next) {
                stage_w(st ^ 1, next_s, next_kc * KS);
                tqllm_dev::cp_async_commit();
            }
            const int valid_k = min(KS, lr - k0);
            #pragma unroll
            for (int kk = 0; kk < KS; kk += 16) {
                if (kk >= valid_k) break;
                uint32_t a[2][4], b[2][2];
                const int acol = (k0 + kk + (lane >> 4) * 8) ^ ((lane & 7) << 3);
                const int bcol = kk + ((lane >> 3) & 1) * 8;
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int arow = warp_t * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    tqllm_dev::ldsm_r<4, false>(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &sX[arow][acol]);
                }
                #pragma unroll
                for (int jn = 0; jn < 2; ++jn) {
                    const int wrow = warp_h * 16 + jn * 8 + (lane & 7);
                    const int bcol_swz = bcol ^ ((wrow & 7) << 3);
                    uint32_t t2, t3;
                    tqllm_dev::ldsm_r<2, false>(b[jn][0], b[jn][1], t2, t3, &sW[st][wrow][bcol_swz]);
                }
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                    #pragma unroll
                    for (int jn = 0; jn < 2; ++jn)
                        tqllm_dev::mma_f16(logit[mt][jn], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[jn][0], b[jn][1]);
            }
            if (has_next) {
                tqllm_dev::cp_async_wait<0>();
                __syncthreads();
                st ^= 1;
            }
        }
        #pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int col = c0 + warp_h * 16 + jn * 8 + tq;
            const float2 gm = *reinterpret_cast<const float2 *>(gamma + stream * h + col);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int tr0 = t0 + warp_t * 32 + mt * 16 + gr;
                if (tr0 < n) {
                    const float rs0 = rs[tr0 * c + stream];
                    const __nv_bfloat162 xp = *reinterpret_cast<const __nv_bfloat162 *>(residual + (int64_t(tr0) * c + stream) * h + col);
                    acc[mt][jn][0] = __fadd_rn(acc[mt][jn][0], __fmul_rn(__fmul_rn(__fmul_rn(rdf(__low2bfloat16(xp)), rs0), gm.x), 1.f / (1.f + expf(-logit[mt][jn][0]))));
                    acc[mt][jn][1] = __fadd_rn(acc[mt][jn][1], __fmul_rn(__fmul_rn(__fmul_rn(rdf(__high2bfloat16(xp)), rs0), gm.y), 1.f / (1.f + expf(-logit[mt][jn][1]))));
                }
                const int tr1 = tr0 + 8;
                if (tr1 < n) {
                    const float rs1 = rs[tr1 * c + stream];
                    const __nv_bfloat162 xp = *reinterpret_cast<const __nv_bfloat162 *>(residual + (int64_t(tr1) * c + stream) * h + col);
                    acc[mt][jn][2] = __fadd_rn(acc[mt][jn][2], __fmul_rn(__fmul_rn(__fmul_rn(rdf(__low2bfloat16(xp)), rs1), gm.x), 1.f / (1.f + expf(-logit[mt][jn][2]))));
                    acc[mt][jn][3] = __fadd_rn(acc[mt][jn][3], __fmul_rn(__fmul_rn(__fmul_rn(rdf(__high2bfloat16(xp)), rs1), gm.y), 1.f / (1.f + expf(-logit[mt][jn][3]))));
                }
            }
        }
    }
    const float inv_c = 1.f / float(c);
    auto write2 = [&](int tr, int col, float v0, float v1) {
        if (tr >= n) return;
        const int64_t dst = int64_t(tr) * h + col;
        if (outh) {
            const __half2 h2 = __halves2half2(__float2half_rn(v0 * inv_c), __float2half_rn(v1 * inv_c));
            *reinterpret_cast<__half2 *>(outh + dst) = h2;
        }
        if (outb) {
            const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16_rn(v0 * inv_c), __float2bfloat16_rn(v1 * inv_c));
            *reinterpret_cast<__nv_bfloat162 *>(outb + dst) = b2;
        }
    };
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int tr0 = t0 + warp_t * 32 + mt * 16 + gr, col = c0 + warp_h * 16 + jn * 8 + tq;
            write2(tr0, col, acc[mt][jn][0], acc[mt][jn][1]);
            write2(tr0 + 8, col, acc[mt][jn][2], acc[mt][jn][3]);
        }
#else
    (void)up_w; (void)lowh; (void)residual; (void)rs; (void)gamma; (void)h; (void)c; (void)lr; (void)n; (void)outh; (void)outb;
#endif
}
__global__ void low_bf16_k(float * x, __nv_bfloat16 * xb, int count, int c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { const float v = x[i] / c; const float y = v / (1.f + expf(-v)); x[i] = y; xb[i] = __float2bfloat16_rn(y); }
}
// the stacked down + inject GEMM's rows [tokens][ld] split: low_k then the FP16 conversion on the first `low` columns
// (the up projection's input), the next `streams` columns are the inject values
__global__ void low_split_h_k(const float * y, int ld, int low, int streams, __half * lowh, float * inject, int count, int c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int t = i / ld, j = i % ld; const float v = y[i];
    if (j < low) { const float x = v / c; lowh[t * low + j] = __float2half_rn(x / (1.f + expf(-x))); }
    else if (j < low + streams) inject[t * streams + j - low] = v;
}
__global__ void low_k(float * x, int count, int c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { const float v = x[i] / c; x[i] = v / (1.f + expf(-v)); }
}
__global__ void mix_k(const float * norm, const float * logits, float * out, __half * outh, int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int token = i / h, j = i % h;
    float sum = 0.f;
    for (int stream = 0; stream < c; ++stream) {
        const int64_t at = (int64_t(token) * c + stream) * h + j;
        const float gate = 1.f / (1.f + expf(-logits[at]));
        sum = __fadd_rn(sum, __fmul_rn(norm[at], gate));
    }
    const float v = sum / c; out[i] = v; if (outh) outh[i] = __float2half_rn(v);
}
__global__ void combine_k(const float * residual, const float * block, const float * inject, float * out,
                          int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int token = i / (h * c), stream = (i / h) % c, j = i % h;
    const float scatter = hc_scatter(inject[token * c + stream], c);
    out[i] = __fadd_rn(residual[i], __fmul_rn(block[token * h + j], scatter));
}
// combine_k followed by norm_k in one launch (same arithmetic, same order): row = token * c + stream
__global__ void combine_norm_k(const float * residual, const float * block, const float * inject, const float * gamma,
                               float * combined, float * normed, int h, int c, float eps) {
    const int row = blockIdx.x, token = row / c, stream = row % c, tid = threadIdx.x;
    const float scatter = hc_scatter(inject[token * c + stream], c);
    float sum = 0.f;
    for (int j = tid; j < h; j += blockDim.x) {
        const int64_t i = int64_t(row) * h + j;
        const float v = __fadd_rn(residual[i], __fmul_rn(block[int64_t(token) * h + j], scatter));
        combined[i] = v; sum += v * v;
    }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / h + eps);
    for (int j = tid; j < h; j += blockDim.x) {
        const int64_t i = int64_t(row) * h + j;
        normed[i] = __fmul_rn(__fmul_rn(combined[i], inv), gamma[stream * h + j]);
    }
}
// combine_k followed by norm_bf16_k in one launch (out of place): the combined row stays in registers (kNormKept per thread)
// for its norm, the same values, sums and order as the two kernels
__global__ void combine_norm_bf16_k(const float * residual, const float * block, const float * inject, const float * gamma,
                                    float * combined, float * normed, __nv_bfloat16 * normb, __half * normh, int h, int c, float eps) {
    const int row = blockIdx.x, token = row / c, stream = row % c, tid = threadIdx.x, nt = blockDim.x;
    const float scatter = hc_scatter(inject[token * c + stream], c);
    float kv[kNormKept], gv[kNormKept];  // gamma is loaded with the row (its latency overlaps the reduction)
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) {
        const int j = tid + nt * k;
        kv[k] = j < h ? __fadd_rn(residual[int64_t(row) * h + j], __fmul_rn(block[int64_t(token) * h + j], scatter)) : 0.f;
        gv[k] = j < h ? gamma[stream * h + j] : 0.f;
    }
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) if (tid + nt * k < h) { combined[int64_t(row) * h + tid + nt * k] = kv[k]; sum += kv[k] * kv[k]; }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride >= 32; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid < 32) {
        float ws = partial[tid];
        for (int d = 16; d; d >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, d);
        if (!tid) partial[0] = ws;
    }
    __syncthreads();
    const float inv = rsqrtf(partial[0] / h + eps);
#pragma unroll
    for (int k = 0; k < kNormKept; ++k) {
        const int j = tid + nt * k;
        if (j < h) {
            const float v = __fmul_rn(__fmul_rn(kv[k], inv), gv[k]);
            normed[int64_t(row) * h + j] = v; norm_images(normb, normh, int64_t(row) * h + j, v);
        }
    }
}
__global__ void ple_gate_k(const float * key, const float * query, float * gates, int h) {
    const int row = blockIdx.x, tid = threadIdx.x;
    float sum = 0.f;
    for (int j = tid; j < h; j += blockDim.x) {
        const int64_t at = int64_t(row) * h + j;
        sum += key[at] * query[at];
    }
    __shared__ float reduce[256]; reduce[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) reduce[tid] += reduce[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        const float score = reduce[0] / sqrtf(float(h));
        const float magnitude = sqrtf(fmaxf(fabsf(score), 1e-6f));
        const float signed_root = score > 0.f ? magnitude : score < 0.f ? -magnitude : 0.f;
        gates[row] = 1.f / (1.f + expf(-signed_root));
    }
}
__global__ void ple_broadcast_k(const float * value, const float * gates, float * out, int h, int c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int token = i / (h * c), stream = (i / h) % c;
        out[i] = __fmul_rn(value[token * h + i % h], gates[token * c + stream]);
    }
}
__device__ __forceinline__ float ldf(float v) { return v; }
__device__ __forceinline__ float ldf(__half v) { return __half2float(v); }
// the causal conv (threads [0, channels * n): silu of the taps over history + x) and the next history (the following
// channels * hist threads) in one launch
template<class T> __device__ __forceinline__ float4 ple_load_v4(const T * x, const float * history, int position,
                                                                 int hist, int channels, int c4) {
    if (position < hist) return __ldg(reinterpret_cast<const float4 *>(history + int64_t(position) * channels + c4));
    if constexpr (std::is_same_v<T, __half>) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(x + int64_t(position - hist) * channels + c4));
        const __half2 * h2 = reinterpret_cast<const __half2 *>(&raw);
        const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        return __ldg(reinterpret_cast<const float4 *>(x + int64_t(position - hist) * channels + c4));
    }
}
template<class T, int BT> __global__ void __launch_bounds__(64) ple_conv_hist_v4_t4_k(
    const T * __restrict__ x, const float * __restrict__ history, const float * __restrict__ kernel,
    float * __restrict__ out, float * __restrict__ next, int channels, int n, int nb) {
    const int c4 = (blockIdx.x * 64 + threadIdx.x) * 4;
    if (c4 >= channels) return;
    if (int(blockIdx.y) == nb) {
        for (int k = 0; k < 3; ++k) {
            *reinterpret_cast<float4 *>(next + int64_t(k) * channels + c4) = ple_load_v4(x, history, n + k, 3, channels, c4);
        }
        return;
    }
    const float4 * k4 = reinterpret_cast<const float4 *>(kernel + int64_t(c4) * 4);
    const float4 kr0 = __ldg(&k4[0]), kr1 = __ldg(&k4[1]), kr2 = __ldg(&k4[2]), kr3 = __ldg(&k4[3]);
    const float k00 = kr0.x, k01 = kr0.y, k02 = kr0.z, k03 = kr0.w;
    const float k10 = kr1.x, k11 = kr1.y, k12 = kr1.z, k13 = kr1.w;
    const float k20 = kr2.x, k21 = kr2.y, k22 = kr2.z, k23 = kr2.w;
    const float k30 = kr3.x, k31 = kr3.y, k32 = kr3.z, k33 = kr3.w;
    const int row0 = int(blockIdx.y) * BT;
    float4 v0 = ple_load_v4(x, history, row0 + 0, 3, channels, c4);
    float4 v1 = ple_load_v4(x, history, row0 + 1, 3, channels, c4);
    float4 v2 = ple_load_v4(x, history, row0 + 2, 3, channels, c4);
    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        const int row = row0 + t;
        if (row >= n) break;
        const float4 v3 = ple_load_v4(x, history, row + 3, 3, channels, c4);
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        s.x = __fadd_rn(s.x, __fmul_rn(v0.x, k00)); s.x = __fadd_rn(s.x, __fmul_rn(v1.x, k01)); s.x = __fadd_rn(s.x, __fmul_rn(v2.x, k02)); s.x = __fadd_rn(s.x, __fmul_rn(v3.x, k03));
        s.y = __fadd_rn(s.y, __fmul_rn(v0.y, k10)); s.y = __fadd_rn(s.y, __fmul_rn(v1.y, k11)); s.y = __fadd_rn(s.y, __fmul_rn(v2.y, k12)); s.y = __fadd_rn(s.y, __fmul_rn(v3.y, k13));
        s.z = __fadd_rn(s.z, __fmul_rn(v0.z, k20)); s.z = __fadd_rn(s.z, __fmul_rn(v1.z, k21)); s.z = __fadd_rn(s.z, __fmul_rn(v2.z, k22)); s.z = __fadd_rn(s.z, __fmul_rn(v3.z, k23));
        s.w = __fadd_rn(s.w, __fmul_rn(v0.w, k30)); s.w = __fadd_rn(s.w, __fmul_rn(v1.w, k31)); s.w = __fadd_rn(s.w, __fmul_rn(v2.w, k32)); s.w = __fadd_rn(s.w, __fmul_rn(v3.w, k33));
        *reinterpret_cast<float4 *>(out + int64_t(row) * channels + c4) = make_float4(
            s.x / (1.f + expf(-s.x)), s.y / (1.f + expf(-s.y)),
            s.z / (1.f + expf(-s.z)), s.w / (1.f + expf(-s.w)));
        v0 = v1; v1 = v2; v2 = v3;
    }
}
template<class T> __global__ void ple_conv_hist_v4_k(const T * __restrict__ x, const float * __restrict__ history,
                                                     const float * __restrict__ kernel, float * __restrict__ out,
                                                     float * __restrict__ next, int channels, int n, int taps,
                                                     int dilation, int hist) {
    const int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= channels) return;
    const int row = int(blockIdx.y);
    if (row < n) {
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int tap = 0; tap < taps; ++tap) {
            const float4 v = ple_load_v4(x, history, row + tap * dilation, hist, channels, c4);
            const float * kp = kernel + int64_t(c4) * taps + tap;
            sum.x = __fadd_rn(sum.x, __fmul_rn(v.x, kp[0]));
            sum.y = __fadd_rn(sum.y, __fmul_rn(v.y, kp[taps]));
            sum.z = __fadd_rn(sum.z, __fmul_rn(v.z, kp[2 * taps]));
            sum.w = __fadd_rn(sum.w, __fmul_rn(v.w, kp[3 * taps]));
        }
        *reinterpret_cast<float4 *>(out + int64_t(row) * channels + c4) = make_float4(
            sum.x / (1.f + expf(-sum.x)), sum.y / (1.f + expf(-sum.y)),
            sum.z / (1.f + expf(-sum.z)), sum.w / (1.f + expf(-sum.w)));
        return;
    }
    const int k = row - n;
    *reinterpret_cast<float4 *>(next + int64_t(k) * channels + c4) = ple_load_v4(x, history, n + k, hist, channels, c4);
}
template<class T> __global__ void ple_conv_hist_k(const T * x, const float * history, const float * kernel, float * out, float * next,
                                                  int channels, int n, int taps, int dilation, int hist) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < channels * n) {
        const int token = i / channels, channel = i % channels;
        float sum = 0.f;
        for (int tap = 0; tap < taps; ++tap) {
            const int position = token + tap * dilation;
            const float value = position < hist ? history[int64_t(position) * channels + channel]
                                                : ldf(x[int64_t(position - hist) * channels + channel]);
            sum = __fadd_rn(sum, __fmul_rn(value, kernel[channel * taps + tap]));
        }
        out[i] = sum / (1.f + expf(-sum));
        return;
    }
    const int k = i - channels * n;
    if (k >= hist * channels) return;
    const int position = n + k / channels, channel = k % channels;
    next[k] = position < hist ? history[int64_t(position) * channels + channel]
                              : ldf(x[int64_t(position - hist) * channels + channel]);
}
__global__ void ple_apply_k(const float * hidden, const float * gated, const float * conv, float * out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], conv[i]));
}
__global__ void __launch_bounds__(32) fn_gated_rms_k(const float * __restrict__ x, const float * __restrict__ gate,
                               const float * __restrict__ weight, float * __restrict__ out,
                               int dim, float eps, __half * __restrict__ outh = nullptr) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const int64_t base = int64_t(row) * dim;
    if (dim == 128) {
        float vx[4];
        float squared = 0.f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float xv = __ldg(&x[base + p * 32 + lane]);
            vx[p] = xv;
            squared += xv * xv;
        }
        for (int delta = 16; delta; delta >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, delta);
        const float inv = rsqrtf(squared / 128.f + eps);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = p * 32 + lane;
            const int64_t at = base + i;
            const float v = __fmul_rn(__fmul_rn(__fmul_rn(vx[p], inv), __ldg(&weight[i])), 1.f / (1.f + expf(-__ldg(&gate[at]))));
            out[at] = v; if (outh) outh[at] = __float2half_rn(v);
        }
        return;
    }
    float squared = 0.f;
    for (int i = lane; i < dim; i += 32) squared += x[base + i] * x[base + i];
    for (int delta = 16; delta; delta >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    for (int i = lane; i < dim; i += 32) {
        const int64_t at = base + i;
        const float v = __fmul_rn(__fmul_rn(__fmul_rn(x[at], inv), weight[i]), 1.f / (1.f + expf(-gate[at])));
        out[at] = v; if (outh) outh[at] = __float2half_rn(v);
    }
}
// fn_gated_rms8_k writing the FP16 image of its output (what a conversion of the fp32 output gives) for the next projection
template<class G> __global__ void fn_gated_rms8_h_k(const float * x, const G * gate, const float * weight, __half * out, int rows, int dim, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float squared = 0.f;
    for (int i = lane; i < dim; i += 32) squared += x[int64_t(row) * dim + i] * x[int64_t(row) * dim + i];
    for (int delta = 16; delta; delta >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    for (int i = lane; i < dim; i += 32) {
        const int64_t at = int64_t(row) * dim + i;
        out[at] = __float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(x[at], inv), weight[i]), 1.f / (1.f + expf(-ldf(gate[at])))));
    }
}
// fn_gated_rms_k at 8 rows per block (prefill blocks; the same per-row arithmetic)
__global__ void fn_gated_rms8_k(const float * x, const float * gate, const float * weight, float * out, int rows, int dim, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float squared = 0.f;
    for (int i = lane; i < dim; i += 32) squared += x[int64_t(row) * dim + i] * x[int64_t(row) * dim + i];
    for (int delta = 16; delta; delta >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    for (int i = lane; i < dim; i += 32) {
        const int64_t at = int64_t(row) * dim + i;
        out[at] = __fmul_rn(__fmul_rn(__fmul_rn(x[at], inv), weight[i]), 1.f / (1.f + expf(-gate[at])));
    }
}
__global__ void fn_attention_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v,
                               float * out, int heads, int kvheads, int dim, int pos) {
    const int head = blockIdx.x, token = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int kh = head / (heads / kvheads), count = pos + token + 1;
    const float * query = q + (int64_t(token) * heads + head) * dim;
    extern __shared__ float scores[];
    __shared__ float reduction[128];
    for (int key = warp; key < count; key += 4) {
        float dot = 0.f;
        for (int d = lane; d < dim; d += 32) dot += query[d] * __bfloat162float(k[(int64_t(key) * kvheads + kh) * dim + d]);
        for (int step = 16; step; step >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, step);
        if (!lane) scores[key] = dot / sqrtf(float(dim));
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int key = tid; key < count; key += 128) maximum = fmaxf(maximum, scores[key]);
    reduction[tid] = maximum; __syncthreads();
    for (int step = 64; step; step >>= 1) { if (tid < step) reduction[tid] = fmaxf(reduction[tid], reduction[tid + step]); __syncthreads(); }
    maximum = reduction[0];
    // Every thread must finish reading the maximum before reduction is reused.
    __syncthreads();
    float sum = 0.f;
    for (int key = tid; key < count; key += 128) { scores[key] = expf(scores[key] - maximum); sum += scores[key]; }
    reduction[tid] = sum; __syncthreads();
    for (int step = 64; step; step >>= 1) { if (tid < step) reduction[tid] += reduction[tid + step]; __syncthreads(); }
    const float inv = 1.f / reduction[0];
    for (int d = tid; d < dim; d += 128) {
        float value = 0.f;
        for (int key = 0; key < count; ++key) value += scores[key] * __bfloat162float(v[(int64_t(key) * kvheads + kh) * dim + d]);
        out[(int64_t(token) * heads + head) * dim + d] = value * inv;
    }
}
__global__ void fn_attention_gate_k(float * out, const float * qg, int dim, int count, __half * outh = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = out[i] * (1.f / (1.f + expf(-qg[(int64_t(i) / dim) * 2 * dim + dim + i % dim])));
    out[i] = v; if (outh) outh[i] = __float2half_rn(v);
}
template<class G> __global__ void fn_gated_rms8_mxfp8_k(const float * __restrict__ x, const G * __restrict__ gate,
                                                   const float * __restrict__ weight, int heads, int dim, int n, float eps,
                                                   uint8_t * __restrict__ x8, uint8_t * __restrict__ mx_sx) {
    const int row = int(blockIdx.x) * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int r = row / heads, head = row % heads, cols = heads * dim;
    const int k_tiles = cols >> 7, kb = head * (dim >> 5) + (lane >> 3), lane8 = lane & 7;
    if (r >= n) {
        if (lane8 == 0) mx_sx[mxfp8_swiz_idx(r, kb, k_tiles)] = 127;
        return;
    }
    const int64_t row_off = int64_t(row) * dim;
    const float4 xv = *reinterpret_cast<const float4 *>(x + row_off + lane * 4);
    float squared = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    for (int delta = 16; delta; delta >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, delta);
    const float inv = rsqrtf(squared / dim + eps);
    const float4 wv = *reinterpret_cast<const float4 *>(weight + lane * 4);
    float g0, g1, g2, g3;
    if constexpr (sizeof(G) == 4) {
        const float4 gv = *reinterpret_cast<const float4 *>(gate + row_off + lane * 4);
        g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
    } else {
        const uint2 gp = *reinterpret_cast<const uint2 *>(gate + row_off + lane * 4);
        const __half * hp = reinterpret_cast<const __half *>(&gp);
        g0 = __half2float(hp[0]); g1 = __half2float(hp[1]); g2 = __half2float(hp[2]); g3 = __half2float(hp[3]);
    }
    auto eval = [&](float x_i, float w_i, float g_i) {
        return __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(x_i, inv), w_i), 1.f / (1.f + expf(-g_i)))));
    };
    mxfp8_quant_vec4_store(eval(xv.x, wv.x, g0), eval(xv.y, wv.y, g1), eval(xv.z, wv.z, g2), eval(xv.w, wv.w, g3),
                           r, kb, k_tiles, cols, lane8, x8, mx_sx);
}

__global__ void fn_attention_gate_mxfp8_k(const float * __restrict__ in, const float * __restrict__ qg,
                                          int heads, int dim, int n, uint8_t * __restrict__ x8, uint8_t * __restrict__ mx_sx) {
    const int cols = heads * dim, warps_per_tok = cols >> 7;
    const int warp_id = int(blockIdx.x) * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int r = warp_id / warps_per_tok, c128 = warp_id % warps_per_tok;
    const int k_tiles = cols >> 7, kb = c128 * 4 + (lane >> 3), lane8 = lane & 7;
    if (r >= n) {
        if (lane8 == 0) mx_sx[mxfp8_swiz_idx(r, kb, k_tiles)] = 127;
        return;
    }
    const int col_base = c128 * 128 + lane * 4;
    const int head = col_base / dim, d_in = col_base % dim;
    const float4 iv = *reinterpret_cast<const float4 *>(in + int64_t(r) * cols + col_base);
    const float4 gv = *reinterpret_cast<const float4 *>(qg + (int64_t(r) * heads + head) * (2 * dim) + dim + d_in);
    auto eval = [](float x_i, float g_i) {
        return __half2float(__float2half_rn(x_i * (1.f / (1.f + expf(-g_i)))));
    };
    mxfp8_quant_vec4_store(eval(iv.x, gv.x), eval(iv.y, gv.y), eval(iv.z, gv.z), eval(iv.w, gv.w),
                           r, kb, k_tiles, cols, lane8, x8, mx_sx);
}

__global__ void fn_attention_gate_h_k(const float * in, const float * qg, __half * out, int dim, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2half_rn(in[i] * (1.f / (1.f + expf(-qg[(int64_t(i) / dim) * 2 * dim + dim + i % dim]))));
}
} // namespace

__global__ void fn_swiglu_bf16_h_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
    const float a = __bfloat162float(g[i]); o[i] = __float2half_rn(a / (1.f + expf(-a)) * __bfloat162float(u[i]));
}
// same element arithmetic as fn_swiglu_bf16_h_k, only on the assignments of a grouped-expert pass (slot lists); blockIdx.x
// strides over the slot's rows (a cap x slots grid would launch mostly empty blocks)
template<bool Grouped>
__global__ void fn_swiglu_bf16_h_groups_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, const int * counts,
                                               const int * groups, int capacity, int ff) {
    if constexpr (!Grouped) {
        if (groups[blockIdx.x] < 0) return;
    }
    const int slot = blockIdx.y, n = Grouped ? min(counts[slot], capacity) : capacity;
    for (int col = blockIdx.x; col < n; col += gridDim.x) {
        const int64_t base = int64_t(Grouped ? groups[int64_t(slot) * capacity + col] : col) * ff;
        for (int j = threadIdx.x; j < ff; j += blockDim.x) {
            const int64_t i = base + j;
            const float a = __bfloat162float(g[i]); o[i] = __float2half_rn(__fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), __bfloat162float(u[i])));
        }
    }
}
__global__ void fn_swiglu_f32_k(const float * g, const float * u, float * o, int64_t n, __half * oh = nullptr) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
    const float a = g[i], v = a / (1.f + expf(-a)) * u[i]; o[i] = v; if (oh) oh[i] = __float2half_rn(v);
}
__global__ void fn_moe_combine_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, float * o, int h, int k, int n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= int64_t(n) * h) return;
    const int t = int(i / h), j = int(i % h); float v = 0.f;
    for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
    o[i] = v + sw[t] * sh[i];
}
// fn_moe_combine_k then combine_k in place over the wide rows, one thread per (token, column) for all streams: the expert
// sum is formed once and never stored (the same arithmetic as the two kernels)
// ar / coef (optional, directional ablation): the FFN output loses coef[t] * ar (coef from fn_ablate_moe_coef)
template<class R> __global__ void fn_moe_hc_combine_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw,
                                                      const float * inject, R * wide, int h, int k, int c, int n,
                                                      const float * ar, const float * coef) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= int64_t(n) * h) return;
    const int t = int(i / h), j = int(i % h); float v = 0.f;
    for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
    float fo = v + sw[t] * sh[i];
    if (ar) fo = __fsub_rn(fo, __fmul_rn(coef[t], ar[j]));
    for (int stream = 0; stream < c; ++stream) {
        const float scatter = hc_scatter(inject[t * c + stream], c);
        const int64_t at = (int64_t(t) * c + stream) * h + j;
        wide[at] = wr<R>(__fadd_rn(rdf(wide[at]), __fmul_rn(fo, scatter)));
    }
}
template<class R> __global__ void fn_moe_hc_combine_v8_k(const __nv_bfloat16 * __restrict__ r, const float * __restrict__ w,
                                                         const float * __restrict__ sh, const float * __restrict__ sw,
                                                         const float * __restrict__ inject, R * __restrict__ wide,
                                                         int h, int k, int c, int n) {
    const int n8 = h >> 3;
    const int64_t i8 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i8 >= int64_t(n) * n8) return;
    const int t = int(i8 / n8), j = int(i8 % n8) << 3;
    float v[8] = {};
    for (int e = 0; e < k; ++e) {
        const float we = __ldg(w + t * k + e);
        const uint4 rp = __ldg(reinterpret_cast<const uint4 *>(r + (int64_t(t) * k + e) * h + j));
        const __nv_bfloat162 * r2 = reinterpret_cast<const __nv_bfloat162 *>(&rp);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(r2[q]);
            v[2 * q + 0] += we * f.x;
            v[2 * q + 1] += we * f.y;
        }
    }
    const float swt = __ldg(sw + t);
    const float4 sh0 = __ldg(reinterpret_cast<const float4 *>(sh + int64_t(t) * h + j));
    const float4 sh1 = __ldg(reinterpret_cast<const float4 *>(sh + int64_t(t) * h + j + 4));
    const float fo[8] = {v[0] + swt * sh0.x, v[1] + swt * sh0.y, v[2] + swt * sh0.z, v[3] + swt * sh0.w,
                         v[4] + swt * sh1.x, v[5] + swt * sh1.y, v[6] + swt * sh1.z, v[7] + swt * sh1.w};
    for (int stream = 0; stream < c; ++stream) {
        const float sc = hc_scatter(__ldg(inject + t * c + stream), c);
        const int64_t at = (int64_t(t) * c + stream) * h + j;
        const uint4 wp = *reinterpret_cast<const uint4 *>(wide + at);
        const __nv_bfloat162 * w2 = reinterpret_cast<const __nv_bfloat162 *>(&wp);
        __nv_bfloat16 outb[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(w2[q]);
            outb[2 * q + 0] = wr<R>(__fadd_rn(wf.x, __fmul_rn(fo[2 * q + 0], sc)));
            outb[2 * q + 1] = wr<R>(__fadd_rn(wf.y, __fmul_rn(fo[2 * q + 1], sc)));
        }
        *reinterpret_cast<uint4 *>(wide + at) = *reinterpret_cast<const uint4 *>(outb);
    }
}
template<class R> __global__ void fn_moe_hc_combine_v4_k(const __nv_bfloat16 * __restrict__ r, const float * __restrict__ w,
                                                         const float * __restrict__ sh, const float * __restrict__ sw,
                                                         const float * __restrict__ inject, R * __restrict__ wide,
                                                         int h, int k, int c, int n) {
    const int n4 = h >> 2;
    const int64_t i4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i4 >= int64_t(n) * n4) return;
    const int t = int(i4 / n4), j = int(i4 % n4) << 2;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    for (int e = 0; e < k; ++e) {
        const float we = w[t * k + e];
        const uint2 rp = *reinterpret_cast<const uint2 *>(r + (int64_t(t) * k + e) * h + j);
        const __nv_bfloat16 * rb = reinterpret_cast<const __nv_bfloat16 *>(&rp);
        v0 += we * __bfloat162float(rb[0]);
        v1 += we * __bfloat162float(rb[1]);
        v2 += we * __bfloat162float(rb[2]);
        v3 += we * __bfloat162float(rb[3]);
    }
    const float swt = sw[t];
    const float4 sh4 = *reinterpret_cast<const float4 *>(sh + int64_t(t) * h + j);
    const float fo0 = v0 + swt * sh4.x, fo1 = v1 + swt * sh4.y, fo2 = v2 + swt * sh4.z, fo3 = v3 + swt * sh4.w;
    for (int stream = 0; stream < c; ++stream) {
        const float sc = hc_scatter(inject[t * c + stream], c);
        const int64_t at = (int64_t(t) * c + stream) * h + j;
        if constexpr (std::is_same_v<R, float>) {
            float4 w4 = *reinterpret_cast<const float4 *>(wide + at);
            w4.x = __fadd_rn(w4.x, __fmul_rn(fo0, sc));
            w4.y = __fadd_rn(w4.y, __fmul_rn(fo1, sc));
            w4.z = __fadd_rn(w4.z, __fmul_rn(fo2, sc));
            w4.w = __fadd_rn(w4.w, __fmul_rn(fo3, sc));
            *reinterpret_cast<float4 *>(wide + at) = w4;
        } else {
            const uint2 wp = *reinterpret_cast<const uint2 *>(wide + at);
            const __nv_bfloat16 * wb = reinterpret_cast<const __nv_bfloat16 *>(&wp);
            const __nv_bfloat16 outb[4] = {
                wr<R>(__fadd_rn(rdf(wb[0]), __fmul_rn(fo0, sc))),
                wr<R>(__fadd_rn(rdf(wb[1]), __fmul_rn(fo1, sc))),
                wr<R>(__fadd_rn(rdf(wb[2]), __fmul_rn(fo2, sc))),
                wr<R>(__fadd_rn(rdf(wb[3]), __fmul_rn(fo3, sc)))
            };
            *reinterpret_cast<uint2 *>(wide + at) = *reinterpret_cast<const uint2 *>(outb);
        }
    }
}
// gridDim.y splits the columns: block (b, k) covers vectors [k*span, (k+1)*span) and writes part[k][row] (or y when
// gridDim.y == 1); fn_gemv_sum_k then adds the partials in a fixed order (deterministic).
__global__ void fn_gemv_bf16_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    const int nv = cols / 8, span = (nv + gridDim.y - 1) / gridDim.y, v0 = blockIdx.y * span, v1 = min(nv, v0 + span);
    float sum = 0.f;
    for (int v = v0 + lane; v < v1; v += 32) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        const float4 xa = reinterpret_cast<const float4 *>(x)[2 * v], xb = reinterpret_cast<const float4 *>(x)[2 * v + 1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += __bfloat162float(wv[k]) * __bfloat162float(__float2bfloat16_rn(xs[k]));
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (!lane) y[int64_t(blockIdx.y) * rows + row] = sum;
}
__global__ void fn_gemv_sum_k(const float * part, float * y, int rows, int splits) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= rows) return;
    float t = 0.f; for (int k = 0; k < splits; ++k) t += part[int64_t(k) * rows + r]; y[r] = t;
}
// Split-K attention (flash decoding): block (head, token, split) scores keys [split*chunk, ...) with 8 warps, lanes over
// dims (dim <= 256, multiple of 32); partials (max, sum, acc[dim]) are merged by fn_attention_merge_k.
__device__ __forceinline__ void attention_split_body(const float * query, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                                                     int kh, int kvheads, int dim, int count, int split, int chunk) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int begin = split * chunk, end = min(count, begin + chunk);
    extern __shared__ float sm[];  // scores[chunk] then acc[8][dim]
    float * scores = sm; float * acc = sm + chunk;
    __shared__ float red[8];
    if (begin >= end) { if (!tid) { out[dim] = -INFINITY; out[dim + 1] = 0.f; } return; }
    const float scale = 1.f / sqrtf(float(dim));
    for (int key = begin + warp; key < end; key += 8) {
        float dot = 0.f;
        const __nv_bfloat16 * kr = k + (int64_t(key) * kvheads + kh) * dim;
        for (int d = lane; d < dim; d += 32) dot += query[d] * __bfloat162float(kr[d]);
        for (int st = 16; st; st >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, st);
        if (!lane) scores[key - begin] = dot * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int i = tid; i < end - begin; i += blockDim.x) m = fmaxf(m, scores[i]);
    for (int st = 16; st; st >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, st));
    if (!lane) red[warp] = m;
    __syncthreads();
    m = red[0]; for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float l = 0.f;
    for (int i = tid; i < end - begin; i += blockDim.x) { const float e = expf(scores[i] - m); scores[i] = e; l += e; }
    for (int st = 16; st; st >>= 1) l += __shfl_xor_sync(0xffffffffu, l, st);
    if (!lane) red[warp] = l;
    __syncthreads();
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int per = dim / 32;
    for (int key = begin + warp; key < end; key += 8) {
        const float w = scores[key - begin]; const __nv_bfloat16 * vr = v + (int64_t(key) * kvheads + kh) * dim;
        for (int j = 0; j < per; ++j) a[j] += w * __bfloat162float(vr[lane + 32 * j]);
    }
    for (int j = 0; j < per; ++j) acc[warp * dim + lane + 32 * j] = a[j];
    __syncthreads();
    for (int d = tid; d < dim; d += blockDim.x) { float t = 0.f; for (int w = 0; w < 8; ++w) t += acc[w * dim + d]; out[d] = t; }
    if (!tid) { float t = 0.f; for (int w = 0; w < 8; ++w) t += red[w]; out[dim] = m; out[dim + 1] = t; }
}
__global__ void fn_attention_split_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                     int heads, int kvheads, int dim, int pos, int chunk, int splits) {
    const int head = blockIdx.x, token = blockIdx.y, split = blockIdx.z;
    attention_split_body(q + (int64_t(token) * heads + head) * dim, k, v, part + ((int64_t(token) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, pos + token + 1, split, chunk);
}
__global__ void fn_attention_split_dpos_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                          int heads, int kvheads, int dim, const int * d_pos, int chunk, int splits, int tok_off) {
    const int head = blockIdx.x, token = blockIdx.y, split = blockIdx.z;
    attention_split_body(q + (int64_t(token) * heads + head) * dim, k, v, part + ((int64_t(token) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, (*d_pos) + tok_off + token + 1, split, chunk);
}
__device__ __forceinline__ int attn_seq_of(const AttnSeqs & s, int row) {
    int q = 0;
    while (q + 1 < s.count && row >= s.off[q + 1]) ++q;
    return q;
}
// row = a token of the batch; its sequence's K/V and causal count. Splits past a sequence's own count write the empty
// partial (-inf), which the merge skips: the same bits as fn_attention_split_k with that sequence's split count.
__global__ void fn_attention_split_multi_k(const float * q, const AttnSeqs seqs, float * part, int heads, int kvheads, int dim,
                                           int chunk, int splits) {
    const int head = blockIdx.x, row = blockIdx.y, split = blockIdx.z, sq = attn_seq_of(seqs, row);
    const int pos = seqs.d_pos ? seqs.d_pos[sq] : seqs.pos[sq];
    attention_split_body(q + (int64_t(row) * heads + head) * dim, seqs.k[sq], seqs.v[sq], part + ((int64_t(row) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, pos + row - seqs.off[sq] + 1, split, chunk);
}
__global__ void fn_rope_table_multi_k(float2 * tab, const AttnSeqs seqs, int n, int rotary, float theta) {
    const int half = rotary / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * half) return;
    const int row = i / half, pair = i % half, sq = attn_seq_of(seqs, row);
    const double angle = double(seqs.pos[sq] + row - seqs.off[sq]) / pow(double(theta), double(2 * pair) / rotary);
    tab[i] = make_float2(float(cos(angle)), float(sin(angle)));
}
__global__ void fn_attention_merge_k(const float * part, float * out, int heads, int dim, int splits) {
    const int head = blockIdx.x, token = blockIdx.y;
    const float * p = part + (int64_t(token) * heads + head) * splits * (dim + 2);
    float M = -INFINITY; for (int s = 0; s < splits; ++s) M = fmaxf(M, p[s * (dim + 2) + dim]);
    float L = 0.f; for (int s = 0; s < splits; ++s) { const float mm = p[s * (dim + 2) + dim]; if (mm > -INFINITY) L += expf(mm - M) * p[s * (dim + 2) + dim + 1]; }
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float t = 0.f;
        for (int s = 0; s < splits; ++s) { const float mm = p[s * (dim + 2) + dim]; if (mm > -INFINITY) t += expf(mm - M) * p[s * (dim + 2) + d]; }
        out[(int64_t(token) * heads + head) * dim + d] = t / L;
    }
}
template<int T> __global__ void fn_gemv_bf16_multi_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
    for (int v = lane; v < cols / 8; v += 32) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += bf16_to_f32_fast(wv[k]) * f32_round_bf16_fast(xs[k]);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 16; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (!lane) y[int64_t(t) * rows + row] = sum[t];
    }
}
// One block per row (<= 256 threads): the columns spread over several warps instead of one.
template<int T> __global__ void fn_gemv_bf16_few_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int64_t ldy) {
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as before)
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += bf16_to_f32_fast(wv[k]) * f32_round_bf16_fast(xs[k]);
        }
    }
    __shared__ float part[T][8];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 16; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (!lane) part[t][warp] = sum[t];
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float r = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) r += part[threadIdx.x][k];
        y[int64_t(threadIdx.x) * ldy + row] = r;
    }
}
__global__ void fn_round_bf16_k(const float * x, __nv_bfloat16 * xb, int64_t n) {
    const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *reinterpret_cast<const float4 *>(x + i);
        xb[i] = __float2bfloat16_rn(v.x); xb[i + 1] = __float2bfloat16_rn(v.y); xb[i + 2] = __float2bfloat16_rn(v.z); xb[i + 3] = __float2bfloat16_rn(v.w);
    } else for (int64_t j = i; j < n; ++j) xb[j] = __float2bfloat16_rn(x[j]);
}
// Short rows (<= 512 columns): 8 lanes per row, 4 rows per warp, so each lane keeps several loads in flight.
// tokens > T: blockIdx.x is the token tile (tiles of one row block run together, weights from L2), blockIdx.y the row
// block; each (row, token) sum is the same as with one launch per T tokens
template<int T> __global__ void fn_gemv_bf16_short_k(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens = T) {
    const bool tiled = tokens > T;
    const int rb = tiled ? blockIdx.y : blockIdx.x, t0 = tiled ? int(blockIdx.x) * T : 0;
    const int row = (rb * blockDim.x + threadIdx.x) / 8, sub = threadIdx.x & 7;
    const bool live = row < rows;
    x += int64_t(t0) * cols; y += int64_t(t0) * rows;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(live ? row : 0) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
    for (int v = sub; live && v < cols / 8; v += 8) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(min(t, tokens - 1 - t0)) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(min(t, tokens - 1 - t0)) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += bf16_to_f32_fast(wv[k]) * f32_round_bf16_fast(xs[k]);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 4; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (live && !sub && t0 + t < tokens) y[int64_t(t) * rows + row] = sum[t];
    }
}
// DFlash2 target features: token t's residual [c][h] (stream-major) averaged over the c streams, BF16, row t at y + t * ys
template <typename T>
__global__ void hc_mean_bf16_k(const T * x, int n, int c, int h, __nv_bfloat16 * y, int64_t ys) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(n) * h) return;
    const int64_t t = i / h, d = i % h;
    float s = 0.f;
    for (int k = 0; k < c; ++k) s += float(x[(t * c + k) * h + d]);
    y[t * ys + d] = __float2bfloat16_rn(s / float(c));
}
void hc_mean_bf16(const float * x, int n, int c, int h, __nv_bfloat16 * y, int64_t y_stride, cudaStream_t s) {
    const int64_t count = int64_t(n) * h;
    if (count) hc_mean_bf16_k<<<unsigned((count + 255) / 256), 256, 0, s>>>(x, n, c, h, y, y_stride);
}
void hc_mean_bf16(const __nv_bfloat16 * x, int n, int c, int h, __nv_bfloat16 * y, int64_t y_stride, cudaStream_t s) {
    const int64_t count = int64_t(n) * h;
    if (count) hc_mean_bf16_k<<<unsigned((count + 255) / 256), 256, 0, s>>>(x, n, c, h, y, y_stride);
}
void hc_init(const float * embedding, float * residual, int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!embedding || !residual) throw std::invalid_argument("HC init: null pointer");
    const int count = h * c * n;
    init_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(embedding, residual, h, c, count);
}
void hc_combine_norm(const float * residual, const float * block, const float * inject, const float * gamma, float * combined, float * normed,
                     int h, int c, int n, float eps, cudaStream_t s) {
    shape(h, c, n);
    if (!residual || !block || !inject || !gamma || !combined || !normed || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC combine+norm: invalid pointer or epsilon");
    combine_norm_k<<<c * n, 256, 0, s>>>(residual, block, inject, gamma, combined, normed, h, c, eps);
}
void hc_combine_norm_bf16(const float * residual, const float * block, const float * inject, const float * gamma, float * combined,
                          float * normed, __nv_bfloat16 * normb, int h, int c, int n, float eps, cudaStream_t s, __half * normh) {
    shape(h, c, n);
    if (!residual || !block || !inject || !gamma || !combined || !normed || (!normb && !normh) || combined == residual || !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("HC combine+norm (BF16 image): invalid pointer or epsilon");
    if (h > kNormKept * 256) {
        hc_combine(residual, block, inject, combined, h, c, n, s);
        hc_norm_bf16(combined, gamma, normed, normb, h, c, n, eps, s, normh);
        return;
    }
    combine_norm_bf16_k<<<c * n, 256, 0, s>>>(residual, block, inject, gamma, combined, normed, normb, normh, h, c, eps);
}
void hc_norm(const float * x, const float * gamma, float * out, int h, int c, int n, float eps, cudaStream_t s) {
    shape(h, c, n);
    if (!x || !gamma || !out || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm: invalid pointer or epsilon");
    norm_k<<<c * n, 256, 0, s>>>(x, gamma, out, h, c, eps);
}
void hc_norm_bf16(const float * x, const float * gamma, float * out, __nv_bfloat16 * outb, int h, int c, int n, float eps, cudaStream_t s, __half * outh) {
    shape(h, c, n);
    if (!x || !gamma || !out || (!outb && !outh) || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm: invalid pointer or epsilon");
    norm_bf16_k<<<c * n, 256, 0, s>>>(x, gamma, out, outb, outh, h, c, eps);
}
void wide_unpack(const __nv_bfloat16 * x, float * y, int64_t count, cudaStream_t s) {
    if (!x || !y || count <= 0) throw std::invalid_argument("wide unpack: invalid shape or pointer");
    tqllm_cuda::common::bf16_to_f32(x, y, count, s);
}
void wide_pack(const float * x, __nv_bfloat16 * y, int64_t count, cudaStream_t s) {
    if (!x || !y || count <= 0) throw std::invalid_argument("wide pack: invalid shape or pointer");
    tqllm_cuda::common::f32_to_bf16(x, y, count, s);
}
void hc_mix_rs(const float * x, const float * rs, const float * gamma, const float * logits, float * out, int h, int c, int n, cudaStream_t s, __half * outh) {
    shape(h, c, n);
    if (!x || !rs || !gamma || !logits || !out) throw std::invalid_argument("HC mix (rs): null pointer");
    const int count = h * n;
    mix_rs_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(x, rs, gamma, logits, out, h, c, count, outh);
}
template<class R> static void mix_rs_h_run(const R * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c, int n,
                                           cudaStream_t s, __half * outh, __nv_bfloat16 * outb) {
    shape(h, c, n);
    if (!x || !rs || !gamma || !logits || (!out && !outh && !outb)) throw std::invalid_argument("HC mix (rs, fp16 logits): null pointer");
    if ((h & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 7) == 0 &&
        (!std::is_same_v<R, float> || (reinterpret_cast<uintptr_t>(x) & 15) == 0) &&
        (reinterpret_cast<uintptr_t>(logits) & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(gamma) & 15) == 0 && (!out || (reinterpret_cast<uintptr_t>(out) & 15) == 0) &&
        (!outh || (reinterpret_cast<uintptr_t>(outh) & 7) == 0) && (!outb || (reinterpret_cast<uintptr_t>(outb) & 7) == 0)) {
        const int count4 = (h >> 2) * n;
        mix_rs_h_v4_k<<<(int64_t(count4) + 255) / 256, 256, 0, s>>>(x, rs, gamma, logits, out, h, c, count4, outh, outb);
        return;
    }
    const int count = h * n;
    mix_rs_h_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(x, rs, gamma, logits, out, h, c, count, outh, outb);
}
void hc_mix_rs_h(const float * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c, int n, cudaStream_t s,
                 __half * outh, __nv_bfloat16 * outb) { mix_rs_h_run(x, rs, gamma, logits, out, h, c, n, s, outh, outb); }
void hc_mix_rs_h(const __nv_bfloat16 * x, const float * rs, const float * gamma, const __half * logits, float * out, int h, int c, int n, cudaStream_t s,
                 __half * outh, __nv_bfloat16 * outb) { mix_rs_h_run(x, rs, gamma, logits, out, h, c, n, s, outh, outb); }
void hc_up_mix_rs_h(const __half * up_w, const __half * lowh, const __nv_bfloat16 * residual, const float * rs, const float * gamma,
                    int h, int c, int lr, int n, __half * outh, __nv_bfloat16 * outb, cudaStream_t s) {
    shape(h, c, n);
    if (!up_w || !lowh || !residual || !rs || !gamma || (!outh && !outb) || (h % 64) || lr <= 0 || (lr % 16) || lr > 256)
        throw std::invalid_argument("HC up+mix (rs, fp16): invalid shape or pointer");
    static const bool mma_ok = [] { int dev = 0, ma = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && ma >= 8; }();
    if (mma_ok) {
        hc_up_mix_rs_h_mma_k<<<dim3(unsigned(h / 64), unsigned((n + 63) / 64)), 256, 49152, s>>>(
            up_w, lowh, residual, rs, gamma, h, c, lr, n, outh, outb);
        return;
    }
    hc_up_mix_rs_h_k<<<dim3(unsigned(h / 64), unsigned((n + 31) / 32)), 256, 0, s>>>(
        up_w, lowh, residual, rs, gamma, h, c, lr, n, outh, outb);
}
void hc_low_silu_bf16(float * x, __nv_bfloat16 * xb, int count, int c, cudaStream_t s) {
    if (!x || !xb || count <= 0 || c <= 0) throw std::invalid_argument("HC low-rank: invalid shape or pointer");
    low_bf16_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(x, xb, count, c);
}
void hc_low_split_h(const float * y, int ld, int low, int streams, __half * lowh, float * inject, int n, cudaStream_t s) {
    if (!y || !lowh || !inject || n <= 0 || low <= 0 || streams <= 0 || ld < low + streams) throw std::invalid_argument("HC low split: invalid shape or pointer");
    const int count = n * ld;
    low_split_h_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(y, ld, low, streams, lowh, inject, count, streams);
}
void hc_low_silu(float * x, int count, int c, cudaStream_t s) {
    if (!x || count <= 0 || c <= 0) throw std::invalid_argument("HC low-rank: invalid shape or pointer");
    low_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(x, count, c);
}
void hc_mix(const float * norm, const float * logits, float * out, int h, int c, int n, cudaStream_t s, __half * outh) {
    shape(h, c, n);
    if (!norm || !logits || !out) throw std::invalid_argument("HC mix: null pointer");
    const int count = h * n;
    mix_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(norm, logits, out, outh, h, c, count);
}
void hc_combine(const float * residual, const float * block, const float * inject, float * out,
                 int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!residual || !block || !inject || !out) throw std::invalid_argument("HC combine: null pointer");
    const int count = h * c * n;
    combine_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(residual, block, inject, out, h, c, count);
}
void ple_gate(const float * key, const float * query, float * gates, int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!key || !query || !gates) throw std::invalid_argument("PLE gate: null pointer");
    ple_gate_k<<<c * n, 256, 0, s>>>(key, query, gates, h);
}
void ple_broadcast(const float * value, const float * gates, float * out, int h, int c, int n, cudaStream_t s) {
    shape(h, c, n);
    if (!value || !gates || !out) throw std::invalid_argument("PLE broadcast: null pointer");
    const int count = h * c * n;
    ple_broadcast_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(value, gates, out, h, c, count);
}
void ple_conv(const float * x, const float * history, const float * kernel, float * out, float * next,
               int channels, int n, int taps, int dilation, cudaStream_t s) {
    const int64_t hist64 = (int64_t(taps) - 1) * dilation;
    if (channels <= 0 || n <= 0 || taps < 2 || dilation <= 0 || hist64 > std::numeric_limits<int>::max() ||
        hist64 * channels > std::numeric_limits<int>::max() || int64_t(channels) * n > std::numeric_limits<int>::max() ||
        int64_t(channels) * taps > std::numeric_limits<int>::max() || hist64 + n > std::numeric_limits<int>::max() ||
        !x || !history || !kernel || !out || !next || next == history || next == x || next == kernel ||
        next == out || out == x || out == history || out == kernel)
        throw std::invalid_argument("PLE convolution: invalid shape, pointer or aliased history");
    const int hist = int(hist64);
    if (int64_t(channels) * (n + hist64) > std::numeric_limits<int>::max()) throw std::invalid_argument("convolution: too many rows for one launch");
    if ((channels & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15) == 0 && (reinterpret_cast<uintptr_t>(history) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15) == 0 && (reinterpret_cast<uintptr_t>(next) & 15) == 0) {
        if (taps == 4 && dilation == 1) {
            constexpr int kBt = 16;
            const int nb = (n + kBt - 1) / kBt;
            if (nb + 1 <= 65535) {
                ple_conv_hist_v4_t4_k<float, kBt><<<dim3(unsigned((channels / 4 + 63) / 64), unsigned(nb + 1)), 64, 0, s>>>(
                    x, history, kernel, out, next, channels, n, nb);
                return;
            }
        }
        if (n + hist <= 65535) {
            ple_conv_hist_v4_k<<<dim3(unsigned((channels / 4 + 255) / 256), unsigned(n + hist)), 256, 0, s>>>(x, history, kernel, out, next, channels, n, taps, dilation, hist);
            return;
        }
    }
    ple_conv_hist_k<<<(int64_t(channels) * (n + hist) + 255) / 256, 256, 0, s>>>(x, history, kernel, out, next, channels, n, taps, dilation, hist);
}
void ple_conv(const __half * x, const float * history, const float * kernel, float * out, float * next,
               int channels, int n, int taps, int dilation, cudaStream_t s) {
    const int64_t hist64 = (int64_t(taps) - 1) * dilation;
    if (channels <= 0 || n <= 0 || taps < 2 || dilation <= 0 || hist64 * channels > std::numeric_limits<int>::max() ||
        int64_t(channels) * n > std::numeric_limits<int>::max() || !x || !history || !kernel || !out || !next || next == history ||
        static_cast<const void *>(next) == x || next == kernel || next == out || static_cast<const void *>(out) == x || out == history || out == kernel)
        throw std::invalid_argument("convolution (fp16 input): invalid shape, pointer or aliased history");
    const int hist = int(hist64);
    if (int64_t(channels) * (n + hist64) > std::numeric_limits<int>::max()) throw std::invalid_argument("convolution: too many rows for one launch");
    if ((channels & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 7) == 0 && (reinterpret_cast<uintptr_t>(history) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15) == 0 && (reinterpret_cast<uintptr_t>(next) & 15) == 0) {
        if (taps == 4 && dilation == 1) {
            constexpr int kBt = 16;
            const int nb = (n + kBt - 1) / kBt;
            if (nb + 1 <= 65535) {
                ple_conv_hist_v4_t4_k<__half, kBt><<<dim3(unsigned((channels / 4 + 63) / 64), unsigned(nb + 1)), 64, 0, s>>>(
                    x, history, kernel, out, next, channels, n, nb);
                return;
            }
        }
        if (n + hist <= 65535) {
            ple_conv_hist_v4_k<<<dim3(unsigned((channels / 4 + 255) / 256), unsigned(n + hist)), 256, 0, s>>>(x, history, kernel, out, next, channels, n, taps, dilation, hist);
            return;
        }
    }
    ple_conv_hist_k<<<(int64_t(channels) * (n + hist) + 255) / 256, 256, 0, s>>>(x, history, kernel, out, next, channels, n, taps, dilation, hist);
}
void ple_apply(const float * hidden, const float * gated, const float * conv, float * out, int count, cudaStream_t s) {
    if (count <= 0 || !hidden || !gated || !conv || !out) throw std::invalid_argument("PLE apply: invalid shape or pointer");
    ple_apply_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(hidden, gated, conv, out, count);
}
void fn_gated_rms(const float * x, const float * gate, const float * weight, float * out,
                  int heads, int dim, int n, float eps, cudaStream_t s, __half * out_h) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !std::isfinite(eps) || eps <= 0.f || !x || !gate || !weight || !out || out == weight)
        throw std::invalid_argument("Flash-Next gated RMS: invalid shape, pointer or epsilon");
    if (n >= 64 && !out_h) { fn_gated_rms8_k<<<(heads * n + 7) / 8, 256, 0, s>>>(x, gate, weight, out, heads * n, dim, eps); return; }
    fn_gated_rms_k<<<heads * n, 32, 0, s>>>(x, gate, weight, out, dim, eps, out_h);
}
size_t fn_dense_attention_workspace(int heads, int dim, int n, int pos) {
    if (heads <= 0 || dim <= 0 || n <= 0 || pos < 0 || dim % 32 || dim > 256) return 0;
    const int chunk = 128, max_splits = (pos + n + chunk - 1) / chunk;
    const size_t per_query = size_t(heads) * max_splits * (dim + 2);
    return std::max<size_t>(1, std::min<size_t>(size_t(n), (size_t(64) << 20) / (per_query * sizeof(float)))) * per_query;
}
void fn_dense_attention(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                        int heads, int kvheads, int dim, int n, int pos, cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || heads % kvheads || dim <= 0 || dim > 256 || n <= 0 ||
        pos < 0 || int64_t(pos) + n > (1 << 20) || !q || !k || !v || !out || out == q)
        throw std::invalid_argument("Flash-Next dense attention: invalid shape or context exceeds QSA budget");
    if (dim % 32 == 0 && dim <= 256) {
        // one split size for every row count: a row's attention is then the same bits in a 1-row decode, a verify block
        // and a several-sequence launch (4cfa88939's 32-position splits for n == 1 broke test-attention-multi / qwen4exp-tree)
        const int chunk = 128, max_splits = (pos + n + chunk - 1) / chunk;
        // queries in blocks so the split workspace stays <= 64 MB (each block is the same causal call at pos + b)
        const size_t per_query = size_t(heads) * max_splits * (dim + 2) * sizeof(float);
        const int block = int(std::max<size_t>(1, std::min<size_t>(size_t(n), (size_t(64) << 20) / per_query)));
        float * part = workspace;
        if (!part && cudaMallocAsync(reinterpret_cast<void **>(&part), size_t(block) * per_query, s) != cudaSuccess)
            throw std::runtime_error("Flash-Next attention: workspace allocation failed");
        for (int b = 0; b < n; b += block) {
            const int nb = std::min(block, n - b), splits = (pos + b + nb + chunk - 1) / chunk;
            const float * qb = q + int64_t(b) * heads * dim; float * ob = out + int64_t(b) * heads * dim;
            if (dim == 256 && ((heads / kvheads) % 8) == 0 && ((uintptr_t(k) | uintptr_t(v)) & 15) == 0)
                fn_attention_split_gqa8(qb, k, v, part, heads, kvheads, nb, pos + b, nullptr, chunk, splits, s);
            else if ((heads / kvheads) <= 4 && ((uintptr_t(k) | uintptr_t(v)) & 15) == 0)
                fn_attention_split_gqa(qb, k, v, part, heads, kvheads, dim, nb, pos + b, nullptr, chunk, splits, s);
            else
                fn_attention_split_k<<<dim3(heads, nb, splits), 256, (chunk + 8 * dim) * sizeof(float), s>>>(qb, k, v, part, heads, kvheads, dim, pos + b, chunk, splits);
            fn_attention_merge_k<<<dim3(heads, nb), 128, 0, s>>>(part, ob, heads, dim, splits);
        }
        if (!workspace) cudaFreeAsync(part, s);
        return;
    }
    fn_attention_k<<<dim3(heads, n), 128, (pos + n) * sizeof(float), s>>>(q, k, v, out, heads, kvheads, dim, pos);
}
void fn_dense_attention_dpos(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                             int heads, int kvheads, int dim, int n, const int * d_pos, int max_pos, cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || heads % kvheads || dim <= 0 || dim > 256 || dim % 32 || n <= 0 ||
        !d_pos || max_pos < 0 || !q || !k || !v || !out || out == q || !workspace)
        throw std::invalid_argument("Flash-Next dense attention dpos: invalid shape or workspace");
    const int chunk = 128, splits = (max_pos + n + chunk - 1) / chunk;  // the same for every n (fn_dense_attention)
    const int block = int(std::max<size_t>(1u, fn_dense_attention_workspace(heads, dim, n, max_pos) / (size_t(heads) * splits * (dim + 2))));
    for (int b = 0; b < n; b += block) {
        const int nb = std::min(block, n - b);
        const float * qb = q + int64_t(b) * heads * dim; float * ob = out + int64_t(b) * heads * dim;
        if (dim == 256 && ((heads / kvheads) % 8) == 0 && ((uintptr_t(k) | uintptr_t(v)) & 15) == 0)
            fn_attention_split_gqa8(qb, k, v, workspace, heads, kvheads, nb, 0, d_pos, chunk, splits, s, b);
        else if ((heads / kvheads) <= 4 && ((uintptr_t(k) | uintptr_t(v)) & 15) == 0)
            fn_attention_split_gqa(qb, k, v, workspace, heads, kvheads, dim, nb, 0, d_pos, chunk, splits, s, b);
        else
            fn_attention_split_dpos_k<<<dim3(heads, nb, splits), 256, (chunk + 8 * dim) * sizeof(float), s>>>(qb, k, v, workspace, heads, kvheads, dim, d_pos, chunk, splits, b);
        fn_attention_merge_k<<<dim3(heads, nb), 128, 0, s>>>(workspace, ob, heads, dim, splits);
    }
}
static int attn_seqs_rows(const AttnSeqs & seqs, bool need_kv) {
    int rows = 0;
    if (seqs.count <= 0 || seqs.count > AttnSeqs::kMax) throw std::invalid_argument("Flash-Next attention (multi): 1..32 sequences");
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.off[q] != rows || seqs.n[q] <= 0 || seqs.pos[q] < 0 || int64_t(seqs.pos[q]) + seqs.n[q] > (1 << 20) ||
            (need_kv && (!seqs.k[q] || !seqs.v[q])))
            throw std::invalid_argument("Flash-Next attention (multi): sequences must be contiguous, non-empty, with K/V");
        rows += seqs.n[q];
    }
    return rows;
}
static int attn_seqs_longest(const AttnSeqs & seqs) {
    int longest = 1; for (int q = 0; q < seqs.count; ++q) longest = std::max(longest, seqs.pos[q] + seqs.n[q]); return longest;
}
static int attn_seqs_chunk(const AttnSeqs & seqs, bool exact) { return (exact || attn_seqs_longest(seqs) > 520) ? 128 : 64; }
static int attn_seqs_splits(const AttnSeqs & seqs, bool exact) { const int c = attn_seqs_chunk(seqs, exact); return (attn_seqs_longest(seqs) + c - 1) / c; }
void fn_rope_table_multi(float2 * table, const AttnSeqs & seqs, int rot, float theta, cudaStream_t s) {
    const int n = attn_seqs_rows(seqs, false);
    if (rot < 2 || rot % 2 || !std::isfinite(theta) || theta <= 0.f || !table) throw std::invalid_argument("Flash-Next RoPE table (multi): invalid rotary or pointer");
    if (fn_rope_override_on()) throw std::runtime_error("image prompt: several sequences in one step (its M-RoPE table is its own)");
    fn_rope_table_multi_k<<<(n * (rot / 2) + 255) / 256, 256, 0, s>>>(table, seqs, n, rot, theta);
}
size_t fn_dense_attention_multi_workspace(int heads, int dim, const AttnSeqs & seqs, bool exact) {
    return size_t(attn_seqs_rows(seqs, false)) * heads * attn_seqs_splits(seqs, exact) * (dim + 2);
}
void fn_dense_attention_multi(const float * q, const AttnSeqs & seqs, float * out, int heads, int kvheads, int dim, float * workspace, cudaStream_t s, bool exact) {
    const int n = attn_seqs_rows(seqs, true);
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || heads % kvheads || dim <= 0 || dim > 256 || dim % 32 || n > 65535 ||
        !q || !out || !workspace || out == q)
        throw std::invalid_argument("Flash-Next dense attention (multi): invalid shape or pointer");
    const int chunk = attn_seqs_chunk(seqs, exact), splits = attn_seqs_splits(seqs, exact);
    if (!fn_attention_split_gqa8_multi(q, seqs, workspace, heads, kvheads, dim, n, chunk, splits, s))
        fn_attention_split_multi_k<<<dim3(heads, n, splits), 256, (chunk + 8 * dim) * sizeof(float), s>>>(q, seqs, workspace, heads, kvheads, dim, chunk, splits);
    fn_attention_merge_k<<<dim3(heads, n), 128, 0, s>>>(workspace, out, heads, dim, splits);
}
void fn_attention_gate_h(const float * in, const float * qg, __half * out, int heads, int dim, int n, cudaStream_t s,
                         uint8_t * x8, uint8_t * mx_sx) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n || !in || !qg || (!out && (!x8 || !mx_sx)))
        throw std::invalid_argument("Flash-Next attention gate (fp16): invalid shape or pointer");
    if (x8 && mx_sx && (dim % 128) == 0 && ((heads * dim) % 128) == 0) {
        const int n_pad = ((n + 127) / 128) * 128, warps = n_pad * ((heads * dim) >> 7);
        fn_attention_gate_mxfp8_k<<<(warps + 7) / 8, 256, 0, s>>>(in, qg, heads, dim, n, x8, mx_sx);
        return;
    }
    const int count = heads * dim * n;
    fn_attention_gate_h_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(in, qg, out, dim, count);
}
void fn_gated_rms_h(const float * x, const float * gate, const float * weight, __half * out, int heads, int dim, int n, float eps, cudaStream_t s,
                    uint8_t * x8, uint8_t * mx_sx) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !std::isfinite(eps) || eps <= 0.f || !x || !gate || !weight || (!out && (!x8 || !mx_sx)))
        throw std::invalid_argument("Flash-Next gated RMS (fp16): invalid shape, pointer or epsilon");
    if (x8 && mx_sx && dim == 128 && ((heads * dim) % 128) == 0) {
        const int n_pad = ((n + 127) / 128) * 128;
        fn_gated_rms8_mxfp8_k<<<(heads * n_pad + 7) / 8, 256, 0, s>>>(x, gate, weight, heads, dim, n, eps, x8, mx_sx);
        return;
    }
    fn_gated_rms8_h_k<<<(heads * n + 7) / 8, 256, 0, s>>>(x, gate, weight, out, heads * n, dim, eps);
}
void fn_gated_rms_h(const float * x, const __half * gate, const float * weight, __half * out, int heads, int dim, int n, float eps, cudaStream_t s,
                    uint8_t * x8, uint8_t * mx_sx) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        !std::isfinite(eps) || eps <= 0.f || !x || !gate || !weight || (!out && (!x8 || !mx_sx)))
        throw std::invalid_argument("Flash-Next gated RMS (fp16 gate): invalid shape, pointer or epsilon");
    if (x8 && mx_sx && dim == 128 && ((heads * dim) % 128) == 0) {
        const int n_pad = ((n + 127) / 128) * 128;
        fn_gated_rms8_mxfp8_k<<<(heads * n_pad + 7) / 8, 256, 0, s>>>(x, gate, weight, heads, dim, n, eps, x8, mx_sx);
        return;
    }
    fn_gated_rms8_h_k<<<(heads * n + 7) / 8, 256, 0, s>>>(x, gate, weight, out, heads * n, dim, eps);
}
void fn_attention_gate(float * out, const float * qg, int heads, int dim, int n, cudaStream_t s, __half * out_h) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n || !out || !qg || out == qg)
        throw std::invalid_argument("Flash-Next attention gate: invalid shape or pointer");
    const int count = heads * dim * n;
    fn_attention_gate_k<<<(int64_t(count) + 255) / 256, 256, 0, s>>>(out, qg, dim, count, out_h);
}
void fn_swiglu_bf16_h(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, int64_t n, cudaStream_t s) {
    if (n <= 0 || !g || !u || !o) throw std::invalid_argument("Flash-Next swiglu: invalid shape or pointer");
    fn_swiglu_bf16_h_k<<<(n + 255) / 256, 256, 0, s>>>(g, u, o, n);
}
void fn_swiglu_bf16_h_groups(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, const int * counts, const int * groups,
                             int slots, int capacity, int ff, cudaStream_t s) {
    if (slots <= 0 || slots > 65535 || capacity <= 0 || ff <= 0 || !g || !u || !o || !counts || !groups)
        throw std::invalid_argument("Flash-Next grouped swiglu: invalid shape or pointer");
    fn_swiglu_bf16_h_groups_k<true><<<dim3(unsigned(std::min(capacity, 64)), unsigned(slots)), 256, 0, s>>>(g, u, o, counts, groups, capacity, ff);
}
void fn_swiglu_bf16_h_slots(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, const int * slots,
                            int assignments, int ff, cudaStream_t s) {
    if (assignments == 0) return;
    if (assignments < 0 || ff <= 0 || !g || !u || !o || !slots)
        throw std::invalid_argument("Flash-Next slotted swiglu: invalid shape or pointer");
    fn_swiglu_bf16_h_groups_k<false><<<assignments, 256, 0, s>>>(g, u, o, nullptr, slots, assignments, ff);
}
void fn_swiglu_f32(const float * g, const float * u, float * o, int64_t n, cudaStream_t s, __half * o_h) {
    if (n <= 0 || !g || !u || !o) throw std::invalid_argument("Flash-Next swiglu: invalid shape or pointer");
    fn_swiglu_f32_k<<<(n + 255) / 256, 256, 0, s>>>(g, u, o, n, o_h);
}
template<class R> static void moe_hc_combine_run(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject, R * wide,
                                                 int h, int k, int c, int n, cudaStream_t s, const float * ar, const float * coef) {
    if (h <= 0 || k <= 0 || c <= 0 || n <= 0 || !r || !w || !sh || !sw || !inject || !wide) throw std::invalid_argument("Flash-Next moe + hc combine: invalid shape or pointer");
    if (!ar && !std::is_same_v<R, float> && (h & 7) == 0 && (reinterpret_cast<uintptr_t>(r) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(sh) & 15) == 0 && (reinterpret_cast<uintptr_t>(wide) & 15) == 0) {
        fn_moe_hc_combine_v8_k<<<(int64_t(n) * (h >> 3) + 255) / 256, 256, 0, s>>>(r, w, sh, sw, inject, wide, h, k, c, n);
        return;
    }
    if (!ar && (h & 3) == 0 && (reinterpret_cast<uintptr_t>(r) & 7) == 0 && (reinterpret_cast<uintptr_t>(sh) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(wide) & 7) == 0 && (!std::is_same_v<R, float> || (reinterpret_cast<uintptr_t>(wide) & 15) == 0)) {
        fn_moe_hc_combine_v4_k<<<(int64_t(n) * (h >> 2) + 255) / 256, 256, 0, s>>>(r, w, sh, sw, inject, wide, h, k, c, n);
        return;
    }
    fn_moe_hc_combine_k<<<(int64_t(n) * h + 255) / 256, 256, 0, s>>>(r, w, sh, sw, inject, wide, h, k, c, n, ar, coef);
}
void fn_moe_hc_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject, float * wide,
                       int h, int k, int c, int n, cudaStream_t s, const float * ar, const float * coef) { moe_hc_combine_run(r, w, sh, sw, inject, wide, h, k, c, n, s, ar, coef); }
void fn_moe_hc_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject, __nv_bfloat16 * wide,
                       int h, int k, int c, int n, cudaStream_t s, const float * ar, const float * coef) { moe_hc_combine_run(r, w, sh, sw, inject, wide, h, k, c, n, s, ar, coef); }
// Directional ablation (--ablate): one block of 256 threads per row, x -= weight * sum_k (x . d_k) d_k over ndirs
// (1..4) orthonormal directions [ndirs][h]; the dots reduce in a fixed order (deterministic)
template<class R> __global__ void fn_ablate_rows_k(R * x, const float * dir, float weight, int h, int ndirs) {
    R * row = x + int64_t(blockIdx.x) * h;
    float sum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = threadIdx.x; j < h; j += blockDim.x) {
        const float v = rdf(row[j]);
        for (int k = 0; k < ndirs; ++k) sum[k] += v * dir[int64_t(k) * h + j];
    }
    __shared__ float part[4][256];
    __shared__ float coef[4];
    for (int k = 0; k < ndirs; ++k) part[k][threadIdx.x] = sum[k];
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) for (int k = 0; k < ndirs; ++k) part[k][threadIdx.x] += part[k][threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x < ndirs) coef[threadIdx.x] = weight * part[threadIdx.x][0];
    __syncthreads();
    for (int j = threadIdx.x; j < h; j += blockDim.x) {
        float v = rdf(row[j]);
        for (int k = 0; k < ndirs; ++k) v = __fsub_rn(v, __fmul_rn(coef[k], dir[int64_t(k) * h + j]));
        row[j] = wr<R>(v);
    }
}
void fn_ablate_rows(float * x, const float * dir, float weight, int h, int n, cudaStream_t s, int ndirs) {
    if (h <= 0 || n <= 0 || ndirs <= 0 || ndirs > 4 || !x || !dir) throw std::invalid_argument("Flash-Next ablation: invalid shape or pointer");
    fn_ablate_rows_k<<<n, 256, 0, s>>>(x, dir, weight, h, ndirs);
}
void fn_ablate_rows(__nv_bfloat16 * x, const float * dir, float weight, int h, int n, cudaStream_t s, int ndirs) {
    if (h <= 0 || n <= 0 || ndirs <= 0 || ndirs > 4 || !x || !dir) throw std::invalid_argument("Flash-Next ablation: invalid shape or pointer");
    fn_ablate_rows_k<<<n, 256, 0, s>>>(x, dir, weight, h, ndirs);
}
// coef[t] = weight * (fo[t] . dir) with fo[t] the FFN output fn_moe_hc_combine_k forms (same per-column arithmetic)
__global__ void fn_ablate_moe_coef_k(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * dir,
                                     float weight, float * coef, int h, int k) {
    const int t = blockIdx.x;
    float sum = 0.f;
    for (int j = threadIdx.x; j < h; j += blockDim.x) {
        float v = 0.f;
        for (int e = 0; e < k; ++e) v += w[t * k + e] * __bfloat162float(r[(int64_t(t) * k + e) * h + j]);
        sum += (v + sw[t] * sh[int64_t(t) * h + j]) * dir[j];
    }
    __shared__ float part[256];
    part[threadIdx.x] = sum; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) part[threadIdx.x] += part[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x == 0) coef[t] = weight * part[0];
}
void fn_ablate_moe_coef(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * dir, float weight,
                        float * coef, int h, int k, int n, cudaStream_t s) {
    if (h <= 0 || k <= 0 || n <= 0 || !r || !w || !sh || !sw || !dir || !coef) throw std::invalid_argument("Flash-Next ablation coef: invalid shape or pointer");
    fn_ablate_moe_coef_k<<<n, 256, 0, s>>>(r, w, sh, sw, dir, weight, coef, h, k);
}
void fn_moe_combine(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, float * o, int h, int k, int n, cudaStream_t s) {
    if (h <= 0 || k <= 0 || n <= 0 || !r || !w || !sh || !sw || !o) throw std::invalid_argument("Flash-Next moe combine: invalid shape or pointer");
    fn_moe_combine_k<<<(int64_t(n) * h + 255) / 256, 256, 0, s>>>(r, w, sh, sw, o, h, k, n);
}
void fn_gemv_bf16(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols % 8 || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 gemv: invalid shape or pointer");
    const int warps = 8, blocks = (rows + warps - 1) / warps;
    fn_gemv_bf16_k<<<blocks, warps * 32, 0, s>>>(w, x, y, rows, cols);  // column splits measured slower at n=1 (launch cost)
}
// Several row-blocks of bf16 weights against the same few-token input in one launch (router + shared gate of this and
// the next layer). Each row is computed exactly as fn_gemv_bf16_few_k (same threads, same order); outputs go to
// y[s] + t * ld[s] + row.
// the row-block launchers' instantiations live in qwen4exp_gemv_r*.cu (build parallelism)
TQ_GEMV_EXTERN_FEW_SEG;
extern TQ_GEMV_BX(1); extern TQ_GEMV_BX(2); extern TQ_GEMV_BX(4); extern TQ_GEMV_BX(8);
extern TQ_GEMV_INJ(1); extern TQ_GEMV_INJ(2); extern TQ_GEMV_INJ(4); extern TQ_GEMV_INJ(8);
template<int T> __global__ void fn_gemv_bf16_seg_k(GemvSegs g, const float * x, int cols) {
    const SegPick sp = seg_pick<1>(g);
    const int row = int(blockIdx.x) - sp.base_block, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const uint4 * wr = reinterpret_cast<const uint4 *>(sp.w + int64_t(row) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
    for (int v = threadIdx.x; v < cols / 8; v += blockDim.x) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += bf16_to_f32_fast(wv[k]) * f32_round_bf16_fast(xs[k]);
        }
    }
    __shared__ float part[T][8];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 16; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (!lane) part[t][warp] = sum[t];
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float r = 0.f;
        for (int k = 0; k < int(blockDim.x / 32); ++k) r += part[threadIdx.x][k];
        sp.y[int64_t(threadIdx.x) * sp.ld + row] = r;
    }
}
// up to 8 tokens per launch: a verify block (5 drafts + 1) reads each weight row once (with chunks of 4 it read it twice);
// each token's sum keeps its order, so the output does not depend on how the tokens are grouped
template <template <int> class K, class... A> static void bf16_by_tokens(int k, A... a) {
    switch (k) {
    case 1: K<1>::go(a...); break; case 2: K<2>::go(a...); break; case 3: K<3>::go(a...); break; case 4: K<4>::go(a...); break;
    case 5: K<5>::go(a...); break; case 6: K<6>::go(a...); break; case 7: K<7>::go(a...); break; default: K<8>::go(a...); break;
    }
}
template <int T> struct FewL { static void go(unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int64_t ldy) {
    fn_gemv_bf16_few_k<T><<<g, thr, 0, s>>>(w, x, y, rows, cols, ldy); } };
template <int T> struct ShortL { static void go(unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int64_t) {
    fn_gemv_bf16_short_k<T><<<g, thr, 0, s>>>(w, x, y, rows, cols); } };
template <int T> struct MultiL { static void go(unsigned g, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int64_t) {
    fn_gemv_bf16_multi_k<T><<<g, thr, 0, s>>>(w, x, y, rows, cols); } };
// the R a block-per-row launch takes: R rows per block read x once per R rows, so the grid shrinks R-fold; the GPU still
// needs blocks in flight, and T tokens per launch give every thread T times the work, so the floor drops from 128 blocks
// (1-2 tokens) to 24 (a full verify block). Measured on the 3090 step shapes (PROGRESS_GEMV.md): 320 x 10240 wants R=2
// at T=1-2 and R=8 from T=4 on (1.24 vs 1.51 ms/step), the 1026-row router R=8 at every T, 48-128 row blocks R=2-4.
// That floor is for blocks of 256 threads; narrower blocks (thr) need as many more to keep the same threads in flight: the
// Qwen4-35B router (257 rows, 64 threads) at R=8 left 33 blocks for the 82 SMs of a 3090.
static int gemv_rows_per_block(int blocks_at_one_row, int tokens, int pin, int thr = 256) {
    if (pin > 0) return pin;  // the perf test's A/B: 1 = the old one row per block
    const int need = tokens <= 2 ? 128 : 24 * 256 / thr;
    int r = 8;
    while (r > 1 && (blocks_at_one_row + r - 1) / r < need) r /= 2;
    return r;
}
static int gemv_seg_blocks(const GemvSegs & g, int r) { int b = 0; for (int s = 0; s < g.n; ++s) b += (g.start[s + 1] - g.start[s] + r - 1) / r; return b; }
// the block-per-row launch of one row-block: R rows per block (x read once per R rows) when the grid stays wide enough,
// few_k otherwise; both give the same bits.
static void bf16_few_launch(int k, int rows, int cols, int thr, cudaStream_t s, const __nv_bfloat16 * w, const float * x, float * y, int64_t ldy, int pin) {
    switch (gemv_rows_per_block(rows, k, pin)) {
    case 2: few_rows_by_tokens<2>(k, rows, thr, s, w, x, y, cols, ldy); return;
    case 4: few_rows_by_tokens<4>(k, rows, thr, s, w, x, y, cols, ldy); return;
    case 8: few_rows_by_tokens<8>(k, rows, thr, s, w, x, y, cols, ldy); return;
    case 16: few_rows_by_tokens<16>(k, rows, thr, s, w, x, y, cols, ldy); return;
    default: bf16_by_tokens<FewL>(k, unsigned(rows), thr, s, w, x, y, rows, cols, ldy); return;
    }
}
// more than 8 tokens (several sequences' verify rows): one launch, token tile fastest, instead of one launch per 8
// tokens that re-read every weight row from DRAM; same (row, token) sums. false: the caller keeps its per-8 loop.
static bool bf16_tiles_one_launch(bool few, bool shrt, int tokens, int rows, int cols, int thr, cudaStream_t s, const __nv_bfloat16 * w,
                                  const float * x, float * y, int64_t ldy, int pin) {
    if (tokens <= 8) return false;
    constexpr int T = 8;
    const unsigned tiles = unsigned((tokens + T - 1) / T);
    if (few) {
        // the token tiles add blocks, so a block can take more rows (x, fp32, is re-read once per row block): the
        // largest R that still leaves 24 blocks in flight; cap R <= 8 when thr < 256 so sum[R][8] does not starve
        // occupancy (512 x 2560 has thr = 96 -> R = 16 spills/limits waves on 36-SM GPUs). R does not change the bits.
        int r = pin > 0 ? pin : (thr < 256 ? 8 : 16);
        while (pin <= 0 && r > 1 && int64_t((rows + r - 1) / r) * tiles < 24) r /= 2;
        const unsigned rb = unsigned((rows + r - 1) / r);
        switch (r) {
        case 2: fn_gemv_bf16_tiles_k<2, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        case 4: fn_gemv_bf16_tiles_k<4, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        case 8: fn_gemv_bf16_tiles_k<8, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        case 16: fn_gemv_bf16_tiles_k<16, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        default: fn_gemv_bf16_tiles_k<1, T, true><<<dim3(tiles, rb), thr, 0, s>>>(w, x, y, rows, cols, tokens, ldy); return true;
        }
    }
    if (shrt && ldy == rows) {
        fn_gemv_bf16_short_k<T><<<dim3(tiles, unsigned((rows * 8 + 255) / 256)), 256, 0, s>>>(w, x, y, rows, cols, tokens);
        return true;
    }
    return false;
}
void fn_gemv_bf16_segments(const GemvSegs & g, const float * x, int cols, int tokens, cudaStream_t s, int rpb) {
    if (g.n <= 0 || g.n > kGemvSegs || cols <= 0 || cols % 8 || tokens <= 0 || tokens > 8 || !x) throw std::invalid_argument("bf16 gemv segments: invalid shape");
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    const int total = g.start[g.n];
    const int r = gemv_rows_per_block(total, tokens, rpb, thr);  // one row per block = total blocks
    switch (r) {
    case 2: seg_rows_by_tokens<2>(tokens, gemv_seg_blocks(g, 2), thr, s, g, x, cols); return;
    case 4: seg_rows_by_tokens<4>(tokens, gemv_seg_blocks(g, 4), thr, s, g, x, cols); return;
    case 8: seg_rows_by_tokens<8>(tokens, gemv_seg_blocks(g, 8), thr, s, g, x, cols); return;
    case 16: seg_rows_by_tokens<16>(tokens, gemv_seg_blocks(g, 16), thr, s, g, x, cols); return;
    default: break;
    }
    switch (tokens) {  // up to 8: a verify block (5 drafts + 1) routes in one launch; per-token sums keep their order
    case 1: fn_gemv_bf16_seg_k<1><<<total, thr, 0, s>>>(g, x, cols); break; case 2: fn_gemv_bf16_seg_k<2><<<total, thr, 0, s>>>(g, x, cols); break;
    case 3: fn_gemv_bf16_seg_k<3><<<total, thr, 0, s>>>(g, x, cols); break; case 4: fn_gemv_bf16_seg_k<4><<<total, thr, 0, s>>>(g, x, cols); break;
    case 5: fn_gemv_bf16_seg_k<5><<<total, thr, 0, s>>>(g, x, cols); break; case 6: fn_gemv_bf16_seg_k<6><<<total, thr, 0, s>>>(g, x, cols); break;
    case 7: fn_gemv_bf16_seg_k<7><<<total, thr, 0, s>>>(g, x, cols); break; default: fn_gemv_bf16_seg_k<8><<<total, thr, 0, s>>>(g, x, cols); break;
    }
}
// Top softmax probability of one logit row (1 / sum exp(l - max)) and its argmax (ties -> lower index): the MTP draft
// confidence and token. The sums are those of one 1024-thread block (thread t: x[t], x[t + 1024], ... in order; warp
// butterflies; the 32 warp values in a final butterfly), with warp w of that block run as block w of a 32-block grid:
// three launches over 32 SMs instead of one block that streamed the whole row through one SM. Same bits.
constexpr int kPeakWarps = 32;
static_assert(3 * kPeakWarps == kFnSoftmaxPeakScratch, "fn_softmax_peak scratch: 32 maxima, 32 sums, 32 ids");
__device__ __forceinline__ void peak_take(float & m, uint32_t & bi, float ov, uint32_t oi) {
    if (ov > m || (ov == m && oi < bi)) { m = ov; bi = oi; }
}
__global__ void fn_softmax_peak_max_k(const float * x, int n, float * part) {
    const int lane = threadIdx.x, t = blockIdx.x * 32 + lane;
    float m = -INFINITY; uint32_t bi = 0;
#pragma unroll 8  // loads in flight (the per-thread order of every sum and comparison stays the same)
    for (int i = t; i < n; i += kPeakWarps * 32) peak_take(m, bi, x[i], uint32_t(i));
    for (int d = 16; d; d >>= 1) peak_take(m, bi, __shfl_xor_sync(0xffffffffu, m, d), __shfl_xor_sync(0xffffffffu, bi, d));
    if (!lane) { part[blockIdx.x] = m; reinterpret_cast<uint32_t *>(part + 2 * kPeakWarps)[blockIdx.x] = bi; }
}
__global__ void fn_softmax_peak_sum_k(const float * x, int n, float * part, uint32_t * out_id, const uint32_t * id_map) {
    const int lane = threadIdx.x, t = blockIdx.x * 32 + lane;
    float v = part[lane]; uint32_t vi = reinterpret_cast<const uint32_t *>(part + 2 * kPeakWarps)[lane];
    for (int d = 16; d; d >>= 1) peak_take(v, vi, __shfl_xor_sync(0xffffffffu, v, d), __shfl_xor_sync(0xffffffffu, vi, d));
    if (!blockIdx.x && !lane && out_id) *out_id = id_map ? id_map[vi] : vi;
    const float mx = v;
    float s = 0.f;
#pragma unroll 8
    for (int i = t; i < n; i += kPeakWarps * 32) s += __expf(x[i] - mx);
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (!lane) part[kPeakWarps + blockIdx.x] = s;
}
__global__ void fn_softmax_peak_end_k(const float * part, float * out) {
    float v = part[kPeakWarps + threadIdx.x];
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (!threadIdx.x) *out = 1.f / v;
}
void fn_softmax_peak(const float * x, int n, float * out, cudaStream_t s, uint32_t * out_id, const uint32_t * id_map) {
    if (n <= 0 || !x || !out) throw std::invalid_argument("Flash-Next softmax peak: invalid shape or pointer");
    float * part = out + 1;  // the partials in the caller's buffer (out[1 .. kFnSoftmaxPeakScratch])
    fn_softmax_peak_max_k<<<kPeakWarps, 32, 0, s>>>(x, n, part);
    fn_softmax_peak_sum_k<<<kPeakWarps, 32, 0, s>>>(x, n, part, out_id, id_map);
    fn_softmax_peak_end_k<<<1, 32, 0, s>>>(part, out);
}
// fn_coupled_pick: 32 blocks of one warp over the row (the split of fn_softmax_peak), then one warp over the 32 results
__global__ void fn_coupled_pick_k(const float * x, int n, const float * peak_part, const uint32_t * id_map,
                                  const FnDraftNoise * noise, float * scratch, int pos_step) {
    const FnDraftNoise p = *noise;
    if (!p.on) return;
    const int lane = threadIdx.x, t = blockIdx.x * 32 + lane;
    float mx = peak_part[lane];
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    const uint64_t key = tqllm::gumbel_key(p.seed, p.pos + uint32_t(pos_step));
    float best = -INFINITY; uint32_t bi = 0xffffffffu;
    for (int i = t; i < n; i += kPeakWarps * 32) {
        const float d = (x[i] - mx) * p.inv_temp;
        if (d < p.log_cut) continue;
        const uint32_t tok = id_map ? id_map[i] : uint32_t(i);
        const float u = (float(tqllm::gumbel_bits(key, tok)) + 0.5f) * tqllm::kGumbelUnit;
        peak_take(best, bi, d - logf(-logf(u)), tok);
    }
    for (int d = 16; d; d >>= 1) peak_take(best, bi, __shfl_xor_sync(0xffffffffu, best, d), __shfl_xor_sync(0xffffffffu, bi, d));
    if (!lane) { scratch[blockIdx.x] = best; reinterpret_cast<uint32_t *>(scratch + kPeakWarps)[blockIdx.x] = bi; }
}
__global__ void fn_coupled_pick_end_k(const FnDraftNoise * noise, const float * scratch, uint32_t * out_id) {
    if (!noise->on) return;
    float v = scratch[threadIdx.x]; uint32_t vi = reinterpret_cast<const uint32_t *>(scratch + kPeakWarps)[threadIdx.x];
    for (int d = 16; d; d >>= 1) peak_take(v, vi, __shfl_xor_sync(0xffffffffu, v, d), __shfl_xor_sync(0xffffffffu, vi, d));
    if (!threadIdx.x && vi != 0xffffffffu) *out_id = vi;  // the row maximum is always within the cut, so a token is found
}
static_assert(2 * kPeakWarps == kFnCoupledPickScratch, "fn_coupled_pick scratch: 32 scores, 32 tokens");
void fn_coupled_pick(const float * x, int n, const float * peak_part, uint32_t * out_id, const uint32_t * id_map,
                     const FnDraftNoise * noise, float * scratch, int pos_step, cudaStream_t s) {
    if (n <= 0 || !x || !peak_part || !out_id || !noise || !scratch) throw std::invalid_argument("Flash-Next coupled pick: invalid shape or pointer");
    fn_coupled_pick_k<<<kPeakWarps, 32, 0, s>>>(x, n, peak_part, id_map, noise, scratch, pos_step);
    fn_coupled_pick_end_k<<<1, 32, 0, s>>>(noise, scratch, out_id);
}
void fn_round_bf16(const float * x, __nv_bfloat16 * xb, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    fn_round_bf16_k<<<unsigned((n / 4 + 255) / 256 + 1), 256, 0, s>>>(x, xb, n);
}
// block per row (as many blocks as rows: the whole GPU busy at 512 router rows), every token of the call in registers, so
// each weight is read once per call (the block-per-(row, token) kernel read the matrix once per token; a warp-per-row
// version left the 3090 at 64 blocks: UD decode 125.6 -> 99.4 tok/s)
template <int T> __global__ void __launch_bounds__(256) fn_gemv_f32_k(const float * w, const float * w_extra, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy) {
    __shared__ float red[8][T]; const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * wr = r < rows ? w + int64_t(r) * cols : w_extra; float acc[T] = {};
    if (cols == 2048) {
        const float4 * wr4 = reinterpret_cast<const float4 *>(wr);
        const float4 w0 = __ldg(wr4 + tid), w1 = __ldg(wr4 + tid + 256);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tokens) {
                const float4 * xp = reinterpret_cast<const float4 *>(x + int64_t(t) * cols);
                const float4 x0 = __ldg(xp + tid);
                acc[t] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w;
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tokens) {
                const float4 * xp = reinterpret_cast<const float4 *>(x + int64_t(t) * cols);
                const float4 x1 = __ldg(xp + tid + 256);
                acc[t] += w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
            }
        }
    } else if ((cols & 3) == 0) { const float4 * wr4 = reinterpret_cast<const float4 *>(wr);
        for (int c = tid, c4 = cols >> 2; c < c4; c += 256) { const float4 wv = __ldg(wr4 + c);
            #pragma unroll
            for (int t = 0; t < T; ++t) if (t < tokens) { const float4 xv = __ldg(reinterpret_cast<const float4 *>(x + int64_t(t) * cols) + c); acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w; } }
    } else for (int c = tid; c < cols; c += 256) { const float wv = wr[c]; for (int t = 0; t < T; ++t) if (t < tokens) acc[t] += wv * x[int64_t(t) * cols + c]; }
    #pragma unroll
    for (int t = 0; t < T; ++t) { float v = acc[t]; for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d); if (!lane) red[warp][t] = v; }
    __syncthreads();
    if (tid < T && tid < tokens) { float v = 0.f; for (int k = 0; k < 8; ++k) v += red[k][tid]; y[int64_t(tid) * ldy + r] = v; }
}
void fn_gemv_f32_tokens_ld(const float * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s, const float * w_extra) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || ldy < rows + (w_extra ? 1 : 0) || !w || !x || !y) throw std::invalid_argument("Flash-Next f32 gemv: invalid shape or pointer");
    const int total_rows = rows + (w_extra ? 1 : 0);
    const unsigned blocks = unsigned(total_rows);
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int n = std::min(8, tokens - t0); const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * ldy;
        switch (n) {
            case 1: fn_gemv_f32_k<1><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy); break;
            case 2: fn_gemv_f32_k<2><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy); break;
            case 3: fn_gemv_f32_k<3><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy); break;
            case 4: fn_gemv_f32_k<4><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy); break;
            case 5: fn_gemv_f32_k<5><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy); break;
            case 6: fn_gemv_f32_k<6><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy); break;
            case 7: fn_gemv_f32_k<7><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy); break;
            default: fn_gemv_f32_k<8><<<blocks, 256, 0, s>>>(w, w_extra, xt, yt, rows, cols, n, ldy); break;
        }
    }
}
void fn_gemv_f32_tokens(const float * w, const float * x, float * y, int rows, int cols, int tokens, cudaStream_t s) { fn_gemv_f32_tokens_ld(w, x, y, rows, cols, tokens, rows, s); }
void fn_gemv_bf16_tokens(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, cudaStream_t s, int rpb) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 gemv: invalid shape or pointer");
    const int warps = 8, blocks = (rows + warps - 1) / warps;
    // Block per row when a warp per row leaves the GPU half empty and each row is long enough to share.
    const bool few = rows <= 16 || (rows <= 1024 && cols >= 1024);
    const bool shrt = !few && cols <= 512 && rows >= 2048;
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    if (bf16_tiles_one_launch(few, shrt, tokens, rows, cols, thr, s, w, x, y, int64_t(rows), rpb)) return;
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int k = std::min(8, tokens - t0); const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * rows;
        if (few) bf16_few_launch(k, rows, cols, thr, s, w, xt, yt, int64_t(rows), rpb);
        else if (shrt) bf16_by_tokens<ShortL>(k, unsigned((rows * 8 + 255) / 256), 256, s, w, xt, yt, rows, cols, int64_t(rows));
        else bf16_by_tokens<MultiL>(k, unsigned(blocks), warps * 32, s, w, xt, yt, rows, cols, int64_t(rows));
    }
}
bool fn_gemv_bf16x_tokens(const __nv_bfloat16 * w, const __nv_bfloat16 * xb, float * y, int rows, int cols, int tokens, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || tokens > 8 || !w || !xb || !y) return false;
    if (!(rows <= 16 || (rows <= 1024 && cols >= 1024))) return false;
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    const int r = std::max(1, gemv_rows_per_block(rows, tokens, 0) / 2);
    const unsigned g = unsigned((rows + r - 1) / r);
    switch (r) {
    case 1: bx_rows_by_tokens<1>(tokens, g, thr, s, w, xb, y, rows, cols); break; case 2: bx_rows_by_tokens<2>(tokens, g, thr, s, w, xb, y, rows, cols); break;
    case 4: bx_rows_by_tokens<4>(tokens, g, thr, s, w, xb, y, rows, cols); break; default: bx_rows_by_tokens<8>(tokens, g, thr, s, w, xb, y, rows, cols); break;
    }
    return true;
}
void fn_gemv_bf16_tokens_ld(const __nv_bfloat16 * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s, int rpb) {
    if (rows <= 0 || cols <= 0 || cols % 8 || tokens <= 0 || ldy < rows || !w || !x || !y) throw std::invalid_argument("Flash-Next bf16 strided gemv: invalid shape or pointer");
    if (!(rows <= 16 || (rows <= 1024 && cols >= 1024))) throw std::invalid_argument("Flash-Next bf16 strided gemv: rows take the warp-per-row path");
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    if (bf16_tiles_one_launch(true, false, tokens, rows, cols, thr, s, w, x, y, ldy, rpb)) return;
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int k = std::min(8, tokens - t0); const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * ldy;
        bf16_few_launch(k, rows, cols, thr, s, w, xt, yt, ldy, rpb);
    }
}
// ---- decode glue fusions (each bit-identical to the launches it replaces: tests/glue_fuse.cu) ----
// The hyper-connection down projection (low_rows rows, silu(x / c) of low_bf16_k as its epilogue: fp32 rows and their BF16
// image) and the inject projection (streams rows) on the same BF16 image in one launch. Each row's sum is
// fn_gemv_bf16x_tiles_k's (same threads, columns per thread, reductions); R rows of one segment per block.
bool hc_down_inject_bf16x(const __nv_bfloat16 * wd, const __nv_bfloat16 * wi, const __nv_bfloat16 * xb, float * low, __nv_bfloat16 * lowb,
                          float * inject, int low_rows, int streams, int cols, int tokens, int c, cudaStream_t s) {
    auto block_rows = [&](int rows) { return rows <= 16 || (rows <= 1024 && cols >= 1024); };  // fn_gemv_bf16x_tokens' shapes
    if (!wd || !wi || !xb || !low || !lowb || !inject || low_rows <= 0 || streams <= 0 || c <= 0 || cols <= 0 || cols % 8 ||
        tokens <= 0 || tokens > 8 || !block_rows(low_rows) || !block_rows(streams)) return false;
    const int thr = std::min(256, std::max(32, (cols / 8 / 4 + 31) / 32 * 32));
    const int r = std::max(1, gemv_rows_per_block(low_rows, tokens, 0) / 2);
    const unsigned g = unsigned((low_rows + r - 1) / r + (streams + r - 1) / r);
    switch (r) {
    case 1: down_inject_by_tokens<1>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c); break;
    case 2: down_inject_by_tokens<2>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c); break;
    case 4: down_inject_by_tokens<4>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c); break;
    default: down_inject_by_tokens<8>(tokens, g, thr, s, wd, wi, xb, low, lowb, inject, low_rows, streams, cols, c); break;
    }
    return true;
}
// fn_moe_combine_k then combine_k out of place (residual -> out, [n][c][h]): the expert sum is formed once, never stored
template <int K_FIX = 0, int C_FIX = 0>
__global__ void __launch_bounds__(K_FIX && C_FIX ? 64 : 256) fn_moe_hc_combine_to_k(
    const __nv_bfloat16 * __restrict__ r, const float * __restrict__ w,
    const float * __restrict__ sh, const float * __restrict__ sw,
    const float * __restrict__ inject, const float * __restrict__ residual,
    float * __restrict__ out, int h, int k, int c, int n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(n) * h) return;
    constexpr int K = K_FIX ? K_FIX : 0;
    constexpr int C = C_FIX ? C_FIX : 0;
    const int kk = K ? K : k, cc = C ? C : c;
    const int t = int(i / h), j = int(i % h);
    float v = 0.f;
    if constexpr (K_FIX > 0) {
#pragma unroll
        for (int e = 0; e < K_FIX; ++e) v += __ldg(&w[t * K_FIX + e]) * __bfloat162float(__ldg(&r[(int64_t(t) * K_FIX + e) * h + j]));
    } else {
        for (int e = 0; e < kk; ++e) v += w[t * kk + e] * __bfloat162float(r[(int64_t(t) * kk + e) * h + j]);
    }
    const float fo = v + __ldg(&sw[t]) * __ldg(&sh[i]);
    if constexpr (C_FIX > 0) {
        float sc_arr[C_FIX];
#pragma unroll
        for (int stream = 0; stream < C_FIX; ++stream) sc_arr[stream] = hc_scatter(__ldg(&inject[t * C_FIX + stream]), C_FIX);
#pragma unroll
        for (int stream = 0; stream < C_FIX; ++stream) {
            const int64_t at = (int64_t(t) * C_FIX + stream) * h + j;
            out[at] = __fadd_rn(__ldg(&residual[at]), __fmul_rn(fo, sc_arr[stream]));
        }
    } else {
        for (int stream = 0; stream < cc; ++stream) {
            const float scatter = hc_scatter(inject[t * cc + stream], cc);
            const int64_t at = (int64_t(t) * cc + stream) * h + j;
            out[at] = __fadd_rn(residual[at], __fmul_rn(fo, scatter));
        }
    }
}
void fn_moe_hc_combine_to(const __nv_bfloat16 * r, const float * w, const float * sh, const float * sw, const float * inject, const float * residual,
                          float * out, int h, int k, int c, int n, cudaStream_t s) {
    if (!r || !w || !sh || !sw || !inject || !residual || !out || out == residual || h <= 0 || k <= 0 || c <= 0 || n <= 0)
        throw std::invalid_argument("Flash-Next MoE + HC combine: invalid shape or pointer");
    if (k == 8 && c == 4)
        fn_moe_hc_combine_to_k<8, 4><<<(int64_t(n) * h + 63) / 64, 64, 0, s>>>(r, w, sh, sw, inject, residual, out, h, k, c, n);
    else
        fn_moe_hc_combine_to_k<><<<(int64_t(n) * h + 255) / 256, 256, 0, s>>>(r, w, sh, sw, inject, residual, out, h, k, c, n);
}
// Decode blocks: the q norm / RoPE (fn_norm_rope_tab_k on the interleaved [q|gate] rows), the k norm / RoPE written as BF16
// straight into the KV cache rows, and v's BF16 conversion into its cache rows, in one launch (a warp per row: q rows first,
// then k rows, whose warp also converts the same v row). The same floats as fn_norm_rope + f32_to_bf16 + the row copies.
__global__ void fn_attention_prep_k(const float * qg, const float * k, const float * v, const float * qw, const float * kw, float * q,
                                    __nv_bfloat16 * kc, __nv_bfloat16 * vc, const float2 * tab, int heads, int kvheads, int dim, int n,
                                    int rotary, float eps, const int * d_pos = nullptr, bool cache_linear = false) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31, qrows = heads * n;
    if (row >= qrows + kvheads * n) return;
    const bool is_q = row < qrows;
    const int r = is_q ? row : row - qrows, hs = is_q ? heads : kvheads, head = r % hs, token = r / hs;
    const float * src = is_q ? qg + (int64_t(token) * heads + head) * dim * 2 : k + (int64_t(token) * kvheads + head) * dim;
    const float * weight = is_q ? qw : kw;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    const int pos = d_pos ? *d_pos : 0;
    const int cpos = cache_linear ? 0 : pos;
    const float2 * tab_p = tab + int64_t(pos) * half;
    __nv_bfloat16 * kc_p = kc + int64_t(cpos) * kvheads * dim;
    __nv_bfloat16 * vc_p = vc + int64_t(cpos) * kvheads * dim;
    for (int d = lane; d < dim; d += 32) {
        float val = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab_p[int64_t(token) * half + d % half];
            const float cosine = cs.x, sine = cs.y;
            const float other = __fmul_rn(__fmul_rn(src[d < half ? d + half : d - half], inv), weight[d < half ? d + half : d - half]);
            val = d < half ? val * cosine - other * sine : val * cosine + other * sine;
        }
        if (is_q) q[int64_t(r) * dim + d] = val;
        else { kc_p[int64_t(r) * dim + d] = __float2bfloat16_rn(val); vc_p[int64_t(r) * dim + d] = __float2bfloat16_rn(v[int64_t(r) * dim + d]); }
    }
}
bool fn_attention_prep(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight, float * q,
                       __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, int heads, int kvheads, int dim, int n, int pos, int rot,
                       float theta, float eps, cudaStream_t s, bool cache_linear) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n >= 64 || pos < 0 || rot < 2 || rot > dim || rot % 2 || !std::isfinite(theta) ||
        theta <= 0.f || !std::isfinite(eps) || eps <= 0.f || !qg || !k || !v || !q_weight || !k_weight || !q || !k_cache || !v_cache)
        throw std::invalid_argument("Flash-Next attention prep: invalid shape, position, pointer or epsilon");
    const float2 * tab = fn_rope_positions(int64_t(pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_k<<<(rows + 7) / 8, 256, 0, s>>>(qg, k, v, q_weight, k_weight, q, k_cache, v_cache, tab + size_t(pos) * (rot / 2), heads,
                                                      kvheads, dim, n, rot, eps, nullptr, cache_linear);
    return true;
}
bool fn_attention_prep_dpos(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight, float * q,
                            __nv_bfloat16 * k_cache_base, __nv_bfloat16 * v_cache_base, int heads, int kvheads, int dim, int n,
                            const int * d_pos, int max_pos, int rot, float theta, float eps, cudaStream_t s, bool cache_linear) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n >= 64 || !d_pos || max_pos < 0 || rot < 2 || rot > dim || rot % 2 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(eps) || eps <= 0.f || !qg || !k || !v || !q_weight || !k_weight || !q ||
        !k_cache_base || !v_cache_base)
        throw std::invalid_argument("Flash-Next attention prep dpos: invalid shape, pointer or epsilon");
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_k<<<(rows + 7) / 8, 256, 0, s>>>(qg, k, v, q_weight, k_weight, q, k_cache_base, v_cache_base, tab, heads,
                                                      kvheads, dim, n, rot, eps, d_pos, cache_linear);
    return true;
}
__global__ void fn_add_broadcast_f32_k(const float * __restrict__ src, float * __restrict__ dst, int h, int hc, int n) {
    const int col = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= h) return;
    for (int tok = int(blockIdx.y); tok < n; tok += int(gridDim.y)) {
        const float a = src[size_t(tok) * h + col];
        float * d = dst + size_t(tok) * hc * h + col;
        for (int s = 0; s < hc; ++s) d[size_t(s) * h] += a;
    }
}
void fn_add_broadcast_f32(const float * src, float * dst, int h, int hc, int n, cudaStream_t s) {
    if (h <= 0 || hc <= 0 || n <= 0) return;
    if (!src || !dst) throw std::invalid_argument("Flash-Next add broadcast: null pointer");
    const dim3 grid(unsigned((h + 255) / 256), unsigned(std::min(n, 65535)));
    fn_add_broadcast_f32_k<<<grid, 256, 0, s>>>(src, dst, h, hc, n);
}
} // namespace tqllm_cuda
