// Native AMD ROCm/HIP wave32 dense BF16 / F16 kernels (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Aligned k >= 256 (k % 16 == 0) narrow matrices (rows <= 2048) and BF16xBF16 run split-K wave32 WMMA
// (exact lossless FP16 -> BF16_hi + BF16_lo split for BF16xF16; single WMMA for F16xF16 and BF16xBF16).
// Wide / short-K / unaligned shapes run wave32-per-row VALU with 128-bit unpacked uint4 loads (fdot2 for F16xF16).
// Every path keeps the same per-column K-walk and reduction tree across all n >= 1 so output bits are batch-invariant.
#include "hip_device.cuh"
#include "hip_wmma.cuh"
#include "common_kernels.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {

using tqllm_hip::f16x2;
using tqllm_hip::out_col;
using tqllm_hip::pad_grid_x;
using tqllm_hip::to_f;

__device__ __forceinline__ uint4 load_u4_aligned(const void * p) {
    uint4 v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 16), sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t u4_word(const uint4 & v, int p) {
    if (p == 0) return v.x;
    if (p == 1) return v.y;
    if (p == 2) return v.z;
    return v.w;
}

template <typename ElemT>
__device__ __forceinline__ void unpack_pair_f32(uint32_t u, float & a, float & b) {
    if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
        a = __uint_as_float(u << 16);
        b = __uint_as_float(u & 0xffff0000u);
    } else {
        const f16x2 h = __builtin_bit_cast(f16x2, u);
        a = float(h[0]);
        b = float(h[1]);
    }
}

// Accumulate 2 packed elements (one uint32_t word from a uint4 load) into FP32 `acc` with zero byte-repack overhead.
template <typename T>
__device__ __forceinline__ float dot2_word_h(uint32_t ww, uint32_t xw, float acc) {
    if constexpr (std::is_same_v<T, __half>) {
        return tqllm_hip::fdot2_h2(__builtin_bit_cast(f16x2, ww), __builtin_bit_cast(f16x2, xw), acc);
    } else {
        float w0, w1, x0, x1;
        unpack_pair_f32<T>(ww, w0, w1);
        unpack_pair_f32<__half>(xw, x0, x1);
        acc = fmaf(w0, x0, acc);
        return fmaf(w1, x1, acc);
    }
}

// Lossless decomposition of two packed IEEE FP16 values into two BF16 pairs (hi, lo) such that
// float(hi) + float(lo) == float(x) bit-for-bit for all 63,488 finite FP16 values (including -0.0
// and all subnormals), while preserving +/-Inf and NaN cleanly with lo = +0.0.
__device__ __forceinline__ void split_f16_pair_to_bf16_pair(uint32_t h2_u32, uint32_t & hi_u32, uint32_t & lo_u32) {
    const __half2 h2 = __builtin_bit_cast(__half2, h2_u32);
    const float2 f = __half22float2(h2);
    const uint32_t bx = __float_as_uint(f.x);
    const uint32_t by = __float_as_uint(f.y);
    const uint32_t hx = bx & 0xffff0000u;
    const uint32_t hy = by & 0xffff0000u;
    const float rx = (isfinite(f.x) && f.x != 0.0f) ? (f.x - __uint_as_float(hx)) : (f.x == 0.0f ? f.x : 0.0f);
    const float ry = (isfinite(f.y) && f.y != 0.0f) ? (f.y - __uint_as_float(hy)) : (f.y == 0.0f ? f.y : 0.0f);
    hi_u32 = (bx >> 16) | hy;
    lo_u32 = (__float_as_uint(rx) >> 16) | (__float_as_uint(ry) & 0xffff0000u);
}

// Demote non-finite BF16 lanes (exponent == 0xff -> 0x7f, magnitude in [1, 2)) for the residual `lo`
// WMMA pass so (+/-Inf) * 0.0 never produces a spurious NaN while the `hi` pass still propagates +/-Inf / NaN.
__device__ __forceinline__ tqllm_hip::wmma::BF16Frag mask_nonfinite_bf16_frag(tqllm_hip::wmma::BF16Frag fw) {
    constexpr int kWords = sizeof(fw) / sizeof(uint32_t);
    struct Words { uint32_t w[kWords]; };
    auto v = __builtin_bit_cast(Words, fw);
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
        const uint32_t t = (v.w[i] & 0x7f807f80u) + 0x00800080u;
        v.w[i] ^= (t >> 1) & 0x40004000u;
    }
    return __builtin_bit_cast(tqllm_hip::wmma::BF16Frag, v);
}

template <class FragT, typename ElemT>
__device__ __forceinline__ FragT load_16bit_frag_aligned(const ElemT * row16, uint32_t lane) {
    static_assert(sizeof(ElemT) == 2 && (sizeof(FragT) == 16 || sizeof(FragT) == 32));
    const ElemT * src_ptr = (sizeof(FragT) == 16) ? (row16 + ((lane >> 4) << 3)) : row16;
    FragT frag;
    __builtin_memcpy(&frag, __builtin_assume_aligned(src_ptr, 16), sizeof(frag));
    return frag;
}

__device__ __forceinline__ void load_bf16_frag_pair_from_f16(const __half * row16, uint32_t lane,
                                                             tqllm_hip::wmma::BF16Frag & hi,
                                                             tqllm_hip::wmma::BF16Frag & lo) {
    using tqllm_hip::wmma::BF16Frag;
    constexpr int kWords = sizeof(BF16Frag) / sizeof(uint32_t);
    static_assert(kWords == 4 || kWords == 8);
    struct Words { uint32_t w[kWords]; };
    const auto src = load_16bit_frag_aligned<Words>(row16, lane);
    Words vh, vl;
#pragma unroll
    for (int i = 0; i < kWords; ++i) split_f16_pair_to_bf16_pair(src.w[i], vh.w[i], vl.w[i]);
    hi = __builtin_bit_cast(BF16Frag, vh);
    lo = __builtin_bit_cast(BF16Frag, vl);
}

template <typename T, typename InT, int N, bool F32>
__global__ void __launch_bounds__(128) fp_matvec_k(
    const T * __restrict__ w, const InT * __restrict__ x, void * __restrict__ y, int rows, int k, int ldy
) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const T * wr = w + size_t(row) * size_t(k);
    float acc[N] = {};
    const bool vec8 = ((k & 7) == 0) &&
                      (((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u);
    if (vec8) {
        for (int64_t i = int64_t(lane) * 8; i < k; i += 256) {
            const uint4 wv = load_u4_aligned(wr + i);
            if constexpr (std::is_same_v<T, __half> && std::is_same_v<InT, __half>) {
#pragma unroll
                for (int c = 0; c < N; ++c) {
                    const uint4 xv = load_u4_aligned(x + size_t(c) * size_t(k) + size_t(i));
#pragma unroll
                    for (int p = 0; p < 4; ++p) acc[c] = dot2_word_h<T>(u4_word(wv, p), u4_word(xv, p), acc[c]);
                }
            } else {
                float wf[8];
#pragma unroll
                for (int p = 0; p < 4; ++p) unpack_pair_f32<T>(u4_word(wv, p), wf[2 * p], wf[2 * p + 1]);
#pragma unroll
                for (int c = 0; c < N; ++c) {
                    const uint4 xv = load_u4_aligned(x + size_t(c) * size_t(k) + size_t(i));
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float x0, x1;
                        unpack_pair_f32<InT>(u4_word(xv, p), x0, x1);
                        acc[c] = fmaf(wf[2 * p], x0, acc[c]);
                        acc[c] = fmaf(wf[2 * p + 1], x1, acc[c]);
                    }
                }
            }
        }
    } else {
        for (int64_t i = lane; i < k; i += 32) {
            const float wv = to_f(wr[i]);
#pragma unroll
            for (int c = 0; c < N; ++c) acc[c] = fmaf(wv, to_f(x[size_t(c) * size_t(k) + size_t(i)]), acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) {
            const size_t idx = (col0 + size_t(c)) * size_t(ldy) + size_t(row);
            if constexpr (F32) static_cast<float *>(y)[idx] = v;
            else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(v);
        }
    }
}

// Split-K wave32 WMMA kernel for aligned k % 16 == 0:
// KS wave32s split K at stride KS * 16, covering TM*16 rows x TN*16 cols per CTA.
// Because every (TM, TN) shares the exact same per-wave K-walk and KS-way reduction tree,
// column outputs are 100% bit-identical across all n >= 1.
template <typename T, typename InT, int KS, int TM, int TN, bool F32>
__global__ void __launch_bounds__(KS * 32) fp_matvec_wmma_k(
    const T * __restrict__ w, const InT * __restrict__ x, void * __restrict__ y,
    int rows, int k, int n, int ldy
) {
    using namespace tqllm_hip::wmma;
    constexpr bool kDualBf16 = std::is_same_v<T, __nv_bfloat16> && std::is_same_v<InT, __half>;
    constexpr bool kF16 = std::is_same_v<T, __half> && std::is_same_v<InT, __half>;
    constexpr int kUnrollK = (TM == 1 && TN == 1) ? 2 : 1;
    using FragT = std::conditional_t<kF16, F16Frag, BF16Frag>;

    const int tid = int(threadIdx.x);
    const int kw = tid >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r0 = int(blockIdx.x) * (TM * 16);
    const int c0 = int(blockIdx.y) * (TN * 16);
    if (r0 >= rows || c0 >= n) return;

    // Clamp OOB lanes to row 0 / col 0 (always valid since rows >= 1 and n >= 1) so the inner loop is branchless;
    // each WMMA dot product (a, b) is strictly isolated to row a of A and col b of B, and OOB outputs are never stored.
    const int rl = int(lane & 15u);
    const T * wr[TM];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int r = r0 + tm * 16 + rl;
        wr[tm] = w + size_t(r < rows ? r : 0) * size_t(k);
    }
    const InT * xr[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int c = c0 + tn * 16 + rl;
        xr[tn] = x + size_t(c < n ? c : 0) * size_t(k);
    }

    F32Acc acc[TM][TN];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
            acc[tm][tn] = zero_f32();

    auto load_w = [&](int tm, int64_t ku) -> FragT {
        return load_16bit_frag_aligned<FragT>(wr[tm] + ku, lane);
    };
    auto load_x = [&](int tn, int64_t ku, FragT & hi, FragT & lo) {
        if constexpr (kDualBf16) load_bf16_frag_pair_from_f16(xr[tn] + ku, lane, hi, lo);
        else hi = load_16bit_frag_aligned<FragT>(xr[tn] + ku, lane);
    };
    auto mma_row = [&](const FragT & fw, const FragT (&fx_hi)[TN], const FragT (&fx_lo)[TN], F32Acc (&acc_row)[TN]) {
        if constexpr (kDualBf16) {
            const FragT fw_lo = mask_nonfinite_bf16_frag(fw);
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                acc_row[tn] = mma_bf16(fw, fx_hi[tn], acc_row[tn]);
                acc_row[tn] = mma_bf16(fw_lo, fx_lo[tn], acc_row[tn]);
            }
        } else if constexpr (kF16) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) acc_row[tn] = mma_f16(fw, fx_hi[tn], acc_row[tn]);
        } else {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) acc_row[tn] = mma_bf16(fw, fx_hi[tn], acc_row[tn]);
        }
    };

    constexpr int64_t kStep = int64_t(KS) * 16;
    int64_t k0 = int64_t(kw) * 16;
    if constexpr (kUnrollK > 1) {
        const int64_t k_main = int64_t(k) - int64_t(kUnrollK - 1) * kStep;
        for (; k0 < k_main; k0 += int64_t(kUnrollK) * kStep) {
            FragT fw_u[kUnrollK][TM];
            FragT fx_hi_u[kUnrollK][TN];
            FragT fx_lo_u[kUnrollK][TN];
#pragma unroll
            for (int u = 0; u < kUnrollK; ++u) {
                const int64_t ku = k0 + int64_t(u) * kStep;
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) fw_u[u][tm] = load_w(tm, ku);
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) load_x(tn, ku, fx_hi_u[u][tn], fx_lo_u[u][tn]);
            }
#pragma unroll
            for (int u = 0; u < kUnrollK; ++u) {
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) mma_row(fw_u[u][tm], fx_hi_u[u], fx_lo_u[u], acc[tm]);
            }
        }
    }
    for (; k0 < int64_t(k); k0 += kStep) {
        FragT fx_hi[TN];
        FragT fx_lo[TN];
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) load_x(tn, k0, fx_hi[tn], fx_lo[tn]);
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) mma_row(load_w(tm, k0), fx_hi, fx_lo, acc[tm]);
    }

    __shared__ float sm[KS][256];
    const int cb = out_b_idx(lane);
    auto store_y = [&](int gr, int gc, float s) {
        const size_t idx = size_t(gc) * size_t(ldy) + size_t(gr);
        if constexpr (F32) static_cast<float *>(y)[idx] = s;
        else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(s);
    };
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
            for (int i = 0; i < kAccRegs; ++i) {
                sm[kw][out_a_idx(lane, i) * 16 + cb] = acc[tm][tn][i];
            }
            __syncthreads();
            if constexpr (KS == 16 || KS == 32) {
                const int g = tid >> 8;
                const int e = tid & 255;
                float s = sm[g * 8][e];
#pragma unroll
                for (int q = 1; q < 8; ++q) s += sm[g * 8 + q][e];
                // Each group writes to its own disjoint base slot sm[g * 8][e] (no WAR hazard with group 0).
                sm[g * 8][e] = s;
                __syncthreads();
                if (tid < 256) {
                    const int gr = r0 + tm * 16 + (tid >> 4);
                    const int gc = c0 + tn * 16 + (tid & 15);
                    if (gr < rows && gc < n) {
                        float sum = sm[0][tid] + sm[8][tid];
                        if constexpr (KS == 32) sum += sm[16][tid] + sm[24][tid];
                        store_y(gr, gc, sum);
                    }
                }
            } else {
                for (int e = tid; e < 256; e += KS * 32) {
                    const int gr = r0 + tm * 16 + (e >> 4);
                    const int gc = c0 + tn * 16 + (e & 15);
                    if (gr < rows && gc < n) {
                        float s = sm[0][e];
#pragma unroll
                        for (int q = 1; q < KS; ++q) s += sm[q][e];
                        store_y(gr, gc, s);
                    }
                }
            }
            if (tm + 1 < TM || tn + 1 < TN) __syncthreads();
        }
    }
}

__device__ __forceinline__ void amax_merge(float & v, uint32_t & ix, float ov, uint32_t oi) {
    if (ov > v || (ov == v && oi < ix)) {
        v = ov;
        ix = oi;
    }
}

__global__ void __launch_bounds__(256) argmax_cols1_k(
    const float * __restrict__ x, int len, float * __restrict__ pv, uint32_t * __restrict__ pi, int nb
) {
    const int n = int(blockIdx.y);
    const float * xn = x + int64_t(n) * len;
    float v = -INFINITY;
    uint32_t ix = 0xffffffffu;
    for (int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); i < len;
         i += int(gridDim.x) * int(blockDim.x)) {
        amax_merge(v, ix, xn[i], uint32_t(i));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax_merge(v, ix, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o),
                   tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, ix, o));
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = ix;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (int w = 1; w < 8; ++w) amax_merge(v, ix, sv[w], si[w]);
        pv[int64_t(n) * nb + blockIdx.x] = v;
        pi[int64_t(n) * nb + blockIdx.x] = ix;
    }
}

__global__ void __launch_bounds__(32) argmax_cols2_k(
    const float * __restrict__ pv, const uint32_t * __restrict__ pi, int nb, uint32_t * __restrict__ out
) {
    const int n = int(blockIdx.x);
    float v = -INFINITY;
    uint32_t ix = 0xffffffffu;
    for (int i = int(threadIdx.x); i < nb; i += 32) {
        amax_merge(v, ix, pv[int64_t(n) * nb + i], pi[int64_t(n) * nb + i]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax_merge(v, ix, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o),
                   tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, ix, o));
    }
    if (threadIdx.x == 0u) out[n] = ix;
}

template <bool REG>
__global__ void __launch_bounds__(256) topk16_chunk_k(
    const float * __restrict__ x, int len, int chunk, float * __restrict__ cv, uint32_t * __restrict__ ci
) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float lv_s;
    __shared__ uint32_t li_s;
    const int row = int(blockIdx.y), c = int(blockIdx.x);
    const int beg = c * chunk, end = min(len, beg + chunk);
    const float * xr = x + int64_t(row) * len;
    if (threadIdx.x == 0u) {
        lv_s = INFINITY;
        li_s = 0xffffffffu;
    }
    __syncthreads();
    float my_v[REG ? 16 : 1];
    int my_n = 0;
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        const float lv = lv_s;
        const uint32_t li = li_s;
        if constexpr (REG) {
            if (r == 0) {
                for (int i = beg + int(threadIdx.x); i < end; i += int(blockDim.x)) {
                    const float v = xr[i];
                    my_v[my_n++] = v;
                    amax_merge(bv, bi, v, uint32_t(i));
                }
            } else {
                for (int j = 0; j < my_n; ++j) {
                    const uint32_t i = uint32_t(beg + int(threadIdx.x) + j * int(blockDim.x));
                    const float v = my_v[j];
                    const bool below = v < lv || (v == lv && i > li);
                    if (below) amax_merge(bv, bi, v, i);
                }
            }
        } else {
            for (int i = beg + int(threadIdx.x); i < end; i += int(blockDim.x)) {
                const float v = xr[i];
                const bool below = (r == 0) || (v < lv || (v == lv && uint32_t(i) > li));
                if (below) amax_merge(bv, bi, v, uint32_t(i));
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            amax_merge(bv, bi, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, bv, o),
                       tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, bi, o));
        }
        if ((threadIdx.x & 31u) == 0u) {
            sv[threadIdx.x >> 5] = bv;
            si[threadIdx.x >> 5] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            for (int w = 1; w < 8; ++w) amax_merge(bv, bi, sv[w], si[w]);
            const int64_t o = (int64_t(row) * int(gridDim.x) + c) * 16 + r;
            cv[o] = bv;
            ci[o] = bi;
            lv_s = bv;
            li_s = bi;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) topk16_merge_k(
    const float * __restrict__ cv, const uint32_t * __restrict__ ci, int ncand,
    float * __restrict__ vals, uint32_t * __restrict__ idx
) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float lv_s;
    __shared__ uint32_t li_s;
    const int row = int(blockIdx.x), tid = int(threadIdx.x);
    const float * v = cv + int64_t(row) * ncand;
    const uint32_t * ix = ci + int64_t(row) * ncand;
    if (tid == 0) {
        lv_s = INFINITY;
        li_s = 0xffffffffu;
    }
    __syncthreads();
    float mv[4];
    uint32_t mi[4];
    int mn = 0;
    for (int i = tid; i < ncand && mn < 4; i += 256) {
        mv[mn] = v[i];
        mi[mn] = ix[i];
        ++mn;
    }
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        const float lv = lv_s;
        const uint32_t li = li_s;
        for (int j = 0; j < mn; ++j) {
            const float cv_j = mv[j];
            const uint32_t ci_j = mi[j];
            if (ci_j == 0xffffffffu) continue;
            const bool below = (r == 0) || cv_j < lv || (cv_j == lv && ci_j > li);
            if (below) amax_merge(bv, bi, cv_j, ci_j);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            amax_merge(bv, bi, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, bv, o),
                       tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, bi, o));
        }
        if ((tid & 31) == 0) {
            sv[tid >> 5] = bv;
            si[tid >> 5] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < 8; ++w) amax_merge(bv, bi, sv[w], si[w]);
            vals[int64_t(row) * 16 + r] = bv;
            idx[int64_t(row) * 16 + r] = bi;
            lv_s = bv;
            li_s = bi;
        }
        __syncthreads();
    }
}

template <typename T>
__global__ void fp_dequant_h_k(const T * __restrict__ w, __half * __restrict__ out, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        out[i] = __float2half_rn(to_f(w[i]));
    }
}

template <typename T>
__global__ void __launch_bounds__(128) fp_expert_matvec_k(
    const T * __restrict__ w, const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
    int rows, int k, const int * __restrict__ ids, int64_t assign0, int topk, bool per_expert_input
) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    if (row >= rows) return;
    const int64_t assign = assign0 + int64_t(blockIdx.y);
    const int e = ids[assign];
    if (e < 0) return;
    const int lane = int(threadIdx.x) & 31;
    const int64_t x_row = per_expert_input ? assign : (assign / topk);
    const T * wr = w + (size_t(e) * size_t(rows) + size_t(row)) * size_t(k);
    const __half * xr = x + size_t(x_row) * size_t(k);
    float acc = 0.0f;
    const bool vec8 = ((k & 7) == 0) &&
                      (((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(xr)) & 15u) == 0u);
    if (vec8) {
        for (int64_t i = int64_t(lane) * 8; i < k; i += 256) {
            const uint4 wv = load_u4_aligned(wr + i);
            const uint4 xv = load_u4_aligned(xr + i);
#pragma unroll
            for (int p = 0; p < 4; ++p) acc = dot2_word_h<T>(u4_word(wv, p), u4_word(xv, p), acc);
        }
    } else {
        for (int64_t i = lane; i < k; i += 32) acc = fmaf(to_f(wr[i]), __half2float(xr[i]), acc);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, acc, o);
    if (lane == 0) y[size_t(assign) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc);
}

template <typename T, typename InT, int KS, int TM, int TN, bool F32>
void launch_wmma_tiled(const T * w, const InT * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    constexpr uint64_t kRowTile = uint64_t(TM) * 16u;
    constexpr int kColTile = TN * 16;
    const uint64_t gx_raw = (uint64_t(rows) + kRowTile - 1u) / kRowTile;
    const uint64_t max_gx = uint64_t(std::numeric_limits<uint32_t>::max()) / uint64_t(KS * 32);
    if (gx_raw > max_gx) {
        throw std::invalid_argument("fp_matvec: grid work-item count exceeds uint32 range");
    }
    const uint64_t gx_pad = tqllm_hip::pad_grid_x_value(gx_raw);
    const unsigned gx = unsigned(gx_pad <= max_gx ? gx_pad : gx_raw);
    const int64_t max_cols = int64_t(65535) * kColTile;
    for (int64_t c0 = 0; c0 < int64_t(n); c0 += max_cols) {
        const int nc = int(std::min<int64_t>(max_cols, int64_t(n) - c0));
        const unsigned gy = unsigned((uint64_t(nc) + uint64_t(kColTile) - 1u) / uint64_t(kColTile));
        fp_matvec_wmma_k<T, InT, KS, TM, TN, F32><<<dim3{gx, gy, 1u}, KS * 32, 0, s>>>(
            w, x + size_t(c0) * size_t(k), out_col<F32>(y, int(c0), ldy), rows, k, nc, ldy);
        tqllm_hip::check_launch("fp_matvec");
    }
}

template <typename T, typename InT, bool F32>
void launch_fp(const T * w, const InT * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    if (n < 1) throw std::invalid_argument("fp_matvec: n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if (!w || !x || !y) throw std::invalid_argument("fp_matvec: null pointer");
    if (ldy < 0 || (ldy > 0 && ldy < rows)) throw std::invalid_argument("fp_matvec: invalid ldy");
    if (!ldy) ldy = rows;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    constexpr bool kBf16In = std::is_same_v<T, __nv_bfloat16> && std::is_same_v<InT, __nv_bfloat16>;
    if (aligned16 && (k % 16) == 0 && k >= 256 && (rows <= 2048 || kBf16In)) {
        const auto tiles = [&](int tm, int tn) -> uint64_t {
            const uint64_t r = (uint64_t(rows) + uint64_t(tm) * 16u - 1u) / (uint64_t(tm) * 16u);
            const uint64_t c = (uint64_t(n) + uint64_t(tn) * 16u - 1u) / (uint64_t(tn) * 16u);
            return r * c;
        };
        // KS is chosen strictly from (rows, k) so every n >= 1 uses the exact same K-walk and reduction tree.
        // Multi-tile CTAs (2x2 / 4x2) are selected only once they fill the GPU; smaller grids keep 1x1 + UNROLL_K=2.
        if (rows <= 512 && k >= 1024) {
            if (rows > 16 && n > 16 && tiles(2, 2) >= 32u) launch_wmma_tiled<T, InT, 32, 2, 2, F32>(w, x, y, rows, k, n, s, ldy);
            else launch_wmma_tiled<T, InT, 32, 1, 1, F32>(w, x, y, rows, k, n, s, ldy);
            return;
        }
        if (rows <= 2048 && k >= 512) {
            if (rows > 32 && n > 16 && tiles(4, 2) >= 64u) launch_wmma_tiled<T, InT, 16, 4, 2, F32>(w, x, y, rows, k, n, s, ldy);
            else if (rows > 16 && n > 16 && tiles(2, 2) >= 64u) launch_wmma_tiled<T, InT, 16, 2, 2, F32>(w, x, y, rows, k, n, s, ldy);
            else launch_wmma_tiled<T, InT, 16, 1, 1, F32>(w, x, y, rows, k, n, s, ldy);
            return;
        }
        if (rows <= 2048) {
            if (rows > 16 && n > 16 && tiles(2, 2) >= 64u) launch_wmma_tiled<T, InT, 8, 2, 2, F32>(w, x, y, rows, k, n, s, ldy);
            else launch_wmma_tiled<T, InT, 8, 1, 1, F32>(w, x, y, rows, k, n, s, ldy);
            return;
        }
        if constexpr (kBf16In) {
            if (n > 16) launch_wmma_tiled<T, InT, 4, 2, 2, F32>(w, x, y, rows, k, n, s, ldy);
            else launch_wmma_tiled<T, InT, 4, 1, 1, F32>(w, x, y, rows, k, n, s, ldy);
            return;
        }
    }

    const unsigned gx = pad_grid_x((uint64_t(rows) + 3u) / 4u, "fp_matvec");
    tqllm_hip::dispatch_col_tiles(n, "fp_matvec", [&]<int N>(int c0, unsigned gy) {
        const InT * xt = x + size_t(c0) * size_t(k);
        void * yt = out_col<F32>(y, c0, ldy);
        fp_matvec_k<T, InT, N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, xt, yt, rows, k, ldy);
        tqllm_hip::check_launch("fp_matvec");
    });
}

}  // namespace

namespace tqllm_cuda {

void f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    tqllm_cuda::common::f32_to_bf16(x, y, n, s);
}

void bf16_to_h(const __nv_bfloat16 * x, __half * y, int n, cudaStream_t s) {
    tqllm_cuda::common::bf16_to_f16(x, y, int64_t(n), s);
}

void argmax_cols(const float * x, int len, int ncols, uint32_t * out, void * scratch, cudaStream_t s) {
    if (len <= 0 || ncols <= 0) return;
    if (!x || !out || !scratch) throw std::invalid_argument("argmax_cols: null pointer");
    constexpr int NB = 128;
    auto * pv = static_cast<float *>(scratch);
    auto * pi = reinterpret_cast<uint32_t *>(pv + size_t(ncols) * NB);
    for (int c0 = 0; c0 < ncols; c0 += 65535) {
        const int nc = std::min(65535, ncols - c0);
        argmax_cols1_k<<<dim3(unsigned(NB), unsigned(nc), 1u), 256, 0, s>>>(
            x + int64_t(c0) * len, len, pv + int64_t(c0) * NB, pi + int64_t(c0) * NB, NB);
        tqllm_hip::check_launch("argmax_cols1");
    }
    argmax_cols2_k<<<unsigned(ncols), 32, 0, s>>>(pv, pi, NB, out);
    tqllm_hip::check_launch("argmax_cols2");
}

void topk16_big(const float * x, int len, int rows, float * vals, uint32_t * idx, void * scratch, cudaStream_t s) {
    if (len <= 0 || rows <= 0) return;
    if (!x || !vals || !idx || !scratch) throw std::invalid_argument("topk16_big: null pointer");
    constexpr int NCH = 64;
    const int chunk = (len + NCH - 1) / NCH;
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(rows) * NCH * 16);
    for (int r0 = 0; r0 < rows; r0 += 65535) {
        const int nr = std::min(65535, rows - r0);
        if (chunk <= 256 * 16) {
            topk16_chunk_k<true><<<dim3(unsigned(NCH), unsigned(nr), 1u), 256, 0, s>>>(
                x + int64_t(r0) * len, len, chunk, cv + int64_t(r0) * NCH * 16, ci + int64_t(r0) * NCH * 16);
        } else {
            topk16_chunk_k<false><<<dim3(unsigned(NCH), unsigned(nr), 1u), 256, 0, s>>>(
                x + int64_t(r0) * len, len, chunk, cv + int64_t(r0) * NCH * 16, ci + int64_t(r0) * NCH * 16);
        }
        tqllm_hip::check_launch("topk16_big_chunk");
    }
    topk16_merge_k<<<unsigned(rows), 256, 0, s>>>(cv, ci, NCH * 16, vals, idx);
    tqllm_hip::check_launch("topk16_big_merge");
}

void fp_matvec(bool bf16, const void * w, const __half * x, void * y, bool f32_out, int rows, int k, int n,
               cudaStream_t s, int ldy) {
    if (bf16) {
        if (f32_out) launch_fp<__nv_bfloat16, __half, true>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
        else launch_fp<__nv_bfloat16, __half, false>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
    } else {
        if (f32_out) launch_fp<__half, __half, true>(static_cast<const __half *>(w), x, y, rows, k, n, s, ldy);
        else launch_fp<__half, __half, false>(static_cast<const __half *>(w), x, y, rows, k, n, s, ldy);
    }
}

void fp_matvec_bf16(const void * w, const __nv_bfloat16 * x, void * y, bool f32_out, int rows, int k, int n,
                    cudaStream_t s, int ldy) {
    if (rows <= 0 || k <= 0 || n <= 0) return;
    if ((k % 32) != 0) throw std::invalid_argument("fp_matvec_bf16: columns must be a multiple of 32");
    if (f32_out) launch_fp<__nv_bfloat16, __nv_bfloat16, true>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
    else launch_fp<__nv_bfloat16, __nv_bfloat16, false>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
}

void fp_dequant_h(bool bf16, const void * w, __half * out, size_t n, cudaStream_t s) {
    if (!n) return;
    if (!w || !out) throw std::invalid_argument("fp_dequant_h: null pointer");
    const unsigned blocks = unsigned(std::min<size_t>((n + 255u) / 256u, 4096u));
    if (bf16) fp_dequant_h_k<<<blocks, 256, 0, s>>>(static_cast<const __nv_bfloat16 *>(w), out, n);
    else fp_dequant_h_k<<<blocks, 256, 0, s>>>(static_cast<const __half *>(w), out, n);
    tqllm_hip::check_launch("fp_dequant_h");
}

void fp_expert_matvec(bool bf16, const void * w, const __half * x, __nv_bfloat16 * y, int rows, int k,
                      const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) {
    if (rows <= 0 || k <= 0 || n <= 0 || topk <= 0) return;
    if (!w || !x || !y || !ids) throw std::invalid_argument("fp_expert_matvec: null pointer");
    const int64_t total = int64_t(n) * int64_t(topk);
    const unsigned gx = pad_grid_x((uint64_t(rows) + 3u) / 4u, "fp_expert_matvec");
    for (int64_t a0 = 0; a0 < total; a0 += 65535) {
        const unsigned gy = unsigned(std::min<int64_t>(65535, total - a0));
        const dim3 grid{gx, gy, 1u}, block{128u, 1u, 1u};
        if (bf16) {
            fp_expert_matvec_k<__nv_bfloat16><<<grid, block, 0, s>>>(
                static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, ids, a0, topk, per_expert_input);
        } else {
            fp_expert_matvec_k<__half><<<grid, block, 0, s>>>(
                static_cast<const __half *>(w), x, y, rows, k, ids, a0, topk, per_expert_input);
        }
        tqllm_hip::check_launch("fp_expert_matvec");
    }
}

}  // namespace tqllm_cuda
