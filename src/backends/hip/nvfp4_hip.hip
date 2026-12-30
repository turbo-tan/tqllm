// Native AMD ROCm/HIP wave32 NVF4 (engine id 1018) and GGML_NVFP4G (type 323) dense weight kernels and load-time
// BF16/F16 -> NVF4 requantizer (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Layout matches CUDA q4.cpp (Nvf4 / NVFP4G) and fp.cu (dense_requant_from_fp dst_fmt == 2):
//   - m.p:   [rows, cols / 2] packed OCP E2M1 nibbles (low nibble = even weight, high nibble = odd weight).
//   - m.aux: [rows, cols / 16 + 4] cols / 16 positive OCP E4M3fn group scales followed by 1 FP32 global row scale.
// Matvec decodes E2M1 pairs directly to IEEE FP16x2 via v_perm_b32, accumulates via v_dot2_f32_f16 / v_dot2acc_f32_f16,
// decodes E4M3 group scales via native v_cvt_pk_f32_fp8 on gfx12xx (or a 1 KiB LDS float LUT on gfx11xx), uses splitk4
// for low-row wide-K projections, RDNA4 512-multiple grid.x cliff padding, and column-independent reduction order.
#include "nvfp4_hip.cuh"
#include "device_caps.hpp"
#include "gguf.hpp"
#include "hip_device.cuh"
#include "mxfp8_hip.cuh"
#include "parallel_blocks.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint32_t kIdNvf4 = 1018u;
// Max finite magnitude guaranteeing finite FP16 dequantization: 6 * 256 * 40 = 61440 < 65504.
constexpr float kMaxNvfp4Finite = 6.0f * 256.0f * 40.0f;

using tqllm_hip::dispatch_matvec_tiles;
using tqllm_hip::dot16_h2_scalar;
using tqllm_hip::dot16_h2_vec;
using tqllm_hip::e4m3_to_f32_sw;
using tqllm_hip::f16x2;
using tqllm_hip::f32_to_e4m3_sat;
using tqllm_hip::pad_grid_x;
using tqllm_hip::to_f;

// Decode two OCP E2M1 nibbles ({0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 3) directly into packed IEEE FP16x2 bits.
// Low bytes of FP16({0..6}) are all 0x00 (byte 0 of 0x3E3C3800u); high bytes are {00,38,3C,3E,40,42,44,46}.
__device__ __forceinline__ uint32_t nvfp4_e2m1_f16x2(uint32_t n0, uint32_t n1) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = ((n0 & 7u) << 8) | ((n1 & 7u) << 24);
    const uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    return mag | ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
#else
    static constexpr uint16_t kE2M1F16[8] = {0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    const uint32_t h0 = uint32_t(kE2M1F16[n0 & 7u]) | ((n0 & 8u) << 12);
    const uint32_t h1 = uint32_t(kE2M1F16[n1 & 7u]) | ((n1 & 8u) << 12);
    return h0 | (h1 << 16);
#endif
}

__device__ __forceinline__ void decode_nvfp4_16_h2(uint32_t w0, uint32_t w1, f16x2 (&wh)[8]) {
    const uint32_t u[8] = {
        nvfp4_e2m1_f16x2(w0 & 15u, (w0 >> 4) & 15u),
        nvfp4_e2m1_f16x2((w0 >> 8) & 15u, (w0 >> 12) & 15u),
        nvfp4_e2m1_f16x2((w0 >> 16) & 15u, (w0 >> 20) & 15u),
        nvfp4_e2m1_f16x2((w0 >> 24) & 15u, w0 >> 28),
        nvfp4_e2m1_f16x2(w1 & 15u, (w1 >> 4) & 15u),
        nvfp4_e2m1_f16x2((w1 >> 8) & 15u, (w1 >> 12) & 15u),
        nvfp4_e2m1_f16x2((w1 >> 16) & 15u, (w1 >> 20) & 15u),
        nvfp4_e2m1_f16x2((w1 >> 24) & 15u, w1 >> 28),
    };
    std::memcpy(wh, u, sizeof(wh));
}

__device__ __forceinline__ float decode_e4m3_scalar(uint8_t b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return __builtin_amdgcn_cvt_pk_f32_fp8(uint32_t(b), false)[0];
#else
    return e4m3_to_f32_sw(b);
#endif
}

#if !defined(__GFX12__)
__device__ __forceinline__ void init_e4m3_f32_lut(float (&lut)[256]) {
    const int tid = int(threadIdx.x);
    lut[tid] = e4m3_to_f32_sw(uint8_t(tid));
    lut[tid + 128] = e4m3_to_f32_sw(uint8_t(tid + 128));
}
#endif

__device__ __forceinline__ void decode_e4m3_pair(uint16_t sc2, const float * __restrict__ lut, float & s0, float & s1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    (void) lut;
    const auto p = __builtin_amdgcn_cvt_pk_f32_fp8(uint32_t(sc2), false);
    s0 = p[0];
    s1 = p[1];
#else
    s0 = lut[sc2 & 0xFFu];
    s1 = lut[sc2 >> 8];
#endif
}

// Exact OCP E2M1 midpoint quantizer matching CUDA fp.cu::nvf4_quant_elem_fp (branchless for zero SGPR spill on gfx11).
__device__ __forceinline__ uint8_t nvf4_quant_elem_fp(float v) {
    const uint32_t sign = v < 0.0f ? 8u : 0u;
    const float a = fabsf(v);
    const uint32_t mag = uint32_t(a >= 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a >= 1.25f) +
                         uint32_t(a >= 1.75f) + uint32_t(a >= 2.5f) + uint32_t(a >= 3.5f) +
                         uint32_t(a >= 5.0f);
    return uint8_t(sign | mag);
}

__device__ __forceinline__ float sanitize_nvfp4(float v) {
    return isnan(v) ? 0.0f : fminf(kMaxNvfp4Finite, fmaxf(-kMaxNvfp4Finite, v));
}

template <typename SrcT>
__global__ void __launch_bounds__(256) dense_requant_nvfp4_row_k(
    const SrcT * __restrict__ src, uint8_t * __restrict__ dst_w, uint8_t * __restrict__ dst_aux,
    int r0, int rows, int k
) {
    const int r = r0 + int(blockIdx.x);
    if (r >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ng = k >> 4;
    const SrcT * wr = src + size_t(r) * size_t(k);
    uint8_t * cr = dst_w + size_t(r) * (size_t(k) >> 1);
    uint8_t * ar = dst_aux + size_t(r) * (size_t(ng) + 4u);

    float amax = 0.0f;
    for (size_t c = size_t(tid); c < size_t(k); c += 256u) {
        amax = fmaxf(amax, fabsf(sanitize_nvfp4(to_f(wr[c]))));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, amax, o));
    __shared__ float wmax[8];
    __shared__ float g_s;
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, wmax[i]);
        g_s = m > 0.0f ? (m / (6.0f * 256.0f)) : 1.0f;
        std::memcpy(ar + size_t(ng), &g_s, sizeof(g_s));
    }
    __syncthreads();

    const float gl = g_s;
    const float inv_gl = 1.0f / gl;
    const bool fin_inv_gl = isfinite(inv_gl);
    for (int g = tid; g < ng; g += 256) {
        float vals[16];
        float gm = 0.0f;
        const SrcT * gp = wr + size_t(g) * 16u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = sanitize_nvfp4(to_f(gp[j]));
            gm = fmaxf(gm, fabsf(vals[j]));
        }
        const float sf = gm > 0.0f ? ((fin_inv_gl ? (gm * inv_gl) : (gm / gl)) / 6.0f) : 0.0f;
        uint8_t sc = 0u;
        if (sf > 0.0f) {
            sc = uint8_t(f32_to_e4m3_sat(sf) & 0x7Fu);
            if (sc > 0x7Eu) sc = 0x7Eu;
        }
        const float step = decode_e4m3_scalar(sc) * gl;
        const float inv = step > 0.0f ? (1.0f / step) : 0.0f;
        const bool fin_inv = isfinite(inv);
        uint8_t packed[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float s0 = step > 0.0f ? (fin_inv ? (vals[2 * u] * inv) : (vals[2 * u] / step)) : 0.0f;
            const float s1 = step > 0.0f ? (fin_inv ? (vals[2 * u + 1] * inv) : (vals[2 * u + 1] / step)) : 0.0f;
            const uint8_t lo = nvf4_quant_elem_fp(s0);
            const uint8_t hi = nvf4_quant_elem_fp(s1);
            packed[u] = uint8_t(lo | (hi << 4));
        }
        uint64_t pk64 = 0u;
        std::memcpy(&pk64, packed, sizeof(pk64));
        std::memcpy(cr + size_t(g) * 8u, &pk64, sizeof(pk64));
        ar[g] = sc;
    }
}

__global__ void __launch_bounds__(256) nvfp4_dequant_h_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    __half * __restrict__ out, int r0, int rows, int k
) {
#if !defined(__GFX12__)
    __shared__ float lut[256];
    lut[threadIdx.x] = e4m3_to_f32_sw(uint8_t(threadIdx.x));
    __syncthreads();
#endif
    const int r = r0 + int(blockIdx.x);
    if (r >= rows) return;
    const int ng = k >> 4;
    const uint8_t * wr = w + size_t(r) * (size_t(k) >> 1);
    const uint8_t * ar = aux + size_t(r) * (size_t(ng) + 4u);
    __half * out_r = out + size_t(r) * size_t(k);
    float gl = 0.0f;
    std::memcpy(&gl, ar + size_t(ng), sizeof(gl));
    const bool vec_w = (reinterpret_cast<uintptr_t>(wr) & 7u) == 0u;
    const bool vec_o = (reinterpret_cast<uintptr_t>(out_r) & 15u) == 0u;
    for (int grp = int(threadIdx.x); grp < ng; grp += 256) {
#if defined(__GFX12__)
        const float sc = decode_e4m3_scalar(ar[grp]);
#else
        const float sc = lut[ar[grp]];
#endif
        uint2 raw{};
        if (vec_w) {
            raw = reinterpret_cast<const uint2 *>(wr)[grp];
        } else {
            std::memcpy(&raw, wr + size_t(grp) * 8u, sizeof(raw));
        }
        f16x2 wh[8];
        decode_nvfp4_16_h2(raw.x, raw.y, wh);
        __align__(16) __half v[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            // Multiply E2M1 by E4M3 group scale before global scale (matches CUDA nvfp4.cu and avoids 0 * Inf = NaN).
            v[2 * j + 0] = __float2half_rn((float(wh[j][0]) * sc) * gl);
            v[2 * j + 1] = __float2half_rn((float(wh[j][1]) * sc) * gl);
        }
        if (vec_o) {
            uint4 o0, o1;
            std::memcpy(&o0, v, sizeof(o0));
            std::memcpy(&o1, v + 8, sizeof(o1));
            reinterpret_cast<uint4 *>(out_r)[grp * 2] = o0;
            reinterpret_cast<uint4 *>(out_r)[grp * 2 + 1] = o1;
        } else {
            std::memcpy(out_r + size_t(grp) * 16u, v, sizeof(v));
        }
    }
}

template <int N, bool Vec>
__device__ __forceinline__ void accum_nvfp4_32(
    uint4 wv, uint16_t sc2, const float * __restrict__ lut, const __half * __restrict__ x,
    int k, size_t col, float (&acc)[N]
) {
    float s0, s1;
    decode_e4m3_pair(sc2, lut, s0, s1);
    f16x2 wh0[8], wh1[8];
    decode_nvfp4_16_h2(wv.x, wv.y, wh0);
    decode_nvfp4_16_h2(wv.z, wv.w, wh1);
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const __half * xc = x + size_t(c) * size_t(k) + col;
        const float d0 = Vec ? dot16_h2_vec(wh0, xc) : dot16_h2_scalar(wh0, xc);
        const float d1 = Vec ? dot16_h2_vec(wh1, xc + 16) : dot16_h2_scalar(wh1, xc + 16);
        acc[c] = fmaf(d0, s0, fmaf(d1, s1, acc[c]));
    }
}

template <int N, bool F32>
__global__ void __launch_bounds__(128) nvfp4_matvec_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, void * __restrict__ y,
    int rows, int k, int ldy
) {
#if !defined(__GFX12__)
    __shared__ float lut[256];
    init_e4m3_f32_lut(lut);
    __syncthreads();
    const float * lut_p = lut;
#else
    const float * lut_p = nullptr;
#endif
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int n_blk32 = k >> 5;
    const int ng = k >> 4;
    const uint8_t * wr = w + size_t(row) * (size_t(k) >> 1);
    const uint8_t * ar = aux + size_t(row) * (size_t(ng) + 4u);
    float acc[N] = {};
    const bool vec16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (vec16) {
        const uint4 * wr4 = reinterpret_cast<const uint4 *>(wr);
        for (int b = lane; b < n_blk32; b += 32) {
            uint16_t sc2 = 0u;
            std::memcpy(&sc2, ar + size_t(b) * 2u, sizeof(sc2));
            accum_nvfp4_32<N, true>(wr4[b], sc2, lut_p, x, k, size_t(b) << 5, acc);
        }
    } else {
        for (int b = lane; b < n_blk32; b += 32) {
            uint4 wv;
            std::memcpy(&wv, wr + size_t(b) * 16u, sizeof(wv));
            uint16_t sc2 = 0u;
            std::memcpy(&sc2, ar + size_t(b) * 2u, sizeof(sc2));
            accum_nvfp4_32<N, false>(wv, sc2, lut_p, x, k, size_t(b) << 5, acc);
        }
    }
    float gl = 0.0f;
    if (lane == 0) std::memcpy(&gl, ar + size_t(ng), sizeof(gl));
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) {
            const float out_v = v * gl;
            const size_t idx = (col0 + size_t(c)) * size_t(ldy) + size_t(row);
            if constexpr (F32) static_cast<float *>(y)[idx] = out_v;
            else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(out_v);
        }
    }
}

template <int N, bool F32>
__global__ void __launch_bounds__(128) nvfp4_matvec_splitk4_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, void * __restrict__ y,
    int rows, int k, int ldy
) {
    __shared__ float sm[4][N];
#if !defined(__GFX12__)
    __shared__ float lut[256];
    init_e4m3_f32_lut(lut);
    __syncthreads();
    const float * lut_p = lut;
#else
    const float * lut_p = nullptr;
#endif
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int n_blk32 = k >> 5;
    const int ng = k >> 4;
    const uint4 * wr4 = reinterpret_cast<const uint4 *>(w + size_t(row) * (size_t(k) >> 1));
    const uint8_t * ar = aux + size_t(row) * (size_t(ng) + 4u);
    float acc[N] = {};
    for (int b = warp * 32 + lane; b < n_blk32; b += 128) {
        uint16_t sc2 = 0u;
        std::memcpy(&sc2, ar + size_t(b) * 2u, sizeof(sc2));
        accum_nvfp4_32<N, true>(wr4[b], sc2, lut_p, x, k, size_t(b) << 5, acc);
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) sm[warp][c] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
        float gl = 0.0f;
        std::memcpy(&gl, ar + size_t(ng), sizeof(gl));
        const float out_v = (sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane]) * gl;
        const size_t idx = (col0 + size_t(lane)) * size_t(ldy) + size_t(row);
        if constexpr (F32) static_cast<float *>(y)[idx] = out_v;
        else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(out_v);
    }
}

template <bool F32>
void launch_nvfp4_matvec(const uint8_t * w, const uint8_t * aux, const __half * x, void * y,
                         int rows, int k, int n, cudaStream_t s, int ldy = 0) {
    tqllm::require_bf16("nvfp4_matvec");
    if (n < 1) throw std::invalid_argument("nvfp4_matvec: n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("nvfp4_matvec: k must be a multiple of 32");
    if (!w || !aux || !x || !y) throw std::invalid_argument("nvfp4_matvec: null pointer");
    if (ldy < 0 || (ldy > 0 && ldy < rows)) throw std::invalid_argument("nvfp4_matvec: invalid ldy");
    if (!ldy) ldy = rows;
    dispatch_matvec_tiles<F32>(n, k, ldy, x, y, "nvfp4_matvec",
                               [&]<int N>(const __half * xt, void * yt, unsigned gy) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(xt)) & 15u) == 0u;
        const bool splitk4 = aligned16 && rows <= 2048 && k >= 2048;
        const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, "nvfp4_matvec");
        if (splitk4) {
            nvfp4_matvec_splitk4_k<N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, aux, xt, yt, rows, k, ldy);
        } else {
            nvfp4_matvec_k<N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, aux, xt, yt, rows, k, ldy);
        }
        tqllm_hip::check_launch("nvfp4_matvec");
    });
}

void launch_nvfp4_dequant(const uint8_t * w, const uint8_t * aux, __half * out, int rows, int k, cudaStream_t s) {
    tqllm::require_bf16("nvfp4_dequant_h");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("nvfp4_dequant_h: k must be a multiple of 32");
    if (!w || !aux || !out) throw std::invalid_argument("nvfp4_dequant_h: null pointer");
    for (int r0 = 0; r0 < rows; ) {
        const int nr = std::min(65535, rows - r0);
        nvfp4_dequant_h_k<<<unsigned(nr), 256, 0, s>>>(w, aux, out, r0, rows, k);
        tqllm_hip::check_launch("nvfp4_dequant_h");
        r0 += nr;
    }
}

}  // namespace

namespace tqllm_hip {

void dense_requant_nvfp4_from_fp(bool src_bf16, const void * src_dev, uint8_t * dst_w, void * dst_aux,
                                 int rows, int k, cudaStream_t s) {
    tqllm::require_bf16("dense_requant_from_fp");
    if (!src_dev || !dst_w || !dst_aux || rows <= 0 || k <= 0 || (k % 64) != 0)
        throw std::invalid_argument("dense_requant_from_fp: invalid shape or pointer for NVF4");
    auto * aux_u8 = static_cast<uint8_t *>(dst_aux);
    for (int r0 = 0; r0 < rows; ) {
        const int nr = std::min(65535, rows - r0);
        if (src_bf16) {
            dense_requant_nvfp4_row_k<__nv_bfloat16><<<unsigned(nr), 256, 0, s>>>(
                static_cast<const __nv_bfloat16 *>(src_dev), dst_w, aux_u8, r0, rows, k);
        } else {
            dense_requant_nvfp4_row_k<__half><<<unsigned(nr), 256, 0, s>>>(
                static_cast<const __half *>(src_dev), dst_w, aux_u8, r0, rows, k);
        }
        tqllm_hip::check_launch("dense_requant_from_fp");
        r0 += nr;
    }
}

}  // namespace tqllm_hip

namespace tqllm::formats {
namespace {

// Dense NVF4 (engine id 1018) on AMD ROCm/HIP: rows of cols/2 E2M1 nibble bytes + cols/16 E4M3 scales + F32 global.
// Routed NVF4 experts stay unregistered (has_expert_matvec() == false -> fail-closed via check_expert_support()).
struct Nvf4Hip final : ContiguousRowsWeightFormat {
    const char * name() const override { return "NVF4"; }
    Basis basis() const override { return Basis::Plain; }
    // Dense-only on HIP: return nullptr from expert_format() so routed-expert banks fail closed immediately.
    const WeightFormat * expert_format() const override { return nullptr; }
    int max_exact_cols() const override { return 16; }
    int max_batch_cols() const override { return 16; }
    bool has_matvec_ld() const override { return true; }
    size_t row_bytes(int cols) const override {
        return (cols > 0 && (cols % 32) == 0) ? (size_t(cols) / 2u) : 0u;
    }
    size_t aux_row_bytes(int cols) const override {
        return (cols > 0 && (cols % 32) == 0) ? (size_t(cols) / 16u + 4u) : 0u;
    }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("NVF4 is produced by the NVFP4G loader or load_dense_requant");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        launch_nvfp4_matvec<false>(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux),
                                   x, y, m.rows, m.cols, n, s);
    }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        launch_nvfp4_matvec<false>(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux),
                                   x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        launch_nvfp4_matvec<true>(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux),
                                  x, y, m.rows, m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        launch_nvfp4_dequant(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux),
                             out, m.rows, m.cols, s);
    }
};

// GGUF NVFP4G (type 323) loader -> NVF4 (1018): per-128-weight blocks (4B F32 global, 8B E4M3 scales, 64B E2M1 codes).
// Dense-only on HIP: expert_format() returns nullptr so expert_proj_layout / MixedExpertCache fail closed immediately
// (matching Fitq2Format; revert to default `this` only if routed NVFP4 expert kernels are ported).
struct Nvfp4gHip final : WeightFormat {
    const WeightFormat * nvf4 = nullptr;
    explicit Nvfp4gHip(const WeightFormat * f) : nvf4(f) {}
    const char * name() const override { return "NVFP4G"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * expert_format() const override { return nullptr; }
    const WeightFormat * runtime_expert_format() const override { return nvf4; }
    size_t row_bytes(int cols) const override {
        return (cols > 0 && (cols % 128) == 0) ? nvf4->row_bytes(cols) : 0u;
    }
    size_t aux_row_bytes(int cols) const override {
        return (cols > 0 && (cols % 128) == 0) ? nvf4->aux_row_bytes(cols) : 0u;
    }
    enum class RowErr : uint8_t { Ok = 0, MixedGlobal = 1, BadScale = 2 };
    static RowErr repack_row(const uint8_t * row, int nb, int cols, uint8_t * wr, uint8_t * ar) {
        float gl = 0.0f;
        std::memcpy(&gl, row, sizeof(gl));
        if (!std::isfinite(gl)) return RowErr::BadScale;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = row + size_t(b) * 76u;
            if (b && std::memcmp(blk, row, 4u) != 0) return RowErr::MixedGlobal;
            for (int g = 0; g < 8; ++g) {
                if ((blk[4u + size_t(g)] & 0x7Fu) == 0x7Fu) return RowErr::BadScale;
            }
            std::memcpy(ar + size_t(b) * 8u, blk + 4u, 8u);
            std::memcpy(wr + size_t(b) * 64u, blk + 12u, 64u);
        }
        std::memcpy(ar + size_t(cols) / 16u, row, 4u);
        return RowErr::Ok;
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        if (rows <= 0 || cols <= 0 || (cols % 128) != 0)
            throw std::invalid_argument("NVFP4G: invalid matrix shape (requires cols % 128 == 0)");
        const uint64_t nb = uint64_t(cols / 128);
        const uint64_t row_in = nb * 76u;
        if (uint64_t(rows) > std::numeric_limits<size_t>::max() / row_in || raw.size() != size_t(uint64_t(rows) * row_in))
            throw std::invalid_argument("NVFP4G: tensor size does not match its shape");
        const size_t w_rb = size_t(cols) / 2u;
        const size_t a_rb = size_t(cols) / 16u + 4u;
        std::vector<uint8_t> w(size_t(rows) * w_rb);
        std::vector<uint8_t> a(size_t(rows) * a_rb);
        std::atomic<uint8_t> err{0u};
        tqllm::parallel_blocks(int64_t(rows), [&](int64_t r) {
            const RowErr e = repack_row(reinterpret_cast<const uint8_t *>(raw.data()) + size_t(r) * size_t(row_in),
                                        int(nb), cols, w.data() + size_t(r) * w_rb, a.data() + size_t(r) * a_rb);
            if (e != RowErr::Ok) {
                uint8_t zero = 0u;
                (void) err.compare_exchange_strong(zero, uint8_t(e), std::memory_order_relaxed);
            }
        });
        const RowErr got_err = static_cast<RowErr>(err.load(std::memory_order_relaxed));
        if (got_err == RowErr::MixedGlobal)
            throw std::runtime_error("NVFP4G: a row has more than one global scale");
        if (got_err == RowErr::BadScale)
            throw std::runtime_error("NVFP4G: non-finite global scale or NaN E4M3 group scale");
        const void * p = up(w.data(), w.size());
        const void * aux = up(a.data(), a.size());
        return {p, kIdNvf4, rows, cols, aux, nvf4};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("NVFP4G is a loader; matrices run as NVF4");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("NVFP4G is a loader; matrices run as NVF4");
    }
};

}  // namespace

// Registers NVF4 (1018) and GGML_NVFP4G (323) dense weight formats on HIP; other CUDA Q4/IQ4 formats stay unregistered.
void register_q4() {
    auto nvf4 = std::make_unique<Nvf4Hip>();
    const WeightFormat * nvf4_ptr = nvf4.get();
    register_weight_format(kIdNvf4, std::move(nvf4));
    register_weight_format(GGML_NVFP4G, std::make_unique<Nvfp4gHip>(nvf4_ptr));
}

}  // namespace tqllm::formats
