// Native AMD ROCm/HIP wave32 MXFP8 (GGML_MXFP8) dense weight kernels and load-time BF16/F16 -> MXFP8 requantizer
// (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Row layout matches CUDA mxfp8.cpp: k E4M3fn bytes followed by k / 32 UE8M0 scale bytes per row (cols % 32 == 0).
// Matvec uses native v_cvt_pk_f32_fp8 + FP32 FMA on gfx12xx (and a 512B LDS FP16 LUT + v_dot2acc_f32_f16 on gfx11xx),
// splitk4 for low-row wide-K projections, RDNA4 512-multiple grid.x cliff padding, and column-independent reduction
// order so output bits never depend on batch width.
#include "mxfp8_hip.cuh"
#include "device_caps.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

using tqllm_hip::dispatch_matvec_tiles;
using tqllm_hip::dot16_h2_scalar;
using tqllm_hip::dot16_h2_vec;
using tqllm_hip::e4m3_to_f32_sw;
using tqllm_hip::e4m3_u32_to_f32x4;
using tqllm_hip::e8m0_to_f32;
using tqllm_hip::f16x2;
using tqllm_hip::f32_to_e4m3_sat;
using tqllm_hip::kMaxMxfp8Finite;
using tqllm_hip::mxfp8_ue8m0_from_amax;
using tqllm_hip::pad_grid_x;
using tqllm_hip::to_f;

#if !defined(__GFX12__)
__device__ __forceinline__ void init_e4m3_f16_lut(__half (&lut)[256]) {
    const int tid = int(threadIdx.x);
    lut[tid] = __float2half_rn(e4m3_to_f32_sw(uint8_t(tid)));
    lut[tid + 128] = __float2half_rn(e4m3_to_f32_sw(uint8_t(tid + 128)));
}
#endif

template <typename SrcT>
__global__ void __launch_bounds__(256) dense_requant_mxfp8_row_k(
    const SrcT * __restrict__ src, uint8_t * __restrict__ dst_w, int r0, int rows, int k
) {
    const int r = r0 + int(blockIdx.x);
    if (r >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = k >> 5;
    const SrcT * wr = src + size_t(r) * size_t(k);
    uint8_t * dr = dst_w + size_t(r) * (size_t(k) + size_t(nb));
    for (int b = warp; b < nb; b += 8) {
        const float v_raw = to_f(wr[size_t(b) * 32u + size_t(lane)]);
        const float v = isnan(v_raw) ? 0.0f : fminf(kMaxMxfp8Finite, fmaxf(-kMaxMxfp8Finite, v_raw));
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, amax, o));
        uint8_t sc_u8 = 127u;
        float inv = 1.0f;
        mxfp8_ue8m0_from_amax(amax, sc_u8, inv);
        dr[size_t(b) * 32u + size_t(lane)] = (amax > 0.0f) ? f32_to_e4m3_sat(v * inv) : 0u;
        if (lane == 0) dr[size_t(k) + size_t(b)] = sc_u8;
    }
}

__global__ void __launch_bounds__(256) mxfp8_dequant_h_k(
    const uint8_t * __restrict__ w, __half * __restrict__ out, int k, int64_t ngroups
) {
    const int n_half = k >> 4;
    const size_t w_stride = size_t(k) + size_t(k >> 5);
    const bool vec16 = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out) | w_stride) & 15u) == 0u;
    for (int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; g < ngroups;
         g += int64_t(gridDim.x) * blockDim.x) {
        const int64_t r = g / n_half;
        const int hb = int(g % n_half);
        const uint8_t * wr = w + size_t(r) * w_stride;
        const float s = e8m0_to_f32(wr[size_t(k) + size_t(hb >> 1)]);
        uint4 raw{};
        if (vec16) {
            raw = *reinterpret_cast<const uint4 *>(wr + size_t(hb) * 16u);
        } else {
            std::memcpy(&raw, wr + size_t(hb) * 16u, sizeof(raw));
        }
        const uint32_t wu[4] = {raw.x, raw.y, raw.z, raw.w};
        __align__(16) __half v[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float f0, f1, f2, f3;
            e4m3_u32_to_f32x4(wu[q], f0, f1, f2, f3);
            v[4 * q + 0] = __float2half_rn(f0 * s);
            v[4 * q + 1] = __float2half_rn(f1 * s);
            v[4 * q + 2] = __float2half_rn(f2 * s);
            v[4 * q + 3] = __float2half_rn(f3 * s);
        }
        if (vec16) {
            uint4 o0, o1;
            std::memcpy(&o0, v, sizeof(o0));
            std::memcpy(&o1, v + 8, sizeof(o1));
            reinterpret_cast<uint4 *>(out)[g * 2] = o0;
            reinterpret_cast<uint4 *>(out)[g * 2 + 1] = o1;
        } else {
            std::memcpy(out + size_t(g) * 16u, v, sizeof(v));
        }
    }
}

#if defined(__GFX12__)
__device__ __forceinline__ void decode_mxfp8_16_f32(uint4 wv, float (&wf)[16]) {
    const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        e4m3_u32_to_f32x4(wu[q], wf[4 * q + 0], wf[4 * q + 1], wf[4 * q + 2], wf[4 * q + 3]);
    }
}

__device__ __forceinline__ float dot16_f32_vec(const float (&wf)[16], const __half * __restrict__ x16) {
    const uint4 xv0 = *reinterpret_cast<const uint4 *>(x16);
    const uint4 xv1 = *reinterpret_cast<const uint4 *>(x16 + 8);
    const uint32_t xu[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        __half2 h2;
        std::memcpy(&h2, &xu[j], sizeof(h2));
        const float2 xf = __half22float2(h2);
        dot = fmaf(wf[2 * j], xf.x, dot);
        dot = fmaf(wf[2 * j + 1], xf.y, dot);
    }
    return dot;
}

__device__ __forceinline__ float dot16_f32_scalar(const float (&wf)[16], const __half * __restrict__ x16) {
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        dot = fmaf(wf[j], __half2float(x16[j]), dot);
    }
    return dot;
}
#else
__device__ __forceinline__ void decode_mxfp8_16_h2(uint4 wv, const __half * __restrict__ lut, f16x2 (&wh)[8]) {
    uint8_t wb[16];
    std::memcpy(wb, &wv, sizeof(wb));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        _Float16 h0, h1;
        std::memcpy(&h0, &lut[wb[2 * j]], sizeof(h0));
        std::memcpy(&h1, &lut[wb[2 * j + 1]], sizeof(h1));
        wh[j] = f16x2{h0, h1};
    }
}
#endif

template <int N, bool Vec>
__device__ __forceinline__ void accum_mxfp8_16(
    uint4 wv, float s, const __half * __restrict__ lut, const __half * __restrict__ x,
    int k, size_t col, float (&acc)[N]
) {
#if defined(__GFX12__)
    (void) lut;
    float wf[16];
    decode_mxfp8_16_f32(wv, wf);
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const __half * xc = x + size_t(c) * size_t(k) + col;
        const float dot = Vec ? dot16_f32_vec(wf, xc) : dot16_f32_scalar(wf, xc);
        acc[c] = fmaf(dot, s, acc[c]);
    }
#else
    f16x2 wh[8];
    decode_mxfp8_16_h2(wv, lut, wh);
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const __half * xc = x + size_t(c) * size_t(k) + col;
        const float dot = Vec ? dot16_h2_vec(wh, xc) : dot16_h2_scalar(wh, xc);
        acc[c] = fmaf(dot, s, acc[c]);
    }
#endif
}

template <int N, bool F32>
__global__ void __launch_bounds__(128) mxfp8_matvec_k(
    const uint8_t * __restrict__ w, const __half * __restrict__ x, void * __restrict__ y,
    int rows, int k, int ldy
) {
#if !defined(__GFX12__)
    __shared__ __half lut[256];
    init_e4m3_f16_lut(lut);
    __syncthreads();
    const __half * lut_p = lut;
#else
    const __half * lut_p = nullptr;
#endif
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int n_half = k >> 4;
    const size_t w_stride = size_t(k) + size_t(k >> 5);
    const uint8_t * wr = w + size_t(row) * w_stride;
    const uint8_t * sr = wr + k;
    float acc[N] = {};
    const bool vec16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (vec16) {
        const uint4 * wr4 = reinterpret_cast<const uint4 *>(wr);
        for (int hb = lane; hb < n_half; hb += 32) {
            accum_mxfp8_16<N, true>(wr4[hb], e8m0_to_f32(sr[hb >> 1]), lut_p, x, k, size_t(hb) << 4, acc);
        }
    } else {
        for (int hb = lane; hb < n_half; hb += 32) {
            const size_t col = size_t(hb) << 4;
            uint4 wv;
            std::memcpy(&wv, wr + col, sizeof(wv));
            accum_mxfp8_16<N, false>(wv, e8m0_to_f32(sr[hb >> 1]), lut_p, x, k, col, acc);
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

template <int N, bool F32>
__global__ void __launch_bounds__(128) mxfp8_matvec_splitk4_k(
    const uint8_t * __restrict__ w, const __half * __restrict__ x, void * __restrict__ y,
    int rows, int k, int ldy
) {
    __shared__ float sm[4][N];
#if !defined(__GFX12__)
    __shared__ __half lut[256];
    init_e4m3_f16_lut(lut);
    __syncthreads();
    const __half * lut_p = lut;
#else
    const __half * lut_p = nullptr;
#endif
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int n_half = k >> 4;
    const size_t w_stride = size_t(k) + size_t(k >> 5);
    const uint8_t * wr = w + size_t(row) * w_stride;
    const uint4 * wr4 = reinterpret_cast<const uint4 *>(wr);
    const uint8_t * sr = wr + k;
    float acc[N] = {};
    for (int hb = warp * 32 + lane; hb < n_half; hb += 128) {
        accum_mxfp8_16<N, true>(wr4[hb], e8m0_to_f32(sr[hb >> 1]), lut_p, x, k, size_t(hb) << 4, acc);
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
        const float s = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
        const size_t idx = (col0 + size_t(lane)) * size_t(ldy) + size_t(row);
        if constexpr (F32) static_cast<float *>(y)[idx] = s;
        else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(s);
    }
}

template <bool F32>
void launch_mxfp8_matvec(const uint8_t * w, const __half * x, void * y,
                         int rows, int k, int n, cudaStream_t s, int ldy = 0) {
    tqllm::require_bf16("mxfp8_matvec");
    if (n < 1) throw std::invalid_argument("mxfp8_matvec: n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("mxfp8_matvec: k must be a multiple of 32");
    if (!w || !x || !y) throw std::invalid_argument("mxfp8_matvec: null pointer");
    if (ldy < 0 || (ldy > 0 && ldy < rows)) throw std::invalid_argument("mxfp8_matvec: invalid ldy");
    if (!ldy) ldy = rows;
    const size_t w_stride = size_t(k) + size_t(k >> 5);
    dispatch_matvec_tiles<F32>(n, k, ldy, x, y, "mxfp8_matvec",
                               [&]<int N>(const __half * xt, void * yt, unsigned gy) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(xt) | w_stride) & 15u) == 0u;
        const bool splitk4 = aligned16 && rows <= 2048 && k >= 2048;
        const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, "mxfp8_matvec");
        if (splitk4) {
            mxfp8_matvec_splitk4_k<N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, xt, yt, rows, k, ldy);
        } else {
            mxfp8_matvec_k<N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, xt, yt, rows, k, ldy);
        }
        tqllm_hip::check_launch("mxfp8_matvec");
    });
}

void launch_mxfp8_dequant(const uint8_t * w, __half * out, int rows, int k, cudaStream_t s) {
    tqllm::require_bf16("mxfp8_dequant_h");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("mxfp8_dequant_h: k must be a multiple of 32");
    if (!w || !out) throw std::invalid_argument("mxfp8_dequant_h: null pointer");
    const int64_t ng = int64_t(rows) * int64_t(k) / 16;
    const unsigned grid = unsigned(std::min<int64_t>((ng + 255) / 256, 65535));
    mxfp8_dequant_h_k<<<grid, 256, 0, s>>>(w, out, k, ng);
    tqllm_hip::check_launch("mxfp8_dequant_h");
}

}  // namespace

namespace tqllm_hip {

void dense_requant_mxfp8_from_fp(bool src_bf16, const void * src_dev, uint8_t * dst_w, int rows, int k, cudaStream_t s) {
    tqllm::require_bf16("dense_requant_from_fp");
    if (!src_dev || !dst_w || rows <= 0 || k <= 0 || (k & 31) != 0)
        throw std::invalid_argument("dense_requant_from_fp: invalid shape or pointer for MXFP8");
    for (int r0 = 0; r0 < rows; ) {
        const int nr = std::min(65535, rows - r0);
        if (src_bf16) {
            dense_requant_mxfp8_row_k<__nv_bfloat16><<<unsigned(nr), 256, 0, s>>>(
                static_cast<const __nv_bfloat16 *>(src_dev), dst_w, r0, rows, k);
        } else {
            dense_requant_mxfp8_row_k<__half><<<unsigned(nr), 256, 0, s>>>(
                static_cast<const __half *>(src_dev), dst_w, r0, rows, k);
        }
        tqllm_hip::check_launch("dense_requant_from_fp");
        r0 += nr;
    }
}

}  // namespace tqllm_hip

namespace tqllm::formats {
namespace {

// Dense MXFP8 (GGML_MXFP8 = 321) on AMD ROCm/HIP: rows of cols E4M3fn + cols/32 UE8M0 scales.
// Routed MXFP8 experts stay unregistered (has_expert_matvec() == false -> fail-closed via check_expert_support()).
struct Mxfp8Hip final : WeightFormat {
    const char * name() const override { return "MXFP8"; }
    Basis basis() const override { return Basis::Plain; }
    int max_exact_cols() const override { return 16; }
    int max_batch_cols() const override { return 16; }
    bool has_matvec_ld() const override { return true; }
    size_t row_bytes(int cols) const override {
        return (cols > 0 && (cols % 32) == 0) ? (size_t(cols) + size_t(cols) / 32u) : 0u;
    }
    int dequant_rows_h_align() const override { return 1; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        if (rows <= 0 || cols <= 0 || (cols % 32) != 0)
            throw std::invalid_argument("MXFP8: invalid matrix shape");
        const uint64_t rb = uint64_t(cols) + uint64_t(cols / 32);
        if (uint64_t(rows) > std::numeric_limits<size_t>::max() / rb || raw.size() != size_t(uint64_t(rows) * rb))
            throw std::invalid_argument("MXFP8: expected rows of cols E4M3 + cols/32 scales, cols % 32 == 0");
        return {up(raw.data(), raw.size()), GGML_MXFP8, rows, cols, nullptr, this};
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        launch_mxfp8_matvec<false>(static_cast<const uint8_t *>(m.p), x, y, m.rows, m.cols, n, s);
    }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        launch_mxfp8_matvec<false>(static_cast<const uint8_t *>(m.p), x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        launch_mxfp8_matvec<true>(static_cast<const uint8_t *>(m.p), x, y, m.rows, m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        launch_mxfp8_dequant(static_cast<const uint8_t *>(m.p), out, m.rows, m.cols, s);
    }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        if (!m.p || m.aux || !out || m.rows <= 0 || m.cols <= 0 || (m.cols % 32) != 0) return false;
        if (row0 < 0 || nrows < 0 || row0 > m.rows || nrows > m.rows - row0) return false;
        if (nrows == 0) return true;
        const auto * src = static_cast<const uint8_t *>(m.p) + size_t(row0) * row_bytes(m.cols);
        launch_mxfp8_dequant(src, out, nrows, m.cols, s);
        return true;
    }
};

}  // namespace

void register_mxfp8() {
    register_weight_format(GGML_MXFP8, std::make_unique<Mxfp8Hip>());
}

}  // namespace tqllm::formats
