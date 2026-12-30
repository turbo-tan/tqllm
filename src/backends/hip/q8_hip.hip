// Native AMD ROCm/HIP wave32 Q8_0 / Q8E dense weight kernels and load-time BF16/F16 -> Q8E requantizer
// (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// One wave32 per row (or 4 warps/row splitk4 for small rows with wide K), exact FP16-input dot product via native
// v_dot2_f32_f16 / v_dot2acc_f32_f16 with FP32 accumulation, and RDNA4 512-multiple grid.x cliff padding. Each column
// keeps its own accumulator, lane walk, and reduction tree so output bits are independent of batch width.
#include "hip_device.cuh"
#include "device_caps.hpp"
#include "gguf.hpp"
#include "parallel_blocks.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kIdQ8e = 1020u;

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
using tqllm_hip::out_col;
using tqllm_hip::pad_grid_x;
using tqllm_hip::to_f;

__device__ __forceinline__ float fdot2_h2(f16x2 a, f16x2 b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return acc + float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]);
#endif
}

__device__ __forceinline__ void unpack_i8_16_to_f16x2(const int8_t (&qb)[16], f16x2 (&wh)[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        wh[j] = f16x2{static_cast<_Float16>(qb[2 * j]), static_cast<_Float16>(qb[2 * j + 1])};
    }
}

__device__ __forceinline__ float dot16_vec(const f16x2 (&wh)[8], const __half * __restrict__ x16) {
    const uint4 xv0 = *reinterpret_cast<const uint4 *>(x16);
    const uint4 xv1 = *reinterpret_cast<const uint4 *>(x16 + 8);
    f16x2 xh0[4], xh1[4];
    std::memcpy(xh0, &xv0, sizeof(xh0));
    std::memcpy(xh1, &xv1, sizeof(xh1));
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) dot = fdot2_h2(wh[j], xh0[j], dot);
#pragma unroll
    for (int j = 0; j < 4; ++j) dot = fdot2_h2(wh[4 + j], xh1[j], dot);
    return dot;
}

__device__ __forceinline__ float dot16_scalar(const f16x2 (&wh)[8], const __half * __restrict__ x16) {
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        f16x2 xh;
        std::memcpy(&xh, x16 + 2 * j, sizeof(xh));
        dot = fdot2_h2(wh[j], xh, dot);
    }
    return dot;
}

// Max FP16 scale d = 515.5 ensures 127 * d = 65468.5 < 65520 so every dequantized FP16 weight is finite
// (F16 65504 would otherwise round scale to 516 -> 127 * 516 = 65532 -> +Inf; huge BF16 / +/-Inf -> +Inf * 0 = NaN).
constexpr float kMaxQ8Finite = 127.0f * 515.5f;

template <typename SrcT>
__global__ void __launch_bounds__(256) dense_requant_q8e_row_k(
    const SrcT * __restrict__ src, uint8_t * __restrict__ dst_w, __half * __restrict__ dst_aux,
    int r0, int rows, int k
) {
    const int r = r0 + int(blockIdx.x);
    if (r >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = k >> 5;
    const SrcT * wr = src + size_t(r) * size_t(k);
    uint8_t * dr = dst_w + size_t(r) * size_t(k);
    __half * ar = dst_aux + size_t(r) * size_t(nb);
    for (int b = warp; b < nb; b += 8) {
        const float v_raw = to_f(wr[size_t(b) * 32u + size_t(lane)]);
        const float v = isnan(v_raw) ? 0.0f : fminf(kMaxQ8Finite, fmaxf(-kMaxQ8Finite, v_raw));
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, amax, o));
        const __half dh = __float2half_rn(amax / 127.0f);
        const float d = __half2float(dh);
        const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        const float scaled = fminf(127.0f, fmaxf(-127.0f, v * inv));
        const int q = __float2int_rn(scaled);
        dr[size_t(b) * 32u + size_t(lane)] = uint8_t(int8_t(q));
        if (lane == 0) ar[b] = dh;
    }
}

__global__ void __launch_bounds__(256) q8e_dequant_h_k(
    const int8_t * __restrict__ w8, const __half * __restrict__ sc, __half * __restrict__ out, int64_t ngroups
) {
    const bool vec16 = ((reinterpret_cast<uintptr_t>(w8) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u;
    for (int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; g < ngroups;
         g += int64_t(gridDim.x) * blockDim.x) {
        const float s = __half2float(sc[g >> 1]);
        if (vec16) {
            const uint4 raw = reinterpret_cast<const uint4 *>(w8)[g];
            int8_t q[16];
            std::memcpy(q, &raw, sizeof(q));
            __align__(16) __half v[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) v[e] = __float2half_rn(float(q[e]) * s);
            uint4 o0, o1;
            std::memcpy(&o0, v, sizeof(o0));
            std::memcpy(&o1, v + 8, sizeof(o1));
            reinterpret_cast<uint4 *>(out)[g * 2] = o0;
            reinterpret_cast<uint4 *>(out)[g * 2 + 1] = o1;
        } else {
            const int8_t * q = w8 + g * 16;
            __half * dst = out + g * 16;
#pragma unroll
            for (int e = 0; e < 16; ++e) dst[e] = __float2half_rn(float(q[e]) * s);
        }
    }
}

template <int N, bool F32>
__global__ void __launch_bounds__(128) q8e_matvec_k(
    const int8_t * __restrict__ w, const __half * __restrict__ sc, const __half * __restrict__ x,
    void * __restrict__ y, int rows, int k, int ldy
) {
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int n_half = k >> 4;
    const int8_t * wr = w + size_t(row) * size_t(k);
    const __half * sr = sc + size_t(row) * size_t(k >> 5);
    float acc[N] = {};
    const bool vec16 = ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    if (vec16) {
        const uint4 * wr4 = reinterpret_cast<const uint4 *>(wr);
        for (int hb = lane; hb < n_half; hb += 32) {
            const uint4 wv = wr4[hb];
            int8_t qb[16];
            std::memcpy(qb, &wv, sizeof(qb));
            f16x2 wh[8];
            unpack_i8_16_to_f16x2(qb, wh);
            const float s = __half2float(sr[hb >> 1]);
            const size_t col = size_t(hb) << 4;
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const float dot = dot16_vec(wh, x + size_t(c) * size_t(k) + col);
                acc[c] = fmaf(dot, s, acc[c]);
            }
        }
    } else {
        for (int hb = lane; hb < n_half; hb += 32) {
            const size_t col = size_t(hb) << 4;
            int8_t qb[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) qb[e] = wr[col + size_t(e)];
            f16x2 wh[8];
            unpack_i8_16_to_f16x2(qb, wh);
            const float s = __half2float(sr[hb >> 1]);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const float dot = dot16_scalar(wh, x + size_t(c) * size_t(k) + col);
                acc[c] = fmaf(dot, s, acc[c]);
            }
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
__global__ void __launch_bounds__(128) q8e_matvec_splitk4_k(
    const int8_t * __restrict__ w, const __half * __restrict__ sc, const __half * __restrict__ x,
    void * __restrict__ y, int rows, int k, int ldy
) {
    __shared__ float sm[4][N];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int n_half = k >> 4;
    const uint4 * wr4 = reinterpret_cast<const uint4 *>(w + size_t(row) * size_t(k));
    const __half * sr = sc + size_t(row) * size_t(k >> 5);
    float acc[N] = {};
    for (int hb = warp * 32 + lane; hb < n_half; hb += 128) {
        const uint4 wv = wr4[hb];
        int8_t qb[16];
        std::memcpy(qb, &wv, sizeof(qb));
        f16x2 wh[8];
        unpack_i8_16_to_f16x2(qb, wh);
        const float s = __half2float(sr[hb >> 1]);
        const size_t col = size_t(hb) << 4;
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const float dot = dot16_vec(wh, x + size_t(c) * size_t(k) + col);
            acc[c] = fmaf(dot, s, acc[c]);
        }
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

template <bool F32, int N>
void launch_tile_n(bool splitk4, unsigned gx, const int8_t * w, const __half * sc, const __half * x,
                   void * y, int rows, int k, unsigned gy, cudaStream_t s, int ldy) {
    if (splitk4) {
        q8e_matvec_splitk4_k<N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, sc, x, y, rows, k, ldy);
    } else {
        q8e_matvec_k<N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, sc, x, y, rows, k, ldy);
    }
    tqllm_hip::check_launch("q8e_matvec");
}

template <bool F32>
void launch_tile(const int8_t * w, const __half * sc, const __half * x, void * y,
                 int rows, int k, int n, unsigned gy, cudaStream_t s, int ldy) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    const bool splitk4 = aligned16 && rows <= 2048 && k >= 2048;
    const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, "q8e_matvec");
    switch (n) {
        case 1:  launch_tile_n<F32, 1>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 2:  launch_tile_n<F32, 2>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 3:  launch_tile_n<F32, 3>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 4:  launch_tile_n<F32, 4>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 5:  launch_tile_n<F32, 5>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 6:  launch_tile_n<F32, 6>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 7:  launch_tile_n<F32, 7>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 8:  launch_tile_n<F32, 8>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 9:  launch_tile_n<F32, 9>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 10: launch_tile_n<F32, 10>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 11: launch_tile_n<F32, 11>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 12: launch_tile_n<F32, 12>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 13: launch_tile_n<F32, 13>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 14: launch_tile_n<F32, 14>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 15: launch_tile_n<F32, 15>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        case 16: launch_tile_n<F32, 16>(splitk4, gx, w, sc, x, y, rows, k, gy, s, ldy); return;
        default: throw std::invalid_argument("q8e_matvec: invalid column tile");
    }
}

template <bool F32>
void launch_q8e_matvec(const int8_t * w, const __half * sc, const __half * x, void * y,
                       int rows, int k, int n, cudaStream_t s, int ldy = 0) {
    tqllm::require_bf16("q8e_matvec");
    if (n < 1) throw std::invalid_argument("q8e_matvec: n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("q8e_matvec: k must be a multiple of 32");
    if (!w || !sc || !x || !y) throw std::invalid_argument("q8e_matvec: null pointer");
    if (ldy < 0 || (ldy > 0 && ldy < rows)) throw std::invalid_argument("q8e_matvec: invalid ldy");
    if (!ldy) ldy = rows;
    int c0 = 0;
    while (n - c0 >= 16) {
        const int tiles = std::min((n - c0) / 16, 65535);
        launch_tile<F32>(w, sc, x + size_t(c0) * size_t(k), out_col<F32>(y, c0, ldy),
                         rows, k, 16, unsigned(tiles), s, ldy);
        c0 += tiles * 16;
    }
    if (c0 < n) {
        launch_tile<F32>(w, sc, x + size_t(c0) * size_t(k), out_col<F32>(y, c0, ldy),
                         rows, k, n - c0, 1u, s, ldy);
    }
}

void launch_q8e_dequant(const int8_t * w8, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    tqllm::require_bf16("q8e_dequant_h");
    if (rows <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("q8e_dequant_h: k must be a multiple of 32");
    if (!w8 || !sc || !out) throw std::invalid_argument("q8e_dequant_h: null pointer");
    const int64_t ng = int64_t(rows) * int64_t(k) / 16;
    const unsigned grid = unsigned(std::min<int64_t>((ng + 255) / 256, 65535));
    q8e_dequant_h_k<<<grid, 256, 0, s>>>(w8, sc, out, ng);
    tqllm_hip::check_launch("q8e_dequant_h");
}

}  // namespace

namespace tqllm_cuda {

void dense_requant_from_fp(bool src_bf16, int dst_fmt, const void * src_dev, uint8_t * dst_w, void * dst_aux,
                           int rows, int k, cudaStream_t s) {
    if (dst_fmt < 0 || dst_fmt > 2)
        throw std::invalid_argument("dense_requant_from_fp: dst_fmt must be 0 (Q8E), 1 (MXFP8), or 2 (NVF4)");
    if (dst_fmt != 0)
        throw std::runtime_error("dense_requant_from_fp: MXFP8/NVF4 not supported on the HIP backend yet");
    tqllm::require_bf16("dense_requant_from_fp");
    if (!src_dev || !dst_w || !dst_aux || rows <= 0 || k <= 0 || (k % 64) != 0)
        throw std::invalid_argument("dense_requant_from_fp: invalid shape or pointer for Q8E");
    auto * aux_h = static_cast<__half *>(dst_aux);
    for (int r0 = 0; r0 < rows; ) {
        const int nr = std::min(65535, rows - r0);
        if (src_bf16) {
            dense_requant_q8e_row_k<__nv_bfloat16><<<unsigned(nr), 256, 0, s>>>(
                static_cast<const __nv_bfloat16 *>(src_dev), dst_w, aux_h, r0, rows, k);
        } else {
            dense_requant_q8e_row_k<__half><<<unsigned(nr), 256, 0, s>>>(
                static_cast<const __half *>(src_dev), dst_w, aux_h, r0, rows, k);
        }
        tqllm_hip::check_launch("dense_requant_from_fp");
        r0 += nr;
    }
}

}  // namespace tqllm_cuda

namespace tqllm::formats {
namespace {

// Compact Q8E (engine id 1020): int8 per weight + 1 FP16 scale per 32 weights (34 B/32).
// Handles every cols % 32 == 0 dense matrix natively on wave32 HIP without I8H scale duplication.
struct Q8eHip final : ContiguousRowsWeightFormat {
    const char * name() const override { return "Q8E"; }
    int max_exact_cols() const override { return 16; }
    int max_batch_cols() const override { return 16; }
    bool has_matvec_ld() const override { return true; }
    size_t row_bytes(int cols) const override { return cols > 0 ? size_t(cols) : 0u; }
    size_t aux_row_bytes(int cols) const override { return cols > 0 ? (size_t(cols) / 32u * sizeof(__half)) : 0u; }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        if (rows <= 0 || cols <= 0 || (cols % 32) != 0)
            throw std::invalid_argument("Q8E: invalid matrix shape");
        const uint64_t nb = (uint64_t(rows) * uint64_t(cols)) / 32u;
        if (nb == 0u || nb > std::numeric_limits<size_t>::max() / 34u || raw.size() != size_t(nb) * 34u)
            throw std::invalid_argument("Q8E: invalid matrix byte count");
        std::vector<int8_t> q(static_cast<size_t>(nb) * 32u);
        std::vector<__half> sc(static_cast<size_t>(nb));
        tqllm::parallel_blocks(int64_t(nb), [&](int64_t b) {
            const char * blk = raw.data() + size_t(b) * 34u;
            std::memcpy(&sc[size_t(b)], blk, 2u);
            std::memcpy(q.data() + size_t(b) * 32u, blk + 2u, 32u);
        });
        const void * p = up(q.data(), q.size());
        const void * a = up(sc.data(), sc.size() * sizeof(__half));
        return {p, kIdQ8e, rows, cols, a, this};
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        launch_q8e_matvec<false>(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux),
                                 x, y, m.rows, m.cols, n, s);
    }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        launch_q8e_matvec<false>(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux),
                                 x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        launch_q8e_matvec<true>(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux),
                                x, y, m.rows, m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        launch_q8e_dequant(static_cast<const int8_t *>(m.p), static_cast<const __half *>(m.aux),
                           out, m.rows, m.cols, s);
    }
};

// GGUF Q8_0 (type 8) loader: stores dense matrices directly in compact Q8E (34 B/32).
struct Q8_0Hip final : WeightFormat {
    const char * name() const override { return "Q8_0"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * expert_format() const override { return weight_format(kIdQ8e); }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        const WeightFormat * q8e = weight_format(kIdQ8e);
        if (!q8e) throw std::logic_error("Q8_0: Q8E format not registered");
        return q8e->load(raw, rows, cols, up, s);
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q8_0 is a loader; matrices run as Q8E");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q8_0 is a loader; matrices run as Q8E");
    }
};

}  // namespace

void register_i8h() {
    register_weight_format(kIdQ8e, std::make_unique<Q8eHip>());
    register_weight_format(GGML_Q8_0, std::make_unique<Q8_0Hip>());
}

}  // namespace tqllm::formats
