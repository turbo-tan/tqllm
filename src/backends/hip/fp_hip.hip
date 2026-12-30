// Native AMD ROCm/HIP wave32 dense BF16 / F16 kernels (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// One wave32 per row, FP32 accumulation, up to 16 input columns per CTA (tiled across blockIdx.y for n > 16).
// Each column keeps its own accumulator, per-lane walk, and reduction tree so output bits are independent of batch width.
#include "hip_device.cuh"
#include "common_kernels.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

template <typename T>
__device__ __forceinline__ float to_f(T v);
template <>
__device__ __forceinline__ float to_f<__half>(__half v) {
    return __half2float(v);
}
template <>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T, int N, bool F32>
__global__ void __launch_bounds__(128) fp_matvec_k(
    const T * __restrict__ w, const __half * __restrict__ x, void * __restrict__ y, int rows, int k, int ldy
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
            const uint4 wv = *reinterpret_cast<const uint4 *>(wr + i);
            const T * we = reinterpret_cast<const T *>(&wv);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const uint4 xv = *reinterpret_cast<const uint4 *>(x + size_t(c) * size_t(k) + size_t(i));
                const __half * xe = reinterpret_cast<const __half *>(&xv);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[c] = fmaf(to_f(we[j]), __half2float(xe[j]), acc[c]);
            }
        }
    } else {
        for (int64_t i = lane; i < k; i += 32) {
            const float wv = to_f(wr[i]);
#pragma unroll
            for (int c = 0; c < N; ++c) acc[c] = fmaf(wv, __half2float(x[size_t(c) * size_t(k) + size_t(i)]), acc[c]);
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

template <typename T, int N, bool F32>
__global__ void __launch_bounds__(128) fp_matvec_splitk4_k(
    const T * __restrict__ w, const __half * __restrict__ x, void * __restrict__ y, int rows, int k, int ldy
) {
    __shared__ float sm[4][N];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const size_t col0 = size_t(blockIdx.y) * 16u;
    x += col0 * size_t(k);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const T * wr = w + size_t(row) * size_t(k);
    float acc[N] = {};
    for (int64_t i = int64_t(warp * 32 + lane) * 8; i < k; i += 1024) {
        const uint4 wv = *reinterpret_cast<const uint4 *>(wr + i);
        const T * we = reinterpret_cast<const T *>(&wv);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(x + size_t(c) * size_t(k) + size_t(i));
            const __half * xe = reinterpret_cast<const __half *>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[c] = fmaf(to_f(we[j]), __half2float(xe[j]), acc[c]);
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
            const uint4 wv = *reinterpret_cast<const uint4 *>(wr + i);
            const uint4 xv = *reinterpret_cast<const uint4 *>(xr + i);
            const T * we = reinterpret_cast<const T *>(&wv);
            const __half * xe = reinterpret_cast<const __half *>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(to_f(we[j]), __half2float(xe[j]), acc);
        }
    } else {
        for (int64_t i = lane; i < k; i += 32) acc = fmaf(to_f(wr[i]), __half2float(xr[i]), acc);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, acc, o);
    if (lane == 0) y[size_t(assign) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc);
}

template <bool F32>
void * out_col(void * y, int col, int ldy) {
    const size_t off = size_t(col) * size_t(ldy);
    if constexpr (F32) return static_cast<float *>(y) + off;
    return static_cast<__nv_bfloat16 *>(y) + off;
}

// Avoid an RDNA4 (gfx1201, 4 SEs) hardware dispatch cliff when ceil(grid.x / 4) is a non-zero
// multiple of 128 (grid.x in [512*m - 3, 512*m] for m >= 1). Padding by 8 empty early-return
// CTAs (every kernel checks row >= rows before any memory access or barrier) restores full
// bandwidth with bit-identical math.
constexpr uint64_t kMaxFpGridX = uint64_t(std::numeric_limits<uint32_t>::max()) / 128u;

constexpr uint64_t pad_grid_x_value(uint64_t gx) noexcept {
    if (gx >= 509u && (((gx + 3u) >> 2) & 127u) == 0u && gx <= kMaxFpGridX - 8u) return gx + 8u;
    return gx;
}
static_assert(pad_grid_x_value(0u) == 0u && pad_grid_x_value(508u) == 508u);
static_assert(pad_grid_x_value(509u) == 517u && pad_grid_x_value(512u) == 520u);
static_assert(pad_grid_x_value(513u) == 513u && pad_grid_x_value(1020u) == 1020u);
static_assert(pad_grid_x_value(1021u) == 1029u && pad_grid_x_value(1024u) == 1032u);
static_assert(pad_grid_x_value(kMaxFpGridX) == kMaxFpGridX);

unsigned pad_grid_x(uint64_t raw_gx, const char * name) {
    if (raw_gx > kMaxFpGridX) {
        throw std::invalid_argument(std::string(name) + ": launch grid.x * block.x overflows uint32");
    }
    return static_cast<unsigned>(pad_grid_x_value(raw_gx));
}

template <typename T, bool F32, int N>
void launch_tile_n(bool splitk4, unsigned gx, const T * w, const __half * x, void * y, int rows, int k,
                   unsigned gy, cudaStream_t s, int ldy) {
    if (splitk4) {
        fp_matvec_splitk4_k<T, N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, x, y, rows, k, ldy);
    } else {
        fp_matvec_k<T, N, F32><<<dim3{gx, gy, 1u}, 128, 0, s>>>(w, x, y, rows, k, ldy);
    }
    tqllm_hip::check_launch("fp_matvec");
}

template <typename T, bool F32>
void launch_tile(const T * w, const __half * x, void * y, int rows, int k, int n, unsigned gy,
                 cudaStream_t s, int ldy) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u;
    const bool splitk4 = aligned16 && rows <= 2048 && k >= 2048 && (k % 8) == 0;
    const unsigned gx = pad_grid_x(splitk4 ? uint64_t(rows) : (uint64_t(rows) + 3u) / 4u, "fp_matvec");
    switch (n) {
        case 1: launch_tile_n<T, F32, 1>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 2: launch_tile_n<T, F32, 2>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 3: launch_tile_n<T, F32, 3>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 4: launch_tile_n<T, F32, 4>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 5: launch_tile_n<T, F32, 5>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 6: launch_tile_n<T, F32, 6>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 7: launch_tile_n<T, F32, 7>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 8: launch_tile_n<T, F32, 8>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 9: launch_tile_n<T, F32, 9>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 10: launch_tile_n<T, F32, 10>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 11: launch_tile_n<T, F32, 11>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 12: launch_tile_n<T, F32, 12>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 13: launch_tile_n<T, F32, 13>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 14: launch_tile_n<T, F32, 14>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 15: launch_tile_n<T, F32, 15>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        case 16: launch_tile_n<T, F32, 16>(splitk4, gx, w, x, y, rows, k, gy, s, ldy); return;
        default: throw std::invalid_argument("fp_matvec: invalid column tile");
    }
}

template <typename T, bool F32>
void launch_fp(const T * w, const __half * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    if (n < 1) throw std::invalid_argument("fp_matvec: n must be >= 1");
    if (rows <= 0 || k <= 0) return;
    if (!w || !x || !y) throw std::invalid_argument("fp_matvec: null pointer");
    if (ldy < 0 || (ldy > 0 && ldy < rows)) throw std::invalid_argument("fp_matvec: invalid ldy");
    if (!ldy) ldy = rows;
    int c0 = 0;
    while (n - c0 >= 16) {
        const int tiles = std::min((n - c0) / 16, 65535);
        launch_tile<T, F32>(w, x + size_t(c0) * size_t(k), out_col<F32>(y, c0, ldy), rows, k, 16,
                            unsigned(tiles), s, ldy);
        c0 += tiles * 16;
    }
    if (c0 < n) {
        launch_tile<T, F32>(w, x + size_t(c0) * size_t(k), out_col<F32>(y, c0, ldy), rows, k, n - c0, 1u, s, ldy);
    }
}

}  // namespace

namespace tqllm_cuda {

void f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    tqllm_cuda::common::f32_to_bf16(x, y, n, s);
}

void fp_matvec(bool bf16, const void * w, const __half * x, void * y, bool f32_out, int rows, int k, int n,
               cudaStream_t s, int ldy) {
    if (bf16) {
        if (f32_out) launch_fp<__nv_bfloat16, true>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
        else launch_fp<__nv_bfloat16, false>(static_cast<const __nv_bfloat16 *>(w), x, y, rows, k, n, s, ldy);
    } else {
        if (f32_out) launch_fp<__half, true>(static_cast<const __half *>(w), x, y, rows, k, n, s, ldy);
        else launch_fp<__half, false>(static_cast<const __half *>(w), x, y, rows, k, n, s, ldy);
    }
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
