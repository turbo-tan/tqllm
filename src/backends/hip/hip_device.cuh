#pragma once
// Native AMD ROCm/HIP wave32 device primitives for RDNA3 / RDNA4 (gfx11xx / gfx12xx).
// Route, never emulate: no software emulation of NVIDIA mma.sync m16n8 or ldmatrix.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef TQLLM_HIP_SHIM_API
#error "hip_device.cuh requires src/backends/hip/shim ahead of system CUDA headers"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm_hip {

// Consume any launch error before throwing so caught failures (e.g. fit_try_load) never leave a sticky error.
inline void check_launch(const char * what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

inline void check_hip(cudaError_t e, const char * what, int line = __builtin_LINE()) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e) +
                                 " (line " + std::to_string(line) + ")");
    }
}

constexpr uint32_t kWave32Mask = 0xffffffffu;

// Wave32 warp-shuffle & vote primitives on RDNA3/RDNA4 (gfx11xx / gfx12xx).
// Delegates to the single wave32 implementation in shim/cuda_runtime.h (no ROCm __hip_check_mask
// waterfall loop; native DPP / ds_swizzle / permlanex16 / readlane fast paths for compile-time constants).
template <class T>
__device__ __forceinline__ T shfl(uint32_t mask, T val, int src_lane, int width = 32) {
    return ::__shfl_sync(mask, val, src_lane, width);
}

template <class T>
__device__ __forceinline__ T shfl_xor(uint32_t mask, T val, int lane_mask, int width = 32) {
    return ::__shfl_xor_sync(mask, val, lane_mask, width);
}

template <class T>
__device__ __forceinline__ T shfl_down(uint32_t mask, T val, unsigned int delta, int width = 32) {
    return ::__shfl_down_sync(mask, val, delta, width);
}

template <class T>
__device__ __forceinline__ T shfl_up(uint32_t mask, T val, unsigned int delta, int width = 32) {
    return ::__shfl_up_sync(mask, val, delta, width);
}

// Wave32 block reductions for 128-thread (4-wave) blocks using 16 B of static LDS.
__device__ __forceinline__ float block128_max(float v, float (&wbuf)[4], int warp, int lane) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, shfl_xor(kWave32Mask, v, o));
    if (lane == 0) wbuf[warp] = v;
    __syncthreads();
    const float m = fmaxf(fmaxf(wbuf[0], wbuf[1]), fmaxf(wbuf[2], wbuf[3]));
    __syncthreads();
    return m;
}

__device__ __forceinline__ float block128_sum(float v, float (&wbuf)[4], int warp, int lane) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += shfl_xor(kWave32Mask, v, o);
    if (lane == 0) wbuf[warp] = v;
    __syncthreads();
    const float s = (wbuf[0] + wbuf[1]) + (wbuf[2] + wbuf[3]);
    __syncthreads();
    return s;
}

__device__ __forceinline__ uint32_t ballot(uint32_t mask, int pred) {
    return ::__ballot_sync(mask, pred);
}

// Bitwise OR across the lanes in `mask` (avoids ROCm 7.1's __reduce_or_sync fallback which uses logical ||).
__device__ __forceinline__ unsigned int reduce_or(uint32_t mask, unsigned int val) {
    if (mask == kWave32Mask) {
        val |= shfl_xor(mask, val, 16, 32);
        val |= shfl_xor(mask, val, 8, 32);
        val |= shfl_xor(mask, val, 4, 32);
        val |= shfl_xor(mask, val, 2, 32);
        val |= shfl_xor(mask, val, 1, 32);
        return val;
    }
    if (mask == 0x0000ffffu || mask == 0xffff0000u) {
        val |= shfl_xor(mask, val, 8, 16);
        val |= shfl_xor(mask, val, 4, 16);
        val |= shfl_xor(mask, val, 2, 16);
        val |= shfl_xor(mask, val, 1, 16);
        return val;
    }
    unsigned int rem = mask;
    unsigned int acc = 0u;
    while (rem) {
        const int src = __ffs(static_cast<int>(rem)) - 1;
        acc |= shfl(mask, val, src, 32);
        rem &= rem - 1u;
    }
    return acc;
}

// Native 4-way 8-bit integer dot-product accumulate (v_dot4_i32_iu8 on gfx11 / gfx12).
__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void) a;
    (void) b;
    return c;
#endif
}

__device__ __forceinline__ int dp4a_u8s8(unsigned int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(false, static_cast<int>(a), true, b, c, false);
#else
    (void) a;
    (void) b;
    return c;
#endif
}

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

template <bool F32>
inline void * out_col(void * y, int col, int ldy) noexcept {
    const size_t off = size_t(col) * size_t(ldy);
    if constexpr (F32) return static_cast<float *>(y) + off;
    return static_cast<__nv_bfloat16 *>(y) + off;
}

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fdot2_h2(f16x2 a, f16x2 b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return acc + float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]);
#endif
}

__device__ __forceinline__ float dot16_h2_vec(const f16x2 (&wh)[8], const __half * __restrict__ x16) {
    uint4 xv0, xv1;
    __builtin_memcpy(&xv0, __builtin_assume_aligned(x16, 16), sizeof(xv0));
    __builtin_memcpy(&xv1, __builtin_assume_aligned(x16 + 8, 16), sizeof(xv1));
    float dot = 0.0f;
    dot = fdot2_h2(wh[0], __builtin_bit_cast(f16x2, xv0.x), dot);
    dot = fdot2_h2(wh[1], __builtin_bit_cast(f16x2, xv0.y), dot);
    dot = fdot2_h2(wh[2], __builtin_bit_cast(f16x2, xv0.z), dot);
    dot = fdot2_h2(wh[3], __builtin_bit_cast(f16x2, xv0.w), dot);
    dot = fdot2_h2(wh[4], __builtin_bit_cast(f16x2, xv1.x), dot);
    dot = fdot2_h2(wh[5], __builtin_bit_cast(f16x2, xv1.y), dot);
    dot = fdot2_h2(wh[6], __builtin_bit_cast(f16x2, xv1.z), dot);
    dot = fdot2_h2(wh[7], __builtin_bit_cast(f16x2, xv1.w), dot);
    return dot;
}

__device__ __forceinline__ float dot16_h2_scalar(const f16x2 (&wh)[8], const __half * __restrict__ x16) {
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t u = 0u;
        __builtin_memcpy(&u, x16 + 2 * j, sizeof(u));
        dot = fdot2_h2(wh[j], __builtin_bit_cast(f16x2, u), dot);
    }
    return dot;
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t raw) {
    return __uint_as_float(uint32_t(raw) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ uint16_t f32_to_f16_u16(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ float4 load_bf16_4(const __nv_bfloat16 * ptr) {
    const uint2 p = *reinterpret_cast<const uint2 *>(ptr);
    return make_float4(bf16_u16_to_f32(uint16_t(p.x & 0xFFFFu)),
                       bf16_u16_to_f32(uint16_t(p.x >> 16)),
                       bf16_u16_to_f32(uint16_t(p.y & 0xFFFFu)),
                       bf16_u16_to_f32(uint16_t(p.y >> 16)));
}

__device__ __forceinline__ void store_bf16_4(__nv_bfloat16 * ptr, float a0, float a1, float a2, float a3) {
    const uint32_t w0 = uint32_t(f32_to_bf16_u16(a0)) | (uint32_t(f32_to_bf16_u16(a1)) << 16);
    const uint32_t w1 = uint32_t(f32_to_bf16_u16(a2)) | (uint32_t(f32_to_bf16_u16(a3)) << 16);
    *reinterpret_cast<uint2 *>(ptr) = make_uint2(w0, w1);
}

__device__ __forceinline__ void load_bf16_8(const __nv_bfloat16 * ptr, float out[8]) {
    const uint4 v = *reinterpret_cast<const uint4 *>(ptr);
    out[0] = bf16_u16_to_f32(uint16_t(v.x & 0xFFFFu));
    out[1] = bf16_u16_to_f32(uint16_t(v.x >> 16));
    out[2] = bf16_u16_to_f32(uint16_t(v.y & 0xFFFFu));
    out[3] = bf16_u16_to_f32(uint16_t(v.y >> 16));
    out[4] = bf16_u16_to_f32(uint16_t(v.z & 0xFFFFu));
    out[5] = bf16_u16_to_f32(uint16_t(v.z >> 16));
    out[6] = bf16_u16_to_f32(uint16_t(v.w & 0xFFFFu));
    out[7] = bf16_u16_to_f32(uint16_t(v.w >> 16));
}

__device__ __forceinline__ uint4 pack_bf16_8(const float v[8]) {
    return make_uint4(uint32_t(f32_to_bf16_u16(v[0])) | (uint32_t(f32_to_bf16_u16(v[1])) << 16),
                      uint32_t(f32_to_bf16_u16(v[2])) | (uint32_t(f32_to_bf16_u16(v[3])) << 16),
                      uint32_t(f32_to_bf16_u16(v[4])) | (uint32_t(f32_to_bf16_u16(v[5])) << 16),
                      uint32_t(f32_to_bf16_u16(v[6])) | (uint32_t(f32_to_bf16_u16(v[7])) << 16));
}

__device__ __forceinline__ float4 load_f16_4(const __half * ptr) {
    const uint2 p = *reinterpret_cast<const uint2 *>(ptr);
    return make_float4(__half2float(__ushort_as_half(uint16_t(p.x & 0xFFFFu))),
                       __half2float(__ushort_as_half(uint16_t(p.x >> 16))),
                       __half2float(__ushort_as_half(uint16_t(p.y & 0xFFFFu))),
                       __half2float(__ushort_as_half(uint16_t(p.y >> 16))));
}

__device__ __forceinline__ void store_f16_4(__half * ptr, float a0, float a1, float a2, float a3) {
    const uint32_t w0 = uint32_t(f32_to_f16_u16(a0)) | (uint32_t(f32_to_f16_u16(a1)) << 16);
    const uint32_t w1 = uint32_t(f32_to_f16_u16(a2)) | (uint32_t(f32_to_f16_u16(a3)) << 16);
    *reinterpret_cast<uint2 *>(ptr) = make_uint2(w0, w1);
}

__device__ __forceinline__ void amax_merge(float & best_v, int & best_i, float cand_v, int cand_i) {
    if (cand_v > best_v || (cand_v == best_v && cand_i < best_i)) {
        best_v = cand_v;
        best_i = cand_i;
    }
}

// Generic 16-column tiled dispatcher (up to 65535 tiles per grid.y launch + 1..15 tail tile).
template <class LaunchTile>
inline void dispatch_col_tiles(int ncols, const char * tag, LaunchTile && launch_tile) {
    auto run_tile = [&](int col_n, int col0, unsigned gy) {
        switch (col_n) {
            case 1:  launch_tile.template operator()<1>(col0, gy); return;
            case 2:  launch_tile.template operator()<2>(col0, gy); return;
            case 3:  launch_tile.template operator()<3>(col0, gy); return;
            case 4:  launch_tile.template operator()<4>(col0, gy); return;
            case 5:  launch_tile.template operator()<5>(col0, gy); return;
            case 6:  launch_tile.template operator()<6>(col0, gy); return;
            case 7:  launch_tile.template operator()<7>(col0, gy); return;
            case 8:  launch_tile.template operator()<8>(col0, gy); return;
            case 9:  launch_tile.template operator()<9>(col0, gy); return;
            case 10: launch_tile.template operator()<10>(col0, gy); return;
            case 11: launch_tile.template operator()<11>(col0, gy); return;
            case 12: launch_tile.template operator()<12>(col0, gy); return;
            case 13: launch_tile.template operator()<13>(col0, gy); return;
            case 14: launch_tile.template operator()<14>(col0, gy); return;
            case 15: launch_tile.template operator()<15>(col0, gy); return;
            case 16: launch_tile.template operator()<16>(col0, gy); return;
            default: throw std::invalid_argument(std::string(tag) + ": invalid column tile");
        }
    };
    int c0 = 0;
    while (ncols - c0 >= 16) {
        const int tiles = std::min((ncols - c0) / 16, 65535);
        run_tile(16, c0, unsigned(tiles));
        c0 += tiles * 16;
    }
    if (c0 < ncols) {
        run_tile(ncols - c0, c0, 1u);
    }
}

// Dispatch column tiles of up to 16 columns (up to 65535 tiles per grid.y launch) + 1..15 tail tile.
template <bool F32, class LaunchN>
inline void dispatch_matvec_tiles(int n, int k, int ldy, const __half * x, void * y,
                                  const char * tag, LaunchN && launch_n) {
    dispatch_col_tiles(n, tag, [&]<int N>(int c0, unsigned gy) {
        launch_n.template operator()<N>(x + size_t(c0) * size_t(k), out_col<F32>(y, c0, ldy), gy);
    });
}

// Avoid an RDNA4 (gfx1201, 4 SEs) hardware dispatch cliff when ceil(grid.x / 4) is a non-zero
// multiple of 128 (grid.x in [512*m - 3, 512*m] for m >= 1). Padding by 8 empty early-return
// CTAs (every kernel checks row >= rows before any memory access or barrier) restores full
// bandwidth with bit-identical math.
constexpr uint64_t kMaxWave4GridX = uint64_t(std::numeric_limits<uint32_t>::max()) / 128u;

constexpr uint64_t pad_grid_x_value(uint64_t gx) noexcept {
    if (gx >= 509u && (((gx + 3u) >> 2) & 127u) == 0u && gx <= kMaxWave4GridX - 8u) return gx + 8u;
    return gx;
}
static_assert(pad_grid_x_value(0u) == 0u && pad_grid_x_value(508u) == 508u);
static_assert(pad_grid_x_value(509u) == 517u && pad_grid_x_value(512u) == 520u);
static_assert(pad_grid_x_value(513u) == 513u && pad_grid_x_value(1020u) == 1020u);
static_assert(pad_grid_x_value(1021u) == 1029u && pad_grid_x_value(1024u) == 1032u);
static_assert(pad_grid_x_value(kMaxWave4GridX) == kMaxWave4GridX);

inline unsigned pad_grid_x(uint64_t raw_gx, const char * name) {
    if (raw_gx > kMaxWave4GridX) {
        throw std::invalid_argument(std::string(name) + ": launch grid.x * block.x overflows uint32");
    }
    return static_cast<unsigned>(pad_grid_x_value(raw_gx));
}

}  // namespace tqllm_hip
