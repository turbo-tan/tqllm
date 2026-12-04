#pragma once
// quant.cu split for build parallelism (AGENTS.md rule 12): the u4h-family kernel templates (quant_u4h.inc) and the
// shared device constants, included by quant.cu, quant_experts.cu, quant_i8.cu and quant_u4h_*.cu. Templates and
// device data only: a non-template kernel here would be compiled into every one of those files.
#include "zero_copy_guard.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "debug.hpp"
#include <cstdio>
#include <utility>
#include <map>
#include <cstdlib>
#include "quant_kernels.cuh"
#include "common.cuh"
#include "device_caps.hpp"
#include "volta_expert.hpp"
#include "volta_gemv.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <climits>
#include <vector>
#include <math_constants.h>
#include <stdexcept>
#include <type_traits>


namespace {

using namespace tqllm_cuda;

// 8-level codebook for N(0,1) and the RHT sign pattern (llama.cpp-tq3 TQ3_0 definitions).
__constant__ float TQ3_SIGNS[32] = {
    +1, -1, +1, -1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, -1, +1,
    -1, -1, +1, -1, +1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, +1,
};
__device__ __constant__ float TQ3_CODEBOOK[8] = {-1.996684f, -1.291398f, -0.740341f, -0.247508f,
                                                 0.230106f,  0.725222f,  1.277503f,  1.988943f};

// E3M5: 2^((b >> 5) - 9) * (1 + (b & 31) / 32), 0 for b == 0. Built directly as FP32 bits.
__device__ __forceinline__ float e3m5(uint32_t b) {
    return b ? __uint_as_float((((b >> 5) + 118u) << 23) | ((b & 31u) << 18)) : 0.f;
}

__device__ __forceinline__ float wht32(float v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? o - v : v + o;
    }
    return v * 0.17677669529663687f;  // 1/sqrt(32)
}

__device__ __forceinline__ void mma_f16(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
    tqllm_dev::mma_f32_f16_k16r(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ void mma_f16h(uint32_t * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {  // FP16 accumulate: twice the GA10x tensor rate
    tqllm_dev::mma_f16acc_k16r(c[0], c[1], a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t hadd2u(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

#include "quant_u4h.inc"
} // namespace

namespace tqllm_cuda {
// Per-shape row tiling for <= 8 columns (u4h_tune; bit-identical for every MT), one map per format, keyed by
// (rows, k * 2 + wide): one column (decode) and 2..8 columns (verify) are timed apart - the 8-column winner applied to
// one column ran MiniMax's 6144 x 6144 shared experts at ~150 GB/s instead of ~280 on a GB10.
template <int FMT>
inline std::map<std::pair<int, int>, int> & u4h_tuned() {  // inline: one map per format for every file
    static std::map<std::pair<int, int>, int> m;
    return m;
}

// Dense u4h-family matvec launcher: defined in quant_u4h_launch.cuh and instantiated once per (output type, format)
// in quant_u4h_{k,k6_iq3,iq2,iq4}.cu, so its ~20 kernels per format build in parallel.
template <class OUT, int FMT = 0, bool DT = false>
void u4h_launch(const uint8_t * w4, const __half2 * sm, const __half * xh, OUT * y, int rows, int k, int ncols,
                cudaStream_t s, int mt = -1, const uint32_t * rid = nullptr, int ldy = 0);

// the c_tiled_experts copy of the file that defines it (each file has its own __constant__); set_tiled_experts calls all
void quant_i8_set_tiled(int v);
} // namespace tqllm_cuda
