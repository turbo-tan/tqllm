#pragma once
// Shared CUDA headers and inline helpers for quant.cu, quant_tq3.cu, quant_i8h.cu, and quant_u4h.cuh.
// Inline functions and templates only: no non-template __global__ kernels or __constant__ tables here.
#include "zero_copy_guard.hpp"
#include "quant_kernels.cuh"
#include "common.cuh"
#include "device_caps.hpp"
#include "volta_expert.hpp"
#include "volta_gemv.hpp"
#include "debug.hpp"

#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tqllm_cuda {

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

// Tuning scratch: a full device must fail closed here, not time launches that never ran (or ran on null buffers).
inline void tune_scratch(__half ** x, size_t xbytes, __nv_bfloat16 ** y, size_t ybytes, const char * who) {
    if (cudaMalloc(x, xbytes) != cudaSuccess || cudaMalloc(y, ybytes) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(*x);
        *x = nullptr;
        throw std::runtime_error(std::string(who) + ": tuning scratch allocation failed");
    }
}
inline void tune_done(__half * x, __nv_bfloat16 * y, const char * who) {
    const cudaError_t e = cudaGetLastError();
    cudaFree(x);
    cudaFree(y);
    if (e != cudaSuccess) throw std::runtime_error(std::string(who) + ": " + cudaGetErrorString(e));
}

// Time of one launch with the weights out of L2, as decode reads them (each weight once per step, hundreds of MB apart).
template <class F>
inline float timed_cold(F && launch, int reps, cudaStream_t s) {
    static std::atomic<size_t> cached_bytes[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    size_t bytes = (dev >= 0 && dev < 64) ? cached_bytes[dev].load(std::memory_order_relaxed) : 0u;
    if (!bytes) {
        int l2 = 0;
        if (dev >= 0) {
            if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                l2 = 0;
            }
        }
        bytes = std::max<size_t>(size_t(2) * size_t(l2), size_t(8) << 20);
        if (dev >= 0 && dev < 64) cached_bytes[dev].store(bytes, std::memory_order_relaxed);
    }
    void * evict = nullptr;
    if (cudaMalloc(&evict, bytes) != cudaSuccess) {
        cudaGetLastError();
        evict = nullptr;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float total = 0.f;
    for (int i = 0; i < reps; ++i) {
        if (evict) cudaMemsetAsync(evict, i & 0xff, bytes, s);
        cudaEventRecord(e0, s);
        launch();
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        total += ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (evict) cudaFree(evict);
    return total / float(reps);
}

// Tuning launches the matvec on the weights it is given: only for device (or managed) memory.
inline bool tune_pointer_ok(const void * p) {
    cudaPointerAttributes a{};
    if (!p || cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged;
}

}  // namespace tqllm_cuda
