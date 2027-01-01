#pragma once
// NVIDIA CUDA PTX device primitives (Volta fallback: sm70_compat.cuh).
// Included by src/core/common.cuh (the single device-platform include point).
#include <cuda_runtime.h>

#include "sm70_compat.cuh"

#include <cstdint>

namespace tqllm_dev {

__device__ __forceinline__ void mma_f16(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    (void) a; (void) b;
    sm70::no_tensor_mma();
    return 0u;
#else
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
#endif
}

__device__ __forceinline__ uint32_t hadd2u(uint32_t a, uint32_t b) {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    (void) a; (void) b;
    sm70::no_tensor_mma();
    return 0u;
#else
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
#endif
}

__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    (void) a; (void) b; (void) c;
    sm70::no_tensor_mma();
    return 0u;
#else
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

__device__ __forceinline__ void mma_f16acc(uint32_t (&c)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void * p) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(uint32_t(__cvta_generic_to_shared(p))));
#endif
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void * p) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(uint32_t(__cvta_generic_to_shared(p))));
#endif
}

// ---- the remaining sm_75 / sm_80 warp instructions, one implementation each (Volta: sm70_compat.cuh) ----
// cp.async: shared-memory destination as a generic pointer; src_bytes < bytes zero-fills the rest
__device__ __forceinline__ void cp_async_cg16(void * dst, const void * src, int src_bytes = 16) {
#if TQLLM_SM70_PATH
    sm70::cp_async(dst, src, 16, src_bytes);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_bytes));
#endif
}
__device__ __forceinline__ void cp_async_ca4(void * dst, const void * src) {
#if TQLLM_SM70_PATH
    sm70::cp_async(dst, src, 4, 4);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !TQLLM_SM70_PATH
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
#if !TQLLM_SM70_PATH
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
__device__ __forceinline__ void cp_async_wait_all() {
#if !TQLLM_SM70_PATH
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}
// ldmatrix from any (generic) shared-memory pointer: x2 / x4, plain or transposed
template <int N, bool TRANS> __device__ __forceinline__ void ldsm(uint32_t * r, const void * p) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    const uint32_t a = uint32_t(__cvta_generic_to_shared(p));
    if constexpr (N == 4 && !TRANS)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else if constexpr (N == 4 && TRANS)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else if constexpr (N == 2 && !TRANS)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#endif
}
__device__ __forceinline__ void mma_bf16(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_s8_k16(int * c, uint32_t a0, uint32_t a1, uint32_t b0) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#endif
}
__device__ __forceinline__ unsigned warp_reduce_or(unsigned mask, unsigned v) {
#if TQLLM_SM70_PATH
    return sm70::reduce_or(mask, v);
#else
    return __reduce_or_sync(mask, v);
#endif
}

// reference-operand forms of the MMA / ldmatrix helpers, for call sites written as inline asm with scalar operands
__device__ __forceinline__ void mma_f32_f16_k16r(float & d0, float & d1, float & d2, float & d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                                 uint32_t a3, uint32_t b0, uint32_t b1) {
    float c[4] = {d0, d1, d2, d3}; mma_f16(c, a0, a1, a2, a3, b0, b1); d0 = c[0]; d1 = c[1]; d2 = c[2]; d3 = c[3];
}
__device__ __forceinline__ void mma_f32_bf16_k16r(float & d0, float & d1, float & d2, float & d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
    float c[4] = {d0, d1, d2, d3}; mma_bf16(c, a0, a1, a2, a3, b0, b1); d0 = c[0]; d1 = c[1]; d2 = c[2]; d3 = c[3];
}
__device__ __forceinline__ void mma_f16acc_k16r(uint32_t & d0, uint32_t & d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    uint32_t c[2] = {d0, d1}; mma_f16acc(c, a0, a1, a2, a3, b0, b1); d0 = c[0]; d1 = c[1];
}
template <class T> __device__ __forceinline__ void mma_s8_k32r(T & d0, T & d1, T & d2, T & d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                                               uint32_t a3, uint32_t b0, uint32_t b1) {
    int c[4] = {int(d0), int(d1), int(d2), int(d3)}; mma_s8(c, a0, a1, a2, a3, b0, b1); d0 = T(c[0]); d1 = T(c[1]); d2 = T(c[2]); d3 = T(c[3]);
}
template <class T> __device__ __forceinline__ void mma_s8_k16r(T & d0, T & d1, T & d2, T & d3, uint32_t a0, uint32_t a1, uint32_t b0) {
    int c[4] = {int(d0), int(d1), int(d2), int(d3)}; mma_s8_k16(c, a0, a1, b0); d0 = T(c[0]); d1 = T(c[1]); d2 = T(c[2]); d3 = T(c[3]);
}
template <int N, bool TRANS, class T> __device__ __forceinline__ void ldsm_r(T & r0, T & r1, T & r2, T & r3, const void * p) {
    uint32_t r[4]; ldsm<N, TRANS>(r, p); r0 = T(r[0]); r1 = T(r[1]); if constexpr (N == 4) { r2 = T(r[2]); r3 = T(r[3]); }
}
__device__ __forceinline__ const void * shared_ptr(uint32_t a) {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    (void) a;
    sm70::no_tensor_mma();
    return nullptr;
#else
    return __cvta_shared_to_generic(a);
#endif
}

__device__ __forceinline__ uint64_t global_timer_ticks() {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    return tqllm_dev_global_timer_ticks();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return uint64_t(t);
#endif
}

__device__ __forceinline__ void spin_sleep_short() {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    tqllm_dev_spin_sleep();
#else
    __nanosleep(100);
#endif
}

inline uint64_t global_timer_ticks_for_seconds(unsigned seconds, cudaStream_t stream) {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    return tqllm_dev_timer_ticks_for_seconds(seconds, stream);
#else
    (void) stream;
    return uint64_t(seconds) * 1000000000ull;
#endif
}

// System-coherent u32 store/load for device-host handoffs; CUDA callers pair these with __threadfence_system().
__device__ __forceinline__ void store_sys_release_u32(uint32_t * p, uint32_t v) {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    tqllm_dev_store_sys_release_u32(p, v);
#else
    *reinterpret_cast<volatile uint32_t *>(p) = v;
#endif
}

__device__ __forceinline__ uint32_t load_sys_acquire_u32(const volatile uint32_t * p) {
#if defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__)
    return tqllm_dev_load_sys_acquire_u32(p);
#else
    return *p;
#endif
}

}  // namespace tqllm_dev
