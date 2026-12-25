#pragma once
// Device helpers shared by the format kernels (src/formats/*/*.cu) (tensor-core MMA wrappers, packed half2 math, ldmatrix).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cuda_runtime.h>

#include "sm70_compat.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>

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

__device__ __forceinline__ uint32_t pack_h2(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t *>(&h);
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
__device__ __forceinline__ void mma_f16_k8(float * c, uint32_t a0, uint32_t a1, uint32_t b0) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#endif
}
__device__ __forceinline__ void mma_f16acc_k8(uint32_t (&c)[2], uint32_t a0, uint32_t a1, uint32_t b0) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n" : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(a1), "r"(b0));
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
__device__ __forceinline__ void mma_s8_m8n8k16(int * c, uint32_t a0, uint32_t b0) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(b0));
#endif
}
__device__ __forceinline__ void mma_tf32(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if TQLLM_SM70_PATH
    sm70::no_tensor_mma();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
__device__ __forceinline__ const void * shared_ptr(uint32_t a) { return __cvta_shared_to_generic(a); }

// A value kept for each GPU. A kernel's shared memory opt-in belongs to one GPU: a plain `static bool` guard opts in only
// the GPU that launches first, and every launch on the next GPU fails with "invalid argument".
class PerDevice {
    static constexpr int kMax = 64;
    std::atomic<int64_t> v_[kMax] = {};  // value + 1; 0: not set yet
    static int device() {
        int d = 0;
        cudaGetDevice(&d);
        return d;
    }
public:
    // f() >= 0, computed once for each GPU (twice when two threads race, which is harmless); a throw caches nothing
    template <class F> int64_t get(F && f) {
        const int d = device();
        if (d >= kMax) return int64_t(f());
        int64_t v = v_[d].load(std::memory_order_acquire);
        if (!v) {
            v = int64_t(f()) + 1;
            v_[d].store(v, std::memory_order_release);
        }
        return v - 1;
    }
    template <class F> void once(F && f) { get([&] { f(); return 1; }); }
    // f() when `bytes` is above this GPU's largest so far
    template <class F> void raise(size_t bytes, F && f) {
        const int d = device();
        if (d < kMax && v_[d].load(std::memory_order_acquire) > int64_t(bytes)) return;
        f();
        if (d < kMax) v_[d].store(int64_t(bytes) + 1, std::memory_order_release);
    }
};

// Opt a kernel into `bytes` of dynamic shared memory, or fail loudly: an unchecked cudaFuncSetAttribute that the device
// refuses (V100: 96 KB per block; sm_86 / sm_12x: ~99 KB) makes every later launch fail silently and the output garbage.
// Tests: a smaller opt-in limit than the device's (0: the device's), so a large GPU runs the small-GPU tile choice.
inline size_t & smem_optin_override() {
    static size_t v = 0;
    return v;
}
// the device's opt-in shared memory per block (bytes), for launchers that pick a smaller tile on smaller GPUs
inline size_t smem_optin() {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const size_t o = smem_optin_override();
    return o ? std::min(o, size_t(optin)) : size_t(optin);
}
template <class K> inline void set_dyn_smem(K kern, size_t bytes, const char * name) {
    if (bytes <= 48 * 1024) return;
    const size_t optin = smem_optin();
    if (bytes > optin ||
        cudaFuncSetAttribute(reinterpret_cast<const void *>(kern), cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(name) + ": needs " + std::to_string(bytes / 1024) + " KB of shared memory per block, this GPU allows " +
                                 std::to_string(optin / 1024) + " KB");
    }
}

// One level of the transposing butterfly over a lane's N values: lanes with bit OFF set keep their upper half and add
// the partner's lower half, the others the reverse; N / 2 values remain. Compile-time OFF and N keep the array in
// registers (a runtime loop turned the 15 shuffles into ~500 instructions of register-array emulation). The pairs are
// those of the shfl_xor reduction tree (a + b == b + a), so each value's sum has the same bits.
template<int OFF, int N>
__device__ __forceinline__ void butterfly_fold(float (&a)[16], int lane) {
    const bool upper = lane & OFF;
    #pragma unroll
    for (int j = 0; j < N / 2; ++j) {
        const float mine = upper ? a[j + N / 2] : a[j], send = upper ? a[j] : a[j + N / 2];
        a[j] = mine + __shfl_xor_sync(0xffffffffu, send, OFF);
    }
    if constexpr (OFF > 2) butterfly_fold<OFF / 2, N / 2>(a, lane);
}

// Two-part (tree) verify attention: a query at position qpos takes keys [0, split) from the cache kernel and [split, qpos]
// from the in-block kernel. split <= qpos - TREE_MAX_DEPTH keeps it at or below the block start for any path of up to
// 16 nodes, and depends only on qpos.
constexpr int TREE_MAX_DEPTH = 15;
__host__ __device__ inline int tq_split_point(int qpos) {
    return qpos >= TREE_MAX_DEPTH ? (qpos - TREE_MAX_DEPTH) / 32 * 32 : 0;
}

// L1 for streaming matvec kernels (host, once per kernel): the smallest shared-memory carveout that keeps the kernel's
// full occupancy. The driver default for a kernel with a few KB of static shared memory is a 64 KB carveout (L1 ~60 KB on
// sm_86), too small for the 8-column activations (80-280 KB) that every 16-row block re-reads; with 32 KB the TQT verify
// matvec reads more of them from L1 (Qwen3.8-27B ffn gate+up at 8 columns in the verify 130 -> 120 us on a 3090 at its
// power cap). Launch configuration only: the arithmetic, and so every output bit, does not change. The carveout is per
// function: a kernel that also serves 1-column decode gets a second instance for this.
inline void prefer_l1(const void * kern, int threads, size_t dyn_smem = 0) {
    if (!kern) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    // Per-device memoization caps at 64 GPUs; skipping dev >= 64 is safe because prefer_l1 is an advisory hint only.
    if (dev < 0 || dev >= 64) return;
    constexpr size_t kFastMask = 127u;
    static std::atomic<const void *> fast[64][kFastMask + 1u];
    const size_t h0 = (reinterpret_cast<uintptr_t>(kern) * 11400714819323198485ull) >> 57;
    for (size_t probe = 0; probe < 4u; ++probe) {
        const void * cur = fast[dev][(h0 + probe) & kFastMask].load(std::memory_order_relaxed);
        if (cur == kern) return;
        if (cur == nullptr) break;
    }
    auto publish_fast = [&]() noexcept {
        for (size_t probe = 0; probe < 4u; ++probe) {
            auto & slot = fast[dev][(h0 + probe) & kFastMask];
            const void * expected = nullptr;
            if (slot.compare_exchange_strong(expected, kern, std::memory_order_relaxed, std::memory_order_relaxed) ||
                expected == kern) {
                return;
            }
        }
    };
    static std::mutex mu;
    static std::unordered_set<const void *> done[64];
    {
        std::lock_guard<std::mutex> lock(mu);
        if (!done[dev].insert(kern).second) return;
    }
    int per_sm = 0, smem_sm = 0, reserved = 0;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, threads, dyn_smem) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev) != cudaSuccess || smem_sm <= 0) {
        (void)cudaGetLastError();  // a hint only: keep the driver's choice
        publish_fast();
        return;
    }
    const size_t need = size_t(per_sm) * (fa.sharedSizeBytes + dyn_smem + size_t(reserved));
    const int pct = int(std::min<size_t>(100, (need * 100 + size_t(smem_sm) - 1) / size_t(smem_sm)));
    if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, pct) != cudaSuccess) (void)cudaGetLastError();
    publish_fast();
}

}  // namespace tqllm_dev
