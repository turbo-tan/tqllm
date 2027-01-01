#pragma once
// Shared device helpers for the GPU kernels; platform-specific PTX primitives live in cuda_device.cuh.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cuda_runtime.h>

#include "cuda_device.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace tqllm_dev {

__device__ __forceinline__ uint32_t pack_h2(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t *>(&h);
}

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
// Query rows of the Volta multi-query verify kernel (attn_volta.cu v70::Shape): 48 on a 96 KB device (V100), 32 on
// Turing's 64 KB. One place for kv_attn256_fab.inc and kv_tq3_volta.cu.
inline int volta_mq_max_rows() { return smem_optin() >= 71680 ? 48 : 32; }
// A kernel's own __shared__ arrays (bytes per block) count toward the same limit as the dynamic part.
template <class K> inline size_t own_smem(K kern) {
    cudaFuncAttributes fa{};
    const cudaError_t e = cudaFuncGetAttributes(&fa, reinterpret_cast<const void *>(kern));
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("kernel attributes: ") + cudaGetErrorString(e));
    }
    return fa.sharedSizeBytes;
}
// Whether `bytes` of dynamic shared memory fit beside the kernel's own arrays without an opt-in.
template <class K> inline bool fits_default_smem(K kern, size_t bytes) { return bytes + own_smem(kern) <= 48 * 1024; }
template <class K> inline void set_dyn_smem(K kern, size_t bytes, const char * name) {
    const size_t own = own_smem(kern);
    if (bytes + own <= 48 * 1024) return;
    const size_t optin = smem_optin();
    if (bytes + own > optin ||
        cudaFuncSetAttribute(reinterpret_cast<const void *>(kern), cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(name) + ": needs " + std::to_string((bytes + own + 1023) / 1024) + " KB of shared memory per block, this GPU allows " +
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
