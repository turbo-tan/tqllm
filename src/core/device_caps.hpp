#pragma once
// What the current GPU device can run, cached per device: the one place host dispatch asks before it launches a kernel
// built on tensor-core shapes or async copies (Volta, sm_70, has none of the m16n8 shapes the kernels use).
#include "device_caps_rules.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace tqllm {

// Capabilities of device `dev` (-1: the current device), queried once per device.
inline DeviceCaps device_caps(int dev = -1) {
    static std::array<std::atomic<int>, 64> cache{};     // cc + 1 per device; 0 = not queried yet
    static std::array<std::atomic<int>, 64> sm_cache{};  // sm_count per device
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return {}; }
    if (dev >= int(cache.size())) dev = int(cache.size()) - 1;
    int v = cache[size_t(dev)].load(std::memory_order_acquire);
    if (!v) {
        int ma = 0, mi = 0, sm = 0;
        if (cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            cudaGetLastError();
            sm = 0;
        }
        v = ma * 10 + mi + 1;
        sm_cache[size_t(dev)].store(sm, std::memory_order_relaxed);
        cache[size_t(dev)].store(v, std::memory_order_release);
    }
    return device_caps_of(v - 1, sm_cache[size_t(dev)].load(std::memory_order_relaxed));
}

// The current device runs the m16n8 tensor-core kernels (false on Volta: route to the SIMT kernels instead).
inline bool has_mma_m16n8() { return device_caps().mma_m16n8; }

// For launchers that have no SIMT kernel: a host error on such a device instead of a kernel trap that kills the context.
inline void require_mma(const char * what) {
    if (!has_mma_m16n8())
        throw std::runtime_error(std::string(what) + ": needs the sm_80+ tensor-core kernels (no kernel for compute capability " +
                                 std::to_string(device_caps().cc) + ")");
}

// Tests of kernels that exist only for sm_80+ (formats and paths without a SIMT / Volta kernel): exit 77 (ctest
// SKIP_RETURN_CODE) with a message on an older GPU instead of failing on the launchers' host errors.
inline void skip_test_without_mma(const char * what) {
    if (has_mma_m16n8()) return;
    std::printf("SKIP: %s needs the sm_80+ tensor-core kernels (compute capability %d)\n", what, device_caps().cc);
    std::exit(77);
}

}  // namespace tqllm
