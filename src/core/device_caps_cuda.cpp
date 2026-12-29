// NVIDIA CUDA implementation of device_caps().
#include "device_caps.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace tqllm {

DeviceCaps device_caps(int dev) {
    static std::array<std::atomic<uint64_t>, 64> cache{};  // low 32 bits: cc + 1 (0 = uncached), high 32 bits: sm_count
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    if (dev < 0) return {};
    const bool cacheable = dev < int(cache.size());
    if (cacheable) {
        const uint64_t packed = cache[size_t(dev)].load(std::memory_order_relaxed);
        const uint32_t v = uint32_t(packed & 0xffffffffu);
        if (v) return device_caps_of(int(v - 1u), int(packed >> 32));
    }
    int ma = 0, mi = 0, sm = 0;
    if (cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    const bool sm_ok = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
    if (!sm_ok) {
        (void) cudaGetLastError();
        sm = 0;
    }
    const int cc = ma * 10 + mi;
    if (cacheable && sm_ok && cc >= 0 && sm >= 0) {
        const uint64_t packed = (uint64_t(uint32_t(sm)) << 32) | uint32_t(cc + 1);
        cache[size_t(dev)].store(packed, std::memory_order_relaxed);
    }
    return device_caps_of(cc, sm);
}

}  // namespace tqllm
