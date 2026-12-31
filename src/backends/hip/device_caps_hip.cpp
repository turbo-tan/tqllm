// AMD ROCm/HIP implementation of device_caps().
#include "device_caps.hpp"
#include "hip_caps_rules.hpp"

#include <hip/hip_runtime_api.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace tqllm {

DeviceCaps device_caps(int dev) {
    // Low 32 bits: bit 0 = cached, bit 1 = dp4a, bit 2 = bf16, bit 3 = graph_side_branches; high 32 bits: sm_count (CUs).
    static std::array<std::atomic<uint64_t>, 64> cache{};
    if (dev < 0 && hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return {};
    }
    if (dev < 0) return {};
    const bool cacheable = dev < int(cache.size());
    if (cacheable) {
        const uint64_t packed = cache[size_t(dev)].load(std::memory_order_relaxed);
        if (packed & 1u) {
            DeviceCaps c{};
            c.sm_count = int(packed >> 32);
            c.dp4a = (packed & 2u) != 0;
            c.bf16 = (packed & 4u) != 0;
            c.graph_side_branches = (packed & 8u) != 0;
            return c;
        }
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return {};
    }
    const DeviceCaps c = hip_device_caps_of(prop.gcnArchName, prop.multiProcessorCount, prop.warpSize);
    if (cacheable) {
        const uint64_t packed = (uint64_t(uint32_t(c.sm_count)) << 32) | 1u | (c.dp4a ? 2u : 0u) |
                                (c.bf16 ? 4u : 0u) | (c.graph_side_branches ? 8u : 0u);
        cache[size_t(dev)].store(packed, std::memory_order_relaxed);
    }
    return c;
}

}  // namespace tqllm
