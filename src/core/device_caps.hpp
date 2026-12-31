#pragma once
// What the current GPU device can run, cached per device: the one place host dispatch asks before it launches a kernel
// built on tensor-core shapes or async copies (Volta, sm_70, has none of the m16n8 shapes the kernels use).
#include "device_caps_rules.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace tqllm {

// Capabilities of device `dev` (-1: the current device), queried once per device.
// Implemented per GPU backend (CUDA: device_caps_cuda.cpp).
DeviceCaps device_caps(int dev = -1);

// The current device runs the m16n8 tensor-core kernels (false on Volta: route to the SIMT kernels instead).
inline bool has_mma_m16n8() { return device_caps().mma_m16n8; }

// The current device supports native BF16 math (sm_80+ on CUDA; enabled by backends with native BF16 hardware).
inline bool has_bf16() { return device_caps().bf16; }

// Whether parallel fork/join side branches inside captured decode graphs are beneficial on this backend.
inline bool has_graph_side_branches() { return device_caps().graph_side_branches; }

// For paths that need native BF16 hardware (refused on Volta sm_70 / Turing sm_75, allowed on sm_80+ and BF16 backends).
inline void require_bf16(const char * what) {
    if (!has_bf16()) {
        const int cc = device_caps().cc;
        if (cc > 0)
            throw std::runtime_error(std::string(what) + ": needs native BF16 hardware (compute capability " +
                                     std::to_string(cc) + ")");
        throw std::runtime_error(std::string(what) + ": needs native BF16 hardware");
    }
}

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
