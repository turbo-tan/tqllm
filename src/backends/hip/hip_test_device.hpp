#pragma once
// Helper for HIP GPU unit tests: select the first supported wave32 RDNA3/RDNA4 device, or return -1 to SKIP.
#include "hip_caps_rules.hpp"

#include <hip/hip_runtime_api.h>

#include <stdexcept>
#include <string>

namespace tqllm {

inline int hip_select_wave32_device() {
    int count = 0;
    const hipError_t e = hipGetDeviceCount(&count);
    if (e == hipErrorNoDevice || (e == hipSuccess && count < 1)) {
        (void) hipGetLastError();
        return -1;
    }
    if (e != hipSuccess)
        throw std::runtime_error(std::string("hipGetDeviceCount: ") + hipGetErrorString(e));
    for (int d = 0; d < count; ++d) {
        hipDeviceProp_t prop{};
        const hipError_t pe = hipGetDeviceProperties(&prop, d);
        if (pe != hipSuccess)
            throw std::runtime_error(std::string("hipGetDeviceProperties: ") + hipGetErrorString(pe));
        if (prop.warpSize == 32 && hip_is_wave32_rdna_arch(prop.gcnArchName)) {
            const hipError_t se = hipSetDevice(d);
            if (se != hipSuccess)
                throw std::runtime_error(std::string("hipSetDevice: ") + hipGetErrorString(se));
            return d;
        }
    }
    return -1;
}

}  // namespace tqllm
