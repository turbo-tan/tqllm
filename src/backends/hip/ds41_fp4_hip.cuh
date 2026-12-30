#pragma once
// Shared native AMD ROCm/HIP wave32 E2M1 FP4 -> FP16x2 decode helper for DeepSeek-V4.1.
#include "hip_device.cuh"

#include <cstdint>

namespace tqllm_hip::ds41 {

// Decode two DeepSeek-V4.1 E2M1 nibbles ({0,0.5,1,1.5,2,3,4,6} * +-1) directly into packed IEEE-754 FP16x2 bits
// via a single v_perm_b32 (zero FP32->FP16 conversion; preserves -0.0 = 0x8000 for code 8).
// Low bytes of e2m1({0..7}) in FP16 are always 0x00 (byte 0 of 0x3E3C3800u); high bytes are {00,38,3C,3E,40,42,44,46}.
__device__ __forceinline__ uint32_t e2m1_f16x2(uint32_t n0, uint32_t n1) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = ((n0 & 7u) << 8) | ((n1 & 7u) << 24);
    const uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    return mag | ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
#else
    (void) n0;
    (void) n1;
    return 0u;
#endif
}

}  // namespace tqllm_hip::ds41
