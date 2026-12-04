#pragma once
// Which attention kernels the current device takes. GPUs without the sm_80 m16n8 MMA / ldmatrix / cp.async (Volta,
// sm_70) run the Volta kernels (WMMA m16n16k16 FP16, attn_volta.cu); the device query is device_caps.hpp.
#include "device_caps.hpp"

namespace tqllm_dev {

// -1: by device (default); 0 / 1: force the sm_80 / Volta kernels (tests compare both on one GPU)
inline int & attn_volta_override() {
    static int v = -1;
    return v;
}

inline bool attn_volta() {
    if (attn_volta_override() >= 0) return attn_volta_override() == 1;
    return !tqllm::has_mma_m16n8();
}

}  // namespace tqllm_dev
