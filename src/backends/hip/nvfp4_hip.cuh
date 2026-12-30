#pragma once
// Internal hook for load-time BF16/F16 -> NVF4 (1018) dense requantization on AMD ROCm/HIP.
#include <cuda_runtime.h>

#include <cstdint>

namespace tqllm_hip {

// Invoked by q8_hip.hip's dense_requant_from_fp(dst_fmt == 2).
void dense_requant_nvfp4_from_fp(bool src_bf16, const void * src_dev, uint8_t * dst_w, void * dst_aux,
                                 int rows, int k, cudaStream_t s);

}  // namespace tqllm_hip
