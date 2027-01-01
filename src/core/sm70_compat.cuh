#pragma once
// Volta (sm_70): the sm_80 warp instructions that have a direct sm_70 equivalent (cp.async -> plain 16 / 4 B copies,
// __reduce_or_sync -> ballot). Tensor-core MMA shapes m16n8k* and ldmatrix do not exist on sm_70 and are not emulated:
// a kernel built on them traps there, and the host side routes Volta to its own paths (dequant + cuBLAS HMMA, SIMT /
// dp4a GEMV, FP16 attention). Not emulating also keeps the sm_70 build as fast as the others.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace tqllm_dev::sm70 {

__device__ __forceinline__ void no_tensor_mma() {
    __trap();
    __builtin_unreachable();
}

__device__ __forceinline__ void cp_async(void * dst, const void * src, int bytes, int src_bytes) {
    unsigned char * d = static_cast<unsigned char *>(dst);
    const unsigned char * s = static_cast<const unsigned char *>(src);
    if (bytes == 16 && src_bytes == 16) { *reinterpret_cast<uint4 *>(d) = *reinterpret_cast<const uint4 *>(s); return; }
    if (bytes == 4 && src_bytes == 4) { *reinterpret_cast<uint32_t *>(d) = *reinterpret_cast<const uint32_t *>(s); return; }
    for (int i = 0; i < bytes; ++i) d[i] = i < src_bytes ? s[i] : 0;
}

__device__ __forceinline__ unsigned reduce_or(unsigned mask, unsigned v) {
    #pragma unroll
    for (int o = 16; o; o >>= 1) v |= __shfl_xor_sync(mask, v, o);
    return v;
}

}  // namespace tqllm_dev::sm70

// arch switch used by the wrappers: true when this device compilation must not emit sm_75 / sm_80 instructions
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800 || defined(TQLLM_SM70_EMULATE))) || \
    (defined(TQLLM_DEVICE_CODE) && !defined(__CUDACC__))
#define TQLLM_SM70_PATH 1
#else
#define TQLLM_SM70_PATH 0
#endif
