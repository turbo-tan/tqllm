#pragma once
// Experts that lie one after the other in pinned memory, uploaded with one call per part (a call per expert and part costs time,
// most of all in WSL 2). The same copy for the pinned pack and for the host tier's pieces.
#include <cuda_runtime.h>

#include <cstddef>

namespace tqllm {

// `n` experts, `stride` bytes apart from `src`, each the six parts `piece` back to back -> part i of the k-th one at
// dst + off[i] + (at + k) * piece[i]
inline cudaError_t upload_expert_run(const char * src, size_t n, size_t stride, const size_t (&piece)[6], char * dst, const size_t (&off)[6],
                                     size_t at, cudaStream_t stream) {
    size_t from = 0;
    for (int i = 0; i < 6; ++i) {
        if (!piece[i]) continue;
        const cudaError_t rc = cudaMemcpy2DAsync(dst + off[i] + at * piece[i], piece[i], src + from, stride, piece[i], n, cudaMemcpyHostToDevice, stream);
        if (rc != cudaSuccess) return rc;
        from += piece[i];
    }
    return cudaSuccess;
}

}  // namespace tqllm
