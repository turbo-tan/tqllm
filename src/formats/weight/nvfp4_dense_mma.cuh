#pragma once
// Native SM120/SM121 (Blackwell / GB10) dense NVFP4 Tensor-Core GEMM / matvec (cuBLASLt CUDA_R_4F_E2M1 + VEC16_UE4M3).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace tqllm_cuda {

struct Nvfp4LtMeta {
    const uint8_t * as_swz = nullptr;
    const float * d_alpha = nullptr;
    const float * d_inv_isc = nullptr;
    const float * d_row_wg = nullptr;
    float input_scale = 0.0f;
    float wg0 = 0.0f;
    bool dynamic_isc = false;
    int rows = 0;
    int cols = 0;
};

void nvfp4_dense_ensure_scratch(int cols, int max_tokens, cudaStream_t s = nullptr,
                                int max_rows = 0, size_t max_untile_bytes = 0);

bool nvfp4_dense_mma_supported(int rows, int cols);

std::unique_ptr<Nvfp4LtMeta> nvfp4_dense_prepare_meta(
    const void * d_aux, int rows, int cols, float input_scale,
    const std::function<const void *(const void *, size_t)> & upload,
    cudaStream_t s);

void nvfp4_dense_mma(const uint8_t * w, const void * aux, const void * meta, bool tiled,
                     const __half * xh, void * y, bool f32_out,
                     int rows, int cols, int ncols, int ldy, cudaStream_t s);

}  // namespace tqllm_cuda
