#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace tqllm_cuda {
void gather(const __nv_bfloat16 *, __nv_bfloat16 *, int, int, cudaStream_t);
void rms(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int, float, cudaStream_t);
void bias(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int, cudaStream_t);
void rope(__nv_bfloat16 *, int, int, int, float, cudaStream_t);
void cache_write(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int, int, int, cudaStream_t);
void scores(const __nv_bfloat16 *, const __nv_bfloat16 *, float *, int, int, int, int, int, float, cudaStream_t);
void softmax(float *, int, int, int, cudaStream_t);
void attend(const float *, const __nv_bfloat16 *, __nv_bfloat16 *, int, int, int, int, int, cudaStream_t);
void residual(__nv_bfloat16 *, const __nv_bfloat16 *, int, cudaStream_t);
void swiglu(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int, cudaStream_t);
void argmax(const float *, int, uint32_t *, cudaStream_t);
}
