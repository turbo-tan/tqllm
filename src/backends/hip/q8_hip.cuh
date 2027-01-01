#pragma once
// Shared AMD ROCm/HIP wave32 Q8_0 / Q8E unpack helper and routed-expert kernel declarations
// (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Layout matches CUDA i8h.cpp (Q8E, engine id 1020) and CPU cpu_kquant::kQ8e:
//   - w:   [rows, cols] signed int8_t weights (contiguous row-major).
//   - aux: [rows, cols / 32] __half block scales (1 FP16 scale per 32 weights).
#include "hip_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace tqllm_hip::q8 {

// Exact bit-preserving unpack of 16 signed int8 weights into 8 FP16 pairs (all int8_t in [-128, 127] are exact in FP16).
__device__ __forceinline__ void unpack_i8_16_to_f16x2(const int8_t (&qb)[16], tqllm_hip::f16x2 (&wh)[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        wh[j] = tqllm_hip::f16x2{static_cast<_Float16>(qb[2 * j]), static_cast<_Float16>(qb[2 * j + 1])};
    }
}

__device__ __forceinline__ void unpack_i8_16_to_f16x2(uint4 raw, tqllm_hip::f16x2 (&wh)[8]) {
    int8_t qb[16];
    std::memcpy(qb, &raw, sizeof(qb));
    unpack_i8_16_to_f16x2(qb, wh);
}

void expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                   int rows, int k, int max_experts, const int * ids, int n, int topk,
                   bool per_expert_input, cudaStream_t s);

void expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                    const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                    int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s);

void expert_matvec2_swiglu(const void * wg, const void * auxg, const void * wu, const void * auxu,
                           const __half * x, __half * ax,
                           int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s);

void expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s);

void expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s);

void expert_matvec_dedup2_swiglu(const void * wg, const void * auxg, const void * wu, const void * auxu,
                                 const __half * x, __half * ax,
                                 int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s);

void expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                 int rows, int k, const int * counts, const int * groups, int capacity,
                 int experts, int topk, bool per_expert_input, cudaStream_t s);

// Packed host-counts fast path supports experts <= 16384 and capacity <= 262144; above that `counts` must be non-null.
void expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                  int rows, int k, const int * counts, const int * host_counts,
                                  const int * groups, int capacity, int experts, int topk,
                                  bool per_expert_input, cudaStream_t s);

void expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                    int rows, int k, float clamp_scale, const int * counts,
                                    const int * host_counts, const int * groups, int capacity,
                                    int experts, int topk, bool per_expert_input, cudaStream_t s);

void expert_gemm_gateup(const void * wg, const void * auxg, const void * wu, const void * auxu,
                        const __half * x, __half * y, int rows, int k, const int * counts,
                        const int * groups, int capacity, int experts, int topk, cudaStream_t s);

}  // namespace tqllm_hip::q8
