#pragma once
// Grouped MoE expert kernels for GPUs without the m16n8 tensor-core shapes (Volta sm_70; device_caps.hpp), the routes of
// k_expert_matvec / _dedup / matvec2 / _dedup2 / k_expert_gemm there (quant_experts.cu). Each output is computed exactly as
// the dense Volta matvec computes it (volta_gemv.cuh: FP16 weights decoded per thread, HMMA m8n8k4, the same summation
// order), so a grouped output equals the row-sliced matvec bit for bit; each weight row is read once per group of columns
// that use it (prefill: 64). The bank is one matrix of experts x rows rows (expert e at rows e * rows ..), in the format's
// device layout.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tqllm_cuda::volta {

// u4h-family formats (quant_kernels.cuh numbering) with a Volta expert kernel
bool ex_supported(int fmt);

// Decode. ids: dedup = false: one expert id per assignment (n * topk; -1: skipped), the input of assignment a is column
// per_expert ? a : a / topk, its output column a; dedup = true: groups of kDedupStride ints (expert, columns, input
// columns, output columns; quant_kernels.cuh), ngroups of them (a group with expert -1 ends the list). wb / auxb / yb:
// the second matrix of a paired launch (gate + up, same shape), or null. y [column][rows].
void ex_matvec(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, const __half * x,
               __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int k, const int * ids, int ngroups, int topk,
               bool per_expert, bool dedup, cudaStream_t s);

// Prefill: expert e takes counts[e] assignments groups[e * capacity + j]; the input of assignment a is column
// per_expert ? a : a / topk, its output column a (y [assignment][rows]).
void ex_gemm(int fmt, const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y, int rows, int k,
             const int * counts, const int * groups, int capacity, int experts, int topk, bool per_expert, cudaStream_t s);

// Fused gate + up + BF16-rounded SwiGLU decode kernel (bit-identical to ex_matvec + fn_swiglu_bf16_h).
bool ex_swiglu_supported(int fmt_g, int fmt_u);
void ex_matvec_swiglu(int fmt_g, int fmt_u, const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu,
                      const __half * x, __half * ax, int rows, int k, const int * ids, int ngroups, int topk,
                      bool dedup, cudaStream_t s);

// Tensor-Core FP16->FP32 grouped MoE prefill pass for plain formats. Every GEMM has one shape (an expert's tokens in
// column tiles of kVoltaTileN, kVoltaBatch tiles per call), so a token's output does not depend on the experts beside it.
constexpr int kVoltaTileN = 128, kVoltaBatch = 16;
__host__ __device__ inline int volta_tile_cols(int count) { return (count + kVoltaTileN - 1) / kVoltaTileN * kVoltaTileN; }
bool ex_volta_prefill_pass(void * cublas_handle,
                           int fg, const uint8_t * wg, const void * auxg,
                           int fu, const uint8_t * wu, const void * auxu,
                           int fd, const uint8_t * wd, const void * auxd,
                           const __half * xr, __nv_bfloat16 * ed,
                           int ff, int h, int topk,
                           const int * counts_host, const int * groups_dev, int cap, int W, cudaStream_t s);

}  // namespace tqllm_cuda::volta
