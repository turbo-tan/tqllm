#pragma once
// Internal declarations linking the split X3 kernel-family translation units into dispatch.cu's codec table
// (AGENTS.md rule 12: keep each .cu small so all kernel families compile in parallel within the build budget).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tqllm {
namespace x3 {

struct XwList;
struct XwMoeList;
struct XwPmoeList;

// Legacy x3v / sq GEMV (x3_legacy_gemv.cu)
template <int KH>
void x3_mul1_gemv(const float* A, const uint16_t* B, float* C, int size_m, int size_k, int size_n,
                  const half* suh, half* a_had, const half* svh, int* locks, cudaStream_t stream);
template <int KH>
size_t x3_mul1_ws_bytes(int size_k, int size_n);
void x3_testscalar_gemv(const float* A, const uint16_t* B, float* C, int size_m, int size_k, int size_n,
                        const half* suh, half* a_had, const half* svh, int* locks, cudaStream_t stream);
size_t x3_testscalar_ws_bytes(int size_k, int size_n);

// Reconstruct / dequantization kernels (x3_reconstruct.cu)
template <int KH>
void x3_mul1_dequant(half* W, const uint16_t* T, const half* suh, const half* svh, int rows, int cols,
                     cudaStream_t stream);
template <int KH>
void x3_mul1_dequant_rows(half* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows, int cols,
                          cudaStream_t stream);
template <int KH>
void x3_mul1_dequant_rows_range(half* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                                int cols, int r0, int nr, cudaStream_t stream);
template <int KH>
void x3_mul1_dequant_rows_i8(int8_t* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                             int cols, const float* sc, cudaStream_t stream);
void x3_testscalar_dequant(half* W, const uint16_t* T, const half* suh, const half* svh, int rows, int cols,
                           cudaStream_t stream);
void x3_testscalar_dequant_rows(half* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                                int cols, cudaStream_t stream);
void x3_testscalar_dequant_rows_range(half* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                                      int cols, int r0, int nr, cudaStream_t stream);
void x3_testscalar_dequant_rows_i8(int8_t* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                                   int cols, const float* sc, cudaStream_t stream);

// Dense window GEMV (x3_window.cu; KH in {3, 4, 5, 6, 7, 8, 10, 12, 16})
template <int KH>
void x3_mul1_window(const XwList& L, const half* x, __nv_bfloat16* y, int ldy, cudaStream_t stream);
template <int KH>
void x3_mul1_window_f32(const XwList& L, const half* x, float* y, int ldy, cudaStream_t stream);

// Routed-expert window GEMV & prompt GEMV (x3_moe_window.cu; KH in {2, 3, 4, 5, 6, 7, 8, 10, 12})
template <int KH>
void x3_mul1_moe(const XwMoeList* L, int parts, int max_cols, int n, int rows, int cols, int kparts,
                 __nv_bfloat16* ya, __nv_bfloat16* yb, cudaStream_t stream);
template <int KH>
void x3_mul1_moe_warm();
template <int KH>
void x3_mul1_moe_preflight(int parts, int n, int cols, int kparts, cudaStream_t stream);
template <int KH>
void x3_mul1_pmoe(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x, __nv_bfloat16* y,
                  cudaStream_t stream);
void x3_pmoe_had_in(const XwPmoeList* L, int parts, int n, int cols, const half* x, cudaStream_t stream);
void x3_pmoe_out(const XwPmoeList* L, int parts, int n, int rows, __nv_bfloat16* y, cudaStream_t stream);

// Wide K-tiled prompt GEMV (x3_pmoe_wide.cu for BN = 64, x3_pmoe_wide128.cu for BN = 128)
template <int KH>
void x3_mul1_pmoe_wide(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x, __nv_bfloat16* y,
                       cudaStream_t stream);
template <int KH>
void x3_mul1_pmoe_wide128(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x,
                          __nv_bfloat16* y, cudaStream_t stream);

}  // namespace x3
}  // namespace tqllm
