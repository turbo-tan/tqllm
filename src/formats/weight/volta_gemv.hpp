#pragma once
// Decode matvec kernels for GPUs without the m16n8 tensor-core shapes (Volta sm_70; device_caps.hpp), any column count
// (launches of up to 8 columns): Volta's own HMMA (mma.sync m8n8k4) on FP16 weights decoded in registers (the values the
// sm_80 kernels form) and the FP16 activations, FP32 accumulation. A column's result does not depend on how many columns
// run with it. Weights are read in the formats' device layouts (q4.cpp, i8h.cpp, tq4.cpp, tq3.cpp); the kernel bodies are
// compiled for sm < 80 only.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tqllm_cuda::volta {

// u4h-family id (quant_kernels.cuh numbering) this file has a kernel for: 0 U4H, 1 K4 (Q4_K), 2 K3, 6 K5 (Q5_K), 7 K6 (Q6_K),
// 15 I8H (Q8_0 / Q5_0 / the int8 LM head)
bool kq_supported(int fmt);
// y [ncols][ldy] (ldy 0: rows) = W x; rid: output row r reads weight row rid[r] (a row subset), null = identity
void kq_gemv(int fmt, const uint8_t * w, const void * aux, const __half * x, float * y, int rows, int k, int ncols,
             cudaStream_t s, int ldy = 0, const uint32_t * rid = nullptr);
void kq_gemv(int fmt, const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y, int rows, int k, int ncols,
             cudaStream_t s, int ldy = 0, const uint32_t * rid = nullptr);
bool kq_k6_swiglu(const uint8_t * wa, const void * axa, const uint8_t * wb, const void * axb, const __half * x,
                  float * out, __half * out_h, int rows, int k, int ncols, cudaStream_t s);
bool kq_k6_pair(const uint8_t * wa, const void * axa, const uint8_t * wb, const void * axb, const __half * x,
                float * ya, float * yb, int rows_a, int rows_b, int k, int ncols, cudaStream_t s);
bool kq_k6_hc_up_mix_rs(const uint8_t * w6, const void * kr, const __half * lowh,
                         const float * rs_x, const float * rs, const float * gamma,
                         float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t s);
bool kq_pair_f32(int fmt, const uint8_t * wa, const void * axa, int rows_a, float * ya,
                 const uint8_t * wb, const void * axb, int rows_b, float * yb,
                 const __half * x, int k, int ncols, cudaStream_t s);
bool kq_i8h_split(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                  int lr, int streams, int k, int ncols, cudaStream_t s);
bool kq_i8h_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                   float * out, __half * out_h, int rows, int k, int ncols, cudaStream_t s);
// TQ4 (bits 4) / TQ3 (bits 3) in their device layouts (tq4.cpp / tq3.cpp); x in the Tq4Rot128 basis
void tq_gemv(int bits, const uint8_t * w, const __half * sc, const __half * x, float * y, int rows, int k, int ncols,
             cudaStream_t s, int ldy = 0);
void tq_gemv(int bits, const uint8_t * w, const __half * sc, const __half * x, __nv_bfloat16 * y, int rows, int k, int ncols,
             cudaStream_t s, int ldy = 0);

}  // namespace tqllm_cuda::volta
