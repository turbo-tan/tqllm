#pragma once
// Exact FP32-activation CPU matmul for bank-packed GGUF IQ / Q2_K / Q3_K / NVFP4G expert layouts (no CUDA headers).
// Reads directly from pinned HostExpertTier (W, aux) blocks produced by WeightFormat::load_into() without
// quantizing activations, matching GPU FP16/FP32 expert matvec numerics across all 12 bank-packed formats:
//   Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19),
//   IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29), NVFP4G (323).
// Single-threaded per call: callers split rows across worker threads. tests/cpu_iq.cpp.
#include <cstdint>

namespace tqllm { namespace cpu {

bool iq_bank_supported(uint32_t gguf_type);
int iq_bank_col_align(uint32_t gguf_type);
int64_t iq_bank_row_bytes(uint32_t gguf_type, int cols);
int64_t iq_bank_aux_row_bytes(uint32_t gguf_type, int cols);

// y[j][r - r0] = dot(row r of (W, aux), x[j]) for j in [0, m) and r in [r0, r1).
// Uses AVX2+FMA+F16C when available on x86-64, falling back to iq_bank_matmul_scalar otherwise.
void iq_bank_matmul(uint32_t gguf_type, const uint8_t * W, const uint8_t * aux, int cols,
                    const float * const * x, int m, int r0, int r1, float * const * y);

// Portable scalar reference implementation (always exact against dequantize_host_rows).
void iq_bank_matmul_scalar(uint32_t gguf_type, const uint8_t * W, const uint8_t * aux, int cols,
                           const float * const * x, int m, int r0, int r1, float * const * y);

}}  // namespace tqllm::cpu
