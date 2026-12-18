#pragma once
// CPU matmul for bank-packed GGUF IQ / Q2_K / Q3_K / NVFP4G expert layouts (no CUDA headers).
// Reads directly from pinned HostExpertTier (W, aux) blocks produced by WeightFormat::load_into() across
// all 12 bank-packed formats:
//   Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19),
//   IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29), NVFP4G (323).
// Provides both exact FP32-activation matmul (`iq_bank_matmul`) and high-throughput Q8_K int8-activation
// AVX2 matmul (`iq_bank_matmul_q8`, matching `cpu_kquant.hpp`'s `Xq` activation model).
// Single-threaded per call: callers split rows across worker threads. tests/cpu_iq.cpp.
#include "cpu_kquant.hpp"

#include <cstdint>

namespace tqllm { namespace cpu {

bool iq_bank_supported(uint32_t gguf_type);
int iq_bank_col_align(uint32_t gguf_type);
int64_t iq_bank_row_bytes(uint32_t gguf_type, int cols);
int64_t iq_bank_aux_row_bytes(uint32_t gguf_type, int cols);

// Whether `iq_bank_matmul_q8` has a native int8-activation AVX2 fast path for `gguf_type` on this CPU.
bool iq_bank_q8_supported(uint32_t gguf_type);
// Required `Xq::block` size (256 for 256-elem super-block formats, 32 for IQ4_NL) when calling `iq_bank_matmul_q8`.
int iq_bank_q8_act_block(uint32_t gguf_type);

// y[j][r - r0] = dot(row r of (W, aux), x[j]) for j in [0, m) and r in [r0, r1).
// Exact FP32-activation path: uses AVX2+FMA+F16C for NVFP4G when available on x86-64, and delegates
// the 11 integer-grid formats to the portable scalar reference (production AVX2 uses iq_bank_matmul_q8).
void iq_bank_matmul(uint32_t gguf_type, const uint8_t * W, const uint8_t * aux, int cols,
                    const float * const * x, int m, int r0, int r1, float * const * y);

// High-throughput Q8_K int8-activation path (AVX2 maddubs_epi16 / sign_epi8 + madd_epi16).
// Preconditions for each j in [0, m):
//   - y[j] != nullptr and x[j] != nullptr with x[j]->cols == cols and x[j]->block == iq_bank_q8_act_block(gguf_type),
//   - x[j]->q.size() >= cols with quantized values in [-127, +127] (as produced by quantize_x*),
//   - x[j]->d.size() >= cols / block, and x[j]->sum16.size() >= cols / 16 for IQ1_S / Q2_K / Q3_K.
void iq_bank_matmul_q8(uint32_t gguf_type, const uint8_t * W, const uint8_t * aux, int cols,
                       const Xq * const * x, int m, int r0, int r1, float * const * y);

// Portable scalar reference implementation (always exact against dequantize_host_rows).
void iq_bank_matmul_scalar(uint32_t gguf_type, const uint8_t * W, const uint8_t * aux, int cols,
                           const float * const * x, int m, int r0, int r1, float * const * y);

}}  // namespace tqllm::cpu
