#pragma once
// Host dequantisation of GGUF block formats used by drafter checkpoints (load time only).
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace tqllm {

// n elements of GGML type `type` (F32, F16, BF16, Q4_K, Q6_K) -> FP32.
float half_to_float(uint16_t h);
// FP32 -> FP16 bits, round to nearest even (no _Float16: GCC 12 has none in C++ on x86)
uint16_t float_to_half(float f);
// OCP E4M3 byte -> float (0x7F / 0xFF = NaN)
float e4m3_to_float(uint8_t b);
// Q4_K / Q5_K 6-bit scale and min of sub-block j (0..7) from the 12-byte scales field.
void scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m);
// Q3_K: 12-byte packed scales -> 16 signed scales (6-bit value - 32).
void q3k_scales(const uint8_t * p, int8_t * sc);
void dequantize_host(uint32_t type, const void * src, float * dst, int64_t n);
// a plugin format's CPU reference (include/tqllm/plugin.h ABI 2), used for types no built-in reference covers
using HostDequant = std::function<void(const void * src, float * dst, int64_t n)>;
void register_host_dequant(uint32_t type, HostDequant f);
// Matrix-aware CPU reference for formats whose payload carries its own header/scales (FITQ).
using HostDequantRows = std::function<void(const void * src, size_t src_bytes, float * dst, int64_t rows, int64_t cols)>;
void register_host_dequant_rows(uint32_t type, HostDequantRows f);
// The same for a [rows][cols] matrix; layouts whose rows carry their own scales (MXFP8) need the row length.
// Types registered via register_host_dequant_rows require the bounded overload below.
void dequantize_host_rows(uint32_t type, const void * src, float * dst, int64_t rows, int64_t cols);
void dequantize_host_rows(uint32_t type, const void * src, size_t src_bytes, float * dst, int64_t rows, int64_t cols);
// FP32 -> GGML Q4_0 blocks (n a multiple of 32; 18 bytes per 32 values): llama.cpp's rounding (d = the block's
// largest-magnitude value / -8, code = (x / d + 8.5) clamped to 15), so dequantize_host(2, ...) gives (code - 8) d
void quantize_q4_0_host(const float * src, void * dst, int64_t n);
// TQ3 rotation of one 32-value block (model basis -> the rotated basis TQ3 formats store and decode in)
void tq3_rotate_block(float * v);

} // namespace tqllm
