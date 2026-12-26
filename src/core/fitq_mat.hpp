#pragma once

#include <cstdint>

namespace tqllm {

// Host payload header. Parts follow in order: input sign bits, row scales
// (FP16 in FITQ 1.0, FP32 when kFitqFlagScaleF32 is set), output sign bits,
// streams. All fields are little-endian.
constexpr uint8_t kFitqCodePlain8 = 7;
constexpr uint8_t kFitqCodeFq6 = 8;         // FITQ 2.0 fq6: four nibbles + 4-bit fine, 3 c + 4 f, centre 120
constexpr uint8_t kFitqMaxRotInLog2 = 13;   // FITQ 1.0 full-row rotation cap (cols <= 8192)
constexpr uint8_t kFitqMaxRotOutLog2 = 12;

// FitqMat::flags bitmask. Bits 0..1 match FITQ 1.0 (2 * has_in_sign + has_out_sign).
constexpr uint8_t kFitqFlagOutSign    = 1u << 0;
constexpr uint8_t kFitqFlagInSign     = 1u << 1;
constexpr uint8_t kFitqFlagScaleF32   = 1u << 2;  // FITQ 2.0: row scales are F32 (4 B/row)
constexpr uint8_t kFitqFlagInputMajor = 1u << 3;  // FITQ 2.0: streams are [cols/16][rows/16][W] input-major
constexpr uint8_t kFitqFlagA8Block128 = 1u << 4;  // FITQ 2.0: A8 quantization uses 128-element input blocks
constexpr uint8_t kFitqV2Flags = kFitqFlagScaleF32 | kFitqFlagInputMajor | kFitqFlagA8Block128;

struct FitqMat {
    uint32_t magic = 0x51544946;  // "FITQ"
    uint8_t code = 0, rot_in_log2 = 0, rot_out_log2 = 0, flags = 0;
    uint32_t rows = 0, cols = 0;  // the LM head has more than 65535 rows
    uint32_t sign_bytes = 0, row_scale_bytes = 0, out_sign_bytes = 0, stream_bytes = 0, slot_bytes = 0;
    float unit = 1, centre = 128;
    uint32_t reserved[5]{};
};
using FitqSlot = FitqMat;
static_assert(sizeof(FitqMat) == 64);

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint64_t fitq_stream_offset(const FitqMat & h, bool aligned) {
    const uint64_t end = sizeof(h) + uint64_t(h.sign_bytes) + h.row_scale_bytes + h.out_sign_bytes;
    return aligned ? (end + 15) & ~uint64_t(15) : end;
}

struct FitqCodeParams {
    uint8_t state_bits, step_bits, fine_bits, coarse_scale, fine_scale;
    float centre;
    uint8_t nibbles;  // nibbles summed into the coarse value; 0: the multiply-fold of t2, t2p5 and t3
};

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr FitqCodeParams fitq_code_params(int code) {
    switch (code) {
        case 0: return {32,  8, 0, 0, 0, 126.35546875f, 0};
        case 1: return {32, 10, 0, 0, 0, 126.35546875f, 0};
        case 2: return {32, 12, 0, 0, 0, 126.35546875f, 0};
        case 3: return {24, 14, 2, 1, 4, 21.0f, 2};
        case 4: return {32, 16, 2, 1, 4, 28.5f, 3};
        case 5: return {32, 20, 3, 4, 7, 114.5f, 3};
        case 6: return {32, 24, 4, 4, 3, 112.5f, 3};
        case kFitqCodeFq6: return {32, 24, 4, 3, 4, 120.0f, 4};
        default: return {32, 8, 0, 0, 0, 128.0f, 0};
    }
}

struct FitqCodeSpec {
    const char * name;
    uint8_t state_bits, step_bits, fine_bits, coarse_scale, fine_scale;
    float centre;
    uint8_t nibbles;
};

constexpr FitqCodeSpec fitq_code_spec(const char * name, int code) {
    const auto p = fitq_code_params(code);
    return {name, p.state_bits, p.step_bits, p.fine_bits, p.coarse_scale, p.fine_scale, p.centre, p.nibbles};
}

constexpr FitqCodeSpec kFitqCodes[7] = {
    fitq_code_spec("t2", 0),   fitq_code_spec("t2p5", 1), fitq_code_spec("t3", 2),
    fitq_code_spec("t3p5", 3), fitq_code_spec("t4", 4),   fitq_code_spec("t5", 5),
    fitq_code_spec("t6", 6),
};
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t fitq_mix(uint32_t phase) {
    return phase == 0 ? 0x229c08b7u : phase == 1 ? 0x1721c301u : phase == 2 ? 0x1cbe79b1u : 0xef93fdedu;
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t fitq_split_lo(uint32_t phase) {
    return phase == 0 ? 0xa4b0a0d3u : phase == 1 ? 0x56a38bfbu : phase == 2 ? 0x67bc822du : 0xed744423u;
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t fitq_split_hi(uint32_t phase) {
    return phase == 0 ? 0xca260199u : phase == 1 ? 0xe0a3bae7u : phase == 2 ? 0x30541ca5u : 0x6764aa37u;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t fitq_tile_bytes(uint8_t code) {
    return (code < 7 || code == kFitqCodeFq6)
        ? uint32_t(fitq_code_params(code).step_bits) * 8u
        : (code == kFitqCodePlain8 ? 256u : 0u);
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr float fitq_code_centre(uint8_t code) {
    return (code < 7 || code == kFitqCodeFq6) ? fitq_code_params(code).centre : 128.0f;
}

} // namespace tqllm
