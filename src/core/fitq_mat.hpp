#pragma once

#include <cstdint>

namespace tqllm {

// Host payload header. Parts follow in order: input sign bits, FP16 row
// scales, output sign bits, streams. All fields are little-endian.
constexpr uint8_t kFitqCodePlain8 = 7;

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

struct FitqCodeSpec {
    const char * name;
    uint8_t state_bits, step_bits, fine_bits, coarse_scale, fine_scale;
    float centre;
};

constexpr FitqCodeSpec kFitqCodes[7] = {
    {"t2",   32,  8, 0, 0, 0, 126.35546875f},
    {"t2p5", 32, 10, 0, 0, 0, 126.35546875f},
    {"t3",   32, 12, 0, 0, 0, 126.35546875f},
    {"t3p5", 24, 14, 2, 1, 4, 21.0f},
    {"t4",   32, 16, 2, 1, 4, 28.5f},
    {"t5",   32, 20, 3, 4, 7, 114.5f},
    {"t6",   32, 24, 4, 4, 3, 112.5f},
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

constexpr uint32_t fitq_tile_bytes(uint8_t code) {
    return code < 7 ? uint32_t(kFitqCodes[code].step_bits) * 8u : (code == kFitqCodePlain8 ? 256u : 0u);
}

constexpr float fitq_code_centre(uint8_t code) {
    return code < 7 ? kFitqCodes[code].centre : 128.0f;
}

} // namespace tqllm
