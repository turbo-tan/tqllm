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

constexpr float fitq_code_centre(uint8_t code) {
    constexpr float kCentres[8] = {126.35546875f, 126.35546875f, 126.35546875f, 21.0f, 28.5f, 114.5f, 112.5f, 128.0f};
    return code < 8 ? kCentres[code] : 128.0f;
}

} // namespace tqllm
