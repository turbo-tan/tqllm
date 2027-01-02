#pragma once

#include <cstddef>
#include <cstdint>

namespace tqllm {

// Host payload header. Parts follow in order: input sign bits, row scales
// (FP16 in FITQ 1.0, FP32 when kFitqFlagScaleF32 is set), output sign bits,
// streams. All fields are little-endian.
constexpr uint8_t kFitqCodeFq3p5  = 3;   // FITQ 2.0 fq3p5 (also FITQ 1.0 t3p5): Q2 + 2-bit fine, W=28, centre 21
constexpr uint8_t kFitqCodeFq4    = 4;   // FITQ 2.0 fq4 (also FITQ 1.0 t4): Q3 + 2-bit fine, W=32, centre 28.5
constexpr uint8_t kFitqCodeFq5    = 5;   // FITQ 2.0 fq5 (also FITQ 1.0 t5): Q3 + 3-bit fine, W=40, centre 114.5
constexpr uint8_t kFitqCodePlain8 = 7;
constexpr uint8_t kFitqCodeFq6    = 8;   // FITQ 2.0 fq6: Q4 + 4-bit fine, 3 c + 4 f, centre 120
constexpr uint8_t kFitqCodeFq0p5  = 9;   // FITQ 2.0 fq0p5: V16_LIN, V=16, kS=8, W=4, centre 1.5
constexpr uint8_t kFitqCodeFq0p75 = 10;  // FITQ 2.0 fq0p75: V16_TERN, V=16, kS=12, W=6, centre 1.0
constexpr uint8_t kFitqCodeFq1    = 11;  // FITQ 2.0 fq1: U4_V8, V=8, kS=8, W=8, centre 7.5
constexpr uint8_t kFitqCodeFq1p25 = 12;  // FITQ 2.0 fq1p25: Q2, V=8, kS=10, W=10, centre 15.0
constexpr uint8_t kFitqCodeFq1p5  = 13;  // FITQ 2.0 fq1p5: Q2, V=8, kS=12, W=12, centre 15.0
constexpr uint8_t kFitqCodeFq1p75 = 14;  // FITQ 2.0 fq1p75: Q2, V=4, kS=7, W=14, centre 15.0
constexpr uint8_t kFitqCodeFq2    = 15;  // FITQ 2.0 fq2: Q3, V=4, kS=8, W=16, centre 22.5
constexpr uint8_t kFitqCodeFq2p5  = 16;  // FITQ 2.0 fq2p5: Q3, V=4, kS=10, W=20, centre 22.5
constexpr uint8_t kFitqCodeFq3    = 17;  // FITQ 2.0 fq3: Q2 + 1-bit fine, V=4, kS=12, W=24, centre 19.0
constexpr uint8_t kFitqCodeFq4p5  = 18;  // FITQ 2.0 fq4p5: Q3 + 2-bit fine, V=4, kS=18, W=36, centre 28.5
constexpr uint8_t kFitqCodeFq5p5  = 19;  // FITQ 2.0 fq5p5: Q3 + 4-bit fine, L=24, V=4, kS=22, W=44, centre 97.5
constexpr uint8_t kFitqCodeMax    = 19;
constexpr uint8_t kFitqMaxRotInLog2 = 13;   // FITQ 1.0 full-row rotation cap (cols <= 8192)
constexpr uint8_t kFitqMaxRotOutLog2 = 12;

// FitqMat::flags bitmask. Bits 0..1 match FITQ 1.0 (2 * has_in_sign + has_out_sign).
constexpr uint8_t kFitqFlagOutSign    = 1u << 0;
constexpr uint8_t kFitqFlagInSign     = 1u << 1;
constexpr uint8_t kFitqFlagScaleF32   = 1u << 2;  // FITQ 2.0: row scales are F32 (4 B/row)
constexpr uint8_t kFitqFlagInputMajor = 1u << 3;  // FITQ 2.0: streams are [cols/16][rows/16][W] input-major
constexpr uint8_t kFitqFlagA8Block128 = 1u << 4;  // FITQ 2.0: A8 quantization uses 128-element input blocks
constexpr uint8_t kFitqV2Flags        = kFitqFlagScaleF32 | kFitqFlagInputMajor | kFitqFlagA8Block128;
constexpr uint8_t kFitqV2Plain8Flags  = kFitqFlagScaleF32 | kFitqFlagA8Block128;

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

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint64_t fitq_stream_offset(const FitqMat & h, bool aligned) {
    const uint64_t end = sizeof(h) + uint64_t(h.sign_bytes) + h.row_scale_bytes + h.out_sign_bytes;
    return aligned ? (end + 15) & ~uint64_t(15) : end;
}

enum class FitqCodeFamily : uint8_t {
    SyAv    = 0,  // FITQ 1.0 multiply-fold (t2, t2p5, t3)
    V16Lin  = 1,  // FITQ 2.0 V=16 2-bit linear (fq0p5, q in 0..3)
    V16Tern = 2,  // FITQ 2.0 V=16 ternary (fq0p75, q in 0..2)
    U4V8    = 3,  // FITQ 2.0 V=8 4-bit uniform (fq1, q in 0..15)
    Q2      = 4,  // 2-nibble sum (fq1p25/fq1p5 V=8; fq1p75/fq3/fq3p5/t3p5 V=4)
    Q3      = 5,  // 3-nibble sum (fq2/fq2p5/fq4/fq4p5/fq5/fq5p5/t4/t5/t6 V=4)
    Q4      = 6,  // 4-nibble sum (fq6 V=4)
};

struct FitqCodeParams {
    uint8_t state_bits, step_bits, fine_bits, coarse_scale, fine_scale;
    float centre;
    uint8_t nibbles;     // nibbles summed into the coarse value; 0 for SyAv/V16/U4V8
    uint8_t vec_len;     // values emitted per step V (4, 8, or 16)
    uint8_t tile_words;  // U32 words per 16x16 (256-value) tile W
    FitqCodeFamily family;
};

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr FitqCodeParams fitq_code_params(int code) {
    switch (code) {
        case 0:               return {32,  8, 0, 0, 0, 126.35546875f, 0,  4, 16, FitqCodeFamily::SyAv};
        case 1:               return {32, 10, 0, 0, 0, 126.35546875f, 0,  4, 20, FitqCodeFamily::SyAv};
        case 2:               return {32, 12, 0, 0, 0, 126.35546875f, 0,  4, 24, FitqCodeFamily::SyAv};
        case kFitqCodeFq3p5:  return {24, 14, 2, 1, 4,  21.0f,        2,  4, 28, FitqCodeFamily::Q2};
        case kFitqCodeFq4:    return {32, 16, 2, 1, 4,  28.5f,        3,  4, 32, FitqCodeFamily::Q3};
        case kFitqCodeFq5:    return {32, 20, 3, 4, 7, 114.5f,        3,  4, 40, FitqCodeFamily::Q3};
        case 6:               return {32, 24, 4, 4, 3, 112.5f,        3,  4, 48, FitqCodeFamily::Q3};
        case kFitqCodeFq6:    return {32, 24, 4, 3, 4, 120.0f,        4,  4, 48, FitqCodeFamily::Q4};
        case kFitqCodeFq0p5:  return {32,  8, 0, 1, 0,   1.5f,        0, 16,  4, FitqCodeFamily::V16Lin};
        case kFitqCodeFq0p75: return {32, 12, 0, 1, 0,   1.0f,        0, 16,  6, FitqCodeFamily::V16Tern};
        case kFitqCodeFq1:    return {32,  8, 0, 1, 0,   7.5f,        0,  8,  8, FitqCodeFamily::U4V8};
        case kFitqCodeFq1p25: return {32, 10, 0, 1, 0,  15.0f,        2,  8, 10, FitqCodeFamily::Q2};
        case kFitqCodeFq1p5:  return {32, 12, 0, 1, 0,  15.0f,        2,  8, 12, FitqCodeFamily::Q2};
        case kFitqCodeFq1p75: return {32,  7, 0, 1, 0,  15.0f,        2,  4, 14, FitqCodeFamily::Q2};
        case kFitqCodeFq2:    return {32,  8, 0, 1, 0,  22.5f,        3,  4, 16, FitqCodeFamily::Q3};
        case kFitqCodeFq2p5:  return {32, 10, 0, 1, 0,  22.5f,        3,  4, 20, FitqCodeFamily::Q3};
        case kFitqCodeFq3:    return {32, 12, 1, 1, 8,  19.0f,        2,  4, 24, FitqCodeFamily::Q2};
        case kFitqCodeFq4p5:  return {32, 18, 2, 1, 4,  28.5f,        3,  4, 36, FitqCodeFamily::Q3};
        case kFitqCodeFq5p5:  return {24, 22, 4, 3, 4,  97.5f,        3,  4, 44, FitqCodeFamily::Q3};
        default:              return {32,  8, 0, 0, 0, 128.0f,        0,  4,  0, FitqCodeFamily::SyAv};
    }
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr bool fitq_is_v2_packed_code(uint8_t code) {
    return code == kFitqCodeFq3p5 || code == kFitqCodeFq4 || code == kFitqCodeFq5 ||
           (code >= kFitqCodeFq6 && code <= kFitqCodeMax);
}

constexpr bool fitq_v2_params_consistent() {
    for (uint8_t c = 0; c <= kFitqCodeMax; ++c) {
        if (!fitq_is_v2_packed_code(c)) continue;
        const auto p = fitq_code_params(c);
        if (uint32_t(p.tile_words) * uint32_t(p.vec_len) != 8u * uint32_t(p.step_bits)) return false;
    }
    return true;
}
static_assert(fitq_v2_params_consistent(), "FITQ 2.0 tile_words * vec_len must equal 8 * step_bits");

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr bool fitq_is_v2_code(uint8_t code) {
    return fitq_is_v2_packed_code(code) || code == kFitqCodePlain8;
}

// Signed-int8 lowering (FORMAT.md section 2.2): only fq5 (q<=229), fq5p5 (q<=195), fq6 (q<=240), and
// plain8 (q<=255) exceed 127 and need q ^ 0x80 with centre shifted by -128. All 12 lower codes stay in 0..57.
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr bool fitq_v2_xor_sign(uint8_t code) {
    return code == kFitqCodeFq5 || code == kFitqCodeFq5p5 || code == kFitqCodeFq6 || code == kFitqCodePlain8;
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
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint32_t fitq_mix(uint32_t phase) {
    return phase == 0 ? 0x229c08b7u : phase == 1 ? 0x1721c301u : phase == 2 ? 0x1cbe79b1u : 0xef93fdedu;
}
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint32_t fitq_split_lo(uint32_t phase) {
    return phase == 0 ? 0xa4b0a0d3u : phase == 1 ? 0x56a38bfbu : phase == 2 ? 0x67bc822du : 0xed744423u;
}
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint32_t fitq_split_hi(uint32_t phase) {
    return phase == 0 ? 0xca260199u : phase == 1 ? 0xe0a3bae7u : phase == 2 ? 0x30541ca5u : 0x6764aa37u;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint32_t fitq_tile_bytes(uint8_t code) {
    return code == kFitqCodePlain8 ? 256u : uint32_t(fitq_code_params(code).tile_words) * 4u;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr float fitq_code_centre(uint8_t code) {
    return fitq_code_params(code).centre;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr float fitq_v2_centre_shift(uint8_t code) {
    return fitq_v2_xor_sign(code) ? (fitq_code_centre(code) - 128.0f) : fitq_code_centre(code);
}

// GPU carry-free SWAR signed-int8 bias folding for integer-centre FITQ 2.0 packed codes:
// (q + bias) ^ 0x80 == int8_t(q - centre) with max(q) + bias <= 248 < 256 (zero inter-byte carry),
// making the per-block centre shift identically 0.0f in INT32 (0-ULP bit-exact vs FP32 subtraction
// since |dot| and |centre * qsum| both stay strictly below 2^24).
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint8_t fitq_v2_gpu_bias(uint8_t code) {
    if (!fitq_is_v2_packed_code(code)) return 0u;
    const float c = fitq_code_params(code).centre;
    const uint32_t ci = uint32_t(c);
    return (c >= 0.0f && c < 128.0f && c == float(ci)) ? uint8_t(128u - ci) : 0u;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr bool fitq_v2_gpu_xor_sign(uint8_t code) {
    return fitq_v2_xor_sign(code) || fitq_v2_gpu_bias(code) != 0u;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr float fitq_v2_gpu_centre_shift(uint8_t code) {
    return fitq_v2_gpu_bias(code) != 0u ? 0.0f : fitq_v2_centre_shift(code);
}

constexpr bool fitq_v2_gpu_bias_consistent() {
    for (uint8_t c = 0; c <= kFitqCodeMax; ++c) {
        if (!fitq_is_v2_packed_code(c)) continue;
        const uint8_t b = fitq_v2_gpu_bias(c);
        if (b == 0u) continue;
        if (b >= 128u) return false;
        const auto p = fitq_code_params(c);
        if (p.centre != float(128u - uint32_t(b))) return false;
        const uint32_t max_c = p.nibbles ? uint32_t(p.nibbles) * 15u
                             : (p.family == FitqCodeFamily::V16Tern ? 2u
                             : (p.family == FitqCodeFamily::V16Lin ? 3u
                             : (p.family == FitqCodeFamily::U4V8 ? 15u : 0u)));
        const uint32_t max_f = (1u << p.fine_bits) - 1u;
        const uint32_t max_q = uint32_t(p.coarse_scale) * max_c + uint32_t(p.fine_scale) * max_f;
        if (max_q + uint32_t(b) > 255u) return false;
    }
    return true;
}
static_assert(fitq_v2_gpu_bias_consistent(), "FITQ 2.0 GPU bias folding must match integer centre without byte carry");

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr bool fitq2_ring_word_counts(uint8_t code, uint32_t nvals, uint32_t & wc, uint32_t & wf) {
    if (!fitq_is_v2_packed_code(code)) return false;
    if (nvals == 0u || nvals > 256u || (nvals & 31u) != 0u) return false;
    const auto p = fitq_code_params(code);
    const uint32_t ns = nvals / uint32_t(p.vec_len);
    const uint32_t ks_c = uint32_t(p.step_bits) - uint32_t(p.vec_len) * uint32_t(p.fine_bits);
    if ((ns & 3u) != 0u || ns * ks_c < uint32_t(p.state_bits)) return false;
    wc = (ns * ks_c + 31u) / 32u;
    // Every fine-bearing code has vec_len == 4 and nvals % 32 == 0, so ns = nvals / 4 is a multiple of 8.
    wf = (nvals / 32u) * uint32_t(p.fine_bits);
    return true;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint32_t fitq2_row_words(uint8_t code, uint32_t width) {
    if (!fitq_is_v2_packed_code(code) || width == 0u || (width & 31u) != 0u) return 0u;
    const auto p = fitq_code_params(code);
    const uint32_t nfull = width / 256u;
    const uint32_t rem = width % 256u;
    uint32_t tail_w = 0u;
    if (rem != 0u) {
        uint32_t wc = 0u, wf = 0u;
        if (!fitq2_ring_word_counts(code, rem, wc, wf)) return 0u;
        tail_w = wc + wf;
    }
    return nfull * uint32_t(p.tile_words) + tail_w;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint8_t fitq2_pack_layout(uint8_t code, bool rot_out) {
    return uint8_t((code & 0x7fu) | (rot_out ? 0x80u : 0u));
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr uint8_t fitq2_layout_code(uint8_t layout) {
    return uint8_t(layout & 0x7fu);
}

// Row counts a FITQ 2.0 matrix may have. Output rotation and the packed codes work in blocks of 128 rows; a plain8 matrix
// without output rotation is stored row by row, so a head may have any multiple of 16 (a vocabulary of 202,048 rows).
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr bool fitq2_rows_ok(int64_t rows, bool plain8, bool rot_out) {
    return rows > 0 && rows % (plain8 && !rot_out ? 16 : 128) == 0;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr bool fitq2_layout_rot_out(uint8_t layout) {
    return (layout & 0x80u) != 0u;
}

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
__host__ __device__
#endif
constexpr size_t fitq2_layout_slot_bytes(int rows, int cols, uint8_t layout) {
    const uint8_t code = fitq2_layout_code(layout);
    if (rows <= 0 || cols <= 0 || (rows & 127) != 0 || (cols & 127) != 0 || !fitq_is_v2_packed_code(code))
        return 0u;
    const bool rot_out = fitq2_layout_rot_out(layout);
    const uint64_t end_hdr = sizeof(FitqMat) + uint64_t(cols >> 3) + uint64_t(rows) * 4ull +
                             (rot_out ? uint64_t(rows >> 3) : 0ull);
    const uint64_t st_off = (end_hdr + 15ull) & ~uint64_t(15);
    const uint64_t stream_b = uint64_t(rows >> 4) * uint64_t(cols >> 4) * uint64_t(fitq_tile_bytes(code));
    const uint64_t total = (st_off + stream_b + 63ull) & ~uint64_t(63);
    return total <= 0xffffffffull ? size_t(total) : 0u;
}

} // namespace tqllm
