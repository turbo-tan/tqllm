#pragma once
// Device layouts of GGUF blocks whose size is not a multiple of 16 bytes. Q6_K (210 bytes: ql[128], qh[64], scales[16],
// d) is split into three regions so that a shader reads the quants with 16-byte loads: [blocks][192] quants, then
// [blocks][16] int8 scales, then [blocks] FP16 d (padded to whole 32-bit words). Blocks in row-major order.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tqllm::vk {
inline std::vector<unsigned char> q6k_split(const unsigned char * src, size_t blocks) {
    std::vector<unsigned char> out((blocks * 210 + 3) / 4 * 4);
    unsigned char * qs = out.data(), * sc = qs + blocks * 192, * d = sc + blocks * 16;
    for (size_t b = 0; b < blocks; ++b, src += 210) {
        std::memcpy(qs + b * 192, src, 192);
        std::memcpy(sc + b * 16, src + 192, 16);
        std::memcpy(d + b * 2, src + 208, 2);
    }
    return out;
}
// offsets of the scale and d regions in 32-bit words (the shader's push constants)
inline void q6k_regions(size_t blocks, uint32_t & scales_word, uint32_t & d_word) {
    if (blocks * 210 / 4 > UINT32_MAX) throw std::invalid_argument("Q6_K split layout: block count");
    scales_word = uint32_t(blocks * 192 / 4);
    d_word = uint32_t(blocks * 208 / 4);
}
// Q8_0 (34 bytes: FP16 d, 32 int8) split the same way: [blocks][32] quants, then [blocks] FP16 d (whole 32-bit words).
inline std::vector<unsigned char> q8_split(const unsigned char * src, size_t blocks) {
    std::vector<unsigned char> out((blocks * 34 + 3) / 4 * 4);
    unsigned char * qs = out.data(), * d = qs + blocks * 32;
    for (size_t b = 0; b < blocks; ++b, src += 34) {
        std::memcpy(d + b * 2, src, 2);
        std::memcpy(qs + b * 32, src + 2, 32);
    }
    return out;
}
inline uint32_t q8_d_word(size_t blocks) {
    if (blocks * 34 / 4 > UINT32_MAX) throw std::invalid_argument("Q8_0 split layout: block count");
    return uint32_t(blocks * 32 / 4);
}
// TQT / TQT3 / TQT2 (2 + sb bytes per 128 weights, sb = KB * 8 in {64, 48, 32}, all multiples of 16 bytes):
// split into [blocks][sb] stream bytes (16-byte aligned), then [blocks] FP16 scales (padded to whole 32-bit words).
inline std::vector<unsigned char> tqt_split(const unsigned char * src, size_t blocks, size_t sb) {
    const size_t gb = 2 + sb;
    std::vector<unsigned char> out((blocks * gb + 3) / 4 * 4);
    unsigned char * qs = out.data(), * d = qs + blocks * sb;
    for (size_t b = 0; b < blocks; ++b, src += gb) {
        std::memcpy(d + b * 2, src, 2);
        std::memcpy(qs + b * sb, src + 2, sb);
    }
    return out;
}
inline uint32_t tqt_d_word(size_t blocks, size_t sb) {
    if ((blocks * (2 + sb) + 3) / 4 > UINT32_MAX) throw std::invalid_argument("TQT split layout: block count");
    return uint32_t(blocks * sb / 4);
}
}  // namespace tqllm::vk
