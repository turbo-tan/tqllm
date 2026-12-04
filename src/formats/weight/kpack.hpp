#pragma once
// Host repack of one GGUF K-quant block into the engine's native K4 / K5 / K6 layout (q4.cpp loaders; the CPU expert
// kernels in src/experts/cpu_kquant.cpp read the same bytes in place from the pinned host-expert set).
// Every layout keeps the nibble of element e of a 32-value group at byte 8 * (e / 16) + ((e % 16) / 8) * 4 + e % 4, high
// nibble when e % 8 >= 4 ("K order"); the high code bits follow per 32 values in natural order.
#include <cstdint>
#include <cstring>

namespace tqllm { namespace kpack {

// Q4_K 144 bytes -> 128 code bytes (K order) + the raw 16-byte header (d, dmin, scales)
inline void q4k(const uint8_t * blk, uint8_t * codes, uint8_t * hdr) {
    std::memcpy(hdr, blk, 16);
    std::memset(codes, 0, 128);
    for (int e = 0; e < 256; ++e) {  // element e: byte 16 + (e / 64) * 32 + e % 32, high nibble for the second 32
        const uint8_t q = (blk[16 + (e / 64) * 32 + e % 32] >> ((e / 32) % 2 * 4)) & 0xF;
        const int grp = e / 16, ei = e % 16, u = ei / 4, j = ei % 4;
        codes[grp * 8 + (u / 2) * 4 + j] |= q << ((u % 2) * 4);
    }
}

// Q5_K 176 bytes -> per 32 values 16 nibble bytes (K order) + one word of high bits (160 bytes) + the 16-byte header
inline void q5k(const uint8_t * blk, uint8_t * codes, uint8_t * hdr) {
    std::memcpy(hdr, blk, 16);
    std::memset(codes, 0, 160);
    const uint8_t * qh = blk + 16, * qs = blk + 48;
    for (int e = 0; e < 256; ++e) {
        const uint8_t q = (qs[(e / 64) * 32 + e % 32] >> ((e / 32) % 2 * 4)) & 0xF;
        const uint32_t hbit = (qh[e % 32] >> (e / 32)) & 1;
        uint8_t * out = codes + (e / 32) * 20;
        const int h = (e % 32) / 16, ei = e % 16, u = ei / 4, j = ei % 4;
        out[h * 8 + (u / 2) * 4 + j] |= q << ((u % 2) * 4);
        out[16 + (16 * h + ei) / 8] |= uint8_t(hbit << ((16 * h + ei) % 8));
    }
}

// Q6_K 210 bytes -> per 32 values 16 nibble bytes (K order) + 2 words of 2-bit highs (192 bytes) + a 20-byte record
// (16 int8 scales, FP16 d, 2 zero bytes)
inline void q6k(const uint8_t * blk, uint8_t * codes, uint8_t * rec) {
    std::memset(codes, 0, 192);
    std::memset(rec, 0, 20);
    std::memcpy(rec, blk + 192, 18);
    uint8_t v[256];
    const uint8_t * ql = blk, * qh = blk + 128;
    for (int h = 0; h < 2; ++h, ql += 64, qh += 32)
        for (int l = 0; l < 32; ++l) {
            v[128 * h + l] = uint8_t((ql[l] & 0xF) | ((qh[l] & 3) << 4));
            v[128 * h + l + 32] = uint8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4));
            v[128 * h + l + 64] = uint8_t((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
            v[128 * h + l + 96] = uint8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
        }
    for (int e = 0; e < 256; ++e) {
        uint8_t * out = codes + (e / 32) * 24;
        const int h = (e % 32) / 16, ei = e % 16, u = ei / 4, j = ei % 4;
        out[h * 8 + (u / 2) * 4 + j] |= uint8_t((v[e] & 0xF) << ((u % 2) * 4));
        out[16 + 4 * h + (2 * ei) / 8] |= uint8_t(((v[e] >> 4) & 3) << ((2 * ei) % 8));
    }
}

}}  // namespace tqllm::kpack
