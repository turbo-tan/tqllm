#pragma once
// EXL3 mul1 trellis to plain values for any width (K 1.0 to 8.0 in half steps): the lm_head K8 and row tables that no
// kernel reads as stored, and the reference decoder tools/kfc_check compares the kernels with. Written from the format:
// weight t of a 256-weight tile reads the 16 bits that end at bit floor((t + 1) * KH / 2) of the tile's bit ring
// (KH = 2K; 32-bit words, most significant bit first), value = bytesum(window * 0x83DCD12D) / 147.7 + offset.
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tqllm::x3dec {

inline float half(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) { const float v = float(m) * 5.9604644775390625e-8f; return s ? -v : v; }
    const uint32_t u = s | (e == 31 ? 0x7f800000u : (e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
// the codebook in FP32 from the kernels' FP16 constants (1024 + sum is what they feed the fused multiply-add)
inline float code(uint32_t window) {
    static const float inv = half(0x1eee), bias = 1024.f * inv + half(0xc931);
    const uint32_t p = window * 0x83DCD12Du;
    return float((p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24)) * inv + bias;
}
inline void hadamard128(float * v) {
    for (int step = 1; step < 128; step *= 2)
        for (int b = 0; b < 128; b += 2 * step)
            for (int j = b; j < b + step; ++j) { const float x = v[j], y = v[j + step]; v[j] = x + y; v[j + step] = x - y; }
    for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
}

// Output rows [128 * b, 128 * b + 128) of a matrix: trellis [cols / 16][rows / 16][words], suh [cols], svh [rows]; `out`
// gets [128][cols] FP32.
inline void rows128(const uint16_t * trellis, const uint16_t * suh, const uint16_t * svh, int rows, int cols, int words,
                    int b, float * out) {
    const int kh = words / 8, nt = rows / 16;
    for (int kt = 0; kt < cols / 16; ++kt)
        for (int n = 0; n < 8; ++n) {
            const uint16_t * w = trellis + (size_t(kt) * nt + size_t(b) * 8 + n) * words;
            auto word = [&](int i) { return uint32_t(w[2 * i]) | uint32_t(w[2 * i + 1]) << 16; };
            for (int t = 0; t < 256; ++t) {
                const int end = (t + 1) * kh / 2, last = (end - 1) / 32, keep = (last + 1) * 32 - end;
                const uint64_t two = uint64_t(word((last + words / 2 - 1) % (words / 2))) << 32 | word(last);
                const int lane = t / 8, q = t % 8;  // a lane: two rows (c, c + 8) of four values, columns in pairs
                const int r = lane / 4 + (q >= 4 ? 8 : 0), c = (lane % 4) * 2 + (q & 1) + (q & 2 ? 8 : 0);
                out[size_t(n * 16 + r) * cols + size_t(kt) * 16 + c] = code(uint32_t(two >> keep) & 0xffff);
            }
        }
    for (int r = 0; r < 128; ++r) for (int c = 0; c < cols; c += 128) hadamard128(out + size_t(r) * cols + c);
    float col[128];
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < 128; ++r) col[r] = out[size_t(r) * cols + c];
        hadamard128(col);
        const float su = half(suh[c]);
        for (int r = 0; r < 128; ++r) out[size_t(r) * cols + c] = col[r] * su * half(svh[size_t(b) * 128 + r]);
    }
}

// N values of a K-bit row (K in 1..8, N >= 16 multiple of 8): an FP16 scale, then N * K / 8 bytes holding N K-bit symbols
// in a little-endian bitstream ring shifted left by K bits per step into a 16-bit trellis state.
template <int N> inline void row_k(const uint16_t * row, int k, float * out) {
    static_assert(N >= 16 && (N % 8) == 0, "row_k requires N >= 16 and multiple of 8");
    if (k < 1 || k > 8) throw std::invalid_argument("x3dec: k must be in [1, 8]");
    const float scale = half(row[0]);
    const int nbytes = N * k / 8;
    const uint32_t mask = (1u << k) - 1u;
    const auto * b = reinterpret_cast<const uint8_t *>(row + 1);
    auto sym = [&](int idx) -> uint32_t {
        const int bit = idx * k, b0 = bit >> 3, sh = bit & 7;
        const uint32_t pair = uint32_t(b[b0]) | (uint32_t(b[(b0 + 1) % nbytes]) << 8);
        return (pair >> sh) & mask;
    };
    uint32_t state = 0;
    const int warm = (16 + k - 1) / k;
    for (int idx = N - warm; idx < N; ++idx) state = ((state << k) | sym(idx)) & 0xffffu;
    for (int t = 0; t < N; ++t) {
        state = ((state << k) | sym(t)) & 0xffffu;
        out[t] = scale * code(state);
    }
}
// N values of an 8-bit row: a FP16 scale, then N bytes; value t reads bytes t - 1 (high) and t (low) of the ring.
template <int N> inline void row8(const uint16_t * row, float * out) {
    const float scale = half(row[0]);
    uint8_t b[N]; std::memcpy(b, row + 1, N);
    for (int t = 0; t < N; ++t) out[t] = scale * code(uint32_t(b[(t + N - 1) % N]) << 8 | b[t]);
}
// One row of an ng8 table: 128 values plus the bias of its head.
inline void ng8_row(const uint16_t * row, const uint16_t * head_bias, float * out) {
    row8<128>(row, out);
    for (int t = 0; t < 128; ++t) out[t] += half(head_bias[t]);
}
// One group of a rotated K-bit table (K in 1..8): 256 values, through the Hadamard-256 (scaled by 1/16), times the group's signs.
inline void rotated_row(const uint16_t * row, const uint16_t * signs, float * out, int k = 8) {
    if (k == 8) row8<256>(row, out);
    else row_k<256>(row, k, out);
    for (int step = 1; step < 256; step *= 2)
        for (int b = 0; b < 256; b += 2 * step)
            for (int j = b; j < b + step; ++j) { const float x = out[j], y = out[j + step]; out[j] = x + y; out[j + step] = x - y; }
    for (int t = 0; t < 256; ++t) out[t] *= half(signs[t]) / 16.f;
}

}  // namespace tqllm::x3dec
