#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm::fitq {

struct DeviceCode { int state, coarse, fine, mul_coarse, mul_fine; };

__host__ __device__ constexpr DeviceCode device_code(int code) {
    constexpr DeviceCode codes[] = {
        {32, 8, 0, 0, 0}, {32, 10, 0, 0, 0}, {32, 12, 0, 0, 0},
        {24, 6, 2, 1, 4}, {32, 8, 2, 1, 4}, {32, 8, 3, 4, 7}, {32, 8, 4, 4, 3},
    };
    return codes[code];
}

template<int Code> inline constexpr int tile_words = 2 * (device_code(Code).coarse + 4 * device_code(Code).fine);

template<int State, int Ring = 0>
__device__ __forceinline__ uint32_t window(const uint32_t * words, int bits, int end) {
    if constexpr (Ring == 256) {
        // Full matrix tiles have a whole number of coarse words.
        const uint32_t ubits = uint32_t(bits);
        const uint32_t wc = ubits >> 5;
        uint32_t first = uint32_t(end) + (ubits - uint32_t(State));
        if (first >= ubits) first -= ubits;
        const uint32_t word = first >> 5;
        const uint32_t shift = first & 31u;
        uint32_t word1 = word + 1u;
        if (word1 == wc) word1 = 0u;
        const uint32_t w0 = __ldg(words + word);
        const uint32_t w1 = shift ? __ldg(words + word1) : 0u;
        return __funnelshift_l(w1, w0, shift) >> (32 - State);
    } else {
        // Short rings can wrap inside a word, before its zero padding.
        const int first = (end + bits - State) % bits;
        uint32_t v = 0;
        int pos = first;
        for (int left = State; left > 0;) {
            const int count = min(left, min(bits - pos, 32 - pos % 32));
            const uint32_t chunk = (words[pos / 32] << (pos % 32)) >> (32 - count);
            v = count == 32 ? chunk : (v << count) | chunk;
            left -= count;
            pos += count;
            if (pos == bits) pos = 0;
        }
        return v;
    }
}

template<int Fine>
__device__ __forceinline__ uint32_t fine_lanes(const uint32_t * words, int step) {
    if constexpr (Fine == 3) {
        const uint32_t g = 3u * (uint32_t(step) >> 3), i = uint32_t(step) & 7u;
        if (i < 6u) return (__ldg(words + g + (i >> 1)) >> (3u * (i & 1u))) & 0x07070707u;
        if (i == 6u) return ((__ldg(words + g) >> 6) & 0x03030303u) | ((__ldg(words + g + 1u) >> 4) & 0x04040404u);
        return ((__ldg(words + g + 1u) >> 7) & 0x01010101u) | ((__ldg(words + g + 2u) >> 5) & 0x06060606u);
    } else {
        constexpr uint32_t per_word = 8u / uint32_t(Fine);
        const uint32_t mask = ((1u << Fine) - 1u) * 0x01010101u;
        return (__ldg(words + uint32_t(step) / per_word) >> (uint32_t(Fine) * (uint32_t(step) % per_word))) & mask;
    }
}

// Four decoded weights in byte lanes, as specified by FORMAT.md 6.2/6.3.
template<int Code, int Ring = 0>
__device__ __forceinline__ uint32_t decode4(const uint32_t * words, int step, int count = Ring) {
    constexpr auto c = device_code(Code);
    const int bits = count / 4 * c.coarse;
    const uint32_t state = window<c.state, Ring>(words, bits, (step + 1) * c.coarse);
    const uint32_t phase = uint32_t(step) & 3u;
    if constexpr (!c.fine) {
        constexpr uint32_t mix[] = {0x229c08b7u, 0x1721c301u, 0x1cbe79b1u, 0xef93fdedu};
        const uint32_t x = state * mix[phase];
        return x + (x & 0x87878787u) * 17u;
    } else {
        constexpr uint32_t lo[] = {0xa4b0a0d3u, 0x56a38bfbu, 0x67bc822du, 0xed744423u};
        constexpr uint32_t hi[] = {0xca260199u, 0xe0a3bae7u, 0x30541ca5u, 0x6764aa37u};
        constexpr uint32_t mask = 0x0f0f0f0fu;
        const uint32_t x = state * lo[phase];
        uint32_t coarse = (x & mask) + ((x >> 4) & mask);
        if constexpr (c.state == 32) coarse += (state * hi[phase]) & mask;
        return uint32_t(c.mul_coarse) * coarse + uint32_t(c.mul_fine) * fine_lanes<c.fine>(words + (bits + 31) / 32, step);
    }
}

// Warp-cooperative 16x16 tile decoder (all 32 lanes active).
// Lane l decodes step l (rows 0..7) and step l+32 (rows 8..15), matching mma_s8's A layout:
// g = lane / 4 (row within 8), t = lane % 4 (4 consecutive cols).
// All window indices, shifts, phase multipliers and fine offsets are loop-invariant per lane.
template<int Code>
struct WarpTileDecoder {
    static constexpr DeviceCode c = device_code(Code);
    static constexpr uint32_t bits = 64u * uint32_t(c.coarse);
    static constexpr uint32_t wc = bits / 32u;
    static constexpr uint32_t wf = uint32_t(tile_words<Code>) - wc;
    static constexpr bool single_load = (c.fine == 0) || (wc + wf <= 32u);

    uint32_t w0_lo, w1_lo, sh_lo;
    uint32_t w0_hi, w1_hi, sh_hi;
    uint32_t k0, k1;
    uint32_t f_idx0_a, f_idx0_b, f_idx1_a, f_idx1_b;
    uint32_t f_sh_a, f_sh_b, f_msk_a, f_msk_b;

    __device__ __forceinline__ explicit WarpTileDecoder(uint32_t lane) {
        auto init_win = [](uint32_t step, uint32_t & w0, uint32_t & w1, uint32_t & sh) {
            uint32_t first = (step + 1u) * uint32_t(c.coarse) + (bits - uint32_t(c.state));
            if (first >= bits) first -= bits;
            w0 = first >> 5;
            w1 = w0 + 1u;
            if (w1 == wc) w1 = 0u;
            sh = first & 31u;
        };
        init_win(lane, w0_lo, w1_lo, sh_lo);
        init_win(lane + 32u, w0_hi, w1_hi, sh_hi);

        const uint32_t phase = lane & 3u;
        if constexpr (!c.fine) {
            constexpr uint32_t mix[4] = {0x229c08b7u, 0x1721c301u, 0x1cbe79b1u, 0xef93fdedu};
            k0 = mix[phase];
            k1 = 0u;
        } else {
            constexpr uint32_t lo[4] = {0xa4b0a0d3u, 0x56a38bfbu, 0x67bc822du, 0xed744423u};
            constexpr uint32_t hi[4] = {0xca260199u, 0xe0a3bae7u, 0x30541ca5u, 0x6764aa37u};
            k0 = lo[phase];
            k1 = hi[phase];
            if constexpr (c.fine == 2) {
                constexpr uint32_t fbase = single_load ? wc : 0u;
                f_idx0_a = fbase + (lane >> 2);
                f_idx1_a = fbase + ((lane + 32u) >> 2);
                f_sh_a = 2u * phase;
            } else if constexpr (c.fine == 4) {
                f_idx0_a = lane >> 1;
                f_idx1_a = (lane >> 1) + 16u;
                f_sh_a = 4u * (lane & 1u);
            } else if constexpr (c.fine == 3) {
                const uint32_t g0 = 3u * (lane >> 3);
                const uint32_t g1 = g0 + 12u;
                const uint32_t i = lane & 7u;
                const uint32_t oa = i < 6u ? (i >> 1) : (i == 6u ? 0u : 1u);
                const uint32_t ob = i == 6u ? 1u : 2u;
                f_idx0_a = g0 + oa; f_idx0_b = g0 + ob;
                f_idx1_a = g1 + oa; f_idx1_b = g1 + ob;
                f_sh_a = i < 6u ? 3u * (i & 1u) : (i == 6u ? 6u : 7u);
                f_sh_b = i == 6u ? 4u : 5u;
                f_msk_a = i < 6u ? 0x07070707u : (i == 6u ? 0x03030303u : 0x01010101u);
                f_msk_b = i < 6u ? 0u : (i == 6u ? 0x04040404u : 0x06060606u);
            }
        }
    }

    // Decodes 8 weights per lane (4 for row g, 4 for row g+8) from one 16x16 tile.
    // XorSign=true yields signed int8 weights (q ^ 0x80) ready for mma_s8 / cublasLt I8.
    template<bool XorSign = true>
    __device__ __forceinline__ void decode_tile(const uint32_t * __restrict__ tile, uint32_t lane,
                                                uint32_t & q_lo, uint32_t & q_hi) const {
        uint32_t cw, fw;
        if constexpr (c.fine == 0) {
            cw = lane < wc ? __ldg(tile + lane) : 0u;
            fw = 0u;
        } else if constexpr (single_load) {
            constexpr uint32_t tw = wc + wf;
            const uint32_t w = (tw == 32u || lane < tw) ? __ldg(tile + lane) : 0u;
            cw = w;
            fw = w;
        } else {
            cw = lane < wc ? __ldg(tile + lane) : 0u;
            fw = (wf == 32u || lane < wf) ? __ldg(tile + wc + lane) : 0u;
        }

        const uint32_t s_lo = __funnelshift_l(__shfl_sync(0xffffffffu, cw, w1_lo),
                                              __shfl_sync(0xffffffffu, cw, w0_lo), sh_lo) >> (32 - c.state);
        const uint32_t s_hi = __funnelshift_l(__shfl_sync(0xffffffffu, cw, w1_hi),
                                              __shfl_sync(0xffffffffu, cw, w0_hi), sh_hi) >> (32 - c.state);

        if constexpr (!c.fine) {
            const uint32_t x0 = s_lo * k0, x1 = s_hi * k0;
            q_lo = x0 + (x0 & 0x87878787u) * 17u;
            q_hi = x1 + (x1 & 0x87878787u) * 17u;
        } else {
            constexpr uint32_t mask = 0x0f0f0f0fu;
            const uint32_t x0 = s_lo * k0, x1 = s_hi * k0;
            uint32_t c0 = (x0 & mask) + ((x0 >> 4) & mask);
            uint32_t c1 = (x1 & mask) + ((x1 >> 4) & mask);
            if constexpr (c.state == 32) {
                c0 += (s_lo * k1) & mask;
                c1 += (s_hi * k1) & mask;
            }
            uint32_t fl0, fl1;
            if constexpr (c.fine == 2) {
                fl0 = (__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & 0x03030303u;
                fl1 = (__shfl_sync(0xffffffffu, fw, f_idx1_a) >> f_sh_a) & 0x03030303u;
            } else if constexpr (c.fine == 4) {
                fl0 = (__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & 0x0f0f0f0fu;
                fl1 = (__shfl_sync(0xffffffffu, fw, f_idx1_a) >> f_sh_a) & 0x0f0f0f0fu;
            } else {
                fl0 = ((__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & f_msk_a) |
                      ((__shfl_sync(0xffffffffu, fw, f_idx0_b) >> f_sh_b) & f_msk_b);
                fl1 = ((__shfl_sync(0xffffffffu, fw, f_idx1_a) >> f_sh_a) & f_msk_a) |
                      ((__shfl_sync(0xffffffffu, fw, f_idx1_b) >> f_sh_b) & f_msk_b);
            }
            q_lo = uint32_t(c.mul_coarse) * c0 + uint32_t(c.mul_fine) * fl0;
            q_hi = uint32_t(c.mul_coarse) * c1 + uint32_t(c.mul_fine) * fl1;
        }
        if constexpr (XorSign) {
            q_lo ^= 0x80808080u;
            q_hi ^= 0x80808080u;
        }
    }
};

} // namespace tqllm::fitq
