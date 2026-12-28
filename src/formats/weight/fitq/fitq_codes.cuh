#pragma once

#include "fitq_mat.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm::fitq {

struct DeviceCode {
    int state, coarse, fine, mul_coarse, mul_fine, vec_len, tile_words;
    FitqCodeFamily family;
};

__host__ __device__ constexpr DeviceCode device_code(int code) {
    const auto p = fitq_code_params(code);
    return {p.state_bits, p.step_bits - int(p.vec_len) * int(p.fine_bits), p.fine_bits,
            p.coarse_scale, p.fine_scale, p.vec_len, p.tile_words, p.family};
}

__device__ __forceinline__ void fitq_init_fine_lane(
    uint32_t fine, uint32_t fbase, uint32_t lane,
    uint32_t & ia, uint32_t & ib, uint32_t & sha, uint32_t & shb, uint32_t & f3_kind) {
    ia = 0u; ib = 0u; sha = 0u; shb = 0u; f3_kind = 0u;
    if (fine == 0u) return;
    if (fine == 3u) {
        const uint32_t g0 = fbase + 3u * (lane >> 3);
        const uint32_t i = lane & 7u;
        ia = g0 + (i < 6u ? (i >> 1) : (i == 6u ? 0u : 1u));
        ib = g0 + (i == 6u ? 1u : 2u);
        sha = i < 6u ? (3u * (i & 1u)) : (i == 6u ? 6u : 7u);
        shb = i == 6u ? 4u : 5u;
        f3_kind = i < 6u ? 0u : (i == 6u ? 1u : 2u);
    } else {
        const uint32_t bit = lane * fine;
        ia = fbase + (bit >> 3);
        sha = bit & 7u;
    }
}

__host__ __device__ constexpr int fitq_tile_words(int code) {
    return device_code(code).tile_words;
}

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

// Four decoded weights in byte lanes, as specified by FORMAT.md 6.2/6.3 and FORMAT 2.0.
// `quad_idx` indexes 4-element quads within the ring (`4 * (row % 16) + (col % 16) / 4` for 16x16 tiles).
template<int Code, int Ring = 0>
__device__ __forceinline__ uint32_t decode4(const uint32_t * words, int quad_idx, int count = Ring) {
    constexpr auto dc = device_code(Code);
    constexpr int state_bits = dc.state;
    constexpr int coarse_bits = dc.coarse;
    constexpr int fine_bits = dc.fine;
    constexpr int mul_coarse = dc.mul_coarse;
    constexpr int mul_fine = dc.mul_fine;
    constexpr int vec_len = dc.vec_len;
    constexpr int nq = vec_len / 4;
    constexpr FitqCodeFamily fam = dc.family;
    const int step = quad_idx / nq;
    const uint32_t qi = uint32_t(quad_idx % nq);
    const int bits = (count / vec_len) * coarse_bits;
    const uint32_t state = window<state_bits, Ring>(words, bits, (step + 1) * coarse_bits);
    const uint32_t phase = uint32_t(step) & 3u;
    if constexpr (fam == FitqCodeFamily::SyAv) {
        const uint32_t x = state * fitq_mix(phase);
        return x + (x & 0x87878787u) * 17u;
    } else if constexpr (fam == FitqCodeFamily::V16Lin) {
        const uint32_t a = state * fitq_split_lo(phase);
        return (a >> (2u * qi)) & 0x03030303u;
    } else if constexpr (fam == FitqCodeFamily::V16Tern) {
        const uint32_t a = state * fitq_split_lo(phase);
        const uint32_t s = a - ((a >> 1) & 0x55555555u);
        return (s >> (2u * qi)) & 0x03030303u;
    } else if constexpr (fam == FitqCodeFamily::U4V8) {
        const uint32_t a = state * fitq_split_lo(phase);
        return (a >> (4u * qi)) & 0x0f0f0f0fu;
    } else {
        constexpr uint32_t mask = 0x0f0f0f0fu;
        const uint32_t x = state * ((fam == FitqCodeFamily::Q2 && nq > 1 && qi != 0u)
                                        ? fitq_split_hi(phase)
                                        : fitq_split_lo(phase));
        uint32_t coarse = (x & mask) + ((x >> 4) & mask);
        if constexpr (fam >= FitqCodeFamily::Q3) {
            const uint32_t y = state * fitq_split_hi(phase);
            if constexpr (fam == FitqCodeFamily::Q4) coarse += (y & mask) + ((y >> 4) & mask);
            else coarse += y & mask;
        }
        if constexpr (fine_bits == 0) {
            return coarse;
        } else {
            return uint32_t(mul_coarse) * coarse + uint32_t(mul_fine) * fine_lanes<fine_bits>(words + (bits + 31) / 32, step);
        }
    }
}

// Warp-cooperative 16x16 tile decoder (all 32 lanes active).
// Lane l decodes quad l (rows 0..7) and quad l+32 (rows 8..15), matching mma_s8's A layout:
// g = lane / 4 (row within 8), t = lane % 4 (4 consecutive cols).
// All window indices, shifts, phase multipliers and fine offsets are loop-invariant per lane.
template<int Code>
struct WarpTileDecoder {
    static constexpr auto dc = device_code(Code);
    static constexpr int state = dc.state;
    static constexpr int coarse = dc.coarse;
    static constexpr int fine = dc.fine;
    static constexpr int mul_coarse = dc.mul_coarse;
    static constexpr int mul_fine = dc.mul_fine;
    static constexpr int vec_len = dc.vec_len;
    static constexpr int nq = vec_len / 4;
    static constexpr FitqCodeFamily family = dc.family;
    static constexpr uint32_t half_steps = 32u / uint32_t(nq);
    static constexpr uint32_t bits = (256u / uint32_t(vec_len)) * uint32_t(coarse);
    static constexpr uint32_t wc = bits / 32u;
    static constexpr uint32_t wf = uint32_t(fitq_tile_words(Code)) - wc;
    static constexpr bool single_load = (fine == 0) || (wc + wf <= 32u);
    static_assert((bits & 31u) == 0u, "WarpTileDecoder assumes 32-bit aligned ring");
    static_assert(((half_steps * uint32_t(coarse)) & 31u) == 0u, "WarpTileDecoder assumes aligned half-tile shift");

    // Step lo and hi differ by half_steps * coarse == 0 (mod 32), so both share one bit shift `sh`.
    uint32_t w0_lo, w1_lo, sh;
    uint32_t w0_hi, w1_hi;
    uint32_t k0, k1;
    uint32_t f_idx0_a, f_idx0_b;
    uint32_t f_sh_a, f_sh_b, f_msk_a;

    static __device__ __forceinline__ void init_win(uint32_t step, uint32_t & w0, uint32_t & w1, uint32_t & bit_sh) {
        uint32_t first = (step + 1u) * uint32_t(coarse) + (bits - uint32_t(state));
        if (first >= bits) first -= bits;
        w0 = first >> 5;
        w1 = w0 + 1u;
        if (w1 == wc) w1 = 0u;
        bit_sh = first & 31u;
    }

    __device__ __forceinline__ explicit WarpTileDecoder(uint32_t lane) {
        const uint32_t step_lo = lane / uint32_t(nq);
        const uint32_t qi = lane % uint32_t(nq);
        uint32_t sh_hi_unused = 0u;
        init_win(step_lo, w0_lo, w1_lo, sh);
        init_win(step_lo + half_steps, w0_hi, w1_hi, sh_hi_unused);

        const uint32_t phase = step_lo & 3u;
        if constexpr (family == FitqCodeFamily::SyAv) {
            k0 = fitq_mix(phase);
            k1 = 0u;
        } else if constexpr (family == FitqCodeFamily::V16Lin || family == FitqCodeFamily::V16Tern) {
            k0 = fitq_split_lo(phase);
            k1 = 2u * qi;
        } else if constexpr (family == FitqCodeFamily::U4V8) {
            k0 = fitq_split_lo(phase);
            k1 = 4u * qi;
        } else if constexpr (family == FitqCodeFamily::Q2) {
            k0 = (nq > 1 && qi != 0u) ? fitq_split_hi(phase) : fitq_split_lo(phase);
            k1 = 0u;
        } else {
            k0 = fitq_split_lo(phase);
            k1 = fitq_split_hi(phase);
        }

        if constexpr (fine > 0) {
            constexpr uint32_t fbase = single_load ? wc : 0u;
            uint32_t f3_kind = 0u;
            fitq_init_fine_lane(uint32_t(fine), fbase, lane, f_idx0_a, f_idx0_b, f_sh_a, f_sh_b, f3_kind);
            if constexpr (fine == 3) {
                f_msk_a = f3_kind == 0u ? 0x07070707u : (f3_kind == 1u ? 0x03030303u : 0x01010101u);
            }
        }
    }

    __device__ __forceinline__ void load_raw(const uint32_t * __restrict__ tile, uint32_t lane,
                                             uint32_t & cw, uint32_t & fw) const {
        if constexpr (fine == 0) {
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
    }

    template<bool XorSign = true, uint8_t BiasByte = 0u>
    __device__ __forceinline__ void decode_loaded(uint32_t cw, uint32_t fw,
                                                  uint32_t & q_lo, uint32_t & q_hi) const {
        const uint32_t s_lo = __funnelshift_l(__shfl_sync(0xffffffffu, cw, w1_lo),
                                              __shfl_sync(0xffffffffu, cw, w0_lo), sh) >> (32 - state);
        const uint32_t s_hi = __funnelshift_l(__shfl_sync(0xffffffffu, cw, w1_hi),
                                              __shfl_sync(0xffffffffu, cw, w0_hi), sh) >> (32 - state);

        if constexpr (family == FitqCodeFamily::SyAv) {
            const uint32_t x0 = s_lo * k0, x1 = s_hi * k0;
            q_lo = x0 + (x0 & 0x87878787u) * 17u;
            q_hi = x1 + (x1 & 0x87878787u) * 17u;
        } else if constexpr (family == FitqCodeFamily::V16Lin) {
            q_lo = ((s_lo * k0) >> k1) & 0x03030303u;
            q_hi = ((s_hi * k0) >> k1) & 0x03030303u;
        } else if constexpr (family == FitqCodeFamily::V16Tern) {
            const uint32_t a0 = s_lo * k0, a1 = s_hi * k0;
            q_lo = ((a0 - ((a0 >> 1) & 0x55555555u)) >> k1) & 0x03030303u;
            q_hi = ((a1 - ((a1 >> 1) & 0x55555555u)) >> k1) & 0x03030303u;
        } else if constexpr (family == FitqCodeFamily::U4V8) {
            q_lo = ((s_lo * k0) >> k1) & 0x0f0f0f0fu;
            q_hi = ((s_hi * k0) >> k1) & 0x0f0f0f0fu;
        } else {
            constexpr uint32_t mask = 0x0f0f0f0fu;
            const uint32_t x0 = s_lo * k0, x1 = s_hi * k0;
            uint32_t c0 = (x0 & mask) + ((x0 >> 4) & mask);
            uint32_t c1 = (x1 & mask) + ((x1 >> 4) & mask);
            if constexpr (family >= FitqCodeFamily::Q3) {
                const uint32_t y0 = s_lo * k1, y1 = s_hi * k1;
                if constexpr (family == FitqCodeFamily::Q4) {
                    c0 += (y0 & mask) + ((y0 >> 4) & mask);
                    c1 += (y1 & mask) + ((y1 >> 4) & mask);
                } else {
                    c0 += y0 & mask;
                    c1 += y1 & mask;
                }
            }
            if constexpr (fine == 0) {
                q_lo = c0;
                q_hi = c1;
            } else {
                uint32_t fl0, fl1;
                constexpr uint32_t fhi = 4u * uint32_t(fine);
                if constexpr (fine == 3) {
                    const uint32_t msk_b = 0x07070707u ^ f_msk_a;
                    fl0 = ((__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & f_msk_a) |
                          ((__shfl_sync(0xffffffffu, fw, f_idx0_b) >> f_sh_b) & msk_b);
                    fl1 = ((__shfl_sync(0xffffffffu, fw, f_idx0_a + fhi) >> f_sh_a) & f_msk_a) |
                          ((__shfl_sync(0xffffffffu, fw, f_idx0_b + fhi) >> f_sh_b) & msk_b);
                } else {
                    constexpr uint32_t fmsk = ((1u << fine) - 1u) * 0x01010101u;
                    fl0 = (__shfl_sync(0xffffffffu, fw, f_idx0_a) >> f_sh_a) & fmsk;
                    fl1 = (__shfl_sync(0xffffffffu, fw, f_idx0_a + fhi) >> f_sh_a) & fmsk;
                }
                q_lo = uint32_t(mul_coarse) * c0 + uint32_t(mul_fine) * fl0;
                q_hi = uint32_t(mul_coarse) * c1 + uint32_t(mul_fine) * fl1;
            }
        }
        if constexpr (BiasByte != 0u) {
            constexpr uint32_t kBias4 = uint32_t(BiasByte) * 0x01010101u;
            q_lo += kBias4;
            q_hi += kBias4;
        }
        if constexpr (XorSign) {
            q_lo ^= 0x80808080u;
            q_hi ^= 0x80808080u;
        }
    }

    // Decodes 8 weights per lane (4 for row g, 4 for row g+8) from one 16x16 tile.
    // XorSign=true yields signed int8 weights (q ^ 0x80) ready for mma_s8 / cublasLt I8.
    template<bool XorSign = true>
    __device__ __forceinline__ void decode_tile(const uint32_t * __restrict__ tile, uint32_t lane,
                                                uint32_t & q_lo, uint32_t & q_hi) const {
        uint32_t cw, fw;
        load_raw(tile, lane, cw, fw);
        decode_loaded<XorSign>(cw, fw, q_lo, q_hi);
    }

    // Decodes two 16x16 tiles while issuing both tiles' __ldg loads before the first __shfl_sync,
    // doubling HBM memory-level parallelism on bandwidth-bound decode warps (bit-exact vs decode_tile).
    template<bool XorSign = true, uint8_t BiasByte = 0u>
    __device__ __forceinline__ void decode_tile_pair(const uint32_t * __restrict__ tile0,
                                                     const uint32_t * __restrict__ tile1, uint32_t lane,
                                                     uint32_t & q0_lo, uint32_t & q0_hi,
                                                     uint32_t & q1_lo, uint32_t & q1_hi) const {
        uint32_t cw0, fw0, cw1, fw1;
        load_raw(tile0, lane, cw0, fw0);
        load_raw(tile1, lane, cw1, fw1);
        decode_loaded<XorSign, BiasByte>(cw0, fw0, q0_lo, q0_hi);
        decode_loaded<XorSign, BiasByte>(cw1, fw1, q1_lo, q1_hi);
    }
};

// Runtime-dispatched 16x16 tile decoder for mixed-code FITQ 2.0 expert banks (all 15 packed codes fq0p5..fq6).
// Packs all loop-invariant lane metadata into 3 registers (12 B) so unified decode, dedup, and wide128 expert
// kernels achieve zero stack spills across all 15 codes; every branch on code/family/fine is warp-uniform.
struct V2RuntimeTileDecoder {
    uint32_t win_packed;   // [0..4] w0_lo | [5..9] w1_lo | [10..14] w0_hi | [15..19] w1_hi | [20..24] sh
                           // [25..26] phase | [27] use_hi_k0
    uint32_t fine_packed;  // [0..4] f_idx0_a | [5..9] f_idx0_b | [10..12] f_sh_a | [13..15] f_sh_b
                           // [16..20] f_hi_off | [21..22] f3_kind (0:i<6, 1:i==6, 2:i==7) | [23..30] gpu_bias
    uint32_t meta;         // [0..4] wc | [5..10] wf | [11..13] family | [14..16] fine | [17] state24
                           // [18] gpu_xor_sign | [19..21] q_sh | [22..24] mul_c | [25..28] mul_f | [29] single_load

    __device__ __forceinline__ V2RuntimeTileDecoder(uint8_t code, uint32_t lane) {
        const auto p = fitq_code_params(code);
        const uint32_t V = uint32_t(p.vec_len);
        const uint32_t coarse = uint32_t(p.step_bits) - V * uint32_t(p.fine_bits);
        const uint32_t fine = uint32_t(p.fine_bits);
        const uint32_t nq_sh = (V == 16u) ? 2u : (V == 8u ? 1u : 0u);
        const uint32_t nq = 1u << nq_sh;
        const uint32_t step_lo = lane >> nq_sh;
        const uint32_t qi = lane & (nq - 1u);
        const uint32_t step_hi = step_lo + (32u >> nq_sh);
        const uint32_t bits = (256u / V) * coarse;
        const uint32_t wc = bits >> 5;
        const uint32_t wf = uint32_t(p.tile_words) - wc;
        const uint32_t state = uint32_t(p.state_bits);
        const bool single = (fine == 0u) || (wc + wf <= 32u);

        uint32_t first_lo = (step_lo + 1u) * coarse + (bits - state);
        if (first_lo >= bits) first_lo -= bits;
        const uint32_t w0_lo = first_lo >> 5;
        const uint32_t w1_lo = (w0_lo + 1u == wc) ? 0u : (w0_lo + 1u);
        const uint32_t sh = first_lo & 31u;

        uint32_t first_hi = (step_hi + 1u) * coarse + (bits - state);
        if (first_hi >= bits) first_hi -= bits;
        const uint32_t w0_hi = first_hi >> 5;
        const uint32_t w1_hi = (w0_hi + 1u == wc) ? 0u : (w0_hi + 1u);

        const uint32_t phase = step_lo & 3u;
        const uint32_t use_hi_k0 = (p.family == FitqCodeFamily::Q2 && qi != 0u) ? 1u : 0u;
        win_packed = w0_lo | (w1_lo << 5) | (w0_hi << 10) | (w1_hi << 15) | (sh << 20) |
                     (phase << 25) | (use_hi_k0 << 27);

        const uint32_t q_sh = (V == 16u) ? (2u * qi) : (V == 8u ? (4u * qi) : 0u);

        uint32_t ia = 0u, ib = 0u, sha = 0u, shb = 0u, f3_kind = 0u;
        fitq_init_fine_lane(fine, single ? wc : 0u, lane, ia, ib, sha, shb, f3_kind);
        const uint32_t fine_hi_off = 4u * fine;
        const uint32_t gpu_bias = uint32_t(fitq_v2_gpu_bias(code));
        fine_packed = ia | (ib << 5) | (sha << 10) | (shb << 13) | (fine_hi_off << 16) | (f3_kind << 21) |
                      (gpu_bias << 23);
        meta = wc | (wf << 5) | (uint32_t(p.family) << 11) | (fine << 14) |
               ((state == 24u ? 1u : 0u) << 17) | ((fitq_v2_gpu_xor_sign(code) ? 1u : 0u) << 18) |
               (q_sh << 19) | (uint32_t(p.coarse_scale) << 22) | (uint32_t(p.fine_scale) << 25) |
               ((single ? 1u : 0u) << 29);
    }

    __device__ __forceinline__ uint32_t tile_words() const {
        return (meta & 31u) + ((meta >> 5) & 63u);
    }
    __device__ __forceinline__ bool single_load() const { return (meta & (1u << 29)) != 0u; }

    __device__ __forceinline__ void load_raw(const uint32_t * __restrict__ tile, uint32_t lane,
                                             uint32_t & cw, uint32_t & fw) const {
        const uint32_t wc = meta & 31u;
        const uint32_t wf = (meta >> 5) & 63u;
        if (single_load()) {
            const uint32_t w = lane < (wc + wf) ? __ldg(tile + lane) : 0u;
            cw = w;
            fw = w;
        } else {
            cw = lane < wc ? __ldg(tile + lane) : 0u;
            fw = lane < wf ? __ldg(tile + wc + lane) : 0u;
        }
    }

    __device__ __forceinline__ uint32_t decode_half(uint32_t cw, uint32_t fw, uint32_t w0, uint32_t w1,
                                                    uint32_t fine_off) const {
        const uint32_t sh = (win_packed >> 20) & 31u;
        const uint32_t phase = (win_packed >> 25) & 3u;
        const uint32_t rsh = (meta & (1u << 17)) ? 8u : 0u;
        const uint32_t s = __funnelshift_l(__shfl_sync(0xffffffffu, cw, w1),
                                           __shfl_sync(0xffffffffu, cw, w0), sh) >> rsh;
        const uint32_t k0 = (win_packed & (1u << 27)) ? fitq_split_hi(phase) : fitq_split_lo(phase);
        const uint32_t a = s * k0;
        const uint32_t fam = (meta >> 11) & 7u;
        uint32_t c;
        if (fam >= uint32_t(FitqCodeFamily::Q2)) {
            constexpr uint32_t mask = 0x0f0f0f0fu;
            c = (a & mask) + ((a >> 4) & mask);
            if (fam >= uint32_t(FitqCodeFamily::Q3)) {
                const uint32_t b = s * fitq_split_hi(phase);
                if (fam == uint32_t(FitqCodeFamily::Q4)) c += (b & mask) + ((b >> 4) & mask);
                else c += b & mask;
            }
        } else {
            uint32_t x = a;
            if (fam == uint32_t(FitqCodeFamily::V16Tern)) x -= (x >> 1) & 0x55555555u;
            const uint32_t msk = (fam == uint32_t(FitqCodeFamily::U4V8)) ? 0x0f0f0f0fu : 0x03030303u;
            c = (x >> ((meta >> 19) & 7u)) & msk;
        }
        const uint32_t fine = (meta >> 14) & 7u;
        if (fine != 0u) {
            const uint32_t ia = (fine_packed & 31u) + fine_off;
            const uint32_t sha = (fine_packed >> 10) & 7u;
            uint32_t mska = ((1u << fine) - 1u) * 0x01010101u;
            if (fine == 3u) {
                const uint32_t f3k = (fine_packed >> 21) & 3u;
                mska = (f3k == 0u) ? 0x07070707u : (f3k == 1u ? 0x03030303u : 0x01010101u);
            }
            uint32_t fl = (__shfl_sync(0xffffffffu, fw, ia) >> sha) & mska;
            if (fine == 3u) {
                const uint32_t ib = ((fine_packed >> 5) & 31u) + fine_off;
                const uint32_t shb = (fine_packed >> 13) & 7u;
                fl |= (__shfl_sync(0xffffffffu, fw, ib) >> shb) & (0x07070707u ^ mska);
            }
            c = ((meta >> 22) & 7u) * c + ((meta >> 25) & 15u) * fl;
        }
        const uint32_t bias_b = (fine_packed >> 23) & 0xffu;
        if (bias_b != 0u) c += bias_b * 0x01010101u;
        if (meta & (1u << 18)) c ^= 0x80808080u;
        return c;
    }

    __device__ __forceinline__ void decode_loaded(uint32_t cw, uint32_t fw,
                                                  uint32_t & q_lo, uint32_t & q_hi) const {
        q_lo = decode_half(cw, fw, win_packed & 31u, (win_packed >> 5) & 31u, 0u);
        q_hi = decode_half(cw, fw, (win_packed >> 10) & 31u, (win_packed >> 15) & 31u, (fine_packed >> 16) & 31u);
    }

    __device__ __forceinline__ void decode_tile_pair(const uint32_t * __restrict__ tile0,
                                                     const uint32_t * __restrict__ tile1, uint32_t lane,
                                                     uint32_t & q0_lo, uint32_t & q0_hi,
                                                     uint32_t & q1_lo, uint32_t & q1_hi) const {
        uint32_t cw0, fw0, cw1, fw1;
        load_raw(tile0, lane, cw0, fw0);
        load_raw(tile1, lane, cw1, fw1);
        decode_loaded(cw0, fw0, q0_lo, q0_hi);
        decode_loaded(cw1, fw1, q1_lo, q1_hi);
    }
};

} // namespace tqllm::fitq
