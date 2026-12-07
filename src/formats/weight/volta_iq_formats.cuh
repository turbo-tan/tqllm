#pragma once
// Device layouts of the IQ family (q4.cpp: u4h-family ids 4 IQ3_S, 5 IQ3_XXS, 10 IQ2_S, 13 IQ4_XS, 14 IQ4_NL) for the
// Volta kernels (volta_gemv.cuh Dec: signed code bytes, a scale per 16, no minimum). Untiled bank layout (expert tiling
// is off below sm_80). Grids: llama.cpp (MIT), used only to read these files (see NOTICE).
#include "volta_gemv.cuh"

namespace tqllm_cuda::volta {
namespace {

__device__ __align__(16) const uint32_t v_iq3s_grid[512] = {
#include "iq3s_grid.inc"
};
__device__ __align__(16) const uint32_t v_iq3xxs_grid[256] = {
#include "iq3xxs_grid.inc"
};
__device__ __align__(16) const uint64_t v_iq2s_grid[1024] = {
#include "iq2s_grid.inc"
};

// 4 magnitude bytes and 4 sign bits -> 4 signed code bytes (+-m)
__device__ __forceinline__ uint32_t signed4(uint32_t g, uint32_t sbits) {
    const uint32_t neg = ((sbits * 0x00204081u) & 0x01010101u) * 0xFFu;  // 0xFF in each negative byte
    return (g ^ neg) + (neg & 0x01010101u);  // two's complement per byte (magnitudes < 128: no carry between bytes)
}
// IQ4_NL codebook (kvalues_iq4nl) as signed bytes: 4 nibbles -> 4 levels
__device__ __forceinline__ uint32_t iq4nl4(uint32_t c) {
    constexpr uint32_t L0 = 0xBFAD9881u, L1 = 0xF6EADDCFu, L2 = 0x26190D01u, L3 = 0x71594535u;  // -127 .. 113
    const uint32_t sel = c & 0x7777u;
    return __byte_perm(__byte_perm(L0, L1, sel), __byte_perm(L2, L3, sel), 0x3210u | ((c >> 1) & 0x4444u));
}
// 16 B of natural nibbles of one 32-weight block (word 2h + u / 2, 16-bit half u % 2 = weights 16h + 4u ..) -> codes
__device__ __forceinline__ void iq4_words(const uint4 q, uint32_t (&cw)[8]) {
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) cw[i] = iq4nl4((w[i / 2] >> (16 * (i & 1))) & 0xFFFFu);
}

// 14 IQ4_NL: 16 B nibbles per 32, FP16 scale per 32 (aux [rows][k / 32])
struct Iq4l {
    static constexpr bool kHasMin = false, kOneScale = true;
    struct Blk { uint4 q; float d; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const int nb = a.k / 32;
        return {__ldg(reinterpret_cast<const uint4 *>(a.w + (int64_t(r) * nb + sb) * 16)),
                __half2float(__ldg(static_cast<const __half *>(a.aux) + int64_t(r) * nb + sb))};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
        iq4_words(b.q, w.cw);
        w.s0 = w.s1 = b.d, w.m = 0.f;
        return w;
    }
};
// 13 IQ4_XS: the same codes; per row and 256 an 8-byte record (FP16 d, scales_h, scales_l[4]): scale d * (ls - 32)
struct Iq4x {
    static constexpr bool kHasMin = false, kOneScale = true;
    struct Blk { uint4 q; uint2 rec; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        return {__ldg(reinterpret_cast<const uint4 *>(a.w + (int64_t(r) * (a.k / 32) + sb) * 16)),
                __ldg(reinterpret_cast<const uint2 *>(static_cast<const uint8_t *>(a.aux) + (int64_t(r) * (a.k / 256) + sb / 8) * 8))};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int sb) {
        Dec w;
        iq4_words(b.q, w.cw);
        const int sub = sb % 8;
        const int ls = int((b.rec.y >> (4 * sub)) & 0xFu) | int((((b.rec.x >> 16) >> (2 * sub)) & 3u) << 4);
        w.s0 = w.s1 = __half2float(__ushort_as_half(uint16_t(b.rec.x & 0xFFFFu))) * float(ls - 32), w.m = 0.f;
        return w;
    }
};
// 5 IQ3_XXS: 12 B per 32 (8 grid-index bytes, the scale / sign word a); per row and 256 a 4-byte record (FP16 d).
// Signs of grid word w: 7-bit index at bits 7 (w / 2), 8th sign = parity; scale d (0.5 + (a >> 28)) / 2
struct Iq3x {
    static constexpr bool kHasMin = false, kOneScale = true;
    struct Blk { uint32_t q[3]; uint32_t d; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const auto * p = reinterpret_cast<const uint32_t *>(a.w + (int64_t(r) * (a.k / 32) + sb) * 12);
        return {{__ldg(p), __ldg(p + 1), __ldg(p + 2)},
                __ldg(reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(a.aux) + (int64_t(r) * (a.k / 256) + sb / 8) * 4))};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t i7 = (b.q[2] >> (7 * (i / 2))) & 127u, sg = i7 | ((__popc(i7) & 1u) << 7);
            w.cw[i] = signed4(__ldg(v_iq3xxs_grid + ((b.q[i / 4] >> (8 * (i % 4))) & 0xFFu)), (sg >> (4 * (i % 2))) & 0xFu);
        }
        w.s0 = w.s1 = __half2float(__ushort_as_half(uint16_t(b.d))) * (0.5f + float(b.q[2] >> 28)) * 0.5f, w.m = 0.f;
        return w;
    }
};
// 4 IQ3_S: 12 B per 32 (8 index low bytes, 32 sign bits); per row and 256 a 16-byte record (FP16 d, qh[8] = index bit 8
// per grid word, scales[4] = 4 bits per 32-block): scale d (1 + 2 sc)
struct Iq3s {
    static constexpr bool kHasMin = false, kOneScale = true;
    struct Blk { uint32_t q[3]; uint32_t qh; float db; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const auto * p = reinterpret_cast<const uint32_t *>(a.w + (int64_t(r) * (a.k / 32) + sb) * 12);
        const uint8_t * rec = static_cast<const uint8_t *>(a.aux) + (int64_t(r) * (a.k / 256) + sb / 8) * 16;
        const float d = __half2float(__ldg(reinterpret_cast<const __half *>(rec)));
        return {{__ldg(p), __ldg(p + 1), __ldg(p + 2)}, __ldg(rec + 2 + sb % 8),
                d * float(1 + 2 * ((__ldg(rec + 10 + (sb % 8) / 2) >> (4 * (sb % 2))) & 0xF))};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx = ((b.q[i / 4] >> (8 * (i % 4))) & 0xFFu) | (((b.qh >> i) & 1u) << 8);
            w.cw[i] = signed4(__ldg(v_iq3s_grid + idx), (b.q[2] >> (4 * i)) & 0xFu);
        }
        w.s0 = w.s1 = b.db, w.m = 0.f;
        return w;
    }
};
// 10 IQ2_S: 8 B per 32 (4 grid-index low bytes, 4 sign bytes); per row and 256 a 20-byte record (FP16 d, qh[8], scales[8]):
// index of grid half-word w = byte w / 2 | 2 bits of qh << 8; scale of 16-group h = d (0.5 + nibble h) / 4
struct Iq2s {
    static constexpr bool kHasMin = false, kOneScale = false;
    struct Blk { uint32_t q[2]; uint32_t qh, sc, d; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const auto * p = reinterpret_cast<const uint32_t *>(a.w + (int64_t(r) * (a.k / 32) + sb) * 8);
        const uint8_t * rec = static_cast<const uint8_t *>(a.aux) + (int64_t(r) * (a.k / 256) + sb / 8) * 20;
        return {{__ldg(p), __ldg(p + 1)}, __ldg(rec + 2 + sb % 8), __ldg(rec + 10 + sb % 8), __ldg(reinterpret_cast<const uint16_t *>(rec))};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
        const auto * g = reinterpret_cast<const uint32_t *>(v_iq2s_grid);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int l = i / 2;
            const uint32_t idx = ((b.q[0] >> (8 * l)) & 0xFFu) | ((b.qh << (8 - 2 * l)) & 0x300u);
            w.cw[i] = signed4(__ldg(g + 2 * idx + (i & 1)), ((b.q[1] >> (8 * l)) >> (4 * (i & 1))) & 0xFu);
        }
        const float d = __half2float(__ushort_as_half(uint16_t(b.d)));
        w.s0 = d * (0.5f + float(b.sc & 0xF)) * 0.25f, w.s1 = d * (0.5f + float(b.sc >> 4)) * 0.25f, w.m = 0.f;
        return w;
    }
};

}  // namespace
}  // namespace tqllm_cuda::volta
