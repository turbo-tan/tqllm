#pragma once
// Device layouts of the K-quant family (q4.cpp / i8h.cpp) read by the Volta kernels: a format's load() (its bytes of one
// 32-weight block of one row) and decode() (that block as signed byte codes and FP32 scales). Shared by the dense matvec
// (volta_gemv_kquant.cu) and the grouped expert kernels (volta_expert.cu).
#include "volta_gemv.cuh"

namespace tqllm_cuda::volta {
namespace {

constexpr uint32_t kLo = 0x0F0F0F0Fu;

// the 8 code words of a 32-weight block stored in u4h order (16-weight group h = words 2h, 2h + 1; element 4u + j of a
// group is byte j, nibble u % 2 of word u / 2): word i of the result = elements 4i..4i+3
__device__ __forceinline__ void nibbles(const uint4 q, uint32_t (&cw)[8]) {
    cw[0] = q.x & kLo, cw[1] = (q.x >> 4) & kLo, cw[2] = q.y & kLo, cw[3] = (q.y >> 4) & kLo;
    cw[4] = q.z & kLo, cw[5] = (q.z >> 4) & kLo, cw[6] = q.w & kLo, cw[7] = (q.w >> 4) & kLo;
}
// Q4_K / Q5_K superblock header (FP16 d, dmin, 12 bytes of 6-bit scales and mins), sub-block j: (d * sc, dmin * m)
__device__ __forceinline__ float2 k4_scale_min(const uint4 h, int j) {
    auto byte = [&](int i) { const uint32_t w = i < 4 ? h.y : i < 8 ? h.z : h.w; return int((w >> (8 * (i & 3))) & 0xFFu); };
    int sc, mn;
    if (j < 4) sc = byte(j) & 63, mn = byte(j + 4) & 63;
    else sc = (byte(j + 4) & 0xF) | ((byte(j - 4) >> 6) << 4), mn = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4);
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(h.x & 0xFFFFu)));
    const float dm = __half2float(__ushort_as_half(static_cast<unsigned short>(h.x >> 16)));
    return make_float2(d * float(sc), dm * float(mn));
}

// 0 U4H: 16 B codes per 32, FP16 (scale, min) per 32
struct U4h {
    struct Blk { uint4 q; uint32_t sm; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const int nb = a.k / 32;
        return {__ldg(reinterpret_cast<const uint4 *>(a.w + (int64_t(r) * nb + sb) * 16)),
                __ldg(static_cast<const uint32_t *>(a.aux) + int64_t(r) * nb + sb)};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
        nibbles(b.q, w.cw);
        const float2 sm = __half22float2(u2h(b.sm));
        w.s0 = w.s1 = sm.x, w.m = sm.y;
        return w;
    }
};
// 1 K4 (Q4_K): U4H codes, the Q4_K header per 256
struct K4 {
    struct Blk { uint4 q, h; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        return {__ldg(reinterpret_cast<const uint4 *>(a.w + (int64_t(r) * (a.k / 32) + sb) * 16)),
                __ldg(reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(a.aux) + (int64_t(r) * (a.k / 256) + sb / 8) * 16))};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int sb) {
        Dec w;
        nibbles(b.q, w.cw);
        const float2 sm = k4_scale_min(b.h, sb & 7);
        w.s0 = w.s1 = sm.x, w.m = -sm.y;
        return w;
    }
};
// 6 K5 (Q5_K): 20 B per 32 (U4H nibbles + one word of fifth bits: element 4u + j of group h at bit 16 h + 4 u + j)
struct K5 {
    struct Blk { uint32_t q[5]; uint4 h; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        Blk b;
        const auto * p = reinterpret_cast<const uint32_t *>(a.w + (int64_t(r) * (a.k / 32) + sb) * 20);
#pragma unroll
        for (int i = 0; i < 5; ++i) b.q[i] = __ldg(p + i);
        b.h = __ldg(reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(a.aux) + (int64_t(r) * (a.k / 256) + sb / 8) * 16));
        return b;
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int sb) {
        Dec w;
        nibbles(make_uint4(b.q[0], b.q[1], b.q[2], b.q[3]), w.cw);
#pragma unroll
        for (int i = 0; i < 8; ++i) w.cw[i] |= ((((b.q[4] >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
        const float2 sm = k4_scale_min(b.h, sb & 7);
        w.s0 = w.s1 = sm.x, w.m = -sm.y;
        return w;
    }
};
// 7 K6 (Q6_K): 24 B per 32 (U4H nibbles + per 16-group a word of 2-bit highs, element e at bits 2e); record per 256:
// int8 scale per 16, FP16 d at byte 16; value d * sc * (code - 32)
struct K6 {
    static constexpr bool kHasMin = false;
    static constexpr bool kOneScale = false;
    static constexpr bool kFastK6 = true;
    struct Blk { uint2 q[3]; uint32_t sc; uint32_t d; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        Blk b;
        const auto * p = reinterpret_cast<const uint2 *>(a.w + (int64_t(r) * (a.k / 32) + sb) * 24);
        b.q[0] = __ldg(p), b.q[1] = __ldg(p + 1), b.q[2] = __ldg(p + 2);
        const uint8_t * rc = static_cast<const uint8_t *>(a.aux) + (int64_t(r) * (a.k / 256) + sb / 8) * 20;
        b.sc = __ldg(reinterpret_cast<const uint16_t *>(rc + (sb & 7) * 2));
        b.d = __ldg(reinterpret_cast<const uint16_t *>(rc + 16));
        return b;
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
        nibbles(make_uint4(b.q[0].x, b.q[0].y, b.q[1].x, b.q[1].y), w.cw);
        auto spread2 = [](uint32_t v) {  // 4 x 2 bits -> bits 4-5 of 4 bytes
            return ((v & 3u) | ((v & 0xCu) << 6) | ((v & 0x30u) << 12) | ((v & 0xC0u) << 18)) << 4;
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t hw = i < 4 ? b.q[2].x : b.q[2].y;
            w.cw[i] = __vsub4(w.cw[i] | spread2((hw >> (8 * (i & 3))) & 0xFFu), 0x20202020u);
        }
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(b.d)));
        w.s0 = d * float(int8_t(b.sc & 0xFF)), w.s1 = d * float(int8_t(b.sc >> 8)), w.m = 0.f;
        return w;
    }
};
// 2 K3: 12 B per 32 (two 2-bit planes L0 / L1 per 16-group: element 4u + j at bits 8j + 2u; H: bit 8j + u + 4h); record as K6,
// value d * sc * (code - 4)
struct K3 {
    static constexpr bool kHasMin = false;
    static constexpr bool kOneScale = false;
    struct Blk { uint32_t q[3]; uint32_t sc; uint32_t d; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        Blk b;
        const auto * p = reinterpret_cast<const uint32_t *>(a.w + (int64_t(r) * (a.k / 32) + sb) * 12);
        b.q[0] = __ldg(p), b.q[1] = __ldg(p + 1), b.q[2] = __ldg(p + 2);
        const uint8_t * rc = static_cast<const uint8_t *>(a.aux) + (int64_t(r) * (a.k / 256) + sb / 8) * 20;
        b.sc = __ldg(reinterpret_cast<const uint16_t *>(rc + (sb & 7) * 2));
        b.d = __ldg(reinterpret_cast<const uint16_t *>(rc + 16));
        return b;
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = i / 4, u = i % 4;
            w.cw[i] = __vsub4(((b.q[h] >> (2 * u)) & 0x03030303u) | (((b.q[2] >> (u + 4 * h)) & 0x01010101u) << 2), 0x04040404u);
        }
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(b.d)));
        w.s0 = d * float(int8_t(b.sc & 0xFF)), w.s1 = d * float(int8_t(b.sc >> 8)), w.m = 0.f;
        return w;
    }
};
// 15 I8H: int8 per weight, FP16 scale per 16
struct I8h {
    static constexpr bool kHasMin = false;
    static constexpr bool kOneScale = false;
    struct Blk { uint4 q0, q1; uint32_t sc; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const auto * p = reinterpret_cast<const uint4 *>(a.w + int64_t(r) * a.k + int64_t(sb) * 32);
        return {__ldg(p), __ldg(p + 1), __ldg(reinterpret_cast<const uint32_t *>(static_cast<const __half *>(a.aux) + int64_t(r) * (a.k / 16) + 2 * sb))};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w = {{b.q0.x, b.q0.y, b.q0.z, b.q0.w, b.q1.x, b.q1.y, b.q1.z, b.q1.w}, 0.f, 0.f, 0.f};
        const float2 s = __half22float2(u2h(b.sc));
        w.s0 = s.x, w.s1 = s.y;
        return w;
    }
};
// 18 Q8E: int8 per weight, FP16 scale per 32
struct Q8e {
    static constexpr bool kHasMin = false;
    static constexpr bool kOneScale = true;
    struct Blk { uint4 q0, q1; uint16_t sc; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const auto * p = reinterpret_cast<const uint4 *>(a.w + int64_t(r) * a.k + int64_t(sb) * 32);
        return {__ldg(p), __ldg(p + 1), __ldg(reinterpret_cast<const uint16_t *>(static_cast<const __half *>(a.aux) + int64_t(r) * (a.k / 32) + sb))};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w = {{b.q0.x, b.q0.y, b.q0.z, b.q0.w, b.q1.x, b.q1.y, b.q1.z, b.q1.w}, 0.f, 0.f, 0.f};
        const float s = __half2float(__ushort_as_half(b.sc));
        w.s0 = s, w.s1 = s;
        return w;
    }
};
// 19 U5H: 16 B low-4-bit codes per 32, uint2(qh, FP16(scale, min)) per 32
struct U5h {
    struct Blk { uint4 q; uint2 qa; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const int nb = a.k / 32;
        return {__ldg(reinterpret_cast<const uint4 *>(a.w + (int64_t(r) * nb + sb) * 16)),
                __ldg(static_cast<const uint2 *>(a.aux) + int64_t(r) * nb + sb)};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
        nibbles(b.q, w.cw);
#pragma unroll
        for (int i = 0; i < 8; ++i) w.cw[i] |= ((((b.qa.x >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
        const float2 sm = __half22float2(u2h(b.qa.y));
        w.s0 = w.s1 = sm.x, w.m = sm.y;
        return w;
    }
};
// 20 U5S: 16 B low-4-bit codes per 32, per-row (uint32_t qh[nb], FP16 d[nb]), symmetric (code - 16) * d
struct U5s {
    static constexpr bool kHasMin = false;
    static constexpr bool kOneScale = true;
    struct Blk { uint4 q; uint32_t qh; uint16_t d; };
    static __device__ __forceinline__ Blk load(const Args & a, int r, int sb) {
        const int nb = a.k / 32;
        const uint8_t * ra = static_cast<const uint8_t *>(a.aux) + int64_t(r) * nb * 6;
        return {__ldg(reinterpret_cast<const uint4 *>(a.w + (int64_t(r) * nb + sb) * 16)),
                __ldg(reinterpret_cast<const uint32_t *>(ra) + sb),
                __ldg(reinterpret_cast<const uint16_t *>(ra + nb * 4) + sb)};
    }
    static __device__ __forceinline__ Dec decode(const Blk & b, int) {
        Dec w;
        nibbles(b.q, w.cw);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            w.cw[i] = __vsub4(w.cw[i] | (((((b.qh >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4), 0x10101010u);
        const float s = __half2float(__ushort_as_half(b.d));
        w.s0 = s, w.s1 = s, w.m = 0.f;
        return w;
    }
};

}  // namespace
}  // namespace tqllm_cuda::volta
