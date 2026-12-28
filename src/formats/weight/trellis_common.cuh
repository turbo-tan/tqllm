#pragma once
// Shared trellis device primitives for FNT (640 / 512 / 768 / kX) and TQT experts (fnt_kernels.cuh, volta_trellis.cuh).
#include "fnt_slots.hpp"
#include "common.cuh"
#include "tqt_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace tqllm_cuda::fntk {
using namespace tqllm_dev;

// TQ4 / TQT rotation signs (tqv12.py sign_vec: bit i % 32 of S1[i / 32] set -> -1)
static __constant__ uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
// FNT-kX: 5-point Hartley transform cas(2 pi i j / 5) / sqrt(5) across the 5 blocks of a 640-group
static __constant__ float kH5[25] = {
    0x1.c9f25cp-2f, 0x1.c9f25cp-2f, 0x1.c9f25cp-2f, 0x1.c9f25cp-2f, 0x1.c9f25cp-2f,
    0x1.c9f25cp-2f, 0x1.2085f4p-1f, -0x1.953fd8p-4f, -0x1.3fd49cp-1f, -0x1.260518p-2f,
    0x1.c9f25cp-2f, -0x1.953fd8p-4f, -0x1.260518p-2f, 0x1.2085f4p-1f, -0x1.3fd49cp-1f,
    0x1.c9f25cp-2f, -0x1.3fd49cp-1f, 0x1.2085f4p-1f, -0x1.260518p-2f, -0x1.953fd8p-4f,
    0x1.c9f25cp-2f, -0x1.260518p-2f, -0x1.3fd49cp-1f, -0x1.953fd8p-4f, 0x1.2085f4p-1f};

// FNT c2 on the low 16 bits of w. MASK_REG: the mask from a register (hash_pair) or as an immediate; the same value.
template <bool MASK_REG = true> __device__ __forceinline__ uint32_t code16(uint32_t w) {
    const uint32_t y = (w * 0x9E3779B1u + 0x7F4A7C15u) & 0xFFFFu;
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u, z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    if constexpr (MASK_REG) return tqllm_cuda::tqtk::hash_pair(z, z2);
    else return hadd2u((z & 0x8FFF8FFFu) ^ 0x3B603B60u, (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
}

// KB stream bits per pair, NB blocks per scale group, WIN window bits (16: FNT, 18: TQT)
template <int KB_, int NB_, int WIN> struct Code {
    static constexpr int KB = KB_, NB = NB_, G = NB_ * 128;
    static constexpr bool kAnyRate = false;
    static_assert(KB >= 2 && KB <= 8, "trellis rate");
    static_assert(WIN == 16 || WIN == 18, "trellis window");
    static __device__ __forceinline__ uint32_t dec(uint32_t v) {
        if constexpr (WIN == 18) return tqllm_cuda::tqtk::pair_win(v);
        else return code16<>(v);
    }
};
template <int KB> using FntCode = Code<KB, 5, 16>;
template <int KB> using Fnt512Code = Code<KB, 4, 16>;
template <int KB> using Fnt768Code = Code<KB, 6, 16>;
// FNT at the rate each expert's slot names (fnt_slots.hpp): decoded by Code<k, NB> of that slot. The group is common to
// every k; KB only sets the launch bound (an odd rate's).
template <int NB> struct FntAnyRate : Code<7, NB, 16> { static constexpr bool kAnyRate = true; };
// The rate at which a fixed-rate decode kernel over 512-weight groups is faster with the immediate mask (RTX 3090, 48 experts x 2 columns:
// gate + up at k = 6 67.8 against 76.2 us, down at k = 8 41.4 against 43.8); every other rate and the kernels over slots keep hash_pair.
template <int KB> struct Fnt512ImmMask : Fnt512Code<KB> { static __device__ __forceinline__ uint32_t dec(uint32_t v) { return code16<false>(v); } };
template <class C, int KB> using ImmMaskAt = std::conditional_t<std::is_same_v<C, Fnt512Code<KB>>, Fnt512ImmMask<KB>, C>;
using TqtCode  = Code<8, 1, 18>;
using Tqt3Code = Code<6, 1, 18>;
using Tqt2Code = Code<4, 1, 16>;

template <class C> __device__ __forceinline__ void lane_w(const uint32_t * blk, int l, float (&w)[4]) {
    constexpr int NW = 2 * C::KB;
    const int o = 2 * l * C::KB, i = o >> 5, sh = o & 31;
    const uint32_t a = blk[i], b = blk[i + 1 == NW ? 0 : i + 1];
    const uint32_t v = __funnelshift_r(a, b, sh);
    const uint32_t c0 = C::dec(v), c1 = C::dec(v >> C::KB);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&c0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&c1));
    w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
}

__device__ __forceinline__ float sign_of(int i) { return (kS1[i >> 5] >> (i & 31)) & 1u ? -1.f : 1.f; }

// warp-wide forward rotation of one 128-block held as v[4] per lane (element 4l + j): x' = H D x / sqrt(128)
__device__ __forceinline__ void rot128(float (&v)[4], int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= sign_of(4 * lane + j);
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[2] = a0 - a2; v[1] = a1 + a3; v[3] = a1 - a3;
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const bool hi = (lane >> m) & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = __shfl_xor_sync(0xffffffffu, v[j], 1 << m);
            v[j] = hi ? p - v[j] : v[j] + p;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= 0.08838834764831845f;
}

__device__ __forceinline__ void unrot128(float (&v)[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[2] = a0 - a2; v[1] = a1 + a3; v[3] = a1 - a3;
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const bool hi = (lane >> m) & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = __shfl_xor_sync(0xffffffffu, v[j], 1 << m);
            v[j] = hi ? p - v[j] : v[j] + p;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * 0.08838834764831845f * sign_of(4 * lane + j);
}

__device__ __forceinline__ void mix5(float (&v)[5][4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float o[5];
#pragma unroll
        for (int b = 0; b < 5; ++b) {
            float a = kH5[b * 5] * v[0][j];
#pragma unroll
            for (int c = 1; c < 5; ++c) a = fmaf(kH5[b * 5 + c], v[c][j], a);
            o[b] = a;
        }
#pragma unroll
        for (int b = 0; b < 5; ++b) v[b][j] = o[b];
    }
}

static __device__ __noinline__ void stage_group_mix(const __half * src, __half * dst, int lane) {
    float v[5][4];
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        const __half2 * s2 = reinterpret_cast<const __half2 *>(src + b * 128 + 4 * lane);
        const float2 p0 = __half22float2(s2[0]), p1 = __half22float2(s2[1]);
        v[b][0] = p0.x; v[b][1] = p0.y; v[b][2] = p1.x; v[b][3] = p1.y;
        rot128(v[b], lane);
    }
    mix5(v);
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        __half2 * d2 = reinterpret_cast<__half2 *>(dst + b * 128 + 4 * lane);
        d2[0] = __floats2half2_rn(v[b][0], v[b][1]);
        d2[1] = __floats2half2_rn(v[b][2], v[b][3]);
    }
}

__device__ __forceinline__ void stage_block(const __half * src, __half * dst, int lane) {
    const __half2 * s2 = reinterpret_cast<const __half2 *>(src + 4 * lane);
    const float2 p0 = __half22float2(s2[0]), p1 = __half22float2(s2[1]);
    float v[4] = {p0.x, p0.y, p1.x, p1.y};
    rot128(v, lane);
    __half2 * d2 = reinterpret_cast<__half2 *>(dst + 4 * lane);
    d2[0] = __floats2half2_rn(v[0], v[1]);
    d2[1] = __floats2half2_rn(v[2], v[3]);
}

__device__ __forceinline__ void zero_block(__half * dst, int lane) {
    __half2 * d2 = reinterpret_cast<__half2 *>(dst + 4 * lane);
    d2[0] = d2[1] = __floats2half2_rn(0.f, 0.f);
}

template <class T> __device__ __forceinline__ T out_cast(float v) {
    if constexpr (std::is_same_v<T, float>) return v;
    else return __float2bfloat16_rn(v);
}

// Word j < 2 * NW (NW 4: any j) of a circular block of NW words. No division: for the small range ptxas 12.9 (sm_86) gives
// 5 / 6 = 1 and with it word -1 (test fnt_format).
template <int NW> __device__ __forceinline__ int wrap_word(int j) {
    return NW == 4 ? j & 3 : j >= NW ? j - NW : j;
}
template <int KB> __device__ __forceinline__ void seg_words(const uint32_t * __restrict__ blk, int t, uint32_t (&E)[5]) {
    constexpr int NW = 2 * KB;
    const int bw = (t * KB) >> 1;
    uint32_t r[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) r[i] = __ldg(blk + wrap_word<NW>(bw + i));
    if ((t * KB) & 1) {
#pragma unroll
        for (int i = 0; i < 5; ++i) E[i] = __funnelshift_r(r[i], r[i + 1], 16);
    } else {
#pragma unroll
        for (int i = 0; i < 5; ++i) E[i] = r[i];
    }
}

template <class C> __device__ __forceinline__ uint32_t seg_pair(const uint32_t (&E)[5], int j) {
    const int o = j * C::KB;
    return C::dec(__funnelshift_r(E[o >> 5], E[(o >> 5) + 1], o & 31));
}

// Where a launch finds the experts' streams and scales: one stack of every expert at the code's rate, or slots that name
// their rate (FntAnyRate).
struct StackBank { const uint32_t * w; const __half * sc; };
struct SlotBank {
    const char * base; size_t stride; const uint64_t * at;
    __device__ __forceinline__ const tqllm::FntSlot * slot(int e) const {
        return reinterpret_cast<const tqllm::FntSlot *>(base + (at ? size_t(at[e]) : size_t(e) * stride));
    }
};
template <class C> using BankOf = std::conditional_t<C::kAnyRate, SlotBank, StackBank>;
// f(code) with the code of a slot's rate k over NB blocks a scale; false: no such rate (fnt_slot_max_k)
template <int NB> constexpr int kSlotMaxK = tqllm::fnt_slot_max_k(NB * 128);
template <int NB, class F> __device__ __forceinline__ bool with_rate(uint32_t k, F && f) {
    switch (k) {
        case 2: f(Code<2, NB, 16>{}); return true;
        case 3: f(Code<3, NB, 16>{}); return true;
        case 4: f(Code<4, NB, 16>{}); return true;
        case 5: f(Code<5, NB, 16>{}); return true;
        default: break;
    }
    if constexpr (kSlotMaxK<NB> > 5) {
        switch (k) {
            case 6: f(Code<6, NB, 16>{}); return true;
            case 7: f(Code<7, NB, 16>{}); return true;
            case 8: f(Code<8, NB, 16>{}); return true;
            default: break;
        }
    }
    return false;
}
template <class C> __device__ __forceinline__ StackBank slot_planes(const tqllm::FntSlot * s, int rows, int cols) {
    const uint32_t * w = reinterpret_cast<const uint32_t *>(s + 1);
    return {w, reinterpret_cast<const __half *>(w + size_t(rows) * size_t(cols / 128) * 2 * C::KB)};
}
// f(code, a, b, erow0) for expert e of a bank (and of its pair): the streams of e's code and e's first row in them;
// false: a slot without a valid rate, or a pair of different rates
template <class C, bool PAIR, class F>
__device__ __forceinline__ bool with_experts(const BankOf<C> & a, const BankOf<C> & b, int e, int rows, int cols, F && f) {
    if constexpr (C::kAnyRate) {
        const tqllm::FntSlot * sa = a.slot(e), * sb = PAIR ? b.slot(e) : sa;
        return sa->k == sb->k && with_rate<C::NB>(sa->k, [&](auto code) {
            using K = decltype(code);
            f(code, slot_planes<K>(sa, rows, cols), slot_planes<K>(sb, rows, cols), int64_t(0));
        });
    } else {
        f(C{}, a, b, int64_t(e) * rows);
        return true;
    }
}

}  // namespace tqllm_cuda::fntk
