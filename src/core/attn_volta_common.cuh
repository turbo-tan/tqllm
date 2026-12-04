#pragma once
// Device helpers of the Volta attention kernels (attn_volta.cu, attn_volta_prefill.cu): WMMA fragment types, BF16 / int8
// / TQ3_0 tiles to FP16, the TQ3_0 query rotation.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>

namespace tqllm_cuda::v70c {

namespace wm = nvcuda::wmma;
using FragA = wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major>;
using FragBc = wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major>;
using FragBr = wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major>;
using FragC = wm::fragment<wm::accumulator, 16, 16, 16, float>;

enum : int { KV_BF16 = 0, KV_Q8 = 1, KV_TQ3 = 2 };

__device__ __forceinline__ float sat_h(float x) { return x == x ? fminf(fmaxf(x, -65504.f), 65504.f) : x; }
__device__ __forceinline__ uint32_t h2bits(float a, float b) {
    const __half2 h = __floats2half2_rn(sat_h(a), sat_h(b));
    return *reinterpret_cast<const uint32_t *>(&h);
}
// 8 BF16 values (one uint4) times mul -> 8 FP16 values
__device__ __forceinline__ uint4 bf8_h8(uint4 r, float mul) {
    auto lo = [](uint32_t u) { return __uint_as_float(u << 16); };
    auto hi = [](uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); };
    return make_uint4(h2bits(lo(r.x) * mul, hi(r.x) * mul), h2bits(lo(r.y) * mul, hi(r.y) * mul),
                      h2bits(lo(r.z) * mul, hi(r.z) * mul), h2bits(lo(r.w) * mul, hi(r.w) * mul));
}
// 16 int8 values times one scale -> 16 FP16 values
__device__ __forceinline__ void i8x16_h(uint4 r, float f, __half * dst) {
    const int8_t * b = reinterpret_cast<const int8_t *>(&r);
    uint32_t w[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) w[e] = h2bits(float(b[2 * e]) * f, float(b[2 * e + 1]) * f);
    reinterpret_cast<uint4 *>(dst)[0] = make_uint4(w[0], w[1], w[2], w[3]);
    reinterpret_cast<uint4 *>(dst)[1] = make_uint4(w[4], w[5], w[6], w[7]);
}

// ---- TQ3_0 records (Tq3KV256, 112 B per head and token): 8 fp16 RMS, then 8 x 12 bytes of 3-bit codes; value =
// level[code] * rms * 1.996684 / 127 in the rotated basis (signs, then a 32-point Hadamard / sqrt(32), per 32 values) ----
constexpr int TQ3_RB = 112;
constexpr float TQ3_UNIT = 1.996684f / 127.f;
constexpr uint32_t TQ3_NEG = 0x696B4B4Au;  // rotation sign bits (1: negate) of the 32 positions of a block
struct Tq3Blk {
    uint32_t w[3];
    float f;  // rms * TQ3_UNIT
};
__device__ __forceinline__ Tq3Blk tq3_load(const uint8_t * rec, int b) {
    Tq3Blk x;
    const uint32_t * c = reinterpret_cast<const uint32_t *>(rec + 16 + 12 * b);
    x.w[0] = __ldg(c), x.w[1] = __ldg(c + 1), x.w[2] = __ldg(c + 2);
    x.f = __half2float(reinterpret_cast<const __half *>(rec)[b]) * TQ3_UNIT;
    return x;
}
__device__ __forceinline__ Tq3Blk tq3_zero() { return {{0u, 0u, 0u}, 0.f}; }
// the 32 values of one block -> FP16 (dst 16-byte aligned)
__device__ __forceinline__ void tq3_dec32(const Tq3Blk & x, __half * dst) {
    constexpr uint32_t LO = 0xF0D1AE81u, HI = 0x7F512E0Fu;  // int8 levels of codes 0-3 | 4-7: -127 -82 -47 -16 | 15 46 81 127
#pragma unroll
    for (int g = 0; g < 8; ++g) {  // codes 4g .. 4g + 3: 12 bits from bit 12 g
        const int bit = 12 * g, k = bit / 32, s = bit % 32;
        const uint32_t c = (s <= 20 ? x.w[k] >> s : __funnelshift_r(x.w[k], x.w[k + 1], s)) & 0xFFFu;
        const uint32_t sel = (c & 7u) | ((c & 0x38u) << 1) | ((c & 0x1C0u) << 2) | ((c & 0xE00u) << 3);
        const uint32_t lv = __byte_perm(LO, HI, sel);
        const int8_t * l = reinterpret_cast<const int8_t *>(&lv);
        reinterpret_cast<uint2 *>(dst)[g] = make_uint2(h2bits(float(l[0]) * x.f, float(l[1]) * x.f),
                                                       h2bits(float(l[2]) * x.f, float(l[3]) * x.f));
    }
}
// 32 query values (BF16, 4 uint4) -> the K basis of TQ3_0, times mul -> 32 FP16 values
__device__ __forceinline__ void tq3_rot_q(const uint4 (&in)[4], float mul, __half * dst) {
    float v[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w[4] = {in[i].x, in[i].y, in[i].z, in[i].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) v[8 * i + 2 * e] = __uint_as_float(w[e] << 16), v[8 * i + 2 * e + 1] = __uint_as_float(w[e] & 0xFFFF0000u);
    }
#pragma unroll
    for (int i = 0; i < 32; ++i)
        if ((TQ3_NEG >> i) & 1u) v[i] = -v[i];
#pragma unroll
    for (int len = 1; len < 32; len <<= 1)
#pragma unroll
        for (int i = 0; i < 32; ++i)
            if (!(i & len)) {
                const float a = v[i], b = v[i + len];
                v[i] = a + b, v[i + len] = a - b;
            }
    mul *= 0.17677669529663687f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        reinterpret_cast<uint4 *>(dst)[i] = make_uint4(h2bits(v[8 * i] * mul, v[8 * i + 1] * mul), h2bits(v[8 * i + 2] * mul, v[8 * i + 3] * mul),
                                                       h2bits(v[8 * i + 4] * mul, v[8 * i + 5] * mul), h2bits(v[8 * i + 6] * mul, v[8 * i + 7] * mul));
}

}  // namespace tqllm_cuda::v70c
