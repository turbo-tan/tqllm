// The signed-scale IQ decode (iq_half_decode.cuh) gives the FP16 weight of the code-byte decode it replaces in the dedup
// expert kernel, w = fma(code, s, m) with code = 64 +- g, for every FP16 d (all 65536 bit patterns), block scale nibble,
// grid magnitude and sign of IQ3_XXS and IQ2_S; NaN results only need to agree on being NaN. Also checks the sign masks
// for every nibble and position, and the magnitude pairs for every byte.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include "formats/weight/iq_codes.cuh"
#include "formats/weight/iq_half_decode.cuh"

__device__ __forceinline__ uint32_t h2u(__half2 v) { return *reinterpret_cast<uint32_t *>(&v); }
__device__ __forceinline__ uint32_t add2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ bool same(uint16_t a, uint16_t b) {
    const bool na = (a & 0x7C00) == 0x7C00 && (a & 0x3FF), nb = (b & 0x7C00) == 0x7C00 && (b & 0x3FF);
    return na || nb ? na == nb : a == b;
}
// one thread per (d bits, scale nibble): every magnitude 1..63 and both signs, in both 16-bit lanes
__global__ void element_k(float mul, unsigned long long * bad, unsigned long long * nan) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536 * 16) return;
    const uint16_t dbits = uint16_t(i & 0xFFFF);
    const int sc = i >> 16;
    const float d = __half2float(__ushort_as_half(dbits));
    const float db = d * (0.5f + float(sc)) * mul;  // IQ3_XXS: mul 0.5, IQ2_S: 0.25 (as U4hTile)
    const __half s = __float2half_rn(db);
    const __half2 p = __halves2half2(s, __float2half_rn(-64.f * __half2float(s)));
    const uint32_t sv = h2u(__low2half2(p)), mv = h2u(__high2half2(p)), cv = iqh_c(0x5400u, sv, mv);
    if ((mv & 0x7C00u) != 0x7C00u && (cv & 0x7FFF7FFFu) != 0u) atomicAdd(bad, 1ull);  // finite m = -64*s => exact zero DC bias
    for (uint32_t g = 1; g < 64; ++g)
        for (uint32_t sb = 0; sb < 4; ++sb) {  // sign bits of weights 0, 1 of a word with magnitudes (g, 63 - g / 2)
            const uint32_t gw = g | ((63 - g / 2) << 8);
            const uint32_t code = iq3x_code(gw, sb);
            const uint32_t want = iqh_fma2(add2(__byte_perm(code, 0x64646464u, 0x5140), 0xE400E400u), sv, mv);
            const uint32_t got = iqh_fma2(iqh_mag_pairs(gw).x, iqh_sv_lo(sb, 0, sv), cv);
            for (int l = 0; l < 2; ++l) {
                const uint16_t a = uint16_t(want >> (16 * l)), b = uint16_t(got >> (16 * l));
                if (!same(a, b)) atomicAdd(bad, 1ull);
                else if (a != b) atomicAdd(nan, 1ull);
            }
        }
}
// sign masks: nibble n at position p flips exactly the FP16 lanes of its set bits (lo: bits 0, 1; hi: bits 2, 3)
__global__ void masks_k(unsigned long long * bad) {
    const uint32_t sv = 0x3C003C00u;
    for (int p = 0; p <= 12; p += 4)
        for (uint32_t n = 0; n < 16; ++n) {
            const uint32_t sw = (n << p) | (0xA5A5A5A5u & ~(0xFu << p));  // other bits set: they must not leak in
            const uint32_t lo = iqh_sv_lo(sw, p, sv), hi = iqh_sv_hi(sw, p, sv);
            const uint32_t wlo = sv ^ ((n & 1) << 15) ^ ((n & 2) << 30), whi = sv ^ ((n & 4) << 13) ^ ((n & 8) << 28);
            if (lo != wlo || hi != whi) atomicAdd(bad, 1ull);
        }
    for (uint32_t b = 0; b < 256; ++b) {
        const uint2 m = iqh_mag_pairs(b | (b << 8) | (b << 16) | (b << 24));
        const uint32_t want = h2u(__floats2half2_rn(float(b), float(b)));
        if (m.x != want || m.y != want) atomicAdd(bad, 1ull);
    }
}
int main() {
    unsigned long long * c; cudaMallocManaged(&c, 6 * sizeof(unsigned long long));
    for (int i = 0; i < 6; ++i) c[i] = 0;
    element_k<<<65536 * 16 / 256, 256>>>(0.5f, c, c + 1);
    element_k<<<65536 * 16 / 256, 256>>>(0.25f, c + 2, c + 3);
    masks_k<<<1, 1>>>(c + 4);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("FAIL cuda\n"); return 1; }
    std::printf("IQ3_XXS scales: %llu mismatches (%llu NaN pairs); IQ2_S scales: %llu (%llu NaN); masks / pairs: %llu\n", c[0], c[1], c[2], c[3], c[4]);
    const bool ok = !c[0] && !c[2] && !c[4];
    std::printf(ok ? "PASS iq_half_decode\n" : "FAIL iq_half_decode\n");
    return ok ? 0 : 1;
}
