// Signed-scale decode of the IQ grid codes (no includes: quant_u4h_dedup.inc pulls this into its anonymous namespace, and
// tests/iq_half_decode.cu checks it against the code-byte decode for every FP16 d, block scale, grid magnitude and sign).
// A grid code is base +- g (base 16 for IQ3_S, 64 for IQ3_XXS / IQ2_*) and the u4h decode is w = fma(code, s, m), with
// s = rn(db) and m = rn(-base * db). base is a power of two, so c = fma(base, s, m) is exact (0 wherever s is a normal
// FP16, a few subnormal steps otherwise) and w = fma(g, +-s, c) rounds the same real number: the same FP16 bits.
// The grids are staged as FP16 magnitude pairs, so a word of 4 codes is 2 HFMA2 with sign-flipped scales.

// the 4 sign bits at bits p..p+3 of sw (p <= 12) as FP16 sign masks: weights 0, 1 (lo) and 2, 3 (hi) of a code word,
// XORed into the scale pair sv
__device__ __forceinline__ uint32_t iqh_sv_lo(uint32_t sw, int p, uint32_t sv) {
    return (((sw & (0xFu << p)) * ((1u << (15 - p)) + (1u << (30 - p)))) & 0x80008000u) ^ sv;
}
__device__ __forceinline__ uint32_t iqh_sv_hi(uint32_t sw, int p, uint32_t sv) {
    return (((sw & (0xFu << p)) * ((1u << (13 - p)) + (1u << (28 - p)))) & 0x80008000u) ^ sv;
}
// grid word (4 magnitude bytes) -> FP16 pairs (b0, b1), (b2, b3)
__device__ __forceinline__ uint2 iqh_mag_pairs(uint32_t gw) {
    uint32_t lo = __byte_perm(gw, 0x64646464u, 0x5140), hi = __byte_perm(gw, 0x64646464u, 0x5342);
    asm("add.rn.f16x2 %0, %0, %1;\n" : "+r"(lo) : "r"(0xE400E400u));
    asm("add.rn.f16x2 %0, %0, %1;\n" : "+r"(hi) : "r"(0xE400E400u));
    return make_uint2(lo, hi);
}
__device__ __forceinline__ uint32_t iqh_fma2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
// c = fma(base, s, m) for a (s, s) / (m, m) word pair; base16 = base as FP16 bits (16: 0x4C00, 64: 0x5400)
__device__ __forceinline__ uint32_t iqh_c(uint32_t base16, uint32_t sv, uint32_t mv) {
    return iqh_fma2(base16 | (base16 << 16), sv, mv);
}
