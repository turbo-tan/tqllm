// Volta HMMA decode matvec for TQ4 / TQ3 (volta_gemv.hpp) in the device layouts of tq4.cpp / tq3.cpp: codes to int8 levels
// by PRMT tables, levels x FP16 activations per 128-weight scale group, the group's FP16 scale applied once.
#include "volta_gemv.cuh"

namespace tqllm_cuda::volta {
namespace {

// Levels as level + 128 bytes (the HMMA kernel turns them into FP16 with one PRMT and one subtraction). TQ4: 4 codes
// (sign << 3 | rank) in a 16-bit field -> 3 PRMT (positive table, negative table, per-byte select by sign).
__device__ __forceinline__ uint32_t levels4(uint32_t c) {
    const uint32_t r = c & 0x7777u;
    const uint32_t pos = __byte_perm(0xAC9F9286u, 0xFFE0CBBAu, r);   // 128 + 6, 18, 31, 44, 58, 75, 96, 127
    const uint32_t neg = __byte_perm(0x54616E7Au, 0x01203546u, r);   // 128 - the same
    return __byte_perm(pos, neg, 0x3210u | ((c >> 1) & 0x4444u));
}

// A thread takes 2 blocks of 32 (half a scale group of 128) per step; the kernel adds the step's unscaled sum times the
// group's FP16 scale (exact level x activation products, one scaling per 64 weights)
template <int BITS>
struct Tq {
    static constexpr int kBPS = 2;
    static constexpr bool kScaleAfter = true;
    struct Blk { uint4 q; uint32_t sc; };  // unused (the kernel reads groups)
    static __device__ __forceinline__ Blk load(const Args &, int, int) { return {}; }
    static __device__ __forceinline__ Dec decode(const Blk &, int) { return {}; }
    // TQ4: 2 x 16 bytes of codes [rows][k / 2]; TQ3: per code plane [A0 | A1 | C][k / 32] one 8-byte load
    struct G { uint4 q[2]; uint32_t sc; };
    static __device__ __forceinline__ G load_g(const Args & a, int r, int g) {
        G b;
        const int nb = a.k / 32;
        if constexpr (BITS == 4) {
            const auto * p = reinterpret_cast<const uint4 *>(a.w + (int64_t(r) * nb + int64_t(g) * 2) * 16);
            b.q[0] = __ldg(p), b.q[1] = __ldg(p + 1);
        } else {
            const auto * p = reinterpret_cast<const uint2 *>(reinterpret_cast<const uint32_t *>(a.w) + int64_t(r) * nb * 3) + g;
            const uint2 a0 = __ldg(p), a1 = __ldg(p + nb / 2), c = __ldg(p + nb);
            b.q[0] = make_uint4(a0.x, a1.x, c.x, 0u), b.q[1] = make_uint4(a0.y, a1.y, c.y, 0u);
        }
        b.sc = __ldg(reinterpret_cast<const unsigned short *>(a.aux) + int64_t(r) * (a.k / 128) + g / 2);
        return b;
    }
    static __device__ __forceinline__ float scale_g(const G & b) { return __half2float(__ushort_as_half(static_cast<unsigned short>(b.sc))); }
    static __device__ __forceinline__ Dec decode_g(const G & b, int j, int) {
        Dec dw{};
        uint32_t * cw = dw.cw;
        const uint4 q = b.q[j];
        if constexpr (BITS == 4) {
            const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) cw[2 * i] = levels4(w[i] & 0xFFFFu), cw[2 * i + 1] = levels4(w[i] >> 16);
        } else {
            // A0 / A1: rank of code j (j + 8) at bits 4j (4j + 2); C: sign of code j + 8 v at bit 4j + v. Selector nibble
            // per code = sign << 2 | rank into 128 + 14, 45, 79, 127 and 128 - the same: one PRMT per 4 weights.
            constexpr uint32_t R = 0x33333333u, Q = 0x44444444u;
            const uint32_t a0 = q.x, a1 = q.y, c = q.z;
            const uint32_t w[4] = {(a0 & R) | ((c << 2) & Q), ((a0 >> 2) & R) | ((c << 1) & Q), (a1 & R) | (c & Q),
                                   ((a1 >> 2) & R) | ((c >> 1) & Q)};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                cw[2 * i] = __byte_perm(0xFFCFAD8Eu, 0x01315372u, w[i] & 0xFFFFu), cw[2 * i + 1] = __byte_perm(0xFFCFAD8Eu, 0x01315372u, w[i] >> 16);
        }
        return dw;
    }
};

template <class OUT>
void tq_dispatch(int bits, const uint8_t * w, const __half * sc, const __half * x, OUT * y, int rows, int k, int ncols,
                 cudaStream_t s, int ldy) {
    if (k % 128) throw std::invalid_argument("volta tq_gemv: k must be a multiple of 128");
    const Args a{w, sc, rows, k, ldy, nullptr};
    if (bits == 4) launch<Tq<4>>(a, x, y, ncols, s);
    else if (bits == 3) launch<Tq<3>>(a, x, y, ncols, s);
    else throw std::invalid_argument("volta tq_gemv: bits 3 or 4");
}
}  // namespace

void tq_gemv(int bits, const uint8_t * w, const __half * sc, const __half * x, float * y, int rows, int k, int ncols,
             cudaStream_t s, int ldy) {
    tq_dispatch(bits, w, sc, x, y, rows, k, ncols, s, ldy);
}
void tq_gemv(int bits, const uint8_t * w, const __half * sc, const __half * x, __nv_bfloat16 * y, int rows, int k, int ncols,
             cudaStream_t s, int ldy) {
    tq_dispatch(bits, w, sc, x, y, rows, k, ncols, s, ldy);
}

}  // namespace tqllm_cuda::volta
