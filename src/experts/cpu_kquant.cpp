// CPU K-quant expert matvec (see cpu_kquant.hpp). Block layouts follow src/formats/weight/dequant.cpp (q2k .. q6k).
#include "cpu_kquant.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#if defined(__x86_64__)  // GCC / Clang: target attributes and __builtin_cpu_supports (MSVC takes the scalar path, as cpu_expert_matvec.cpp)
#include <immintrin.h>
#define TQ_KQ_X86 1
#endif

namespace tqllm { namespace cpu {
namespace {
constexpr uint32_t kQ8 = 8, kQ2K = 10, kQ3K = 11, kQ4K = 12, kQ5K = 13, kQ6K = 14, kMXFP4 = 39, kNVFP4 = 40;  // kK4 / kK5 / kK6: cpu_kquant.hpp

float h2f(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {  // subnormal
            int ee = -1;
            uint32_t mm = m;
            do { ++ee; mm <<= 1; } while (!(mm & 0x400));
            f = s | (uint32_t(127 - 15 - ee) << 23) | ((mm & 0x3FF) << 13);
        }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}
uint16_t rd16(const uint8_t * p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline bool fp16_is_zero(const uint8_t * p) { return (rd16(p) & 0x7FFFu) == 0u; }
inline bool fp16_pair_is_zero(const uint8_t * p0, const uint8_t * p1) {
    return ((rd16(p0) | rd16(p1)) & 0x7FFFu) == 0u;
}
inline bool q8_row_all_zero_d(const uint8_t * arow, int blocks) {
    for (int b = 0; b < blocks; ++b) {
        if ((rd16(arow + int64_t(b) * 2) & 0x7FFFu) != 0u) return false;
    }
    return true;
}

void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
void q3k_scales(const uint8_t * p, int8_t * sc) {
    uint32_t a[4];
    std::memcpy(a, p, 12);
    const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu, t = a[2];
    a[2] = ((a[0] >> 4) & km2) | (((t >> 4) & km1) << 4);
    a[3] = ((a[1] >> 4) & km2) | (((t >> 6) & km1) << 4);
    a[0] = (a[0] & km2) | (((t >> 0) & km1) << 4);
    a[1] = (a[1] & km2) | (((t >> 2) & km1) << 4);
    std::memcpy(sc, a, 16);
    for (int i = 0; i < 16; ++i) sc[i] = int8_t(sc[i] - 32);
}

// one 256-value block of each format against x block b (q: 256 int8, s16: 16 sums), scalar
float q2k_block(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_pair_is_zero(b + 80, b + 82)) return 0.f;
    const uint8_t * qs = b + 16;
    int32_t isum = 0, msum = 0;
    for (int n = 0; n < 2; ++n)
        for (int j = 0; j < 4; ++j)
            for (int half = 0; half < 2; ++half) {
                const int g = n * 8 + j * 2 + half;
                int32_t dot = 0;
                for (int l = 0; l < 16; ++l) dot += ((qs[n * 32 + half * 16 + l] >> (2 * j)) & 3) * q[n * 128 + j * 32 + half * 16 + l];
                isum += (b[g] & 0xF) * dot;
                msum += (b[g] >> 4) * s16[g];
            }
    return h2f(rd16(b + 80)) * float(isum) - h2f(rd16(b + 82)) * float(msum);
}
float q3k_block(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_is_zero(b + 108)) return 0.f;
    int8_t sc[16];
    q3k_scales(b + 96, sc);
    int32_t isum = 0;
    for (int n = 0; n < 2; ++n)
        for (int j = 0; j < 4; ++j)
            for (int half = 0; half < 2; ++half) {
                const int g = 8 * n + 2 * j + half;
                int32_t dot = 0;
                for (int l = 0; l < 16; ++l) {
                    const int w = half * 16 + l;
                    const int u = ((b[32 + 32 * n + w] >> (2 * j)) & 3) | (((b[w] >> (4 * n + j)) & 1) << 2);  // code + 4
                    dot += u * q[n * 128 + j * 32 + w];
                }
                isum += sc[g] * (dot - 4 * s16[g]);
            }
    return h2f(rd16(b + 108)) * float(isum);
}
float q4k_block(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_pair_is_zero(b, b + 2)) return 0.f;
    const uint8_t * sc = b + 4, * qs = b + 16;
    int32_t isum = 0, msum = 0;
    for (int jj = 0; jj < 4; ++jj) {
        int s1, m1, s2, m2;
        scale_min_k4(2 * jj, sc, s1, m1);
        scale_min_k4(2 * jj + 1, sc, s2, m2);
        int32_t d1 = 0, d2 = 0;
        for (int l = 0; l < 32; ++l) {
            d1 += (qs[32 * jj + l] & 0xF) * q[64 * jj + l];
            d2 += (qs[32 * jj + l] >> 4) * q[64 * jj + 32 + l];
        }
        isum += s1 * d1 + s2 * d2;
        msum += m1 * (s16[4 * jj] + s16[4 * jj + 1]) + m2 * (s16[4 * jj + 2] + s16[4 * jj + 3]);
    }
    return h2f(rd16(b)) * float(isum) - h2f(rd16(b + 2)) * float(msum);
}
// Q5_K (176 bytes): d, dmin, 12 scale bytes, qh[32], qs[128]; code = nibble + 16 * bit (2 jj / 2 jj + 1 of qh[l])
float q5k_block(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_pair_is_zero(b, b + 2)) return 0.f;
    const uint8_t * sc = b + 4, * qh = b + 16, * qs = b + 48;
    int32_t isum = 0, msum = 0;
    for (int jj = 0; jj < 4; ++jj) {
        int s1, m1, s2, m2;
        scale_min_k4(2 * jj, sc, s1, m1);
        scale_min_k4(2 * jj + 1, sc, s2, m2);
        int32_t d1 = 0, d2 = 0;
        for (int l = 0; l < 32; ++l) {
            d1 += ((qs[32 * jj + l] & 0xF) | (((qh[l] >> (2 * jj)) & 1) << 4)) * q[64 * jj + l];
            d2 += ((qs[32 * jj + l] >> 4) | (((qh[l] >> (2 * jj + 1)) & 1) << 4)) * q[64 * jj + 32 + l];
        }
        isum += s1 * d1 + s2 * d2;
        msum += m1 * (s16[4 * jj] + s16[4 * jj + 1]) + m2 * (s16[4 * jj + 2] + s16[4 * jj + 3]);
    }
    return h2f(rd16(b)) * float(isum) - h2f(rd16(b + 2)) * float(msum);
}
// Q6_K (210 bytes): ql[128], qh[64], int8 scales[16], d; code = 6 bits - 32, one scale per 16 values
float q6k_block(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_is_zero(b + 208)) return 0.f;
    const uint8_t * ql = b, * qh = b + 128;
    const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192);
    int32_t isum = 0;
    for (int n = 0; n < 2; ++n)
        for (int l = 0; l < 32; ++l) {
            const int is = 8 * n + l / 16;
            const int c1 = (ql[64 * n + l] & 0xF) | (((qh[32 * n + l] >> 0) & 3) << 4);
            const int c2 = (ql[64 * n + l + 32] & 0xF) | (((qh[32 * n + l] >> 2) & 3) << 4);
            const int c3 = (ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4);
            const int c4 = (ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4);
            isum += sc[is] * c1 * q[128 * n + l] + sc[is + 2] * c2 * q[128 * n + l + 32] + sc[is + 4] * c3 * q[128 * n + l + 64] +
                    sc[is + 6] * c4 * q[128 * n + l + 96];
        }
    int32_t corr = 0;
    for (int g = 0; g < 16; ++g) corr += sc[g] * s16[g];
    return h2f(rd16(b + 208)) * float(isum - 32 * corr);
}

// NVFP4 (ggml, per 64 weights: 4 UE4M3 scales, 32 bytes of E2M1; byte j of a 16-group holds values j and j + 8). Codes
// as 2 x E2M1 integers, scales as half the UE4M3 value (exact: powers of two). Per 16-group the integer dot with the int8
// activation; per activation block (256 values, the last may be shorter) block = sum over its groups in order of
// d_g * float(isum_g); row = sum over blocks in order of x_d[k] * block. Inkling-2's routed experts.
const int8_t kNvfp4Codes[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constexpr auto nvfp4_half_scales = [] {
    std::array<float, 128> values{};
    for (uint32_t code = 0; code < 127; ++code) {
        const uint32_t exponent = code >> 3, mantissa = code & 7;
        values[code] = exponent == 0 ? float(mantissa) / 1024.f
                                    : std::bit_cast<float>(((exponent + 119) << 23) | (mantissa << 20));
    }
    return values;
}();

float ue4m3_half(uint8_t b) { return nvfp4_half_scales[b & 0x7f]; }
template<int ActivationBlock>
void nvfp4_rows_scalar(const uint8_t * W, int cols, const Xq & x, int r0, int r1, float * y) {
    const int64_t rb = int64_t(cols / 64) * 36;
    const int nb = (cols + ActivationBlock - 1) / ActivationBlock;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = W + int64_t(r) * rb;
        float s = 0.f;
        for (int k = 0; k < nb; ++k) {
            const int groups = std::min(ActivationBlock, cols - ActivationBlock * k) / 16;
            float bv = 0.f;
            for (int g = 0; g < groups; ++g) {
                const int c0 = ActivationBlock * k + 16 * g;
                const uint8_t * blk = row + int64_t(c0 / 64) * 36;
                const int sub = (c0 / 16) % 4;
                const int8_t * q = x.q.data() + c0;
                int32_t is = 0;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = blk[4 + 8 * sub + j];
                    is += kNvfp4Codes[b & 15] * q[j] + kNvfp4Codes[b >> 4] * q[j + 8];
                }
                bv += ue4m3_half(blk[sub]) * float(is);
            }
            s += x.d[size_t(k)] * bv;
        }
        y[r - r0] = s;
    }
}

// MXFP4 (ggml type 39, per 32 weights: 1 B E8M0 scale 2^(e - 128) + 16 B E2M1 nibbles, low = 0..15, high = 16..31).
// Uses the same 2 x E2M1 signed integer codes as NVFP4 (kNvfp4Codes), with E8M0 scale already divided by 2 (e - 128).
constexpr auto mxfp4_scales = [] {
    std::array<float, 256> values{};
    for (uint32_t e = 0; e < 256; ++e) {
        values[e] = e >= 2 ? std::bit_cast<float>((e - 1) << 23)
                           : (e == 1 ? std::bit_cast<float>(0x00400000u)
                                     : std::bit_cast<float>(0x00200000u));
    }
    return values;
}();

template<bool Split>
void mxfp4_rows_scalar(const uint8_t * W, const uint8_t * aux, int cols, const Xq & x, int r0, int r1, float * y) {
    const int blocks = cols / 32;
    const int64_t rb = int64_t(blocks) * (Split ? 16 : 17);
    const int d_shift = x.block == 32 ? 0 : 3;
    for (int r = r0; r < r1; ++r) {
        float sum = 0.f;
        const uint8_t * row = W + int64_t(r) * rb;
        const uint8_t * arow = Split ? (aux + int64_t(r) * blocks) : nullptr;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t * codes = Split ? (row + int64_t(b) * 16) : (row + int64_t(b) * 17 + 1);
            const uint8_t e8m0 = Split ? arow[b] : row[int64_t(b) * 17];
            const int8_t * q = x.q.data() + b * 32;
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = codes[j];
                dot += kNvfp4Codes[v & 0x0F] * q[j] + kNvfp4Codes[v >> 4] * q[16 + j];
            }
            sum += (mxfp4_scales[e8m0] * x.d[size_t(b >> d_shift)]) * float(dot);
        }
        y[r - r0] = sum;
    }
}

template<int ActivationBlock, bool Split>
void q8_rows_scalar(const uint8_t * W, const uint8_t * aux, int cols, const Xq & x, int r0, int r1, float * y) {
    const int blocks = cols / 32;
    const int64_t rb = int64_t(blocks) * (Split ? 32 : 34);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * arow = Split ? (aux + int64_t(r) * blocks * 2) : nullptr;
        if constexpr (Split) {
            if (q8_row_all_zero_d(arow, blocks)) { y[r - r0] = 0.f; continue; }
        }
        float sum = 0.f;
        const uint8_t * row = W + int64_t(r) * rb;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t * dp = Split ? (arow + int64_t(b) * 2) : (row + int64_t(b) * 34);
            const float xd = x.d[size_t(b / (ActivationBlock / 32))];
            if (fp16_is_zero(dp) || xd == 0.f) continue;
            const uint8_t * qs = Split ? (row + int64_t(b) * 32) : (row + int64_t(b) * 34 + 2);
            int dot = 0;
            for (int i = 0; i < 32; ++i) dot += int(int8_t(qs[i])) * x.q[b * 32 + i];
            sum += (h2f(rd16(dp)) * xd) * float(dot);
        }
        y[r - r0] = sum;
    }
}

// Native K4 / K5 / K6 blocks (src/formats/weight/kpack.hpp): the same integer sums as the GGUF blocks above, in the same
// float expression, so each result equals the GGUF block's bit for bit. c: codes, h: header / record.
uint32_t rd32(const uint8_t * p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
int knib(const uint8_t * c16, int k) {  // K order: the nibble of element k (0..31) of a 32-value group
    const int ei = k % 16, u = ei / 4;
    return (c16[8 * (k / 16) + (u / 2) * 4 + ei % 4] >> ((u % 2) * 4)) & 0xF;
}
float k4_block(const uint8_t * c, const uint8_t * h, const int8_t * q, const int16_t * s16) {
    if (fp16_pair_is_zero(h, h + 2)) return 0.f;
    const uint8_t * sc = h + 4;
    int32_t isum = 0, msum = 0;
    for (int jj = 0; jj < 4; ++jj) {
        int s1, m1, s2, m2;
        scale_min_k4(2 * jj, sc, s1, m1);
        scale_min_k4(2 * jj + 1, sc, s2, m2);
        int32_t d1 = 0, d2 = 0;
        for (int l = 0; l < 32; ++l) {
            d1 += knib(c + 32 * jj, l) * q[64 * jj + l];
            d2 += knib(c + 32 * jj + 16, l) * q[64 * jj + 32 + l];
        }
        isum += s1 * d1 + s2 * d2;
        msum += m1 * (s16[4 * jj] + s16[4 * jj + 1]) + m2 * (s16[4 * jj + 2] + s16[4 * jj + 3]);
    }
    return h2f(rd16(h)) * float(isum) - h2f(rd16(h + 2)) * float(msum);
}
float k5_block(const uint8_t * c, const uint8_t * h, const int8_t * q, const int16_t * s16) {
    if (fp16_pair_is_zero(h, h + 2)) return 0.f;
    const uint8_t * sc = h + 4;
    int32_t isum = 0, msum = 0;
    for (int j = 0; j < 8; ++j) {
        int s, m;
        scale_min_k4(j, sc, s, m);
        const uint8_t * g = c + 20 * j;
        const uint32_t hb = rd32(g + 16);
        int32_t dot = 0;
        for (int l = 0; l < 32; ++l) dot += (knib(g, l) | int(((hb >> l) & 1) << 4)) * q[32 * j + l];
        isum += s * dot;
        msum += m * (s16[2 * j] + s16[2 * j + 1]);
    }
    return h2f(rd16(h)) * float(isum) - h2f(rd16(h + 2)) * float(msum);
}
float k6_block(const uint8_t * c, const uint8_t * h, const int8_t * q, const int16_t * s16) {
    if (fp16_is_zero(h + 16)) return 0.f;
    const int8_t * sc = reinterpret_cast<const int8_t *>(h);
    int32_t isum = 0;
    for (int j = 0; j < 8; ++j) {
        const uint8_t * g = c + 24 * j;
        for (int half = 0; half < 2; ++half) {
            int32_t dot = 0;
            for (int l = 16 * half; l < 16 * half + 16; ++l)
                dot += (knib(g, l) | (((g[16 + l / 4] >> (2 * (l % 4))) & 3) << 4)) * q[32 * j + l];
            isum += sc[2 * j + half] * (dot - 32 * s16[2 * j + half]);
        }
    }
    return h2f(rd16(h + 16)) * float(isum);
}

#ifdef TQ_KQ_X86
__attribute__((target("avx2"))) inline int32_t hsum_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
// int16 lanes 0-7 = a, 8-15 = b (the two 16-value halves of a 32-byte vector)
__attribute__((target("avx2,fma,f16c"))) inline __m256i halves(int a, int b) {
    return _mm256_set_m128i(_mm_set1_epi16(short(b)), _mm_set1_epi16(short(a)));
}
__attribute__((target("avx2,fma,f16c"))) inline float f16(const uint8_t * p) { return _cvtsh_ss(rd16(p)); }
__attribute__((target("avx2,fma,f16c"))) inline float q2k_block_avx2(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_pair_is_zero(b + 80, b + 82)) return 0.f;
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256i acc = _mm256_setzero_si256();
    for (int n = 0; n < 2; ++n) {
        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 16 + 32 * n));
        for (int j = 0; j < 4; ++j) {
            const __m256i codes = _mm256_and_si256(_mm256_srli_epi16(qv, 2 * j), m3);
            const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + n * 128 + j * 32));
            const int g = n * 8 + j * 2;
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(codes, xq), halves(b[g] & 0xF, b[g + 1] & 0xF)));
        }
    }
    // mins: 16 x (4-bit min) * sum16, as one madd
    const __m128i sc8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b));
    const __m256i mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sc8, 4), _mm_set1_epi8(0xF)));
    const int32_t msum = hsum_epi32(_mm256_madd_epi16(mins, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s16))));
    return f16(b + 80) * float(hsum_epi32(acc)) - f16(b + 82) * float(msum);
}
__attribute__((target("avx2,fma,f16c"))) inline float q3k_block_avx2(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_is_zero(b + 108)) return 0.f;
    int8_t sc[16];
    q3k_scales(b + 96, sc);
    const __m256i m3 = _mm256_set1_epi8(3), m1 = _mm256_set1_epi8(1);
    const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b));
    __m256i acc = _mm256_setzero_si256();
    for (int n = 0; n < 2; ++n) {
        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 32 + 32 * n));
        for (int j = 0; j < 4; ++j) {
            const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(qv, 2 * j), m3);
            const __m256i hb = _mm256_and_si256(_mm256_srli_epi16(hm, 4 * n + j), m1);
            const __m256i u = _mm256_or_si256(lo, _mm256_slli_epi16(hb, 2));  // code + 4, 0..7
            const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + n * 128 + j * 32));
            const int g = 8 * n + 2 * j;
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, xq), halves(sc[g], sc[g + 1])));
        }
    }
    const __m256i scv = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sc)));
    const int32_t corr = hsum_epi32(_mm256_madd_epi16(scv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s16))));
    return f16(b + 108) * float(hsum_epi32(acc) - 4 * corr);
}
__attribute__((target("avx2,fma,f16c"))) inline float q4k_block_avx2(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_pair_is_zero(b, b + 2)) return 0.f;
    const uint8_t * sc = b + 4;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256i acc = _mm256_setzero_si256();
    int32_t msum = 0;
    for (int jj = 0; jj < 4; ++jj) {
        int s1, mn1, s2, mn2;
        scale_min_k4(2 * jj, sc, s1, mn1);
        scale_min_k4(2 * jj + 1, sc, s2, mn2);
        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 16 + 32 * jj));
        const __m256i lo = _mm256_and_si256(qv, m4), hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64 * jj));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64 * jj + 32));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), _mm256_set1_epi16(short(s1))));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), _mm256_set1_epi16(short(s2))));
        msum += mn1 * (s16[4 * jj] + s16[4 * jj + 1]) + mn2 * (s16[4 * jj + 2] + s16[4 * jj + 3]);
    }
    return f16(b) * float(hsum_epi32(acc)) - f16(b + 2) * float(msum);
}
__attribute__((target("avx2,fma,f16c"))) inline float q5k_block_avx2(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_pair_is_zero(b, b + 2)) return 0.f;
    const uint8_t * sc = b + 4;
    const __m256i m4 = _mm256_set1_epi8(0xF), m1 = _mm256_set1_epi8(1);
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 16));
    __m256i acc = _mm256_setzero_si256();
    int32_t msum = 0;
    for (int jj = 0; jj < 4; ++jj) {
        int s1, mn1, s2, mn2;
        scale_min_k4(2 * jj, sc, s1, mn1);
        scale_min_k4(2 * jj + 1, sc, s2, mn2);
        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 48 + 32 * jj));
        const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * jj), m1), 4);
        const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * jj + 1), m1), 4);
        const __m256i lo = _mm256_or_si256(_mm256_and_si256(qv, m4), h0);
        const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m4), h1);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64 * jj));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64 * jj + 32));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), _mm256_set1_epi16(short(s1))));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), _mm256_set1_epi16(short(s2))));
        msum += mn1 * (s16[4 * jj] + s16[4 * jj + 1]) + mn2 * (s16[4 * jj + 2] + s16[4 * jj + 3]);
    }
    return f16(b) * float(hsum_epi32(acc)) - f16(b + 2) * float(msum);
}
__attribute__((target("avx2,fma,f16c"))) inline float q6k_block_avx2(const uint8_t * b, const int8_t * q, const int16_t * s16) {
    if (fp16_is_zero(b + 208)) return 0.f;
    const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192);
    const __m256i m4 = _mm256_set1_epi8(0xF), m3 = _mm256_set1_epi8(3);
    __m256i acc = _mm256_setzero_si256();
    for (int n = 0; n < 2; ++n) {
        const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 64 * n));
        const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 64 * n + 32));
        const __m256i hb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 128 + 32 * n));
        const __m256i c[4] = {
            _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(hb, m3), 4)),
            _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2), m3), 4)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 4), m3), 4)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 6), m3), 4))};
        for (int k = 0; k < 4; ++k) {
            const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 128 * n + 32 * k));
            const int g = 8 * n + 2 * k;
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(c[k], xq), halves(sc[g], sc[g + 1])));
        }
    }
    const __m256i scv = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sc)));
    const int32_t corr = hsum_epi32(_mm256_madd_epi16(scv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s16))));
    return f16(b + 208) * float(hsum_epi32(acc) - 32 * corr);
}
// K4 / K5 / K6 on AVX2: nibbles against x in K order (Xq::qk), the high code bits against x in natural order, each
// scaled per sub-block; integer sums equal the GGUF blocks' (no int16 saturation: 2 * 15 * 127, 2 * 3 * 127, 2 * 127).
// byte k = bit k of w (0 / 1)
__attribute__((target("avx2,fma,f16c"))) inline __m256i bits32(uint32_t w) {
    const __m256i idx = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x(int64_t(0x8040201008040201ull));
    const __m256i v = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(int(w)), idx), bit);
    return _mm256_and_si256(_mm256_cmpeq_epi8(v, bit), _mm256_set1_epi8(1));
}
// byte k = 2-bit field k of w (0..3)
__attribute__((target("avx2,fma,f16c"))) inline __m256i crumbs64(uint64_t w) {
    const __m256i idx = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi64x(int64_t(w)), idx);
    __m256i r = _mm256_and_si256(v, _mm256_set1_epi32(0x00000003));
    r = _mm256_or_si256(r, _mm256_and_si256(_mm256_srli_epi16(v, 2), _mm256_set1_epi32(0x00000300)));
    r = _mm256_or_si256(r, _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi32(0x00030000)));
    return _mm256_or_si256(r, _mm256_and_si256(_mm256_srli_epi16(v, 6), _mm256_set1_epi32(0x03000000)));
}
// the 16 K-order nibble bytes of two 32-value groups as one vector (low lane a, high lane b)
__attribute__((target("avx2,fma,f16c"))) inline __m256i two16(const uint8_t * a, const uint8_t * b) {
    return _mm256_set_m128i(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b)), _mm_loadu_si128(reinterpret_cast<const __m128i *>(a)));
}
__attribute__((target("avx2,fma,f16c"))) inline float k4_block_avx2(const uint8_t * c, const uint8_t * h, const int8_t * qk,
                                                                    const int16_t * s16) {
    if (fp16_pair_is_zero(h, h + 2)) return 0.f;
    const uint8_t * sc = h + 4;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256i acc = _mm256_setzero_si256();
    int32_t msum = 0;
    for (int jj = 0; jj < 4; ++jj) {
        int s1, mn1, s2, mn2;
        scale_min_k4(2 * jj, sc, s1, mn1);
        scale_min_k4(2 * jj + 1, sc, s2, mn2);
        const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + 32 * jj));
        const __m256i lo = _mm256_and_si256(qv, m4), hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qk + 64 * jj));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qk + 64 * jj + 32));
        const __m256i sv = halves(s1, s2);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), sv));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), sv));
        msum += mn1 * (s16[4 * jj] + s16[4 * jj + 1]) + mn2 * (s16[4 * jj + 2] + s16[4 * jj + 3]);
    }
    return f16(h) * float(hsum_epi32(acc)) - f16(h + 2) * float(msum);
}
__attribute__((target("avx2,fma,f16c"))) inline float k5_block_avx2(const uint8_t * c, const uint8_t * h, const int8_t * q,
                                                                    const int8_t * qk, const int16_t * s16) {
    if (fp16_pair_is_zero(h, h + 2)) return 0.f;
    const uint8_t * sc = h + 4;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256i acc = _mm256_setzero_si256();
    int32_t msum = 0;
    for (int jj = 0; jj < 4; ++jj) {
        int s1, mn1, s2, mn2;
        scale_min_k4(2 * jj, sc, s1, mn1);
        scale_min_k4(2 * jj + 1, sc, s2, mn2);
        const uint8_t * g0 = c + 40 * jj, * g1 = g0 + 20;
        const __m256i qv = two16(g0, g1);
        const __m256i lo = _mm256_and_si256(qv, m4), hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qk + 64 * jj));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qk + 64 * jj + 32));
        const __m256i sv = halves(s1, s2);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), sv));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), sv));
        const __m256i n0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64 * jj));
        const __m256i n1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64 * jj + 32));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(bits32(rd32(g0 + 16)), n0), _mm256_set1_epi16(short(16 * s1))));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(bits32(rd32(g1 + 16)), n1), _mm256_set1_epi16(short(16 * s2))));
        msum += mn1 * (s16[4 * jj] + s16[4 * jj + 1]) + mn2 * (s16[4 * jj + 2] + s16[4 * jj + 3]);
    }
    return f16(h) * float(hsum_epi32(acc)) - f16(h + 2) * float(msum);
}
__attribute__((target("avx2,fma,f16c"))) inline float k6_block_avx2(const uint8_t * c, const uint8_t * h, const int8_t * q,
                                                                    const int8_t * qk, const int16_t * s16) {
    if (fp16_is_zero(h + 16)) return 0.f;
    const int8_t * sc = reinterpret_cast<const int8_t *>(h);
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256i acc = _mm256_setzero_si256();
    for (int jj = 0; jj < 4; ++jj) {
        const uint8_t * g0 = c + 48 * jj, * g1 = g0 + 24;
        const __m256i qv = two16(g0, g1);
        const __m256i lo = _mm256_and_si256(qv, m4), hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qk + 64 * jj));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qk + 64 * jj + 32));
        // nibble bytes 0-7, 8-15, 16-23, 24-31: scale groups 4jj .. 4jj + 3 (16 values each)
        const short a = sc[4 * jj], b = sc[4 * jj + 1], e = sc[4 * jj + 2], f = sc[4 * jj + 3];
        const __m256i sv = _mm256_setr_epi16(a, a, a, a, b, b, b, b, e, e, e, e, f, f, f, f);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), sv));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), sv));
        uint64_t w0, w1;
        std::memcpy(&w0, g0 + 16, 8);
        std::memcpy(&w1, g1 + 16, 8);
        const __m256i n0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64 * jj));
        const __m256i n1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 64 * jj + 32));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(crumbs64(w0), n0), halves(16 * a, 16 * b)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(crumbs64(w1), n1), halves(16 * e, 16 * f)));
    }
    const __m256i scv = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sc)));
    const int32_t corr = hsum_epi32(_mm256_madd_epi16(scv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s16))));
    return f16(h + 16) * float(hsum_epi32(acc) - 32 * corr);
}
__attribute__((target("avx2,fma,f16c"))) void k4_rows_avx2(const uint8_t * W, const uint8_t * A, int cols, const Xq & x, int r0, int r1, float * y) {
    const int nb = cols / 256;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = W + int64_t(r) * nb * 128, * ar = A + int64_t(r) * nb * 16;
        float s = 0.f;
        for (int k = 0; k < nb; ++k) {
            const float xd = x.d[size_t(k)];
            if (xd == 0.f) continue;
            s += xd * k4_block_avx2(row + int64_t(k) * 128, ar + int64_t(k) * 16, x.qk.data() + 256 * k, x.sum16.data() + 16 * k);
        }
        y[r - r0] = s;
    }
}
#define TQ_KQ_ROWS_K(NAME, BLOCK, CB, AB)                                                                               \
    __attribute__((target("avx2,fma,f16c"))) void NAME(const uint8_t * W, const uint8_t * A, int cols, const Xq & x, int r0, int r1, float * y) { \
        const int nb = cols / 256;                                                                                      \
        for (int r = r0; r < r1; ++r) {                                                                                 \
            const uint8_t * row = W + int64_t(r) * nb * CB, * ar = A + int64_t(r) * nb * AB;                            \
            float s = 0.f;                                                                                              \
            for (int k = 0; k < nb; ++k) {                                                                              \
                const float xd = x.d[size_t(k)];                                                                        \
                if (xd == 0.f) continue;                                                                                \
                s += xd * BLOCK(row + int64_t(k) * CB, ar + int64_t(k) * AB, x.q.data() + 256 * k,                     \
                                x.qk.data() + 256 * k, x.sum16.data() + 16 * k);                                        \
            }                                                                                                           \
            y[r - r0] = s;                                                                                              \
        }                                                                                                               \
    }
TQ_KQ_ROWS_K(k5_rows_avx2, k5_block_avx2, 160, 16)
TQ_KQ_ROWS_K(k6_rows_avx2, k6_block_avx2, 192, 20)
// rows [r0, r1) with the block inlined (no call per block)
#define TQ_KQ_ROWS(NAME, BLOCK, BB)                                                                                     \
    __attribute__((target("avx2,fma,f16c"))) void NAME(const uint8_t * W, int cols, const Xq & x, int r0, int r1, float * y) { \
        const int nb = cols / 256;                                                                                      \
        for (int r = r0; r < r1; ++r) {                                                                                 \
            const uint8_t * row = W + int64_t(r) * nb * BB;                                                             \
            float s = 0.f;                                                                                              \
            for (int k = 0; k < nb; ++k) {                                                                              \
                const float xd = x.d[size_t(k)];                                                                        \
                if (xd == 0.f) continue;                                                                                \
                s += xd * BLOCK(row + int64_t(k) * BB, x.q.data() + 256 * k, x.sum16.data() + 16 * k);                  \
            }                                                                                                           \
            y[r - r0] = s;                                                                                              \
        }                                                                                                               \
    }
TQ_KQ_ROWS(q2k_rows_avx2, q2k_block_avx2, 84)
TQ_KQ_ROWS(q3k_rows_avx2, q3k_block_avx2, 110)
TQ_KQ_ROWS(q4k_rows_avx2, q4k_block_avx2, 144)
TQ_KQ_ROWS(q5k_rows_avx2, q5k_block_avx2, 176)
TQ_KQ_ROWS(q6k_rows_avx2, q6k_block_avx2, 210)
// rows [r0, r1) against m activations: each block's codes and scales are unpacked once and dotted with every token;
// per (row, token) the integer sums are those of the one-token kernel (exact) and the float steps the same, in order
__attribute__((target("avx2,fma,f16c"))) void q45k_rows_mm_avx2(bool q5, const uint8_t * W, int cols, const Xq * const * x, int m,
                                                                int r0, int r1, float * const * y) {
    const int nb = cols / 256, bb = q5 ? 176 : 144;
    const __m256i m4 = _mm256_set1_epi8(0xF), m1 = _mm256_set1_epi8(1);
    std::vector<float> s(static_cast<size_t>(m));
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = W + int64_t(r) * nb * bb;
        std::fill(s.begin(), s.end(), 0.f);
        for (int k = 0; k < nb; ++k) {
            const uint8_t * b = row + int64_t(k) * bb;
            if (fp16_pair_is_zero(b, b + 2)) continue;
            const uint8_t * sc = b + 4;
            __m256i c[8], sv[8];
            int mn[8];
            const __m256i qh = q5 ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 16)) : _mm256_setzero_si256();
            for (int jj = 0; jj < 4; ++jj) {
                int s1, s2;
                scale_min_k4(2 * jj, sc, s1, mn[2 * jj]);
                scale_min_k4(2 * jj + 1, sc, s2, mn[2 * jj + 1]);
                const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + (q5 ? 48 : 16) + 32 * jj));
                __m256i lo = _mm256_and_si256(qv, m4), hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
                if (q5) {
                    lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * jj), m1), 4));
                    hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * jj + 1), m1), 4));
                }
                c[2 * jj] = lo; c[2 * jj + 1] = hi;
                sv[2 * jj] = _mm256_set1_epi16(short(s1)); sv[2 * jj + 1] = _mm256_set1_epi16(short(s2));
            }
            const float d = f16(b), dmin = f16(b + 2);
            // msum = sum over the 16 sums of 16 of min(group) * sum16: one madd (integer, exact in any order)
            const __m256i mins = _mm256_setr_epi16(short(mn[0]), short(mn[0]), short(mn[1]), short(mn[1]), short(mn[2]), short(mn[2]), short(mn[3]),
                                                   short(mn[3]), short(mn[4]), short(mn[4]), short(mn[5]), short(mn[5]), short(mn[6]), short(mn[6]),
                                                   short(mn[7]), short(mn[7]));
            int j = 0;
            for (; j + 4 <= m; j += 4) {  // four tokens a pass: the unpacked block is read once for all
                __m256i a[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
                for (int i = 0; i < 8; ++i) {
                    const __m256i ci = c[i], si = sv[i];
                    for (int u = 0; u < 4; ++u)
                        a[u] = _mm256_add_epi32(a[u], _mm256_madd_epi16(_mm256_maddubs_epi16(ci, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j + u]->q.data() + 256 * k + 32 * i))), si));
                }
                __m256i mv[4];
                for (int u = 0; u < 4; ++u) mv[u] = _mm256_madd_epi16(mins, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j + u]->sum16.data() + 16 * k)));
                const __m256i hi = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
                const __m256i hm = _mm256_hadd_epi32(_mm256_hadd_epi32(mv[0], mv[1]), _mm256_hadd_epi32(mv[2], mv[3]));
                alignas(16) int32_t is[4], ms[4];
                _mm_store_si128(reinterpret_cast<__m128i *>(is), _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1)));
                _mm_store_si128(reinterpret_cast<__m128i *>(ms), _mm_add_epi32(_mm256_castsi256_si128(hm), _mm256_extracti128_si256(hm, 1)));
                for (int u = 0; u < 4; ++u) s[size_t(j + u)] += x[j + u]->d[size_t(k)] * (d * float(is[u]) - dmin * float(ms[u]));
            }
            for (; j + 2 <= m; j += 2) {  // two tokens a pass
                const int8_t * q0 = x[j]->q.data() + 256 * k, * q1 = x[j + 1]->q.data() + 256 * k;
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                for (int i = 0; i < 8; ++i) {
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(c[i], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + 32 * i))), sv[i]));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(c[i], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + 32 * i))), sv[i]));
                }
                const __m256i m0 = _mm256_madd_epi16(mins, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j]->sum16.data() + 16 * k)));
                const __m256i mm1 = _mm256_madd_epi16(mins, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j + 1]->sum16.data() + 16 * k)));
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(m0, mm1));
                const __m128i t = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));  // isum0 isum1 msum0 msum1
                s[size_t(j)] += x[j]->d[size_t(k)] * (d * float(_mm_extract_epi32(t, 0)) - dmin * float(_mm_extract_epi32(t, 2)));
                s[size_t(j) + 1] += x[j + 1]->d[size_t(k)] * (d * float(_mm_extract_epi32(t, 1)) - dmin * float(_mm_extract_epi32(t, 3)));
            }
            for (; j < m; ++j) {
                const int8_t * q = x[j]->q.data() + 256 * k;
                __m256i acc = _mm256_setzero_si256();
                for (int i = 0; i < 8; ++i)
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(c[i], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 32 * i))), sv[i]));
                const int32_t msum = hsum_epi32(_mm256_madd_epi16(mins, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j]->sum16.data() + 16 * k))));
                s[size_t(j)] += x[j]->d[size_t(k)] * (d * float(hsum_epi32(acc)) - dmin * float(msum));
            }
        }
        for (int j = 0; j < m; ++j) y[j][r - r0] = s[size_t(j)];
    }
}
__attribute__((target("avx2,fma,f16c"))) void q6k_rows_mm_avx2(const uint8_t * W, int cols, const Xq * const * x, int m, int r0, int r1,
                                                               float * const * y) {
    const int nb = cols / 256;
    const __m256i m4 = _mm256_set1_epi8(0xF), m3 = _mm256_set1_epi8(3);
    std::vector<float> s(static_cast<size_t>(m));
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = W + int64_t(r) * nb * 210;
        std::fill(s.begin(), s.end(), 0.f);
        for (int k = 0; k < nb; ++k) {
            const uint8_t * b = row + int64_t(k) * 210;
            if (fp16_is_zero(b + 208)) continue;
            const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192);
            __m256i c[8], sv[8];
            for (int n = 0; n < 2; ++n) {
                const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 64 * n));
                const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 64 * n + 32));
                const __m256i hb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 128 + 32 * n));
                c[4 * n] = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(hb, m3), 4));
                c[4 * n + 1] = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2), m3), 4));
                c[4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 4), m3), 4));
                c[4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 6), m3), 4));
                for (int kk = 0; kk < 4; ++kk) sv[4 * n + kk] = halves(sc[8 * n + 2 * kk], sc[8 * n + 2 * kk + 1]);
            }
            const __m256i scv = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sc)));
            const float d = f16(b + 208);
            int j = 0;
            for (; j + 4 <= m; j += 4) {
                __m256i a[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
                for (int i = 0; i < 8; ++i) {
                    const __m256i ci = c[i], si = sv[i];
                    for (int u = 0; u < 4; ++u)
                        a[u] = _mm256_add_epi32(a[u], _mm256_madd_epi16(_mm256_maddubs_epi16(ci, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j + u]->q.data() + 256 * k + 32 * i))), si));
                }
                __m256i cv[4];
                for (int u = 0; u < 4; ++u) cv[u] = _mm256_madd_epi16(scv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j + u]->sum16.data() + 16 * k)));
                const __m256i hi = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
                const __m256i hc = _mm256_hadd_epi32(_mm256_hadd_epi32(cv[0], cv[1]), _mm256_hadd_epi32(cv[2], cv[3]));
                alignas(16) int32_t is[4], cs[4];
                _mm_store_si128(reinterpret_cast<__m128i *>(is), _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1)));
                _mm_store_si128(reinterpret_cast<__m128i *>(cs), _mm_add_epi32(_mm256_castsi256_si128(hc), _mm256_extracti128_si256(hc, 1)));
                for (int u = 0; u < 4; ++u) s[size_t(j + u)] += x[j + u]->d[size_t(k)] * (d * float(is[u] - 32 * cs[u]));
            }
            for (; j + 2 <= m; j += 2) {
                const int8_t * q0 = x[j]->q.data() + 256 * k, * q1 = x[j + 1]->q.data() + 256 * k;
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                for (int i = 0; i < 8; ++i) {
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(c[i], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + 32 * i))), sv[i]));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(c[i], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + 32 * i))), sv[i]));
                }
                const __m256i c0 = _mm256_madd_epi16(scv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j]->sum16.data() + 16 * k)));
                const __m256i c1 = _mm256_madd_epi16(scv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j + 1]->sum16.data() + 16 * k)));
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(c0, c1));
                const __m128i t = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));  // isum0 isum1 corr0 corr1
                s[size_t(j)] += x[j]->d[size_t(k)] * (d * float(_mm_extract_epi32(t, 0) - 32 * _mm_extract_epi32(t, 2)));
                s[size_t(j) + 1] += x[j + 1]->d[size_t(k)] * (d * float(_mm_extract_epi32(t, 1) - 32 * _mm_extract_epi32(t, 3)));
            }
            for (; j < m; ++j) {
                const int8_t * q = x[j]->q.data() + 256 * k;
                const int16_t * s16 = x[j]->sum16.data() + 16 * k;
                __m256i acc = _mm256_setzero_si256();
                for (int i = 0; i < 8; ++i)
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(c[i], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 32 * i))), sv[i]));
                const int32_t corr = hsum_epi32(_mm256_madd_epi16(scv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s16))));
                s[size_t(j)] += x[j]->d[size_t(k)] * (d * float(hsum_epi32(acc) - 32 * corr));
            }
        }
        for (int j = 0; j < m; ++j) y[j][r - r0] = s[size_t(j)];
    }
}
// NVFP4 rows: two 16-groups per 32-byte vector (codes looked up with pshufb, signed x signed through abs / sign), the
// integer sums then the scalar kernel's float steps in its order
__attribute__((target("avx2"))) inline __m256i nvfp4_weights32(const uint8_t * codes, __m128i lut, __m128i mask) {
    const auto q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes));
    const auto lo = _mm_and_si128(q, mask), hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
    return _mm256_set_m128i(_mm_shuffle_epi8(lut, _mm_unpackhi_epi64(lo, hi)),
                            _mm_shuffle_epi8(lut, _mm_unpacklo_epi64(lo, hi)));
}

template <int N, int ActivationBlock>
__attribute__((target("avx2,fma,f16c"))) void nvfp4_rows_avx2(const uint8_t * W, int cols, const Xq * const * x, int r0, int r1, float * const * y) {
    const int64_t rb = int64_t(cols / 64) * 36;
    const int nb = (cols + ActivationBlock - 1) / ActivationBlock;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kNvfp4Codes)), m4 = _mm_set1_epi8(0xF);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = W + int64_t(r) * rb;
        float sum[N]{};
        for (int k = 0; k < nb; ++k) {
            const int groups = std::min(ActivationBlock, cols - ActivationBlock * k) / 16;
            float block[N]{};
            int g = 0;
            for (; g + 4 <= groups; g += 4) {
                const int c0 = ActivationBlock * k + 16 * g;
                const uint8_t * blk = row + int64_t(c0 / 64) * 36;
                const auto wa = nvfp4_weights32(blk + 4, lut, m4);
                const auto wb = nvfp4_weights32(blk + 20, lut, m4);
                const auto aa = _mm256_abs_epi8(wa), ab = _mm256_abs_epi8(wb);
                const auto scales = _mm_set_ps(ue4m3_half(blk[3]), ue4m3_half(blk[2]), ue4m3_half(blk[1]), ue4m3_half(blk[0]));
                for (int j = 0; j < N; ++j) {
                    const int8_t * act = x[j]->q.data() + c0;
                    const auto xa = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(act));
                    const auto xb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(act + 32));
                    const auto pa = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(xa, wa)), ones);
                    const auto pb = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(xb, wb)), ones);
                    const auto h = _mm256_hadd_epi32(pa, pb);
                    const auto sums = _mm256_hadd_epi32(h, h);
                    const auto ordered = _mm_unpacklo_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
                    alignas(16) float terms[4];
                    _mm_store_ps(terms, _mm_mul_ps(scales, _mm_cvtepi32_ps(ordered)));
                    for (float term : terms) block[j] += term;
                }
            }
            for (; g < groups; g += 2) {  // groups g, g + 1 share a 64-weight block (g even)
                const int c0 = ActivationBlock * k + 16 * g;
                const uint8_t * blk = row + int64_t(c0 / 64) * 36;
                const int sub = (c0 / 16) % 4;
                const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 4 + 8 * sub));
                const __m128i lo = _mm_and_si128(qb, m4), hi = _mm_and_si128(_mm_srli_epi16(qb, 4), m4);
                const __m128i a = _mm_shuffle_epi8(lut, _mm_unpacklo_epi64(lo, hi)), b = _mm_shuffle_epi8(lut, _mm_unpackhi_epi64(lo, hi));
                const __m256i w = _mm256_set_m128i(b, a);
                const __m256i abs_w = _mm256_sign_epi8(w, w);
                const float scale0 = ue4m3_half(blk[sub]), scale1 = ue4m3_half(blk[sub + 1]);
                for (int j = 0; j < N; ++j) {
                    const auto xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j]->q.data() + c0));
                    const auto p = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(xv, w)), ones);
                    const auto h = _mm256_hadd_epi32(p, p);
                    const auto sums = _mm256_hadd_epi32(h, h);
                    block[j] += scale0 * float(_mm_cvtsi128_si32(_mm256_castsi256_si128(sums)));
                    block[j] += scale1 * float(_mm_cvtsi128_si32(_mm256_extracti128_si256(sums, 1)));
                }
            }
            for (int j = 0; j < N; ++j) sum[j] += x[j]->d[size_t(k)] * block[j];
        }
        for (int j = 0; j < N; ++j) y[j][r - r0] = sum[j];
    }
}
__attribute__((target("avx2"))) inline __m256i mxfp4_weights32(const uint8_t * codes, __m128i lut, __m128i mask) {
    const auto q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes));
    const auto lo = _mm_and_si128(q, mask), hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
    return _mm256_set_m128i(_mm_shuffle_epi8(lut, hi), _mm_shuffle_epi8(lut, lo));
}
__attribute__((target("avx2"))) inline __m128i hsum4_epi32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    const __m256i h01 = _mm256_hadd_epi32(p0, p1);
    const __m256i h23 = _mm256_hadd_epi32(p2, p3);
    const __m256i h = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}
template <bool Split>
__attribute__((target("avx2"), always_inline)) inline void mxfp4_eval4_row(
        const uint8_t * row, const uint8_t * arow, int b,
        __m256i xv0, __m256i xv1, __m256i xv2, __m256i xv3,
        __m128 xd4, __m128i lut, __m128i m4, __m256i ones, float & sum) {
    constexpr int kBlkBytes = Split ? 16 : 17;
    constexpr int kCodeOff = Split ? 0 : 1;
    const auto w0 = mxfp4_weights32(row + int64_t(b + 0) * kBlkBytes + kCodeOff, lut, m4);
    const auto w1 = mxfp4_weights32(row + int64_t(b + 1) * kBlkBytes + kCodeOff, lut, m4);
    const auto w2 = mxfp4_weights32(row + int64_t(b + 2) * kBlkBytes + kCodeOff, lut, m4);
    const auto w3 = mxfp4_weights32(row + int64_t(b + 3) * kBlkBytes + kCodeOff, lut, m4);
    const auto p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(xv0, w0)), ones);
    const auto p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(xv1, w1)), ones);
    const auto p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(xv2, w2)), ones);
    const auto p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(xv3, w3)), ones);
    const __m128i dots = hsum4_epi32(p0, p1, p2, p3);
    const __m128 d4 = _mm_set_ps(
        mxfp4_scales[Split ? arow[b + 3] : row[int64_t(b + 3) * 17]],
        mxfp4_scales[Split ? arow[b + 2] : row[int64_t(b + 2) * 17]],
        mxfp4_scales[Split ? arow[b + 1] : row[int64_t(b + 1) * 17]],
        mxfp4_scales[Split ? arow[b + 0] : row[int64_t(b + 0) * 17]]);
    alignas(16) float terms[4];
    _mm_store_ps(terms, _mm_mul_ps(_mm_mul_ps(d4, xd4), _mm_cvtepi32_ps(dots)));
    sum += terms[0];
    sum += terms[1];
    sum += terms[2];
    sum += terms[3];
}
template <int N, bool Split>
__attribute__((target("avx2"))) void mxfp4_rows_avx2(const uint8_t * W, const uint8_t * aux, int cols, const Xq * const * x, int r0, int r1, float * const * y) {
    const int blocks = cols / 32;
    const int64_t rb = int64_t(blocks) * (Split ? 16 : 17);
    const int d_shift = x[0]->block == 32 ? 0 : 3;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kNvfp4Codes)), m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    constexpr int kBlkBytes = Split ? 16 : 17;
    constexpr int kCodeOff = Split ? 0 : 1;
    int r = r0;
    if constexpr (N == 1) {
        const int8_t * xq = x[0]->q.data();
        const float * xd = x[0]->d.data();
        for (; r + 2 <= r1; r += 2) {
            const uint8_t * row0 = W + int64_t(r) * rb;
            const uint8_t * row1 = row0 + rb;
            const uint8_t * arow0 = Split ? (aux + int64_t(r) * blocks) : nullptr;
            const uint8_t * arow1 = Split ? (arow0 + blocks) : nullptr;
            float sum0 = 0.f, sum1 = 0.f;
            int b = 0;
            for (; b + 4 <= blocks; b += 4) {
                const auto xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + (b + 0) * 32));
                const auto xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + (b + 1) * 32));
                const auto xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + (b + 2) * 32));
                const auto xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + (b + 3) * 32));
                const __m128 xd4 = _mm_set_ps(xd[size_t((b + 3) >> d_shift)], xd[size_t((b + 2) >> d_shift)],
                                              xd[size_t((b + 1) >> d_shift)], xd[size_t((b + 0) >> d_shift)]);
                mxfp4_eval4_row<Split>(row0, arow0, b, xv0, xv1, xv2, xv3, xd4, lut, m4, ones, sum0);
                mxfp4_eval4_row<Split>(row1, arow1, b, xv0, xv1, xv2, xv3, xd4, lut, m4, ones, sum1);
            }
            for (; b < blocks; ++b) {
                const auto xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + b * 32));
                const float xscale = xd[size_t(b >> d_shift)];
                const auto w0 = mxfp4_weights32(row0 + int64_t(b) * kBlkBytes + kCodeOff, lut, m4);
                const auto w1 = mxfp4_weights32(row1 + int64_t(b) * kBlkBytes + kCodeOff, lut, m4);
                const auto p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(xv, w0)), ones);
                const auto p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(xv, w1)), ones);
                sum0 += (mxfp4_scales[Split ? arow0[b] : row0[int64_t(b) * 17]] * xscale) * float(hsum_epi32(p0));
                sum1 += (mxfp4_scales[Split ? arow1[b] : row1[int64_t(b) * 17]] * xscale) * float(hsum_epi32(p1));
            }
            y[0][r - r0] = sum0;
            y[0][r + 1 - r0] = sum1;
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * row = W + int64_t(r) * rb;
        const uint8_t * arow = Split ? (aux + int64_t(r) * blocks) : nullptr;
        float sum[N]{};
        int b = 0;
        for (; b + 4 <= blocks; b += 4) {
            const auto w0 = mxfp4_weights32(row + int64_t(b + 0) * kBlkBytes + kCodeOff, lut, m4);
            const auto w1 = mxfp4_weights32(row + int64_t(b + 1) * kBlkBytes + kCodeOff, lut, m4);
            const auto w2 = mxfp4_weights32(row + int64_t(b + 2) * kBlkBytes + kCodeOff, lut, m4);
            const auto w3 = mxfp4_weights32(row + int64_t(b + 3) * kBlkBytes + kCodeOff, lut, m4);
            const auto a0 = _mm256_abs_epi8(w0), a1 = _mm256_abs_epi8(w1);
            const auto a2 = _mm256_abs_epi8(w2), a3 = _mm256_abs_epi8(w3);
            const __m128 d4 = _mm_set_ps(
                mxfp4_scales[Split ? arow[b + 3] : row[int64_t(b + 3) * 17]],
                mxfp4_scales[Split ? arow[b + 2] : row[int64_t(b + 2) * 17]],
                mxfp4_scales[Split ? arow[b + 1] : row[int64_t(b + 1) * 17]],
                mxfp4_scales[Split ? arow[b + 0] : row[int64_t(b + 0) * 17]]);
            for (int j = 0; j < N; ++j) {
                const int8_t * xq = x[j]->q.data() + b * 32;
                const float * xd = x[j]->d.data();
                const auto p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + 0)), w0)), ones);
                const auto p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + 32)), w1)), ones);
                const auto p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(a2, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + 64)), w2)), ones);
                const auto p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(a3, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + 96)), w3)), ones);
                const __m128i dots = hsum4_epi32(p0, p1, p2, p3);
                const __m128 xd4 = _mm_set_ps(xd[size_t((b + 3) >> d_shift)], xd[size_t((b + 2) >> d_shift)],
                                              xd[size_t((b + 1) >> d_shift)], xd[size_t((b + 0) >> d_shift)]);
                alignas(16) float terms[4];
                _mm_store_ps(terms, _mm_mul_ps(_mm_mul_ps(d4, xd4), _mm_cvtepi32_ps(dots)));
                sum[j] += terms[0];
                sum[j] += terms[1];
                sum[j] += terms[2];
                sum[j] += terms[3];
            }
        }
        for (; b < blocks; ++b) {
            const uint8_t * codes = row + int64_t(b) * kBlkBytes + kCodeOff;
            const auto w = mxfp4_weights32(codes, lut, m4);
            const auto abs_w = _mm256_abs_epi8(w);
            const float d = mxfp4_scales[Split ? arow[b] : row[int64_t(b) * 17]];
            const size_t xdi = size_t(b >> d_shift);
            for (int j = 0; j < N; ++j) {
                const auto xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j]->q.data() + b * 32));
                const auto p = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(xv, w)), ones);
                sum[j] += (d * x[j]->d[xdi]) * float(hsum_epi32(p));
            }
        }
        for (int j = 0; j < N; ++j) y[j][r - r0] = sum[j];
    }
}
template<int N, int ActivationBlock, bool Split>
__attribute__((target("avx2,fma,f16c"))) void q8_rows_avx2(const uint8_t * W, const uint8_t * aux, int cols, const Xq * const * x, int r0, int r1, float * const * y) {
    const int blocks = cols / 32;
    const int64_t rb = int64_t(blocks) * (Split ? 32 : 34);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * arow = Split ? (aux + int64_t(r) * blocks * 2) : nullptr;
        if constexpr (Split) {
            if (q8_row_all_zero_d(arow, blocks)) {
                for (int j = 0; j < N; ++j) y[j][r - r0] = 0.f;
                continue;
            }
        }
        float sum[N]{};
        const uint8_t * row = W + int64_t(r) * rb;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t * dp = Split ? (arow + int64_t(b) * 2) : (row + int64_t(b) * 34);
            if (fp16_is_zero(dp)) continue;
            const size_t xdi = size_t(b / (ActivationBlock / 32));
            bool any_x = false;
            for (int j = 0; j < N; ++j) any_x |= (x[j]->d[xdi] != 0.f);
            if (!any_x) continue;
            const uint8_t * qs = Split ? (row + int64_t(b) * 32) : (row + int64_t(b) * 34 + 2);
            const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs));
            const auto abs_w = _mm256_sign_epi8(w, w);
            const float d = _cvtsh_ss(rd16(dp));
            for (int j = 0; j < N; ++j) {
                const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[j]->q.data() + b * 32));
                const auto products = _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(q, w));
                const int dot = hsum_epi32(_mm256_madd_epi16(products, ones));
                sum[j] += (d * x[j]->d[xdi]) * float(dot);
            }
        }
        for (int j = 0; j < N; ++j) y[j][r - r0] = sum[j];
    }
}


__attribute__((target("avx2"))) bool quantize_x_block_avx2(const float * x, int len, float & delta,
                                                           int8_t * quant, int16_t * sums, int sum_count) {
    const __m256 sign = _mm256_set1_ps(-0.f);
    __m256 maximum = _mm256_setzero_ps();
    __m256 nan_mask = _mm256_setzero_ps();
    for (int i = 0; i < len; i += 8) {
        const __m256 v = _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i));
        maximum = _mm256_max_ps(maximum, v);
        nan_mask = _mm256_or_ps(nan_mask, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
    }
    auto pair = _mm_max_ps(_mm256_castps256_ps128(maximum), _mm256_extractf128_ps(maximum, 1));
    pair = _mm_max_ps(pair, _mm_movehl_ps(pair, pair));
    pair = _mm_max_ss(pair, _mm_shuffle_ps(pair, pair, 1));
    const float amax = _mm_cvtss_f32(pair);
    if (_mm256_movemask_ps(nan_mask) != 0 || !(amax > 0.f) || !std::isfinite(amax)) {
        delta = 0.f;
        std::memset(quant, 0, size_t(len));
        std::fill(sums, sums + sum_count, int16_t{0});
        return true;
    }
    const float d = amax / 127.f;
    if (!(d > 0.f)) {
        delta = 0.f;
        std::memset(quant, 0, size_t(len));
        std::fill(sums, sums + sum_count, int16_t{0});
        return true;
    }
    if (d < std::numeric_limits<float>::min()) return false;  // subnormal scale: let scalar fallback divide in double
    delta = d;
    const __m256 inverse = _mm256_set1_ps(1.f / d);
    const __m128i ones8 = _mm_set1_epi8(1), ones16 = _mm_set1_epi16(1);
    int group = 0;
    for (; group < len / 16; ++group) {
        const auto lo = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 16 * group), inverse));
        const auto hi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 16 * group + 8), inverse));
        const auto l = _mm_packs_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
        const auto h = _mm_packs_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
        const auto q = _mm_max_epi8(_mm_packs_epi16(l, h), _mm_set1_epi8(-127));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(quant + 16 * group), q);
        auto sum = _mm_madd_epi16(_mm_maddubs_epi16(ones8, q), ones16);
        sum = _mm_hadd_epi32(sum, sum);
        sum = _mm_hadd_epi32(sum, sum);
        sums[group] = int16_t(_mm_cvtsi128_si32(sum));
    }
    std::fill(sums + group, sums + sum_count, int16_t{0});
    return true;
}

bool have_avx2() {
    static const bool v = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    return v;
}
#endif

using BlockFn = float (*)(const uint8_t *, const int8_t *, const int16_t *);
using KBlockFn = float (*)(const uint8_t *, const uint8_t *, const int8_t *, const int16_t *);
int block_bytes(uint32_t t) {  // code bytes per 256 values (NVFP4: per 256 too, 4 x 36)
    return t == kQ2K ? 84 : t == kQ3K ? 110 : t == kQ4K ? 144 : t == kQ5K ? 176 : t == kQ6K ? 210 : t == kNVFP4 ? 144 :
           t == kK4 ? 128 : t == kK5 ? 160 : t == kK6 ? 192 : 0;
}
int aux_bytes(uint32_t t) { return t == kK4 || t == kK5 ? 16 : t == kK6 ? 20 : 0; }
void matvec(BlockFn f, int bb, const uint8_t * W, int cols, const Xq & x, int r0, int r1, float * y) {
    const int nb = cols / 256;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = W + int64_t(r) * nb * bb;
        float s = 0.f;
        for (int k = 0; k < nb; ++k) {
            const float xd = x.d[size_t(k)];
            if (xd == 0.f) continue;
            s += xd * f(row + int64_t(k) * bb, x.q.data() + 256 * k, x.sum16.data() + 16 * k);
        }
        y[r - r0] = s;
    }
}
void quantize_x_block_impl(const float * xb, int len, float & delta, int8_t * quant, int16_t * sums, int sum_count) {
    if (len < 0 || sum_count < (len + 15) / 16)
        throw std::invalid_argument("cpu_kquant: invalid quantize_x_block dimensions");
    if (len == 0) {
        delta = 0.f;
        std::fill(sums, sums + sum_count, int16_t{0});
        return;
    }
#ifdef TQ_KQ_X86
    if (have_avx2() && (len % 16) == 0 && quantize_x_block_avx2(xb, len, delta, quant, sums, sum_count))
        return;
#endif
    float amax = 0.f;
    bool all_finite = true;
    for (int i = 0; i < len; ++i) {
        const float a = std::fabs(xb[i]);
        if (!std::isfinite(a)) { all_finite = false; break; }
        if (a > amax) amax = a;
    }
    if (!all_finite || !(amax > 0.f)) {
        delta = 0.f;
        std::memset(quant, 0, size_t(len));
        std::fill(sums, sums + sum_count, int16_t{0});
        return;
    }
    const float d = amax / 127.f;
    if (!(d > 0.f)) {
        delta = 0.f;
        std::memset(quant, 0, size_t(len));
        std::fill(sums, sums + sum_count, int16_t{0});
        return;
    }
    const bool normal_d = d >= std::numeric_limits<float>::min();
    const float id = normal_d ? (1.f / d) : 0.f;
    delta = d;
    for (int g = 0; g < sum_count; ++g) {
        const int base = 16 * g;
        if (base >= len) { sums[g] = 0; continue; }
        const int n = std::min(16, len - base);
        int s = 0;
        for (int i = 0; i < n; ++i) {
            const int v = normal_d ? int(std::lrintf(xb[base + i] * id))
                                   : int(std::lrint(double(xb[base + i]) / double(d)));
            quant[base + i] = int8_t(std::clamp(v, -127, 127));
            s += quant[base + i];
        }
        sums[g] = int16_t(s);
    }
}
}  // namespace

void quantize_x_prepare(Xq & out, int cols, int block, bool pack_mxfp4) {
    if (cols < 0 || (block != 32 && block != 256))
        throw std::invalid_argument("unsupported expert activation block");
    const int nb = (cols + block - 1) / block;
    const int sum_count = block / 16;
    out.block = block;
    out.cols = cols;
    out.q.resize(size_t(cols));
    out.d.resize(size_t(nb));
    out.sum16.resize(size_t(nb) * size_t(sum_count));
    out.qk.clear();
    if (pack_mxfp4 && block == 32 && cols > 0 && (cols & 63) == 0) {
        const size_t half = size_t(cols >> 1);
        out.mx_slo.resize(half);
        out.mx_shi.resize(half);
        out.mx_alo.resize(half);
        out.mx_ahi.resize(half);
    } else {
        out.mx_slo.clear();
        out.mx_shi.clear();
        out.mx_alo.clear();
        out.mx_ahi.clear();
    }
}

void quantize_x_range(const float * x, int col0, int len, Xq & out) {
    if (out.block != 32 && out.block != 256)
        throw std::invalid_argument("unsupported expert activation block");
    if (col0 < 0 || len < 0 || (col0 % out.block) != 0 || col0 > out.cols || len > out.cols - col0)
        throw std::invalid_argument("cpu_kquant: invalid quantize_x_range bounds");
    if (len == 0) return;
    if (!x) throw std::invalid_argument("cpu_kquant: null activation pointer");
    if (!out.mx_slo.empty() && (out.block != 32 || (col0 & 63) != 0 || (len & 63) != 0))
        throw std::invalid_argument("cpu_kquant: MXFP4 packed range requires 64-col alignment");
    const int block = out.block;
    const int sum_count = block / 16;
    const int k0 = col0 / block;
    const int nb = (len + block - 1) / block;
    for (int i = 0; i < nb; ++i) {
        const int k = k0 + i;
        const int off = i * block;
        const int blen = std::min(block, len - off);
        quantize_x_block_impl(x + off, blen, out.d[size_t(k)],
                              out.q.data() + size_t(col0 + off),
                              out.sum16.data() + size_t(k) * size_t(sum_count), sum_count);
    }
    if (!out.mx_slo.empty()) {
        const int8_t * q = out.q.data();
        const int b0 = col0 >> 5;
        const int b1 = (col0 + len) >> 5;
        for (int b = b0; b < b1; b += 2) {
            const int8_t * p0 = q + b * 32;
            const int8_t * p1 = p0 + 32;
            const int dst = b * 16;
            for (int i = 0; i < 16; ++i) {
                const int8_t v0l = p0[i], v0h = p0[16 + i];
                const int8_t v1l = p1[i], v1h = p1[16 + i];
                out.mx_slo[size_t(dst + i)] = v0l;
                out.mx_slo[size_t(dst + 16 + i)] = v1l;
                out.mx_shi[size_t(dst + i)] = v0h;
                out.mx_shi[size_t(dst + 16 + i)] = v1h;
                out.mx_alo[size_t(dst + i)] = uint8_t(v0l < 0 ? -int(v0l) : int(v0l));
                out.mx_alo[size_t(dst + 16 + i)] = uint8_t(v1l < 0 ? -int(v1l) : int(v1l));
                out.mx_ahi[size_t(dst + i)] = uint8_t(v0h < 0 ? -int(v0h) : int(v0h));
                out.mx_ahi[size_t(dst + 16 + i)] = uint8_t(v1h < 0 ? -int(v1h) : int(v1h));
            }
        }
    }
}

void quantize_x(const float * x, int cols, Xq & out, int block, bool fill_qk, bool pack_mxfp4) {
    quantize_x_prepare(out, cols, block, pack_mxfp4);
    quantize_x_range(x, 0, cols, out);
    if (!fill_qk || block != 256) return;
    // K order (kpack.hpp): per 64 values, byte i of each 32-value group's nibbles holds element P(i) (low) and P(i) + 4
    out.qk.resize(size_t(cols));
    for (int b = 0; b < cols / 64; ++b)
        for (int half = 0; half < 2; ++half)
            for (int i = 0; i < 16; ++i) {
                const int P = 16 * (i / 8) + 8 * ((i % 8) / 4) + i % 4;
                const int8_t * g = out.q.data() + 64 * b + 32 * half;
                out.qk[size_t(64 * b + 16 * half + i)] = g[P];
                out.qk[size_t(64 * b + 32 + 16 * half + i)] = g[P + 4];
            }
}

bool kq_supported(uint32_t type) {
    return type == kQ8 || type == kQ8e || type == kMXFP4 || type == kMxfp4Split || block_bytes(type) != 0;
}
int64_t kq_row_bytes(uint32_t type, int cols) {
    if (cols <= 0 || (cols % kq_col_align(type)) != 0) return 0;
    if (type == kQ8) return int64_t(cols / 32) * 34;
    if (type == kQ8e) return int64_t(cols / 32) * 32;
    if (type == kMXFP4) return int64_t(cols / 32) * 17;
    if (type == kMxfp4Split) return int64_t(cols / 32) * 16;
    return type == kNVFP4 ? int64_t(cols / 64) * 36 : int64_t(cols / 256) * block_bytes(type);
}
int64_t kq_aux_row_bytes(uint32_t type, int cols) {
    if (cols <= 0 || (cols % kq_col_align(type)) != 0) return 0;
    if (type == kQ8e) return int64_t(cols / 32) * 2;
    if (type == kMxfp4Split) return int64_t(cols / 32);
    return int64_t(cols / 256) * aux_bytes(type);
}

void kq_matvec_scalar(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols, const Xq & x, int r0, int r1, float * y) {
    if (type == kQ8 || type == kQ8e) {
        if (type == kQ8e && !aux) throw std::invalid_argument("Q8E weights require aux scales");
        if (type == kQ8e) (x.block == 32 ? q8_rows_scalar<32, true> : q8_rows_scalar<256, true>)(W, aux, cols, x, r0, r1, y);
        else (x.block == 32 ? q8_rows_scalar<32, false> : q8_rows_scalar<256, false>)(W, nullptr, cols, x, r0, r1, y);
        return;
    }
    if (type == kMXFP4 || type == kMxfp4Split) {
        if (type == kMxfp4Split && !aux) throw std::invalid_argument("MXFP4 split weights require aux scales");
        if (type == kMxfp4Split) mxfp4_rows_scalar<true>(W, aux, cols, x, r0, r1, y);
        else mxfp4_rows_scalar<false>(W, nullptr, cols, x, r0, r1, y);
        return;
    }
    if (type == kNVFP4) {
        (x.block == 32 ? nvfp4_rows_scalar<32> : nvfp4_rows_scalar<256>)(W, cols, x, r0, r1, y);
        return;
    }
    if (x.block != 256) throw std::invalid_argument("K-quant weights require 256-column activation blocks");
    if (aux_bytes(type)) {
        if (!aux) throw std::invalid_argument("split K-quant weights require aux headers");
        const KBlockFn f = type == kK4 ? k4_block : type == kK5 ? k5_block : k6_block;
        const int nb = cols / 256, cb = block_bytes(type), ab = aux_bytes(type);
        for (int r = r0; r < r1; ++r) {
            const uint8_t * row = W + int64_t(r) * nb * cb, * ar = aux + int64_t(r) * nb * ab;
            float s = 0.f;
            for (int k = 0; k < nb; ++k) {
                const float xd = x.d[size_t(k)];
                if (xd == 0.f) continue;
                s += xd * f(row + int64_t(k) * cb, ar + int64_t(k) * ab, x.q.data() + 256 * k, x.sum16.data() + 16 * k);
            }
            y[r - r0] = s;
        }
        return;
    }
    const BlockFn f = type == kQ2K ? q2k_block : type == kQ3K ? q3k_block : type == kQ4K ? q4k_block : type == kQ5K ? q5k_block : q6k_block;
    matvec(f, block_bytes(type), W, cols, x, r0, r1, y);
}

void kq_matvec(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols, const Xq & x, int r0, int r1, float * y) {
    if (x.block != 256 && kq_act_block(type) != 32)
        throw std::invalid_argument("K-quant weights require 256-column activation blocks");
#ifdef TQ_KQ_X86
    if (have_avx2() && (type == kQ8 || type == kQ8e)) {
        if (type == kQ8e && !aux) throw std::invalid_argument("Q8E weights require aux scales");
        const Xq * x_ptr = &x;
        if (type == kQ8e) (x.block == 32 ? q8_rows_avx2<1, 32, true> : q8_rows_avx2<1, 256, true>)(W, aux, cols, &x_ptr, r0, r1, &y);
        else (x.block == 32 ? q8_rows_avx2<1, 32, false> : q8_rows_avx2<1, 256, false>)(W, nullptr, cols, &x_ptr, r0, r1, &y);
        return;
    }
    if (have_avx2() && (type == kMXFP4 || type == kMxfp4Split)) {
        if (type == kMxfp4Split && !aux) throw std::invalid_argument("MXFP4 split weights require aux scales");
        const Xq * x_ptr = &x;
        if (type == kMxfp4Split) mxfp4_rows_avx2<1, true>(W, aux, cols, &x_ptr, r0, r1, &y);
        else mxfp4_rows_avx2<1, false>(W, nullptr, cols, &x_ptr, r0, r1, &y);
        return;
    }
    if (have_avx2() && type == kNVFP4) {
        const Xq * x_ptr = &x;
        (x.block == 32 ? nvfp4_rows_avx2<1, 32> : nvfp4_rows_avx2<1, 256>)(W, cols, &x_ptr, r0, r1, &y);
        return;
    }
    if (have_avx2()) {
        if (aux_bytes(type)) {
            if (!aux) throw std::invalid_argument("split K-quant weights require aux headers");
            (type == kK4 ? k4_rows_avx2 : type == kK5 ? k5_rows_avx2 : k6_rows_avx2)(W, aux, cols, x, r0, r1, y);
        } else {
            (type == kQ2K ? q2k_rows_avx2 : type == kQ3K ? q3k_rows_avx2 : type == kQ4K ? q4k_rows_avx2 :
             type == kQ5K ? q5k_rows_avx2 : q6k_rows_avx2)(W, cols, x, r0, r1, y);
        }
        return;
    }
#endif
    kq_matvec_scalar(type, W, aux, cols, x, r0, r1, y);
}

void kq_matmul(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols, const Xq * const * x, int m, int r0, int r1, float * const * y) {
    if (m <= 0 || r0 >= r1) return;
    for (int j = 0; j < m; ++j) {
        if (x[j]->block != x[0]->block || (x[j]->block != 256 && kq_act_block(type) != 32))
            throw std::invalid_argument("incompatible activation quant blocks in expert matmul");
    }
#ifdef TQ_KQ_X86
    if (have_avx2() && (type == kMXFP4 || type == kMxfp4Split)) {
        if (type == kMxfp4Split && !aux) throw std::invalid_argument("MXFP4 split weights require aux scales");
        auto dispatch = [&](auto split_tag) {
            constexpr bool S = decltype(split_tag)::value;
            int j = 0;
            for (; j + 6 <= m; j += 6) mxfp4_rows_avx2<6, S>(W, aux, cols, x + j, r0, r1, y + j);
            if (m - j == 5) { mxfp4_rows_avx2<5, S>(W, aux, cols, x + j, r0, r1, y + j); return; }
            if (m - j == 4) { mxfp4_rows_avx2<4, S>(W, aux, cols, x + j, r0, r1, y + j); return; }
            if (m - j == 3) { mxfp4_rows_avx2<3, S>(W, aux, cols, x + j, r0, r1, y + j); return; }
            if (m - j == 2) { mxfp4_rows_avx2<2, S>(W, aux, cols, x + j, r0, r1, y + j); return; }
            if (j < m) mxfp4_rows_avx2<1, S>(W, aux, cols, x + j, r0, r1, y + j);
        };
        if (type == kMxfp4Split) dispatch(std::true_type{});
        else dispatch(std::false_type{});
        return;
    }
    if (have_avx2() && (type == kQ8 || type == kQ8e)) {
        if (type == kQ8e && !aux) throw std::invalid_argument("Q8E weights require aux scales");
        const bool short_block = x[0]->block == 32;
        auto dispatch = [&](auto act_tag, auto split_tag) {
            constexpr int AB = decltype(act_tag)::value;
            constexpr bool S = decltype(split_tag)::value;
            int j = 0;
            for (; j + 4 <= m; j += 4) q8_rows_avx2<4, AB, S>(W, aux, cols, x + j, r0, r1, y + j);
            if (m - j == 3) { q8_rows_avx2<3, AB, S>(W, aux, cols, x + j, r0, r1, y + j); return; }
            if (m - j == 2) { q8_rows_avx2<2, AB, S>(W, aux, cols, x + j, r0, r1, y + j); return; }
            if (j < m) q8_rows_avx2<1, AB, S>(W, aux, cols, x + j, r0, r1, y + j);
        };
        if (type == kQ8e) {
            if (short_block) dispatch(std::integral_constant<int, 32>{}, std::true_type{});
            else dispatch(std::integral_constant<int, 256>{}, std::true_type{});
        } else {
            if (short_block) dispatch(std::integral_constant<int, 32>{}, std::false_type{});
            else dispatch(std::integral_constant<int, 256>{}, std::false_type{});
        }
        return;
    }
    if (have_avx2() && type == kNVFP4) {
        int j = 0;
        const bool short_block = x[0]->block == 32;
        const auto mat4 = short_block ? nvfp4_rows_avx2<4, 32> : nvfp4_rows_avx2<4, 256>;
        const auto mat2 = short_block ? nvfp4_rows_avx2<2, 32> : nvfp4_rows_avx2<2, 256>;
        const auto mat1 = short_block ? nvfp4_rows_avx2<1, 32> : nvfp4_rows_avx2<1, 256>;
        for (; j + 4 <= m; j += 4) mat4(W, cols, x + j, r0, r1, y + j);
        if (j + 2 <= m) { mat2(W, cols, x + j, r0, r1, y + j); j += 2; }
        if (j < m) mat1(W, cols, x + j, r0, r1, y + j);
        return;
    }
    if (have_avx2() && (type == kQ4K || type == kQ5K)) { q45k_rows_mm_avx2(type == kQ5K, W, cols, x, m, r0, r1, y); return; }
    if (have_avx2() && type == kQ6K) { q6k_rows_mm_avx2(W, cols, x, m, r0, r1, y); return; }
#endif
    for (int j = 0; j < m; ++j) kq_matvec(type, W, aux, cols, *x[j], r0, r1, y[j]);
}

}}  // namespace tqllm::cpu
