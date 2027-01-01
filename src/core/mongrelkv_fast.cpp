#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "mongrelkv_fast.hpp"
#include "env_flags.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#define TQ_MK_X86_64 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
#include <intrin.h>
#define TQ_MK_TARGET(isa)
#define TQ_MK_CVTSH_SS(h) _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))))
#else
#include <cpuid.h>
#include <immintrin.h>
#define TQ_MK_TARGET(isa) __attribute__((target(isa)))
#define TQ_MK_CVTSH_SS(h) _cvtsh_ss(h)
#endif
#else
#define TQ_MK_X86_64 0
#endif

namespace tqllm::mk_fast {

namespace {

inline uint16_t read_u16_le(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t read_u32_le(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint32_t read_u32_be(const uint8_t * p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

inline int8_t u8_to_i8(uint8_t b) noexcept {
    return (b < 128u) ? static_cast<int8_t>(b) : static_cast<int8_t>(static_cast<int>(b) - 256);
}

inline bool add_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool add_size(size_t a, size_t b, size_t & out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline void secure_zero(void * ptr, size_t len) noexcept {
    volatile uint8_t * p = static_cast<volatile uint8_t *>(ptr);
    for (size_t i = 0; i < len; ++i) p[i] = 0;
}

inline float f16_bits_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t fl = frac;
            while ((fl & 0x0400u) == 0u) {
                fl <<= 1u;
                ++e;
            }
            fl &= 0x03FFu;
            bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (frac << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne_unchecked(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

inline mk_status_t f32_to_bf16_finite_inline(float v, uint16_t & out) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return MK_ERR_NON_FINITE;
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    const uint16_t bits = static_cast<uint16_t>((u + rounding_bias) >> 16u);
    if ((bits & 0x7F80u) == 0x7F80u) {
        return MK_ERR_NON_FINITE;
    }
    out = bits;
    return MK_OK;
}

unsigned worker_count(size_t max_tasks, unsigned cap = 8u) noexcept {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned lim = std::min(cap, hw);
    return static_cast<unsigned>(std::min<size_t>(max_tasks, lim));
}

// ---- Runtime x86_64 ISA feature detection (immutable const queries) ----
#if TQ_MK_X86_64
struct X86Caps {
    bool pclmul_sse41 = false;
    bool shani_sse41 = false;
    bool avx2_f16c = false;
};

X86Caps detect_x86_caps() noexcept {
    X86Caps caps;
#if defined(_MSC_VER) && !defined(__clang__)
    int r0[4] = {0, 0, 0, 0};
    __cpuid(r0, 0);
    const int max_leaf = r0[0];
    if (max_leaf >= 1) {
        int r1[4] = {0, 0, 0, 0};
        __cpuid(r1, 1);
        const bool pclmul = ((r1[2] >> 1) & 1) != 0;
        const bool ssse3 = ((r1[2] >> 9) & 1) != 0;
        const bool sse41 = ((r1[2] >> 19) & 1) != 0;
        const bool osxsave = ((r1[2] >> 27) & 1) != 0;
        const bool avx = ((r1[2] >> 28) & 1) != 0;
        const bool f16c = ((r1[2] >> 29) & 1) != 0;
        caps.pclmul_sse41 = pclmul && sse41;
        if (max_leaf >= 7) {
            int r7[4] = {0, 0, 0, 0};
            __cpuidex(r7, 7, 0);
            const bool avx2 = ((r7[1] >> 5) & 1) != 0;
            const bool sha = ((r7[1] >> 29) & 1) != 0;
            caps.shani_sse41 = sha && ssse3 && sse41;
            if (osxsave && avx && avx2 && f16c && ((_xgetbv(0) & 6u) == 6u)) {
                caps.avx2_f16c = true;
            }
        }
    }
#else
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    const unsigned int max_leaf = __get_cpuid_max(0u, nullptr);
    if (max_leaf >= 1u && __get_cpuid(1u, &eax, &ebx, &ecx, &edx) != 0) {
        const bool pclmul = ((ecx >> 1u) & 1u) != 0u;
        const bool ssse3 = ((ecx >> 9u) & 1u) != 0u;
        const bool sse41 = ((ecx >> 19u) & 1u) != 0u;
        const bool f16c = ((ecx >> 29u) & 1u) != 0u;
        caps.pclmul_sse41 = pclmul && sse41;
        if (max_leaf >= 7u && __get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx) != 0) {
            const bool sha = ((ebx >> 29u) & 1u) != 0u;
            caps.shani_sse41 = sha && ssse3 && sse41;
        }
        caps.avx2_f16c = f16c && __builtin_cpu_supports("avx2");
    }
#endif
    return caps;
}

const X86Caps & x86_caps() noexcept {
    static const X86Caps caps = detect_x86_caps();
    return caps;
}
#endif

// ---- IEEE 802.3 CRC32: constexpr slicing-by-8 + x86_64 PCLMULQDQ ----

constexpr std::array<std::array<uint32_t, 256>, 8> make_crc32_tables() noexcept {
    std::array<std::array<uint32_t, 256>, 8> t{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? ((c >> 1u) ^ 0xEDB88320u) : (c >> 1u);
        }
        t[0][i] = c;
    }
    for (size_t s = 1; s < 8; ++s) {
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t prev = t[s - 1][i];
            t[s][i] = (prev >> 8u) ^ t[0][prev & 0xFFu];
        }
    }
    return t;
}

constexpr auto kCrc32Tables = make_crc32_tables();

#if TQ_MK_X86_64
TQ_MK_TARGET("pclmul,sse4.1")
uint32_t crc32_pclmul_update(uint32_t crc, const uint8_t * data, size_t len) noexcept {
    if (len < 64u) {
        return crc32_scalar_update(crc, data, len);
    }
    const uint32_t init = crc ^ 0xFFFFFFFFu;
    __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data));
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 16));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 32));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 48));
    x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128(static_cast<int>(init)));

    size_t off = 64u;
    // IEEE 802.3 reflected folding constants (Gu et al.):
    // rk12 = (k2 = x^(512-32) mod P, k1 = x^(512+32) mod P)
    const __m128i rk12 = _mm_set_epi64x(static_cast<long long>(0x1c6e41596ULL),
                                        static_cast<long long>(0x154442bd4ULL));
    while (off + 64u <= len) {
        const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + off));
        const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + off + 16));
        const __m128i m2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + off + 32));
        const __m128i m3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + off + 48));
        x0 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x0, rk12, 0x00),
                                         _mm_clmulepi64_si128(x0, rk12, 0x11)), m0);
        x1 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x1, rk12, 0x00),
                                         _mm_clmulepi64_si128(x1, rk12, 0x11)), m1);
        x2 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x2, rk12, 0x00),
                                         _mm_clmulepi64_si128(x2, rk12, 0x11)), m2);
        x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x3, rk12, 0x00),
                                         _mm_clmulepi64_si128(x3, rk12, 0x11)), m3);
        off += 64u;
    }

    // Fold 4 -> 1 (128-bit step): rk34 = (k4 = x^96 mod P, k3 = x^160 mod P)
    const __m128i rk34 = _mm_set_epi64x(static_cast<long long>(0x0ccaa009eULL),
                                        static_cast<long long>(0x1751997d0ULL));
    x1 = _mm_xor_si128(x1, _mm_xor_si128(_mm_clmulepi64_si128(x0, rk34, 0x00),
                                         _mm_clmulepi64_si128(x0, rk34, 0x11)));
    x2 = _mm_xor_si128(x2, _mm_xor_si128(_mm_clmulepi64_si128(x1, rk34, 0x00),
                                         _mm_clmulepi64_si128(x1, rk34, 0x11)));
    x3 = _mm_xor_si128(x3, _mm_xor_si128(_mm_clmulepi64_si128(x2, rk34, 0x00),
                                         _mm_clmulepi64_si128(x2, rk34, 0x11)));

    while (off + 16u <= len) {
        const __m128i m = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + off));
        x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x3, rk34, 0x00),
                                         _mm_clmulepi64_si128(x3, rk34, 0x11)), m);
        off += 16u;
    }

    // Fold 128 -> 64 bits: lo64(x3) * k4 ^ hi64(x3)
    __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x3, rk34, 0x10), _mm_srli_si128(x3, 8));
    // Fold low 32 bits of t using k6 = x^64 mod P = 0x163cd6124
    const __m128i k6 = _mm_set_epi64x(0LL, static_cast<long long>(0x163cd6124ULL));
    const __m128i lo32_mask = _mm_set_epi32(0, 0, 0, -1);
    t = _mm_xor_si128(_mm_srli_si128(t, 4), _mm_clmulepi64_si128(_mm_and_si128(t, lo32_mask), k6, 0x00));

    // Barrett reduction of reflected 64-bit t mod P: u_ref = 0x1f7011641, P_ref = 0x1db710641
    const __m128i barrett = _mm_set_epi64x(static_cast<long long>(0x1db710641ULL),
                                           static_cast<long long>(0x1f7011641ULL));
    const __m128i q = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(t, lo32_mask), barrett, 0x00), lo32_mask);
    const __m128i r = _mm_xor_si128(t, _mm_clmulepi64_si128(q, barrett, 0x10));
    uint32_t out = static_cast<uint32_t>(_mm_extract_epi32(r, 1)) ^ 0xFFFFFFFFu;
    if (off < len) {
        out = crc32_scalar_update(out, data + off, len - off);
    }
    return out;
}
#endif

// ---- FIPS 180-4 SHA-256: portable scalar + x86_64 SHA-NI ----

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

void sha256_compress_scalar(uint32_t state[8], const uint8_t * data, size_t n_blocks) noexcept {
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t * p = data + blk * 64u;
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = read_u32_be(p + i * 4);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t x = w[i - 15];
            const uint32_t y = w[i - 2];
            const uint32_t s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3u);
            const uint32_t s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

#if TQ_MK_X86_64
TQ_MK_TARGET("sha,sse4.1")
void sha256_compress_shani(uint32_t state[8], const uint8_t * data, size_t n_blocks) noexcept {
    const __m128i shuf_mask = _mm_set_epi64x(
        static_cast<long long>(0x0c0d0e0f08090a0bULL),
        static_cast<long long>(0x0405060700010203ULL));

    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(state));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(state + 4));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);        // [C, D, A, B]
    state1 = _mm_shuffle_epi32(state1, 0x1B);  // [E, F, G, H]
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);  // [A, B, E, F]
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);       // [C, D, G, H]

    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t * p = data + blk * 64u;
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 0)), shuf_mask);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16)), shuf_mask);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 32)), shuf_mask);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 48)), shuf_mask);

#define TQ_MK_SHANI_ROUNDS4(m, k_off)                                                                     \
    do {                                                                                                  \
        const __m128i kv_ = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kSha256K + (k_off)));       \
        __m128i wk_ = _mm_add_epi32((m), kv_);                                                            \
        state1 = _mm_sha256rnds2_epu32(state1, state0, wk_);                                              \
        wk_ = _mm_shuffle_epi32(wk_, 0x0E);                                                               \
        state0 = _mm_sha256rnds2_epu32(state0, state1, wk_);                                              \
    } while (0)
#define TQ_MK_SHANI_SCHED(m0, m1, m2, m3)                                                                 \
    do {                                                                                                  \
        (m0) = _mm_sha256msg1_epu32((m0), (m1));                                                          \
        (m0) = _mm_add_epi32((m0), _mm_alignr_epi8((m3), (m2), 4));                                       \
        (m0) = _mm_sha256msg2_epu32((m0), (m3));                                                          \
    } while (0)

        TQ_MK_SHANI_ROUNDS4(msg0, 0);
        TQ_MK_SHANI_ROUNDS4(msg1, 4);
        TQ_MK_SHANI_ROUNDS4(msg2, 8);
        TQ_MK_SHANI_ROUNDS4(msg3, 12);

        TQ_MK_SHANI_SCHED(msg0, msg1, msg2, msg3); TQ_MK_SHANI_ROUNDS4(msg0, 16);
        TQ_MK_SHANI_SCHED(msg1, msg2, msg3, msg0); TQ_MK_SHANI_ROUNDS4(msg1, 20);
        TQ_MK_SHANI_SCHED(msg2, msg3, msg0, msg1); TQ_MK_SHANI_ROUNDS4(msg2, 24);
        TQ_MK_SHANI_SCHED(msg3, msg0, msg1, msg2); TQ_MK_SHANI_ROUNDS4(msg3, 28);

        TQ_MK_SHANI_SCHED(msg0, msg1, msg2, msg3); TQ_MK_SHANI_ROUNDS4(msg0, 32);
        TQ_MK_SHANI_SCHED(msg1, msg2, msg3, msg0); TQ_MK_SHANI_ROUNDS4(msg1, 36);
        TQ_MK_SHANI_SCHED(msg2, msg3, msg0, msg1); TQ_MK_SHANI_ROUNDS4(msg2, 40);
        TQ_MK_SHANI_SCHED(msg3, msg0, msg1, msg2); TQ_MK_SHANI_ROUNDS4(msg3, 44);

        TQ_MK_SHANI_SCHED(msg0, msg1, msg2, msg3); TQ_MK_SHANI_ROUNDS4(msg0, 48);
        TQ_MK_SHANI_SCHED(msg1, msg2, msg3, msg0); TQ_MK_SHANI_ROUNDS4(msg1, 52);
        TQ_MK_SHANI_SCHED(msg2, msg3, msg0, msg1); TQ_MK_SHANI_ROUNDS4(msg2, 56);
        TQ_MK_SHANI_SCHED(msg3, msg0, msg1, msg2); TQ_MK_SHANI_ROUNDS4(msg3, 60);

#undef TQ_MK_SHANI_SCHED
#undef TQ_MK_SHANI_ROUNDS4

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);     // [F, E, B, A]
    state1 = _mm_shuffle_epi32(state1, 0xB1);  // [D, C, H, G]
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);       // [D, C, B, A]
    state1 = _mm_alignr_epi8(state1, tmp, 8);          // [H, G, F, E]
    _mm_storeu_si128(reinterpret_cast<__m128i *>(state), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(state + 4), state1);
}
#endif

void sha256_compress(uint32_t state[8], const uint8_t * data, size_t n_blocks) noexcept {
#if TQ_MK_X86_64
    if (x86_caps().shani_sse41) {
        sha256_compress_shani(state, data, n_blocks);
        return;
    }
#endif
    sha256_compress_scalar(state, data, n_blocks);
}

// ---- MKKV framing helpers (100% parity with canonical mk_mkkv_parse) ----

uint16_t mkkv_quant_group_size(mk_mkkv_quant_t q) noexcept {
    return (q == MK_MKKV_QUANT_BF16) ? 0u : MK_MKKV_GROUP_SIZE;
}

mk_status_t mkkv_quant_from_v1_u8(uint8_t v, mk_mkkv_quant_t & out) noexcept {
    if (v == 0u) { out = MK_MKKV_QUANT_BF16; return MK_OK; }
    if (v == 1u) { out = MK_MKKV_QUANT_INT8_G32; return MK_OK; }
    if (v == 2u) { out = MK_MKKV_QUANT_INT4_G32; return MK_OK; }
    return MK_ERR_BAD_QUANT;
}

mk_status_t mkkv_quant_from_v2_u8(uint8_t v, mk_mkkv_quant_t & out) noexcept {
    if (v == 1u) { out = MK_MKKV_QUANT_BF16; return MK_OK; }
    if (v == 2u) { out = MK_MKKV_QUANT_INT8_G32; return MK_OK; }
    if (v == 3u) { out = MK_MKKV_QUANT_INT4_G32; return MK_OK; }
    return MK_ERR_BAD_QUANT;
}

mk_status_t mkkv_expected_layer_lens(
    mk_mkkv_quant_t quant, uint32_t n_tokens, uint16_t n_kv_heads, uint16_t head_dim,
    size_t max_blob_bytes,
    size_t & out_n_el, size_t & out_data_len, size_t & out_scales_len) noexcept {
    uint64_t tmp = 0u, n_el = 0u;
    if (n_tokens == 0u || n_kv_heads == 0u || head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mul_u64(n_tokens, n_kv_heads, tmp) ||
        !mul_u64(tmp, head_dim, n_el) ||
        n_el > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return MK_ERR_OVERFLOW;
    }
    out_n_el = static_cast<size_t>(n_el);
    if (quant == MK_MKKV_QUANT_BF16) {
        uint64_t dlen = 0u;
        if (!mul_u64(n_el, 2u, dlen) || dlen > static_cast<uint64_t>(max_blob_bytes)) {
            return MK_ERR_SIZE_LIMIT;
        }
        out_data_len = static_cast<size_t>(dlen);
        out_scales_len = 0u;
        return MK_OK;
    }
    if ((head_dim % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        uint64_t slen = 0u;
        if (!mul_u64(n_el / 32u, 2u, slen) ||
            n_el > static_cast<uint64_t>(max_blob_bytes) ||
            slen > static_cast<uint64_t>(max_blob_bytes)) {
            return MK_ERR_SIZE_LIMIT;
        }
        out_data_len = static_cast<size_t>(n_el);
        out_scales_len = static_cast<size_t>(slen);
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        uint64_t slen = 0u;
        const uint64_t dlen = n_el / 2u;
        if ((n_el % 2u) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        if (!mul_u64(n_el / 32u, 2u, slen) ||
            dlen > static_cast<uint64_t>(max_blob_bytes) ||
            slen > static_cast<uint64_t>(max_blob_bytes)) {
            return MK_ERR_SIZE_LIMIT;
        }
        out_data_len = static_cast<size_t>(dlen);
        out_scales_len = static_cast<size_t>(slen);
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

// ---- Vectorized finite validators ----

mk_status_t bf16_validate_range_scalar(const uint8_t * data, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        const uint16_t bits = read_u16_le(data + i * 2u);
        if ((bits & 0x7F80u) == 0x7F80u) {
            return MK_ERR_NON_FINITE;
        }
    }
    return MK_OK;
}

mk_status_t f16_validate_range_scalar(const uint8_t * data, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        const uint16_t bits = read_u16_le(data + i * 2u);
        if ((bits & 0x7C00u) == 0x7C00u) {
            return MK_ERR_NON_FINITE;
        }
    }
    return MK_OK;
}

mk_status_t int8_validate_groups_scalar(
    const uint8_t * data, const uint8_t * scales_f16, size_t g_begin, size_t g_end) noexcept {
    for (size_t g = g_begin; g < g_end; ++g) {
        const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
        if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        if ((s_bits & 0x8000u) != 0u) return MK_ERR_BAD_QUANT;
        const uint8_t * gp = data + g * 32u;
        for (size_t j = 0; j < 32u; ++j) {
            if (gp[j] == 0x80u) return MK_ERR_BAD_QUANT;
            if (s_bits == 0u && gp[j] != 0u) return MK_ERR_BAD_QUANT;
        }
    }
    return MK_OK;
}

#if TQ_MK_X86_64
TQ_MK_TARGET("avx2")
mk_status_t u16_mask_validate_range_avx2(const uint8_t * data, size_t n_elems, uint16_t exp_mask) noexcept {
    const __m256i vmask = _mm256_set1_epi16(static_cast<short>(exp_mask));
    size_t i = 0u;
    while (i + 64u <= n_elems) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + (i + 0u) * 2u));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + (i + 16u) * 2u));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + (i + 32u) * 2u));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + (i + 48u) * 2u));
        const __m256i b0 = _mm256_cmpeq_epi16(_mm256_and_si256(v0, vmask), vmask);
        const __m256i b1 = _mm256_cmpeq_epi16(_mm256_and_si256(v1, vmask), vmask);
        const __m256i b2 = _mm256_cmpeq_epi16(_mm256_and_si256(v2, vmask), vmask);
        const __m256i b3 = _mm256_cmpeq_epi16(_mm256_and_si256(v3, vmask), vmask);
        const __m256i any = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
        if (!_mm256_testz_si256(any, any)) {
            return MK_ERR_NON_FINITE;
        }
        i += 64u;
    }
    while (i + 16u <= n_elems) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + i * 2u));
        const __m256i bad = _mm256_cmpeq_epi16(_mm256_and_si256(v, vmask), vmask);
        if (!_mm256_testz_si256(bad, bad)) {
            return MK_ERR_NON_FINITE;
        }
        i += 16u;
    }
    for (; i < n_elems; ++i) {
        if ((read_u16_le(data + i * 2u) & exp_mask) == exp_mask) {
            return MK_ERR_NON_FINITE;
        }
    }
    return MK_OK;
}

TQ_MK_TARGET("avx2")
mk_status_t int8_validate_groups_avx2(
    const uint8_t * data, const uint8_t * scales_f16, size_t g_begin, size_t g_end) noexcept {
    const __m256i vmin = _mm256_set1_epi8(static_cast<char>(0x80u));
    for (size_t g = g_begin; g < g_end; ++g) {
        const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
        if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        if ((s_bits & 0x8000u) != 0u) return MK_ERR_BAD_QUANT;
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + g * 32u));
        const __m256i eq_min = _mm256_cmpeq_epi8(v, vmin);
        if (!_mm256_testz_si256(eq_min, eq_min)) return MK_ERR_BAD_QUANT;
        if (s_bits == 0u && !_mm256_testz_si256(v, v)) return MK_ERR_BAD_QUANT;
    }
    return MK_OK;
}
#endif

mk_status_t validate_bf16_range(const uint8_t * data, size_t n_elems) noexcept {
#if TQ_MK_X86_64
    if (x86_caps().avx2_f16c) {
        return u16_mask_validate_range_avx2(data, n_elems, 0x7F80u);
    }
#endif
    return bf16_validate_range_scalar(data, n_elems);
}

mk_status_t validate_f16_range(const uint8_t * data, size_t n_elems) noexcept {
#if TQ_MK_X86_64
    if (x86_caps().avx2_f16c) {
        return u16_mask_validate_range_avx2(data, n_elems, 0x7C00u);
    }
#endif
    return f16_validate_range_scalar(data, n_elems);
}

mk_status_t validate_int8_groups(
    const uint8_t * data, const uint8_t * scales_f16, size_t g_begin, size_t g_end) noexcept {
#if TQ_MK_X86_64
    if (x86_caps().avx2_f16c) {
        return int8_validate_groups_avx2(data, scales_f16, g_begin, g_end);
    }
#endif
    return int8_validate_groups_scalar(data, scales_f16, g_begin, g_end);
}

// ---- Direct-to-BF16 dequantization kernels (scalar + AVX2+F16C) ----

mk_status_t dequant_int8_groups_to_bf16_scalar(
    const uint8_t * data, const uint8_t * scales_f16,
    size_t g_begin, size_t g_end, uint16_t * out_bf16) noexcept {
    for (size_t g = g_begin; g < g_end; ++g) {
        const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
        if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        if ((s_bits & 0x8000u) != 0u) return MK_ERR_BAD_QUANT;
        const float scale = f16_bits_to_f32_scalar(s_bits);
        const uint8_t * gp = data + g * 32u;
        uint16_t * dst = out_bf16 + g * 32u;
        for (size_t j = 0; j < 32u; ++j) {
            const int8_t q = u8_to_i8(gp[j]);
            if (q == INT8_MIN) return MK_ERR_BAD_QUANT;
            if (s_bits == 0u && q != 0) return MK_ERR_BAD_QUANT;
            dst[j] = f32_to_bf16_rne_unchecked(static_cast<float>(q) * scale);
        }
    }
    return MK_OK;
}

mk_status_t dequant_int4_groups_to_bf16_scalar(
    const uint8_t * data, const uint8_t * scales_f16,
    size_t g_begin, size_t g_end, uint16_t * out_bf16) noexcept {
    for (size_t g = g_begin; g < g_end; ++g) {
        const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
        if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        const float scale = f16_bits_to_f32_scalar(s_bits);
        const uint8_t * gp = data + g * 16u;
        uint16_t * dst = out_bf16 + g * 32u;
        for (size_t b = 0; b < 16u; ++b) {
            const uint8_t packed = gp[b];
            const int lo = static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
            const int hi = static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0);
            dst[b * 2u + 0u] = f32_to_bf16_rne_unchecked(static_cast<float>(lo) * scale);
            dst[b * 2u + 1u] = f32_to_bf16_rne_unchecked(static_cast<float>(hi) * scale);
        }
    }
    return MK_OK;
}

mk_status_t dequant_f16_to_bf16_scalar(
    const uint8_t * data, size_t e_begin, size_t e_end, uint16_t * out_bf16) noexcept {
    for (size_t i = e_begin; i < e_end; ++i) {
        const uint16_t bits = read_u16_le(data + i * 2u);
        if ((bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        out_bf16[i] = f32_to_bf16_rne_unchecked(f16_bits_to_f32_scalar(bits));
    }
    return MK_OK;
}

mk_status_t dequant_q8_0_to_bf16_scalar(
    const uint8_t * data, size_t b_begin, size_t b_end, uint16_t * out_bf16) noexcept {
    for (size_t b = b_begin; b < b_end; ++b) {
        const uint8_t * bp = data + b * 34u;
        const uint16_t s_bits = read_u16_le(bp);
        if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        const float scale = f16_bits_to_f32_scalar(s_bits);
        uint16_t * dst = out_bf16 + b * 32u;
        for (size_t j = 0; j < 32u; ++j) {
            const int8_t q = u8_to_i8(bp[2u + j]);
            dst[j] = f32_to_bf16_rne_unchecked(static_cast<float>(q) * scale);
        }
    }
    return MK_OK;
}

#if TQ_MK_X86_64
TQ_MK_TARGET("avx2")
inline __m256i pack_f32x16_to_bf16_rne(__m256 a, __m256 b, __m256i v7fff, __m256i vone) noexcept {
    const __m256i ua = _mm256_castps_si256(a);
    const __m256i ub = _mm256_castps_si256(b);
    const __m256i ba = _mm256_srli_epi32(
        _mm256_add_epi32(ua, _mm256_add_epi32(v7fff, _mm256_and_si256(_mm256_srli_epi32(ua, 16), vone))), 16);
    const __m256i bb = _mm256_srli_epi32(
        _mm256_add_epi32(ub, _mm256_add_epi32(v7fff, _mm256_and_si256(_mm256_srli_epi32(ub, 16), vone))), 16);
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(ba, bb), 0xD8);
}

TQ_MK_TARGET("avx2")
inline void store_i8x32_scaled_bf16(
    __m128i lo16, __m128i hi16, __m256 vs, __m256i v7fff, __m256i vone, uint16_t * dst) noexcept {
    const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vs);
    const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vs);
    const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vs);
    const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vs);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), pack_f32x16_to_bf16_rne(f0, f1, v7fff, vone));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 16), pack_f32x16_to_bf16_rne(f2, f3, v7fff, vone));
}

TQ_MK_TARGET("avx2,f16c")
mk_status_t dequant_int8_groups_to_bf16_avx2(
    const uint8_t * data, const uint8_t * scales_f16,
    size_t g_begin, size_t g_end, uint16_t * out_bf16) noexcept {
    const __m256i vmin = _mm256_set1_epi8(static_cast<char>(0x80u));
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i vone = _mm256_set1_epi32(1);
    for (size_t g = g_begin; g < g_end; ++g) {
        const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
        if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        if ((s_bits & 0x8000u) != 0u) return MK_ERR_BAD_QUANT;
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + g * 32u));
        const __m256i eq_min = _mm256_cmpeq_epi8(v, vmin);
        if (!_mm256_testz_si256(eq_min, eq_min)) return MK_ERR_BAD_QUANT;
        if (s_bits == 0u && !_mm256_testz_si256(v, v)) return MK_ERR_BAD_QUANT;
        const __m256 vs = _mm256_set1_ps(TQ_MK_CVTSH_SS(s_bits));
        store_i8x32_scaled_bf16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1),
                                vs, v7fff, vone, out_bf16 + g * 32u);
    }
    return MK_OK;
}

TQ_MK_TARGET("avx2,f16c")
mk_status_t dequant_int4_groups_to_bf16_avx2(
    const uint8_t * data, const uint8_t * scales_f16,
    size_t g_begin, size_t g_end, uint16_t * out_bf16) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias08 = _mm_set1_epi8(0x08);
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i vone = _mm256_set1_epi32(1);
    for (size_t g = g_begin; g < g_end; ++g) {
        const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
        if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        const __m256 vs = _mm256_set1_ps(TQ_MK_CVTSH_SS(s_bits));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + g * 16u));

        // Sign-extend 4-bit two's-complement nibbles into signed int8 in [-8, 7]: (nib ^ 8) - 8.
        const __m128i lo_s = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(packed, mask0f), bias08), bias08);
        const __m128i hi_s = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(_mm_srli_epi16(packed, 4), mask0f), bias08), bias08);
        store_i8x32_scaled_bf16(_mm_unpacklo_epi8(lo_s, hi_s), _mm_unpackhi_epi8(lo_s, hi_s),
                                vs, v7fff, vone, out_bf16 + g * 32u);
    }
    return MK_OK;
}

TQ_MK_TARGET("avx2,f16c")
mk_status_t dequant_f16_to_bf16_avx2(
    const uint8_t * data, size_t e_begin, size_t e_end, uint16_t * out_bf16) noexcept {
    const __m256i v7c00 = _mm256_set1_epi16(0x7C00);
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i vone = _mm256_set1_epi32(1);
    size_t i = e_begin;
    while (i + 16u <= e_end) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + i * 2u));
        const __m256i bad = _mm256_cmpeq_epi16(_mm256_and_si256(h, v7c00), v7c00);
        if (!_mm256_testz_si256(bad, bad)) return MK_ERR_NON_FINITE;
        const __m256 f0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h));
        const __m256 f1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out_bf16 + i), pack_f32x16_to_bf16_rne(f0, f1, v7fff, vone));
        i += 16u;
    }
    return dequant_f16_to_bf16_scalar(data, i, e_end, out_bf16);
}

TQ_MK_TARGET("avx2,f16c")
mk_status_t dequant_q8_0_to_bf16_avx2(
    const uint8_t * data, size_t b_begin, size_t b_end, uint16_t * out_bf16) noexcept {
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i vone = _mm256_set1_epi32(1);
    for (size_t b = b_begin; b < b_end; ++b) {
        const uint8_t * bp = data + b * 34u;
        const uint16_t s_bits = read_u16_le(bp);
        if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        const __m256 vs = _mm256_set1_ps(TQ_MK_CVTSH_SS(s_bits));
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 2u));
        store_i8x32_scaled_bf16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1),
                                vs, v7fff, vone, out_bf16 + b * 32u);
    }
    return MK_OK;
}

TQ_MK_TARGET("avx2")
mk_status_t f32_to_bf16_checked_avx2(const float * src, size_t n_elems, uint16_t * dst) noexcept {
    const __m256i vexp32 = _mm256_set1_epi32(0x7F800000);
    const __m256i vexp16 = _mm256_set1_epi16(0x7F80);
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i vone = _mm256_set1_epi32(1);
    size_t i = 0u;
    while (i + 16u <= n_elems) {
        const __m256i u0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        const __m256i u1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i + 8u));
        const __m256i bad0 = _mm256_cmpeq_epi32(_mm256_and_si256(u0, vexp32), vexp32);
        const __m256i bad1 = _mm256_cmpeq_epi32(_mm256_and_si256(u1, vexp32), vexp32);
        const __m256i bad_in = _mm256_or_si256(bad0, bad1);
        if (!_mm256_testz_si256(bad_in, bad_in)) return MK_ERR_NON_FINITE;

        const __m256i bf = pack_f32x16_to_bf16_rne(_mm256_castsi256_ps(u0), _mm256_castsi256_ps(u1), v7fff, vone);
        const __m256i bad_out = _mm256_cmpeq_epi16(_mm256_and_si256(bf, vexp16), vexp16);
        if (!_mm256_testz_si256(bad_out, bad_out)) return MK_ERR_NON_FINITE;

        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), bf);
        i += 16u;
    }
    for (; i < n_elems; ++i) {
        const mk_status_t st = f32_to_bf16_finite_inline(src[i], dst[i]);
        if (st != MK_OK) return st;
    }
    return MK_OK;
}
#endif

struct JoinAll {
    std::vector<std::thread> & threads;
    ~JoinAll() noexcept {
        for (auto & t : threads) {
            if (t.joinable()) t.join();
        }
    }
};

template <typename Fn>
mk_status_t run_parallel_indexed(
    size_t n_jobs, unsigned max_threads, Fn && job_fn, size_t * out_failed_idx = nullptr) noexcept {
    if (out_failed_idx) *out_failed_idx = 0u;
    if (n_jobs == 0u) return MK_OK;

    auto run_one = [&](size_t idx) noexcept -> mk_status_t {
        try {
            return job_fn(idx);
        } catch (const std::bad_alloc &) {
            return MK_ERR_ALLOC;
        } catch (...) {
            return MK_ERR_ALLOC;
        }
    };

    const unsigned n_threads = (max_threads > 1u) ? worker_count(n_jobs, max_threads) : 1u;
    if (n_threads <= 1u) {
        for (size_t i = 0; i < n_jobs; ++i) {
            const mk_status_t st = run_one(i);
            if (st != MK_OK) {
                if (out_failed_idx) *out_failed_idx = i;
                return st;
            }
        }
        return MK_OK;
    }

    std::vector<mk_status_t> statuses;
    try {
        statuses.assign(n_jobs, MK_OK);
    } catch (...) {
        return MK_ERR_ALLOC;
    }

    auto run_lane = [&](unsigned lane, unsigned stride) noexcept {
        for (size_t i = lane; i < n_jobs; i += stride) {
            statuses[i] = run_one(i);
        }
    };

    {
        std::vector<std::thread> workers;
        JoinAll joiner{workers};
        try {
            workers.reserve(n_threads - 1u);
        } catch (...) {
            // Fall through: emplace_back either grows or falls back inline below.
        }
        unsigned first_inline_lane = n_threads;
        for (unsigned t = 1u; t < n_threads; ++t) {
            try {
                workers.emplace_back([&, t, n_threads]() noexcept { run_lane(t, n_threads); });
            } catch (...) {
                first_inline_lane = t;
                break;
            }
        }
        run_lane(0u, n_threads);
        for (unsigned t = first_inline_lane; t < n_threads; ++t) {
            run_lane(t, n_threads);
        }
    }

    for (size_t i = 0; i < n_jobs; ++i) {
        if (statuses[i] != MK_OK) {
            if (out_failed_idx) *out_failed_idx = i;
            return statuses[i];
        }
    }
    return MK_OK;
}

template <typename Fn>
mk_status_t run_parallel_ranges(
    size_t total_items, size_t min_parallel_items, bool allow_parallel, Fn && fn) noexcept {
    if (total_items == 0u) return MK_OK;
    const unsigned n_chunks = (allow_parallel && total_items >= min_parallel_items)
                                  ? worker_count(total_items / std::max<size_t>(1u, min_parallel_items / 4u), 8u)
                                  : 1u;
    if (n_chunks <= 1u) {
        try {
            return fn(0u, total_items);
        } catch (const std::bad_alloc &) {
            return MK_ERR_ALLOC;
        } catch (...) {
            return MK_ERR_ALLOC;
        }
    }
    const size_t chunk = (total_items + n_chunks - 1u) / n_chunks;
    return run_parallel_indexed(n_chunks, n_chunks, [&](size_t t) -> mk_status_t {
        const size_t beg = std::min(total_items, t * chunk);
        const size_t end = std::min(total_items, beg + chunk);
        return (beg < end) ? fn(beg, end) : MK_OK;
    });
}

}  // namespace

uint32_t crc32_scalar_update(uint32_t crc, const uint8_t * data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    uint32_t c = crc ^ 0xFFFFFFFFu;
    size_t i = 0u;
    while (i + 8u <= len) {
        const uint32_t lo = read_u32_le(data + i) ^ c;
        const uint32_t hi = read_u32_le(data + i + 4u);
        c = kCrc32Tables[7][lo & 0xFFu] ^
            kCrc32Tables[6][(lo >> 8u) & 0xFFu] ^
            kCrc32Tables[5][(lo >> 16u) & 0xFFu] ^
            kCrc32Tables[4][lo >> 24u] ^
            kCrc32Tables[3][hi & 0xFFu] ^
            kCrc32Tables[2][(hi >> 8u) & 0xFFu] ^
            kCrc32Tables[1][(hi >> 16u) & 0xFFu] ^
            kCrc32Tables[0][hi >> 24u];
        i += 8u;
    }
    while (i < len) {
        c = (c >> 8u) ^ kCrc32Tables[0][(c ^ data[i]) & 0xFFu];
        ++i;
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t crc32_update(uint32_t crc, const uint8_t * data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
#if TQ_MK_X86_64
    if (len >= 64u && x86_caps().pclmul_sse41) {
        return crc32_pclmul_update(crc, data, len);
    }
#endif
    return crc32_scalar_update(crc, data, len);
}

uint32_t crc32(const uint8_t * data, size_t len) noexcept {
    return crc32_update(0u, data, len);
}

Sha256::Sha256() noexcept
    : state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
      total_bits_(0u),
      buf_{},
      buf_len_(0u) {}

void Sha256::update(const uint8_t * data, size_t len) noexcept {
    if (!data || len == 0u) return;
    total_bits_ += static_cast<uint64_t>(len) * 8u;
    size_t off = 0u;
    if (buf_len_ > 0u) {
        const size_t need = 64u - buf_len_;
        const size_t take = std::min(len, need);
        std::memcpy(buf_ + buf_len_, data, take);
        buf_len_ += take;
        off += take;
        if (buf_len_ == 64u) {
            sha256_compress(state_, buf_, 1u);
            buf_len_ = 0u;
        }
    }
    const size_t full_blocks = (len - off) / 64u;
    if (full_blocks > 0u) {
        sha256_compress(state_, data + off, full_blocks);
        off += full_blocks * 64u;
    }
    if (off < len) {
        buf_len_ = len - off;
        std::memcpy(buf_, data + off, buf_len_);
    }
}

void Sha256::final(uint8_t out_digest[MK_SHA256_BYTES]) noexcept {
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56u) {
        std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
        sha256_compress(state_, buf_, 1u);
        buf_len_ = 0u;
    }
    std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
    for (unsigned i = 0u; i < 8u; ++i) {
        buf_[56u + i] = static_cast<uint8_t>((total_bits_ >> ((7u - i) * 8u)) & 0xFFu);
    }
    sha256_compress(state_, buf_, 1u);
    for (unsigned i = 0u; i < 8u; ++i) {
        out_digest[i * 4u + 0u] = static_cast<uint8_t>((state_[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = static_cast<uint8_t>((state_[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = static_cast<uint8_t>((state_[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
    secure_zero(this, sizeof(*this));
}

void sha256(const uint8_t * data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) noexcept {
    Sha256 ctx;
    ctx.update(data, len);
    ctx.final(out_digest);
}

void sha256_scalar(const uint8_t * data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) noexcept {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t buf_len = 0u;
    if (data && len > 0u) {
        const size_t full_blocks = len / 64u;
        if (full_blocks > 0u) sha256_compress_scalar(state, data, full_blocks);
        buf_len = len - full_blocks * 64u;
        if (buf_len > 0u) std::memcpy(buf, data + full_blocks * 64u, buf_len);
    }
    buf[buf_len++] = 0x80u;
    if (buf_len > 56u) {
        std::memset(buf + buf_len, 0, 64u - buf_len);
        sha256_compress_scalar(state, buf, 1u);
        buf_len = 0u;
    }
    std::memset(buf + buf_len, 0, 56u - buf_len);
    const uint64_t total_bits = static_cast<uint64_t>(len) * 8u;
    for (unsigned i = 0u; i < 8u; ++i) {
        buf[56u + i] = static_cast<uint8_t>((total_bits >> ((7u - i) * 8u)) & 0xFFu);
    }
    sha256_compress_scalar(state, buf, 1u);
    for (unsigned i = 0u; i < 8u; ++i) {
        out_digest[i * 4u + 0u] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
    secure_zero(state, sizeof(state));
    secure_zero(buf, sizeof(buf));
}

std::string bytes_to_hex(const uint8_t * bytes, size_t len) {
    static constexpr char kHex[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    std::string out(len * 2u, '\0');
    for (size_t i = 0; i < len; ++i) {
        out[i * 2u + 0u] = kHex[(bytes[i] >> 4u) & 0x0Fu];
        out[i * 2u + 1u] = kHex[bytes[i] & 0x0Fu];
    }
    return out;
}

std::string sha256_hex(const uint8_t * data, size_t len) {
    uint8_t digest[MK_SHA256_BYTES];
    sha256(data, len, digest);
    return bytes_to_hex(digest, MK_SHA256_BYTES);
}

void crc32_and_sha256(
    const uint8_t * data, size_t len,
    uint32_t & out_crc32,
    uint8_t out_sha256[MK_SHA256_BYTES]) {
    if (len >= (2u << 20)) {
        uint32_t crc_val = 0u;
        std::thread crc_thread;
        struct JoinOne {
            std::thread & t;
            ~JoinOne() noexcept { if (t.joinable()) t.join(); }
        } joiner{crc_thread};
        bool spawned = false;
        try {
            crc_thread = std::thread([&]() noexcept { crc_val = crc32(data, len); });
            spawned = true;
        } catch (...) {
            spawned = false;
        }
        sha256(data, len, out_sha256);
        if (spawned) {
            crc_thread.join();
            out_crc32 = crc_val;
        } else {
            out_crc32 = crc32(data, len);
        }
        return;
    }
    out_crc32 = crc32(data, len);
    sha256(data, len, out_sha256);
}

mk_status_t mkkv_parse_headers(
    const uint8_t * data, size_t len, int strict_bolt_geometry, MkkvParsedPage & out,
    size_t max_blob_bytes, size_t max_decoded_bytes, MongrelKvLimitInfo * out_limit_info) {
    out = MkkvParsedPage{};
    if (out_limit_info) *out_limit_info = MongrelKvLimitInfo{};
    if (!data) return MK_ERR_INVALID_ARG;

    size_t eff_blob = 0u;
    size_t eff_decoded = 0u;
    if (const mk_status_t lst = mk_resolve_max_page_bytes(&eff_blob); lst != MK_OK) return lst;
    if (const mk_status_t lst = mk_resolve_max_decoded_bytes(&eff_decoded); lst != MK_OK) return lst;
    if (max_blob_bytes > 0u) {
        if (max_blob_bytes > MK_HARD_MAX_PAGE_BYTES) return MK_ERR_SIZE_LIMIT;
        eff_blob = max_blob_bytes;
    }
    if (max_decoded_bytes > 0u) {
        if (max_decoded_bytes > MK_HARD_MAX_DECODED_BYTES) return MK_ERR_SIZE_LIMIT;
        eff_decoded = max_decoded_bytes;
    }

    if (len > eff_blob) {
        if (out_limit_info) {
            out_limit_info->required_bytes = static_cast<uint64_t>(len);
            out_limit_info->limit_bytes = static_cast<uint64_t>(eff_blob);
            out_limit_info->blob_exceeded = true;
        }
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_MKKV_HEADER_BYTES) return MK_ERR_TRUNCATED;
    if (std::memcmp(data, "MKKV", 4u) != 0) return MK_ERR_BAD_MAGIC;

    const uint16_t version = read_u16_le(data + 4u);
    const uint8_t scope_byte = data[6u];
    const uint8_t quant_byte = data[7u];
    const uint16_t group_size = read_u16_le(data + 8u);
    const uint16_t n_kv_heads = read_u16_le(data + 10u);
    const uint32_t n_tokens = read_u32_le(data + 12u);
    const uint16_t n_layers = read_u16_le(data + 16u);
    const uint16_t flags = read_u16_le(data + 18u);

    if (flags != 0u) return MK_ERR_BAD_FLAGS;
    if (scope_byte > static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL)) return MK_ERR_BAD_HEADER;

    const auto scope = static_cast<mk_mkkv_scope_t>(scope_byte);
    const bool is_generic = (scope == MK_SCOPE_GENERIC_GLOBAL);
    const uint16_t * exp_layers = nullptr;
    size_t exp_count = 0u;
    mk_status_t st = MK_OK;
    if (is_generic) {
        if (strict_bolt_geometry) return MK_ERR_BAD_HEADER;
        if (n_tokens == 0u || n_kv_heads == 0u ||
            n_layers == 0u || static_cast<size_t>(n_layers) > MK_MKKV_MAX_GENERIC_LAYERS) {
            return MK_ERR_BAD_HEADER;
        }
        exp_count = static_cast<size_t>(n_layers);
    } else {
        st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
        if (st != MK_OK) return st;
        if (n_tokens == 0u || n_kv_heads == 0u || static_cast<size_t>(n_layers) != exp_count) {
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
            return MK_ERR_BAD_HEADER;
        }
    }

    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    if (version == MK_MKKV_VERSION_V1) {
        st = mkkv_quant_from_v1_u8(quant_byte, page_quant);
        if (st != MK_OK) return st;
        if (group_size != mkkv_quant_group_size(page_quant)) return MK_ERR_BAD_HEADER;
    } else if (version == MK_MKKV_VERSION_V2) {
        if (quant_byte != MK_MKKV_QUANT_MIXED_V2) return MK_ERR_BAD_QUANT;
        if (group_size != 0u) return MK_ERR_BAD_HEADER;
    } else {
        return MK_ERR_UNSUPPORTED_VERSION;
    }

    std::vector<MkkvParsedLayer> layers;
    try {
        layers.resize(exp_count);
    } catch (...) {
        return MK_ERR_ALLOC;
    }
    size_t pos = MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    const size_t desc_bytes = (version == MK_MKKV_VERSION_V1)
                                  ? MK_MKKV_V1_LAYER_DESC_BYTES
                                  : MK_MKKV_V2_LAYER_DESC_BYTES;

    auto fail_truncated_or_limit = [&]() -> mk_status_t {
        if (expanded_fp32_bytes > static_cast<uint64_t>(eff_decoded)) {
            if (out_limit_info) {
                out_limit_info->required_bytes = expanded_fp32_bytes;
                out_limit_info->limit_bytes = static_cast<uint64_t>(eff_decoded);
                out_limit_info->decoded_exceeded = true;
            }
            return MK_ERR_SIZE_LIMIT;
        }
        return MK_ERR_TRUNCATED;
    };

    uint16_t prev_lid = 0u;
    for (size_t i = 0; i < exp_count; ++i) {
        size_t desc_end = 0u;
        if (!add_size(pos, desc_bytes, desc_end) || desc_end > len) return fail_truncated_or_limit();
        const uint8_t * d = data + pos;
        pos = desc_end;

        const uint16_t lid = read_u16_le(d + 0u);
        const uint16_t head_dim = read_u16_le(d + 2u);
        if (is_generic) {
            if (i > 0u && lid <= prev_lid) return MK_ERR_BAD_HEADER;
            prev_lid = lid;
        } else if (lid != exp_layers[i]) {
            return MK_ERR_BAD_HEADER;
        }

        uint8_t is_global = 0u;
        mk_mkkv_quant_t lq = page_quant;
        uint32_t k_len = 0u, v_len = 0u, ks_len = 0u, vs_len = 0u;
        if (version == MK_MKKV_VERSION_V1) {
            if (d[4u] > 1u) return MK_ERR_BAD_HEADER;
            if (d[5u] != 0u) return MK_ERR_BAD_FLAGS;
            is_global = d[4u];
            k_len = read_u32_le(d + 6u);
            v_len = read_u32_le(d + 10u);
            ks_len = read_u32_le(d + 14u);
            vs_len = read_u32_le(d + 18u);
        } else {
            st = mkkv_quant_from_v2_u8(d[4u], lq);
            if (st != MK_OK) return st;
            if (static_cast<uint16_t>(d[5u]) != mkkv_quant_group_size(lq)) return MK_ERR_BAD_HEADER;
            if (d[6u] != 0u || d[7u] != 0u) return MK_ERR_BAD_FLAGS;
            is_global = is_generic ? 1u : static_cast<uint8_t>(mk_mkkv_is_global_layer(lid));
            k_len = read_u32_le(d + 8u);
            v_len = read_u32_le(d + 12u);
            ks_len = read_u32_le(d + 16u);
            vs_len = read_u32_le(d + 20u);
        }

        if (static_cast<int>(is_global) != (is_generic ? 1 : mk_mkkv_is_global_layer(lid))) return MK_ERR_BAD_HEADER;
        if (strict_bolt_geometry) {
            const uint16_t exp_hd = is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (head_dim != exp_hd) return MK_ERR_BAD_HEADER;
        }

        size_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
        st = mkkv_expected_layer_lens(lq, n_tokens, n_kv_heads, head_dim, eff_blob, n_el, exp_dlen, exp_slen);
        if (st != MK_OK) return st;
        if (static_cast<size_t>(k_len) != exp_dlen || static_cast<size_t>(v_len) != exp_dlen ||
            static_cast<size_t>(ks_len) != exp_slen || static_cast<size_t>(vs_len) != exp_slen) {
            return MK_ERR_BAD_HEADER;
        }

        uint64_t layer_fp32 = 0u;
        if (!mul_u64(static_cast<uint64_t>(n_el), 8u, layer_fp32) ||
            !add_u64(expanded_fp32_bytes, layer_fp32, expanded_fp32_bytes)) {
            return MK_ERR_OVERFLOW;
        }

        auto & lv = layers[i];
        lv.layer_id = lid;
        lv.head_dim = head_dim;
        lv.is_global = is_global;
        lv.quant = lq;
        lv.n_elems = n_el;

        size_t end_off = 0u;
        if (!add_size(pos, exp_dlen, end_off) || end_off > len) return fail_truncated_or_limit();
        lv.k_data = data + pos;
        lv.k_data_len = exp_dlen;
        pos = end_off;

        if (!add_size(pos, exp_dlen, end_off) || end_off > len) return fail_truncated_or_limit();
        lv.v_data = data + pos;
        lv.v_data_len = exp_dlen;
        pos = end_off;

        if (!add_size(pos, exp_slen, end_off) || end_off > len) return fail_truncated_or_limit();
        lv.k_scales_f16 = (exp_slen > 0u) ? (data + pos) : nullptr;
        lv.k_scales_len = exp_slen;
        pos = end_off;

        if (!add_size(pos, exp_slen, end_off) || end_off > len) return fail_truncated_or_limit();
        lv.v_scales_f16 = (exp_slen > 0u) ? (data + pos) : nullptr;
        lv.v_scales_len = exp_slen;
        pos = end_off;
    }

    if (expanded_fp32_bytes > static_cast<uint64_t>(eff_decoded)) {
        if (out_limit_info) {
            out_limit_info->required_bytes = expanded_fp32_bytes;
            out_limit_info->limit_bytes = static_cast<uint64_t>(eff_decoded);
            out_limit_info->decoded_exceeded = true;
        }
        return MK_ERR_SIZE_LIMIT;
    }
    if (pos != len) return MK_ERR_TRAILING_BYTES;

    out.version = version;
    out.scope = scope;
    out.page_quant = page_quant;
    out.group_size = group_size;
    out.n_kv_heads = n_kv_heads;
    out.n_tokens = n_tokens;
    out.n_layers = n_layers;
    out.is_mixed_v2 = (version == MK_MKKV_VERSION_V2) ? 1u : 0u;
    out.layers = std::move(layers);
    return MK_OK;
}

mk_status_t mkkv_validate_finite_tensor(
    const uint8_t * data, size_t data_len,
    const uint8_t * scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant,
    bool allow_parallel) {
    if (quant == MK_MKKV_QUANT_BF16) {
        if ((data_len & 1u) != 0u || scales_len != 0u) return MK_ERR_BAD_HEADER;
        const size_t n_elems = data_len / 2u;
        return run_parallel_ranges(n_elems, 1u << 20, allow_parallel,
                                   [data](size_t beg, size_t end) {
                                       return validate_bf16_range(data + beg * 2u, end - beg);
                                   });
    }
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        const size_t n_groups = scales_len / 2u;
        if (scales_len != n_groups * 2u || data_len != n_groups * 32u) return MK_ERR_BAD_HEADER;
        return run_parallel_ranges(n_groups, 1u << 16, allow_parallel,
                                   [data, scales_f16](size_t beg, size_t end) {
                                       return validate_int8_groups(data, scales_f16, beg, end);
                                   });
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        if ((scales_len & 1u) != 0u) return MK_ERR_BAD_HEADER;
        const size_t n_groups = scales_len / 2u;
        if (data_len != n_groups * 16u) return MK_ERR_BAD_HEADER;
        return run_parallel_ranges(n_groups, 1u << 20, allow_parallel,
                                   [scales_f16](size_t beg, size_t end) {
                                       return validate_f16_range(scales_f16 + beg * 2u, end - beg);
                                   });
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t mkkv_parse_and_validate(
    const uint8_t * data, size_t len, int strict_bolt_geometry, MkkvParsedPage & out,
    size_t max_blob_bytes, size_t max_decoded_bytes, MongrelKvLimitInfo * out_limit_info) {
    mk_status_t st = mkkv_parse_headers(
        data, len, strict_bolt_geometry, out, max_blob_bytes, max_decoded_bytes, out_limit_info);
    if (st != MK_OK) return st;

    const size_t n_planes = out.layers.size() * 2u;
    if (n_planes == 0u) return MK_OK;

    // Parallelize across K/V planes when total payload >= 2 MiB; preserve deterministic layer/plane order on error.
    const bool par_planes = (len >= (2u << 20)) && (n_planes >= 2u);
    st = run_parallel_indexed(
        n_planes, par_planes ? 8u : 1u,
        [&](size_t p) -> mk_status_t {
            const auto & lv = out.layers[p / 2u];
            if ((p & 1u) == 0u) {
                return mkkv_validate_finite_tensor(
                    lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, lv.quant, !par_planes);
            }
            return mkkv_validate_finite_tensor(
                lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, lv.quant, !par_planes);
        });
    if (st != MK_OK) {
        out = MkkvParsedPage{};
        return st;
    }
    return MK_OK;
}

mk_status_t f32_to_bf16_checked(const float * src, size_t n_elems, uint16_t * dst) {
    if (n_elems == 0u) return MK_OK;
    if (!src || !dst) return MK_ERR_INVALID_ARG;
#if TQ_MK_X86_64
    if (x86_caps().avx2_f16c) {
        return f32_to_bf16_checked_avx2(src, n_elems, dst);
    }
#endif
    for (size_t i = 0; i < n_elems; ++i) {
        const mk_status_t st = f32_to_bf16_finite_inline(src[i], dst[i]);
        if (st != MK_OK) return st;
    }
    return MK_OK;
}

mk_status_t mkkv_dequant_to_bf16_scalar(
    const uint8_t * data, size_t data_len,
    const uint8_t * scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elems,
    uint16_t * out_bf16) {
    if (!out_bf16 || (!data && data_len > 0u) || (!scales_f16 && scales_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    if (quant == MK_MKKV_QUANT_BF16) {
        if (n_elems > std::numeric_limits<size_t>::max() / 2u) return MK_ERR_OVERFLOW;
        if (data_len != n_elems * 2u || scales_len != 0u) return MK_ERR_BAD_HEADER;
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(data + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) return MK_ERR_NON_FINITE;
            out_bf16[i] = bits;
        }
        return MK_OK;
    }
    if ((n_elems % 32u) != 0u) return MK_ERR_BAD_HEADER;
    const size_t n_groups = n_elems / 32u;
    const size_t exp_scales = n_groups * 2u;
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        if (data_len != n_elems || scales_len != exp_scales) return MK_ERR_BAD_HEADER;
        return dequant_int8_groups_to_bf16_scalar(data, scales_f16, 0u, n_groups, out_bf16);
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        if (data_len != n_elems / 2u || scales_len != exp_scales) return MK_ERR_BAD_HEADER;
        return dequant_int4_groups_to_bf16_scalar(data, scales_f16, 0u, n_groups, out_bf16);
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t mkkv_dequant_to_bf16(
    const uint8_t * data, size_t data_len,
    const uint8_t * scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elems,
    uint16_t * out_bf16,
    bool allow_parallel) {
    if (!out_bf16 || (!data && data_len > 0u) || (!scales_f16 && scales_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    if (quant == MK_MKKV_QUANT_BF16) {
        if (n_elems > std::numeric_limits<size_t>::max() / 2u) return MK_ERR_OVERFLOW;
        if (data_len != n_elems * 2u || scales_len != 0u) return MK_ERR_BAD_HEADER;
        return run_parallel_ranges(n_elems, 1u << 19, allow_parallel,
                                   [data, out_bf16](size_t beg, size_t end) -> mk_status_t {
                                       const mk_status_t st = validate_bf16_range(data + beg * 2u, end - beg);
                                       if (st != MK_OK) return st;
                                       if constexpr (std::endian::native == std::endian::little) {
                                           std::memcpy(out_bf16 + beg, data + beg * 2u, (end - beg) * 2u);
                                       } else {
                                           for (size_t i = beg; i < end; ++i) {
                                               out_bf16[i] = read_u16_le(data + i * 2u);
                                           }
                                       }
                                       return MK_OK;
                                   });
    }
    if ((n_elems % 32u) != 0u) return MK_ERR_BAD_HEADER;
    const size_t n_groups = n_elems / 32u;
    const size_t exp_scales = n_groups * 2u;

    if (quant == MK_MKKV_QUANT_INT8_G32) {
        if (data_len != n_elems || scales_len != exp_scales) return MK_ERR_BAD_HEADER;
        return run_parallel_ranges(n_groups, 1u << 14, allow_parallel,
                                   [data, scales_f16, out_bf16](size_t beg, size_t end) {
#if TQ_MK_X86_64
                                       if (x86_caps().avx2_f16c) {
                                           return dequant_int8_groups_to_bf16_avx2(data, scales_f16, beg, end, out_bf16);
                                       }
#endif
                                       return dequant_int8_groups_to_bf16_scalar(data, scales_f16, beg, end, out_bf16);
                                   });
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        if (data_len != n_elems / 2u || scales_len != exp_scales) return MK_ERR_BAD_HEADER;
        return run_parallel_ranges(n_groups, 1u << 14, allow_parallel,
                                   [data, scales_f16, out_bf16](size_t beg, size_t end) {
#if TQ_MK_X86_64
                                       if (x86_caps().avx2_f16c) {
                                           return dequant_int4_groups_to_bf16_avx2(data, scales_f16, beg, end, out_bf16);
                                       }
#endif
                                       return dequant_int4_groups_to_bf16_scalar(data, scales_f16, beg, end, out_bf16);
                                   });
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t mkkv_dequant_slice_to_f32(
    const uint8_t * data, size_t data_len,
    const uint8_t * scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t elem_offset, size_t n_elems,
    float * out_f32) {
    if (n_elems == 0u) return MK_OK;
    if (!out_f32 || (!data && data_len > 0u) || (!scales_f16 && scales_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    size_t elem_end = 0u;
    if (!add_size(elem_offset, n_elems, elem_end)) return MK_ERR_OVERFLOW;

    if (quant == MK_MKKV_QUANT_BF16) {
        if (elem_end > data_len / 2u || scales_len != 0u) return MK_ERR_BAD_HEADER;
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(data + (elem_offset + i) * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) return MK_ERR_NON_FINITE;
            const uint32_t u = static_cast<uint32_t>(bits) << 16u;
            std::memcpy(&out_f32[i], &u, sizeof(float));
        }
        return MK_OK;
    }
    if ((elem_offset % 32u) != 0u || (n_elems % 32u) != 0u) return MK_ERR_BAD_HEADER;
    const size_t g_begin = elem_offset / 32u;
    const size_t g_count = n_elems / 32u;
    const size_t g_end = g_begin + g_count;
    if (g_end > scales_len / 2u) return MK_ERR_BAD_HEADER;

    if (quant == MK_MKKV_QUANT_INT8_G32) {
        if (elem_end > data_len) return MK_ERR_BAD_HEADER;
        for (size_t g = 0; g < g_count; ++g) {
            const size_t gi = g_begin + g;
            const uint16_t s_bits = read_u16_le(scales_f16 + gi * 2u);
            if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
            if ((s_bits & 0x8000u) != 0u) return MK_ERR_BAD_QUANT;
            const float scale = f16_bits_to_f32_scalar(s_bits);
            const uint8_t * gp = data + gi * 32u;
            float * dst = out_f32 + g * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = u8_to_i8(gp[j]);
                if (q == INT8_MIN) return MK_ERR_BAD_QUANT;
                if (s_bits == 0u && q != 0) return MK_ERR_BAD_QUANT;
                dst[j] = static_cast<float>(q) * scale;
            }
        }
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        if (elem_end / 2u > data_len) return MK_ERR_BAD_HEADER;
        for (size_t g = 0; g < g_count; ++g) {
            const size_t gi = g_begin + g;
            const uint16_t s_bits = read_u16_le(scales_f16 + gi * 2u);
            if ((s_bits & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
            const float scale = f16_bits_to_f32_scalar(s_bits);
            const uint8_t * gp = data + gi * 16u;
            float * dst = out_f32 + g * 32u;
            for (size_t b = 0; b < 16u; ++b) {
                const uint8_t packed = gp[b];
                const int lo = static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
                const int hi = static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0);
                dst[b * 2u + 0u] = static_cast<float>(lo) * scale;
                dst[b * 2u + 1u] = static_cast<float>(hi) * scale;
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t mkkv_rebase_chunked_to_bf16(
    const MkkvParsedLayer & lv,
    size_t n_vecs,
    int64_t delta_pos,
    const mk_rope_params_t & rope_params,
    uint16_t * out_bf16) {
    if (!out_bf16) return MK_ERR_INVALID_ARG;
    try {
        constexpr size_t kChunkVecs = 256u;
        std::vector<float> tmp(std::min(n_vecs, kChunkVecs) * static_cast<size_t>(lv.head_dim));
        for (size_t v0 = 0; v0 < n_vecs; v0 += kChunkVecs) {
            const size_t chunk_vecs = std::min(kChunkVecs, n_vecs - v0);
            const size_t elem_off = v0 * static_cast<size_t>(lv.head_dim);
            const size_t chunk_el = chunk_vecs * static_cast<size_t>(lv.head_dim);
            mk_status_t st = mkkv_dequant_slice_to_f32(
                lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, lv.quant, elem_off, chunk_el, tmp.data());
            if (st != MK_OK) return st;
            st = mk_rope_rebase_keys_f32_checked(tmp.data(), chunk_el, chunk_vecs, delta_pos, &rope_params);
            if (st != MK_OK) return st;
            st = f32_to_bf16_checked(tmp.data(), chunk_el, out_bf16 + elem_off);
            if (st != MK_OK) return st;
        }
        return MK_OK;
    } catch (const std::bad_alloc &) {
        return MK_ERR_ALLOC;
    } catch (...) {
        return MK_ERR_ALLOC;
    }
}

mk_status_t mkkv_stage_planes_bf16_direct(
    const std::vector<MkkvDirectPlaneTarget> & targets,
    size_t wire_len,
    size_t n_vecs,
    int64_t delta_pos,
    size_t & out_failed_idx) {
    out_failed_idx = 0u;
    const size_t n_planes = targets.size();
    if (n_planes == 0u) return MK_OK;
    const bool par_planes = (wire_len >= (1u << 20)) && (n_planes >= 2u);
    return run_parallel_indexed(
        n_planes, par_planes ? 8u : 1u,
        [&](size_t p) -> mk_status_t {
            const auto & tgt = targets[p];
            const auto & lv = *tgt.layer;
            const uint8_t * raw_data = tgt.is_k ? lv.k_data : lv.v_data;
            const size_t raw_dlen = tgt.is_k ? lv.k_data_len : lv.v_data_len;
            const uint8_t * raw_scales = tgt.is_k ? lv.k_scales_f16 : lv.v_scales_f16;
            const size_t raw_slen = tgt.is_k ? lv.k_scales_len : lv.v_scales_len;

            if (tgt.is_k && delta_pos != 0 && tgt.rope_params) {
                tgt.dst_vec->resize(lv.n_elems);
                return mkkv_rebase_chunked_to_bf16(lv, n_vecs, delta_pos, *tgt.rope_params, tgt.dst_vec->data());
            }
            if (lv.quant == MK_MKKV_QUANT_BF16 && std::endian::native == std::endian::little) {
                const mk_status_t st = mkkv_validate_finite_tensor(
                    raw_data, raw_dlen, raw_scales, raw_slen, lv.quant, !par_planes);
                if (st == MK_OK) {
                    *tgt.dst_view = raw_data;
                    *tgt.dst_view_elems = lv.n_elems;
                }
                return st;
            }
            tgt.dst_vec->resize(lv.n_elems);
            return mkkv_dequant_to_bf16(
                raw_data, raw_dlen, raw_scales, raw_slen, lv.quant, lv.n_elems, tgt.dst_vec->data(), !par_planes);
        },
        &out_failed_idx);
}

mk_status_t hybrid_kv_dequant_to_bf16(
    const uint8_t * data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    uint16_t * out_bf16,
    bool allow_parallel) {
    if ((!data && data_len > 0u) || head_dim == 0u) return MK_ERR_INVALID_ARG;
    uint64_t tmp = 0u, n_el64 = 0u;
    if (!mul_u64(n_pos, n_kv_heads, tmp) ||
        !mul_u64(tmp, head_dim, n_el64) ||
        n_el64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return MK_ERR_OVERFLOW;
    }
    const size_t n_elems = static_cast<size_t>(n_el64);
    if (n_elems > 0u && !out_bf16) return MK_ERR_INVALID_ARG;
    if (kv_type == MK_HYBRID_KV_F16) {
        uint64_t exp_bytes = 0u;
        if (!mul_u64(n_el64, 2u, exp_bytes) || exp_bytes > static_cast<uint64_t>(MK_HARD_MAX_PAGE_BYTES)) {
            return MK_ERR_SIZE_LIMIT;
        }
        if (data_len != static_cast<size_t>(exp_bytes)) return MK_ERR_BAD_HEADER;
        return run_parallel_ranges(n_elems, 1u << 19, allow_parallel,
                                   [data, out_bf16](size_t beg, size_t end) {
#if TQ_MK_X86_64
                                       if (x86_caps().avx2_f16c) {
                                           return dequant_f16_to_bf16_avx2(data, beg, end, out_bf16);
                                       }
#endif
                                       return dequant_f16_to_bf16_scalar(data, beg, end, out_bf16);
                                   });
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0u) return MK_ERR_BAD_HEADER;
        const size_t n_blocks = n_elems / 32u;
        uint64_t exp_bytes = 0u;
        if (!mul_u64(static_cast<uint64_t>(n_blocks), 34u, exp_bytes) ||
            exp_bytes > static_cast<uint64_t>(MK_HARD_MAX_PAGE_BYTES)) {
            return MK_ERR_SIZE_LIMIT;
        }
        if (data_len != static_cast<size_t>(exp_bytes)) return MK_ERR_BAD_HEADER;
        return run_parallel_ranges(n_blocks, 1u << 14, allow_parallel,
                                   [data, out_bf16](size_t beg, size_t end) {
#if TQ_MK_X86_64
                                       if (x86_caps().avx2_f16c) {
                                           return dequant_q8_0_to_bf16_avx2(data, beg, end, out_bf16);
                                       }
#endif
                                       return dequant_q8_0_to_bf16_scalar(data, beg, end, out_bf16);
                                   });
    }
    return MK_ERR_BAD_QUANT;
}

MongrelKvError format_limit_error(
    const char * fmt_label,
    const MongrelKvLimitInfo & info,
    mk_status_t st,
    const std::string & fallback_ctx) {
    if (st == MK_ERR_SIZE_LIMIT && info.decoded_exceeded) {
        std::string msg = std::string(fmt_label) + " decoded FP32 size " + std::to_string(info.required_bytes) +
                          " exceeds " + std::to_string(info.limit_bytes) + " bytes";
        if (info.required_bytes > static_cast<uint64_t>(kMongrelKvHardMaxDecodedBytes)) {
            msg += " (exceeds hard maximum " + std::to_string(kMongrelKvHardMaxDecodedBytes) +
                   " bytes; increasing the configurable limit cannot help)";
        } else if (info.source == MongrelKvLimitSource::ConfigDecoded) {
            msg += " (set max_decoded_bytes to at least " + std::to_string(info.required_bytes) + ")";
        } else {
            msg += " (set MONGRELKV_MAX_DECODED_BYTES to at least " + std::to_string(info.required_bytes) + ")";
        }
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error", std::move(msg));
    }
    if (st == MK_ERR_SIZE_LIMIT && info.blob_exceeded) {
        std::string msg = std::string(fmt_label) + " wire blob size " + std::to_string(info.required_bytes) +
                          " exceeds " + std::to_string(info.limit_bytes) + " bytes";
        if (info.required_bytes > static_cast<uint64_t>(kMongrelKvHardMaxPageBytes)) {
            msg += " (exceeds hard maximum " + std::to_string(kMongrelKvHardMaxPageBytes) +
                   " bytes; increasing the configurable limit cannot help)";
        } else if (info.source == MongrelKvLimitSource::ConfigDisk) {
            msg += " (set --mongrel-kv-max-page-bytes to at least " + std::to_string(info.required_bytes) + ")";
        } else if (info.source == MongrelKvLimitSource::ConfigInline) {
            msg += " (set max_inline_bytes to at least " + std::to_string(info.required_bytes) + ")";
        } else {
            msg += " (set MONGRELKV_MAX_BLOB_BYTES to at least " + std::to_string(info.required_bytes) + ")";
        }
        return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error", std::move(msg));
    }
    const std::string detail = fallback_ctx + ": " + mk_status_str(st);
    switch (st) {
        case MK_OK:
            return MongrelKvError::success();
        case MK_ERR_SECURITY:
        case MK_ERR_OVERFLOW:
        case MK_ERR_SIZE_LIMIT:
        case MK_ERR_IO:
        case MK_ERR_UNSUPPORTED:
            return MongrelKvError::make(MongrelKvErrorKind::Security, "mongrel_kv_security_error", detail);
        default:
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid", detail);
    }
}

}  // namespace tqllm::mk_fast

namespace tqllm {

MongrelKvError mongrelkv_resolve_max_blob_bytes(size_t & out_bytes, bool * out_from_env) {
    return env_flags_detail::with_env_value(
        "MONGRELKV_MAX_BLOB_BYTES",
        [&]() {
            out_bytes = kMongrelKvMaxPageBytes;
            if (out_from_env) *out_from_env = false;
            return MongrelKvError::success();
        }(),
        [&](const char * raw) {
            return parse_mongrelkv_byte_limit(
                raw, "MONGRELKV_MAX_BLOB_BYTES", kMongrelKvMaxPageBytes,
                kMongrelKvHardMaxPageBytes, out_bytes, out_from_env);
        });
}

MongrelKvError mongrelkv_resolve_max_decoded_bytes(size_t & out_bytes, bool * out_from_env) {
    return env_flags_detail::with_env_value(
        "MONGRELKV_MAX_DECODED_BYTES",
        [&]() {
            out_bytes = kMongrelKvDefaultDecodedBytes;
            if (out_from_env) *out_from_env = false;
            return MongrelKvError::success();
        }(),
        [&](const char * raw) {
            return parse_mongrelkv_byte_limit(
                raw, "MONGRELKV_MAX_DECODED_BYTES", kMongrelKvDefaultDecodedBytes,
                kMongrelKvHardMaxDecodedBytes, out_bytes, out_from_env);
        });
}

MongrelKvError mongrelkv_resolve_effective_limits(
    const MongrelKvConfig & config,
    MongrelKvResolvedLimits & out) {
    if (config.max_page_bytes == 0u || config.max_page_bytes > kMongrelKvHardMaxPageBytes) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "--mongrel-kv-max-page-bytes must be between 1 and " +
                                        std::to_string(kMongrelKvHardMaxPageBytes));
    }
    if (config.max_inline_bytes == 0u || config.max_inline_bytes > kMongrelKvHardMaxPageBytes) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "max_inline_bytes must be between 1 and " +
                                        std::to_string(kMongrelKvHardMaxPageBytes));
    }
    if (config.max_decoded_bytes == 0u || config.max_decoded_bytes > kMongrelKvHardMaxDecodedBytes) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "max_decoded_bytes must be between 1 and " +
                                        std::to_string(kMongrelKvHardMaxDecodedBytes));
    }
    size_t env_blob = 0u, env_decoded = 0u;
    bool blob_from_env = false, decoded_from_env = false;
    if (auto err = mongrelkv_resolve_max_blob_bytes(env_blob, &blob_from_env); !err.ok()) return err;
    if (auto err = mongrelkv_resolve_max_decoded_bytes(env_decoded, &decoded_from_env); !err.ok()) return err;

    const bool disk_explicit = config.has_explicit_max_page_bytes ||
                               (config.max_page_bytes != kMongrelKvMaxPageBytes);
    const bool inline_explicit = config.has_explicit_max_inline_bytes ||
                                 (config.max_inline_bytes != kMongrelKvDefaultInlineBytes);
    const bool decoded_explicit = config.has_explicit_max_decoded_bytes ||
                                  (config.max_decoded_bytes != kMongrelKvDefaultDecodedBytes);

    if (disk_explicit) {
        out.disk_bytes = config.max_page_bytes;
        out.disk_source = MongrelKvLimitSource::ConfigDisk;
    } else if (blob_from_env) {
        out.disk_bytes = env_blob;
        out.disk_source = MongrelKvLimitSource::Env;
    } else {
        out.disk_bytes = kMongrelKvMaxPageBytes;
        out.disk_source = MongrelKvLimitSource::Default;
    }

    if (inline_explicit) {
        out.inline_bytes = config.max_inline_bytes;
        out.inline_source = MongrelKvLimitSource::ConfigInline;
    } else if (blob_from_env) {
        out.inline_bytes = env_blob;
        out.inline_source = MongrelKvLimitSource::Env;
    } else {
        out.inline_bytes = kMongrelKvDefaultInlineBytes;
        out.inline_source = MongrelKvLimitSource::Default;
    }

    if (decoded_explicit) {
        out.decoded_bytes = config.max_decoded_bytes;
        out.decoded_source = MongrelKvLimitSource::ConfigDecoded;
    } else if (decoded_from_env) {
        out.decoded_bytes = env_decoded;
        out.decoded_source = MongrelKvLimitSource::Env;
    } else {
        out.decoded_bytes = kMongrelKvDefaultDecodedBytes;
        out.decoded_source = MongrelKvLimitSource::Default;
    }
    return MongrelKvError::success();
}

MongrelKvError mongrelkv_base64_decode_bounded(
    const std::string & b64,
    size_t max_decoded_bytes,
    std::vector<uint8_t> & out,
    MongrelKvLimitSource limit_source) {
    out.clear();
    if (b64.empty()) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "base64 payload must not be empty");
    }
    if ((b64.size() & 3u) != 0u) {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "invalid base64 length (must be multiple of 4)");
    }
    const size_t n = b64.size();
    if (b64[n - 2u] == '=' && b64[n - 1u] != '=') {
        return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                    "invalid base64 padding");
    }
    const size_t pad = (b64[n - 1u] == '=') ? ((b64[n - 2u] == '=') ? 2u : 1u) : 0u;
    const uint64_t exact_decoded = static_cast<uint64_t>(n / 4u) * 3u - static_cast<uint64_t>(pad);
    if (exact_decoded > static_cast<uint64_t>(max_decoded_bytes)) {
        mk_fast::MongrelKvLimitInfo lim{};
        lim.required_bytes = exact_decoded;
        lim.limit_bytes = static_cast<uint64_t>(max_decoded_bytes);
        lim.blob_exceeded = true;
        lim.source = limit_source;
        return mk_fast::format_limit_error(
            "MongrelKV inline", lim, MK_ERR_SIZE_LIMIT, "base64 payload exceeds configured inline byte ceiling");
    }
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.reserve(static_cast<size_t>(exact_decoded));
    for (size_t i = 0; i < n; i += 4u) {
        const int8_t a = kDec[static_cast<unsigned char>(b64[i])];
        const int8_t b = kDec[static_cast<unsigned char>(b64[i + 1u])];
        const int8_t c = kDec[static_cast<unsigned char>(b64[i + 2u])];
        const int8_t d = kDec[static_cast<unsigned char>(b64[i + 3u])];
        if (a < 0 || b < 0 || c == -1 || d == -1) {
            out.clear();
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "invalid base64 character");
        }
        if (c == -2 && d != -2) {
            out.clear();
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "invalid base64 padding");
        }
        if ((c == -2 || d == -2) && i + 4u != n) {
            out.clear();
            return MongrelKvError::make(MongrelKvErrorKind::Validation, "mongrel_kv_invalid",
                                        "base64 padding in non-final quantum");
        }
        const uint32_t v0 = static_cast<uint32_t>(a);
        const uint32_t v1 = static_cast<uint32_t>(b);
        out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
        if (c != -2) {
            const uint32_t v2 = static_cast<uint32_t>(c);
            out.push_back(static_cast<uint8_t>(((v1 & 0x0Fu) << 4) | (v2 >> 2)));
            if (d != -2) {
                const uint32_t v3 = static_cast<uint32_t>(d);
                out.push_back(static_cast<uint8_t>(((v2 & 0x03u) << 6) | v3));
            }
        }
    }
    return MongrelKvError::success();
}

}  // namespace tqllm
