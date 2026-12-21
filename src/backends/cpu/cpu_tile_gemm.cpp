// Pre-packed 4-row tile AVX2 GEMM kernels (Q4Tile4, Q8Tile4, Q6Tile4, Q4KTile4) and dense/K-quant linear dispatch.
#include "cpu_simd_kernels.hpp"
#include "../../core/cpu_isa.hpp"
#include "dequant.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define TQ_CPU_X86 1
#endif

namespace tqllm::cpu_backend {

namespace {

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

#if defined(TQ_CPU_X86)

// Fast 1-cycle unpack+add 4-way horizontal int32 reduction (avoids Zen 3 3-cycle port-bound _mm256_hadd_epi32).
TQ_TARGET("avx2") inline __m128i avx2_hsum4_epi32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) noexcept {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    const __m256i q4 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    return _mm_add_epi32(_mm256_castsi256_si128(q4), _mm256_extracti128_si256(q4, 1));
}

TQ_TARGET("avx2,fma") inline float avx2_hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// tqVrm (Bitloom) 4-row x 32-col Q4Tile4 multi-column AVX2+FMA+F16C INT8 kernel.
// Unpacks 4 rows of Q4_0 nibbles from one 64-byte aligned cache line once, reuses across up to 4 token columns
// in registers, and accumulates across 4 independent split FMA chains to hide Zen 3 4-cycle FMA latency.
template <int MCols>
TQ_TARGET("avx2,fma,f16c") void q4_tile4_rows_avx2(
    const CpuMat & W,
    const cpu::Xq * const * x,
    int rg_begin,
    int rg_end,
    float * const * y,
    int out_offset,
    bool accumulate
) noexcept {
    const int nb = W.cols / 32;
    const uint8_t * qs_base = W.q4_qs.as<uint8_t>();
    const uint16_t * sc_base = W.q4_scales.as<uint16_t>();
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int rg = rg_begin; rg < rg_end; ++rg) {
        __m128 acc[MCols][4];
        for (int u = 0; u < MCols; ++u) {
            acc[u][0] = _mm_setzero_ps();
            acc[u][1] = _mm_setzero_ps();
            acc[u][2] = _mm_setzero_ps();
            acc[u][3] = _mm_setzero_ps();
        }

        const uint8_t * tile_qs = qs_base + static_cast<size_t>(rg) * static_cast<size_t>(nb) * 64u;
        const uint16_t * tile_sc = sc_base + static_cast<size_t>(rg) * static_cast<size_t>(nb) * 4u;

        for (int b = 0; b < nb; ++b) {
            const __m256i w01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(tile_qs + static_cast<size_t>(b) * 64u));
            const __m256i w23 = _mm256_load_si256(reinterpret_cast<const __m256i *>(tile_qs + static_cast<size_t>(b) * 64u + 32u));
            const __m256i lo01 = _mm256_and_si256(w01, mask0f);
            const __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(w01, 4), mask0f);
            const __m256i lo23 = _mm256_and_si256(w23, mask0f);
            const __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(w23, 4), mask0f);
            const __m128 vd4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_sc + static_cast<size_t>(b) * 4u)));
            const int chain = b & 3;

            for (int u = 0; u < MCols; ++u) {
                const int8_t * qx = x[u]->q.data() + 32 * b;
                const __m256i x_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qx)));
                const __m256i x_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qx + 16)));

                const __m256i p01 = _mm256_add_epi16(_mm256_maddubs_epi16(lo01, x_lo), _mm256_maddubs_epi16(hi01, x_hi));
                const __m256i p23 = _mm256_add_epi16(_mm256_maddubs_epi16(lo23, x_lo), _mm256_maddubs_epi16(hi23, x_hi));
                const __m256i i01 = _mm256_madd_epi16(p01, ones16);
                const __m256i i23 = _mm256_madd_epi16(p23, ones16);

                const __m256i h1 = _mm256_hadd_epi32(i01, i23);
                const __m256i h2 = _mm256_hadd_epi32(h1, h1);
                const __m128i sums4 = _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));

                const int32_t s32 = static_cast<int32_t>(x[u]->sum16[static_cast<size_t>(2 * b)]) +
                                    static_cast<int32_t>(x[u]->sum16[static_cast<size_t>(2 * b + 1)]);
                const __m128i corr = _mm_set1_epi32(8 * s32);
                const __m128 fsum = _mm_cvtepi32_ps(_mm_sub_epi32(sums4, corr));
                const __m128 sc4 = _mm_mul_ps(vd4, _mm_set1_ps(x[u]->d[static_cast<size_t>(b)]));
                acc[u][chain] = _mm_fmadd_ps(fsum, sc4, acc[u][chain]);
            }
        }

        const int r0 = rg * 4;
        const int valid = std::min(4, W.rows - r0);
        for (int u = 0; u < MCols; ++u) {
            const __m128 sum = _mm_add_ps(_mm_add_ps(acc[u][0], acc[u][1]), _mm_add_ps(acc[u][2], acc[u][3]));
            float * dst = y[u] + out_offset + r0;
            if (valid == 4) {
                if (accumulate) {
                    _mm_storeu_ps(dst, _mm_add_ps(_mm_loadu_ps(dst), sum));
                } else {
                    _mm_storeu_ps(dst, sum);
                }
            } else {
                alignas(16) float tmp[4];
                _mm_store_ps(tmp, sum);
                for (int k = 0; k < valid; ++k) {
                    dst[k] = accumulate ? (dst[k] + tmp[k]) : tmp[k];
                }
            }
        }
    }
}

// Q8Tile4 x int8 activations, one row group (4 rows) against NC columns (1, 2 or 4) over all blocks. Two columns share one
// cross-lane reduce: the 4-row sums of column c land in lanes [4c, 4c+4) of one int32x8 vector, so the int->float
// convert, the scale and the FMA run once per column pair with the accumulator kept in a register.
template <int NC>
TQ_TARGET("avx2,fma,f16c") inline void q8_tile4_cols_avx2(
    const int8_t * tile_qs, const uint16_t * tile_sc, int nb, const int8_t * const * xq, const float * const * xd,
    __m256 * acc) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; ++b) {
        const int8_t * bq = tile_qs + static_cast<size_t>(b) * 128u;
        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bq));
        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bq + 32));
        const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bq + 64));
        const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bq + 96));
        const __m256i aw0 = _mm256_abs_epi8(w0), aw1 = _mm256_abs_epi8(w1);
        const __m256i aw2 = _mm256_abs_epi8(w2), aw3 = _mm256_abs_epi8(w3);
        __m256i q4[NC];
        for (int c = 0; c < NC; ++c) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[c] + 32 * b));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xv, w0)), ones16);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xv, w1)), ones16);
            const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(xv, w2)), ones16);
            const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(xv, w3)), ones16);
            const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
            const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
            q4[c] = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
        }
        const __m128 vd4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_sc + static_cast<size_t>(b) * 4u)));
        if constexpr (NC >= 2) {
            const __m256 vd8 = _mm256_set_m128(vd4, vd4);
            for (int c = 0; c < NC; c += 2) {
                // lanes [r0..r3 of column c | r0..r3 of column c+1]
                const __m256i s = _mm256_add_epi32(_mm256_permute2x128_si256(q4[c], q4[c + 1], 0x20),
                                                   _mm256_permute2x128_si256(q4[c], q4[c + 1], 0x31));
                const __m256 sc = _mm256_mul_ps(vd8, _mm256_set_m128(_mm_broadcast_ss(xd[c + 1] + b), _mm_broadcast_ss(xd[c] + b)));
                acc[c / 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), sc, acc[c / 2]);
            }
        } else {
            const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(q4[0]), _mm256_extracti128_si256(q4[0], 1));
            const __m128 sc = _mm_mul_ps(vd4, _mm_broadcast_ss(xd[0] + b));
            acc[0] = _mm256_castps128_ps256(_mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, _mm256_castps256_ps128(acc[0])));
        }
    }
}

TQ_TARGET("avx2") inline void q8_store4(float * dst, __m128 sum, int valid, bool accumulate) noexcept {
    if (valid == 4) {
        _mm_storeu_ps(dst, accumulate ? _mm_add_ps(_mm_loadu_ps(dst), sum) : sum);
        return;
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, sum);
    for (int k = 0; k < valid; ++k) dst[k] = accumulate ? (dst[k] + tmp[k]) : tmp[k];
}

// L2-tiled multi-column Q8Tile4 GEMM: 16 row groups (64 rows) of weights stay in L2 while up to 16 token columns
// stream past them; inside, one row group against 4, 2 or 1 columns (q8_tile4_cols_avx2).
TQ_TARGET("avx2,fma,f16c") void q8_tile4_rows_mm_avx2(
    const CpuMat & W,
    const cpu::Xq * const * x_all,
    int m_total,
    int rg_begin,
    int rg_end,
    float * const * y_all,
    int out_offset,
    bool accumulate
) noexcept {
    constexpr int kL2Rg = 16;
    constexpr int kMaxM = 16;
    const int nb = W.cols / 32;
    const int8_t * qs_base = W.q8_qs.as<int8_t>();
    const uint16_t * sc_base = W.q8_scales.as<uint16_t>();

    for (int rb = rg_begin; rb < rg_end; rb += kL2Rg) {
        const int re = std::min(rg_end, rb + kL2Rg);
        for (int m0 = 0; m0 < m_total; m0 += kMaxM) {
            const int mc = std::min(kMaxM, m_total - m0);
            const int8_t * xq[kMaxM];
            const float * xd[kMaxM];
            for (int u = 0; u < mc; ++u) {
                xq[u] = x_all[m0 + u]->q.data();
                xd[u] = x_all[m0 + u]->d.data();
            }
            float * const * y = y_all + m0;

            for (int rg = rb; rg < re; ++rg) {
                const int8_t * tile_qs = qs_base + static_cast<size_t>(rg) * static_cast<size_t>(nb) * 128u;
                const uint16_t * tile_sc = sc_base + static_cast<size_t>(rg) * static_cast<size_t>(nb) * 4u;
                const int r0 = rg * 4;
                const int valid = std::min(4, W.rows - r0);
                auto store_pairs = [&](int u, const __m256 * acc, int pairs) TQ_TARGET("avx2") {
                    for (int k = 0; k < pairs; ++k) {
                        q8_store4(y[u + 2 * k] + out_offset + r0, _mm256_castps256_ps128(acc[k]), valid, accumulate);
                        q8_store4(y[u + 2 * k + 1] + out_offset + r0, _mm256_extractf128_ps(acc[k], 1), valid, accumulate);
                    }
                };
                int u = 0;
                for (; u + 4 <= mc; u += 4) {
                    __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
                    q8_tile4_cols_avx2<4>(tile_qs, tile_sc, nb, xq + u, xd + u, acc);
                    store_pairs(u, acc, 2);
                }
                if (u + 2 <= mc) {
                    __m256 acc[1] = {_mm256_setzero_ps()};
                    q8_tile4_cols_avx2<2>(tile_qs, tile_sc, nb, xq + u, xd + u, acc);
                    store_pairs(u, acc, 1);
                    u += 2;
                }
                if (u < mc) {
                    __m256 acc[1] = {_mm256_setzero_ps()};
                    q8_tile4_cols_avx2<1>(tile_qs, tile_sc, nb, xq + u, xd + u, acc);
                    q8_store4(y[u] + out_offset + r0, _mm256_castps256_ps128(acc[0]), valid, accumulate);
                }
            }
        }
    }
}

// Paired int16 scale-accumulate helper: halves Zen 2 Pipe-0 vpmaddwd & vpaddd count with zero int16 overflow
// (max |p_lane| <= 63 * 128 * 2 = 16,128 -> |p0 + p1| <= 32,256 <= INT16_MAX / |INT16_MIN|).
TQ_TARGET("avx2") inline __m256i avx2_madd_pair_epi16(__m256i p0, __m256i p1, __m256i sv_pair) noexcept {
    const __m256i s01 = _mm256_add_epi16(_mm256_unpacklo_epi16(p0, p1), _mm256_unpackhi_epi16(p0, p1));
    return _mm256_madd_epi16(s01, sv_pair);
}

TQ_TARGET("avx2") inline void avx2_dot_pair_4col(
    const uint8_t * ue, const uint8_t * uo,
    const __m256i * sve, const __m256i * svo,
    const int8_t * q0, const int8_t * q1, const int8_t * q2, const int8_t * q3,
    int q_base, __m128i & ise, __m128i & iso
) noexcept {
    __m256i e0 = _mm256_setzero_si256(), e1 = _mm256_setzero_si256();
    __m256i e2 = _mm256_setzero_si256(), e3 = _mm256_setzero_si256();
    __m256i o0 = _mm256_setzero_si256(), o1 = _mm256_setzero_si256();
    __m256i o2 = _mm256_setzero_si256(), o3 = _mm256_setzero_si256();
    for (int jj = 0; jj < 4; ++jj) {
        const int boff = 64 * jj;
        const __m256i we0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(ue + boff));
        const __m256i we1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(ue + boff + 32));
        const __m256i wo0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(uo + boff));
        const __m256i wo1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(uo + boff + 32));
        const int xoff = q_base + boff;
        const __m256i x0l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + xoff));
        const __m256i x0h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + xoff + 32));
        e0 = _mm256_add_epi32(e0, avx2_madd_pair_epi16(_mm256_maddubs_epi16(we0, x0l), _mm256_maddubs_epi16(we1, x0h), sve[jj]));
        o0 = _mm256_add_epi32(o0, avx2_madd_pair_epi16(_mm256_maddubs_epi16(wo0, x0l), _mm256_maddubs_epi16(wo1, x0h), svo[jj]));
        const __m256i x1l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + xoff));
        const __m256i x1h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + xoff + 32));
        e1 = _mm256_add_epi32(e1, avx2_madd_pair_epi16(_mm256_maddubs_epi16(we0, x1l), _mm256_maddubs_epi16(we1, x1h), sve[jj]));
        o1 = _mm256_add_epi32(o1, avx2_madd_pair_epi16(_mm256_maddubs_epi16(wo0, x1l), _mm256_maddubs_epi16(wo1, x1h), svo[jj]));
        const __m256i x2l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q2 + xoff));
        const __m256i x2h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q2 + xoff + 32));
        e2 = _mm256_add_epi32(e2, avx2_madd_pair_epi16(_mm256_maddubs_epi16(we0, x2l), _mm256_maddubs_epi16(we1, x2h), sve[jj]));
        o2 = _mm256_add_epi32(o2, avx2_madd_pair_epi16(_mm256_maddubs_epi16(wo0, x2l), _mm256_maddubs_epi16(wo1, x2h), svo[jj]));
        const __m256i x3l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q3 + xoff));
        const __m256i x3h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q3 + xoff + 32));
        e3 = _mm256_add_epi32(e3, avx2_madd_pair_epi16(_mm256_maddubs_epi16(we0, x3l), _mm256_maddubs_epi16(we1, x3h), sve[jj]));
        o3 = _mm256_add_epi32(o3, avx2_madd_pair_epi16(_mm256_maddubs_epi16(wo0, x3l), _mm256_maddubs_epi16(wo1, x3h), svo[jj]));
    }
    ise = avx2_hsum4_epi32(e0, e1, e2, e3);
    iso = avx2_hsum4_epi32(o0, o1, o2, o3);
}

TQ_TARGET("avx2") inline void avx2_store_transpose4(
    __m128 a0, __m128 a1, __m128 a2, __m128 a3,
    float * const * y_cols, int r0, int valid, bool accumulate
) noexcept {
    _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
    const __m128 ys[4] = {a0, a1, a2, a3};
    float * dsts[4] = {y_cols[0] + r0, y_cols[1] + r0, y_cols[2] + r0, y_cols[3] + r0};
    if (valid == 4) {
        for (int u = 0; u < 4; ++u) {
            if (accumulate) _mm_storeu_ps(dsts[u], _mm_add_ps(_mm_loadu_ps(dsts[u]), ys[u]));
            else _mm_storeu_ps(dsts[u], ys[u]);
        }
    } else {
        for (int u = 0; u < 4; ++u) {
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, ys[u]);
            for (int j = 0; j < valid; ++j) dsts[u][j] = accumulate ? (dsts[u][j] + tmp[j]) : tmp[j];
        }
    }
}

// Lossless pre-unpacked 4-row x 256-col Q6Tile4 AVX2+FMA+F16C kernel (bit-for-bit identical to q6k_rows_avx2):
// uses paired vpmaddwd across sub-blocks + L1D block-cached weight unpack on m >= 8 prefill/verify.
TQ_TARGET("avx2,fma,f16c") void q6_tile4_rows_mm_avx2(
    const CpuMat & W,
    const cpu::Xq * const * x_all,
    int m_total,
    int rg_begin,
    int rg_end,
    float * const * y_all,
    bool accumulate
) noexcept {
    constexpr int kL2Rg = 4;
    const int nb = W.cols / 256;
    const uint8_t * ql_base = W.q6_ql.as<uint8_t>();
    const uint8_t * qh_base = W.q6_qh.as<uint8_t>();
    const int8_t * sc_base = W.q6_sc.as<int8_t>();
    const uint16_t * d16_base = W.q6_d.as<uint16_t>();

    const __m256i shuf01 = _mm256_set_m128i(
        _mm_set1_epi32(0x07060302), _mm_set1_epi32(0x05040100));
    const __m256i shuf23 = _mm256_set_m128i(
        _mm_set1_epi32(0x0F0E0B0A), _mm_set1_epi32(0x0D0C0908));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m30 = _mm256_set1_epi8(0x30);

    auto run_m1_rg = [&](int rg, const cpu::Xq * x0, float * y0) noexcept TQ_TARGET("avx2,fma,f16c") {
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        const int8_t * q0 = x0->q.data();
        for (int k = 0; k < nb; ++k) {
            const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(k);
            const uint8_t * bql = ql_base + tidx * 512u;
            const uint8_t * bqh = qh_base + tidx * 256u;
            const int8_t * bsc = sc_base + tidx * 64u;
            const __m128 vd4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(d16_base + tidx * 4u)));

            const __m256i scv0 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(bsc)));
            const __m256i scv1 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(bsc + 16)));
            const __m256i scv2 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(bsc + 32)));
            const __m256i scv3 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(bsc + 48)));

            const __m256i s16v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0->sum16.data() + 16 * k));
            const __m128i cs4 = avx2_hsum4_epi32(
                _mm256_madd_epi16(scv0, s16v),
                _mm256_madd_epi16(scv1, s16v),
                _mm256_madd_epi16(scv2, s16v),
                _mm256_madd_epi16(scv3, s16v)
            );

            const int8_t * qptr = q0 + 256 * k;
            const __m256i x00 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr));
            const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 32));
            const __m256i x02 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 64));
            const __m256i x03 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 96));
            const __m256i x10 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 128));
            const __m256i x11 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 160));
            const __m256i x12 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 192));
            const __m256i x13 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 224));

            auto do_row = [&](int r, const __m256i & scv) noexcept TQ_TARGET("avx2,fma,f16c") -> __m256i {
                const size_t roff = static_cast<size_t>(r) * 32u;
                const __m256i sb0 = _mm256_permute4x64_epi64(scv, 0x44);
                const __m256i ql00 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bql + roff));
                const __m256i ql01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bql + 128u + roff));
                const __m256i qh0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bqh + roff));
                const __m256i c00 = _mm256_or_si256(_mm256_and_si256(ql00, m0f), _mm256_and_si256(_mm256_slli_epi16(qh0, 4), m30));
                const __m256i c01 = _mm256_or_si256(_mm256_and_si256(ql01, m0f), _mm256_and_si256(_mm256_slli_epi16(qh0, 2), m30));
                const __m256i c02 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql00, 4), m0f), _mm256_and_si256(qh0, m30));
                const __m256i c03 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql01, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh0, 2), m30));
                __m256i ar = avx2_madd_pair_epi16(_mm256_maddubs_epi16(c00, x00), _mm256_maddubs_epi16(c01, x01), _mm256_shuffle_epi8(sb0, shuf01));
                ar = _mm256_add_epi32(ar, avx2_madd_pair_epi16(_mm256_maddubs_epi16(c02, x02), _mm256_maddubs_epi16(c03, x03), _mm256_shuffle_epi8(sb0, shuf23)));

                const __m256i sb1 = _mm256_permute4x64_epi64(scv, 0xEE);
                const __m256i ql10 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bql + 256u + roff));
                const __m256i ql11 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bql + 384u + roff));
                const __m256i qh1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bqh + 128u + roff));
                const __m256i c10 = _mm256_or_si256(_mm256_and_si256(ql10, m0f), _mm256_and_si256(_mm256_slli_epi16(qh1, 4), m30));
                const __m256i c11 = _mm256_or_si256(_mm256_and_si256(ql11, m0f), _mm256_and_si256(_mm256_slli_epi16(qh1, 2), m30));
                const __m256i c12 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql10, 4), m0f), _mm256_and_si256(qh1, m30));
                const __m256i c13 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql11, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh1, 2), m30));
                ar = _mm256_add_epi32(ar, avx2_madd_pair_epi16(_mm256_maddubs_epi16(c10, x10), _mm256_maddubs_epi16(c11, x11), _mm256_shuffle_epi8(sb1, shuf01)));
                ar = _mm256_add_epi32(ar, avx2_madd_pair_epi16(_mm256_maddubs_epi16(c12, x12), _mm256_maddubs_epi16(c13, x13), _mm256_shuffle_epi8(sb1, shuf23)));
                return ar;
            };
            const __m256i a0 = do_row(0, scv0);
            const __m256i a1 = do_row(1, scv1);
            const __m256i a2 = do_row(2, scv2);
            const __m256i a3 = do_row(3, scv3);

            const __m128i is4 = avx2_hsum4_epi32(a0, a1, a2, a3);
            const __m128 fdiff = _mm_cvtepi32_ps(_mm_sub_epi32(is4, _mm_slli_epi32(cs4, 5)));
            const __m128 term = _mm_mul_ps(_mm_mul_ps(vd4, fdiff), _mm_set1_ps(x0->d[static_cast<size_t>(k)]));
            if (k & 1) acc1 = _mm_add_ps(acc1, term);
            else acc0 = _mm_add_ps(acc0, term);
        }
        const __m128 sum = _mm_add_ps(acc0, acc1);
        const int r0 = rg * 4;
        const int valid = std::min(4, W.rows - r0);
        float * dst = y0 + r0;
        if (valid == 4) {
            if (accumulate) _mm_storeu_ps(dst, _mm_add_ps(_mm_loadu_ps(dst), sum));
            else _mm_storeu_ps(dst, sum);
        } else {
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, sum);
            for (int k = 0; k < valid; ++k) dst[k] = accumulate ? (dst[k] + tmp[k]) : tmp[k];
        }
    };

    if (m_total == 1) {
        const cpu::Xq * x0 = x_all[0];
        float * y0 = y_all[0];
        for (int rg = rg_begin; rg < rg_end; ++rg) run_m1_rg(rg, x0, y0);
        return;
    }

    if (m_total >= 4) {
        constexpr int kBlkChunk = 4;
        const int m4_cnt = m_total / 4;
        thread_local AlignedBuf tl_acc4_buf;
        const size_t need_bytes = static_cast<size_t>(m4_cnt) * 4u * sizeof(__m128);
        if (tl_acc4_buf.bytes < need_bytes) tl_acc4_buf.resize(need_bytes);
        __m128 * tl_acc4 = tl_acc4_buf.as<__m128>();

        alignas(32) uint8_t u_blk[4][kBlkChunk * 256];
        alignas(32) __m256i sv_blk[4][kBlkChunk * 4];
        alignas(32) __m256i scv_blk[4][kBlkChunk];
        alignas(16) float vd_blk[kBlkChunk][4];

        for (int rg = rg_begin; rg < rg_end; ++rg) {
            for (int mb = 0; mb < m4_cnt * 4; ++mb) {
                tl_acc4[static_cast<size_t>(mb)] = _mm_setzero_ps();
            }

            for (int kb = 0; kb < nb; kb += kBlkChunk) {
                const int kc = std::min(kBlkChunk, nb - kb);
                for (int bi = 0; bi < kc; ++bi) {
                    const int k = kb + bi;
                    const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(k);
                    const uint8_t * bql = ql_base + tidx * 512u;
                    const uint8_t * bqh = qh_base + tidx * 256u;
                    const int8_t * bsc = sc_base + tidx * 64u;
                    _mm_store_ps(vd_blk[bi], _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(d16_base + tidx * 4u))));

                    for (int r = 0; r < 4; ++r) {
                        const __m256i scv = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(bsc + r * 16)));
                        scv_blk[r][bi] = scv;
                        const size_t roff = static_cast<size_t>(r) * 32u;
                        uint8_t * dst_u = u_blk[r] + bi * 256;
                        for (int n = 0; n < 2; ++n) {
                            const __m256i sb = (n == 0) ? _mm256_permute4x64_epi64(scv, 0x44) : _mm256_permute4x64_epi64(scv, 0xEE);
                            sv_blk[r][bi * 4 + 2 * n + 0] = _mm256_shuffle_epi8(sb, shuf01);
                            sv_blk[r][bi * 4 + 2 * n + 1] = _mm256_shuffle_epi8(sb, shuf23);
                            const __m256i ql0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bql + static_cast<size_t>(2 * n) * 128u + roff));
                            const __m256i ql1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bql + static_cast<size_t>(2 * n + 1) * 128u + roff));
                            const __m256i qh = _mm256_load_si256(reinterpret_cast<const __m256i *>(bqh + static_cast<size_t>(n) * 128u + roff));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst_u + 128 * n + 0),
                                               _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst_u + 128 * n + 32),
                                               _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst_u + 128 * n + 64),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_and_si256(qh, m30)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst_u + 128 * n + 96),
                                               _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30)));
                        }
                    }
                }

                for (int mb = 0; mb < m4_cnt; ++mb) {
                    const int m0 = mb * 4;
                    const cpu::Xq * x0 = x_all[m0 + 0];
                    const cpu::Xq * x1 = x_all[m0 + 1];
                    const cpu::Xq * x2 = x_all[m0 + 2];
                    const cpu::Xq * x3 = x_all[m0 + 3];
                    const int8_t * q0 = x0->q.data();
                    const int8_t * q1 = x1->q.data();
                    const int8_t * q2 = x2->q.data();
                    const int8_t * q3 = x3->q.data();

                    __m128 acc_r0 = tl_acc4[static_cast<size_t>(mb) * 4u + 0u];
                    __m128 acc_r1 = tl_acc4[static_cast<size_t>(mb) * 4u + 1u];
                    __m128 acc_r2 = tl_acc4[static_cast<size_t>(mb) * 4u + 2u];
                    __m128 acc_r3 = tl_acc4[static_cast<size_t>(mb) * 4u + 3u];

                    for (int bi = 0; bi < kc; ++bi) {
                        const int k = kb + bi;
                        const __m128 xd4 = _mm_set_ps(
                            x3->d[static_cast<size_t>(k)],
                            x2->d[static_cast<size_t>(k)],
                            x1->d[static_cast<size_t>(k)],
                            x0->d[static_cast<size_t>(k)]
                        );
                        const __m256i s16_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0->sum16.data() + 16 * k));
                        const __m256i s16_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1->sum16.data() + 16 * k));
                        const __m256i s16_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x2->sum16.data() + 16 * k));
                        const __m256i s16_3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x3->sum16.data() + 16 * k));
                        const int q_base = 256 * k;

                        auto step_pair = [&](int r_even, __m128 & acc_e, __m128 & acc_o) noexcept TQ_TARGET("avx2,fma,f16c") {
                            __m128i ise, iso;
                            avx2_dot_pair_4col(u_blk[r_even] + bi * 256, u_blk[r_even + 1] + bi * 256,
                                               sv_blk[r_even] + bi * 4, sv_blk[r_even + 1] + bi * 4,
                                               q0, q1, q2, q3, q_base, ise, iso);
                            const __m256i scve = scv_blk[r_even][bi];
                            const __m128i cse = avx2_hsum4_epi32(
                                _mm256_madd_epi16(scve, s16_0), _mm256_madd_epi16(scve, s16_1),
                                _mm256_madd_epi16(scve, s16_2), _mm256_madd_epi16(scve, s16_3));
                            const __m128 fd_e = _mm_cvtepi32_ps(_mm_sub_epi32(ise, _mm_slli_epi32(cse, 5)));
                            acc_e = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(vd_blk[bi][r_even]), fd_e), xd4, acc_e);

                            const __m256i scvo = scv_blk[r_even + 1][bi];
                            const __m128i cso = avx2_hsum4_epi32(
                                _mm256_madd_epi16(scvo, s16_0), _mm256_madd_epi16(scvo, s16_1),
                                _mm256_madd_epi16(scvo, s16_2), _mm256_madd_epi16(scvo, s16_3));
                            const __m128 fd_o = _mm_cvtepi32_ps(_mm_sub_epi32(iso, _mm_slli_epi32(cso, 5)));
                            acc_o = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(vd_blk[bi][r_even + 1]), fd_o), xd4, acc_o);
                        };
                        step_pair(0, acc_r0, acc_r1);
                        step_pair(2, acc_r2, acc_r3);
                    }

                    tl_acc4[static_cast<size_t>(mb) * 4u + 0u] = acc_r0;
                    tl_acc4[static_cast<size_t>(mb) * 4u + 1u] = acc_r1;
                    tl_acc4[static_cast<size_t>(mb) * 4u + 2u] = acc_r2;
                    tl_acc4[static_cast<size_t>(mb) * 4u + 3u] = acc_r3;
                }
            }

            const int r0 = rg * 4;
            const int valid = std::min(4, W.rows - r0);
            for (int mb = 0; mb < m4_cnt; ++mb) {
                avx2_store_transpose4(
                    tl_acc4[static_cast<size_t>(mb) * 4u + 0u], tl_acc4[static_cast<size_t>(mb) * 4u + 1u],
                    tl_acc4[static_cast<size_t>(mb) * 4u + 2u], tl_acc4[static_cast<size_t>(mb) * 4u + 3u],
                    y_all + mb * 4, r0, valid, accumulate);
            }
            for (int m0 = m4_cnt * 4; m0 < m_total; ++m0) {
                run_m1_rg(rg, x_all[m0], y_all[m0]);
            }
        }
        return;
    }

    for (int rb = rg_begin; rb < rg_end; rb += kL2Rg) {
        const int re = std::min(rg_end, rb + kL2Rg);
        int m0 = 0;
        for (; m0 + 2 <= m_total; m0 += 2) {
            const cpu::Xq * x0 = x_all[m0 + 0];
            const cpu::Xq * x1 = x_all[m0 + 1];
            float * const y0 = y_all[m0 + 0];
            float * const y1 = y_all[m0 + 1];
            const int8_t * q0 = x0->q.data();
            const int8_t * q1 = x1->q.data();

            for (int rg = rb; rg < re; ++rg) {
                __m128 acc_r0 = _mm_setzero_ps();
                __m128 acc_r1 = _mm_setzero_ps();
                __m128 acc_r2 = _mm_setzero_ps();
                __m128 acc_r3 = _mm_setzero_ps();

                for (int k = 0; k < nb; ++k) {
                    const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(k);
                    const uint8_t * bql = ql_base + tidx * 512u;
                    const uint8_t * bqh = qh_base + tidx * 256u;
                    const int8_t * bsc = sc_base + tidx * 64u;
                    const __m128 vd4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(d16_base + tidx * 4u)));
                    alignas(16) float vd[4];
                    _mm_store_ps(vd, vd4);
                    const __m128 xd2 = _mm_set_ps(0.0f, 0.0f, x1->d[static_cast<size_t>(k)], x0->d[static_cast<size_t>(k)]);
                    const __m256i s16_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0->sum16.data() + 16 * k));
                    const __m256i s16_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1->sum16.data() + 16 * k));
                    const int off0 = 256 * k;

                    auto step_row2 = [&](int r, __m128 & acc_r) noexcept TQ_TARGET("avx2,fma,f16c") {
                        const __m256i scv = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(bsc + r * 16)));
                        const __m128i cs2 = avx2_hsum4_epi32(
                            _mm256_madd_epi16(scv, s16_0),
                            _mm256_madd_epi16(scv, s16_1),
                            _mm256_setzero_si256(),
                            _mm256_setzero_si256()
                        );
                        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                        const size_t roff = static_cast<size_t>(r) * 32u;

                        for (int n = 0; n < 2; ++n) {
                            const __m256i sb = (n == 0) ? _mm256_permute4x64_epi64(scv, 0x44) : _mm256_permute4x64_epi64(scv, 0xEE);
                            const __m256i ql0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bql + static_cast<size_t>(2 * n) * 128u + roff));
                            const __m256i ql1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(bql + static_cast<size_t>(2 * n + 1) * 128u + roff));
                            const __m256i qh = _mm256_load_si256(reinterpret_cast<const __m256i *>(bqh + static_cast<size_t>(n) * 128u + roff));
                            const int n_off = off0 + 128 * n;

                            auto accum_pair = [&](const __m256i & ca, const __m256i & cb, const __m256i & sh, int off) noexcept TQ_TARGET("avx2,fma,f16c") {
                                const __m256i sv = _mm256_shuffle_epi8(sb, sh);
                                a0 = _mm256_add_epi32(a0, avx2_madd_pair_epi16(_mm256_maddubs_epi16(ca, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + off))),
                                                                               _mm256_maddubs_epi16(cb, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + off + 32))), sv));
                                a1 = _mm256_add_epi32(a1, avx2_madd_pair_epi16(_mm256_maddubs_epi16(ca, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + off))),
                                                                               _mm256_maddubs_epi16(cb, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + off + 32))), sv));
                            };
                            accum_pair(
                                _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30)),
                                _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30)),
                                shuf01, n_off);
                            accum_pair(
                                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_and_si256(qh, m30)),
                                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30)),
                                shuf23, n_off + 64);
                        }
                        const __m128i is2 = avx2_hsum4_epi32(a0, a1, _mm256_setzero_si256(), _mm256_setzero_si256());
                        const __m128 fdiff = _mm_cvtepi32_ps(_mm_sub_epi32(is2, _mm_slli_epi32(cs2, 5)));
                        acc_r = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(vd[r]), fdiff), xd2, acc_r);
                    };
                    step_row2(0, acc_r0);
                    step_row2(1, acc_r1);
                    step_row2(2, acc_r2);
                    step_row2(3, acc_r3);
                }

                const __m128 t01 = _mm_unpacklo_ps(acc_r0, acc_r1);
                const __m128 t23 = _mm_unpacklo_ps(acc_r2, acc_r3);
                const __m128 ys[2] = {_mm_movelh_ps(t01, t23), _mm_movehl_ps(t23, t01)};
                const int r0 = rg * 4;
                const int valid = std::min(4, W.rows - r0);
                float * dsts[2] = {y0 + r0, y1 + r0};
                if (valid == 4) {
                    for (int u = 0; u < 2; ++u) {
                        if (accumulate) _mm_storeu_ps(dsts[u], _mm_add_ps(_mm_loadu_ps(dsts[u]), ys[u]));
                        else _mm_storeu_ps(dsts[u], ys[u]);
                    }
                } else {
                    for (int u = 0; u < 2; ++u) {
                        alignas(16) float tmp[4];
                        _mm_store_ps(tmp, ys[u]);
                        for (int j = 0; j < valid; ++j) dsts[u][j] = accumulate ? (dsts[u][j] + tmp[j]) : tmp[j];
                    }
                }
            }
        }
        for (; m0 < m_total; ++m0) {
            const cpu::Xq * x0 = x_all[m0];
            float * y0 = y_all[m0];
            for (int rg = rb; rg < re; ++rg) run_m1_rg(rg, x0, y0);
        }
    }
}

// Lossless compact 4-row x 256-col Q4KTile4 AVX2+FMA+F16C kernel (bit-for-bit identical to q4k_rows_avx2):
// stores pre-decoded 6-bit scale/min pairs in int8 + fp16 (d, dmin) so both m=1 decode and prefill fit in minimal DRAM.
TQ_TARGET("avx2,fma,f16c") void q4k_tile4_rows_mm_avx2(
    const CpuMat & W,
    const cpu::Xq * const * x_all,
    int m_total,
    int rg_begin,
    int rg_end,
    float * const * y_all,
    bool accumulate
) noexcept {
    constexpr int kL2Rg = 4;
    const int nb = W.cols / 256;
    const uint8_t * qs_base = W.q4k_qs.as<uint8_t>();
    const int8_t * sc_mn_base = W.q4k_sc_mn.as<int8_t>();
    const uint16_t * dm16_base = W.q4k_dm.as<uint16_t>();
    const __m256i m4 = _mm256_set1_epi8(0x0F);

    auto pack_sc_pair = [](const int8_t * sm_r, int jj) noexcept TQ_TARGET("avx2,fma,f16c") -> __m256i {
        const uint32_t lo = static_cast<uint16_t>(static_cast<int16_t>(sm_r[2 * jj]));
        const uint32_t hi = static_cast<uint16_t>(static_cast<int16_t>(sm_r[2 * jj + 1]));
        return _mm256_set1_epi32(static_cast<int32_t>((hi << 16) | lo));
    };

    auto run_m1_rg = [&](int rg, const cpu::Xq * x0, float * y0) noexcept TQ_TARGET("avx2,fma,f16c") {
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        for (int k = 0; k < nb; ++k) {
            const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(k);
            const uint8_t * bq = qs_base + tidx * 512u;
            const int8_t * sm = sc_mn_base + tidx * 64u;
            const uint16_t * dm16 = dm16_base + tidx * 8u;
            const __m128 vd4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dm16)));
            const __m128 vdmin4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dm16 + 4)));

            const int16_t * s16u = x0->sum16.data() + 16 * k;
            const __m128i sum32 = _mm_hadd_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(s16u)),
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(s16u + 8))
            );
            const __m128i m01 = _mm_hadd_epi32(
                _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm + 8))), sum32),
                _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm + 24))), sum32)
            );
            const __m128i m23 = _mm_hadd_epi32(
                _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm + 40))), sum32),
                _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm + 56))), sum32)
            );
            const __m128i ms4 = _mm_hadd_epi32(m01, m23);

            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            const int8_t * qptr = x0->q.data() + 256 * k;
            for (int jj = 0; jj < 4; ++jj) {
                const uint8_t * qc = bq + static_cast<size_t>(jj) * 128u;
                const __m256i qv0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qc));
                const __m256i qv1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qc + 32));
                const __m256i qv2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qc + 64));
                const __m256i qv3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qc + 96));

                const __m256i xlo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 64 * jj));
                const __m256i xhi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qptr + 64 * jj + 32));

                a0 = _mm256_add_epi32(a0, avx2_madd_pair_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(qv0, m4), xlo),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qv0, 4), m4), xhi),
                    pack_sc_pair(sm + 0 * 16, jj)));
                a1 = _mm256_add_epi32(a1, avx2_madd_pair_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(qv1, m4), xlo),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qv1, 4), m4), xhi),
                    pack_sc_pair(sm + 1 * 16, jj)));
                a2 = _mm256_add_epi32(a2, avx2_madd_pair_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(qv2, m4), xlo),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qv2, 4), m4), xhi),
                    pack_sc_pair(sm + 2 * 16, jj)));
                a3 = _mm256_add_epi32(a3, avx2_madd_pair_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(qv3, m4), xlo),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qv3, 4), m4), xhi),
                    pack_sc_pair(sm + 3 * 16, jj)));
            }
            const __m128i is4 = avx2_hsum4_epi32(a0, a1, a2, a3);
            const __m128 diff = _mm_sub_ps(
                _mm_mul_ps(vd4, _mm_cvtepi32_ps(is4)),
                _mm_mul_ps(vdmin4, _mm_cvtepi32_ps(ms4))
            );
            const __m128 term = _mm_mul_ps(_mm_set1_ps(x0->d[static_cast<size_t>(k)]), diff);
            if (k & 1) acc1 = _mm_add_ps(acc1, term);
            else acc0 = _mm_add_ps(acc0, term);
        }
        const __m128 sum = _mm_add_ps(acc0, acc1);
        const int r0 = rg * 4;
        const int valid = std::min(4, W.rows - r0);
        float * dst = y0 + r0;
        if (valid == 4) {
            if (accumulate) _mm_storeu_ps(dst, _mm_add_ps(_mm_loadu_ps(dst), sum));
            else _mm_storeu_ps(dst, sum);
        } else {
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, sum);
            for (int j = 0; j < valid; ++j) dst[j] = accumulate ? (dst[j] + tmp[j]) : tmp[j];
        }
    };

    if (m_total == 1) {
        const cpu::Xq * x0 = x_all[0];
        float * y0 = y_all[0];
        for (int rg = rg_begin; rg < rg_end; ++rg) run_m1_rg(rg, x0, y0);
        return;
    }

    if (m_total >= 4) {
        constexpr int kBlkChunk = 4;
        const int m4_cnt = m_total / 4;
        thread_local AlignedBuf tl_acc4_buf;
        const size_t need_bytes = static_cast<size_t>(m4_cnt) * 4u * sizeof(__m128);
        if (tl_acc4_buf.bytes < need_bytes) tl_acc4_buf.resize(need_bytes);
        __m128 * tl_acc4 = tl_acc4_buf.as<__m128>();

        alignas(32) uint8_t u_blk[4][kBlkChunk * 256];
        alignas(32) __m256i sv_blk[4][kBlkChunk * 4];
        alignas(16) __m128i mnv_blk[4][kBlkChunk];
        alignas(16) float vd_blk[kBlkChunk][4];
        alignas(16) float vdmin_blk[kBlkChunk][4];

        for (int rg = rg_begin; rg < rg_end; ++rg) {
            for (int mb = 0; mb < m4_cnt * 4; ++mb) {
                tl_acc4[static_cast<size_t>(mb)] = _mm_setzero_ps();
            }

            for (int kb = 0; kb < nb; kb += kBlkChunk) {
                const int kc = std::min(kBlkChunk, nb - kb);
                for (int bi = 0; bi < kc; ++bi) {
                    const int k = kb + bi;
                    const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(k);
                    const uint8_t * bq = qs_base + tidx * 512u;
                    const int8_t * sm = sc_mn_base + tidx * 64u;
                    const uint16_t * dm16 = dm16_base + tidx * 8u;
                    _mm_store_ps(vd_blk[bi], _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dm16))));
                    _mm_store_ps(vdmin_blk[bi], _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dm16 + 4))));

                    for (int r = 0; r < 4; ++r) {
                        const int8_t * sm_r = sm + 16 * r;
                        mnv_blk[r][bi] = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm_r + 8)));
                        const size_t roff = static_cast<size_t>(r) * 32u;
                        uint8_t * dst_u = u_blk[r] + bi * 256;
                        for (int jj = 0; jj < 4; ++jj) {
                            sv_blk[r][bi * 4 + jj] = pack_sc_pair(sm_r, jj);
                            const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i *>(bq + static_cast<size_t>(jj) * 128u + roff));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst_u + 64 * jj), _mm256_and_si256(qv, m4));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst_u + 64 * jj + 32), _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4));
                        }
                    }
                }

                for (int mb = 0; mb < m4_cnt; ++mb) {
                    const int m0 = mb * 4;
                    const cpu::Xq * x0 = x_all[m0 + 0];
                    const cpu::Xq * x1 = x_all[m0 + 1];
                    const cpu::Xq * x2 = x_all[m0 + 2];
                    const cpu::Xq * x3 = x_all[m0 + 3];
                    const int8_t * q0 = x0->q.data();
                    const int8_t * q1 = x1->q.data();
                    const int8_t * q2 = x2->q.data();
                    const int8_t * q3 = x3->q.data();

                    __m128 acc_r0 = tl_acc4[static_cast<size_t>(mb) * 4u + 0u];
                    __m128 acc_r1 = tl_acc4[static_cast<size_t>(mb) * 4u + 1u];
                    __m128 acc_r2 = tl_acc4[static_cast<size_t>(mb) * 4u + 2u];
                    __m128 acc_r3 = tl_acc4[static_cast<size_t>(mb) * 4u + 3u];

                    for (int bi = 0; bi < kc; ++bi) {
                        const int k = kb + bi;
                        const __m128 xd4 = _mm_set_ps(
                            x3->d[static_cast<size_t>(k)],
                            x2->d[static_cast<size_t>(k)],
                            x1->d[static_cast<size_t>(k)],
                            x0->d[static_cast<size_t>(k)]
                        );
                        auto load_sum32 = [&](const cpu::Xq * xu) noexcept TQ_TARGET("avx2,fma,f16c") {
                            const int16_t * s16u = xu->sum16.data() + 16 * k;
                            return _mm_hadd_epi16(
                                _mm_loadu_si128(reinterpret_cast<const __m128i *>(s16u)),
                                _mm_loadu_si128(reinterpret_cast<const __m128i *>(s16u + 8))
                            );
                        };
                        const __m128i s32_0 = load_sum32(x0);
                        const __m128i s32_1 = load_sum32(x1);
                        const __m128i s32_2 = load_sum32(x2);
                        const __m128i s32_3 = load_sum32(x3);
                        const int q_base = 256 * k;

                        auto step_pair = [&](int r_even, __m128 & acc_e, __m128 & acc_o) noexcept TQ_TARGET("avx2,fma,f16c") {
                            __m128i ise, iso;
                            avx2_dot_pair_4col(u_blk[r_even] + bi * 256, u_blk[r_even + 1] + bi * 256,
                                               sv_blk[r_even] + bi * 4, sv_blk[r_even + 1] + bi * 4,
                                               q0, q1, q2, q3, q_base, ise, iso);
                            const __m128i mne = mnv_blk[r_even][bi];
                            const __m128i mse = _mm_hadd_epi32(
                                _mm_hadd_epi32(_mm_madd_epi16(mne, s32_0), _mm_madd_epi16(mne, s32_1)),
                                _mm_hadd_epi32(_mm_madd_epi16(mne, s32_2), _mm_madd_epi16(mne, s32_3)));
                            const __m128 de = _mm_sub_ps(
                                _mm_mul_ps(_mm_set1_ps(vd_blk[bi][r_even]), _mm_cvtepi32_ps(ise)),
                                _mm_mul_ps(_mm_set1_ps(vdmin_blk[bi][r_even]), _mm_cvtepi32_ps(mse)));
                            acc_e = _mm_fmadd_ps(xd4, de, acc_e);

                            const __m128i mno = mnv_blk[r_even + 1][bi];
                            const __m128i mso = _mm_hadd_epi32(
                                _mm_hadd_epi32(_mm_madd_epi16(mno, s32_0), _mm_madd_epi16(mno, s32_1)),
                                _mm_hadd_epi32(_mm_madd_epi16(mno, s32_2), _mm_madd_epi16(mno, s32_3)));
                            const __m128 do_v = _mm_sub_ps(
                                _mm_mul_ps(_mm_set1_ps(vd_blk[bi][r_even + 1]), _mm_cvtepi32_ps(iso)),
                                _mm_mul_ps(_mm_set1_ps(vdmin_blk[bi][r_even + 1]), _mm_cvtepi32_ps(mso)));
                            acc_o = _mm_fmadd_ps(xd4, do_v, acc_o);
                        };
                        step_pair(0, acc_r0, acc_r1);
                        step_pair(2, acc_r2, acc_r3);
                    }

                    tl_acc4[static_cast<size_t>(mb) * 4u + 0u] = acc_r0;
                    tl_acc4[static_cast<size_t>(mb) * 4u + 1u] = acc_r1;
                    tl_acc4[static_cast<size_t>(mb) * 4u + 2u] = acc_r2;
                    tl_acc4[static_cast<size_t>(mb) * 4u + 3u] = acc_r3;
                }
            }

            const int r0 = rg * 4;
            const int valid = std::min(4, W.rows - r0);
            for (int mb = 0; mb < m4_cnt; ++mb) {
                avx2_store_transpose4(
                    tl_acc4[static_cast<size_t>(mb) * 4u + 0u], tl_acc4[static_cast<size_t>(mb) * 4u + 1u],
                    tl_acc4[static_cast<size_t>(mb) * 4u + 2u], tl_acc4[static_cast<size_t>(mb) * 4u + 3u],
                    y_all + mb * 4, r0, valid, accumulate);
            }
            for (int m0 = m4_cnt * 4; m0 < m_total; ++m0) {
                run_m1_rg(rg, x_all[m0], y_all[m0]);
            }
        }
        return;
    }

    for (int rb = rg_begin; rb < rg_end; rb += kL2Rg) {
        const int re = std::min(rg_end, rb + kL2Rg);
        int m0 = 0;
        for (; m0 + 2 <= m_total; m0 += 2) {
            const cpu::Xq * x0 = x_all[m0 + 0];
            const cpu::Xq * x1 = x_all[m0 + 1];
            float * const y0 = y_all[m0 + 0];
            float * const y1 = y_all[m0 + 1];
            const int8_t * q0 = x0->q.data();
            const int8_t * q1 = x1->q.data();

            for (int rg = rb; rg < re; ++rg) {
                __m128 acc_r0 = _mm_setzero_ps();
                __m128 acc_r1 = _mm_setzero_ps();
                __m128 acc_r2 = _mm_setzero_ps();
                __m128 acc_r3 = _mm_setzero_ps();

                for (int k = 0; k < nb; ++k) {
                    const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(k);
                    const uint8_t * bq = qs_base + tidx * 512u;
                    const int8_t * sm = sc_mn_base + tidx * 64u;
                    const uint16_t * dm16 = dm16_base + tidx * 8u;
                    alignas(16) float vd[4];
                    alignas(16) float vdmin[4];
                    _mm_store_ps(vd, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dm16))));
                    _mm_store_ps(vdmin, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dm16 + 4))));
                    const __m128 xd2 = _mm_set_ps(0.0f, 0.0f, x1->d[static_cast<size_t>(k)], x0->d[static_cast<size_t>(k)]);
                    auto load_sum32 = [&](const cpu::Xq * xu) noexcept TQ_TARGET("avx2,fma,f16c") {
                        const int16_t * s16u = xu->sum16.data() + 16 * k;
                        return _mm_hadd_epi16(
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(s16u)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i *>(s16u + 8))
                        );
                    };
                    const __m128i s32_0 = load_sum32(x0);
                    const __m128i s32_1 = load_sum32(x1);
                    const int off0_base = 256 * k;

                    auto step_row2 = [&](int r, __m128 & acc_r) noexcept TQ_TARGET("avx2,fma,f16c") {
                        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                        const int8_t * sm_r = sm + 16 * r;
                        const size_t roff = static_cast<size_t>(r) * 32u;
                        for (int jj = 0; jj < 4; ++jj) {
                            const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i *>(bq + static_cast<size_t>(jj) * 128u + roff));
                            const __m256i lo = _mm256_and_si256(qv, m4);
                            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
                            const __m256i sv = pack_sc_pair(sm_r, jj);
                            const int off0 = off0_base + 64 * jj;
                            const int off1 = off0 + 32;
                            a0 = _mm256_add_epi32(a0, avx2_madd_pair_epi16(
                                _mm256_maddubs_epi16(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + off0))),
                                _mm256_maddubs_epi16(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + off1))), sv));
                            a1 = _mm256_add_epi32(a1, avx2_madd_pair_epi16(
                                _mm256_maddubs_epi16(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + off0))),
                                _mm256_maddubs_epi16(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + off1))), sv));
                        }
                        const __m128i is2 = avx2_hsum4_epi32(a0, a1, _mm256_setzero_si256(), _mm256_setzero_si256());
                        const __m128i mn_r = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm_r + 8)));
                        const __m128i ms2 = _mm_hadd_epi32(
                            _mm_hadd_epi32(_mm_madd_epi16(mn_r, s32_0), _mm_madd_epi16(mn_r, s32_1)),
                            _mm_setzero_si128()
                        );
                        const __m128 diff = _mm_sub_ps(
                            _mm_mul_ps(_mm_set1_ps(vd[r]), _mm_cvtepi32_ps(is2)),
                            _mm_mul_ps(_mm_set1_ps(vdmin[r]), _mm_cvtepi32_ps(ms2))
                        );
                        acc_r = _mm_fmadd_ps(xd2, diff, acc_r);
                    };
                    step_row2(0, acc_r0);
                    step_row2(1, acc_r1);
                    step_row2(2, acc_r2);
                    step_row2(3, acc_r3);
                }

                const __m128 t01 = _mm_unpacklo_ps(acc_r0, acc_r1);
                const __m128 t23 = _mm_unpacklo_ps(acc_r2, acc_r3);
                const __m128 ys[2] = {_mm_movelh_ps(t01, t23), _mm_movehl_ps(t23, t01)};
                const int r0 = rg * 4;
                const int valid = std::min(4, W.rows - r0);
                float * dsts[2] = {y0 + r0, y1 + r0};
                if (valid == 4) {
                    for (int u = 0; u < 2; ++u) {
                        if (accumulate) _mm_storeu_ps(dsts[u], _mm_add_ps(_mm_loadu_ps(dsts[u]), ys[u]));
                        else _mm_storeu_ps(dsts[u], ys[u]);
                    }
                } else {
                    for (int u = 0; u < 2; ++u) {
                        alignas(16) float tmp[4];
                        _mm_store_ps(tmp, ys[u]);
                        for (int j = 0; j < valid; ++j) dsts[u][j] = accumulate ? (dsts[u][j] + tmp[j]) : tmp[j];
                    }
                }
            }
        }
        for (; m0 < m_total; ++m0) {
            const cpu::Xq * x0 = x_all[m0];
            float * y0 = y_all[m0];
            for (int rg = rb; rg < re; ++rg) run_m1_rg(rg, x0, y0);
        }
    }
}

TQ_TARGET("avx2,fma,f16c") inline __m256 avx2_load_bf16_8(const uint16_t * p) noexcept {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

TQ_TARGET("avx2") inline __m128 avx2_hsum4_ps(__m256 c0, __m256 c1, __m256 c2, __m256 c3) noexcept {
    const __m256 s01 = _mm256_add_ps(_mm256_unpacklo_ps(c0, c1), _mm256_unpackhi_ps(c0, c1));
    const __m256 s23 = _mm256_add_ps(_mm256_unpacklo_ps(c2, c3), _mm256_unpackhi_ps(c2, c3));
    const __m256 q4 = _mm256_add_ps(
        _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(s01), _mm256_castps_pd(s23))),
        _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(s01), _mm256_castps_pd(s23)))
    );
    return _mm_add_ps(_mm256_castps256_ps128(q4), _mm256_extractf128_ps(q4, 1));
}

TQ_TARGET("avx2,fma,f16c") inline __m256 avx2_load_dense_w8(uint32_t type, const uint8_t * row, int j) noexcept {
    if (type == 0u /* GGML_F32 */) {
        return _mm256_loadu_ps(reinterpret_cast<const float *>(row) + j);
    }
    if (type == 30u /* GGML_BF16 */) {
        return avx2_load_bf16_8(reinterpret_cast<const uint16_t *>(row) + j);
    }
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(reinterpret_cast<const uint16_t *>(row) + j)));
}

inline float scalar_dense_w1(uint32_t type, const uint8_t * row, int j) noexcept {
    if (type == 0u /* GGML_F32 */) return reinterpret_cast<const float *>(row)[j];
    if (type == 30u /* GGML_BF16 */) return bf16_bits_to_f32(reinterpret_cast<const uint16_t *>(row)[j]);
    return half_to_float(reinterpret_cast<const uint16_t *>(row)[j]);
}

// Register-blocked r-outer (3-row) / u0-inner (4-col) AVX2+FMA GEMM for dense F32 / BF16 / F16 matrices:
// keeps 3 weight rows resident in L1d across all m tokens so weights stream from RAM only once!
TQ_TARGET("avx2,fma,f16c") void dense_rows_avx2(
    const CpuMat & W,
    const float * X,
    int m,
    int r0,
    int r1,
    float * Y,
    int out_stride,
    bool accumulate
) noexcept {
    const int cols = W.cols;
    const uint32_t tp = W.type;
    const size_t rb = W.row_bytes;

    int r = r0;
    for (; r + 3 <= r1; r += 3) {
        const uint8_t * wr0 = W.raw + static_cast<size_t>(r + 0) * rb;
        const uint8_t * wr1 = W.raw + static_cast<size_t>(r + 1) * rb;
        const uint8_t * wr2 = W.raw + static_cast<size_t>(r + 2) * rb;

        int u0 = 0;
        for (; u0 + 4 <= m; u0 += 4) {
            const float * x0 = X + static_cast<size_t>(u0 + 0) * static_cast<size_t>(cols);
            const float * x1 = X + static_cast<size_t>(u0 + 1) * static_cast<size_t>(cols);
            const float * x2 = X + static_cast<size_t>(u0 + 2) * static_cast<size_t>(cols);
            const float * x3 = X + static_cast<size_t>(u0 + 3) * static_cast<size_t>(cols);
            float * y0 = Y + static_cast<size_t>(u0 + 0) * static_cast<size_t>(out_stride);
            float * y1 = Y + static_cast<size_t>(u0 + 1) * static_cast<size_t>(out_stride);
            float * y2 = Y + static_cast<size_t>(u0 + 2) * static_cast<size_t>(out_stride);
            float * y3 = Y + static_cast<size_t>(u0 + 3) * static_cast<size_t>(out_stride);

            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();

            int j = 0;
            for (; j + 8 <= cols; j += 8) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + j);
                const __m256 vx1 = _mm256_loadu_ps(x1 + j);
                const __m256 vx2 = _mm256_loadu_ps(x2 + j);
                const __m256 vx3 = _mm256_loadu_ps(x3 + j);

                const __m256 vw0 = avx2_load_dense_w8(tp, wr0, j);
                c00 = _mm256_fmadd_ps(vw0, vx0, c00);
                c01 = _mm256_fmadd_ps(vw0, vx1, c01);
                c02 = _mm256_fmadd_ps(vw0, vx2, c02);
                c03 = _mm256_fmadd_ps(vw0, vx3, c03);

                const __m256 vw1 = avx2_load_dense_w8(tp, wr1, j);
                c10 = _mm256_fmadd_ps(vw1, vx0, c10);
                c11 = _mm256_fmadd_ps(vw1, vx1, c11);
                c12 = _mm256_fmadd_ps(vw1, vx2, c12);
                c13 = _mm256_fmadd_ps(vw1, vx3, c13);

                const __m256 vw2 = avx2_load_dense_w8(tp, wr2, j);
                c20 = _mm256_fmadd_ps(vw2, vx0, c20);
                c21 = _mm256_fmadd_ps(vw2, vx1, c21);
                c22 = _mm256_fmadd_ps(vw2, vx2, c22);
                c23 = _mm256_fmadd_ps(vw2, vx3, c23);
            }

            alignas(16) float s0[4], s1[4], s2[4];
            _mm_store_ps(s0, avx2_hsum4_ps(c00, c01, c02, c03));
            _mm_store_ps(s1, avx2_hsum4_ps(c10, c11, c12, c13));
            _mm_store_ps(s2, avx2_hsum4_ps(c20, c21, c22, c23));

            for (; j < cols; ++j) {
                const float w0j = scalar_dense_w1(tp, wr0, j);
                const float w1j = scalar_dense_w1(tp, wr1, j);
                const float w2j = scalar_dense_w1(tp, wr2, j);
                s0[0] += w0j * x0[j]; s0[1] += w0j * x1[j]; s0[2] += w0j * x2[j]; s0[3] += w0j * x3[j];
                s1[0] += w1j * x0[j]; s1[1] += w1j * x1[j]; s1[2] += w1j * x2[j]; s1[3] += w1j * x3[j];
                s2[0] += w2j * x0[j]; s2[1] += w2j * x1[j]; s2[2] += w2j * x2[j]; s2[3] += w2j * x3[j];
            }

            if (accumulate) {
                y0[r + 0] += s0[0]; y1[r + 0] += s0[1]; y2[r + 0] += s0[2]; y3[r + 0] += s0[3];
                y0[r + 1] += s1[0]; y1[r + 1] += s1[1]; y2[r + 1] += s1[2]; y3[r + 1] += s1[3];
                y0[r + 2] += s2[0]; y1[r + 2] += s2[1]; y2[r + 2] += s2[2]; y3[r + 2] += s2[3];
            } else {
                y0[r + 0] = s0[0]; y1[r + 0] = s0[1]; y2[r + 0] = s0[2]; y3[r + 0] = s0[3];
                y0[r + 1] = s1[0]; y1[r + 1] = s1[1]; y2[r + 1] = s1[2]; y3[r + 1] = s1[3];
                y0[r + 2] = s2[0]; y1[r + 2] = s2[1]; y2[r + 2] = s2[2]; y3[r + 2] = s2[3];
            }
        }

        for (int u = u0; u < m; ++u) {
            const float * x = X + static_cast<size_t>(u) * static_cast<size_t>(cols);
            float * yu = Y + static_cast<size_t>(u) * static_cast<size_t>(out_stride);
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps();
            int j = 0;
            for (; j + 8 <= cols; j += 8) {
                const __m256 vx = _mm256_loadu_ps(x + j);
                c0 = _mm256_fmadd_ps(avx2_load_dense_w8(tp, wr0, j), vx, c0);
                c1 = _mm256_fmadd_ps(avx2_load_dense_w8(tp, wr1, j), vx, c1);
                c2 = _mm256_fmadd_ps(avx2_load_dense_w8(tp, wr2, j), vx, c2);
            }
            float s0 = avx2_hsum_ps(c0), s1 = avx2_hsum_ps(c1), s2 = avx2_hsum_ps(c2);
            for (; j < cols; ++j) {
                const float xj = x[j];
                s0 += scalar_dense_w1(tp, wr0, j) * xj;
                s1 += scalar_dense_w1(tp, wr1, j) * xj;
                s2 += scalar_dense_w1(tp, wr2, j) * xj;
            }
            yu[r + 0] = accumulate ? (yu[r + 0] + s0) : s0;
            yu[r + 1] = accumulate ? (yu[r + 1] + s1) : s1;
            yu[r + 2] = accumulate ? (yu[r + 2] + s2) : s2;
        }
    }

    for (; r < r1; ++r) {
        const uint8_t * wr = W.raw + static_cast<size_t>(r) * rb;
        int u0 = 0;
        for (; u0 + 4 <= m; u0 += 4) {
            const float * x0 = X + static_cast<size_t>(u0 + 0) * static_cast<size_t>(cols);
            const float * x1 = X + static_cast<size_t>(u0 + 1) * static_cast<size_t>(cols);
            const float * x2 = X + static_cast<size_t>(u0 + 2) * static_cast<size_t>(cols);
            const float * x3 = X + static_cast<size_t>(u0 + 3) * static_cast<size_t>(cols);
            float * y0 = Y + static_cast<size_t>(u0 + 0) * static_cast<size_t>(out_stride);
            float * y1 = Y + static_cast<size_t>(u0 + 1) * static_cast<size_t>(out_stride);
            float * y2 = Y + static_cast<size_t>(u0 + 2) * static_cast<size_t>(out_stride);
            float * y3 = Y + static_cast<size_t>(u0 + 3) * static_cast<size_t>(out_stride);
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            int j = 0;
            for (; j + 8 <= cols; j += 8) {
                const __m256 vw = avx2_load_dense_w8(tp, wr, j);
                c0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + j), c0);
                c1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + j), c1);
                c2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + j), c2);
                c3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + j), c3);
            }
            alignas(16) float s[4];
            _mm_store_ps(s, avx2_hsum4_ps(c0, c1, c2, c3));
            for (; j < cols; ++j) {
                const float wj = scalar_dense_w1(tp, wr, j);
                s[0] += wj * x0[j]; s[1] += wj * x1[j]; s[2] += wj * x2[j]; s[3] += wj * x3[j];
            }
            if (accumulate) {
                y0[r] += s[0]; y1[r] += s[1]; y2[r] += s[2]; y3[r] += s[3];
            } else {
                y0[r] = s[0]; y1[r] = s[1]; y2[r] = s[2]; y3[r] = s[3];
            }
        }
        for (int u = u0; u < m; ++u) {
            const float * x = X + static_cast<size_t>(u) * static_cast<size_t>(cols);
            float * yu = Y + static_cast<size_t>(u) * static_cast<size_t>(out_stride);
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            int j = 0;
            for (; j + 32 <= cols; j += 32) {
                c0 = _mm256_fmadd_ps(avx2_load_dense_w8(tp, wr, j), _mm256_loadu_ps(x + j), c0);
                c1 = _mm256_fmadd_ps(avx2_load_dense_w8(tp, wr, j + 8), _mm256_loadu_ps(x + j + 8), c1);
                c2 = _mm256_fmadd_ps(avx2_load_dense_w8(tp, wr, j + 16), _mm256_loadu_ps(x + j + 16), c2);
                c3 = _mm256_fmadd_ps(avx2_load_dense_w8(tp, wr, j + 24), _mm256_loadu_ps(x + j + 24), c3);
            }
            for (; j + 8 <= cols; j += 8) {
                c0 = _mm256_fmadd_ps(avx2_load_dense_w8(tp, wr, j), _mm256_loadu_ps(x + j), c0);
            }
            float sum = avx2_hsum_ps(_mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
            for (; j < cols; ++j) sum += scalar_dense_w1(tp, wr, j) * x[j];
            yu[r] = accumulate ? (yu[r] + sum) : sum;
        }
    }
}
#endif  // TQ_CPU_X86

float q4_0_row_dot_scalar(const uint8_t * row, int cols, const cpu::Xq & xq) noexcept {
    const int nb = cols / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        uint16_t hd = 0;
        std::memcpy(&hd, row + static_cast<size_t>(b) * 18u, 2);
        const float d = half_to_float(hd);
        const uint8_t * qs = row + static_cast<size_t>(b) * 18u + 2u;
        const int8_t * qx = xq.q.data() + 32 * b;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += static_cast<int32_t>(qs[j] & 0x0F) * static_cast<int32_t>(qx[j]);
            isum += static_cast<int32_t>(qs[j] >> 4) * static_cast<int32_t>(qx[j + 16]);
        }
        const int32_t s32 = static_cast<int32_t>(xq.sum16[static_cast<size_t>(2 * b)]) +
                            static_cast<int32_t>(xq.sum16[static_cast<size_t>(2 * b + 1)]);
        sum += d * xq.d[static_cast<size_t>(b)] * static_cast<float>(isum - 8 * s32);
    }
    return sum;
}

float dense_row_dot_scalar(uint32_t type, const uint8_t * row, int cols, const float * x) noexcept {
    float sum = 0.0f;
    if (type == GGML_F32) {
        const float * w = reinterpret_cast<const float *>(row);
        for (int j = 0; j < cols; ++j) sum += w[j] * x[j];
    } else if (type == GGML_BF16) {
        const uint16_t * w = reinterpret_cast<const uint16_t *>(row);
        for (int j = 0; j < cols; ++j) sum += bf16_bits_to_f32(w[j]) * x[j];
    } else {
        const uint16_t * w = reinterpret_cast<const uint16_t *>(row);
        for (int j = 0; j < cols; ++j) sum += half_to_float(w[j]) * x[j];
    }
    return sum;
}

void quantize_row_f32_to_q8_0(const float * src, int cols, uint8_t * dst) noexcept {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float * xb = src + 32 * b;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t hd = float_to_half(d);
        uint8_t * out_blk = dst + static_cast<size_t>(b) * 34u;
        std::memcpy(out_blk, &hd, 2);
        int8_t * qs = reinterpret_cast<int8_t *>(out_blk + 2);
        for (int i = 0; i < 32; ++i) {
            const int v = static_cast<int>(std::lrintf(xb[i] * id));
            qs[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}


}  // namespace

size_t ggml_row_bytes(uint32_t type, int cols) {
    switch (type) {
        case GGML_F32: return static_cast<size_t>(cols) * 4u;
        case GGML_F16:
        case GGML_BF16: return static_cast<size_t>(cols) * 2u;
        case GGML_Q4_0:
            if (cols % 32 != 0) throw std::invalid_argument("Q4_0 cols must be divisible by 32");
            return static_cast<size_t>(cols / 32) * 18u;
        default:
            if (cpu::kq_supported(type)) {
                return static_cast<size_t>(cpu::kq_row_bytes(type, cols));
            }
            throw std::invalid_argument("cpu backend: unsupported GGML tensor type " + std::to_string(type));
    }
}

bool cpu_mat_type_supported(uint32_t type) {
    return type == GGML_F32 || type == GGML_F16 || type == GGML_BF16 ||
           type == GGML_Q4_0 || cpu::kq_supported(type);
}

void CpuMat::init_view(
    uint32_t ggml_type,
    int n_cols,
    int n_rows,
    const void * data,
    CpuFastPool * pool,
    bool pack_tiles
) {
    if (!cpu_mat_type_supported(ggml_type)) {
        throw std::invalid_argument("cpu backend: unsupported matrix type " + std::to_string(ggml_type));
    }
    type = ggml_type;
    cols = n_cols;
    rows = n_rows;
    row_bytes = ggml_row_bytes(ggml_type, n_cols);
    raw = static_cast<const uint8_t *>(data);
    has_q4_tile4 = false;
    has_q8_tile4 = false;
    has_q6_tile4 = false;
    has_q4k_tile4 = false;

#if defined(__linux__)
    const size_t total_bytes = static_cast<size_t>(rows) * row_bytes;
    if (raw != nullptr && raw != owned_raw.as<uint8_t>() && total_bytes >= 65536u) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t page_base = addr & ~uintptr_t(4095u);
        (void) ::madvise(reinterpret_cast<void *>(page_base), total_bytes + (addr - page_base), MADV_WILLNEED);
    }
#endif

    if (pack_tiles && type == GGML_Q8_0 && raw != nullptr && (cols % 32) == 0) {
        const int nb = cols / 32;
        const int n_rg = (rows + 3) / 4;
        q8_qs.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 128u);
        q8_scales.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 8u);
        int8_t * dst_qs_base = q8_qs.as<int8_t>();
        uint16_t * dst_sc_base = q8_scales.as<uint16_t>();
        auto pack_q8 = [&](int rg0, int rg1) {
            for (int rg = rg0; rg < rg1; ++rg) {
                for (int b = 0; b < nb; ++b) {
                    const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b);
                    int8_t * dq = dst_qs_base + tidx * 128u;
                    uint16_t * ds = dst_sc_base + tidx * 4u;
                    for (int sub = 0; sub < 4; ++sub) {
                        const int r = rg * 4 + sub;
                        if (r < rows) {
                            const uint8_t * sb = raw + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 34u;
                            std::memcpy(&ds[sub], sb, 2);
                            std::memcpy(dq + static_cast<size_t>(sub) * 32u, sb + 2u, 32u);
                        } else {
                            ds[sub] = 0;
                            std::memset(dq + static_cast<size_t>(sub) * 32u, 0, 32u);
                        }
                    }
                }
            }
        };
        if (pool && n_rg >= 64) pool->parallel_chunks(n_rg, 64, pack_q8);
        else pack_q8(0, n_rg);
        has_q8_tile4 = true;
    }

    if (pack_tiles && type == GGML_Q4_0 && raw != nullptr && (cols % 32) == 0) {
        const int nb = cols / 32;
        const int n_rg = (rows + 3) / 4;
        q4_qs.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 64u);
        q4_scales.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 8u);
        uint8_t * dst_qs_base = q4_qs.as<uint8_t>();
        uint16_t * dst_sc_base = q4_scales.as<uint16_t>();

        auto pack_range = [&](int rg0, int rg1) {
            for (int rg = rg0; rg < rg1; ++rg) {
                for (int b = 0; b < nb; ++b) {
                    const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b);
                    uint8_t * dq = dst_qs_base + tidx * 64u;
                    uint16_t * ds = dst_sc_base + tidx * 4u;
                    for (int sub = 0; sub < 4; ++sub) {
                        const int r = rg * 4 + sub;
                        if (r < rows) {
                            const uint8_t * sb = raw + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 18u;
                            std::memcpy(&ds[sub], sb, 2);
                            std::memcpy(dq + static_cast<size_t>(sub) * 16u, sb + 2u, 16u);
                        } else {
                            ds[sub] = 0;
                            std::memset(dq + static_cast<size_t>(sub) * 16u, 0, 16u);
                        }
                    }
                }
            }
        };
        if (pool && n_rg >= 64) {
            pool->parallel_chunks(n_rg, 64, pack_range);
        } else {
            pack_range(0, n_rg);
        }
        has_q4_tile4 = true;
    }

    if (pack_tiles && type == 14u /* GGML_Q6_K */ && raw != nullptr && (cols % 256) == 0) {
        const int nb = cols / 256;
        const int n_rg = (rows + 3) / 4;
        q6_ql.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 512u);
        q6_qh.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 256u);
        q6_sc.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 64u);
        q6_d.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 8u);
        uint8_t * dst_ql = q6_ql.as<uint8_t>();
        uint8_t * dst_qh = q6_qh.as<uint8_t>();
        int8_t * dst_sc = q6_sc.as<int8_t>();
        uint16_t * dst_d16 = q6_d.as<uint16_t>();

        auto pack_q6 = [&](int rg0, int rg1) {
            for (int rg = rg0; rg < rg1; ++rg) {
                for (int k = 0; k < nb; ++k) {
                    const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(k);
                    uint8_t * dql = dst_ql + tidx * 512u;
                    uint8_t * dqh = dst_qh + tidx * 256u;
                    int8_t * dsc = dst_sc + tidx * 64u;
                    uint16_t * dd16 = dst_d16 + tidx * 4u;
                    for (int sub = 0; sub < 4; ++sub) {
                        const int r = rg * 4 + sub;
                        if (r < rows) {
                            const uint8_t * b = raw + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(k) * 210u;
                            for (int ch = 0; ch < 4; ++ch) {
                                std::memcpy(dql + (static_cast<size_t>(ch) * 4u + static_cast<size_t>(sub)) * 32u,
                                            b + static_cast<size_t>(ch) * 32u, 32u);
                            }
                            for (int n = 0; n < 2; ++n) {
                                std::memcpy(dqh + (static_cast<size_t>(n) * 4u + static_cast<size_t>(sub)) * 32u,
                                            b + 128u + static_cast<size_t>(n) * 32u, 32u);
                            }
                            std::memcpy(dsc + static_cast<size_t>(sub) * 16u, b + 192u, 16u);
                            std::memcpy(&dd16[sub], b + 208u, 2u);
                        } else {
                            dd16[sub] = 0;
                            std::memset(dsc + static_cast<size_t>(sub) * 16u, 0, 16u);
                            for (int ch = 0; ch < 4; ++ch) {
                                std::memset(dql + (static_cast<size_t>(ch) * 4u + static_cast<size_t>(sub)) * 32u, 0, 32u);
                            }
                            for (int n = 0; n < 2; ++n) {
                                std::memset(dqh + (static_cast<size_t>(n) * 4u + static_cast<size_t>(sub)) * 32u, 0, 32u);
                            }
                        }
                    }
                }
            }
        };
        if (pool && n_rg >= 64) {
            pool->parallel_chunks(n_rg, 64, pack_q6);
        } else {
            pack_q6(0, n_rg);
        }
        has_q6_tile4 = true;
    }

    if (pack_tiles && type == 12u /* GGML_Q4_K */ && raw != nullptr && (cols % 256) == 0) {
        const int nb = cols / 256;
        const int n_rg = (rows + 3) / 4;
        q4k_qs.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 512u);
        q4k_sc_mn.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 64u);
        q4k_dm.resize(static_cast<size_t>(n_rg) * static_cast<size_t>(nb) * 16u);
        uint8_t * dst_qs = q4k_qs.as<uint8_t>();
        int8_t * dst_sm = q4k_sc_mn.as<int8_t>();
        uint16_t * dst_dm16 = q4k_dm.as<uint16_t>();

        auto pack_q4k = [&](int rg0, int rg1) {
            for (int rg = rg0; rg < rg1; ++rg) {
                for (int k = 0; k < nb; ++k) {
                    const size_t tidx = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(k);
                    uint8_t * dq = dst_qs + tidx * 512u;
                    int8_t * dsm = dst_sm + tidx * 64u;
                    uint16_t * ddm16 = dst_dm16 + tidx * 8u;
                    for (int sub = 0; sub < 4; ++sub) {
                        const int r = rg * 4 + sub;
                        if (r < rows) {
                            const uint8_t * b = raw + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(k) * 144u;
                            std::memcpy(&ddm16[sub], b, 2u);
                            std::memcpy(&ddm16[4 + sub], b + 2u, 2u);
                            const uint8_t * sc = b + 4u;
                            int8_t * sm_r = dsm + static_cast<size_t>(sub) * 16u;
                            for (int j = 0; j < 4; ++j) {
                                sm_r[j] = static_cast<int8_t>(sc[j] & 63u);
                                sm_r[8 + j] = static_cast<int8_t>(sc[j + 4] & 63u);
                            }
                            for (int j = 4; j < 8; ++j) {
                                sm_r[j] = static_cast<int8_t>((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
                                sm_r[8 + j] = static_cast<int8_t>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
                            }
                            for (int jj = 0; jj < 4; ++jj) {
                                std::memcpy(dq + (static_cast<size_t>(jj) * 4u + static_cast<size_t>(sub)) * 32u,
                                            b + 16u + static_cast<size_t>(jj) * 32u, 32u);
                            }
                        } else {
                            ddm16[sub] = 0;
                            ddm16[4 + sub] = 0;
                            std::memset(dsm + static_cast<size_t>(sub) * 16u, 0, 16u);
                            for (int jj = 0; jj < 4; ++jj) {
                                std::memset(dq + (static_cast<size_t>(jj) * 4u + static_cast<size_t>(sub)) * 32u, 0, 32u);
                            }
                        }
                    }
                }
            }
        };
        if (pool && n_rg >= 64) {
            pool->parallel_chunks(n_rg, 64, pack_q4k);
        } else {
            pack_q4k(0, n_rg);
        }
        has_q4k_tile4 = true;
    }
}

CpuMat CpuMat::stack(const std::vector<const CpuMat *> & parts, CpuFastPool * pool) {
    if (parts.empty() || !parts[0] || !parts[0]->valid()) {
        throw std::invalid_argument("CpuMat::stack requires non-empty valid parts");
    }
    const uint32_t t = parts[0]->type;
    const int c = parts[0]->cols;
    const size_t rb = parts[0]->row_bytes;
    int total_rows = 0;
    for (const CpuMat * p : parts) {
        if (!p || !p->valid() || p->type != t || p->cols != c) {
            throw std::invalid_argument("CpuMat::stack incompatible matrix part");
        }
        total_rows += p->rows;
    }
    CpuMat out;
    out.owned_raw.resize(static_cast<size_t>(total_rows) * rb);
    uint8_t * dst = out.owned_raw.as<uint8_t>();
    size_t off = 0;
    for (const CpuMat * p : parts) {
        const size_t nbytes = static_cast<size_t>(p->rows) * rb;
        std::memcpy(dst + off, p->raw, nbytes);
        off += nbytes;
    }
    out.init_view(t, c, total_rows, out.owned_raw.p, pool);
    return out;
}

CpuMat CpuMat::from_f32_to_q8_0(const float * src, int n_cols, int n_rows, CpuFastPool * pool) {
    if (n_cols <= 0 || (n_cols % 32) != 0 || n_rows <= 0) {
        throw std::invalid_argument("from_f32_to_q8_0 requires cols divisible by 32");
    }
    const size_t rb = static_cast<size_t>(n_cols / 32) * 34u;
    CpuMat out;
    out.owned_raw.resize(static_cast<size_t>(n_rows) * rb);
    uint8_t * dst = out.owned_raw.as<uint8_t>();
    auto quant_rows = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            quantize_row_f32_to_q8_0(src + static_cast<size_t>(r) * static_cast<size_t>(n_cols),
                                     n_cols, dst + static_cast<size_t>(r) * rb);
        }
    };
    if (pool && n_rows >= 32) {
        pool->parallel_chunks(n_rows, 32, quant_rows);
    } else {
        quant_rows(0, n_rows);
    }
    out.init_view(GGML_Q8_0, n_cols, n_rows, out.owned_raw.p, pool);
    return out;
}

CpuMat CpuMat::from_bf16_to_q8_0(const uint16_t * src_bf16, int n_cols, int n_rows, CpuFastPool * pool) {
    if (n_cols <= 0 || (n_cols % 32) != 0 || n_rows <= 0) {
        throw std::invalid_argument("from_bf16_to_q8_0 requires cols divisible by 32");
    }
    const size_t rb = static_cast<size_t>(n_cols / 32) * 34u;
    CpuMat out;
    out.owned_raw.resize(static_cast<size_t>(n_rows) * rb);
    uint8_t * dst = out.owned_raw.as<uint8_t>();
    auto quant_rows = [&](int r0, int r1) {
        std::vector<float> row_f32(static_cast<size_t>(n_cols));
        for (int r = r0; r < r1; ++r) {
            cpu_bf16_to_f32(src_bf16 + static_cast<size_t>(r) * static_cast<size_t>(n_cols),
                            row_f32.data(), static_cast<size_t>(n_cols));
            quantize_row_f32_to_q8_0(row_f32.data(), n_cols, dst + static_cast<size_t>(r) * rb);
        }
    };
    if (pool && n_rows >= 32) {
        pool->parallel_chunks(n_rows, 32, quant_rows);
    } else {
        quant_rows(0, n_rows);
    }
    out.init_view(GGML_Q8_0, n_cols, n_rows, out.owned_raw.p, pool);
    return out;
}

void cpu_embed_row(const CpuMat & W, uint32_t row_id, float * dst, float scale) {
    if (!W.valid() || static_cast<int>(row_id) >= W.rows) {
        throw std::out_of_range("cpu_embed_row: token id outside embedding rows");
    }
    const uint8_t * src = W.raw + static_cast<size_t>(row_id) * W.row_bytes;
    dequantize_host(W.type, src, dst, W.cols);
    if (scale != 1.0f) {
        for (int i = 0; i < W.cols; ++i) dst[i] *= scale;
    }
}

void cpu_linear(
    const CpuMat & W,
    const float * X,
    int m,
    float * Y,
    int out_stride,
    bool accumulate,
    LinearScratch & scratch,
    CpuFastPool & pool
) {
    if (m <= 0 || !W.valid()) return;

    // Dense F32 / BF16 / F16 path
    if (W.type == GGML_F32 || W.type == GGML_BF16 || W.type == GGML_F16) {
        const int grain = std::max(8, (W.rows + pool.threads() * 4 - 1) / (pool.threads() * 4));
        pool.parallel_chunks(W.rows, grain, [&](int r0, int r1) {
#if defined(TQ_CPU_X86)
            if (cpu_has_avx2_fma_f16c()) {
                dense_rows_avx2(W, X, m, r0, r1, Y, out_stride, accumulate);
                return;
            }
#endif
            for (int r = r0; r < r1; ++r) {
                const uint8_t * row = W.raw + static_cast<size_t>(r) * W.row_bytes;
                for (int u = 0; u < m; ++u) {
                    const float s = dense_row_dot_scalar(W.type, row, W.cols, X + static_cast<size_t>(u) * static_cast<size_t>(W.cols));
                    float & dst = Y[static_cast<size_t>(u) * static_cast<size_t>(out_stride) + static_cast<size_t>(r)];
                    dst = accumulate ? (dst + s) : s;
                }
            }
        });
        return;
    }

    scratch.ensure_cols(m);

    // tqVrm Q8_0 pre-packed Q8Tile4 path (block = 32)
#if defined(TQ_CPU_X86)
    if (W.type == GGML_Q8_0 && W.has_q8_tile4 && cpu_has_avx2_fma_f16c()) {
        const bool par_q = (m >= 8 && static_cast<size_t>(m) * static_cast<size_t>(W.cols) >= 16384u);
        if (par_q) {
            pool.parallel_for(m, [&](int u) {
                cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(W.cols), W.cols, scratch.xq32[static_cast<size_t>(u)], 32, false);
            });
        } else {
            for (int u = 0; u < m; ++u) {
                cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(W.cols), W.cols, scratch.xq32[static_cast<size_t>(u)], 32, false);
            }
        }
        for (int u = 0; u < m; ++u) {
            scratch.x_ptrs[static_cast<size_t>(u)] = &scratch.xq32[static_cast<size_t>(u)];
            scratch.y_ptrs[static_cast<size_t>(u)] = Y + static_cast<size_t>(u) * static_cast<size_t>(out_stride);
        }
        const int n_rg = (W.rows + 3) / 4;
        const int grain_rg = std::max(8, (n_rg + pool.threads() * 2 - 1) / (pool.threads() * 2));
        pool.parallel_chunks(n_rg, grain_rg, [&](int rg0, int rg1) {
            q8_tile4_rows_mm_avx2(W, scratch.x_ptrs.data(), m, rg0, rg1, scratch.y_ptrs.data(), 0, accumulate);
        });
        return;
    }

    if (((W.type == 14u /* GGML_Q6_K */ && W.has_q6_tile4) ||
         (W.type == 12u /* GGML_Q4_K */ && W.has_q4k_tile4)) &&
        cpu_has_avx2_fma_f16c()) {
        const bool par_q = (m >= 8 && static_cast<size_t>(m) * static_cast<size_t>(W.cols) >= 16384u);
        if (par_q) {
            pool.parallel_for(m, [&](int u) {
                cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(W.cols), W.cols, scratch.xq256[static_cast<size_t>(u)], 256, false);
            });
        } else {
            for (int u = 0; u < m; ++u) {
                cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(W.cols), W.cols, scratch.xq256[static_cast<size_t>(u)], 256, false);
            }
        }
        for (int u = 0; u < m; ++u) {
            scratch.x_ptrs[static_cast<size_t>(u)] = &scratch.xq256[static_cast<size_t>(u)];
            scratch.y_ptrs[static_cast<size_t>(u)] = Y + static_cast<size_t>(u) * static_cast<size_t>(out_stride);
        }
        const int n_rg = (W.rows + 3) / 4;
        const int grain_rg = std::max(8, (n_rg + pool.threads() * 4 - 1) / (pool.threads() * 4));
        if (W.has_q6_tile4) {
            pool.parallel_chunks(n_rg, grain_rg, [&](int rg0, int rg1) {
                q6_tile4_rows_mm_avx2(W, scratch.x_ptrs.data(), m, rg0, rg1, scratch.y_ptrs.data(), accumulate);
            });
        } else {
            pool.parallel_chunks(n_rg, grain_rg, [&](int rg0, int rg1) {
                q4k_tile4_rows_mm_avx2(W, scratch.x_ptrs.data(), m, rg0, rg1, scratch.y_ptrs.data(), accumulate);
            });
        }
        return;
    }
#endif

    // tqVrm Q4_0 pre-packed Q4Tile4 path (block = 32)
    if (W.type == GGML_Q4_0) {
        const bool par_q = (m >= 8 && static_cast<size_t>(m) * static_cast<size_t>(W.cols) >= 16384u);
        if (par_q) {
            pool.parallel_for(m, [&](int u) {
                cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(W.cols), W.cols, scratch.xq32[static_cast<size_t>(u)], 32, false);
            });
        } else {
            for (int u = 0; u < m; ++u) {
                cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(W.cols), W.cols, scratch.xq32[static_cast<size_t>(u)], 32, false);
            }
        }
        for (int u = 0; u < m; ++u) {
            scratch.x_ptrs[static_cast<size_t>(u)] = &scratch.xq32[static_cast<size_t>(u)];
            scratch.y_ptrs[static_cast<size_t>(u)] = Y + static_cast<size_t>(u) * static_cast<size_t>(out_stride);
        }

#if defined(TQ_CPU_X86)
        if (W.has_q4_tile4 && cpu_has_avx2_fma_f16c()) {
            const int n_rg = (W.rows + 3) / 4;
            const int grain_rg = std::max(4, (n_rg + pool.threads() * 4 - 1) / (pool.threads() * 4));
            pool.parallel_chunks(n_rg, grain_rg, [&](int rg0, int rg1) {
                constexpr int kL2TileRg = 16;
                for (int tr = rg0; tr < rg1; tr += kL2TileRg) {
                    const int te = std::min(rg1, tr + kL2TileRg);
                    int j = 0;
                    for (; j + 4 <= m; j += 4) {
                        q4_tile4_rows_avx2<4>(W, scratch.x_ptrs.data() + j, tr, te, scratch.y_ptrs.data() + j, 0, accumulate);
                    }
                    for (; j + 2 <= m; j += 2) {
                        q4_tile4_rows_avx2<2>(W, scratch.x_ptrs.data() + j, tr, te, scratch.y_ptrs.data() + j, 0, accumulate);
                    }
                    for (; j < m; ++j) {
                        q4_tile4_rows_avx2<1>(W, scratch.x_ptrs.data() + j, tr, te, scratch.y_ptrs.data() + j, 0, accumulate);
                    }
                }
            });
            return;
        }
#endif
        const int grain = std::max(16, (W.rows + pool.threads() * 4 - 1) / (pool.threads() * 4));
        pool.parallel_chunks(W.rows, grain, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const uint8_t * row = W.raw + static_cast<size_t>(r) * W.row_bytes;
                for (int u = 0; u < m; ++u) {
                    const float s = q4_0_row_dot_scalar(row, W.cols, scratch.xq32[static_cast<size_t>(u)]);
                    float & dst = Y[static_cast<size_t>(u) * static_cast<size_t>(out_stride) + static_cast<size_t>(r)];
                    dst = accumulate ? (dst + s) : s;
                }
            }
        });
        return;
    }

    // K-quant / Q8_0 / NVFP4 path via tqllm::cpu::{kq_matvec, kq_matmul}
    const int act_blk = (W.type == GGML_Q8_0 || W.type == 40u) ? 32 : 256;
    const bool need_qk = (W.type == cpu::kK4 || W.type == cpu::kK5 || W.type == cpu::kK6);
    auto & xvec = (act_blk == 32) ? scratch.xq32 : scratch.xq256;
    if (m >= 8 && static_cast<size_t>(m) * static_cast<size_t>(W.cols) >= 16384u) {
        pool.parallel_for(m, [&](int u) {
            cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(W.cols), W.cols, xvec[static_cast<size_t>(u)], act_blk, need_qk);
        });
    } else {
        for (int u = 0; u < m; ++u) {
            cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(W.cols), W.cols, xvec[static_cast<size_t>(u)], act_blk, need_qk);
        }
    }
    for (int u = 0; u < m; ++u) {
        scratch.x_ptrs[static_cast<size_t>(u)] = &xvec[static_cast<size_t>(u)];
    }

    const int grain = std::max(16, ((W.rows + pool.threads() * 4 - 1) / (pool.threads() * 4) + 3) & ~3);
    pool.parallel_chunks(W.rows, grain, [&](int r0, int r1) {
        const int nr = r1 - r0;
        if (!accumulate) {
            if (m == 1) {
                cpu::kq_matvec(W.type, W.raw, W.cols, xvec[0], r0, r1, Y + r0);
            } else if (m <= 64) {
                float * yp_stack[64];
                for (int u = 0; u < m; ++u) {
                    yp_stack[u] = Y + static_cast<size_t>(u) * static_cast<size_t>(out_stride) + r0;
                }
                cpu::kq_matmul(W.type, W.raw, W.cols, scratch.x_ptrs.data(), m, r0, r1, yp_stack);
            } else {
                std::vector<float *> yp(static_cast<size_t>(m));
                for (int u = 0; u < m; ++u) {
                    yp[static_cast<size_t>(u)] = Y + static_cast<size_t>(u) * static_cast<size_t>(out_stride) + r0;
                }
                cpu::kq_matmul(W.type, W.raw, W.cols, scratch.x_ptrs.data(), m, r0, r1, yp.data());
            }
        } else {
            std::vector<float> tmp(static_cast<size_t>(m) * static_cast<size_t>(nr));
            if (m == 1) {
                cpu::kq_matvec(W.type, W.raw, W.cols, xvec[0], r0, r1, tmp.data());
                float * dst = Y + r0;
                for (int i = 0; i < nr; ++i) dst[i] += tmp[static_cast<size_t>(i)];
            } else {
                std::vector<float *> yp(static_cast<size_t>(m));
                for (int u = 0; u < m; ++u) {
                    yp[static_cast<size_t>(u)] = tmp.data() + static_cast<size_t>(u) * static_cast<size_t>(nr);
                }
                cpu::kq_matmul(W.type, W.raw, W.cols, scratch.x_ptrs.data(), m, r0, r1, yp.data());
                for (int u = 0; u < m; ++u) {
                    float * dst = Y + static_cast<size_t>(u) * static_cast<size_t>(out_stride) + r0;
                    const float * src = yp[static_cast<size_t>(u)];
                    for (int i = 0; i < nr; ++i) dst[i] += src[i];
                }
            }
        }
    });
}

void cpu_linear_group(
    const CpuLinearOut * outs,
    int n_outs,
    const float * X,
    int m,
    LinearScratch & scratch,
    CpuFastPool & pool
) {
    if (m <= 0 || n_outs <= 0 || !outs) return;

    constexpr int kMaxGroupOuts = 16;
    CpuLinearOut valid[kMaxGroupOuts];
    int n_v = 0;
    for (int i = 0; i < n_outs && n_v < kMaxGroupOuts; ++i) {
        if (outs[i].W && outs[i].W->valid() && outs[i].Y) {
            valid[n_v++] = outs[i];
        }
    }
    if (n_v == 0) return;
    if (n_v == 1) {
        cpu_linear(*valid[0].W, X, m, valid[0].Y, valid[0].out_stride, valid[0].accumulate, scratch, pool);
        return;
    }

#if defined(TQ_CPU_X86)
    bool fast_ok = (n_v <= kMaxGroupOuts) && cpu_has_avx2_fma_f16c();
    const int cols = valid[0].W->cols;
    bool need_q256 = false;
    for (int i = 0; i < n_v && fast_ok; ++i) {
        const CpuMat & W = *valid[i].W;
        const bool is_dense = (W.type == GGML_F32 || W.type == GGML_BF16 || W.type == GGML_F16);
        const bool is_tile = (W.type == 14u && W.has_q6_tile4) || (W.type == 12u && W.has_q4k_tile4);
        if (W.cols != cols || (!is_dense && !is_tile)) {
            fast_ok = false;
        }
        if (is_tile) need_q256 = true;
    }
    if (fast_ok) {
        if (need_q256) {
            scratch.ensure_cols(m);
            const bool par_q = (m >= 8 && static_cast<size_t>(m) * static_cast<size_t>(cols) >= 16384u);
            if (par_q) {
                pool.parallel_for(m, [&](int u) {
                    cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(cols), cols, scratch.xq256[static_cast<size_t>(u)], 256, false);
                });
            } else {
                for (int u = 0; u < m; ++u) {
                    cpu::quantize_x(X + static_cast<size_t>(u) * static_cast<size_t>(cols), cols, scratch.xq256[static_cast<size_t>(u)], 256, false);
                }
            }
            for (int u = 0; u < m; ++u) {
                scratch.x_ptrs[static_cast<size_t>(u)] = &scratch.xq256[static_cast<size_t>(u)];
            }
        }
        int rg_start[kMaxGroupOuts + 1];
        rg_start[0] = 0;
        for (int i = 0; i < n_v; ++i) {
            rg_start[i + 1] = rg_start[i] + ((valid[i].W->rows + 3) / 4);
        }
        const int total_rg = rg_start[n_v];
        const int grain_rg = std::max(8, (total_rg + pool.threads() * 4 - 1) / (pool.threads() * 4));
        pool.parallel_chunks(total_rg, grain_rg, [&](int g0, int g1) {
            for (int i = 0; i < n_v; ++i) {
                const int lo = std::max(g0, rg_start[i]);
                const int hi = std::min(g1, rg_start[i + 1]);
                if (lo >= hi) continue;
                const int rg0 = lo - rg_start[i];
                const int rg1 = hi - rg_start[i];
                const CpuLinearOut & O = valid[i];
                if (O.W->has_q6_tile4 || O.W->has_q4k_tile4) {
                    for (int u0 = 0; u0 < m; u0 += 1024) {
                        const int mc = std::min(1024, m - u0);
                        float * yp_local[1024];
                        for (int u = 0; u < mc; ++u) {
                            yp_local[u] = O.Y + static_cast<size_t>(u0 + u) * static_cast<size_t>(O.out_stride);
                        }
                        if (O.W->has_q6_tile4) {
                            q6_tile4_rows_mm_avx2(*O.W, scratch.x_ptrs.data() + u0, mc, rg0, rg1, yp_local, O.accumulate);
                        } else {
                            q4k_tile4_rows_mm_avx2(*O.W, scratch.x_ptrs.data() + u0, mc, rg0, rg1, yp_local, O.accumulate);
                        }
                    }
                } else {
                    const int r0 = rg0 * 4;
                    const int r1 = std::min(O.W->rows, rg1 * 4);
                    if (r0 < r1) {
                        dense_rows_avx2(*O.W, X, m, r0, r1, O.Y, O.out_stride, O.accumulate);
                    }
                }
            }
        });
        return;
    }
#endif

    for (int i = 0; i < n_outs; ++i) {
        if (outs[i].W && outs[i].W->valid() && outs[i].Y) {
            cpu_linear(*outs[i].W, X, m, outs[i].Y, outs[i].out_stride, outs[i].accumulate, scratch, pool);
        }
    }
}

void cpu_linear_rows(
    const CpuMat & W,
    const float * x,
    const uint32_t * row_ids,
    int n_ids,
    float * out,
    LinearScratch & scratch
) {
    if (n_ids <= 0 || !W.valid()) return;
    if (W.type == GGML_F32 || W.type == GGML_BF16 || W.type == GGML_F16) {
        for (int j = 0; j < n_ids; ++j) {
            const uint32_t rid = row_ids[j];
            if (static_cast<int>(rid) >= W.rows) throw std::out_of_range("cpu_linear_rows: row_id out of range");
            out[j] = dense_row_dot_scalar(W.type, W.raw + static_cast<size_t>(rid) * W.row_bytes, W.cols, x);
        }
        return;
    }
    scratch.ensure_cols(1);
    if (W.type == GGML_Q4_0) {
        cpu::quantize_x(x, W.cols, scratch.xq32[0], 32, false);
        for (int j = 0; j < n_ids; ++j) {
            const uint32_t rid = row_ids[j];
            if (static_cast<int>(rid) >= W.rows) throw std::out_of_range("cpu_linear_rows: row_id out of range");
            out[j] = q4_0_row_dot_scalar(W.raw + static_cast<size_t>(rid) * W.row_bytes, W.cols, scratch.xq32[0]);
        }
        return;
    }
    const int act_blk = (W.type == GGML_Q8_0 || W.type == 40u) ? 32 : 256;
    const bool need_qk = (W.type == cpu::kK4 || W.type == cpu::kK5 || W.type == cpu::kK6);
    auto & xq = (act_blk == 32) ? scratch.xq32[0] : scratch.xq256[0];
    cpu::quantize_x(x, W.cols, xq, act_blk, need_qk);
    for (int j = 0; j < n_ids; ++j) {
        const uint32_t rid = row_ids[j];
        if (static_cast<int>(rid) >= W.rows) throw std::out_of_range("cpu_linear_rows: row_id out of range");
        cpu::kq_matvec(W.type, W.raw, W.cols, xq, static_cast<int>(rid), static_cast<int>(rid) + 1, &out[j]);
    }
}

}  // namespace tqllm::cpu_backend
