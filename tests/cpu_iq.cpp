// Bank-packed CPU IQ / Q2_K / Q3_K / NVFP4G exact FP32-activation matmul tests (src/experts/cpu_iq.hpp):
// verifies all 12 bank formats against dequantize_host() FP32 dot product, AVX2 vs scalar agreement across
// m = 1..7, sub-range [r0, r1) slicing, invalid-argument validation, and single-thread bandwidth.
#include "cpu_iq.hpp"
#include "dequant.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void unpack_q3k_scales(const uint8_t * sc, int8_t out[16]) {
    uint32_t aux[4];
    std::memcpy(aux, sc, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
    aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
    aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    const auto * s = reinterpret_cast<const uint8_t *>(aux);
    for (int i = 0; i < 16; ++i) out[i] = int8_t(int(s[i]) - 32);
}

// Generate random valid GGUF raw bytes and repack them into bank-packed (W, aux) matching q4.cpp::load_into().
void make_raw_and_bank(uint32_t ty, int rows, int cols, std::mt19937 & rng,
                       std::vector<uint8_t> & raw, std::vector<uint8_t> & W, std::vector<uint8_t> & aux) {
    const int64_t rb = tqllm::cpu::iq_bank_row_bytes(ty, cols);
    const int64_t ab = tqllm::cpu::iq_bank_aux_row_bytes(ty, cols);
    W.assign(size_t(rb * rows), 0);
    aux.assign(size_t(ab * rows), 0);

    auto put16 = [](uint8_t * p, uint16_t v) { std::memcpy(p, &v, 2); };
    auto rand_h16 = [&]() -> uint16_t { return uint16_t(0x1800u + (rng() % 0x0800u)); };

    if (ty == tqllm::GGML_NVFP4G) {
        const int nb = cols / 128;
        raw.resize(size_t(rows) * size_t(nb) * 76u);
        for (int r = 0; r < rows; ++r) {
            const float gscale = 0.05f + 0.01f * float(r % 7);
            uint8_t * wr = W.data() + size_t(r) * size_t(rb);
            uint8_t * ar = aux.data() + size_t(r) * size_t(ab);
            for (int b = 0; b < nb; ++b) {
                uint8_t * blk = raw.data() + (size_t(r) * size_t(nb) + size_t(b)) * 76u;
                std::memcpy(blk, &gscale, 4);
                for (int g = 0; g < 8; ++g) blk[4 + g] = uint8_t(0x20u + (rng() % 0x38u));
                for (int j = 0; j < 64; ++j) blk[12 + j] = uint8_t(rng());
                std::memcpy(ar + b * 8, blk + 4, 8);
                std::memcpy(wr + b * 64, blk + 12, 64);
            }
            std::memcpy(ar + cols / 16, &gscale, 4);
        }
        return;
    }

    if (ty == tqllm::GGML_IQ4_NL) {
        const int64_t nb = int64_t(rows) * int64_t(cols) / 32;
        raw.resize(size_t(nb) * 18u);
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t * blk = raw.data() + size_t(b) * 18u;
            for (int j = 0; j < 18; ++j) blk[j] = uint8_t(rng());
            put16(blk, rand_h16());
            uint8_t * w = W.data() + size_t(b) * 16u;
            uint8_t * d = aux.data() + size_t(b) * 2u;
            std::memcpy(d, blk, 2);
            const uint8_t * qs = blk + 2;
            auto q = [&](int e) { return e < 16 ? (qs[e] & 0xF) : (qs[e - 16] >> 4); };
            for (int j = 0; j < 16; ++j) w[j] = uint8_t(q(2 * j) | (q(2 * j + 1) << 4));
        }
        return;
    }

    auto raw_256_block_bytes = [](uint32_t t) -> size_t {
        switch (t) {
            case tqllm::GGML_Q2_K:     return 84;
            case tqllm::GGML_Q3_K:     return 110;
            case tqllm::GGML_IQ2_XXS:  return 66;
            case tqllm::GGML_IQ2_XS:   return 74;
            case tqllm::GGML_IQ2_S:    return 82;
            case tqllm::GGML_IQ3_XXS:  return 98;
            case tqllm::GGML_IQ3_S:    return 110;
            case tqllm::GGML_IQ1_S:    return 50;
            case tqllm::GGML_IQ1_M:    return 56;
            case tqllm::GGML_IQ4_XS:   return 136;
            default:                   return 0;
        }
    };
    const size_t bbytes = raw_256_block_bytes(ty);
    check(bbytes > 0, "256-elem block layout");
    const int64_t nb = int64_t(rows) * int64_t(cols) / 256;
    raw.resize(size_t(nb) * bbytes);
    const size_t w_blk = size_t(rb / (cols / 256));
    const size_t a_blk = size_t(ab / (cols / 256));

    for (int64_t b = 0; b < nb; ++b) {
        uint8_t * blk = raw.data() + size_t(b) * size_t(bbytes);
        for (size_t j = 0; j < size_t(bbytes); ++j) blk[j] = uint8_t(rng());
        uint8_t * w = W.data() + size_t(b) * w_blk;
        uint8_t * a = aux.data() + size_t(b) * a_blk;
        switch (ty) {
            case tqllm::GGML_Q2_K: {
                put16(blk + 80, rand_h16());
                put16(blk + 82, rand_h16());
                std::memcpy(a, blk, 16);
                std::memcpy(a + 16, blk + 80, 4);
                std::memset(w, 0, 64);
                for (int e = 0; e < 256; ++e) {
                    const uint32_t q = (blk[16 + (e / 128) * 32 + e % 32] >> (2 * ((e % 128) / 32))) & 3u;
                    const int word = (e / 32) * 2 + (e % 32) / 16, ei = e % 16;
                    w[word * 4 + (2 * ei) / 8] |= uint8_t(q << ((2 * ei) % 8));
                }
                break;
            }
            case tqllm::GGML_Q3_K: {
                put16(blk + 108, rand_h16());
                std::memset(w, 0, 96);
                unpack_q3k_scales(blk + 96, reinterpret_cast<int8_t *>(a));
                std::memcpy(a + 16, blk + 108, 2);
                a[18] = a[19] = 0;
                for (int e = 0; e < 256; ++e) {
                    const int n = e / 128, j = (e % 128) / 32, wi = e % 32;
                    const int code = ((blk[32 + 32 * n + wi] >> (2 * j)) & 3) | (((blk[wi] >> (4 * n + j)) & 1) << 2);
                    uint8_t * o = w + (e / 32) * 12;
                    const int g = (e % 32) / 16, ei = e % 16, u = ei / 4, jj = ei % 4;
                    o[g * 4 + jj] |= uint8_t((code & 3) << (2 * u));
                    o[8 + jj] |= uint8_t((code >> 2) << (u + 4 * g));
                }
                break;
            }
            case tqllm::GGML_IQ2_XXS:
                put16(blk, rand_h16());
                std::memcpy(a, blk, 2);
                a[2] = a[3] = 0;
                std::memcpy(w, blk + 2, 64);
                break;
            case tqllm::GGML_IQ2_XS:
                put16(blk, rand_h16());
                std::memcpy(a, blk, 2);
                a[2] = a[3] = 0;
                std::memcpy(a + 4, blk + 66, 8);
                std::memcpy(w, blk + 2, 64);
                break;
            case tqllm::GGML_IQ2_S:
                put16(blk, rand_h16());
                std::memcpy(a, blk, 2);
                std::memcpy(a + 2, blk + 66, 16);
                a[18] = a[19] = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    std::memcpy(w + ib * 8, blk + 2 + ib * 4, 4);
                    std::memcpy(w + ib * 8 + 4, blk + 34 + ib * 4, 4);
                }
                break;
            case tqllm::GGML_IQ3_XXS:
                put16(blk, rand_h16());
                for (int ib = 0; ib < 8; ++ib) {
                    std::memcpy(w + ib * 12, blk + 2 + ib * 8, 8);
                    std::memcpy(w + ib * 12 + 8, blk + 66 + ib * 4, 4);
                }
                std::memcpy(a, blk, 2);
                a[2] = a[3] = 0;
                break;
            case tqllm::GGML_IQ3_S:
                put16(blk, rand_h16());
                for (int ib = 0; ib < 8; ++ib) {
                    std::memcpy(w + ib * 12, blk + 2 + ib * 8, 8);
                    std::memcpy(w + ib * 12 + 8, blk + 74 + ib * 4, 4);
                }
                std::memcpy(a, blk, 2);
                std::memcpy(a + 2, blk + 66, 8);
                std::memcpy(a + 10, blk + 106, 4);
                a[14] = a[15] = 0;
                break;
            case tqllm::GGML_IQ1_S:
                put16(blk, rand_h16());
                std::memcpy(a, blk, 2);
                std::memcpy(a + 2, blk + 34, 16);
                a[18] = a[19] = 0;
                std::memcpy(w, blk + 2, 32);
                break;
            case tqllm::GGML_IQ1_M: {
                const uint16_t d = rand_h16();
                for (int s = 0; s < 4; ++s) {
                    const uint16_t lo12 = uint16_t(rng() & 0x0FFFu);
                    const uint16_t v = uint16_t((((d >> (4 * s)) & 0xFu) << 12) | lo12);
                    put16(blk + 48 + s * 2, v);
                }
                std::memcpy(w, blk, 32);
                std::memcpy(a, blk + 32, 16);
                std::memcpy(a + 16, blk + 48, 8);
                break;
            }
            case tqllm::GGML_IQ4_XS:
                put16(blk, rand_h16());
                std::memcpy(a, blk, 8);
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t * qs = blk + 8 + ib * 16;
                    auto q = [&](int e) { return e < 16 ? (qs[e] & 0xF) : (qs[e - 16] >> 4); };
                    for (int j = 0; j < 16; ++j) w[ib * 16 + j] = uint8_t(q(2 * j) | (q(2 * j + 1) << 4));
                }
                break;
            default:
                throw std::logic_error("unexpected format");
        }
    }
}

void dequant_nvfp4g_row(const uint8_t * raw_row, int cols, float * out) {
    static const float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                    0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    auto e4m3 = [](uint8_t b) {
        const int sg = b >> 7, e = (b >> 3) & 15, m = b & 7;
        const float v = e == 0 ? (float(m) / 8.f) * std::ldexp(1.f, -6) : (1.f + float(m) / 8.f) * std::ldexp(1.f, e - 7);
        return sg ? -v : v;
    };
    const int nb = cols / 128;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_row + size_t(b) * 76u;
        float gs = 0.f;
        std::memcpy(&gs, blk, 4);
        for (int g = 0; g < 8; ++g) {
            const float d = gs * e4m3(blk[4 + g]);
            const uint8_t * wb = blk + 12 + g * 8;
            for (int j = 0; j < 8; ++j) {
                out[b * 128 + g * 16 + 2 * j] = d * kE2M1[wb[j] & 0xFu];
                out[b * 128 + g * 16 + 2 * j + 1] = d * kE2M1[wb[j] >> 4];
            }
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    std::mt19937 rng(42);
    const uint32_t types[] = {
        tqllm::GGML_Q2_K, tqllm::GGML_Q3_K,
        tqllm::GGML_IQ2_XXS, tqllm::GGML_IQ2_XS, tqllm::GGML_IQ3_XXS,
        tqllm::GGML_IQ1_S, tqllm::GGML_IQ4_NL, tqllm::GGML_IQ3_S,
        tqllm::GGML_IQ2_S, tqllm::GGML_IQ4_XS, tqllm::GGML_IQ1_M,
        tqllm::GGML_NVFP4G,
    };

    check(!tqllm::cpu::iq_bank_supported(tqllm::GGML_F16), "F16 not supported");
    check(!tqllm::cpu::iq_bank_supported(tqllm::GGML_Q4_K), "Q4_K handled by cpu_kquant, not cpu_iq");
    check(tqllm::cpu::iq_bank_row_bytes(tqllm::GGML_IQ2_S, 128) == 0, "IQ2_S rejects cols=128");
    check(tqllm::cpu::iq_bank_row_bytes(tqllm::GGML_IQ4_NL, 128) == 64, "IQ4_NL accepts cols=128");
    check(tqllm::cpu::iq_bank_row_bytes(tqllm::GGML_NVFP4G, 128) == 64, "NVFP4G accepts cols=128");

    const int rows = 40;
    const int r0 = 7, r1 = 36;  // odd-length sub-range (29 rows)
    std::normal_distribution<float> nd(0.f, 1.f);

    for (uint32_t ty : types) {
        check(tqllm::cpu::iq_bank_supported(ty), "type supported");
        const int cols = (ty == tqllm::GGML_IQ4_NL || ty == tqllm::GGML_NVFP4G) ? 384 : 512;
        std::vector<uint8_t> raw, W, aux;
        make_raw_and_bank(ty, rows, cols, rng, raw, W, aux);

        constexpr int kMaxM = 7;
        std::vector<std::vector<float>> xs(kMaxM, std::vector<float>(size_t(cols)));
        for (int t = 0; t < kMaxM; ++t)
            for (float & v : xs[size_t(t)]) v = nd(rng);

        // Reference FP32 dot product via dequantize_host / dequant_nvfp4g_row.
        std::vector<std::vector<double>> exact(kMaxM, std::vector<double>(size_t(r1 - r0), 0.0));
        std::vector<float> wrow(static_cast<size_t>(cols), 0.f);
        const size_t raw_row_b = raw.size() / size_t(rows);
        for (int r = r0; r < r1; ++r) {
            if (ty == tqllm::GGML_NVFP4G)
                dequant_nvfp4g_row(raw.data() + size_t(r) * raw_row_b, cols, wrow.data());
            else
                tqllm::dequantize_host(ty, raw.data() + size_t(r) * raw_row_b, wrow.data(), cols);
            for (int t = 0; t < kMaxM; ++t) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) s += double(wrow[size_t(c)]) * double(xs[size_t(t)][size_t(c)]);
                exact[size_t(t)][size_t(r - r0)] = s;
            }
        }

        double max_ref_err = 0.0, max_ref_scale = 0.0, max_simd_err = 0.0;
        for (int m = 1; m <= kMaxM; ++m) {
            std::vector<const float *> xp(static_cast<size_t>(m), nullptr);
            std::vector<std::vector<float>> ys(static_cast<size_t>(m), std::vector<float>(static_cast<size_t>(r1 - r0), -99.f));
            std::vector<std::vector<float>> yf(static_cast<size_t>(m), std::vector<float>(static_cast<size_t>(r1 - r0), -99.f));
            std::vector<float *> ysp(static_cast<size_t>(m), nullptr), yfp(static_cast<size_t>(m), nullptr);
            for (int t = 0; t < m; ++t) {
                xp[size_t(t)] = xs[size_t(t)].data();
                ysp[size_t(t)] = ys[size_t(t)].data();
                yfp[size_t(t)] = yf[size_t(t)].data();
            }
            tqllm::cpu::iq_bank_matmul_scalar(ty, W.data(), aux.data(), cols, xp.data(), m, r0, r1, ysp.data());
            tqllm::cpu::iq_bank_matmul(ty, W.data(), aux.data(), cols, xp.data(), m, r0, r1, yfp.data());
            for (int t = 0; t < m; ++t) {
                for (int i = 0; i < r1 - r0; ++i) {
                    const double ex = exact[size_t(t)][size_t(i)];
                    const double sc = ys[size_t(t)][size_t(i)];
                    const double fa = yf[size_t(t)][size_t(i)];
                    max_ref_scale = std::max(max_ref_scale, std::fabs(ex));
                    max_ref_err = std::max(max_ref_err, std::fabs(sc - ex));
                    max_simd_err = std::max(max_simd_err, std::fabs(fa - sc));
                }
            }
        }
        const double rel_ref = max_ref_err / std::max(1.0, max_ref_scale);
        const double rel_simd = max_simd_err / std::max(1.0, max_ref_scale);
        std::printf("type %3u (cols=%d): scalar-vs-dequant rel=%.2e, avx2-vs-scalar rel=%.2e\n",
                    ty, cols, rel_ref, rel_simd);
        if (!std::isfinite(rel_ref) || rel_ref > 1e-4) {
            std::fprintf(stderr, "FAIL type %u: scalar-vs-dequant rel=%.3e > 1e-4\n", ty, rel_ref);
            ++g_failures;
        }
        if (!std::isfinite(rel_simd) || rel_simd > 1e-5) {
            std::fprintf(stderr, "FAIL type %u: avx2-vs-scalar rel=%.3e > 1e-5\n", ty, rel_simd);
            ++g_failures;
        }

        // Q8_K int8-activation AVX2 path: check accuracy vs exact FP32 reference across m = 1..kMaxM,
        // bitwise agreement of every token t in [0, m) against singleton m = 1, all-zero inputs, and validation.
        if (tqllm::cpu::iq_bank_q8_supported(ty)) {
            const int act_blk = tqllm::cpu::iq_bank_q8_act_block(ty);
            check(act_blk == (ty == tqllm::GGML_IQ4_NL ? 32 : 256), "iq_bank_q8_act_block matches format");
            std::vector<tqllm::cpu::Xq> xqs(kMaxM);
            std::vector<std::vector<float>> y_solo(kMaxM, std::vector<float>(static_cast<size_t>(r1 - r0), -99.f));
            for (int t = 0; t < kMaxM; ++t) {
                tqllm::cpu::quantize_x(xs[size_t(t)].data(), cols, xqs[size_t(t)], act_blk, /*fill_qk=*/false);
                const tqllm::cpu::Xq * sxp = &xqs[size_t(t)];
                float * syp = y_solo[size_t(t)].data();
                tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), cols, &sxp, 1, r0, r1, &syp);
            }

            double sum_err2 = 0.0, sum_ref2 = 0.0;
            for (int m = 1; m <= kMaxM; ++m) {
                std::vector<const tqllm::cpu::Xq *> xqp(static_cast<size_t>(m), nullptr);
                std::vector<std::vector<float>> yq(static_cast<size_t>(m), std::vector<float>(static_cast<size_t>(r1 - r0), -99.f));
                std::vector<float *> yqp(static_cast<size_t>(m), nullptr);
                for (int t = 0; t < m; ++t) {
                    xqp[size_t(t)] = &xqs[size_t(t)];
                    yqp[size_t(t)] = yq[size_t(t)].data();
                }
                tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), cols, xqp.data(), m, r0, r1, yqp.data());
                for (int t = 0; t < m; ++t) {
                    check(std::memcmp(yq[size_t(t)].data(), y_solo[size_t(t)].data(),
                                      size_t(r1 - r0) * sizeof(float)) == 0,
                          "q8 batched token matches singleton m=1 bit-identically");
                    for (int i = 0; i < r1 - r0; ++i) {
                        const double ex = exact[size_t(t)][size_t(i)];
                        const double qv = yq[size_t(t)][size_t(i)];
                        const double d = qv - ex;
                        sum_err2 += d * d;
                        sum_ref2 += ex * ex;
                    }
                }
            }
            const double q8_rel_rms = std::sqrt(sum_err2 / std::max(1e-12, sum_ref2));
            std::printf("type %3u q8 (act_blk=%3d): rel_rms=%.2e\n", ty, act_blk, q8_rel_rms);
            if (!std::isfinite(q8_rel_rms) || q8_rel_rms > 1.5e-2) {
                std::fprintf(stderr, "FAIL type %u: q8 rel_rms=%.3e > 1.5e-2\n", ty, q8_rel_rms);
                ++g_failures;
            }

            // All-zero input vector must produce exact zero outputs.
            {
                std::vector<float> zeros(size_t(cols), 0.f);
                tqllm::cpu::Xq zq;
                tqllm::cpu::quantize_x(zeros.data(), cols, zq, act_blk, /*fill_qk=*/false);
                const tqllm::cpu::Xq * zxp = &zq;
                std::vector<float> zy(static_cast<size_t>(r1 - r0), -1.f);
                float * zyp = zy.data();
                tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), cols, &zxp, 1, r0, r1, &zyp);
                bool all_zero = true;
                for (float v : zy) all_zero = all_zero && (v == 0.f);
                check(all_zero, "q8 all-zero activation yields exact zero output");
            }

            // Validation: mismatched Xq::block, truncated buffers, and null row pointers must throw.
            auto expect_q8_throw = [&](const tqllm::cpu::Xq * xp_arg, float * yp_arg, const char * msg) {
                bool threw_v = false;
                try {
                    tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), cols, &xp_arg, 1, 0, 1, &yp_arg);
                } catch (const std::invalid_argument &) {
                    threw_v = true;
                }
                check(threw_v, msg);
            };
            float yq0[1] = {};
            tqllm::cpu::Xq bad_blk;
            tqllm::cpu::quantize_x(xs[0].data(), cols, bad_blk, act_blk == 256 ? 32 : 256, false);
            expect_q8_throw(&bad_blk, yq0, "q8 mismatched Xq::block throws invalid_argument");
            expect_q8_throw(&xqs[0], nullptr, "q8 null y[j] throws invalid_argument");
            expect_q8_throw(nullptr, yq0, "q8 null x[j] throws invalid_argument");
            tqllm::cpu::Xq bad_q = xqs[0]; bad_q.q.pop_back();
            expect_q8_throw(&bad_q, yq0, "q8 truncated Xq::q throws invalid_argument");
            tqllm::cpu::Xq bad_d = xqs[0]; bad_d.d.pop_back();
            expect_q8_throw(&bad_d, yq0, "q8 truncated Xq::d throws invalid_argument");
            if (ty == tqllm::GGML_IQ1_S || ty == tqllm::GGML_Q2_K || ty == tqllm::GGML_Q3_K) {
                tqllm::cpu::Xq bad_s16 = xqs[0]; bad_s16.sum16.pop_back();
                expect_q8_throw(&bad_s16, yq0, "q8 truncated Xq::sum16 throws invalid_argument");
            }
        } else if (ty == tqllm::GGML_NVFP4G) {
            tqllm::cpu::Xq xq;
            tqllm::cpu::quantize_x(xs[0].data(), cols, xq, 256, false);
            const tqllm::cpu::Xq * xqp = &xq;
            float yq0[1] = {};
            float * yqp0 = yq0;
            bool threw_nv = false;
            try {
                tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), cols, &xqp, 1, 0, 1, &yqp0);
            } catch (const std::invalid_argument &) {
                threw_nv = true;
            }
            check(threw_nv, "q8 rejects FP32-only NVFP4G");
        }

        // Validation: null aux must throw.
        const float * x0 = xs[0].data();
        float y0[1] = {};
        float * yp0 = y0;
        bool threw = false;
        try {
            tqllm::cpu::iq_bank_matmul(ty, W.data(), nullptr, cols, &x0, 1, 0, 1, &yp0);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "null aux throws invalid_argument");
    }

    // Dynamic zero-row / zero-block d == +/-0.0 skip (Piste 1) & IQ2_XXS tail/prefetch boundary sweep:
    // verifies 0.0 bit-exactness across 0%, 50%, 75%, 100% dead rows, partial-zero blocks, -0.0 (0x8000) scales,
    // and Q2_K d == 0 with dmin != 0 (must not skip).
    {
        auto put16 = [](uint8_t * p, uint16_t v) { std::memcpy(p, &v, 2); };
        auto zero_block = [&](uint32_t ty, uint8_t * raw_row, uint8_t * aux_row, int b, uint16_t zbits, bool keep_dmin = false) {
            switch (ty) {
                case tqllm::GGML_IQ2_XXS:
                    put16(raw_row + size_t(b) * 66u, zbits);
                    put16(aux_row + size_t(b) * 4u, zbits);
                    break;
                case tqllm::GGML_IQ3_XXS:
                    put16(raw_row + size_t(b) * 98u, zbits);
                    put16(aux_row + size_t(b) * 4u, zbits);
                    break;
                case tqllm::GGML_IQ1_M:
                    for (int s = 0; s < 4; ++s) {
                        uint16_t v = 0;
                        std::memcpy(&v, raw_row + size_t(b) * 56u + 48u + size_t(s) * 2u, 2);
                        v = uint16_t((v & 0x0FFFu) | (((zbits >> (4 * s)) & 0xFu) << 12));
                        put16(raw_row + size_t(b) * 56u + 48u + size_t(s) * 2u, v);
                        put16(aux_row + size_t(b) * 24u + 16u + size_t(s) * 2u, v);
                    }
                    break;
                case tqllm::GGML_Q2_K:
                    put16(raw_row + size_t(b) * 84u + 80u, zbits);
                    put16(aux_row + size_t(b) * 20u + 16u, zbits);
                    if (!keep_dmin) {
                        put16(raw_row + size_t(b) * 84u + 82u, zbits);
                        put16(aux_row + size_t(b) * 20u + 18u, zbits);
                    }
                    break;
                case tqllm::GGML_Q3_K:
                    put16(raw_row + size_t(b) * 110u + 108u, zbits);
                    put16(aux_row + size_t(b) * 20u + 16u, zbits);
                    break;
                case tqllm::GGML_IQ4_NL:
                    put16(raw_row + size_t(b) * 18u, zbits);
                    put16(aux_row + size_t(b) * 2u, zbits);
                    break;
                default:
                    break;
            }
        };

        const uint32_t ztypes[] = {
            tqllm::GGML_IQ2_XXS, tqllm::GGML_IQ3_XXS, tqllm::GGML_IQ1_M,
            tqllm::GGML_Q2_K, tqllm::GGML_Q3_K, tqllm::GGML_IQ4_NL,
        };
        constexpr int zrows = 48;
        for (uint32_t ty : ztypes) {
            const int cols = (ty == tqllm::GGML_IQ4_NL) ? 384 : 1024;
            const int blk_elems = (ty == tqllm::GGML_IQ4_NL) ? 32 : 256;
            const int nb = cols / blk_elems;
            const int64_t ab = tqllm::cpu::iq_bank_aux_row_bytes(ty, cols);
            std::vector<uint8_t> raw_base, W_base, aux_base;
            make_raw_and_bank(ty, zrows, cols, rng, raw_base, W_base, aux_base);
            const size_t raw_rb = raw_base.size() / size_t(zrows);

            constexpr int kZM = 6;
            std::vector<std::vector<float>> xs(kZM, std::vector<float>(size_t(cols)));
            std::vector<tqllm::cpu::Xq> xqs(kZM);
            const int act_blk = tqllm::cpu::iq_bank_q8_act_block(ty);
            for (int t = 0; t < kZM; ++t) {
                for (float & v : xs[size_t(t)]) v = nd(rng);
                // Zero one full activation block on token 0 to exercise xd[b] == 0 skip.
                if (t == 0) std::fill_n(xs[0].data() + blk_elems, blk_elems, 0.0f);
                tqllm::cpu::quantize_x(xs[size_t(t)].data(), cols, xqs[size_t(t)], act_blk, false);
            }

            for (int dead_pct : {0, 50, 75, 100}) {
                std::vector<uint8_t> raw = raw_base, W = W_base, aux = aux_base;
                std::vector<uint8_t> is_dead_row(size_t(zrows), 0u);
                for (int r = 0; r < zrows; ++r) {
                    const bool dead = (dead_pct == 100) || (dead_pct > 0 && ((r * 17 + 3) % 100) < dead_pct);
                    const uint16_t zbits = (r & 1) ? 0x8000u : 0x0000u;  // mix -0.0 and +0.0
                    if (dead) {
                        is_dead_row[size_t(r)] = 1u;
                        for (int b = 0; b < nb; ++b)
                            zero_block(ty, raw.data() + size_t(r) * raw_rb, aux.data() + size_t(r) * size_t(ab), b, zbits);
                    } else if (dead_pct == 50 && (r % 4) == 0) {
                        // Single-block partial zero row (remaining blocks stay live).
                        zero_block(ty, raw.data() + size_t(r) * raw_rb, aux.data() + size_t(r) * size_t(ab),
                                   r % nb, 0x8000u, /*keep_dmin=*/false);
                    } else if (ty == tqllm::GGML_Q2_K && dead_pct == 50 && (r % 4) == 2) {
                        // Q2_K block with d == -0.0 and dmin != 0 must NOT be skipped.
                        zero_block(ty, raw.data() + size_t(r) * raw_rb, aux.data() + size_t(r) * size_t(ab),
                                   0, 0x8000u, /*keep_dmin=*/true);
                    }
                }

                // 1) Scalar FP32 path vs independent dequantize_host() reference.
                std::vector<float> wrow(size_t(cols), 0.f);
                std::vector<const float *> xp_f(kZM);
                std::vector<std::vector<float>> ys(kZM, std::vector<float>(size_t(zrows), -77.f));
                std::vector<float *> ysp(kZM);
                for (int t = 0; t < kZM; ++t) { xp_f[size_t(t)] = xs[size_t(t)].data(); ysp[size_t(t)] = ys[size_t(t)].data(); }
                tqllm::cpu::iq_bank_matmul_scalar(ty, W.data(), aux.data(), cols, xp_f.data(), kZM, 0, zrows, ysp.data());
                for (int r = 0; r < zrows; ++r) {
                    tqllm::dequantize_host(ty, raw.data() + size_t(r) * raw_rb, wrow.data(), cols);
                    for (int t = 0; t < kZM; ++t) {
                        double ref = 0.0;
                        for (int c = 0; c < cols; ++c) ref += double(wrow[size_t(c)]) * double(xs[size_t(t)][size_t(c)]);
                        const float got = ys[size_t(t)][size_t(r)];
                        if (is_dead_row[size_t(r)]) {
                            uint32_t bits = 1u;
                            std::memcpy(&bits, &got, 4);
                            check(bits == 0u, "dead row scalar output is exact +0.0f");
                        } else {
                            check(std::fabs(double(got) - ref) <= 1e-4 * std::max(1.0, std::fabs(ref)),
                                  "zero-skip scalar matches dequantize_host oracle");
                        }
                    }
                }

                // 2) Q8_K AVX2 path: singleton m=1 vs batched m in {1,2,3,4,6} bit-identical + exact +0.0f on dead rows
                //    + exact 0.0 diff vs unskipped equivalent (zeroing corresponding x columns instead of weight d).
                if (tqllm::cpu::iq_bank_q8_supported(ty)) {
                    std::vector<std::vector<float>> y_solo(kZM, std::vector<float>(size_t(zrows), -99.f));
                    for (int t = 0; t < kZM; ++t) {
                        const tqllm::cpu::Xq * sxp = &xqs[size_t(t)];
                        float * syp = y_solo[size_t(t)].data();
                        tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), cols, &sxp, 1, 0, zrows, &syp);
                    }
                    for (int m : {1, 2, 3, 4, 6}) {
                        std::vector<const tqllm::cpu::Xq *> xqp(static_cast<size_t>(m), nullptr);
                        std::vector<std::vector<float>> yq(static_cast<size_t>(m), std::vector<float>(size_t(zrows), -99.f));
                        std::vector<float *> yqp(static_cast<size_t>(m), nullptr);
                        for (int t = 0; t < m; ++t) { xqp[size_t(t)] = &xqs[size_t(t)]; yqp[size_t(t)] = yq[size_t(t)].data(); }
                        tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), cols, xqp.data(), m, 0, zrows, yqp.data());
                        for (int t = 0; t < m; ++t) {
                            check(std::memcmp(yq[size_t(t)].data(), y_solo[size_t(t)].data(), size_t(zrows) * 4u) == 0,
                                  "zero-skip q8 batched matches m=1 bit-identically");
                            for (int r = 0; r < zrows; ++r) {
                                if (is_dead_row[size_t(r)]) {
                                    uint32_t bits = 1u;
                                    std::memcpy(&bits, &yq[size_t(t)][size_t(r)], 4);
                                    check(bits == 0u, "dead row q8 output is exact +0.0f");
                                }
                            }
                        }
                    }
                    // On dead_pct == 50, verify partial-zero row 0 (block 0 zeroed) equals live W_base with x block 0 zeroed bit-for-bit.
                    if (dead_pct == 50 && !is_dead_row[0]) {
                        std::vector<float> xm = xs[1];
                        std::fill_n(xm.data(), blk_elems, 0.0f);
                        tqllm::cpu::Xq xqm;
                        tqllm::cpu::quantize_x(xm.data(), cols, xqm, act_blk, false);
                        const tqllm::cpu::Xq * px = &xqm;
                        float y_ref0 = -1.f;
                        float * py = &y_ref0;
                        tqllm::cpu::iq_bank_matmul_q8(ty, W_base.data(), aux_base.data(), cols, &px, 1, 0, 1, &py);
                        check(std::memcmp(&y_solo[1][0], &y_ref0, 4) == 0,
                              "partial-zero block q8 output matches bit-identically (0.0 diff)");
                    }
                    // For IQ2_XXS, sweep nr in {1..8} ending right at zrows (r1 == zrows) across m in {1,2,3,4}
                    // to stress 4-row / 2-row / 1-row tails and prefetch boundary guards.
                    if (ty == tqllm::GGML_IQ2_XXS) {
                        for (int nr = 1; nr <= 8; ++nr) {
                            const int sr0 = zrows - nr, sr1 = zrows;
                            for (int m : {1, 2, 3, 4}) {
                                std::vector<const tqllm::cpu::Xq *> xqp(static_cast<size_t>(m), nullptr);
                                std::vector<std::vector<float>> yq(static_cast<size_t>(m), std::vector<float>(size_t(nr), -55.f));
                                std::vector<float *> yqp(static_cast<size_t>(m), nullptr);
                                for (int t = 0; t < m; ++t) { xqp[size_t(t)] = &xqs[size_t(t)]; yqp[size_t(t)] = yq[size_t(t)].data(); }
                                tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), cols, xqp.data(), m, sr0, sr1, yqp.data());
                                for (int t = 0; t < m; ++t) {
                                    check(std::memcmp(yq[size_t(t)].data(), y_solo[size_t(t)].data() + sr0, size_t(nr) * 4u) == 0,
                                          "IQ2_XXS tail/prefetch boundary matches full-range bit-identically");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Optional single-thread throughput sweep on DS41-shaped gate/up matrices (2304 x 5120); pass `--bench`.
    if (run_bench) {
        for (uint32_t ty : {tqllm::GGML_IQ1_S, tqllm::GGML_IQ2_XXS, tqllm::GGML_IQ2_XS, tqllm::GGML_IQ2_S,
                            tqllm::GGML_IQ3_XXS, tqllm::GGML_IQ3_S, tqllm::GGML_Q2_K}) {
            const int R = 2304, C = 5120;
            std::vector<uint8_t> raw, W, aux;
            make_raw_and_bank(ty, R, C, rng, raw, W, aux);
            std::vector<float> x(size_t(C), 0.1f), y(size_t(R), 0.f);
            float * yp = y.data();
            const double bytes = double(W.size() + aux.size());
            if (tqllm::cpu::iq_bank_q8_supported(ty)) {
                tqllm::cpu::Xq xq;
                tqllm::cpu::quantize_x(x.data(), C, xq, tqllm::cpu::iq_bank_q8_act_block(ty), false);
                const tqllm::cpu::Xq * xqp = &xq;
                tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), C, &xqp, 1, 0, R, &yp);
                const auto t1 = std::chrono::steady_clock::now();
                constexpr int kReps = 10;
                for (int i = 0; i < kReps; ++i)
                    tqllm::cpu::iq_bank_matmul_q8(ty, W.data(), aux.data(), C, &xqp, 1, 0, R, &yp);
                const double sec_q8 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / kReps;
                std::printf("perf type %2u %dx%d M=1 (1t): Q8_K %.2f ms (%.1f GB/s)\n",
                            ty, R, C, sec_q8 * 1e3, bytes / sec_q8 / 1e9);
            } else {
                const float * xp = x.data();
                tqllm::cpu::iq_bank_matmul(ty, W.data(), aux.data(), C, &xp, 1, 0, R, &yp);
                const auto t0 = std::chrono::steady_clock::now();
                constexpr int kReps = 10;
                for (int i = 0; i < kReps; ++i)
                    tqllm::cpu::iq_bank_matmul(ty, W.data(), aux.data(), C, &xp, 1, 0, R, &yp);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / kReps;
                std::printf("perf type %2u %dx%d M=1 (1t): FP32 %.2f ms (%.1f GB/s)\n", ty, R, C, sec * 1e3, bytes / sec / 1e9);
            }
        }
    }

    if (g_failures) return 1;
    std::puts("cpu_iq: ok");
    return 0;
}
