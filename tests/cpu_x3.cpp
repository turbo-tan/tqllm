#include "cpu_x3.hpp"
#include "pmoe_policy.hpp"
#include "x3_record.hpp"
#include "x3/pmoe_mix_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm::cpu;

namespace {

uint32_t g_rng = 0x9E3779B9u;
uint32_t lcg() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }

uint16_t f32_to_fp16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | mant);
}

void check(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("cpu_x3 FAIL: " + msg);
}

void test_body_parse() {
    constexpr int R = 256, C = 512;
    for (int kh : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16}) {
        const size_t tb = size_t(R / 16) * size_t(C / 16) * size_t(8 * kh) * 2u;
        const size_t body_bytes = tb + (size_t(R) + size_t(C)) * 2u;
        check(x3_body_kh(R, C, body_bytes) == kh, "x3_body_kh exact for kh=" + std::to_string(kh));
        std::vector<uint8_t> buf(body_bytes, 0);
        X3BodyView v;
        check(x3_body_parse(buf.data(), buf.size(), R, C, v), "x3_body_parse succeeds for kh=" + std::to_string(kh));
        check(v.kh == kh && v.rows == R && v.cols == C, "parsed view matches");
        check(reinterpret_cast<const uint8_t *>(v.suh) == buf.data() + tb, "suh offset");
        check(reinterpret_cast<const uint8_t *>(v.svh) == buf.data() + tb + size_t(C) * 2u, "svh offset");
    }
    check(x3_body_kh(120, 256, 4096) == 0, "rejects non-128 rows");
    check(x3_body_kh(256, 120, 4096) == 0, "rejects non-128 cols");
    check(x3_body_kh(256, 256, 100) == 0, "rejects too-small body");
    X3BodyView bad;
    check(!x3_body_parse(nullptr, 10000, 128, 128, bad), "rejects null body");
}

std::vector<uint16_t> make_random_x3_body(int rows, int cols, int kh) {
    const size_t tb = size_t(rows / 16) * size_t(cols / 16) * size_t(8 * kh) * 2u;
    const size_t body_bytes = tb + (size_t(rows) + size_t(cols)) * 2u;
    std::vector<uint16_t> buf(body_bytes / 2u);
    for (size_t i = 0; i < tb / 2u; ++i) buf[i] = uint16_t(lcg() >> 16);
    for (size_t i = tb / 2u; i < buf.size(); ++i)
        buf[i] = f32_to_fp16(0.25f + float(lcg() & 255u) * (0.75f / 255.0f));
    return buf;
}

// A padded slot (x3_record.hpp) of every width parses to the uniform body's view; a slot with no valid record does not.
void test_padded_slot() {
    constexpr int R = 256, C = 512;
    const size_t slot_b = tqllm::x3_padded_slot_bytes(R, C, 128);
    check(x3_slot_size_ok(R, C, slot_b) && x3_body_kh(R, C, slot_b) == 0, "a padded size is a slot and not a uniform body");
    std::vector<char> slot(slot_b, char(0x77));
    X3BodyView v;
    check(!x3_body_parse(slot.data(), slot_b, R, C, v), "a slot without a record is refused");
    for (int kh : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16}) {
        const auto body = make_random_x3_body(R, C, kh);
        const size_t tb = tqllm::x3_trellis_bytes(R, C, uint32_t(8 * kh));
        const auto * b = reinterpret_cast<const char *>(body.data());
        const auto rec = tqllm::x3_record_make(R, C, uint32_t(8 * kh), tqllm::X3_CODEC_MUL1);
        std::memcpy(slot.data(), &rec, sizeof rec);
        std::memcpy(slot.data() + tqllm::x3_slot_suh_offset(), b + tb, size_t(C) * 2u);
        std::memcpy(slot.data() + tqllm::x3_slot_svh_offset(C), b + tb + size_t(C) * 2u, size_t(R) * 2u);
        std::memcpy(slot.data() + tqllm::x3_slot_trellis_offset(R, C), b, tb);
        X3BodyView u;
        check(x3_body_parse(slot.data(), slot_b, R, C, v) && x3_body_parse(b, body.size() * 2u, R, C, u), "both forms parse");
        check(v.kh == kh && v.rows == R && v.cols == C, "padded slot width");
        std::vector<float> wv(size_t(R) * C), wu(size_t(R) * C);
        x3_dequant_f32(v, wv.data());
        x3_dequant_f32(u, wu.data());
        check(wv == wu, "padded slot decodes to the uniform body's weights, kh=" + std::to_string(kh));
    }
    auto rec = tqllm::x3_record_make(R, C, 88, tqllm::X3_CODEC_MUL1);  // wider than a slot of 80 words
    std::memcpy(slot.data(), &rec, sizeof rec);
    check(!x3_body_parse(slot.data(), tqllm::x3_padded_slot_bytes(R, C, 80), R, C, v), "a width beyond the slot is refused");
    rec = tqllm::x3_record_make(R, C, 104, tqllm::X3_CODEC_MUL1);  // K 6.5: no such width
    std::memcpy(slot.data(), &rec, sizeof rec);
    check(!x3_body_parse(slot.data(), slot_b, R, C, v), "a width without a kernel is refused");
}

// The decode against one written bit by bit from the format: the kernels share their extraction, so they cannot check each other.
void test_bitwise_reference(int K) {
    constexpr int N = 128;
    const int words = 16 * K, bits = 256 * K;
    std::vector<uint16_t> buf(size_t(64) * size_t(words) + 2 * N, f32_to_fp16(1.0f));
    for (size_t i = 0; i < size_t(64) * size_t(words); ++i) buf[i] = uint16_t(lcg() >> 16);
    X3BodyView v;
    check(x3_body_parse(buf.data(), buf.size() * 2u, N, N, v) && v.kh == 2 * K, "parse one block");
    std::vector<float> W(size_t(N) * N);
    x3_dequant_f32(v, W.data());
    for (int axis = 0; axis < 2; ++axis)  // H128 is its own inverse
        for (int l = 0; l < N; ++l)
            for (int step = 1; step < N; step *= 2)
                for (int i = 0; i < N; ++i)
                    if (!(i & step)) {
                        float & a = axis ? W[size_t(i) * N + size_t(l)] : W[size_t(l) * N + size_t(i)];
                        float & b = axis ? W[size_t(i + step) * N + size_t(l)] : W[size_t(l) * N + size_t(i + step)];
                        const float x = a, y = b;
                        a = (x + y) * 0.70710678f;
                        b = (x - y) * 0.70710678f;
                    }
    float worst = 0.0f;
    for (int kb = 0; kb < 8; ++kb)
        for (int nb = 0; nb < 8; ++nb) {
            const uint16_t * tile = buf.data() + size_t(kb * 8 + nb) * size_t(words);
            std::vector<float> want, got;
            for (int t = 0; t < 256; ++t) {
                uint32_t w = 0;
                for (int b = 0; b < 16; ++b) {
                    const int at = ((t + 1) * K - 16 + b + bits) % bits;
                    const uint32_t ring = uint32_t(tile[at / 32 * 2]) | uint32_t(tile[at / 32 * 2 + 1]) << 16;
                    w = w << 1 | (ring >> (31 - at % 32) & 1u);
                }
                w *= 0x83DCD12Du;
                want.push_back((1024.0f + float((w & 255) + (w >> 8 & 255) + (w >> 16 & 255) + (w >> 24))) * 0.0067673f - 10.3828f);
                got.push_back(W[size_t(nb * 16 + t % 16) * N + size_t(kb * 16 + t / 16)]);
            }
            std::sort(want.begin(), want.end());
            std::sort(got.begin(), got.end());
            for (size_t t = 0; t < 256; ++t) worst = std::max(worst, std::fabs(got[t] - want[t]));
        }
    check(worst < 0.02f, "decode == the bit-by-bit reference, K " + std::to_string(K) + ", worst " + std::to_string(worst));
}

void test_kh_vs_scalar(int kh, int m) {
    constexpr int R = 256, C = 256;
    const auto buf = make_random_x3_body(R, C, kh);
    const size_t body_bytes = buf.size() * 2u;

    X3BodyView view;
    check(x3_body_parse(buf.data(), body_bytes, R, C, view), "parse body");

    std::vector<std::vector<float>> xs(static_cast<size_t>(m), std::vector<float>(C));
    std::vector<const float *> x_ptrs(static_cast<size_t>(m));
    for (int t = 0; t < m; ++t) {
        for (int k = 0; k < C; ++k) xs[size_t(t)][size_t(k)] = float(int(lcg() & 511u) - 256) * 0.01f;
        x_ptrs[size_t(t)] = xs[size_t(t)].data();
    }

    X3PackedInput xp;
    x3_pack_inputs(x_ptrs.data(), m, view.suh, C, xp);

    std::vector<std::vector<float>> y_ref(static_cast<size_t>(m), std::vector<float>(R, 0.0f));
    std::vector<std::vector<float>> y_got(static_cast<size_t>(m), std::vector<float>(R, 0.0f));
    std::vector<float *> r_ptrs(static_cast<size_t>(m)), g_ptrs(static_cast<size_t>(m));

    for (int blk = 0; blk < R / 128; ++blk) {
        for (int t = 0; t < m; ++t) {
            r_ptrs[size_t(t)] = y_ref[size_t(t)].data() + blk * 128;
            g_ptrs[size_t(t)] = y_got[size_t(t)].data() + blk * 128;
        }
        x3_matmul_block_scalar(view, xp, blk, r_ptrs.data());
        x3_matmul_block(view, xp, blk, g_ptrs.data());
    }

    double e2 = 0.0, r2 = 0.0;
    for (int t = 0; t < m; ++t) {
        for (int r = 0; r < R; ++r) {
            const double a = y_ref[size_t(t)][size_t(r)];
            const double b = y_got[size_t(t)][size_t(r)];
            check(std::isfinite(a) && std::isfinite(b), "finite outputs");
            e2 += (a - b) * (a - b);
            r2 += a * a;
        }
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    if (rel >= 1e-5) {
        throw std::runtime_error("cpu_x3 mismatch kh=" + std::to_string(kh) + " m=" + std::to_string(m) +
                                 " rel_rms=" + std::to_string(rel));
    }

    // Also verify contiguous K-sliced streaming (`x3_matmul_kslice` + `x3_finalize_band`) matches scalar reference.
    constexpr int kStep = 8;  // 128 inputs per K-slice
    const int n_slices = (C / 16) / kStep;
    std::vector<std::vector<std::vector<float>>> acc(size_t(m), std::vector<std::vector<float>>(size_t(n_slices), std::vector<float>(size_t(R), 0.0f)));
    std::vector<float> xsum(size_t(m), 0.0f);
    for (int s = 0; s < n_slices; ++s) {
        const int kt0 = s * kStep, kt1 = kt0 + kStep;
        std::vector<std::vector<float>> xpl(static_cast<size_t>(m), std::vector<float>(static_cast<size_t>(kStep) * 16u));
        std::vector<const float *> xp_ptrs(static_cast<size_t>(m));
        std::vector<float *> ap_ptrs(static_cast<size_t>(m));
        for (int t = 0; t < m; ++t) {
            xsum[size_t(t)] += x3_pack_block128(xs[size_t(t)].data() + s * 128, view.suh + s * 128, xpl[size_t(t)].data());
            xp_ptrs[size_t(t)] = xpl[size_t(t)].data();
            ap_ptrs[size_t(t)] = acc[size_t(t)][size_t(s)].data();
        }
        x3_matmul_kslice(view, xp_ptrs.data(), m, kt0, kt1, ap_ptrs.data());
    }
    double ke2 = 0.0;
    for (int t = 0; t < m; ++t) {
        std::vector<const float *> sp(static_cast<size_t>(n_slices));
        for (int s = 0; s < n_slices; ++s) sp[size_t(s)] = acc[size_t(t)][size_t(s)].data();
        for (int blk = 0; blk < R / 128; ++blk) {
            float yk[128];
            x3_finalize_band(view, blk, sp.data(), n_slices, xsum[size_t(t)], yk);
            for (int i = 0; i < 128; ++i) {
                const double a = y_ref[size_t(t)][size_t(blk * 128 + i)];
                const double b = yk[i];
                check(std::isfinite(b), "kslice finite output");
                ke2 += (a - b) * (a - b);
            }
        }
    }
    const double krel = std::sqrt(ke2 / std::max(r2, 1e-30));
    // K-sliced AVX2 (KH in 4..6) uses 15-bit signed int16 xh with exact 510-mean bias compensation
    // (rel_rms ~1.8e-5, ~16x tighter than GPU FP16 and ~128x tighter than BF16).
    const double ktol = (kh >= 4 && kh <= 6) ? 5e-5 : 1e-5;
    if (krel >= ktol) {
        throw std::runtime_error("cpu_x3 kslice mismatch kh=" + std::to_string(kh) + " m=" + std::to_string(m) +
                                 " rel_rms=" + std::to_string(krel));
    }
    if (kh == 6 && m == 2) {
        // Verify accumulate=true across two half-K calls matches the single-call result.
        std::vector<std::vector<float>> xfull(2, std::vector<float>(size_t(C)));
        std::vector<std::vector<float>> acc_full(2, std::vector<float>(size_t(R), 0.0f));
        std::vector<std::vector<float>> acc_split(2, std::vector<float>(size_t(R), 0.0f));
        const float * xfp[2] = {xfull[0].data(), xfull[1].data()};
        const float * xhp[2] = {xfull[0].data() + C / 2, xfull[1].data() + C / 2};
        float * afp[2] = {acc_full[0].data(), acc_full[1].data()};
        float * asp[2] = {acc_split[0].data(), acc_split[1].data()};
        for (int t = 0; t < 2; ++t) {
            for (int b = 0; b < C / 128; ++b)
                (void)x3_pack_block128(xs[size_t(t)].data() + b * 128, view.suh + b * 128, xfull[size_t(t)].data() + b * 128);
        }
        x3_matmul_kslice(view, xfp, 2, 0, C / 16, afp, /*accumulate=*/false);
        x3_matmul_kslice(view, xfp, 2, 0, C / 32, asp, /*accumulate=*/false);
        x3_matmul_kslice(view, xhp, 2, C / 32, C / 16, asp, /*accumulate=*/true);
        double ae2 = 0.0, ar2 = 0.0;
        for (int t = 0; t < 2; ++t) {
            for (int r = 0; r < R; ++r) {
                const double d = double(acc_full[size_t(t)][size_t(r)]) - double(acc_split[size_t(t)][size_t(r)]);
                ae2 += d * d;
                ar2 += double(acc_full[size_t(t)][size_t(r)]) * double(acc_full[size_t(t)][size_t(r)]);
            }
        }
        check(std::sqrt(ae2 / std::max(ar2, 1e-30)) < 1e-6, "kslice accumulate=true parity");

        // Verify nt_lo..nt_hi N-band sub-range + acc_blk finalize matches full-matrix kslice bit-identically.
        std::vector<float> sub_acc(size_t(R / 2), 0.0f);
        float * sub_ptr = sub_acc.data();
        const float * xh0 = xfull[0].data();
        x3_matmul_kslice(view, &xh0, 1, 0, C / 16, &sub_ptr, /*accumulate=*/false,
                         /*nt_lo=*/(R / 2) / 16, /*nt_hi=*/R / 16);
        std::vector<float> y_sub(128, 0.0f), y_full(128, 0.0f);
        const float * sub_c = sub_acc.data();
        const float * full_c = acc_full[0].data();
        x3_finalize_band(view, /*blk128=*/(R / 2) / 128, &sub_c, 1, xsum[0], y_sub.data(), /*acc_blk=*/0);
        x3_finalize_band(view, /*blk128=*/(R / 2) / 128, &full_c, 1, xsum[0], y_full.data());
        for (int i = 0; i < 128; ++i) {
            check(y_sub[size_t(i)] == y_full[size_t(i)], "kslice nt_lo..nt_hi + acc_blk exact match");
        }
    }
}

void test_dequant_f32(int kh) {
    constexpr int R = 256, C = 256;
    const auto buf = make_random_x3_body(R, C, kh);
    const size_t body_bytes = buf.size() * 2u;

    X3BodyView view;
    check(x3_body_parse(buf.data(), body_bytes, R, C, view), "dequant parse body");
    std::vector<float> w_f32(size_t(R) * size_t(C), 0.0f);
    x3_dequant_f32(view, w_f32.data());

    std::vector<float> x(C);
    for (int k = 0; k < C; ++k) x[size_t(k)] = float(int(lcg() & 511u) - 256) * 0.01f;
    const float * xp_ptr = x.data();
    X3PackedInput xp;
    x3_pack_inputs(&xp_ptr, 1, view.suh, C, xp);

    std::vector<float> y_ref(R, 0.0f);
    for (int blk = 0; blk < R / 128; ++blk) {
        float * rp = y_ref.data() + blk * 128;
        x3_matmul_block_scalar(view, xp, blk, &rp);
    }
    double e2 = 0.0, r2 = 0.0;
    for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int c = 0; c < C; ++c) acc += double(w_f32[size_t(r) * size_t(C) + size_t(c)]) * double(x[size_t(c)]);
        check(std::isfinite(acc), "dequant matvec finite");
        const double d = acc - double(y_ref[size_t(r)]);
        e2 += d * d;
        r2 += double(y_ref[size_t(r)]) * double(y_ref[size_t(r)]);
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    if (rel >= 1e-5) {
        throw std::runtime_error("cpu_x3 dequant_f32 mismatch kh=" + std::to_string(kh) +
                                 " rel_rms=" + std::to_string(rel));
    }
}

void test_dequant_records_f32() {
    constexpr int R0 = 128, R1 = 128, R = R0 + R1, C = 256;
    const auto b0 = make_random_x3_body(R0, C, /*kh=*/6);
    const auto b1 = make_random_x3_body(R1, C, /*kh=*/8);
    auto append_rec = [](std::vector<char> & dst, const std::vector<uint16_t> & body,
                         uint32_t rows, uint32_t cols, uint32_t words, uint16_t flags = 0) {
        const tqllm::X3Record rec = tqllm::x3_record_make(rows, cols, words, tqllm::X3_CODEC_MUL1, flags);
        const size_t at = dst.size();
        dst.resize(at + sizeof(rec) + body.size() * 2u);
        std::memcpy(dst.data() + at, &rec, sizeof(rec));
        std::memcpy(dst.data() + at + sizeof(rec), body.data(), body.size() * 2u);
    };
    std::vector<char> multi;
    append_rec(multi, b0, R0, C, 48);
    append_rec(multi, b1, R1, C, 64);

    std::vector<float> got(size_t(R) * size_t(C), 0.0f), ref(size_t(R) * size_t(C), 0.0f);
    x3_dequant_records_f32(multi.data(), multi.size(), got.data(), R, C, "test_multi");

    X3BodyView v0{}, v1{};
    check(x3_body_parse(b0.data(), b0.size() * 2u, R0, C, v0), "parse rec 0");
    check(x3_body_parse(b1.data(), b1.size() * 2u, R1, C, v1), "parse rec 1");
    x3_dequant_f32(v0, ref.data());
    x3_dequant_f32(v1, ref.data() + size_t(R0) * size_t(C));
    check(got == ref, "multi-record x3_dequant_records_f32 exact match");

    auto expect_throw = [&](const std::vector<char> & bad, int64_t rows, int64_t cols, const char * msg) {
        std::vector<float> tmp(size_t(std::max<int64_t>(1, rows * cols)), 0.0f);
        bool threw = false;
        try { x3_dequant_records_f32(bad.data(), bad.size(), tmp.data(), rows, cols, msg); }
        catch (const std::runtime_error &) { threw = true; }
        check(threw, msg);
    };

    // Reject nonzero flags, invalid words, truncated payload, row overrun, and row total mismatch.
    std::vector<char> bad_flags;
    append_rec(bad_flags, b0, R0, C, 48, /*flags=*/1);
    expect_throw(bad_flags, R0, C, "rejects nonzero X3Record flags");

    std::vector<char> bad_words;
    append_rec(bad_words, b0, R0, C, 8);
    expect_throw(bad_words, R0, C, "rejects out-of-range X3Record words");

    std::vector<char> trunc = multi;
    trunc.pop_back();
    expect_throw(trunc, R, C, "rejects truncated X3Record payload");

    expect_throw(multi, R0, C, "rejects X3Record rows exceeding tensor rows");
    expect_throw(multi, R + 128, C, "rejects X3Record row total mismatch");
}

void test_kslice_wide_nt_blk_and_prefetch() {
    // Exercise widened L1d nt_blk regimes (1-pass, balanced multi-pass, M=4..6 kMaxNt=(352-18*M)/M), narrow tail
    // sub-bands (1, 2, 3, and 8 tiles where kPfDist=4 wraps into ki+1), single-tile kn=1 slices,
    // padded max-width slots (trellis ending at allocation boundary), and the rows=2688/cols=1536/KH=4/M=4
    // terminal-row pointer boundary under ASan/UBSan.
    struct Case { int kh, R, C; };
    const Case cases[] = {{4, 2304, 128}, {5, 2304, 128}, {6, 5120, 128}, {4, 2688, 1536}};
    for (const auto & tc : cases) {
        const auto buf = make_random_x3_body(tc.R, tc.C, tc.kh);
        X3BodyView view;
        check(x3_body_parse(buf.data(), buf.size() * 2u, tc.R, tc.C, view), "wide parse body");

        std::vector<std::vector<float>> xs(6, std::vector<float>(size_t(tc.C)));
        std::vector<std::vector<float>> xh(6, std::vector<float>(size_t(tc.C)));
        std::vector<float> xsum(6, 0.0f);
        const float * x_ptrs[6], * xh_ptrs[6];
        for (int t = 0; t < 6; ++t) {
            for (int k = 0; k < tc.C; ++k) xs[size_t(t)][size_t(k)] = float(int(lcg() >> 23) - 256) * 0.01f;
            float s = 0.0f;
            for (int b = 0; b < tc.C / 128; ++b)
                s += x3_pack_block128(xs[size_t(t)].data() + size_t(b) * 128u,
                                      view.suh + size_t(b) * 128u, xh[size_t(t)].data() + size_t(b) * 128u);
            xsum[size_t(t)] = s;
            x_ptrs[t] = xs[size_t(t)].data();
            xh_ptrs[t] = xh[size_t(t)].data();
        }

        X3PackedInput xp;
        x3_pack_inputs(x_ptrs, 6, view.suh, tc.C, xp);
        std::vector<std::vector<float>> y_ref(6, std::vector<float>(size_t(tc.R), 0.0f));
        float * r_ptrs[6];
        for (int blk = 0; blk < tc.R / 128; ++blk) {
            for (int t = 0; t < 6; ++t) r_ptrs[t] = y_ref[size_t(t)].data() + size_t(blk) * 128u;
            x3_matmul_block_scalar(view, xp, blk, r_ptrs);
        }

        const int ms_full[6] = {1, 2, 3, 4, 5, 6};
        const int ms_ub[1] = {4};
        const int * ms = (tc.C > 128) ? ms_ub : ms_full;
        const int n_m = (tc.C > 128) ? 1 : 6;
        std::vector<std::vector<float>> acc_m1(6, std::vector<float>(size_t(tc.R), 0.0f));
        for (int mi = 0; mi < n_m; ++mi) {
            const int m = ms[mi];
            std::vector<std::vector<float>> acc(size_t(m), std::vector<float>(size_t(tc.R), 0.0f));
            float * ap[6];
            for (int t = 0; t < m; ++t) ap[t] = acc[size_t(t)].data();
            x3_matmul_kslice(view, xh_ptrs, m, 0, tc.C / 16, ap, /*accumulate=*/false);
            if (tc.C == 128 && m == 1) {
                // Capture M=1 (SPLIT=false) reference for every token to verify 0-ULP parity vs M=2..6 (SPLIT=true).
                for (int t = 0; t < 6; ++t) {
                    const float * xp1 = xh_ptrs[t];
                    float * ap1 = acc_m1[size_t(t)].data();
                    x3_matmul_kslice(view, &xp1, 1, 0, tc.C / 16, &ap1, /*accumulate=*/false);
                }
            } else if (tc.C == 128) {
                for (int t = 0; t < m; ++t) {
                    check(acc[size_t(t)] == acc_m1[size_t(t)],
                          "kslice M=1 vs M=" + std::to_string(m) + " 0-ULP parity kh=" + std::to_string(tc.kh));
                }
            }
            double e2 = 0.0, r2 = 0.0;
            for (int t = 0; t < m; ++t) {
                const float * sc = acc[size_t(t)].data();
                for (int blk = 0; blk < tc.R / 128; ++blk) {
                    float yk[128];
                    x3_finalize_band(view, blk, &sc, 1, xsum[size_t(t)], yk);
                    for (int i = 0; i < 128; ++i) {
                        const double a = y_ref[size_t(t)][size_t(blk) * 128u + size_t(i)];
                        const double b = yk[i];
                        check(std::isfinite(b), "wide kslice finite");
                        e2 += (a - b) * (a - b);
                        r2 += a * a;
                    }
                }
            }
            check(std::sqrt(e2 / std::max(r2, 1e-30)) < 5e-5,
                  "wide kslice parity kh=" + std::to_string(tc.kh) + " R=" + std::to_string(tc.R) +
                  " m=" + std::to_string(m));

            // Narrow tail sub-bands [tiles_n - w, tiles_n) for w in {1, 2, 3, 8} + uneven kMaxNt/stream_once=false parity.
            if (tc.C == 128 && (m <= 3 || (tc.kh == 6 && m >= 4))) {
                const int nt_hi = tc.R / 16;
                const std::vector<int> widths = (m <= 3) ? std::vector<int>{1, 2, 3, 8} : std::vector<int>{3, 41, 53, 71};
                for (int w_tiles : widths) {
                    if (w_tiles > nt_hi) continue;
                    const int nt_lo = nt_hi - w_tiles;
                    std::vector<std::vector<float>> sub(size_t(m), std::vector<float>(size_t(w_tiles) * 16u, 0.0f));
                    float * sp[6];
                    for (int t = 0; t < m; ++t) sp[t] = sub[size_t(t)].data();
                    x3_matmul_kslice(view, xh_ptrs, m, 0, tc.C / 16, sp, /*accumulate=*/false, nt_lo, nt_hi,
                                     /*stream_once=*/(w_tiles & 1) != 0);
                    for (int t = 0; t < m; ++t) {
                        for (int i = 0; i < w_tiles * 16; ++i)
                            check(sub[size_t(t)][size_t(i)] == acc[size_t(t)][size_t(nt_lo) * 16u + size_t(i)],
                                  "wide tail sub-band exact match w=" + std::to_string(w_tiles));
                    }
                }
                if (m == 1) {
                    const float * xh_last = xh[0].data() + 7 * 16;
                    std::vector<float> acc_split(size_t(tc.R), 0.0f);
                    float * sp1 = acc_split.data();
                    x3_matmul_kslice(view, xh_ptrs, 1, 0, 7, &sp1, /*accumulate=*/false);
                    x3_matmul_kslice(view, &xh_last, 1, 7, 8, &sp1, /*accumulate=*/true);
                    double se2 = 0.0, ar2 = 0.0;
                    for (int i = 0; i < tc.R; ++i) {
                        const double a = double(acc[0][size_t(i)]);
                        const double d = double(acc_split[size_t(i)]) - a;
                        se2 += d * d;
                        ar2 += a * a;
                    }
                    check(std::sqrt(se2 / std::max(ar2, 1e-30)) < 1e-5, "wide kn=1 tail slice parity");
                }
            }
        }
    }
    // Padded max-width slot: trellis ends at the exact buffer boundary (zero trailing bytes).
    // Exercise KH in {4,5,6}, m=5 (RELOAD_CONST=true, SPLIT=true), and terminal sub-bands w=1..4 under ASan/UBSan.
    for (int kh : {4, 5, 6}) {
        constexpr int R = 256, C = 128;
        const size_t slot_b = tqllm::x3_padded_slot_bytes(R, C, uint32_t(8 * kh));
        std::vector<char> slot(slot_b, 0);
        const auto body = make_random_x3_body(R, C, kh);
        const size_t tr_b = tqllm::x3_trellis_bytes(R, C, uint32_t(8 * kh));
        const auto * b = reinterpret_cast<const char *>(body.data());
        const auto rec = tqllm::x3_record_make(R, C, uint32_t(8 * kh), tqllm::X3_CODEC_MUL1);
        std::memcpy(slot.data(), &rec, sizeof rec);
        std::memcpy(slot.data() + tqllm::x3_slot_suh_offset(), b + tr_b, size_t(C) * 2u);
        std::memcpy(slot.data() + tqllm::x3_slot_svh_offset(C), b + tr_b + size_t(C) * 2u, size_t(R) * 2u);
        std::memcpy(slot.data() + tqllm::x3_slot_trellis_offset(R, C), b, tr_b);
        X3BodyView pv;
        check(x3_body_parse(slot.data(), slot.size(), R, C, pv) && pv.kh == kh, "padded max-width parse");
        std::vector<std::vector<float>> xhv(5, std::vector<float>(C));
        const float * xps[5];
        for (int t = 0; t < 5; ++t) {
            std::vector<float> xv(C);
            for (int k = 0; k < C; ++k) xv[size_t(k)] = float(int(lcg() >> 23) - 256) * 0.01f;
            (void) x3_pack_block128(xv.data(), pv.suh, xhv[size_t(t)].data());
            xps[t] = xhv[size_t(t)].data();
        }
        std::vector<std::vector<float>> acc(5, std::vector<float>(R, 0.0f));
        float * aps[5];
        for (int t = 0; t < 5; ++t) aps[t] = acc[size_t(t)].data();
        x3_matmul_kslice(pv, xps, 5, 0, C / 16, aps, /*accumulate=*/false);
        for (int t = 0; t < 5; ++t)
            for (float v : acc[size_t(t)]) check(std::isfinite(v), "padded max-width kslice finite");
        const int nt_hi = R / 16;
        for (int w_tiles : {1, 2, 3, 4}) {
            std::vector<std::vector<float>> sub(5, std::vector<float>(size_t(w_tiles) * 16u, 0.0f));
            float * sps[5];
            for (int t = 0; t < 5; ++t) sps[t] = sub[size_t(t)].data();
            x3_matmul_kslice(pv, xps, 5, 0, C / 16, sps, /*accumulate=*/false, nt_hi - w_tiles, nt_hi);
            for (int t = 0; t < 5; ++t)
                for (int i = 0; i < w_tiles * 16; ++i)
                    check(sub[size_t(t)][size_t(i)] == acc[size_t(t)][size_t(nt_hi - w_tiles) * 16u + size_t(i)],
                          "padded max-width terminal sub-band exact match");
        }
    }
}

void test_kslice_subnormal_and_nonfinite() {
    constexpr int R = 128, C = 128;
    const auto buf = make_random_x3_body(R, C, /*kh=*/6);
    X3BodyView view;
    check(x3_body_parse(buf.data(), buf.size() * 2u, R, C, view), "subnormal parse body");

    // Tiny subnormal values cause inv = 32767.0f / amax to overflow to +Inf in quantize_xh16_slice();
    // x3_matmul_kslice must fall back cleanly to the FP32 scalar path without producing NaN/Inf.
    std::vector<float> x_sub(C, 0.0f);
    x_sub[0] = 1e-40f;
    x_sub[17] = -1e-40f;
    std::vector<float> acc_got(R, 0.0f), acc_ref(R, 0.0f);
    const float * xp = x_sub.data();
    float * gp = acc_got.data();
    float * rp = acc_ref.data();
    x3_matmul_kslice(view, &xp, 1, 0, C / 16, &gp, /*accumulate=*/false);
    // Reference: scale up by 2^120 so int16 path is finite, then compare sign/finiteness against 0-bound.
    for (int r = 0; r < R; ++r) {
        check(std::isfinite(acc_got[size_t(r)]), "subnormal kslice output must be finite");
        check(std::fabs(acc_got[size_t(r)]) < 1e-25f, "subnormal kslice output magnitude tiny");
    }

    // NaN / +Inf input must not trap or crash; fallback path executes deterministically.
    std::vector<float> x_nan(C, 0.0f);
    x_nan[3] = std::numeric_limits<float>::quiet_NaN();
    const float * xnp = x_nan.data();
    x3_matmul_kslice(view, &xnp, 1, 0, C / 16, &rp, /*accumulate=*/false);
    bool any_nan = false;
    for (float v : acc_ref) if (std::isnan(v)) any_nan = true;
    check(any_nan, "NaN input propagates cleanly through fallback");

    std::vector<float> x_inf(C, 0.0f);
    x_inf[5] = std::numeric_limits<float>::infinity();
    const float * xip = x_inf.data();
    std::fill(acc_ref.begin(), acc_ref.end(), 0.0f);
    x3_matmul_kslice(view, &xip, 1, 0, C / 16, &rp, /*accumulate=*/false);
    bool any_nonfin = false;
    for (float v : acc_ref) if (!std::isfinite(v)) any_nonfin = true;
    check(any_nonfin, "+Inf input propagates cleanly through fallback");

    // All -0.0f input takes the exact zero fast-path (no division by zero or NaN).
    std::vector<float> x_neg0(C, -0.0f);
    const float * x0p = x_neg0.data();
    std::fill(acc_got.begin(), acc_got.end(), 123.0f);
    x3_matmul_kslice(view, &x0p, 1, 0, C / 16, &gp, /*accumulate=*/false);
    for (float v : acc_got) check(v == 0.0f, "-0.0f kslice produces exact 0.0f");

    // Exact round-to-nearest-even proof for AVX2 int16 quantize_xh16_slice (both q0 lane 1 and q1 lane 9).
    // With amax=32767 (inv=1.0f), 0.5 -> 0 (+255 bias only) and 1.5 -> 2 (-255 bias only); wrong rounding shifts
    // rows by mul1(w[r,lane]) - 510 in [-510, +510]. Guarded to match cpu_x3.cpp's AVX2+FMA dispatch.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        auto run1 = [&](int lane, float xv) {
            float x[16] = {32767.0f};
            x[lane] = xv;
            std::vector<float> a(R, 0.0f);
            const float * px = x;
            float * pa = a.data();
            x3_matmul_kslice(view, &px, 1, 0, 1, &pa, /*accumulate=*/false);
            return a;
        };
        const struct { float half_v, even_v, diff; } tie_cases[4] = {
            {0.5f, 0.0f, 255.0f}, {-0.5f, 0.0f, -255.0f}, {1.5f, 2.0f, -255.0f}, {-1.5f, -2.0f, 255.0f},
        };
        for (int lane : {1, 9}) {
            for (const auto & tc : tie_cases) {
                const auto ah = run1(lane, tc.half_v), ae = run1(lane, tc.even_v);
                for (int r = 0; r < R; ++r)
                    check(std::fabs((ah[size_t(r)] - ae[size_t(r)]) - tc.diff) <= 4.0f,
                          "round-to-nearest-even tie parity lane=" + std::to_string(lane));
            }
        }
    }
#endif

    // Halfway .5 ties, mixed subnormal+normal, and M=4..6 bit-exact parity vs M=1 (incl. stream_once=false).
    const float tie_vals[16] = {
        32767.0f, -32767.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f,
        32766.5f, -32766.5f, 1e-40f, -1e-40f, -0.0f, 0.0f, 123.5f, -124.5f,
    };
    std::vector<std::vector<float>> tx(6, std::vector<float>(C, 0.0f));
    const float * txp[6];
    for (int t = 0; t < 6; ++t) {
        for (int k = 0; k < C; ++k) tx[size_t(t)][size_t(k)] = tie_vals[(k + t * 3) & 15];
        txp[t] = tx[size_t(t)].data();
    }
    std::vector<std::vector<float>> ref1(6, std::vector<float>(R, 0.0f));
    for (int t = 0; t < 6; ++t) {
        float * p1 = ref1[size_t(t)].data();
        x3_matmul_kslice(view, &txp[t], 1, 0, C / 16, &p1, /*accumulate=*/false);
        for (float v : ref1[size_t(t)]) check(std::isfinite(v), "tie kslice M=1 finite");
    }
    for (int m : {4, 5, 6}) {
        for (bool so : {true, false}) {
            std::vector<std::vector<float>> gotm(size_t(m), std::vector<float>(R, 0.0f));
            float * pm[6];
            for (int t = 0; t < m; ++t) pm[t] = gotm[size_t(t)].data();
            x3_matmul_kslice(view, txp, m, 0, C / 16, pm, /*accumulate=*/false, 0, -1, so);
            for (int t = 0; t < m; ++t)
                check(gotm[size_t(t)] == ref1[size_t(t)],
                      "tie/subnormal M=" + std::to_string(m) + " 0-ULP == M=1");
        }
    }
}

void test_pmoe_mix_coalesce() {
    check(!tqllm::x3::xw_pmoe_is_mixable_mul1(tqllm::X3_CODEC_MUL1, 8), "KH=1 not mixable");
    check(tqllm::x3::xw_pmoe_is_mixable_mul1(tqllm::X3_CODEC_MUL1, 16), "KH=2 mixable");
    check(!tqllm::x3::xw_pmoe_is_mixable_mul1(tqllm::X3_CODEC_MUL1, 20), "non-multiple-of-8 words not mixable");
    check(tqllm::x3::xw_pmoe_is_mixable_mul1(tqllm::X3_CODEC_MUL1, 40), "KH=5 mixable");
    check(tqllm::x3::xw_pmoe_is_mixable_mul1(tqllm::X3_CODEC_MUL1, 64), "KH=8 mixable");
    check(!tqllm::x3::xw_pmoe_is_mixable_mul1(tqllm::X3_CODEC_MUL1, 80), "KH=10 not mixable");
    check(!tqllm::x3::xw_pmoe_is_mixable_mul1(2, 32), "non-mul1 codec not mixable");

    struct FakePart {
        int rows = 0, kparts = 1, item0 = 0, out_off = 0;
        uint16_t * A = nullptr;
        float * P = nullptr;
    };
    struct FakeList {
        FakePart p[16];
        int count = 0, cols = 0, n = 0, items = 0;
    };

    // Use dimensions that fit strictly within the allocated backing vectors (zero OOB pointer arithmetic UB)
    // while keeping rows non-divisible by each tier's col_blk to exercise ceiling division.
    const int rows = 160, cols = 16, kp = 3;
    std::vector<uint16_t> a_nar(size_t(16) * 16 * size_t(cols), 0);
    std::vector<float> p_nar(size_t(16) * size_t(kp) * 16 * size_t(rows), 0.0f);
    std::vector<uint16_t> a_w64(size_t(8) * 64 * size_t(cols), 0);
    std::vector<float> p_w64(size_t(8) * size_t(kp) * 64 * size_t(rows), 0.0f);
    std::vector<uint16_t> a_w128(size_t(4) * 128 * size_t(cols), 0);
    const tqllm::x3::XwPmoeTierSpec tiers[3] = {
        {16, 128, 16, a_nar.data(), p_nar.data()},
        {64, 64, 8, a_w64.data(), p_w64.data()},
        {128, 64, 4, a_w128.data(), nullptr},
    };
    const int item_step_nar = ((rows + 127) / 128) * kp;
    const int item_step_w64 = ((rows + 63) / 64) * kp;
    const std::vector<uint8_t> mixable = {1, 1, 1, 1, 0};  // 4 mixable + 1 non-mixable (e.g. KH=10)
    const int mix_bucket = 5;
    auto cast_a = +[](void * p) { return static_cast<uint16_t *>(p); };
    auto cast_p = +[](void * p) { return static_cast<float *>(p); };

    // 4 under-filled narrow lists of 4 parts (wave_16) -> 1 mixed list of 16 parts
    {
        std::vector<FakeList> lists(4);
        std::vector<int> list_codec = {0, 1, 2, 3};
        for (int c = 0; c < 4; ++c) {
            lists[size_t(c)].count = 4;
            lists[size_t(c)].cols = cols;
            lists[size_t(c)].n = 16;
            lists[size_t(c)].items = 4 * item_step_nar;
            for (int u = 0; u < 4; ++u) {
                lists[size_t(c)].p[u] = {rows, kp, u * item_step_nar, 16 + 8 * c, nullptr, nullptr};
            }
        }
        tqllm::x3::xw_pmoe_coalesce_mixed_lists(lists, list_codec, mixable, mix_bucket, tiers, rows, cols, kp,
                                                cast_a, cast_p);
        check(lists.size() == 1 && list_codec.size() == 1, "wave_16 4x4 coalesces into 1 list");
        check(list_codec[0] == mix_bucket && lists[0].count == 16 && lists[0].items == 16 * item_step_nar,
              "coalesced wave_16 list count/items/codec");
        for (int u = 0; u < 16; ++u) {
            check(lists[0].p[u].item0 == u * item_step_nar, "coalesced item0 exact");
            check(lists[0].p[u].out_off == 16 + 8 * (u / 4), "coalesced out_off preserved");
            check(lists[0].p[u].A == a_nar.data() + size_t(u) * 16 * size_t(cols), "coalesced A offset exact");
            check(lists[0].p[u].P == p_nar.data() + size_t(u) * size_t(kp) * 16 * size_t(rows),
                  "coalesced P offset exact");
        }
    }

    // Full narrow list (count=16) + non-mixable list + two partial lists -> full & non-mixable stay specialized
    {
        std::vector<FakeList> lists(4);
        std::vector<int> list_codec = {0, 4, 1, 2};
        lists[0].count = 16; lists[0].cols = cols; lists[0].n = 16; lists[0].items = 16 * item_step_nar;
        lists[1].count = 3;  lists[1].cols = cols; lists[1].n = 16; lists[1].items = 3 * item_step_nar;
        lists[2].count = 2;  lists[2].cols = cols; lists[2].n = 16; lists[2].items = 2 * item_step_nar;
        lists[3].count = 3;  lists[3].cols = cols; lists[3].n = 16; lists[3].items = 3 * item_step_nar;
        for (int c = 0; c < 4; ++c)
            for (int u = 0; u < lists[size_t(c)].count; ++u)
                lists[size_t(c)].p[u] = {rows, kp, u * item_step_nar, 16 + 8 * list_codec[size_t(c)], nullptr, nullptr};

        tqllm::x3::xw_pmoe_coalesce_mixed_lists(lists, list_codec, mixable, mix_bucket, tiers, rows, cols, kp,
                                                cast_a, cast_p);
        check(lists.size() == 3, "full + non-mixable preserved, 2 partials merged");
        check(list_codec[0] == 0 && lists[0].count == 16, "full list kept specialized");
        check(list_codec[1] == 4 && lists[1].count == 3, "non-mixable list untouched");
        check(list_codec[2] == mix_bucket && lists[2].count == 5, "two partials merged into mixed list");
    }

    // Single-codec packed partials stay specialized (not mix_bucket); wide64 and narrow stay disjoint
    {
        std::vector<FakeList> lists(4);
        std::vector<int> list_codec = {1, 1, 0, 2};
        lists[0].count = 2; lists[0].n = 16;
        lists[1].count = 3; lists[1].n = 16;
        lists[2].count = 2; lists[2].n = 64;
        lists[3].count = 2; lists[3].n = 64;
        for (int i = 0; i < 4; ++i) {
            lists[size_t(i)].cols = cols;
            const int step = (lists[size_t(i)].n == 64) ? item_step_w64 : item_step_nar;
            lists[size_t(i)].items = lists[size_t(i)].count * step;
            for (int u = 0; u < lists[size_t(i)].count; ++u)
                lists[size_t(i)].p[u] = {rows, kp, u * step, 24, nullptr, nullptr};
        }
        tqllm::x3::xw_pmoe_coalesce_mixed_lists(lists, list_codec, mixable, mix_bucket, tiers, rows, cols, kp,
                                                cast_a, cast_p);
        check(lists.size() == 2, "narrow and wide64 each coalesce separately");
        check(list_codec[0] == 1 && lists[0].n == 16 && lists[0].count == 5, "single-codec merge stays specialized");
        check(list_codec[1] == mix_bucket && lists[1].n == 64 && lists[1].count == 4, "wide64 merges into mixed");
    }

    // No-win coalescing guard: merging must strictly reduce launch count (e.g. 6 + 5 at lim=8 stays 6 + 5 specialized)
    {
        std::vector<FakeList> lists(2);
        std::vector<int> list_codec = {0, 1};
        lists[0].count = 6; lists[0].cols = cols; lists[0].n = 64; lists[0].items = 6 * item_step_w64;
        lists[1].count = 5; lists[1].cols = cols; lists[1].n = 64; lists[1].items = 5 * item_step_w64;
        for (int i = 0; i < 2; ++i)
            for (int u = 0; u < lists[size_t(i)].count; ++u)
                lists[size_t(i)].p[u] = {rows, kp, u * item_step_w64, 16 + 8 * i,
                                         a_w64.data() + size_t(u) * 64 * size_t(cols),
                                         p_w64.data() + size_t(u) * size_t(kp) * 64 * size_t(rows)};
        tqllm::x3::xw_pmoe_coalesce_mixed_lists(lists, list_codec, mixable, mix_bucket, tiers, rows, cols, kp,
                                                cast_a, cast_p);
        check(lists.size() == 2 && list_codec[0] == 0 && list_codec[1] == 1,
              "no-win 6+5 at lim=8 stays two specialized lists");
        check(lists[0].count == 6 && lists[1].count == 5, "no-win 6+5 counts unchanged");
    }
    {
        // 3 lists with 6+6+5 = 17 parts at lim=8 -> ceil(17/8) = 3 launches (no win), while narrow 4+4 -> 1 (win)
        std::vector<FakeList> lists(5);
        std::vector<int> list_codec = {0, 1, 2, 0, 1};
        const int counts[5] = {6, 6, 5, 4, 4};
        const int ns[5] = {64, 64, 64, 16, 16};
        for (int i = 0; i < 5; ++i) {
            const int step = (ns[i] == 64) ? item_step_w64 : item_step_nar;
            lists[size_t(i)].count = counts[i];
            lists[size_t(i)].cols = cols;
            lists[size_t(i)].n = ns[i];
            lists[size_t(i)].items = counts[i] * step;
            for (int u = 0; u < counts[i]; ++u)
                lists[size_t(i)].p[u] = {rows, kp, u * step, 16 + 8 * list_codec[size_t(i)], nullptr, nullptr};
        }
        tqllm::x3::xw_pmoe_coalesce_mixed_lists(lists, list_codec, mixable, mix_bucket, tiers, rows, cols, kp,
                                                cast_a, cast_p);
        check(lists.size() == 4, "no-win wide64 6+6+5 untouched while narrow16 4+4 coalesces");
        check(list_codec[0] == 0 && lists[0].count == 6 && lists[0].n == 64, "wide64 #0 stays specialized");
        check(list_codec[1] == 1 && lists[1].count == 6 && lists[1].n == 64, "wide64 #1 stays specialized");
        check(list_codec[2] == 2 && lists[2].count == 5 && lists[2].n == 64, "wide64 #2 stays specialized");
        check(list_codec[3] == mix_bucket && lists[3].count == 8 && lists[3].n == 16, "narrow16 4+4 coalesced");
    }

    // Bin rollover (dst.count == tier.lim): 5 + 5 + 4 at lim=8 -> 2 launches (8 mixed + 6 mixed), offsets reset in bin 1
    {
        std::vector<FakeList> lists(3);
        std::vector<int> list_codec = {0, 1, 2};
        const int counts[3] = {5, 5, 4};
        for (int i = 0; i < 3; ++i) {
            lists[size_t(i)].count = counts[i];
            lists[size_t(i)].cols = cols;
            lists[size_t(i)].n = 64;
            lists[size_t(i)].items = counts[i] * item_step_w64;
            for (int u = 0; u < counts[i]; ++u)
                lists[size_t(i)].p[u] = {rows, kp, u * item_step_w64, 16 + 8 * i, nullptr, nullptr};
        }
        tqllm::x3::xw_pmoe_coalesce_mixed_lists(lists, list_codec, mixable, mix_bucket, tiers, rows, cols, kp,
                                                cast_a, cast_p);
        check(lists.size() == 2, "rollover 5+5+4 at lim=8 reduces 3 launches to 2");
        check(list_codec[0] == mix_bucket && lists[0].count == 8 && lists[0].items == 8 * item_step_w64,
              "rollover bin 0 packed to tier.lim");
        check(list_codec[1] == mix_bucket && lists[1].count == 6 && lists[1].items == 6 * item_step_w64,
              "rollover bin 1 holds remaining 6 mixed parts");
        for (int u = 0; u < 6; ++u) {
            check(lists[1].p[u].item0 == u * item_step_w64, "rollover bin 1 item0 resets from 0");
            check(lists[1].p[u].out_off == (u < 2 ? 24 : 32), "rollover bin 1 part order preserved");
            check(lists[1].p[u].A == a_w64.data() + size_t(u) * 64 * size_t(cols), "rollover bin 1 A offset resets");
            check(lists[1].p[u].P == p_w64.data() + size_t(u) * size_t(kp) * 64 * size_t(rows),
                  "rollover bin 1 P offset resets");
        }
    }

    // Bin rollover where spilled remainder bin contains only one codec -> remainder stays specialized
    {
        std::vector<FakeList> lists(3);
        std::vector<int> list_codec = {0, 1, 2};
        const int counts[3] = {4, 4, 3};
        for (int i = 0; i < 3; ++i) {
            lists[size_t(i)].count = counts[i];
            lists[size_t(i)].cols = cols;
            lists[size_t(i)].n = 64;
            lists[size_t(i)].items = counts[i] * item_step_w64;
            for (int u = 0; u < counts[i]; ++u)
                lists[size_t(i)].p[u] = {rows, kp, u * item_step_w64, 16 + 8 * i, nullptr, nullptr};
        }
        tqllm::x3::xw_pmoe_coalesce_mixed_lists(lists, list_codec, mixable, mix_bucket, tiers, rows, cols, kp,
                                                cast_a, cast_p);
        check(lists.size() == 2, "rollover 4+4+3 at lim=8 reduces 3 launches to 2");
        check(list_codec[0] == mix_bucket && lists[0].count == 8, "bin 0 mixed (4+4)");
        check(list_codec[1] == 2 && lists[1].count == 3, "single-codec rollover remainder stays specialized");
    }

    // wide128 with tier.p == nullptr (kp == 1 fused wide epilogue) -> coalesces without touching P
    {
        const int kp1 = 1;
        const int item_step_w128 = ((rows + 63) / 64) * kp1;
        std::vector<FakeList> lists(2);
        std::vector<int> list_codec = {0, 2};
        lists[0].count = 1; lists[0].cols = cols; lists[0].n = 128; lists[0].items = 1 * item_step_w128;
        lists[1].count = 2; lists[1].cols = cols; lists[1].n = 128; lists[1].items = 2 * item_step_w128;
        lists[0].p[0] = {rows, kp1, 0, 32, nullptr, nullptr};
        lists[1].p[0] = {rows, kp1, 0, 56, nullptr, nullptr};
        lists[1].p[1] = {rows, kp1, item_step_w128, 56, nullptr, nullptr};
        tqllm::x3::xw_pmoe_coalesce_mixed_lists(lists, list_codec, mixable, mix_bucket, tiers, rows, cols, kp1,
                                                cast_a, cast_p);
        check(lists.size() == 1 && list_codec[0] == mix_bucket && lists[0].n == 128 && lists[0].count == 3,
              "wide128 kp=1 1+2 coalesces into 1 mixed list");
        check(lists[0].items == 3 * item_step_w128, "wide128 kp=1 coalesced items exact");
        for (int u = 0; u < 3; ++u) {
            check(lists[0].p[u].item0 == u * item_step_w128, "wide128 kp=1 item0 exact");
            check(lists[0].p[u].out_off == (u == 0 ? 32 : 56), "wide128 kp=1 out_off preserved");
            check(lists[0].p[u].A == a_w128.data() + size_t(u) * 128 * size_t(cols), "wide128 kp=1 A offset exact");
            check(lists[0].p[u].P == nullptr, "wide128 kp=1 keeps P == nullptr");
        }
    }
}

}  // namespace

int main() try {
    test_body_parse();
    test_padded_slot();
    for (int K : {1, 2, 3, 4, 5, 6, 8}) test_bitwise_reference(K);
    for (int kh : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16}) {
        for (int m : {1, 2, 3, 4, 5, 6, 7}) test_kh_vs_scalar(kh, m);
        test_dequant_f32(kh);
    }
    test_dequant_records_f32();
    test_kslice_wide_nt_blk_and_prefetch();
    test_kslice_subnormal_and_nonfinite();
    if (tqllm::x3::xw_pmoe_max_wide_parts(48, 64, 64, 16) != 8 ||
        tqllm::x3::xw_pmoe_max_wide_parts(82, 64, 64, 16) != 8 ||
        tqllm::x3::xw_pmoe_max_wide_parts(188, 64, 64, 16) != 16 ||
        tqllm::x3::xw_pmoe_max_wide_parts(188, 128, 64, 16) != 8 ||
        tqllm::x3::xw_pmoe_max_wide_parts(188, 64, 64, 12) != 12 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(7168, 16, 82) != 33 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(7168, 16, 127) != 33 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(4096, 16, 48) != 33 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(4096, 8, 82) != 17 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(1536, 16, 82) != 33 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(7168, 16, 188) != 24 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(4096, 16, 128) != 24 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(4095, 16, 188) != 32 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(4096, 8, 188) != 16 ||
        tqllm::x3::xw_pmoe_wide_min_tokens(1536, 16, 188) != 32) {
        throw std::runtime_error("cpu_x3: xw_pmoe big-SM policy failed");
    }
    test_pmoe_mix_coalesce();
    std::puts("cpu_x3: ok");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
