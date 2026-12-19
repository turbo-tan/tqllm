#include "cpu_x3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
    for (int kh = 2; kh <= 12; ++kh) {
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

void test_kh_vs_scalar(int kh, int m) {
    constexpr int R = 256, C = 256;
    const size_t words = size_t(8 * kh);
    const size_t tb = size_t(R / 16) * size_t(C / 16) * words * 2u;
    const size_t body_bytes = tb + (size_t(R) + size_t(C)) * 2u;
    std::vector<uint16_t> buf(body_bytes / 2u);
    for (size_t i = 0; i < tb / 2u; ++i) buf[i] = uint16_t(lcg() >> 16);
    for (size_t i = tb / 2u; i < buf.size(); ++i)
        buf[i] = f32_to_fp16(0.25f + float(lcg() & 255u) * (0.75f / 255.0f));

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
    if (krel >= 1e-5) {
        throw std::runtime_error("cpu_x3 kslice mismatch kh=" + std::to_string(kh) + " m=" + std::to_string(m) +
                                 " rel_rms=" + std::to_string(krel));
    }
}

void test_dequant_f32(int kh) {
    constexpr int R = 256, C = 256;
    const size_t words = size_t(8 * kh);
    const size_t tb = size_t(R / 16) * size_t(C / 16) * words * 2u;
    const size_t body_bytes = tb + (size_t(R) + size_t(C)) * 2u;
    std::vector<uint16_t> buf(body_bytes / 2u);
    for (size_t i = 0; i < tb / 2u; ++i) buf[i] = uint16_t(lcg() >> 16);
    for (size_t i = tb / 2u; i < buf.size(); ++i)
        buf[i] = f32_to_fp16(0.25f + float(lcg() & 255u) * (0.75f / 255.0f));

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

}  // namespace

int main() try {
    test_body_parse();
    for (int kh : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}) {
        for (int m : {1, 2, 3, 4, 5, 6, 7}) test_kh_vs_scalar(kh, m);
        test_dequant_f32(kh);
    }
    std::puts("cpu_x3: ok");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
