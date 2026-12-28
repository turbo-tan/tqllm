#include "host_tier_cpu_exec.hpp"
#include "host_tier_cpu_act.hpp"
#include "cpu_iq.hpp"
#include "gguf.hpp"
#include "host_tier_speeds.hpp"
#include "os_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

using namespace tqllm;

namespace {

uint32_t g_rng = 0x1234567u;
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

float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

double rel_err_bf16(const uint16_t * ref, const uint16_t * got, size_t n, double * out_ref2 = nullptr) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = bf2f(ref[i]), b = bf2f(got[i]);
        err2 += (a - b) * (a - b);
        ref2 += a * a;
    }
    if (out_ref2) *out_ref2 = ref2;
    return std::sqrt(err2 / std::max(1e-12, ref2));
}

void check(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("host_tier_cpu_exec FAIL: " + msg);
}

std::vector<char> make_x3_expert(int H, int F, int kh) {
    auto make_proj = [&](int rows, int cols) {
        const size_t tb = size_t(rows / 16) * size_t(cols / 16) * size_t(8 * kh) * 2u;
        const size_t total = tb + (size_t(rows) + size_t(cols)) * 2u;
        std::vector<char> out(total);
        auto * p16 = reinterpret_cast<uint16_t *>(out.data());
        for (size_t i = 0; i < tb / 2u; ++i) p16[i] = uint16_t(lcg() >> 16);
        for (size_t i = tb / 2u; i < total / 2u; ++i)
            p16[i] = f32_to_fp16(0.25f + float(lcg() & 255u) * (0.5f / 255.0f));
        return out;
    };
    const auto g = make_proj(F, H), u = make_proj(F, H), d = make_proj(H, F);
    std::vector<char> blk;
    blk.reserve(g.size() + u.size() + d.size());
    blk.insert(blk.end(), g.begin(), g.end());
    blk.insert(blk.end(), u.begin(), u.end());
    blk.insert(blk.end(), d.begin(), d.end());
    return blk;
}

void test_supports() {
    constexpr int H = 512, F = 256;
    const size_t x3_gu = size_t(F / 16) * size_t(H / 16) * 48u * 2u + (size_t(F) + size_t(H)) * 2u;
    const size_t x3_dn = size_t(H / 16) * size_t(F / 16) * 48u * 2u + (size_t(H) + size_t(F)) * 2u;
    HostTierCpuLayerDesc d_x3{GGML_X3, GGML_X3, GGML_X3, {x3_gu, 0, x3_gu, 0, x3_dn, 0}, 7.0f};
    check(HostTierCpuExec::supports_layer(d_x3, H, F), "supports GGML_X3");

    HostTierCpuLayerDesc d_bad_iq{GGML_IQ1_S, GGML_IQ1_S, GGML_IQ1_S, {1024, 0, 1024, 0, 1024, 0}, 0.0f};
    check(!HostTierCpuExec::supports_layer(d_bad_iq, H, F), "rejects GGML_IQ1_S with mismatched piece sizes");
    HostTierCpuLayerDesc d_f16{GGML_F16, GGML_F16, GGML_F16, {size_t(F) * H * 2, 0, size_t(F) * H * 2, 0, size_t(H) * F * 2, 0}, 0.0f};
    check(!HostTierCpuExec::supports_layer(d_f16, H, F), "rejects unsupported GGML_F16");

    const size_t q8_gu = size_t(cpu::kq_row_bytes(GGML_Q8_0, H)) * size_t(F);
    const size_t q8_dn = size_t(cpu::kq_row_bytes(GGML_Q8_0, F)) * size_t(H);
    HostTierCpuLayerDesc d_q8{GGML_Q8_0, GGML_Q8_0, GGML_Q8_0, {q8_gu, 0, q8_gu, 0, q8_dn, 0}, 0.0f};
    check(HostTierCpuExec::supports_layer(d_q8, H, F), "supports GGML_Q8_0");

    const size_t k4_gw = size_t(cpu::kq_row_bytes(cpu::kK4, H)) * size_t(F);
    const size_t k4_ga = size_t(cpu::kq_aux_row_bytes(cpu::kK4, H)) * size_t(F);
    const size_t k6_dw = size_t(cpu::kq_row_bytes(cpu::kK6, F)) * size_t(H);
    const size_t k6_da = size_t(cpu::kq_aux_row_bytes(cpu::kK6, F)) * size_t(H);
    HostTierCpuLayerDesc d_mix{GGML_Q4_K, GGML_Q4_K, GGML_Q6_K, {k4_gw, k4_ga, k4_gw, k4_ga, k6_dw, k6_da}, 0.0f};
    check(HostTierCpuExec::supports_layer(d_mix, H, F), "supports mixed native K4/K6 bank layout");

    // All 12 IQ/Q2_K/Q3_K/NVFP4G + Q8_0/MXFP4 split bank layouts must be accepted with exact piece sizes.
    auto bank_sizes = [](uint32_t ty, int rows, int cols, size_t & wb, size_t & ab) {
        if (ty == GGML_Q8_0) {
            wb = size_t(cpu::kq_row_bytes(cpu::kQ8e, cols)) * size_t(rows);
            ab = size_t(cpu::kq_aux_row_bytes(cpu::kQ8e, cols)) * size_t(rows);
        } else if (ty == GGML_MXFP4) {
            wb = size_t(cpu::kq_row_bytes(cpu::kMxfp4Split, cols)) * size_t(rows);
            ab = size_t(cpu::kq_aux_row_bytes(cpu::kMxfp4Split, cols)) * size_t(rows);
        } else if (ty == GGML_Q4_K || ty == GGML_Q5_K || ty == GGML_Q6_K) {
            const uint32_t kt = ty == GGML_Q4_K ? cpu::kK4 : ty == GGML_Q5_K ? cpu::kK5 : cpu::kK6;
            wb = size_t(cpu::kq_row_bytes(kt, cols)) * size_t(rows);
            ab = size_t(cpu::kq_aux_row_bytes(kt, cols)) * size_t(rows);
        } else {
            wb = size_t(cpu::iq_bank_row_bytes(ty, cols)) * size_t(rows);
            ab = size_t(cpu::iq_bank_aux_row_bytes(ty, cols)) * size_t(rows);
        }
    };
    const uint32_t all_bank_types[] = {
        GGML_Q8_0, GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,
        GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ3_XXS, GGML_IQ1_S, GGML_IQ4_NL,
        GGML_IQ3_S, GGML_IQ2_S, GGML_IQ4_XS, GGML_IQ1_M, GGML_MXFP4, GGML_NVFP4G,
    };
    for (uint32_t ty : all_bank_types) {
        size_t gw = 0, ga = 0, dw = 0, da = 0;
        bank_sizes(ty, F, H, gw, ga);
        bank_sizes(ty, H, F, dw, da);
        HostTierCpuLayerDesc d{ty, ty, ty, {gw, ga, gw, ga, dw, da}, 0.0f};
        check(HostTierCpuExec::supports_layer(d, H, F), "supports bank layout for type " + std::to_string(ty));
    }
}

void test_x3_multithread_dedup(int kh) {
    constexpr int H = 512, F = 256, N_TOK = 4, N_EXP = 3;
    const size_t gu_b = size_t(F / 16) * size_t(H / 16) * size_t(8 * kh) * 2u + (size_t(F) + size_t(H)) * 2u;
    const size_t dn_b = size_t(H / 16) * size_t(F / 16) * size_t(8 * kh) * 2u + (size_t(H) + size_t(F)) * 2u;
    HostTierCpuLayerDesc desc{GGML_X3, GGML_X3, GGML_X3, {gu_b, 0, gu_b, 0, dn_b, 0}, 7.0f};

    std::vector<std::vector<char>> exps;
    for (int e = 0; e < N_EXP; ++e) exps.push_back(make_x3_expert(H, F, kh));

    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.005f;

    // 7 assignments across 4 tokens sharing 3 experts, written to non-contiguous out_rows
    std::vector<HostTierCpuAssignment> asgs = {
        {0, 0, 2, exps[2].data()},
        {0, 1, 0, exps[0].data()},
        {1, 2, 2, exps[2].data()},
        {1, 3, 1, exps[1].data()},
        {2, 4, 0, exps[0].data()},
        {3, 5, 2, exps[2].data()},
        {3, 6, 1, exps[1].data()},
    };

    HostTierCpuExec exec1(H, F, 1);
    HostTierCpuExec exec4(H, F, 4);
    check(exec4.hidden() == H && exec4.ff() == F, "hidden()/ff() accessors match constructor");
    std::vector<uint16_t> out1(asgs.size() * size_t(H), 0xA5A5u);
    std::vector<uint16_t> out4(asgs.size() * size_t(H), 0x5A5Au);
    exec1.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out1.data());
    exec4.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out4.data());
    // K-slice count depends on thread count for KH in {4,5,6}, so FP32 reduction order can differ by ~1e-6 rel_rms;
    // KH outside {4,5,6} uses identical K order across thread counts and must be bit-identical.
    if (kh < 4 || kh > 6) {
        check(out1 == out4, "X3 4-thread run is bit-identical to 1-thread run for KH=" + std::to_string(kh));
    } else {
        double ref2 = 0.0;
        const double rel_rms = rel_err_bf16(out1.data(), out4.data(), out1.size(), &ref2);
        check(ref2 > 0.0 && rel_rms < 1e-3,
              "X3 4-thread run matches 1-thread run within FP32 K-slice tolerance for KH=" + std::to_string(kh));
    }
    // Verify park() + wake produces identical output.
    exec4.park();
    std::vector<uint16_t> out4_park(asgs.size() * size_t(H), 0x3C3Cu);
    exec4.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out4_park.data());
    check(out4_park == out4, "X3 4-thread run after park() is bit-identical");

    // Batch invariance: running a single assignment alone is bit-identical on 1t (fixed K order across M=1..3)
    // and on 4t for KH outside {4,5,6}; on 4t for KH in {4,5,6} dynamic K-slice counts vary with batch size so
    // FP32 reduction order stays within tight relative RMS tolerance.
    for (size_t i = 0; i < asgs.size(); ++i) {
        HostTierCpuAssignment solo = asgs[i];
        solo.out_row = 0;
        std::vector<uint16_t> y1(size_t(H), 0), y4(size_t(H), 0);
        exec1.run(desc, x.data(), N_TOK, &solo, 1, y1.data());
        exec4.run(desc, x.data(), N_TOK, &solo, 1, y4.data());
        const uint16_t * row1 = out1.data() + i * size_t(H);
        const uint16_t * row4 = out4.data() + i * size_t(H);
        check(std::memcmp(y1.data(), row1, size_t(H) * sizeof(uint16_t)) == 0,
              "X3 1t batch invariance bit-identical for assignment " + std::to_string(i));
        if (kh < 4 || kh > 6) {
            check(std::memcmp(y4.data(), row4, size_t(H) * sizeof(uint16_t)) == 0,
                  "X3 4t batch invariance bit-identical for assignment " + std::to_string(i));
        } else {
            double r2 = 0.0;
            const double rel = rel_err_bf16(y4.data(), row4, size_t(H), &r2);
            check(r2 > 0.0 && rel < 1e-3,
                  "X3 4t batch invariance within FP32 K-slice tolerance for assignment " + std::to_string(i));
        }
    }
}

void test_q8_multithread() {
    constexpr int H = 256, F = 256, N_TOK = 2;
    const size_t gu_b = size_t(cpu::kq_row_bytes(GGML_Q8_0, H)) * size_t(F);
    const size_t dn_b = size_t(cpu::kq_row_bytes(GGML_Q8_0, F)) * size_t(H);
    HostTierCpuLayerDesc desc{GGML_Q8_0, GGML_Q8_0, GGML_Q8_0, {gu_b, 0, gu_b, 0, dn_b, 0}, 0.0f};
    std::vector<char> blk(2 * gu_b + dn_b, 0);
    // Fill valid Q8_0 blocks (2-byte fp16 scale + 32 int8 weights)
    for (size_t off = 0; off + 34 <= blk.size(); off += 34) {
        const uint16_t sc = f32_to_fp16(0.05f);
        std::memcpy(blk.data() + off, &sc, 2);
        for (int j = 0; j < 32; ++j) blk[off + 2 + size_t(j)] = char(int(lcg() & 31u) - 16);
    }
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 255u) - 128) * 0.01f;
    HostTierCpuAssignment asgs[2] = {{0, 0, 5, blk.data()}, {1, 1, 5, blk.data()}};
    HostTierCpuExec exec1(H, F, 1), exec4(H, F, 4);
    std::vector<uint16_t> o1(2 * size_t(H), 0), o4(2 * size_t(H), 0);
    exec1.run(desc, x.data(), N_TOK, asgs, 2, o1.data());
    exec4.run(desc, x.data(), N_TOK, asgs, 2, o4.data());
    check(o1 == o4, "Q8_0 4-thread run is bit-identical to 1-thread run");
}

void test_f16_to_f32() {
    // 11 elements (> 8 to cover both AVX/F16C vector body and scalar tail): +0, -0, +1, -2.5, subnormal, +inf, -inf, NaN, normals
    const uint16_t in[11] = {0x0000u, 0x8000u, 0x3C00u, 0xC100u, 0x0001u, 0x7C00u, 0xFC00u, 0x7E00u, 0x3800u, 0xBC00u, 0x0400u};
    float out[11] = {};
    HostTierCpuExec::f16_to_f32(in, out, 11);
    check(out[0] == 0.0f && !std::signbit(out[0]), "f16_to_f32 +0");
    check(out[1] == 0.0f && std::signbit(out[1]), "f16_to_f32 -0");
    check(out[2] == 1.0f && out[3] == -2.5f, "f16_to_f32 normal values");
    check(std::fabs(out[4] - std::ldexp(1.0f, -24)) < 1e-12f, "f16_to_f32 min subnormal");
    check(std::isinf(out[5]) && out[5] > 0.0f && std::isinf(out[6]) && out[6] < 0.0f, "f16_to_f32 +/-inf");
    check(std::isnan(out[7]), "f16_to_f32 NaN");
    check(out[8] == 0.5f && out[9] == -1.0f && std::fabs(out[10] - std::ldexp(1.0f, -14)) < 1e-10f, "f16_to_f32 tail");
}

void test_x3_prefill_chunk_multibatch() {
    // 48 tokens x 4 assignments = 192 flat assignments (> 128 kslice scratch batch cap) across 6 experts.
    constexpr int H = 512, F = 256, N_TOK = 48, N_EXP = 6, K = 4;
    const int kh = 6;
    const size_t gu_b = size_t(F / 16) * size_t(H / 16) * size_t(8 * kh) * 2u + (size_t(F) + size_t(H)) * 2u;
    const size_t dn_b = size_t(H / 16) * size_t(F / 16) * size_t(8 * kh) * 2u + (size_t(H) + size_t(F)) * 2u;
    HostTierCpuLayerDesc desc{GGML_X3, GGML_X3, GGML_X3, {gu_b, 0, gu_b, 0, dn_b, 0}, 7.0f};
    std::vector<std::vector<char>> exps;
    for (int e = 0; e < N_EXP; ++e) exps.push_back(make_x3_expert(H, F, kh));
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.004f;
    std::vector<HostTierCpuAssignment> asgs;
    asgs.reserve(N_TOK * K);
    int row = 0;
    for (int t = 0; t < N_TOK; ++t) {
        for (int k = 0; k < K; ++k) {
            const int e = (t * 3 + k) % N_EXP;
            asgs.push_back({t, row++, e, exps[size_t(e)].data()});
        }
    }
    HostTierCpuExec exec1(H, F, 1), exec4(H, F, 4);
    std::vector<uint16_t> out1(asgs.size() * size_t(H), 0xA5A5u);
    std::vector<uint16_t> out4(asgs.size() * size_t(H), 0x5A5Au);
    exec1.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out1.data());
    exec4.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out4.data());
    check(rel_err_bf16(out1.data(), out4.data(), out1.size()) < 1e-3,
          "X3 48-token multi-batch 4-thread matches 1-thread within K-slice FP32 tolerance");
    // Determinism across repeated 4-thread runs.
    std::vector<uint16_t> out4_b(asgs.size() * size_t(H), 0x3C3Cu);
    exec4.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out4_b.data());
    check(out4_b == out4, "X3 48-token multi-batch 4-thread is bit-deterministic");
    // Spot-check solo invariance across the 128-assignment batch boundary (0, 127, 128, 191).
    for (size_t i : {size_t(0), size_t(127), size_t(128), size_t(191)}) {
        HostTierCpuAssignment solo = asgs[i];
        solo.out_row = 0;
        std::vector<uint16_t> ys(size_t(H), 0);
        exec1.run(desc, x.data(), N_TOK, &solo, 1, ys.data());
        for (int c = 0; c < H; ++c)
            check(ys[size_t(c)] == out1[i * size_t(H) + size_t(c)],
                  "X3 48-token multi-batch solo invariance bit-identical at " + std::to_string(i));
    }
}

void test_x3_wide_prefill_token_indices() {
    // n_tokens = 200 (> kMaxTokens = 64), while each distinct expert serves 1..3 tokens scattered across [0..199].
    constexpr int H = 512, F = 256, N_TOK = 200, N_EXP = 5;
    const int kh = 6;
    const size_t gu_b = size_t(F / 16) * size_t(H / 16) * size_t(8 * kh) * 2u + (size_t(F) + size_t(H)) * 2u;
    const size_t dn_b = size_t(H / 16) * size_t(F / 16) * size_t(8 * kh) * 2u + (size_t(H) + size_t(F)) * 2u;
    HostTierCpuLayerDesc desc{GGML_X3, GGML_X3, GGML_X3, {gu_b, 0, gu_b, 0, dn_b, 0}, 7.0f};
    std::vector<std::vector<char>> exps;
    for (int e = 0; e < N_EXP; ++e) exps.push_back(make_x3_expert(H, F, kh));
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.004f;
    std::vector<HostTierCpuAssignment> asgs = {
        {0, 0, 0, exps[0].data()},
        {75, 1, 0, exps[0].data()},
        {199, 2, 0, exps[0].data()},
        {64, 3, 1, exps[1].data()},
        {128, 4, 2, exps[2].data()},
        {150, 5, 2, exps[2].data()},
        {190, 6, 3, exps[3].data()},
        {101, 7, 4, exps[4].data()},
    };
    HostTierCpuExec exec1(H, F, 1), exec4(H, F, 4);
    std::vector<uint16_t> out1(asgs.size() * size_t(H), 0xA5A5u);
    std::vector<uint16_t> out4(asgs.size() * size_t(H), 0x5A5Au);
    std::vector<uint16_t> out4_b(asgs.size() * size_t(H), 0x3C3Cu);
    exec1.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out1.data());
    exec4.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out4.data());
    exec4.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out4_b.data());
    check(rel_err_bf16(out1.data(), out4.data(), out1.size()) < 1e-3,
          "X3 wide n_tokens=200 4-thread run matches 1-thread run within K-slice FP32 tolerance");
    check(out4_b == out4, "X3 wide n_tokens=200 4-thread run is bit-deterministic");
    for (size_t i = 0; i < asgs.size(); ++i) {
        HostTierCpuAssignment solo = asgs[i];
        solo.out_row = 0;
        std::vector<uint16_t> ys(size_t(H), 0);
        exec1.run(desc, x.data(), N_TOK, &solo, 1, ys.data());
        for (int c = 0; c < H; ++c)
            check(ys[size_t(c)] == out1[i * size_t(H) + size_t(c)],
                  "X3 wide n_tokens=200 solo invariance bit-identical at " + std::to_string(i));
    }
}

void test_async_multiwave_and_error() {
    // 600 assignments with every expert having 75 tokens (> kMaxTokens = 64), forcing multi-wave
    // splitting on the per-expert kMaxTokens boundary and verifying determinism + error recovery.
    constexpr int H = 256, F = 256, N_TOK = 100, N_EXP = 8;
    const int kh = 4;
    const size_t gu_b = size_t(F / 16) * size_t(H / 16) * size_t(8 * kh) * 2u + (size_t(F) + size_t(H)) * 2u;
    const size_t dn_b = size_t(H / 16) * size_t(F / 16) * size_t(8 * kh) * 2u + (size_t(H) + size_t(F)) * 2u;
    HostTierCpuLayerDesc desc{GGML_X3, GGML_X3, GGML_X3, {gu_b, 0, gu_b, 0, dn_b, 0}, 7.0f};
    std::vector<std::vector<char>> exps;
    for (int e = 0; e < N_EXP; ++e) exps.push_back(make_x3_expert(H, F, kh));
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.004f;

    std::vector<HostTierCpuAssignment> asgs;
    int row = 0;
    for (int t = 0; t < 75; ++t) asgs.push_back({t, row++, 0, exps[0].data()});
    for (int e = 1; e < N_EXP; ++e) {
        for (int t = 0; t < 75; ++t) asgs.push_back({(t + e * 7) % N_TOK, row++, e, exps[size_t(e)].data()});
    }
    check(int(asgs.size()) == 600, "async test has 600 > kMaxAssign assignments");

    std::vector<uint16_t> x_f16(x.size());
    for (size_t i = 0; i < x.size(); ++i) x_f16[i] = f32_to_fp16(x[i]);
    std::vector<float> x_rt(x.size());
    HostTierCpuExec::f16_to_f32(x_f16.data(), x_rt.data(), x_f16.size());

    HostTierCpuExec exec(H, F, 4);
    std::vector<uint16_t> out_async(asgs.size() * size_t(H), 0xA5A5u);
    exec.start_async_f16(desc, x_f16.data(), N_TOK, asgs, out_async.data());
    check(exec.async_active(), "async_active true while running");
    const double ms = exec.wait_async();
    check(!exec.async_active() && ms >= 0.0, "wait_async clears async_active and returns non-negative ms");

    // Spot-check outputs across wave and >kMaxTokens boundaries against synchronous run().
    HostTierCpuExec ref(H, F, 1);
    auto bf2f = [](uint16_t b) {
        const uint32_t u = uint32_t(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    for (size_t idx : {size_t(0), size_t(63), size_t(64), size_t(74), size_t(511), size_t(512), size_t(599)}) {
        HostTierCpuAssignment solo = asgs[idx];
        solo.out_row = 0;
        std::vector<uint16_t> ys(size_t(H), 0);
        ref.run(desc, x_rt.data(), N_TOK, &solo, 1, ys.data());
        double err2 = 0.0, ref2 = 0.0;
        for (int c = 0; c < H; ++c) {
            const double a = bf2f(ys[size_t(c)]), b = bf2f(out_async[idx * size_t(H) + size_t(c)]);
            err2 += (a - b) * (a - b);
            ref2 += a * a;
        }
        check(std::sqrt(err2 / std::max(1e-12, ref2)) < 3e-3,
              "async multi-wave output matches sync ref at " + std::to_string(idx) + " err=" +
                  std::to_string(std::sqrt(err2 / std::max(1e-12, ref2))));
    }
    std::vector<uint16_t> out_async2(asgs.size() * size_t(H), 0x3C3Cu);
    exec.start_async_f16(desc, x_f16.data(), N_TOK, asgs, out_async2.data());
    (void) exec.wait_async();
    check(out_async2 == out_async, "async multi-wave 4-thread run is bit-deterministic");

    // Error propagation from async runner leaves exec healthy for subsequent calls.
    std::vector<HostTierCpuAssignment> bad = {{0, 0, 0, nullptr}};
    exec.start_async_f16(desc, x_f16.data(), N_TOK, bad, out_async.data());
    bool threw = false;
    try { (void) exec.wait_async(); } catch (const std::invalid_argument &) { threw = true; }
    check(threw && !exec.async_active(), "async error propagates and resets async_active");

    std::vector<HostTierCpuAssignment> good = {{0, 0, 0, exps[0].data()}};
    std::vector<uint16_t> out_ok(size_t(H), 0);
    exec.start_async_f16(desc, x_f16.data(), N_TOK, good, out_ok.data());
    (void) exec.wait_async();
    for (int c = 0; c < H; ++c) {
        const double a = bf2f(out_ok[size_t(c)]), b = bf2f(out_async[size_t(c)]);
        check(std::fabs(a - b) < 1e-2, "async runner healthy after error");
    }
}

void test_heterogeneous_bank_formats() {
    constexpr int H = 512, F = 256, N_TOK = 6;
    auto bank_sizes = [](uint32_t ty, int rows, int cols, size_t & wb, size_t & ab) {
        if (ty == GGML_Q8_0) {
            wb = size_t(cpu::kq_row_bytes(cpu::kQ8e, cols)) * size_t(rows);
            ab = size_t(cpu::kq_aux_row_bytes(cpu::kQ8e, cols)) * size_t(rows);
        } else if (ty == GGML_MXFP4) {
            wb = size_t(cpu::kq_row_bytes(cpu::kMxfp4Split, cols)) * size_t(rows);
            ab = size_t(cpu::kq_aux_row_bytes(cpu::kMxfp4Split, cols)) * size_t(rows);
        } else if (ty == GGML_Q4_K || ty == GGML_Q5_K || ty == GGML_Q6_K) {
            const uint32_t kt = ty == GGML_Q4_K ? cpu::kK4 : ty == GGML_Q5_K ? cpu::kK5 : cpu::kK6;
            wb = size_t(cpu::kq_row_bytes(kt, cols)) * size_t(rows);
            ab = size_t(cpu::kq_aux_row_bytes(kt, cols)) * size_t(rows);
        } else {
            wb = size_t(cpu::iq_bank_row_bytes(ty, cols)) * size_t(rows);
            ab = size_t(cpu::iq_bank_aux_row_bytes(ty, cols)) * size_t(rows);
        }
    };
    auto fill_proj = [](uint32_t ty, int rows, int cols, uint8_t * w, size_t wb, uint8_t * a, size_t ab) {
        for (size_t i = 0; i < wb; ++i) w[i] = uint8_t(lcg() >> 16);
        for (size_t i = 0; i < ab; ++i) a[i] = uint8_t(lcg() >> 16);
        const uint16_t h_sc = 0x1800u;  // small positive FP16 normal
        auto put16 = [&](size_t off) { std::memcpy(a + off, &h_sc, 2); };
        if (ty == GGML_MXFP4) {
            std::memset(a, 123, ab);
        } else if (ty == GGML_Q8_0 || ty == GGML_IQ4_NL) {
            for (size_t off = 0; off + 2 <= ab; off += 2) put16(off);
        } else if (ty == GGML_NVFP4G) {
            const size_t ar = ab / size_t(rows);
            const float gs = 0.05f;
            for (int r = 0; r < rows; ++r) {
                for (size_t j = 0; j < size_t(cols / 16); ++j) a[size_t(r) * ar + j] = 0x30u;
                std::memcpy(a + size_t(r) * ar + size_t(cols / 16), &gs, 4);
            }
        } else if (ty == GGML_IQ1_M) {
            const size_t nb = size_t(rows) * size_t(cols) / 256u;
            for (size_t b = 0; b < nb; ++b) {
                for (int s = 0; s < 4; ++s) {
                    const uint16_t v = uint16_t((((h_sc >> (4 * s)) & 0xFu) << 12) | 0x0555u);
                    std::memcpy(a + b * 24u + 16u + size_t(s) * 2u, &v, 2);
                }
            }
        } else {
            const size_t nb = size_t(rows) * size_t(cols) / 256u;
            const size_t a_blk = ab / nb;
            const size_t d_off = (ty == GGML_Q2_K || ty == GGML_Q3_K || ty == GGML_Q6_K) ? 16u : 0u;
            for (size_t b = 0; b < nb; ++b) {
                put16(b * a_blk + d_off);
                if (ty == GGML_Q2_K || ty == GGML_Q4_K || ty == GGML_Q5_K) put16(b * a_blk + d_off + 2u);
            }
        }
    };

    struct MixCase { const char * name; uint32_t g, u, d; };
    const MixCase cases[] = {
        {"IQ2_XS/IQ2_XS/MXFP4", GGML_IQ2_XS, GGML_IQ2_XS, GGML_MXFP4},
        {"IQ2_S/IQ2_S/IQ3_S", GGML_IQ2_S, GGML_IQ2_S, GGML_IQ3_S},
        {"IQ3_XXS/IQ3_XXS/IQ3_S", GGML_IQ3_XXS, GGML_IQ3_XXS, GGML_IQ3_S},
        {"Q2_K/Q3_K/IQ4_XS", GGML_Q2_K, GGML_Q3_K, GGML_IQ4_XS},
        {"IQ4_NL/IQ1_S/IQ1_M", GGML_IQ4_NL, GGML_IQ1_S, GGML_IQ1_M},
        {"Q8_0/Q4_K/NVFP4G", GGML_Q8_0, GGML_Q4_K, GGML_NVFP4G},
    };
    HostTierCpuExec exec1(H, F, 1);
    HostTierCpuExec exec4(H, F, 4);
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.005f;

    for (const auto & mc : cases) {
        HostTierCpuLayerDesc desc{};
        desc.gate_type = mc.g;
        desc.up_type = mc.u;
        desc.down_type = mc.d;
        bank_sizes(mc.g, F, H, desc.piece[0], desc.piece[1]);
        bank_sizes(mc.u, F, H, desc.piece[2], desc.piece[3]);
        bank_sizes(mc.d, H, F, desc.piece[4], desc.piece[5]);
        desc.swiglu_limit = 7.0f;
        check(HostTierCpuExec::supports_layer(desc, H, F), std::string("supports ") + mc.name);

        size_t total_b = 0;
        for (size_t s : desc.piece) total_b += s;
        std::vector<char> blk(total_b, 0);
        size_t off = 0;
        const uint32_t tys[3] = {mc.g, mc.u, mc.d};
        const int rs[3] = {F, F, H}, cs[3] = {H, H, F};
        for (int p = 0; p < 3; ++p) {
            const size_t wb = desc.piece[size_t(2 * p)], ab = desc.piece[size_t(2 * p + 1)];
            fill_proj(tys[p], rs[p], cs[p], reinterpret_cast<uint8_t *>(blk.data() + off), wb,
                      reinterpret_cast<uint8_t *>(blk.data() + off + wb), ab);
            off += wb + ab;
        }
        // Test M = 1..6 sharing one expert: 1-thread vs 4-thread must be bit-identical and finite.
        std::vector<HostTierCpuAssignment> asgs;
        for (int t = 0; t < N_TOK; ++t) asgs.push_back({t, t, 0, blk.data()});
        std::vector<uint16_t> o1(size_t(N_TOK) * size_t(H), 0xA5A5u);
        std::vector<uint16_t> o4(size_t(N_TOK) * size_t(H), 0x5A5Au);
        exec1.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), o1.data());
        exec4.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), o4.data());
        check(o1 == o4, std::string("1t == 4t bit-identical for heterogeneous ") + mc.name);
        // Single-token output must match row 0 of 6-token batched output (tolerance for FMA/batch order).
        std::vector<uint16_t> o_single(size_t(H), 0);
        exec4.run(desc, x.data(), N_TOK, asgs.data(), 1, o_single.data());
        auto bf2f = [](uint16_t b) { const uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; };
        for (int c = 0; c < H; ++c) {
            const float a = bf2f(o_single[size_t(c)]), b = bf2f(o4[size_t(c)]);
            check(std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= 1e-2f * std::max(1.0f, std::fabs(a)),
                  std::string("M=1 matches M=6 row 0 for ") + mc.name);
        }
        const int min_vw = (mc.g == GGML_Q4_K || mc.u == GGML_Q4_K || mc.d == GGML_Q4_K) ? 1 : 6;
        const auto tm = exec4.calibrate(desc);
        check(tm.valid() && tm.estimate_ms(1) > 0.0 && tm.vec_width == min_vw,
              std::string("calibrate valid for ") + mc.name);
    }

    // Parallel Stage 2 regression test: F = 512 (>= 512, % 256 == 0) with total_flat = 2 <= threads = 4
    // exercises parallel SwiGLU + quantize_x_range across d_blk=256 (IQ3_S, Q2_K), d_blk=32 (IQ4_NL, MXFP4),
    // FP32 (!uses_q8, NVFP4G), and K-order fallback (Q4_K) with reused scratch buffers across consecutive calls.
    {
        constexpr int FP2 = 512, N2 = 2;
        const MixCase p2_cases[] = {
            {"P2-IQ3_S(blk256)", GGML_IQ2_XXS, GGML_IQ2_XXS, GGML_IQ3_S},
            {"P2-Q2_K(blk256)",  GGML_Q2_K,    GGML_Q3_K,    GGML_Q2_K},
            {"P2-IQ4_NL(blk32)", GGML_IQ2_S,   GGML_IQ4_NL,  GGML_IQ4_NL},
            {"P2-MXFP4(blk32)",  GGML_IQ2_XS,  GGML_IQ2_XS,  GGML_MXFP4},
            {"P2-NVFP4G(fp32)",  GGML_Q8_0,    GGML_IQ3_XXS, GGML_NVFP4G},
            {"P2-Q4_K(qk-fall)", GGML_Q4_K,    GGML_Q4_K,    GGML_Q4_K},
        };
        HostTierCpuExec p1(H, FP2, 1);
        HostTierCpuExec p4(H, FP2, 4);
        std::vector<float> x_a(size_t(N2) * size_t(H)), x_b(size_t(N2) * size_t(H));
        for (float & v : x_a) v = float(int(lcg() & 511u) - 256) * 0.005f;
        for (float & v : x_b) v = float(int(lcg() & 511u) - 256) * 0.004f;
        for (const auto & mc : p2_cases) {
            HostTierCpuLayerDesc desc{};
            desc.gate_type = mc.g;
            desc.up_type = mc.u;
            desc.down_type = mc.d;
            bank_sizes(mc.g, FP2, H, desc.piece[0], desc.piece[1]);
            bank_sizes(mc.u, FP2, H, desc.piece[2], desc.piece[3]);
            bank_sizes(mc.d, H, FP2, desc.piece[4], desc.piece[5]);
            desc.swiglu_limit = 7.0f;
            check(HostTierCpuExec::supports_layer(desc, H, FP2), std::string("supports ") + mc.name);
            size_t total_b = 0;
            for (size_t s : desc.piece) total_b += s;
            std::vector<char> blk(total_b, 0);
            size_t off = 0;
            const uint32_t tys[3] = {mc.g, mc.u, mc.d};
            const int rs[3] = {FP2, FP2, H}, cs[3] = {H, H, FP2};
            for (int p = 0; p < 3; ++p) {
                const size_t wb = desc.piece[size_t(2 * p)], ab = desc.piece[size_t(2 * p + 1)];
                fill_proj(tys[p], rs[p], cs[p], reinterpret_cast<uint8_t *>(blk.data() + off), wb,
                          reinterpret_cast<uint8_t *>(blk.data() + off + wb), ab);
                off += wb + ab;
            }
            const HostTierCpuAssignment asgs[N2] = {{0, 0, 0, blk.data()}, {1, 1, 0, blk.data()}};
            for (const std::vector<float> * xv : {&x_a, &x_b}) {
                std::vector<uint16_t> o1(size_t(N2) * size_t(H), 0xA5A5u);
                std::vector<uint16_t> o4(size_t(N2) * size_t(H), 0x5A5Au);
                p1.run(desc, xv->data(), N2, asgs, N2, o1.data());
                p4.run(desc, xv->data(), N2, asgs, N2, o4.data());
                check(o1 == o4, std::string("parallel Stage 2 1t == 4t bit-identical for ") + mc.name);
            }
        }
    }
}

// The CPU / GPU split of a prompt follows these speeds and picks the output bits: a second start must read the same values.
void test_speeds_are_measured_once() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("tqllm-speeds-" + std::to_string(os::process_id()));
    fs::create_directories(dir);
    const fs::path model = dir / "model.gguf";

    constexpr int H = 512, F = 256;
    const size_t gu = size_t(cpu::kq_row_bytes(GGML_Q8_0, H)) * size_t(F), dn = size_t(cpu::kq_row_bytes(GGML_Q8_0, F)) * size_t(H);
    const HostTierCpuLayerDesc q8{GGML_Q8_0, GGML_Q8_0, GGML_Q8_0, {gu, 0, gu, 0, dn, 0}, 0.0f};
    std::ofstream(model) << std::string(5 * gu, 'x');
    HostTierCpuExec exec(H, F, 2);
    int measured = 0;
    const auto start = [&](const char * gpu, HostTierCpuExec * cpu) {
        SpeedStore store(dir / "speeds", gpu, 2);
        return host_tier_speeds(store, cpu, {q8, q8, q8}, {1, 0, 1}, {gu, gu, gu}, model.string(), [&] { return 20.0 + ++measured / 3.0; });
    };
    const auto a = start("card A", &exec), b = start("card A", &exec);
    check(measured == 1, "the second start does not measure again");
    check(a.pcie_gbps == b.pcie_gbps && a.ddr_gbps == b.ddr_gbps && a.disk_gbps == b.disk_gbps && a.cpu_gbps == b.cpu_gbps,
          "the second start reads the same speeds, bit for bit");
    check(a.disk_gbps > 0.0 && a.eligible == 2 && a.cost.size() == 3 && a.cost[0].valid() && !a.cost[1].valid(),
          "disk speed measured, CPU timings for the eligible layers only");
    for (size_t l = 0; l < 3; ++l)
        check(a.cost[l].pass_ms == b.cost[l].pass_ms && a.cost[l].tok_ms == b.cost[l].tok_ms, "same CPU timing after a restart");
    check(start("card B", &exec).pcie_gbps != a.pcie_gbps && measured == 2, "another GPU has its own values");
    check(start("card A", nullptr).pcie_gbps == a.pcie_gbps && measured == 2, "without a CPU lane: PCIe and disk from the store");
    check(measure_disk_gbps((dir / "missing").string(), gu) == 0.0, "no file: unknown disk speed");
    check(measure_disk_gbps(dir.string(), gu) == 0.0, "directory path: unknown disk speed");
    // A cached 0.0 disk speed (e.g. from an earlier bad path) must self-heal when a regular shard file is passed.
    {
        SpeedStore poison(dir / "speeds_heal", "card H", 2);
        const auto s0 = host_tier_speeds(poison, nullptr, {q8}, {0}, {gu}, (dir / "missing").string(), [] { return 20.0; });
        check(s0.disk_gbps == 0.0, "missing shard caches 0.0 disk speed");
        SpeedStore healed(dir / "speeds_heal", "card H", 2);
        const auto s1 = host_tier_speeds(healed, nullptr, {q8}, {0}, {gu}, model.string(), [] { return 20.0; });
        check(s1.disk_gbps > 0.0, "host_tier_speeds re-measures and heals cached 0.0 disk speed");
        SpeedStore verify_persisted(dir / "speeds_heal", "card H", 2);
        const auto s2 = host_tier_speeds(verify_persisted, nullptr, {q8}, {0}, {gu}, model.string(), [] { return 99.0; });
        check(s2.disk_gbps == s1.disk_gbps && s2.pcie_gbps == 20.0, "healed disk speed persists across restarts");
    }
    fs::remove_all(dir);
}

void test_calibrate() {
    constexpr int H = 512, F = 256;
    const size_t gu_b = size_t(F / 16) * size_t(H / 16) * 48u * 2u + (size_t(F) + size_t(H)) * 2u;
    const size_t dn_b = size_t(H / 16) * size_t(F / 16) * 48u * 2u + (size_t(H) + size_t(F)) * 2u;
    HostTierCpuLayerDesc d_x3{GGML_X3, GGML_X3, GGML_X3, {gu_b, 0, gu_b, 0, dn_b, 0}, 7.0f};
#if defined(__linux__)
    cpu_set_t orig_mask{};
    CPU_ZERO(&orig_mask);
    const bool have_orig_mask = (pthread_getaffinity_np(pthread_self(), sizeof(orig_mask), &orig_mask) == 0);
#endif
    HostTierCpuExec exec(H, F, 4);
    const auto tx = exec.calibrate(d_x3);
    check(tx.valid() && tx.vec_width == 6 && tx.estimate_ms(1) > 0.0 &&
              tx.estimate_ms(6) >= tx.estimate_ms(1) && tx.estimate_ms(7) > tx.estimate_ms(6),
          "calibrate returns monotonic positive timing model for GGML_X3 kslice");

    const size_t q8_gu = size_t(cpu::kq_row_bytes(GGML_Q8_0, H)) * size_t(F);
    const size_t q8_dn = size_t(cpu::kq_row_bytes(GGML_Q8_0, F)) * size_t(H);
    HostTierCpuLayerDesc d_q8{GGML_Q8_0, GGML_Q8_0, GGML_Q8_0, {q8_gu, 0, q8_gu, 0, q8_dn, 0}, 0.0f};
    const auto tq = exec.calibrate(d_q8);
    check(tq.valid() && tq.vec_width == 4 && tq.estimate_ms(1) > 0.0,
          "calibrate returns positive timing model for GGML_Q8_0");

    HostTierCpuLayerDesc d_bad{GGML_IQ1_S, GGML_IQ1_S, GGML_IQ1_S, {1024, 0, 1024, 0, 1024, 0}, 0.0f};
    check(!exec.calibrate(d_bad).valid(), "calibrate returns invalid timing for unsupported format");

    const double ddr = exec.measure_ddr_gbps();
    check(ddr >= 4.0 && ddr <= 2000.0, "measure_ddr_gbps returns positive bounded host memory bandwidth");

    // Verify fail-fast validation on negative expert_id and mismatched block pointer for duplicate expert_id.
    {
        std::vector<float> x(size_t(H), 0.1f);
        std::vector<uint16_t> y(size_t(2 * H), 0);
        std::vector<char> b0(q8_gu * 2 + q8_dn, 0), b1(q8_gu * 2 + q8_dn, 0);
        HostTierCpuAssignment bad_id{0, 0, -1, b0.data()};
        bool threw_neg = false;
        try { exec.run(d_q8, x.data(), 1, &bad_id, 1, y.data()); } catch (const std::invalid_argument &) { threw_neg = true; }
        check(threw_neg, "run rejects negative expert_id");

        HostTierCpuAssignment dup_diff[2] = {{0, 0, 3, b0.data()}, {0, 1, 3, b1.data()}};
        bool threw_dup = false;
        try { exec.run(d_q8, x.data(), 1, dup_diff, 2, y.data()); } catch (const std::invalid_argument &) { threw_dup = true; }
        check(threw_dup, "run rejects duplicate expert_id with mismatched block pointer");
    }

#if defined(__linux__)
    if (have_orig_mask) {
        cpu_set_t after{};
        CPU_ZERO(&after);
        check(pthread_getaffinity_np(pthread_self(), sizeof(after), &after) == 0 && CPU_EQUAL(&orig_mask, &after),
              "ScopedCorePin restores original multi-CPU affinity mask after calibrate, measure_ddr_gbps, and exception exits");
        {
            const HostTierCpuExec::ScopedCallerPin caller_pin(&exec);
            (void) caller_pin;
        }
        CPU_ZERO(&after);
        check(pthread_getaffinity_np(pthread_self(), sizeof(after), &after) == 0 && CPU_EQUAL(&orig_mask, &after),
              "ScopedCallerPin restores caller thread affinity mask identically");
        // Verify default_threads() respects restricted cpuset masks.
        int first_cpu = -1;
        for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &orig_mask)) { first_cpu = c; break; }
        if (first_cpu >= 0) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(first_cpu, &one);
            if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0) {
                const int dt = HostTierCpuExec::default_threads();
                (void) pthread_setaffinity_np(pthread_self(), sizeof(orig_mask), &orig_mask);
                check(dt == 1, "default_threads respects single-CPU affinity mask");
            }
        }
    }
#endif
}

void test_clamped_relu_sqr_down_col_major() {
    uint32_t s = 0x9E3779B9u;
    auto lcg = [&]() -> uint32_t { s = s * 1664525u + 1013904223u; return s; };

    // Negative supports_layer guards: down_col_major requires ClampedReluSqr + split MXFP4 down.
    {
        constexpr int H = 256, F = 256;
        HostTierCpuLayerDesc bad{};
        bad.up_type = GGML_MXFP4;
        bad.down_type = GGML_MXFP4;
        bad.piece[2] = size_t(F) * size_t(H / 2);
        bad.piece[3] = size_t(F) * size_t(H / 32);
        bad.piece[4] = size_t(H) * size_t(F / 2);
        bad.piece[5] = size_t(H) * size_t(F / 32);
        bad.down_col_major = true;
        bad.activation = HostTierMoeAct::SwiGLU;
        bad.gate_type = GGML_MXFP4;
        bad.piece[0] = bad.piece[2];
        bad.piece[1] = bad.piece[3];
        check(!HostTierCpuExec::supports_layer(bad, H, F), "down_col_major rejected for SwiGLU");
        bad.activation = HostTierMoeAct::ClampedReluSqr;
        bad.gate_type = 0;
        bad.piece[0] = bad.piece[1] = 0;
        bad.down_type = GGML_MXFP4;
        bad.piece[4] = size_t(H) * size_t(F / 32) * 17u;
        bad.piece[5] = 0;
        check(!HostTierCpuExec::supports_layer(bad, H, F), "down_col_major rejected for non-split GGML_MXFP4");
    }

    // Exercise both sequential Stage 2 (F = 256) and parallel Stage 2 (F = 512), N = 1..6 tokens, 3 experts.
    for (int F : {256, 512}) {
        constexpr int H = 512, N_TOK = 6, N_EXP = 3;
        HostTierCpuLayerDesc d_row{};
        d_row.gate_type = 0;
        d_row.up_type = GGML_MXFP4;
        d_row.down_type = GGML_MXFP4;
        d_row.piece[2] = size_t(F) * size_t(H / 2);
        d_row.piece[3] = size_t(F) * size_t(H / 32);
        d_row.piece[4] = size_t(H) * size_t(F / 2);
        d_row.piece[5] = size_t(H) * size_t(F / 32);
        d_row.activation = HostTierMoeAct::ClampedReluSqr;
        d_row.relu_clamp = 7.0f;
        d_row.down_col_major = false;

        HostTierCpuLayerDesc d_col = d_row;
        d_col.down_col_major = true;
        check(HostTierCpuExec::supports_layer(d_row, H, F), "supports ClampedReluSqr row-major MXFP4");
        check(HostTierCpuExec::supports_layer(d_col, H, F), "supports ClampedReluSqr down_col_major MXFP4");

        const size_t total_b = d_row.piece[2] + d_row.piece[3] + d_row.piece[4] + d_row.piece[5];
        std::vector<std::vector<char>> blk_row(N_EXP, std::vector<char>(total_b, 0));
        std::vector<std::vector<char>> blk_col(N_EXP, std::vector<char>(total_b, 0));
        for (int e = 0; e < N_EXP; ++e) {
            auto * uw = reinterpret_cast<uint8_t *>(blk_row[size_t(e)].data());
            auto * ua = uw + d_row.piece[2];
            for (size_t i = 0; i < d_row.piece[2]; ++i) uw[i] = uint8_t(lcg() & 255u);
            for (size_t i = 0; i < d_row.piece[3]; ++i) ua[i] = uint8_t(124 + (lcg() % 5));
            std::memcpy(blk_col[size_t(e)].data(), blk_row[size_t(e)].data(), d_row.piece[2] + d_row.piece[3]);

            const int nb_dn = F / 32;
            std::vector<uint8_t> raw_dn(size_t(H) * size_t(nb_dn) * 17u);
            for (int r = 0; r < H; ++r) {
                for (int b = 0; b < nb_dn; ++b) {
                    uint8_t * blk = raw_dn.data() + (size_t(r) * size_t(nb_dn) + size_t(b)) * 17u;
                    blk[0] = uint8_t(124 + (lcg() % 5));
                    for (int i = 0; i < 16; ++i) blk[1 + i] = uint8_t(lcg() & 255u);
                }
            }
            // Row-major split down.
            auto * dw_r = reinterpret_cast<uint8_t *>(blk_row[size_t(e)].data() + d_row.piece[2] + d_row.piece[3]);
            auto * da_r = dw_r + d_row.piece[4];
            for (int r = 0; r < H; ++r) {
                for (int b = 0; b < nb_dn; ++b) {
                    const uint8_t * blk = raw_dn.data() + (size_t(r) * size_t(nb_dn) + size_t(b)) * 17u;
                    da_r[size_t(r) * size_t(nb_dn) + size_t(b)] = blk[0];
                    std::memcpy(dw_r + (size_t(r) * size_t(nb_dn) + size_t(b)) * 16u, blk + 1, 16u);
                }
            }
            // Column-major split down.
            auto * dw_c = reinterpret_cast<uint8_t *>(blk_col[size_t(e)].data() + d_col.piece[2] + d_col.piece[3]);
            auto * da_c = dw_c + d_col.piece[4];
            cpu::mxfp4_raw_to_col(raw_dn.data(), H, F, dw_c, da_c);
        }

        std::vector<uint16_t> x_f16(size_t(N_TOK) * size_t(H));
        for (uint16_t & v : x_f16) v = f32_to_fp16(float(int(lcg() & 511u) - 256) * 0.008f);
        std::vector<float> x_f32(size_t(N_TOK) * size_t(H));
        HostTierCpuExec::f16_to_f32(x_f16.data(), x_f32.data(), x_f16.size());

        std::vector<HostTierCpuAssignment> asg_row, asg_col;
        int out_row = 0;
        for (int t = 0; t < N_TOK; ++t) {
            const int e0 = 0;                  // shared by all 6 tokens (exercises 4+2 chunking)
            const int e1 = 1 + (t & 1);        // 3 tokens each on experts 1 and 2
            asg_row.push_back({t, out_row, e0, blk_row[size_t(e0)].data()});
            asg_col.push_back({t, out_row, e0, blk_col[size_t(e0)].data()});
            ++out_row;
            asg_row.push_back({t, out_row, e1, blk_row[size_t(e1)].data()});
            asg_col.push_back({t, out_row, e1, blk_col[size_t(e1)].data()});
            ++out_row;
        }
        const int n_asg = out_row;

        HostTierCpuExec exec1(H, F, 1);
        HostTierCpuExec exec4(H, F, 4);
        std::vector<uint16_t> o_row(size_t(n_asg) * size_t(H), 0xA5A5u);
        std::vector<uint16_t> o_col1(size_t(n_asg) * size_t(H), 0x5A5Au);
        std::vector<uint16_t> o_col4(size_t(n_asg) * size_t(H), 0x3C3Cu);
        exec4.run(d_row, x_f32.data(), N_TOK, asg_row.data(), n_asg, o_row.data());
        exec1.run(d_col, x_f32.data(), N_TOK, asg_col.data(), n_asg, o_col1.data());
        exec4.run(d_col, x_f32.data(), N_TOK, asg_col.data(), n_asg, o_col4.data());
        check(o_col1 == o_col4, "down_col_major 1t == 4t bit-identical");

        // Compare down_col_major against row-major (only activation quantization precision differs: uint8 vs int8).
        double se = 0.0, sref = 0.0;
        for (size_t i = 0; i < o_row.size(); ++i) {
            const float a = bf2f(o_row[i]), b = bf2f(o_col4[i]);
            check(std::isfinite(a) && std::isfinite(b), "down_col_major outputs finite");
            const double d = double(a) - double(b);
            se += d * d;
            sref += double(a) * double(a);
        }
        check(sref > 0.0 && std::sqrt(se / sref) < 2e-2, "down_col_major matches row-major ClampedReluSqr");

        // Test start_async_f16 with dynamic max_threads caps (2, 1, 0) for bit-exactness and lockstep safety.
        for (int cap : {2, 1, 0, 3, 0}) {
            std::vector<uint16_t> o_async(size_t(n_asg) * size_t(H), 0xFFFFu);
            exec4.start_async_f16(d_col, x_f16.data(), N_TOK, asg_col, o_async.data(), cap);
            const double ms = exec4.wait_async();
            check(ms >= 0.0 && o_async == o_col4, "start_async_f16 with max_threads cap matches run() bit-exact");
        }
        // Verify calibrate() on down_col_major returns valid positive model.
        const auto tm = exec4.calibrate(d_col);
        check(tm.valid() && tm.vec_width == 4 && tm.estimate_ms(1) > 0.0,
              "calibrate valid and positive for ClampedReluSqr down_col_major");
    }
}

void test_x3_clamped_relu_sqr() {
    uint32_t s = 0x243F6A88u;
    auto lcg = [&]() -> uint32_t { s = s * 1664525u + 1013904223u; return s; };
    auto fill_x3 = [&](int rows, int cols, int kh) {
        const size_t tb = size_t(rows / 16) * size_t(cols / 16) * size_t(8 * kh) * 2u;
        const size_t bb = tb + (size_t(rows) + size_t(cols)) * 2u;
        std::vector<char> out(bb);
        auto * u16 = reinterpret_cast<uint16_t *>(out.data());
        for (size_t i = 0; i < tb / 2u; ++i) u16[i] = uint16_t(lcg() >> 16);
        for (size_t i = tb / 2u; i < bb / 2u; ++i)
            u16[i] = f32_to_fp16(0.20f + float(lcg() & 255u) * (0.60f / 255.0f));
        return out;
    };

    constexpr int H = 256, F = 512, N_TOK = 10;
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.008f;

    HostTierCpuExec exec1(H, F, 1);
    HostTierCpuExec exec4(H, F, 4);

    // Test both KH=6 (3.0 bpw K-sliced streaming fast path) and KH=8 (4.0 bpw non-K-slice fallback).
    for (int kh : {6, 8}) {
        const auto u0 = fill_x3(F, H, kh), d0 = fill_x3(H, F, kh);
        const auto u1 = fill_x3(F, H, kh), d1 = fill_x3(H, F, kh);
        std::vector<char> blk0, blk1;
        blk0.insert(blk0.end(), u0.begin(), u0.end());
        blk0.insert(blk0.end(), d0.begin(), d0.end());
        blk1.insert(blk1.end(), u1.begin(), u1.end());
        blk1.insert(blk1.end(), d1.begin(), d1.end());

        HostTierCpuLayerDesc desc{};
        desc.gate_type = 0;
        desc.up_type = GGML_X3;
        desc.down_type = GGML_X3;
        desc.piece[2] = u0.size();
        desc.piece[4] = d0.size();
        desc.activation = HostTierMoeAct::ClampedReluSqr;
        desc.relu_clamp = 16.0f;
        check(HostTierCpuExec::supports_layer(desc, H, F), "supports 2-mat ClampedReluSqr GGML_X3");

        auto rel_err_bf16 = [](const std::vector<uint16_t> & ref_v, const std::vector<uint16_t> & got_v) {
            double e2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < ref_v.size(); ++i) {
                const double a = bf2f(ref_v[i]), b = bf2f(got_v[i]);
                check(std::isfinite(a) && std::isfinite(b), "X3 BF16 output finite");
                e2 += (a - b) * (a - b);
                r2 += a * a;
            }
            check(r2 > 0.0, "X3 BF16 reference non-zero");
            return std::sqrt(e2 / r2);
        };

        for (int nt : {1, 4, 10}) {
            std::vector<HostTierCpuAssignment> asgs;
            int row = 0;
            for (int t = 0; t < nt; ++t) asgs.push_back({t, row++, 0, blk0.data()});
            asgs.push_back({0, row++, 1, blk1.data()});

            std::vector<uint16_t> o1(size_t(row) * size_t(H), 0xA5A5u);
            std::vector<uint16_t> o4(size_t(row) * size_t(H), 0x5A5Au);
            std::vector<uint16_t> o4b(size_t(row) * size_t(H), 0x3C3Cu);
            exec1.run(desc, x.data(), N_TOK, asgs.data(), row, o1.data());
            exec4.run(desc, x.data(), N_TOK, asgs.data(), row, o4.data());
            exec4.run(desc, x.data(), N_TOK, asgs.data(), row, o4b.data());
            check(o4 == o4b, "2-mat X3 ClampedReluSqr repeated 4t bit-identical");
            if (kh < 4 || kh > 6) {
                check(o1 == o4, "2-mat X3 ClampedReluSqr 1t == 4t bit-identical");
            } else {
                check(rel_err_bf16(o1, o4) < 1e-3,
                      "2-mat X3 ClampedReluSqr 4t matches 1t within FP32 K-slice tolerance");
            }

            // Scalar reference for expert 0, token 0.
            cpu::X3BodyView vu{}, vd{};
            check(cpu::x3_body_parse(u0.data(), u0.size(), F, H, vu), "parse u0");
            check(cpu::x3_body_parse(d0.data(), d0.size(), H, F, vd), "parse d0");
            const float * x0p = x.data();
            cpu::X3PackedInput xu;
            cpu::x3_pack_inputs(&x0p, 1, vu.suh, H, xu);
            std::vector<float> hid(F, 0.0f);
            for (int b = 0; b < F / 128; ++b) {
                float * yp = hid.data() + b * 128;
                cpu::x3_matmul_block_scalar(vu, xu, b, &yp);
            }
            for (float & v : hid) {
                if (v <= 0.0f) v = 0.0f;
                else { const float c = 16.0f * std::tanh(v / 16.0f); v = c * c; }
            }
            const float * hp = hid.data();
            cpu::X3PackedInput xd;
            cpu::x3_pack_inputs(&hp, 1, vd.suh, F, xd);
            std::vector<float> ref(H, 0.0f);
            for (int b = 0; b < H / 128; ++b) {
                float * yp = ref.data() + b * 128;
                cpu::x3_matmul_block_scalar(vd, xd, b, &yp);
            }
            double se = 0.0, sr = 0.0;
            for (int i = 0; i < H; ++i) {
                const double g = bf2f(o4[size_t(i)]);
                const double r = ref[size_t(i)];
                check(std::isfinite(g) && std::isfinite(r), "2-mat X3 outputs finite");
                se += (g - r) * (g - r);
                sr += r * r;
            }
            check(sr > 0.0 && std::sqrt(se / sr) < 8e-3, "2-mat X3 ClampedReluSqr matches scalar reference");
        }

        if (kh == 6) {
            // Exercise both fused per-expert waves (ne >= 4 * threads, mixed nt including nt > 6)
            // and hybrid fused-wave + N-band parallel tail (F = 1024, f_blks = 8, ne = 5 & ne = 7 on 4 threads).
            std::vector<HostTierCpuAssignment> big_asgs;
            const int nts[16] = {7, 2, 1, 1, 6, 3, 1, 1, 4, 2, 1, 1, 1, 1, 1, 1};
            int brow = 0;
            for (int e = 0; e < 16; ++e) {
                const char * bptr = (e & 1) ? blk1.data() : blk0.data();
                for (int t = 0; t < nts[e]; ++t) big_asgs.push_back({t, brow++, e, bptr});
            }
            std::vector<uint16_t> bo1(size_t(brow) * size_t(H), 0xA5A5u);
            std::vector<uint16_t> bo4(size_t(brow) * size_t(H), 0x5A5Au);
            exec1.run(desc, x.data(), N_TOK, big_asgs.data(), brow, bo1.data());
            exec4.run(desc, x.data(), N_TOK, big_asgs.data(), brow, bo4.data());
            check(bo1 == bo4, "2-mat X3 fused per-expert (ne>=4*threads, nt>6) 1t == 4t bit-identical");

            // Exact (F=2048, f_blks=16) and uneven (F=1792, f_blks=14) N-band fused Stage 1+2 + fused-wave tail:
            // verifies parity vs 1t, repeated-run bit-determinism, and zero Stage 2 K-slice fallback (s2_act_ms == 0)
            // across odd, even, hetero, and nt > 6 batches on 4 threads (mirrors F=7168, f_blks=56 on 16 cores).
            for (int F_nb : {2048, 1792}) {
                auto make_2mat = [&]() {
                    auto u = fill_x3(F_nb, H, 6), d = fill_x3(H, F_nb, 6);
                    std::vector<char> b;
                    b.insert(b.end(), u.begin(), u.end());
                    b.insert(b.end(), d.begin(), d.end());
                    return std::pair{std::move(b), std::pair{u.size(), d.size()}};
                };
                const auto [bnb0, sz0] = make_2mat();
                const auto [bnb1, sz1] = make_2mat();
                (void) sz1;
                HostTierCpuLayerDesc d_nb = desc;
                d_nb.piece[2] = sz0.first;
                d_nb.piece[4] = sz0.second;
                HostTierCpuExec exec1_nb(H, F_nb, 1);
                HostTierCpuExec exec4_nb(H, F_nb, 4);
                HostTierCpuExec::StageProf prof_nb{};
                exec4_nb.set_stage_prof(&prof_nb);
                for (int ne_case : {1, 2, 3, 5, 6, 7}) {
                    std::vector<HostTierCpuAssignment> nasgs;
                    int nrow = 0;
                    for (int e = 0; e < ne_case; ++e) {
                        const int nt_e = (e == 0 && ne_case == 7) ? 7
                                         : (e == 0 && (ne_case == 2 || ne_case == 5)) ? 4 : 1;
                        const char * bp = (e & 1) ? bnb1.data() : bnb0.data();
                        for (int t = 0; t < nt_e; ++t) nasgs.push_back({(e + t) % N_TOK, nrow++, e, bp});
                    }
                    std::vector<uint16_t> no1(size_t(nrow) * size_t(H), 0xA5A5u);
                    std::vector<uint16_t> no4(size_t(nrow) * size_t(H), 0x5A5Au);
                    std::vector<uint16_t> no4b(size_t(nrow) * size_t(H), 0x3C3Cu);
                    exec1_nb.run(d_nb, x.data(), N_TOK, nasgs.data(), nrow, no1.data());
                    exec4_nb.run(d_nb, x.data(), N_TOK, nasgs.data(), nrow, no4.data());
                    exec4_nb.run(d_nb, x.data(), N_TOK, nasgs.data(), nrow, no4b.data());
                    check(no4 == no4b, "2-mat X3 N-band repeated 4t bit-identical");
                    check(rel_err_bf16(no1, no4) < 1e-3,
                          "2-mat X3 N-band (F=" + std::to_string(F_nb) + ") matches 1t");
                }
                exec4_nb.set_stage_prof(nullptr);
                check(prof_nb.s1_up_ms > 0.0 && prof_nb.s2_act_ms == 0.0,
                      "2-mat X3 N-band (F=" + std::to_string(F_nb) + ") avoids Stage 2 K-slice fallback");

                if (F_nb == 2048) {
                    // Capped async -> synchronous transition: active_threads_cap_ must reset before wait_async() returns.
                    std::vector<uint16_t> x16(x.size());
                    for (size_t i = 0; i < x.size(); ++i) x16[i] = f32_to_fp16(x[i]);
                    std::vector<HostTierCpuAssignment> asg2 = {{0, 0, 0, bnb0.data()}, {1, 1, 1, bnb1.data()}};
                    std::vector<uint16_t> aout(size_t(2 * H), 0xA5A5u), sout(size_t(2 * H), 0x5A5Au),
                        ref_s(size_t(2 * H), 0x3C3Cu);
                    exec1_nb.run(d_nb, x.data(), N_TOK, asg2.data(), 2, ref_s.data());
                    for (int iter = 0; iter < 8; ++iter) {
                        exec4_nb.start_async_f16(d_nb, x16.data(), N_TOK, asg2, aout.data(), /*max_threads=*/2);
                        exec4_nb.wait_async();
                        exec4_nb.run(d_nb, x.data(), N_TOK, asg2.data(), 2, sout.data());
                        check(rel_err_bf16(ref_s, sout) < 1e-3,
                              "capped async -> sync transition matches 1t cleanly");
                    }
                }
            }

            // 3-matrix SwiGLU uneven N-band parity (H=512, F=2304 -> f_blks=18 on 4t -> nc=4),
            // K-slice fallback boundary (H=512, F=1408 -> f_blks=11), and tall H>=F (H=1536, F=1536 ->
            // f_blks=12 where nband_chunks==4, gated to full-width K-slice Stage 1+2).
            for (const auto [H_sw, F_sw] : {std::pair{H, 2304}, std::pair{H, 1408}, std::pair{1536, 1536}}) {
                auto make_3mat = [&]() {
                    auto g = fill_x3(F_sw, H_sw, 6), u = fill_x3(F_sw, H_sw, 6), d = fill_x3(H_sw, F_sw, 6);
                    std::vector<char> b;
                    b.insert(b.end(), g.begin(), g.end());
                    b.insert(b.end(), u.begin(), u.end());
                    b.insert(b.end(), d.begin(), d.end());
                    return std::pair{std::move(b), std::pair{g.size(), d.size()}};
                };
                const auto [bs0, ssz0] = make_3mat();
                const auto [bs1, ssz1] = make_3mat();
                (void) ssz1;
                std::vector<float> x_sw(size_t(N_TOK) * size_t(H_sw));
                for (float & v : x_sw) v = float(int(lcg() >> 23) - 256) * 0.006f;
                HostTierCpuLayerDesc d_sw{};
                d_sw.gate_type = GGML_X3;
                d_sw.up_type = GGML_X3;
                d_sw.down_type = GGML_X3;
                d_sw.piece[0] = ssz0.first;
                d_sw.piece[2] = ssz0.first;
                d_sw.piece[4] = ssz0.second;
                d_sw.activation = HostTierMoeAct::SwiGLU;
                HostTierCpuExec s1(H_sw, F_sw, 1), s4(H_sw, F_sw, 4);
                HostTierCpuExec::StageProf prof_sw{};
                s4.set_stage_prof(&prof_sw);
                for (int ne_case : {1, 2, 3}) {
                    std::vector<HostTierCpuAssignment> sasgs;
                    int srow = 0;
                    for (int e = 0; e < ne_case; ++e) {
                        const int nt_e = (e == 0 && ne_case == 2) ? 4 : 1;
                        const char * bp = (e & 1) ? bs1.data() : bs0.data();
                        for (int t = 0; t < nt_e; ++t) sasgs.push_back({(e + t) % N_TOK, srow++, e, bp});
                    }
                    std::vector<uint16_t> so1(size_t(srow) * size_t(H_sw), 0xA5A5u);
                    std::vector<uint16_t> so4(size_t(srow) * size_t(H_sw), 0x5A5Au);
                    std::vector<uint16_t> so4b(size_t(srow) * size_t(H_sw), 0x3C3Cu);
                    s1.run(d_sw, x_sw.data(), N_TOK, sasgs.data(), srow, so1.data());
                    s4.run(d_sw, x_sw.data(), N_TOK, sasgs.data(), srow, so4.data());
                    s4.run(d_sw, x_sw.data(), N_TOK, sasgs.data(), srow, so4b.data());
                    check(so4 == so4b, "3-mat X3 SwiGLU repeated 4t bit-identical");
                    check(rel_err_bf16(so1, so4) < 1e-3,
                          "3-mat X3 SwiGLU (" + std::to_string(H_sw) + "x" + std::to_string(F_sw) + ") matches 1t");
                }
                s4.set_stage_prof(nullptr);
                if (H_sw < F_sw && F_sw == 2304) {
                    check(prof_sw.s2_act_ms == 0.0,
                          "3-mat X3 SwiGLU F=2304 uneven N-band avoids Stage 2 fallback");
                } else {
                    check(prof_sw.s2_act_ms > 0.0,
                          "3-mat X3 SwiGLU (" + std::to_string(H_sw) + "x" + std::to_string(F_sw) +
                          ") takes K-slice Stage 1+2");
                }
            }
        }

        // Edge relu_clamp checks: tiny clamp suppresses magnitude; huge clamp preserves non-zero finite output.
        for (float rc : {1e-6f, 1e8f}) {
            HostTierCpuLayerDesc d_rc = desc;
            d_rc.relu_clamp = rc;
            HostTierCpuAssignment a0{0, 0, 0, blk0.data()};
            std::vector<uint16_t> out(H, 0);
            exec4.run(d_rc, x.data(), 1, &a0, 1, out.data());
            float max_v = 0.0f;
            for (int i = 0; i < H; ++i) {
                const float v = bf2f(out[size_t(i)]);
                check(std::isfinite(v), "2-mat X3 edge rclamp finite");
                max_v = std::max(max_v, std::fabs(v));
            }
            if (rc < 1e-4f) check(max_v < 1e-6f, "2-mat X3 tiny rclamp clamps output");
            else check(max_v > 1e-4f, "2-mat X3 large rclamp avoids underflow");
        }

        if (kh == 6) {
            const auto tc = exec4.calibrate(desc);
            check(tc.valid() && tc.vec_width == 6 && tc.estimate_ms(1) > 0.0 &&
                      tc.estimate_ms(6) >= tc.estimate_ms(1) && tc.estimate_ms(7) > tc.estimate_ms(6),
                  "calibrate valid & monotonic for 2-mat X3 KH=6 ClampedReluSqr");
        }
    }
}

// Experts of different trellis widths in padded slots, up and down differing too: a batch that mixes K-slice widths
// (2.0, 2.5 bpw) with the others gives every assignment the output of its expert alone, from slots or uniform bodies.
void test_x3_padded_mixed_widths() {
    constexpr int H = 256, F = 512, E = 8, N_TOK = 6;
    const int ku[E] = {2, 3, 4, 5, 4, 5, 2, 5}, kd[E] = {3, 2, 4, 5, 5, 3, 4, 4};
    auto proj = [&](int rows, int cols, int kh, std::vector<char> & body, std::vector<char> & slot) {
        const size_t tb = x3_trellis_bytes(rows, cols, uint32_t(8 * kh));
        body.resize(tb + (size_t(rows) + size_t(cols)) * 2u);
        auto * p16 = reinterpret_cast<uint16_t *>(body.data());
        for (size_t i = 0; i < tb / 2u; ++i) p16[i] = uint16_t(lcg() >> 16);
        for (size_t i = tb / 2u; i < body.size() / 2u; ++i) p16[i] = f32_to_fp16(0.25f + float(lcg() & 255u) * (0.5f / 255.0f));
        slot.assign(x3_padded_slot_bytes(rows, cols, 40), char(0x3c));
        const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), uint32_t(8 * kh), X3_CODEC_MUL1);
        std::memcpy(slot.data(), &rec, sizeof rec);
        std::memcpy(slot.data() + x3_slot_trellis_offset(rows, cols), body.data(), tb);
        std::memcpy(slot.data() + x3_slot_suh_offset(), body.data() + tb, body.size() - tb);
    };
    auto desc_of = [&](size_t up, size_t dn) {
        HostTierCpuLayerDesc d{};
        d.up_type = d.down_type = GGML_X3;
        d.piece[2] = up;
        d.piece[4] = dn;
        d.activation = HostTierMoeAct::ClampedReluSqr;
        d.relu_clamp = 16.0f;
        return d;
    };
    std::vector<std::vector<char>> uni(E), pad(E);
    std::vector<HostTierCpuLayerDesc> du(E);
    for (int e = 0; e < E; ++e) {
        std::vector<char> ub, us, db, ds;
        proj(F, H, ku[e], ub, us);
        proj(H, F, kd[e], db, ds);
        du[size_t(e)] = desc_of(ub.size(), db.size());
        uni[size_t(e)] = ub; uni[size_t(e)].insert(uni[size_t(e)].end(), db.begin(), db.end());
        pad[size_t(e)] = us; pad[size_t(e)].insert(pad[size_t(e)].end(), ds.begin(), ds.end());
    }
    const auto dp = desc_of(x3_padded_slot_bytes(F, H, 40), x3_padded_slot_bytes(H, F, 40));
    check(HostTierCpuExec::supports_layer(dp, H, F), "supports padded mixed-width X3 slots");
    std::vector<float> x(size_t(N_TOK) * H);
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.008f;

    std::vector<HostTierCpuAssignment> asgs;
    for (int t = 0; t < N_TOK; ++t)
        for (int k = 0; k < 3; ++k) {
            const int e = (t * 3 + k * 5) % E;
            asgs.push_back({t, int(asgs.size()), e, pad[size_t(e)].data()});
        }
    const size_t row_b = size_t(H);
    for (int threads : {1, 4}) {
        HostTierCpuExec ex(H, F, threads);
        std::vector<uint16_t> got(asgs.size() * row_b, 0xA5A5u), again(asgs.size() * row_b, 0x5A5Au);
        ex.run(dp, x.data(), N_TOK, asgs.data(), int(asgs.size()), got.data());
        ex.run(dp, x.data(), N_TOK, asgs.data(), int(asgs.size()), again.data());
        check(got == again, "mixed-width batch is deterministic");
        for (const auto & a : asgs) {
            HostTierCpuAssignment one = a;
            one.out_row = 0;
            std::vector<uint16_t> from_slot(row_b), from_body(row_b);
            ex.run(dp, x.data(), N_TOK, &one, 1, from_slot.data());
            one.block = uni[size_t(a.expert_id)].data();
            ex.run(du[size_t(a.expert_id)], x.data(), N_TOK, &one, 1, from_body.data());
            check(from_slot == from_body, "padded slot == uniform body, bit for bit");
            double e2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < row_b; ++i) {
                const double r = bf2f(from_body[i]), g = bf2f(got[size_t(a.out_row) * row_b + i]);
                e2 += (g - r) * (g - r);
                r2 += r * r;
            }
            check(r2 > 0.0 && std::sqrt(e2 / r2) < 1e-3, "mixed-width batch == the expert alone within K-slice tolerance");
        }
    }
    HostTierCpuExec ex(H, F, 2);
    check(ex.calibrate(dp).valid(), "calibration covers padded slots");
    std::vector<uint8_t> all_u, all_d;  // 60 experts, 1.0 bpw as common as 2.5 bpw, pairs one step apart at most
    double mean = 0.0;
    for (int i = 0; i < 60; ++i) {
        all_u.push_back(uint8_t(2 + (i * 7) % 4));
        all_d.push_back(uint8_t(std::min(5, all_u.back() + i % 2)));
        mean += (all_u.back() + all_d.back()) / 60.0;
    }
    auto mixed = dp;
    mixed.widths = HostTierCpuWidths::of(all_u, all_d);
    double got_mean = 0.0;
    for (const auto & w : mixed.widths.up_down) {
        check(w[0] >= 2 && w[0] <= 5 && w[1] >= w[0] && w[1] <= w[0] + 1, "a representative is a width pair of the layer");
        got_mean += (w[0] + w[1]) / double(HostTierCpuWidths::kCount);
    }
    check(mixed.widths.any() && !HostTierCpuWidths::of({}, {}).any() && !dp.widths.any(), "widths are set for padded layers only");
    check(std::fabs(got_mean - mean) < 0.35, "the representatives keep the layer's mean width");
    check(ex.calibrate(mixed).valid(), "calibration over the layer's widths");
    std::vector<char> empty(pad[0].size(), 0);
    HostTierCpuAssignment bad{0, 0, 0, empty.data()};
    std::vector<uint16_t> out(row_b);
    bool threw = false;
    try { ex.run(dp, x.data(), N_TOK, &bad, 1, out.data()); } catch (const std::exception &) { threw = true; }
    check(threw, "a slot that was never filled is refused");
}

void test_iq2xxs_clamped_relu_sqr_fused_q8() {
    // Exercises fused Stage 1+2 (fuse_relu_s1 + fuse_q8_s1) on 2-matrix IQ2_XXS ClampedReluSqr
    // (F = 768 = 3 * 256, H = 256): verifies 1t == 4t bit-identity, multi-token batching,
    // edge relu_clamp values, and parity against scalar iq_bank_matmul + ClampedReluSqr.
    constexpr int H = 256, F = 768, N_TOK = 7;
    const size_t uw = size_t(cpu::iq_bank_row_bytes(GGML_IQ2_XXS, H)) * size_t(F);
    const size_t ua = size_t(cpu::iq_bank_aux_row_bytes(GGML_IQ2_XXS, H)) * size_t(F);
    const size_t dw = size_t(cpu::iq_bank_row_bytes(GGML_IQ2_XXS, F)) * size_t(H);
    const size_t da = size_t(cpu::iq_bank_aux_row_bytes(GGML_IQ2_XXS, F)) * size_t(H);
    HostTierCpuLayerDesc desc{};
    desc.up_type = GGML_IQ2_XXS;
    desc.down_type = GGML_IQ2_XXS;
    desc.piece[2] = uw; desc.piece[3] = ua;
    desc.piece[4] = dw; desc.piece[5] = da;
    desc.activation = HostTierMoeAct::ClampedReluSqr;
    desc.relu_clamp = 16.0f;
    check(HostTierCpuExec::supports_layer(desc, H, F), "supports 2-mat IQ2_XXS ClampedReluSqr");

    auto make_blk = [&]() {
        std::vector<char> blk(uw + ua + dw + da, 0);
        auto fill_iq2 = [&](uint8_t * w, size_t wb, uint8_t * a, size_t ab) {
            for (size_t i = 0; i < wb; ++i) w[i] = uint8_t(lcg() >> 24);
            const uint16_t d = f32_to_fp16(0.03f);
            for (size_t off = 0; off + 4u <= ab; off += 4u) std::memcpy(a + off, &d, 2);
        };
        auto * p = reinterpret_cast<uint8_t *>(blk.data());
        fill_iq2(p, uw, p + uw, ua);
        fill_iq2(p + uw + ua, dw, p + uw + ua + dw, da);
        return blk;
    };
    const auto blk0 = make_blk(), blk1 = make_blk();
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.01f;

    HostTierCpuExec exec1(H, F, 1), exec4(H, F, 4);

    for (int ne_case : {1, 3, 5, 6}) {
        std::vector<HostTierCpuAssignment> asgs;
        int row = 0;
        for (int e = 0; e < ne_case; ++e) {
            const int nt = (e == 0) ? N_TOK : ((e & 1) ? 3 : 1);
            const char * bp = (e & 1) ? blk1.data() : blk0.data();
            for (int t = 0; t < nt; ++t) asgs.push_back({t, row++, e, bp});
        }
        std::vector<uint16_t> o1(size_t(row) * size_t(H), 0xA5A5u);
        std::vector<uint16_t> o4(size_t(row) * size_t(H), 0x5A5Au);
        exec1.run(desc, x.data(), N_TOK, asgs.data(), row, o1.data());
        exec4.run(desc, x.data(), N_TOK, asgs.data(), row, o4.data());
        check(o1 == o4, "2-mat IQ2_XXS fused Stage 1+2 1t == 4t bit-identical");

        if (ne_case == 1) {
            // Check row 0 against FP32 iq_bank_matmul + scalar ClampedReluSqr oracle.
            const auto * up_w = reinterpret_cast<const uint8_t *>(blk0.data());
            const auto * up_a = up_w + uw;
            const auto * dn_w = up_a + ua;
            const auto * dn_a = dn_w + dw;
            std::vector<float> hid(F, 0.0f), ref(H, 0.0f);
            const float * xp0 = x.data();
            float * hp0 = hid.data();
            cpu::iq_bank_matmul(GGML_IQ2_XXS, up_w, up_a, H, &xp0, 1, 0, F, &hp0);
            for (float & v : hid) {
                if (v <= 0.0f) v = 0.0f;
                else { const float c = 16.0f * std::tanh(v / 16.0f); v = c * c; }
            }
            const float * hcp = hid.data();
            float * rp0 = ref.data();
            cpu::iq_bank_matmul(GGML_IQ2_XXS, dn_w, dn_a, F, &hcp, 1, 0, H, &rp0);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int i = 0; i < H; ++i) {
                const double g = bf2f(o4[size_t(i)]), r = ref[size_t(i)];
                check(std::isfinite(g) && std::isfinite(r), "2-mat IQ2_XXS fused output finite");
                dot += g * r; na += g * g; nb += r * r;
            }
            check(na > 0.0 && nb > 0.0 && (dot / (std::sqrt(na) * std::sqrt(nb))) > 0.995,
                  "2-mat IQ2_XXS fused Stage 1+2 matches FP32 oracle");
        }
    }
    // Edge relu_clamp checks
    for (float rc : {1e-6f, 1e8f}) {
        HostTierCpuLayerDesc d_rc = desc;
        d_rc.relu_clamp = rc;
        HostTierCpuAssignment a0{0, 0, 0, blk0.data()};
        std::vector<uint16_t> out(H, 0);
        exec4.run(d_rc, x.data(), 1, &a0, 1, out.data());
        float max_v = 0.0f;
        for (int i = 0; i < H; ++i) {
            const float v = bf2f(out[size_t(i)]);
            check(std::isfinite(v), "2-mat IQ2_XXS edge rclamp finite");
            max_v = std::max(max_v, std::fabs(v));
        }
        if (rc < 1e-4f) check(max_v < 1e-6f, "2-mat IQ2_XXS tiny rclamp clamps output");
        else check(max_v > 1e-4f, "2-mat IQ2_XXS large rclamp preserves signal");
    }

    // Also cover act_block == 32 fused Stage 1+2 (non-sparse MXFP4 down) with both (F & 63) == 0 (d_mxfp4=true)
    // and (F & 63) == 32 (d_mxfp4=false), ensuring 1t == 4t bit-identity and finite signal.
    for (int f_mx : {512, 544}) {
        const size_t muw = size_t(f_mx) * size_t(H / 2), mua = size_t(f_mx) * size_t(H / 32);
        const size_t mdw = size_t(H) * size_t(f_mx / 2), mda = size_t(H) * size_t(f_mx / 32);
        std::vector<char> mblk(muw + mua + mdw + mda, 0);
        auto fill_mx = [&](uint8_t * w, size_t wb, uint8_t * a, size_t ab) {
            for (size_t i = 0; i < wb; ++i) w[i] = uint8_t(lcg() >> 24);
            std::memset(a, 125, ab);
        };
        auto * mp = reinterpret_cast<uint8_t *>(mblk.data());
        fill_mx(mp, muw, mp + muw, mua);
        fill_mx(mp + muw + mua, mdw, mp + muw + mua + mdw, mda);
        HostTierCpuLayerDesc d_mx{};
        d_mx.up_type = GGML_MXFP4;
        d_mx.down_type = GGML_MXFP4;
        d_mx.piece[2] = muw; d_mx.piece[3] = mua;
        d_mx.piece[4] = mdw; d_mx.piece[5] = mda;
        d_mx.activation = HostTierMoeAct::ClampedReluSqr;
        d_mx.relu_clamp = 16.0f;
        d_mx.down_col_major = false;
        check(HostTierCpuExec::supports_layer(d_mx, H, f_mx), "supports non-sparse 2-mat MXFP4 ClampedReluSqr");
        HostTierCpuExec mx1(H, f_mx, 1), mx4(H, f_mx, 4);
        std::vector<HostTierCpuAssignment> masg{{0, 0, 0, mblk.data()}, {1, 1, 0, mblk.data()}, {2, 2, 0, mblk.data()}};
        std::vector<uint16_t> mo1(3u * size_t(H), 0xA5A5u), mo4(3u * size_t(H), 0x5A5Au);
        mx1.run(d_mx, x.data(), N_TOK, masg.data(), 3, mo1.data());
        mx4.run(d_mx, x.data(), N_TOK, masg.data(), 3, mo4.data());
        check(mo1 == mo4, "2-mat MXFP4 act_block=32 fused Stage 1+2 1t == 4t bit-identical");
        float max_mx = 0.0f;
        for (uint16_t v : mo4) {
            const float f = bf2f(v);
            check(std::isfinite(f), "2-mat MXFP4 act_block=32 fused output finite");
            max_mx = std::max(max_mx, std::fabs(f));
        }
        check(max_mx > 1e-4f, "2-mat MXFP4 act_block=32 fused output non-trivial");
    }

    // Cover Stage 2 empty-barrier skip branch (fuse_relu_s1 && !fuse_q8_s1 && !rd.uses_q8): IQ2_XXS up + NVFP4G down.
    {
        const size_t n_dw = size_t(cpu::iq_bank_row_bytes(GGML_NVFP4G, F)) * size_t(H);
        const size_t n_da = size_t(cpu::iq_bank_aux_row_bytes(GGML_NVFP4G, F)) * size_t(H);
        std::vector<char> nblk(uw + ua + n_dw + n_da, 0);
        std::memcpy(nblk.data(), blk0.data(), uw + ua);
        auto * dw_p = reinterpret_cast<uint8_t *>(nblk.data()) + uw + ua;
        auto * da_p = dw_p + n_dw;
        for (size_t i = 0; i < n_dw; ++i) dw_p[i] = uint8_t(lcg() >> 24);
        const int ng = F / 16;
        const float gs = 0.05f;
        for (int r = 0; r < H; ++r) {
            uint8_t * ra = da_p + size_t(r) * size_t(ng + 4);
            std::memset(ra, 0x38, size_t(ng));
            std::memcpy(ra + ng, &gs, 4);
        }
        HostTierCpuLayerDesc d_nv{};
        d_nv.up_type = GGML_IQ2_XXS;
        d_nv.down_type = GGML_NVFP4G;
        d_nv.piece[2] = uw; d_nv.piece[3] = ua;
        d_nv.piece[4] = n_dw; d_nv.piece[5] = n_da;
        d_nv.activation = HostTierMoeAct::ClampedReluSqr;
        d_nv.relu_clamp = 16.0f;
        check(HostTierCpuExec::supports_layer(d_nv, H, F), "supports IQ2_XXS up + NVFP4G down ClampedReluSqr");
        std::vector<HostTierCpuAssignment> nasg{{0, 0, 0, nblk.data()}, {1, 1, 0, nblk.data()}};
        std::vector<uint16_t> no1(2u * size_t(H), 0xA5A5u), no4(2u * size_t(H), 0x5A5Au);
        exec1.run(d_nv, x.data(), N_TOK, nasg.data(), 2, no1.data());
        exec4.run(d_nv, x.data(), N_TOK, nasg.data(), 2, no4.data());
        check(no1 == no4, "IQ2_XXS + NVFP4G Stage 2 skip branch 1t == 4t bit-identical");
        float max_nv = 0.0f;
        for (uint16_t v : no4) {
            const float f = bf2f(v);
            check(std::isfinite(f), "IQ2_XXS + NVFP4G output finite");
            max_nv = std::max(max_nv, std::fabs(f));
        }
        check(max_nv > 1e-4f, "IQ2_XXS + NVFP4G output non-trivial");
    }

    const HostTierCpuTiming tc_iq2 = exec4.calibrate(desc);
    check(tc_iq2.valid() && tc_iq2.estimate_ms(1) > 0.0 && tc_iq2.estimate_ms(4) >= tc_iq2.estimate_ms(1),
          "calibrate valid & monotonic for 2-mat IQ2_XXS ClampedReluSqr");
}

void test_x3_nband_chunks() {
    struct Case { int f_blks, b_ne, threads; bool hetero; int want; };
    const int imax = std::numeric_limits<int>::max();
    const Case cases[] = {
        // Degenerate / single-thread / overflow boundaries
        {0, 1, 8, false, 0}, {2, 1, 8, false, 0}, {56, 0, 8, false, 0}, {56, 1, 1, false, 0},
        {imax, 1, imax, false, 0}, {imax, 2, imax, true, 0}, {imax, 2, imax - 1, true, 0},
        // 8-core exact-divisor preservation (F=7168 -> f_blks=56)
        {56, 1, 8, false, 8}, {56, 1, 8, true, 8}, {56, 2, 8, false, 4}, {56, 2, 8, true, 8},
        {56, 3, 8, false, 8}, {56, 4, 8, false, 2}, {56, 4, 8, true, 4}, {56, 8, 8, true, 2},
        {56, 12, 8, true, 2}, {56, 16, 8, true, 1},
        // 16-core uneven + hetero upgrade (f_blks=56)
        {56, 1, 16, false, 16}, {56, 2, 16, false, 8}, {56, 2, 16, true, 16},
        {56, 3, 16, false, 16}, {56, 4, 16, false, 4}, {56, 4, 16, true, 8},
        // 12-core uneven & 14-thread capped prefill (f_blks=56)
        {56, 1, 12, false, 12}, {56, 2, 12, false, 6}, {56, 2, 12, true, 12},
        {56, 3, 12, false, 4}, {56, 3, 12, true, 8}, {56, 4, 12, false, 3},
        {56, 1, 14, false, 14}, {56, 2, 14, false, 7}, {56, 2, 14, true, 14},
        // 3-matrix SwiGLU geometry (F=2304 -> f_blks=18)
        {18, 1, 8, false, 0}, {18, 2, 8, false, 4}, {18, 4, 8, false, 2}, {18, 4, 8, true, 4},
        {18, 1, 16, false, 0}, {18, 4, 16, false, 4},
        // K-slice fallback (floor < 3) & hetero doubling (floor < 6) boundaries
        {56, 1, 24, false, 0}, {56, 2, 24, true, 12}, {56, 1, 32, false, 0}, {56, 2, 32, false, 16},
        {11, 1, 4, false, 0}, {11, 2, 4, true, 2},
        {12, 1, 4, false, 4}, {12, 2, 4, true, 4},
        {14, 2, 4, false, 2}, {14, 2, 4, true, 4},
        {19, 2, 6, false, 3}, {19, 2, 6, true, 6},
    };
    for (const auto & c : cases) {
        const int got = host_tier_x3_nband_chunks(c.f_blks, c.b_ne, c.threads, c.hetero);
        check(got == c.want,
              "x3_nband_chunks(" + std::to_string(c.f_blks) + "," + std::to_string(c.b_ne) + "," +
              std::to_string(c.threads) + "," + std::to_string(int(c.hetero)) + ")=" +
              std::to_string(got) + " != " + std::to_string(c.want));
    }
}

void test_x3_kslice_and_sched_helpers() {
    // 1. host_tier_x3_lpt_fused_ok: exact integer threshold (including exact equality boundary on 6t).
    const int nts_eq[7] = {34, 34, 33, 30, 30, 19, 15};
    const int nts_over[7] = {34, 34, 33, 30, 30, 20, 15};
    const int nts_bal[12] = {8, 7, 6, 5, 4, 4, 3, 3, 3, 2, 2, 1};
    const int nts_imb[5] = {12, 1, 1, 1, 1};
    check(host_tier_x3_lpt_fused_ok(nullptr, 1, 1), "lpt 1t always fused");
    check(host_tier_x3_lpt_fused_ok(nullptr, 16, 4), "lpt ne>=4*th always fused");
    check(!host_tier_x3_lpt_fused_ok(nts_imb, 3, 4), "lpt ne<th never all-fused");
    check(host_tier_x3_lpt_fused_ok(nts_eq, 7, 6), "lpt exact 1.12 boundary is fused");
    check(!host_tier_x3_lpt_fused_ok(nts_over, 7, 6), "lpt just above 1.12 boundary refuses fused");
    check(host_tier_x3_lpt_fused_ok(nts_bal, 12, 4), "lpt balanced hetero ne=12 on 4t is fused");
    check(!host_tier_x3_lpt_fused_ok(nts_imb, 5, 4), "lpt imbalanced ne=5 on 4t refuses fused");

    // 3. host_tier_plan_async_waves: exact wave boundaries for uncapped X3, capped 512, and >kMaxTokens.
    auto make_dummy = [](int ne, int nt) {
        std::vector<HostTierCpuAssignment> v;
        for (int e = 0; e < ne; ++e)
            for (int t = 0; t < nt; ++t) v.push_back({t, int(v.size()), e, nullptr});
        return v;
    };
    const auto a720 = make_dummy(24, 30);
    const auto w_x3 = host_tier_plan_async_waves(a720.data(), a720.size(), /*wave_cap=*/0);
    check(w_x3.size() == 1u && w_x3[0].first == 0u && w_x3[0].second == 720u, "async waves uncapped X3 = [720]");
    const auto a600 = make_dummy(20, 30);
    const auto w_q8 = host_tier_plan_async_waves(a600.data(), a600.size(), HostTierCpuExec::kMaxAssign);
    check(w_q8.size() == 2u && w_q8[0] == std::pair<size_t, size_t>{0u, 510u} &&
              w_q8[1] == std::pair<size_t, size_t>{510u, 600u},
          "async waves capped 512 = [510, 90]");
    const auto a_ov = make_dummy(3, 75);
    const auto w_ov = host_tier_plan_async_waves(a_ov.data(), a_ov.size(), /*wave_cap=*/0);
    check(w_ov.size() == 4u && w_ov[0] == std::pair<size_t, size_t>{0u, 64u} &&
              w_ov[1] == std::pair<size_t, size_t>{64u, 139u} &&
              w_ov[2] == std::pair<size_t, size_t>{139u, 214u} &&
              w_ov[3] == std::pair<size_t, size_t>{214u, 225u},
          "async waves splits >kMaxTokens per expert cleanly");
}

void test_x3_lpt_fused_and_async_single_wave() {
    // End-to-end execution parity for LPT fused ne=12, imbalanced ne=5, single-wave 720-asg uniform X3 async,
    // 600-asg non-X3 (Q8_0) + padded mixed-width X3 async split at kMaxAssign=512, sync >512 rejection, and
    // duplicate out_row rejection across the 512 boundary.
    constexpr int H = 512, F = 256, N_TOK = 40;
    const auto blk0 = make_x3_expert(H, F, 6);
    const auto blk1 = make_x3_expert(H, F, 6);
    const size_t gu_b = size_t(F / 16) * size_t(H / 16) * 48u * 2u + (size_t(F) + size_t(H)) * 2u;
    const size_t dn_b = size_t(H / 16) * size_t(F / 16) * 48u * 2u + (size_t(H) + size_t(F)) * 2u;
    HostTierCpuLayerDesc d_sw{GGML_X3, GGML_X3, GGML_X3, {gu_b, 0, gu_b, 0, dn_b, 0}, 7.0f};

    std::vector<uint16_t> x16(size_t(N_TOK) * size_t(H));
    for (uint16_t & h : x16) h = f32_to_fp16(float(int(lcg() >> 23) - 256) * 0.004f);
    std::vector<float> x_rt(x16.size());
    HostTierCpuExec::f16_to_f32(x16.data(), x_rt.data(), x16.size());
    // Ensure distinct token rows (not repeating every 512 elements).
    check(x_rt[0] != x_rt[size_t(H)] || x_rt[1] != x_rt[size_t(H) + 1u], "test_x3_lpt uses distinct token rows");

    auto make_asgs = [&](const std::vector<int> & nts, const char * b0, const char * b1) {
        std::vector<HostTierCpuAssignment> v;
        int row = 0;
        for (size_t e = 0; e < nts.size(); ++e)
            for (int t = 0; t < nts[e]; ++t)
                v.push_back({int(e + size_t(t)) % N_TOK, row++, int(e), (e & 1u) ? b1 : b0});
        return v;
    };
    HostTierCpuExec e1(H, F, 1), e4(H, F, 4);

    // 1. Balanced hetero ne=12 (fused_idx: bit-identical to 1t, s2==0 && s3==0) vs imbalanced ne=5 (par_idx).
    {
        const auto asgs = make_asgs({8, 7, 6, 5, 4, 4, 3, 3, 3, 2, 2, 1}, blk0.data(), blk1.data());
        std::vector<uint16_t> y1(asgs.size() * size_t(H), 0xA5A5u), y4(asgs.size() * size_t(H), 0x5A5Au);
        HostTierCpuExec::StageProf prof{};
        e4.set_stage_prof(&prof);
        e1.run(d_sw, x_rt.data(), N_TOK, asgs.data(), int(asgs.size()), y1.data());
        e4.run(d_sw, x_rt.data(), N_TOK, asgs.data(), int(asgs.size()), y4.data());
        e4.set_stage_prof(nullptr);
        check(y1 == y4 && prof.s2_act_ms == 0.0 && prof.s3_dn_ms == 0.0,
              "LPT balanced hetero ne=12 on 4t runs barrier-free fused_idx bit-identical to 1t");
    }
    {
        const auto asgs = make_asgs({12, 1, 1, 1, 1}, blk0.data(), blk1.data());
        std::vector<uint16_t> y1(asgs.size() * size_t(H), 0xA5A5u), y4(asgs.size() * size_t(H), 0x5A5Au);
        e1.run(d_sw, x_rt.data(), N_TOK, asgs.data(), int(asgs.size()), y1.data());
        e4.run(d_sw, x_rt.data(), N_TOK, asgs.data(), int(asgs.size()), y4.data());
        check(rel_err_bf16(y1.data(), y4.data(), y1.size()) < 1e-3, "LPT imbalanced ne=5 on 4t matches 1t");
    }

    // 2. Single-wave 720-asg uniform X3 async vs 1t sync (plus sync run() still rejects > kMaxAssign).
    auto verify_experts = [&](const HostTierCpuLayerDesc & d, const std::vector<HostTierCpuAssignment> & asgs,
                              const std::vector<uint16_t> & got, std::initializer_list<int> exps, int nt_e,
                              const char * msg, bool exact = true) {
        for (int e_chk : exps) {
            std::vector<HostTierCpuAssignment> one;
            for (int t = 0; t < nt_e; ++t) {
                HostTierCpuAssignment a = asgs[size_t(e_chk) * size_t(nt_e) + size_t(t)];
                a.out_row = t;
                one.push_back(a);
            }
            std::vector<uint16_t> y_ref(size_t(nt_e) * size_t(H), 0);
            e1.run(d, x_rt.data(), N_TOK, one.data(), nt_e, y_ref.data());
            const size_t base = size_t(e_chk) * size_t(nt_e) * size_t(H);
            if (exact) {
                check(std::memcmp(y_ref.data(), got.data() + base, y_ref.size() * sizeof(uint16_t)) == 0, msg);
            } else {
                check(rel_err_bf16(y_ref.data(), got.data() + base, y_ref.size()) < 1e-3, msg);
            }
        }
    };
    {
        const auto asgs = make_asgs(std::vector<int>(24, 30), blk0.data(), blk1.data());
        std::vector<uint16_t> ya(asgs.size() * size_t(H), 0xA5A5u), yb(asgs.size() * size_t(H), 0x3C3Cu);
        bool sync_threw = false;
        try { e4.run(d_sw, x_rt.data(), N_TOK, asgs.data(), int(asgs.size()), ya.data()); }
        catch (const std::invalid_argument &) { sync_threw = true; }
        check(sync_threw, "synchronous run() still rejects 720 > kMaxAssign X3 assignments");

        HostTierCpuExec::StageProf prof{};
        e4.set_stage_prof(&prof);
        e4.start_async_f16(d_sw, x16.data(), N_TOK, asgs, ya.data());
        (void)e4.wait_async();
        e4.set_stage_prof(nullptr);
        check(prof.s2_act_ms == 0.0 && prof.s3_dn_ms == 0.0, "X3 720-asg async runs barrier-free single wave");
        e4.start_async_f16(d_sw, x16.data(), N_TOK, asgs, yb.data());
        (void)e4.wait_async();
        check(ya == yb, "X3 720-asg async is bit-deterministic");
        verify_experts(d_sw, asgs, ya, {0, 17, 23}, 30, "X3 720-asg async matches 1t bit-identically");

        // Duplicate out_row across the old 512 boundary must be rejected before concurrent dispatch.
        auto dup = asgs;
        dup[512].out_row = dup[511].out_row;
        e4.start_async_f16(d_sw, x16.data(), N_TOK, dup, ya.data());
        bool dup_threw = false;
        try { (void)e4.wait_async(); } catch (const std::invalid_argument &) { dup_threw = true; }
        check(dup_threw && !e4.async_active(), "duplicate out_row across 512 boundary throws and resets state");
    }

    // 3. Non-X3 (Q8_0, distinct expert blocks) 600-asg async splits at 512 (non-vacuous: run_impl throws >512).
    {
        const size_t q_gu = size_t(cpu::kq_row_bytes(GGML_Q8_0, H)) * size_t(F);
        const size_t q_dn = size_t(cpu::kq_row_bytes(GGML_Q8_0, F)) * size_t(H);
        HostTierCpuLayerDesc d_q8{GGML_Q8_0, GGML_Q8_0, GGML_Q8_0, {q_gu, 0, q_gu, 0, q_dn, 0}, 0.0f};
        auto make_q8 = [&]() {
            std::vector<char> q(2u * q_gu + q_dn, 0);
            for (size_t off = 0; off + 34u <= q.size(); off += 34u) {
                const uint16_t sc = f32_to_fp16(0.04f);
                std::memcpy(q.data() + off, &sc, 2);
                for (int j = 0; j < 32; ++j) q[off + 2u + size_t(j)] = char(int(lcg() >> 27) - 16);
            }
            return q;
        };
        const auto qb0 = make_q8(), qb1 = make_q8();
        const auto qasgs = make_asgs(std::vector<int>(20, 30), qb0.data(), qb1.data());
        std::vector<uint16_t> qa(qasgs.size() * size_t(H), 0xA5A5u);
        e4.start_async_f16(d_q8, x16.data(), N_TOK, qasgs, qa.data());
        (void)e4.wait_async();
        verify_experts(d_q8, qasgs, qa, {0, 19}, 30, "Q8_0 600-asg async split at 512 matches 1t bit-identically");
    }

    // 4. Padded mixed-width X3 (KH=3 fallback + KH=6 kslice) 600-asg async also splits at 512 cleanly.
    {
        const size_t p_gu = x3_padded_slot_bytes(F, H, 48);
        const size_t p_dn = x3_padded_slot_bytes(H, F, 48);
        HostTierCpuLayerDesc d_pad{GGML_X3, GGML_X3, GGML_X3, {p_gu, 0, p_gu, 0, p_dn, 0}, 7.0f};
        auto pack_pad = [](int R, int C, int kh, size_t sb) {
            std::vector<char> s(sb, 0);
            const size_t tr_b = x3_trellis_bytes(R, C, uint32_t(8 * kh));
            const size_t sc_b = (size_t(R) + size_t(C)) * 2u;
            const X3Record rec = x3_record_make(uint32_t(R), uint32_t(C), uint32_t(8 * kh), X3_CODEC_MUL1);
            std::memcpy(s.data(), &rec, sizeof rec);
            const uint16_t h1 = 0x3800u, hn = 0xB800u;
            for (size_t i = 0; i < sc_b / 2u; ++i) {
                const uint16_t v = ((lcg() >> 31) ? h1 : hn);
                std::memcpy(s.data() + x3_slot_suh_offset() + i * 2u, &v, 2);
            }
            for (size_t i = 0; i < tr_b / 2u; ++i) {
                const uint16_t v = uint16_t(lcg() >> 16);
                std::memcpy(s.data() + x3_slot_trellis_offset(R, C) + i * 2u, &v, 2);
            }
            return s;
        };
        auto make_pad_exp = [&](int kh) {
            auto g = pack_pad(F, H, kh, p_gu), u = pack_pad(F, H, kh, p_gu), d = pack_pad(H, F, kh, p_dn);
            g.insert(g.end(), u.begin(), u.end());
            g.insert(g.end(), d.begin(), d.end());
            return g;
        };
        const auto pb3 = make_pad_exp(3), pb6 = make_pad_exp(6);
        const auto pasgs = make_asgs(std::vector<int>(20, 30), pb3.data(), pb6.data());
        std::vector<uint16_t> pa(pasgs.size() * size_t(H), 0xA5A5u), pb(pasgs.size() * size_t(H), 0x3C3Cu);
        e4.start_async_f16(d_pad, x16.data(), N_TOK, pasgs, pa.data());
        (void)e4.wait_async();
        e4.start_async_f16(d_pad, x16.data(), N_TOK, pasgs, pb.data());
        (void)e4.wait_async();
        check(pa == pb, "padded mixed-width X3 600-asg async is bit-deterministic");
        verify_experts(d_pad, pasgs, pa, {0, 19}, 30, "padded mixed-width X3 600-asg async matches 1t", /*exact=*/false);
    }
}

void test_clamped_relu_sqr_fused_multithread() {
    constexpr int H = 768, F = 512, N_TOK = 4, N_EXP = 5;
    auto make_desc = [](uint32_t up_t, uint32_t dn_t) {
        HostTierCpuLayerDesc d{};
        d.gate_type = 0;
        d.up_type = up_t;
        d.down_type = dn_t;
        if (up_t == GGML_MXFP4) {
            d.piece[2] = size_t(cpu::kq_row_bytes(cpu::kMxfp4Split, H)) * size_t(F);
            d.piece[3] = size_t(cpu::kq_aux_row_bytes(cpu::kMxfp4Split, H)) * size_t(F);
        } else {
            d.piece[2] = size_t(cpu::iq_bank_row_bytes(up_t, H)) * size_t(F);
            d.piece[3] = size_t(cpu::iq_bank_aux_row_bytes(up_t, H)) * size_t(F);
        }
        d.piece[4] = size_t(cpu::iq_bank_row_bytes(dn_t, F)) * size_t(H);
        d.piece[5] = size_t(cpu::iq_bank_aux_row_bytes(dn_t, F)) * size_t(H);
        d.activation = HostTierMoeAct::ClampedReluSqr;
        d.relu_clamp = 16.0f;
        return d;
    };

    HostTierCpuExec exec1(H, F, 1);
    HostTierCpuExec exec16(H, F, 16);
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (float & v : x) v = float(int(lcg() & 511u) - 256) * 0.004f;

    for (uint32_t up_t : {uint32_t(GGML_Q3_K), uint32_t(GGML_MXFP4)}) {
        const auto desc = make_desc(up_t, GGML_Q2_K);
        check(HostTierCpuExec::supports_layer(desc, H, F), "supports ClampedReluSqr 2-mat");
        const size_t blk_b = desc.piece[2] + desc.piece[3] + desc.piece[4] + desc.piece[5];
        std::vector<std::vector<char>> blks(N_EXP, std::vector<char>(blk_b, 0));
        const uint16_t h_sc = 0x1800u;
        for (int e = 0; e < N_EXP; ++e) {
            uint8_t * raw = reinterpret_cast<uint8_t *>(blks[size_t(e)].data());
            for (size_t i = 0; i < blk_b; ++i) raw[i] = uint8_t(lcg() >> 16);
            if (up_t == GGML_MXFP4) {
                std::memset(raw + desc.piece[2], 122, desc.piece[3]);
            } else {
                const size_t nb_u = size_t(F) * size_t(H) / 256u;
                const size_t ab_u = desc.piece[3] / nb_u;
                for (size_t b = 0; b < nb_u; ++b) std::memcpy(raw + desc.piece[2] + b * ab_u + 16u, &h_sc, 2);
            }
            const size_t dn_a_off = desc.piece[2] + desc.piece[3] + desc.piece[4];
            const size_t nb_d = size_t(H) * size_t(F) / 256u;
            const size_t ab_d = desc.piece[5] / nb_d;
            for (size_t b = 0; b < nb_d; ++b) {
                std::memcpy(raw + dn_a_off + b * ab_d + 16u, &h_sc, 2);
                std::memcpy(raw + dn_a_off + b * ab_d + 18u, &h_sc, 2);
            }
        }
        for (int ne = 1; ne <= N_EXP; ++ne) {
            std::vector<HostTierCpuAssignment> asgs;
            for (int e = 0; e < ne; ++e) {
                asgs.push_back({e % N_TOK, int(asgs.size()), e, blks[size_t(e)].data()});
                if (e == 0) asgs.push_back({(e + 1) % N_TOK, int(asgs.size()), e, blks[size_t(e)].data()});
            }
            std::vector<uint16_t> y1(asgs.size() * size_t(H), 0), y16(asgs.size() * size_t(H), 0xBEEFu);
            exec1.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), y1.data());
            exec16.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), y16.data());
            check(y1 == y16, "ClampedReluSqr fused Stage 1+2 + balanced Stage 3 16-thread matches 1-thread bit-for-bit");
        }
    }
}

void test_hetero_desc_ff_and_speed_keys() {
    // Heterogeneous desc.ff < F_max on X3 2-matrix ClampedReluSqr + HostTierSpeeds _f<ff> cache-key separation.
    constexpr int H = 256, F_max = 512, F_pruned = 256, kh = 4;
    auto x3_mat_bytes = [&](int rows, int cols) {
        return size_t(rows / 16) * size_t(cols / 16) * size_t(8 * kh) * 2u + (size_t(rows) + size_t(cols)) * 2u;
    };
    const size_t up_p = x3_mat_bytes(F_pruned, H), dn_p = x3_mat_bytes(H, F_pruned);
    const size_t up_f = x3_mat_bytes(F_max, H), dn_f = x3_mat_bytes(H, F_max);
    HostTierCpuLayerDesc dp{};
    dp.up_type = GGML_X3;
    dp.down_type = GGML_X3;
    dp.piece[2] = up_p;
    dp.piece[4] = dn_p;
    dp.activation = HostTierMoeAct::ClampedReluSqr;
    dp.relu_clamp = 16.0f;
    dp.ff = F_pruned;
    HostTierCpuLayerDesc df = dp;
    df.piece[2] = up_f;
    df.piece[4] = dn_f;
    df.ff = F_max;
    check(HostTierCpuExec::supports_layer(dp, H, F_max), "X3 supports pruned desc.ff < F_max");
    HostTierCpuLayerDesc dneg = dp;
    dneg.ff = -128;
    check(!HostTierCpuExec::supports_layer(dneg, H, F_max), "supports_layer rejects negative desc.ff");

    // Same executor instance runs pruned layer and matches dedicated F_pruned executor bit-for-bit.
    std::vector<char> blk(up_p + dn_p, 0);
    auto seed_x3 = [&](char * dst, size_t bytes, int rows, int cols) {
        cpu::X3BodyView v;
        check(cpu::x3_body_parse(dst, bytes, rows, cols, v), "seed_x3 parse");
        const size_t tb = x3_trellis_bytes(v.rows, v.cols, uint32_t(8 * v.kh));
        auto * t = reinterpret_cast<uint8_t *>(const_cast<uint16_t *>(v.trellis));
        for (size_t i = 0; i < tb; ++i) t[i] = uint8_t((i * 131u + 17u) & 0xffu);
        const uint16_t hp = 0x3800u, hn = 0xB800u;
        auto * sc = reinterpret_cast<uint8_t *>(const_cast<uint16_t *>(v.suh));
        for (size_t i = 0; i < size_t(rows + cols); ++i) std::memcpy(sc + i * 2u, (i & 1u) ? &hn : &hp, 2u);
    };
    seed_x3(blk.data(), up_p, F_pruned, H);
    seed_x3(blk.data() + up_p, dn_p, H, F_pruned);
    std::vector<float> x(size_t(H), 0.1f);
    HostTierCpuAssignment asg{0, 0, 0, blk.data()};
    HostTierCpuExec exec_big(H, F_max, 4), exec_ref(H, F_pruned, 1);
    std::vector<uint16_t> y_big(size_t(H), 0), y_ref(size_t(H), 0x5555u);
    exec_big.run(dp, x.data(), 1, &asg, 1, y_big.data());
    exec_ref.run(dp, x.data(), 1, &asg, 1, y_ref.data());
    check(y_big == y_ref, "X3 pruned desc.ff on F_max executor matches dedicated F_pruned executor");

    // HostTierSpeeds separates cache keys by _f<ff> (persists distinct entries for F=256 and F=512).
    const auto tmp = std::filesystem::temp_directory_path() / "tqllm_test_hetero_ff_speeds";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    SpeedStore store(tmp, "test-gpu", 4);
    const auto sp = host_tier_speeds(store, &exec_big, {dp, df}, {1, 1}, {up_p + dn_p, up_f + dn_f},
                                     "", [] { return 20.0; });
    check(sp.eligible == 2 && sp.cost[0].valid() && sp.cost[1].valid(),
          "host_tier_speeds calibrates both heterogeneous desc.ff layers");
    store.save();
    std::string contents;
    for (const auto & entry : std::filesystem::directory_iterator(tmp)) {
        std::ifstream f(entry.path());
        contents.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    std::filesystem::remove_all(tmp);
    check(contents.find("_f256 ") != std::string::npos && contents.find("_f512 ") != std::string::npos,
          "SpeedStore persists distinct _f256 and _f512 class keys");
}

void test_plan_disk_scratch_split() {
    constexpr size_t kSlot = size_t(8) << 20;  // 8 MiB expert
    const HostTierCpuTiming cal{0.35, 0.05, 4};

    // Mixed pinned (admitted to HostTier RAM) and unpinned (scratch_mem_) disk misses:
    // unpinned experts stay on CPU (and credit cpu_pre_ms), while pinned experts split deterministically.
    const std::vector<int> counts = {1, 2, 3, 1, 1, 2};
    const std::vector<uint8_t> pinned = {1, 0, 1, 1, 0, 1};
    const auto split = host_tier_plan_disk_scratch_split(
        counts, pinned, kSlot, 16, 13.4, &cal, 50.0, 64);
    check(split.size() == counts.size(), "disk scratch split vector sized to disk_u");
    check(split[1] == 0u && split[4] == 0u, "unpinned scratch misses never assigned to GPU scratch");
    int n_gpu = 0;
    for (uint8_t v : split) n_gpu += (v != 0u);
    check(n_gpu >= 1 && n_gpu <= 4, "mixed pinned disk batch assigns heaviest pinned experts to GPU scratch");
    check(split[2] == 1u, "heaviest pinned miss (nt=3) prioritized for GPU scratch");

    // Pre-decided joint split uses unpinned cpu_pre_ms overlap credit, unlike naive singleton arrival splitting
    // where a lone nt=1 pinned miss sees cpu_pre_ms=0 (PCIe 0.65ms > CPU 0.35ms -> stays on CPU).
    const auto solo = host_tier_plan_disk_scratch_split({1}, {1}, kSlot, 16, 13.4, &cal, 50.0, 64);
    check(solo == std::vector<uint8_t>({0u}), "isolated nt=1 pinned miss stays on CPU when PCIe > CPU");
    const auto joint = host_tier_plan_disk_scratch_split({1, 2, 2}, {1, 0, 0}, kSlot, 16, 13.4, &cal, 50.0, 64);
    check(joint == std::vector<uint8_t>({1u, 0u, 0u}),
          "joint split overlaps nt=1 pinned miss on GPU behind unpinned cpu_pre_ms");

    // Fallback path (no calibrated cpu_cost) scales unpinned cpu_pre_ms with nt cleanly.
    const auto fb = host_tier_plan_disk_scratch_split({1, 4, 4}, {1, 0, 0}, kSlot, 16, 13.4, nullptr, 50.0, 64);
    check(fb == std::vector<uint8_t>({1u, 0u, 0u}), "fallback disk split overlaps pinned miss behind heavy unpinned work");

    check(host_tier_plan_disk_scratch_split({}, {}, kSlot, 16, 13.4, &cal, 50.0, 64).empty(),
          "empty disk batch produces empty split");
    check(host_tier_plan_disk_scratch_split({2, 2}, {1, 1}, 0, 16, 13.4, &cal, 50.0, 64) == std::vector<uint8_t>({0u, 0u}),
          "zero slot_bytes routes all disk misses to CPU");
    check(host_tier_plan_disk_scratch_split({2, 2, 2}, {0, 0, 0}, kSlot, 16, 13.4, &cal, 50.0, 64) ==
              std::vector<uint8_t>({0u, 0u, 0u}),
          "all-unpinned disk misses stay on CPU");
}

void test_x3_plan_kslices_and_swiglu() {
    // 1) Degenerate inputs for host_tier_x3_plan_kslices.
    check(host_tier_x3_plan_kslices(40, 1, nullptr, 4, 16).tasks.empty(), "plan_kslices rejects nullptr");
    const int one = 1;
    check(host_tier_x3_plan_kslices(40, 1, &one, 0, 16).tasks.empty(), "plan_kslices rejects n_mats=0");
    check(host_tier_x3_plan_kslices(0, 1, &one, 1, 16).tasks.empty(), "plan_kslices rejects n_units=0");
    {
        const int nts[2] = {1, 2};
        const auto p_small = host_tier_x3_plan_kslices(3, 8, nts, 2, 16);
        check(p_small.mat_ns == std::vector<int>({1, 1}) && p_small.tasks.size() == 2 && p_small.total_acc_slots == 3u,
              "plan_kslices clamps to ns=1 when n_units < min_unit");
        const auto p_1t = host_tier_x3_plan_kslices(40, 1, nts, 2, 1);
        check(p_1t.mat_ns == std::vector<int>({1, 1}) && p_1t.tasks.size() == 2, "plan_kslices uses ns=1 on 1 thread");
    }

    // 2) Full coverage, non-overlap, LPT task ordering, and exact slot accounting across DS41 & NemoChonk shapes.
    auto verify_plan = [](int n_units, int min_u, const std::vector<int> & nts, int th) {
        const auto p = host_tier_x3_plan_kslices(n_units, min_u, nts.data(), int(nts.size()), th, 64);
        const int nm = int(nts.size());
        check(int(p.mat_ns.size()) == nm && int(p.mat_acc_off.size()) == nm, "plan_kslices vector sizes match");
        size_t exp_acc = 0, exp_tasks = 0;
        for (int m = 0; m < nm; ++m) {
            check(p.mat_ns[size_t(m)] >= 1 && p.mat_ns[size_t(m)] <= 64, "plan_kslices mat_ns in [1, 64]");
            check(p.mat_acc_off[size_t(m)] == exp_acc, "plan_kslices mat_acc_off exact prefix sum");
            exp_acc += size_t(std::max(1, nts[size_t(m)])) * size_t(p.mat_ns[size_t(m)]);
            exp_tasks += size_t(p.mat_ns[size_t(m)]);
        }
        check(p.total_acc_slots == exp_acc && p.tasks.size() == exp_tasks, "plan_kslices total counts exact");
        std::vector<std::vector<int>> cov(size_t(nm), std::vector<int>(size_t(n_units), 0));
        int64_t prev_w = std::numeric_limits<int64_t>::max();
        for (const auto & tk : p.tasks) {
            check(tk.mat >= 0 && tk.mat < nm && tk.slice_idx >= 0 && tk.slice_idx < p.mat_ns[size_t(tk.mat)],
                  "plan_kslices task indices valid");
            check(tk.u0 >= 0 && tk.u1 > tk.u0 && tk.u1 <= n_units, "plan_kslices non-empty slice range");
            const int eff_min = std::max(1, min_u);
            if (n_units >= eff_min)
                check(tk.u1 - tk.u0 >= eff_min, "plan_kslices slice respects min_unit floor");
            const int64_t w = int64_t(tk.u1 - tk.u0) * host_tier_x3_tok_weight(nts[size_t(tk.mat)]);
            check(w <= prev_w, "plan_kslices tasks sorted in descending LPT weight order");
            prev_w = w;
            for (int u = tk.u0; u < tk.u1; ++u) ++cov[size_t(tk.mat)][size_t(u)];
        }
        for (int m = 0; m < nm; ++m)
            for (int u = 0; u < n_units; ++u)
                check(cov[size_t(m)][size_t(u)] == 1, "plan_kslices partitions [0, n_units) exactly once");
        return p;
    };
    for (int th : {1, 4, 8, 12, 16, 32}) {
        for (int ne : {1, 2, 3, 5, 6, 7, 9, 10, 12}) {
            (void) verify_plan(40, 1, std::vector<int>(size_t(2 * ne), 1), th);
            (void) verify_plan(144, 4, std::vector<int>(size_t(ne), 1), th);
            (void) verify_plan(448, 4, std::vector<int>(size_t(ne), 1), th);
        }
    }
    // Small max_total < eff_threads (e.g. NemoChonk Stage 1 h_blks=6,12) must NOT collapse to ns=1.
    for (int th : {12, 16}) {
        const auto p_nc6 = verify_plan(6, 1, {1}, th);
        check(p_nc6.mat_ns == std::vector<int>({6}), "plan_kslices NemoChonk h_blks=6 fans out across 6 threads");
    }
    for (int th : {16, 20, 24, 32}) {
        const auto p_nc12 = verify_plan(12, 1, {1}, th);
        check(p_nc12.mat_ns == std::vector<int>({12}), "plan_kslices NemoChonk h_blks=12 fans out across 12 threads");
    }
    {
        const auto p_big = verify_plan(144, 4, {1, 1}, std::numeric_limits<int>::max());
        check(p_big.mat_ns == std::vector<int>({36, 36}), "plan_kslices INT_MAX eff_threads clamps safely");
    }
    const auto p_dn3 = verify_plan(144, 4, {1, 1, 1}, 16);
    check(p_dn3.tasks.size() == 16u && p_dn3.mat_ns == std::vector<int>({6, 5, 5}), "plan_kslices DS41 dn ne=3 -> 16 exact");
    const auto p_dn5 = verify_plan(144, 4, {1, 1, 1, 1, 1}, 16);
    check(p_dn5.tasks.size() == 16u && p_dn5.mat_ns == std::vector<int>({4, 3, 3, 3, 3}), "plan_kslices DS41 dn ne=5 -> 16 exact");
    const auto p_het = verify_plan(144, 4, {4, 4, 1, 1}, 16);
    check(p_het.mat_ns[0] >= p_het.mat_ns[2] && p_het.mat_ns[1] >= p_het.mat_ns[3],
          "plan_kslices gives heavier multi-token matrices >= slices than 1-token matrices");

    // 3) AVX2 SwiGLU accuracy & special-value parity:
    //    lanes [0..7] hold strictly finite boundary inputs (exercises AVX2 vector path, incl. +/-87, >87, |u|>limit);
    //    lanes [8..15] hold +/-Inf and NaN (exercises nonfin scalar fallback).
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> gv(128), uv(128), out_v(128), out_s(128);
    for (int i = 0; i < 128; ++i) {
        gv[size_t(i)] = -14.0f + 0.22f * float(i);
        uv[size_t(i)] = 9.0f - 0.15f * float(i);
    }
    const float edge_g[16] = {-200.f, -87.5f, -87.0f, -86.5f, -0.0f, 86.5f, 87.0f, 150.f,
                              inf, -inf, qnan, 1.0f, -1.0f, 12.0f, -12.0f, 0.0f};
    const float edge_u[16] = {3.0f, -2.0f, 1.5f, -1.5f, 2.0f, -2.0f, 25.0f, -25.0f,
                              1.0f, 1.0f, 1.0f, inf, -inf, qnan, 25.0f, 1.0f};
    for (int i = 0; i < 16; ++i) { gv[size_t(i)] = edge_g[i]; uv[size_t(i)] = edge_u[i]; }
    for (float lim : {0.0f, 10.0f}) {
        for (int n : {1, 7, 8, 15, 23, 128}) {
            host_tier_act::swiglu_range(gv.data(), uv.data(), out_v.data(), n, lim);
            host_tier_act::swiglu_scalar(gv.data(), uv.data(), out_s.data(), n, lim);
            for (int i = 0; i < n; ++i) {
                const float a = out_v[size_t(i)], b = out_s[size_t(i)];
                if (std::isnan(b)) {
                    check(std::isnan(a), "swiglu_range preserves NaN");
                } else if (std::isinf(b)) {
                    check(std::isinf(a) && std::signbit(a) == std::signbit(b), "swiglu_range preserves +/-Inf");
                } else {
                    const float tol = 1e-5f * std::max(1.0f, std::fabs(b));
                    check(std::fabs(a - b) <= tol, "swiglu_range matches scalar within 1e-5");
                }
            }
        }
    }

    // 4) AVX2 ClampedReluSqr accuracy & special-value parity (rclamp=0 and rclamp=16, incl. +/-Inf and qNaN):
    //    lanes [0..7] hold finite boundary inputs; lanes [8..15] mix +/-Inf/qNaN with positive finite values
    //    (exercises full AVX2 vector path); lanes [16..23] hold all non-positive / -Inf / qNaN (exercises fast-zero path).
    const float crs_in[32] = {
        -100.f, -1.0f, -1e-4f, -0.0f, 0.0f, 1e-5f, 5e-4f, 1e-3f,
        0.01f, 0.5f, 2.0f, 16.0f, 500.0f, inf, -inf, qnan,
        -5.0f, -0.5f, -1e-6f, -0.0f, 0.0f, -inf, qnan, -1000.0f,
        0.25f, 3.5f, 12.0f, 24.0f, 64.0f, 200.0f, inf, qnan,
    };
    for (float rc : {0.0f, 16.0f}) {
        for (int n : {1, 7, 8, 15, 24, 32}) {
            host_tier_act::clamped_relu_sqr_range(crs_in, out_v.data(), n, rc);
            host_tier_act::clamped_relu_sqr_scalar(crs_in, out_s.data(), n, rc);
            for (int i = 0; i < n; ++i) {
                const float a = out_v[size_t(i)], b = out_s[size_t(i)];
                if (std::isnan(b)) {
                    check(std::isnan(a), "clamped_relu_sqr_range preserves NaN");
                } else if (std::isinf(b)) {
                    check(std::isinf(a) && std::signbit(a) == std::signbit(b),
                          "clamped_relu_sqr_range preserves +/-Inf");
                } else {
                    const float tol = 1e-5f * std::max(1.0f, std::fabs(b));
                    check(std::fabs(a - b) <= tol, "clamped_relu_sqr_range matches scalar within 1e-5");
                }
            }
        }
    }
}

void test_pin_offset_disjoint_slices() {
    constexpr int H = 256, F = 256;
    HostTierCpuExec exec0(H, F, 4, 0), exec1(H, F, 4, 2), exec_wrap(H, F, 4, 6);
    HostTierCpuExec exec_exact(H, F, 4, 4), exec_min(H, F, 4, std::numeric_limits<int>::min()), exec_t1(H, F, 1, 3);
    const auto & p0 = exec0.pin_cpus(), & p1 = exec1.pin_cpus();
    check(exec_min.pin_cpus() == p0 && exec_exact.pin_cpus() == p0 && exec_wrap.pin_cpus() == p1 && exec_t1.pin_cpus().empty(),
          "pin_offset edge handling (INT_MIN, exact multiple, wrap, threads==1)");
    if (p0.size() >= 4u) {
        check(p1[0] == p0[2] && p1[1] == p0[3] && p1[2] == p0[0] && p1[3] == p0[1], "pin_offset rotates prefix");
        for (size_t i = 4; i < p0.size(); ++i) check(p1[i] == p0[i], "pin_offset preserves tail CPUs");
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 2; ++j) check(p0[i] != p1[j], "2-rank slices disjoint");
        // Verify 3-rank non-divisible slice formula (threads=6, lr=3 -> offsets 0,2,4, cap=2) is pairwise disjoint.
        HostTierCpuExec r0(H, F, 6, 0), r1(H, F, 6, 2), r2(H, F, 6, 4);
        if (r0.pin_cpus().size() >= 6u) {
            std::vector<int> used;
            for (const auto * rp : {&r0.pin_cpus(), &r1.pin_cpus(), &r2.pin_cpus()})
                for (size_t i = 0; i < 2; ++i) {
                    check(std::find(used.begin(), used.end(), (*rp)[i]) == used.end(), "3-rank slices pairwise disjoint");
                    used.push_back((*rp)[i]);
                }
        }
    }
    const size_t gu = size_t(cpu::kq_row_bytes(GGML_Q8_0, H)) * size_t(F);
    const size_t dn = size_t(cpu::kq_row_bytes(GGML_Q8_0, F)) * size_t(H);
    const HostTierCpuLayerDesc desc{GGML_Q8_0, GGML_Q8_0, GGML_Q8_0, {gu, 0, gu, 0, dn, 0}, 0.0f};
    std::vector<char> blk0(gu * 2 + dn, 0), blk1(gu * 2 + dn, 0);
    for (size_t i = 0; i < blk0.size(); ++i) {
        blk0[i] = char(uint8_t(0x28u + (i % 17u)));
        blk1[i] = char(uint8_t(0x24u + ((i * 3u) % 19u)));
    }
    std::vector<uint16_t> x16(size_t(4 * H));
    for (int t = 0; t < 4; ++t)
        for (int c = 0; c < H; ++c) x16[size_t(t * H + c)] = f32_to_fp16(0.05f * float(t + 1) + 0.001f * float(c & 7));
    std::vector<float> x32(x16.size());
    HostTierCpuExec::f16_to_f32(x16.data(), x32.data(), x16.size());
    std::vector<HostTierCpuAssignment> asgs;
    for (int t = 0; t < 4; ++t) asgs.push_back({t, t, t & 1, (t & 1) ? blk1.data() : blk0.data()});
    std::vector<uint16_t> ref(x16.size(), 0), ref1(x16.size(), 3), o0(x16.size(), 1), o1(x16.size(), 2);
    exec0.run(desc, x32.data(), 4, asgs.data(), 4, ref.data());
    exec1.run(desc, x32.data(), 4, asgs.data(), 4, ref1.data());
    check(ref1 == ref && std::memcmp(ref.data(), ref.data() + H, size_t(H) * sizeof(uint16_t)) != 0,
          "rotated sync run() matches ref bit-exact with distinct non-trivial token outputs");
    exec0.start_async_f16(desc, x16.data(), 4, asgs, o0.data(), /*max_threads=*/2);
    exec1.start_async_f16(desc, x16.data(), 4, asgs, o1.data(), /*max_threads=*/2);
    (void) exec0.wait_async();
    (void) exec1.wait_async();
    check(o0 == ref && o1 == ref, "concurrent disjoint-slice capped async pools match run() bit-exact");
}

}  // namespace

int main() try {
    test_supports();
    test_f16_to_f32();
    test_x3_nband_chunks();
    test_x3_kslice_and_sched_helpers();
    test_x3_plan_kslices_and_swiglu();
    for (int kh : {4, 5, 6, 7, 8}) test_x3_multithread_dedup(kh);
    test_x3_prefill_chunk_multibatch();
    test_x3_wide_prefill_token_indices();
    test_async_multiwave_and_error();
    test_x3_lpt_fused_and_async_single_wave();
    test_q8_multithread();
    test_heterogeneous_bank_formats();
    test_calibrate();
    test_speeds_are_measured_once();
    test_clamped_relu_sqr_down_col_major();
    test_x3_clamped_relu_sqr();
    test_x3_padded_mixed_widths();
    test_iq2xxs_clamped_relu_sqr_fused_q8();
    test_clamped_relu_sqr_fused_multithread();
    test_hetero_desc_ff_and_speed_keys();
    test_plan_disk_scratch_split();
    test_pin_offset_disjoint_slices();
    std::puts("host_tier_cpu_exec: ok");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
