// CPU-only unit tests for cpu_fitq2 (AVX2 + scalar FITQ 2.0 fq3p5/fq5/fq6) and HostTierCpuExec
// FITQ 2.0 + heterogeneous per-layer ff execution, exact parity vs fitq2_a8_block128_matvec,
// determinism, edge floats, malformed-slot rejection, calibration, async execution, and optional --bench.
#include "cpu_fitq2.hpp"
#include "fitq_codec.hpp"
#include "fitq_mat.hpp"
#include "gguf.hpp"
#include "host_tier_cpu_exec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

void check(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("cpu_fitq2 FAIL: " + msg);
}

size_t align_up(size_t n, size_t a) { return (n + (a - 1u)) & ~(a - 1u); }

uint16_t f2bf_ref(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_fp16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | mant);
}

std::vector<char> make_v2_slot(uint8_t code, int rows, int cols, bool rot_out, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t tb = fitq_tile_bytes(code);
    const size_t in_b = size_t(cols >> 3);
    const size_t sc_b = size_t(rows) * 4u;
    const size_t out_b = rot_out ? size_t(rows >> 3) : 0u;
    const size_t st_b = size_t(rows >> 4) * size_t(cols >> 4) * tb;

    FitqMat hdr{};
    hdr.code = code;
    hdr.rot_in_log2 = 7;
    hdr.rot_out_log2 = rot_out ? 7 : 0;
    hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (rot_out ? kFitqFlagOutSign : 0u));
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.sign_bytes = uint32_t(in_b);
    hdr.row_scale_bytes = uint32_t(sc_b);
    hdr.out_sign_bytes = uint32_t(out_b);
    hdr.stream_bytes = uint32_t(st_b);
    const size_t st_off = size_t(fitq_stream_offset(hdr, true));
    const size_t slot_b = align_up(st_off + st_b, 64u);
    hdr.slot_bytes = uint32_t(slot_b);
    hdr.unit = 0.045f + float(rng() & 15u) * 0.003f;
    hdr.centre = fitq_code_centre(code);

    std::vector<char> buf(slot_b, 0);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    auto * u8 = reinterpret_cast<uint8_t *>(buf.data());
    for (size_t i = 0; i < in_b; ++i) u8[sizeof(hdr) + i] = uint8_t(rng() & 0xffu);
    std::uniform_real_distribution<float> sd(0.25f, 1.75f);
    for (int r = 0; r < rows; ++r) {
        const float sc = sd(rng);
        std::memcpy(buf.data() + sizeof(hdr) + in_b + size_t(r) * 4u, &sc, 4);
    }
    for (size_t i = 0; i < out_b; ++i) u8[sizeof(hdr) + in_b + sc_b + i] = uint8_t(rng() & 0xffu);
    for (size_t i = 0; i < st_b; ++i) u8[st_off + i] = uint8_t(rng() & 0xffu);
    return buf;
}

void test_quantize_edge_cases() {
    std::printf("-- test_quantize_edge_cases --\n");
    uint8_t signs[16];
    for (int i = 0; i < 16; ++i) signs[i] = uint8_t((i * 73 + 19) & 0xff);

    auto verify_same = [&](const char * name, const float x[128]) {
        cpu::Fitq2ActBlock a{}, s{};
        cpu::fitq2_quantize_block128(x, signs, a);
        cpu::fitq2_quantize_block128_scalar(x, signs, s);
        check(std::memcmp(a.q, s.q, sizeof(a.q)) == 0 && a.qsum == s.qsum &&
                  std::memcmp(&a.step, &s.step, 4) == 0,
              std::string("AVX2==scalar quantize failed on ") + name);
    };

    float zeros[128] = {};
    verify_same("all-zeros", zeros);

    float subnormals[128] = {};
    for (int i = 0; i < 128; ++i) subnormals[i] = (i & 1 ? -1.0f : 1.0f) * std::ldexp(1.0f, -135 + (i % 10));
    verify_same("subnormals", subnormals);

    // BF16 & int8 ties-to-even values
    float ties[128] = {};
    for (int i = 0; i < 128; ++i) {
        uint32_t u = 0x3F808000u + uint32_t((i % 8) << 16);  // exact halfway to BF16
        if (i & 1) u |= 0x80000000u;
        std::memcpy(&ties[i], &u, 4);
    }
    verify_same("bf16-ties", ties);

    // NaN (canonical qNaN and payload NaN) and +/-Inf
    float nans[128] = {};
    nans[0] = std::numeric_limits<float>::quiet_NaN();
    uint32_t pnan = 0x7FC01234u;
    std::memcpy(&nans[7], &pnan, 4);
    verify_same("NaN", nans);
    {
        cpu::Fitq2ActBlock a{};
        cpu::fitq2_quantize_block128(nans, signs, a);
        for (int i = 0; i < 128; ++i) check(a.q[i] == 0, "NaN block quantizes to 0");
        check(a.qsum == 0, "NaN block qsum == 0");
    }

    float infs[128] = {};
    infs[3] = std::numeric_limits<float>::infinity();
    infs[9] = -std::numeric_limits<float>::infinity();
    verify_same("Inf", infs);
}

void test_slot_parse_and_parity() {
    std::printf("-- test_slot_parse_and_parity --\n");
    // Reject > UINT32_MAX slot_bytes (e.g. 131072 x 65536 fq6)
    const size_t huge_slot = align_up(align_up(sizeof(FitqMat) + 8192u + 524288u + 16384u, 16u) +
                                          (size_t(131072 >> 4) * size_t(65536 >> 4) * size_t(fitq_tile_bytes(kFitqCodeFq6))),
                                      64u);
    check(cpu::fitq2_slot_code(131072, 65536, huge_slot) == 0, "rejects > UINT32_MAX slot_bytes");

    const uint8_t codes[] = {
        kFitqCodeFq0p5, kFitqCodeFq0p75, kFitqCodeFq1, kFitqCodeFq1p25, kFitqCodeFq1p5,
        kFitqCodeFq1p75, kFitqCodeFq2, kFitqCodeFq2p5, kFitqCodeFq3, kFitqCodeFq3p5,
        kFitqCodeFq4, kFitqCodeFq4p5, kFitqCodeFq5, kFitqCodeFq5p5, kFitqCodeFq6,
    };
    for (uint8_t code : codes) {
        for (int rot_out = 0; rot_out <= 1; ++rot_out) {
            constexpr int rows = 384, cols = 256;
            auto slot = make_v2_slot(code, rows, cols, rot_out != 0, 100u + uint32_t(code * 17 + rot_out));
            check(cpu::fitq2_slot_size_ok(rows, cols, slot.size()), "fitq2_slot_size_ok accepts valid slot");
            cpu::Fitq2SlotView vw{};
            check(cpu::fitq2_slot_parse(slot.data(), slot.size(), rows, cols, vw), "fitq2_slot_parse valid");
            check(vw.hdr.code == code, "fitq2_slot_parse preserves hdr.code");

            // Also verify mixed-code padded slots (narrower code padded to widest layer slot, e.g. fq2p5 in fq3p5 bank).
            if (code == kFitqCodeFq2p5 || code == kFitqCodeFq1p5) {
                const size_t wide_b = make_v2_slot(kFitqCodeFq3p5, rows, cols, true, 777u).size();
                if (wide_b > slot.size()) {
                    std::vector<char> padded(wide_b, 0);
                    std::memcpy(padded.data(), slot.data(), slot.size());
                    FitqMat ph{};
                    std::memcpy(&ph, padded.data(), sizeof(ph));
                    ph.slot_bytes = uint32_t(wide_b);
                    std::memcpy(padded.data(), &ph, sizeof(ph));
                    cpu::Fitq2SlotView pvw{};
                    check(cpu::fitq2_slot_parse(padded.data(), padded.size(), rows, cols, pvw) && pvw.hdr.code == code,
                          "fitq2_slot_parse accepts mixed-code padded slot");
                }
            }

            // Negative header & alignment checks
            cpu::Fitq2SlotView bad_vw{};
            auto bad = slot;
            bad[0] ^= 0xFF;
            check(!cpu::fitq2_slot_parse(bad.data(), bad.size(), rows, cols, bad_vw), "rejects bad magic");
            check(!cpu::fitq2_slot_parse(slot.data() + 1, slot.size() - 1, rows, cols, bad_vw), "rejects unaligned body");
            bad = slot;
            FitqMat bh{};
            std::memcpy(&bh, bad.data(), sizeof(bh));
            bh.unit = -1.0f;
            std::memcpy(bad.data(), &bh, sizeof(bh));
            check(!cpu::fitq2_slot_parse(bad.data(), bad.size(), rows, cols, bad_vw), "rejects non-positive unit");
            std::memcpy(&bh, slot.data(), sizeof(bh));
            bh.stream_bytes -= 16u;
            std::memcpy(bad.data(), &bh, sizeof(bh));
            check(!cpu::fitq2_slot_parse(bad.data(), bad.size(), rows, cols, bad_vw), "rejects bad stream_bytes");

            // Test M = 1..7 AND non-zero b_lo band slicing (covers all AVX2 M=1..6 specializations + 6+1 tail!)
            std::mt19937 rng(42u + code + uint32_t(rot_out * 9));
            std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
            constexpr int kMaxM = 7;
            std::vector<float> x(size_t(kMaxM) * size_t(cols));
            for (float & v : x) v = xd(rng);

            const int nb = cols / 128;
            std::vector<cpu::Fitq2ActBlock> acts_avx(size_t(kMaxM) * size_t(nb));
            std::vector<cpu::Fitq2ActBlock> acts_sca(size_t(kMaxM) * size_t(nb));
            cpu::fitq2_quantize_rows(x.data(), nullptr, kMaxM, cols, vw.in_signs, acts_avx.data());
            for (int t = 0; t < kMaxM; ++t) {
                for (int b = 0; b < nb; ++b) {
                    cpu::fitq2_quantize_block128_scalar(
                        x.data() + size_t(t) * size_t(cols) + size_t(b) * 128u,
                        vw.in_signs + size_t(b) * 16u,
                        acts_sca[size_t(t) * size_t(nb) + size_t(b)]);
                }
            }
            for (size_t i = 0; i < acts_avx.size(); ++i) {
                check(std::memcmp(acts_avx[i].q, acts_sca[i].q, 128) == 0 &&
                          acts_avx[i].qsum == acts_sca[i].qsum &&
                          std::memcmp(&acts_avx[i].step, &acts_sca[i].step, 4) == 0,
                      "quantize AVX2 == scalar bitwise");
            }

            double max_ref = 0.0;
            for (int M : {1, 2, 3, 4, 5, 6, 7}) {
                std::vector<float> y_avx(size_t(M) * size_t(rows)), y_sca(size_t(M) * size_t(rows));
                std::vector<float> y_slice(size_t(M) * 256u);
                float * yp_avx[kMaxM], * yp_sca[kMaxM], * yp_sl[kMaxM];
                for (int t = 0; t < M; ++t) {
                    yp_avx[t] = y_avx.data() + size_t(t) * size_t(rows);
                    yp_sca[t] = y_sca.data() + size_t(t) * size_t(rows);
                    yp_sl[t] = y_slice.data() + size_t(t) * 256u;
                }
                cpu::fitq2_matmul_stream(vw, acts_avx.data(), M, yp_avx);
                cpu::fitq2_matmul_bands_scalar(vw, acts_sca.data(), M, 0, rows / 128, yp_sca);
                cpu::fitq2_matmul_bands(vw, acts_avx.data(), M, 1, 3, yp_sl);  // b_lo > 0 slice

                for (int t = 0; t < M; ++t) {
                    std::vector<float> y_ref(size_t(rows), 0.0f);
                    fitq::fitq2_a8_block128_matvec(slot, x.data() + size_t(t) * size_t(cols), y_ref.data(), rows, cols);
                    for (int r = 0; r < rows; ++r) {
                        const float a = yp_avx[t][r], s = yp_sca[t][r], ref = y_ref[size_t(r)];
                        check(std::memcmp(&a, &s, 4) == 0, "AVX2 and pure scalar must be bit-identical");
                        max_ref = std::max(max_ref, std::abs(double(a) - double(ref)));
                        if (r >= 128) {
                            const float sl = yp_sl[t][r - 128];
                            check(std::memcmp(&a, &sl, 4) == 0, "b_lo > 0 slice must be bit-identical to full stream");
                        }
                    }
                }
            }
            std::printf("  code=%u rot_out=%d M=1..7: AVX2==scalar==slice bitwise, max_abs_vs_codec=%.3e\n",
                        unsigned(code), rot_out, max_ref);
            check(max_ref == 0.0, "matches fitq2_a8_block128_matvec bit-for-bit (0.0 error)");

            // Verify odd-count and final-tile slicing across M=1..5 (un-interleaving 256-bit tile dot groups),
            // tight exact-length all-0xFF stream masking/bounds (catches >=1B over-reads under ASan), and
            // saturated q=+-127 activation bounds across all 15 codes.
            if (rot_out == 0) {
                const int nt = rows >> 4;
                std::vector<float> y_full(size_t(kMaxM) * size_t(rows), -7.5f);
                std::vector<float> y_sub(size_t(kMaxM) * 48u, -7.5f);
                float * p_full[kMaxM], * p_sub[kMaxM];
                for (int t = 0; t < kMaxM; ++t) p_full[t] = y_full.data() + size_t(t) * size_t(rows);
                cpu::fitq2_matmul_tiles(vw, acts_avx.data(), kMaxM, 0, nt, p_full);
                const std::pair<int, int> tile_ranges[] = {{1, 2}, {3, 6}, {nt - 1, nt}};
                for (int m = 1; m <= kMaxM; ++m) {
                    for (const auto [rt0, rt1] : tile_ranges) {
                        const size_t n_row = size_t(rt1 - rt0) * 16u;
                        std::fill(y_sub.begin(), y_sub.end(), -7.5f);
                        for (int t = 0; t < m; ++t) p_sub[t] = y_sub.data() + size_t(t) * n_row;
                        cpu::fitq2_matmul_tiles(vw, acts_avx.data(), m, rt0, rt1, p_sub);
                        for (int t = 0; t < m; ++t) {
                            check(std::memcmp(p_sub[t], p_full[t] + size_t(rt0) * 16u, n_row * sizeof(float)) == 0,
                                  "fitq2_matmul_tiles odd/final tile slice matches full tiles bitwise");
                        }
                    }
                }
                auto ff_vw = vw;
                std::vector<uint8_t> tight_ff(vw.hdr.stream_bytes, 0xFF);
                ff_vw.streams = tight_ff.data();
                std::vector<float> ys(size_t(kMaxM) * size_t(rows), -7.5f);
                float * pys[kMaxM];
                for (int t = 0; t < kMaxM; ++t) pys[t] = ys.data() + size_t(t) * size_t(rows);
                std::fill(y_full.begin(), y_full.end(), -7.5f);
                cpu::fitq2_matmul_stream(ff_vw, acts_avx.data(), kMaxM, p_full);
                cpu::fitq2_matmul_bands_scalar(ff_vw, acts_sca.data(), kMaxM, 0, rows / 128, pys);
                check(std::memcmp(y_full.data(), ys.data(), y_full.size() * sizeof(float)) == 0,
                      "tight all-0xFF stream AVX2 matches scalar bitwise");

                // Stress pair_dot_small_avx2 / dot2_u8_avx2 with saturated q = +-127 on all-0xFF tiles.
                std::vector<cpu::Fitq2ActBlock> sat_acts(size_t(kMaxM) * size_t(cols / 128));
                for (size_t i = 0; i < sat_acts.size(); ++i) {
                    const int8_t qv = (i & 1u) ? int8_t(-127) : int8_t(127);
                    std::fill_n(sat_acts[i].q, 128, qv);
                    sat_acts[i].step = 0.01f;
                    sat_acts[i].qsum = 128 * int32_t(qv);
                }
                std::fill(y_full.begin(), y_full.end(), -7.5f);
                std::fill(ys.begin(), ys.end(), -7.5f);
                cpu::fitq2_matmul_stream(ff_vw, sat_acts.data(), kMaxM, p_full);
                cpu::fitq2_matmul_bands_scalar(ff_vw, sat_acts.data(), kMaxM, 0, rows / 128, pys);
                check(std::memcmp(y_full.data(), ys.data(), y_full.size() * sizeof(float)) == 0,
                      "tight all-0xFF saturated q=+-127 AVX2 matches scalar bitwise");
            }
        }
    }
}

void test_host_tier_cpu_exec_fitq2_and_hetero_ff() {
    std::printf("-- test_host_tier_cpu_exec_fitq2_and_hetero_ff --\n");
    constexpr int H = 256, F_max = 512, F_pruned = 256;
    constexpr int N_TOK = 5, N_EXP = 5;
    constexpr float kClamp = 16.0f;

    // Single executor instance alternating F_max and F_pruned (verifies scratch/TLS reuse across hetero ff).
    HostTierCpuExec exec1(H, F_max, 1);
    HostTierCpuExec exec4(H, F_max, 4);

    auto run_case = [&](uint8_t code, bool rot_out, int F, bool swiglu) {
        std::vector<std::vector<char>> exps;
        size_t g_b = 0, u_b = 0, d_b = 0;
        for (int e = 0; e < N_EXP; ++e) {
            std::vector<char> blk;
            if (swiglu) {
                auto g = make_v2_slot(code, F, H, rot_out, 2000u + uint32_t(e * 3 + 0 + code * 31));
                g_b = g.size();
                blk.insert(blk.end(), g.begin(), g.end());
            }
            auto u = make_v2_slot(code, F, H, rot_out, 2000u + uint32_t(e * 3 + 1 + code * 31));
            auto d = make_v2_slot(code, H, F, rot_out, 2000u + uint32_t(e * 3 + 2 + code * 31));
            u_b = u.size();
            d_b = d.size();
            blk.insert(blk.end(), u.begin(), u.end());
            blk.insert(blk.end(), d.begin(), d.end());
            exps.push_back(std::move(blk));
        }

        HostTierCpuLayerDesc desc{};
        desc.gate_type = swiglu ? GGML_FITQ2_EXPS : 0u;
        desc.up_type = GGML_FITQ2_EXPS;
        desc.down_type = GGML_FITQ2_EXPS;
        desc.piece[0] = g_b;
        desc.piece[2] = u_b;
        desc.piece[4] = d_b;
        desc.activation = swiglu ? HostTierMoeAct::SwiGLU : HostTierMoeAct::ClampedReluSqr;
        desc.swiglu_limit = 7.0f;
        desc.relu_clamp = kClamp;
        desc.ff = F;
        check(HostTierCpuExec::supports_layer(desc, H, F_max), "supports_layer accepts FITQ 2.0 with desc.ff <= F_max");

        std::mt19937 rng(999u + uint32_t(F) + code);
        std::uniform_real_distribution<float> xd(-0.8f, 0.8f);
        std::vector<float> x(size_t(N_TOK) * size_t(H));
        for (float & v : x) v = xd(rng);

        // Both ne < threads (2 experts on 4 threads) and ne > threads (5 experts on 4 threads -> non-divisible tail)
        const std::vector<HostTierCpuAssignment> asgs_many = {
            {0, 6, 0, exps[0].data()}, {1, 5, 0, exps[0].data()}, {2, 4, 1, exps[1].data()},
            {0, 3, 2, exps[2].data()}, {3, 2, 2, exps[2].data()}, {4, 1, 3, exps[3].data()},
            {1, 0, 4, exps[4].data()},  // reversed out_row scatter check
        };
        const std::vector<HostTierCpuAssignment> asgs_few = {
            {0, 2, 1, exps[1].data()}, {2, 0, 1, exps[1].data()}, {3, 1, 3, exps[3].data()},
        };

        for (const auto & asgs : {asgs_few, asgs_many}) {
            std::vector<uint16_t> out1(asgs.size() * size_t(H), 0xA5A5u);
            std::vector<uint16_t> out4(asgs.size() * size_t(H), 0x5A5Au);
            exec1.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out1.data());
            exec4.run(desc, x.data(), N_TOK, asgs.data(), int(asgs.size()), out4.data());
            check(out1 == out4, "1-thread and 4-thread FITQ 2.0 outputs must be bit-identical");

            double max_abs = 0.0;
            for (const auto & a : asgs) {
                const char * blk = a.block;
                std::vector<float> up_v(size_t(F), 0.0f), act_v(size_t(F), 0.0f), dn_v(size_t(H), 0.0f);
                const float * xrow = x.data() + size_t(a.token) * size_t(H);
                fitq::fitq2_a8_block128_matvec({blk + g_b, u_b}, xrow, up_v.data(), F, H);
                if (swiglu) {
                    std::vector<float> gv(size_t(F), 0.0f);
                    fitq::fitq2_a8_block128_matvec({blk, g_b}, xrow, gv.data(), F, H);
                    for (int i = 0; i < F; ++i) {
                        float g0 = std::min(bf2f(f2bf_ref(gv[size_t(i)])), 7.0f);
                        float u0 = std::clamp(bf2f(f2bf_ref(up_v[size_t(i)])), -7.0f, 7.0f);
                        act_v[size_t(i)] = g0 / (1.0f + std::exp(-g0)) * u0;
                    }
                } else {
                    for (int i = 0; i < F; ++i) {
                        const float u0 = bf2f(f2bf_ref(up_v[size_t(i)]));
                        if (!(u0 > 0.0f)) act_v[size_t(i)] = 0.0f;
                        else { const float c = kClamp * std::tanh(u0 / kClamp); act_v[size_t(i)] = c * c; }
                    }
                }
                fitq::fitq2_a8_block128_matvec({blk + g_b + u_b, d_b}, act_v.data(), dn_v.data(), H, F);
                for (int i = 0; i < H; ++i) {
                    const float got = bf2f(out4[size_t(a.out_row) * size_t(H) + size_t(i)]);
                    const float ref = bf2f(f2bf_ref(dn_v[size_t(i)]));
                    max_abs = std::max(max_abs, std::abs(double(got) - double(ref)));
                }
            }
            std::printf("  code=%u rot_out=%d F=%d %s n_asg=%zu: 1t==4t bitwise, max_abs=%.3e\n",
                        unsigned(code), int(rot_out), F, swiglu ? "SwiGLU" : "ClampedReluSqr", asgs.size(), max_abs);
            check(max_abs < 1e-4, "HostTierCpuExec FITQ 2.0 matches codec reference");
        }

        // Async FP16 path matches synchronous run on f16_to_f32(x_f16) bit-for-bit!
        std::vector<uint16_t> x_f16(x.size());
        for (size_t i = 0; i < x.size(); ++i) x_f16[i] = f32_to_fp16(x[i]);
        std::vector<float> x_rt(x.size());
        HostTierCpuExec::f16_to_f32(x_f16.data(), x_rt.data(), x_f16.size());
        std::vector<uint16_t> out_sync(asgs_many.size() * size_t(H), 0x1111u);
        std::vector<uint16_t> out_async(asgs_many.size() * size_t(H), 0x2222u);
        exec4.run(desc, x_rt.data(), N_TOK, asgs_many.data(), int(asgs_many.size()), out_sync.data());
        exec4.start_async_f16(desc, x_f16.data(), N_TOK, asgs_many, out_async.data());
        const double ms = exec4.wait_async();
        check(ms >= 0.0 && out_async == out_sync, "start_async_f16 output matches sync bit-for-bit");

        if (code == 3 && rot_out && !swiglu && F == F_pruned) {
            const auto timing = exec4.calibrate(desc);
            check(timing.valid() && timing.vec_width == 6, "calibrate() succeeds for FITQ 2.0");
        }
    };

    run_case(3, true, F_max, false);
    run_case(3, true, F_pruned, false);
    run_case(3, false, F_pruned, false);
    run_case(3, true, F_pruned, true);
    run_case(kFitqCodeFq2p5, true, F_pruned, true);
    run_case(kFitqCodeFq1p75, true, F_pruned, true);
    run_case(5, true, F_pruned, false);
    run_case(kFitqCodeFq6, false, F_pruned, false);

    // Negative / contract validation checks
    {
        HostTierCpuLayerDesc bad{};
        bad.up_type = GGML_FITQ2_EXPS;
        bad.down_type = GGML_FITQ2_EXPS;
        bad.piece[2] = make_v2_slot(3, F_pruned, H, true, 1).size();
        bad.piece[4] = make_v2_slot(3, H, F_pruned, true, 2).size();
        bad.activation = HostTierMoeAct::ClampedReluSqr;
        bad.ff = -128;
        check(!HostTierCpuExec::supports_layer(bad, H, F_max), "rejects negative desc.ff");
        check(!exec4.calibrate(bad).valid(), "calibrate rejects negative desc.ff");
        bool threw = false;
        std::vector<float> x(size_t(H), 0.0f);
        std::vector<char> dummy(bad.piece[2] + bad.piece[4], 0);
        HostTierCpuAssignment a{0, 0, 0, dummy.data()};
        std::vector<uint16_t> y(size_t(H), 0);
        try { exec4.run(bad, x.data(), 1, &a, 1, y.data()); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "run() rejects negative desc.ff");

        bad.ff = F_pruned;
        bad.down_type = GGML_X3;  // mixed Fitq2 + non-Fitq2 rejected
        check(!HostTierCpuExec::supports_layer(bad, H, F_max), "rejects mixed Fitq2 + non-Fitq2");

        // Corrupt FITQ 2.0 slot throws cleanly in run()
        bad.down_type = GGML_FITQ2_EXPS;
        threw = false;
        try { exec4.run(bad, x.data(), 1, &a, 1, y.data()); } catch (const std::runtime_error &) { threw = true; }
        check(threw, "run() rejects corrupt FITQ 2.0 slot");
    }

    auto bf16_ulp_diff = [&](uint16_t a, uint16_t b) -> int {
        const float fa = bf2f(a), fb = bf2f(b);
        if (!std::isfinite(fa) || !std::isfinite(fb)) return std::numeric_limits<int>::max();
        auto ord = [](uint16_t u) -> int {
            if ((u & 0x7FFFu) == 0u) return 0x8000;  // treat +0.0 and -0.0 identically
            return (u & 0x8000u) ? (0x8000 - int(u & 0x7FFFu)) : (0x8000 + int(u));
        };
        return std::abs(ord(a) - ord(b));
    };
    auto max_bf16_ulp = [&](const std::vector<uint16_t> & a, const std::vector<uint16_t> & b) -> int {
        int worst = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] == b[i]) continue;
            worst = std::max(worst, bf16_ulp_diff(a[i], b[i]));
        }
        return worst;
    };

    // Pure unit tests for cpu::fitq2_pick_chunks (including 24/32-core K-slice max_chunks and hetero split).
    {
        check(cpu::fitq2_pick_chunks(56, 1, 16, false, 16) == 14 || cpu::fitq2_pick_chunks(56, 1, 16, false, 16) == 16,
              "fitq2_pick_chunks(56, ne=1, 16t, cap=16) stays in [14..16]");
        const int c24 = cpu::fitq2_pick_chunks(56, 1, 24, false, 24);
        const int c32 = cpu::fitq2_pick_chunks(56, 1, 32, false, 32);
        check(c24 >= 16 && c24 <= 24 && c32 >= 16 && c32 <= 32,
              "fitq2_pick_chunks scales cleanly to 24/32 cores without disabling K-slicing");
        check(cpu::fitq2_pick_chunks(56, 1, 32, false, 16) <= 16 &&
              cpu::fitq2_pick_chunks(56, 1, 32, false, 16) >= 8,
              "fitq2_pick_chunks respects explicit max_chunks cap");
        check(cpu::fitq2_pick_chunks(56, 12, 16, false) == 1 &&
              cpu::fitq2_pick_chunks(56, 12, 16, true) >= 2,
              "fitq2_pick_chunks splits skewed hetero batches even when uniform picks 1");
    }

    // Exercise decode K-slice (ne=1..5) and balanced fused_idx waves (ne=7,8,12) on H=1536 and H=1280.
    // Verify bitwise 1t == 16t on fused_idx (ne=7,8,12) and deterministic <= 1 BF16 ULP on K-slice (ne=1..5).
    {
        for (int H_cur : {1536, 1280}) {
            constexpr int F15 = 512, NE15 = 12;
            std::vector<std::vector<char>> blks(NE15);
            size_t u_b = 0, d_b = 0;
            for (int e = 0; e < NE15; ++e) {
                auto u = make_v2_slot(3, F15, H_cur, true, 5000u + uint32_t(H_cur + e * 2));
                auto d = make_v2_slot(3, H_cur, F15, true, 5001u + uint32_t(H_cur + e * 2));
                u_b = u.size();
                d_b = d.size();
                blks[size_t(e)].resize(u_b + d_b);
                std::memcpy(blks[size_t(e)].data(), u.data(), u_b);
                std::memcpy(blks[size_t(e)].data() + u_b, d.data(), d_b);
            }
            HostTierCpuLayerDesc d15{};
            d15.up_type = GGML_FITQ2_EXPS;
            d15.down_type = GGML_FITQ2_EXPS;
            d15.piece[2] = u_b;
            d15.piece[4] = d_b;
            d15.activation = HostTierMoeAct::ClampedReluSqr;
            d15.relu_clamp = 16.0f;
            d15.ff = F15;
            std::vector<float> x15(static_cast<size_t>(H_cur), 0.0f);
            for (int i = 0; i < H_cur; ++i) x15[size_t(i)] = std::sin(float(i) * 0.03f) * 0.4f;
            HostTierCpuExec e1(H_cur, F15, 1), e16(H_cur, F15, 16);
            std::vector<HostTierCpuAssignment> asgs15;
            asgs15.reserve(NE15);
            for (int e = 0; e < NE15; ++e) asgs15.push_back({0, e, e, blks[size_t(e)].data()});
            for (int ne : {1, 2, 3, 5, 7, 8, 12}) {
                std::vector<uint16_t> y1(size_t(ne) * size_t(H_cur), 0),
                    y16a(size_t(ne) * size_t(H_cur), 0xFFFFu),
                    y16b(size_t(ne) * size_t(H_cur), 0xAAAau);
                e1.run(d15, x15.data(), 1, asgs15.data(), ne, y1.data());
                e16.run(d15, x15.data(), 1, asgs15.data(), ne, y16a.data());
                e16.run(d15, x15.data(), 1, asgs15.data(), ne, y16b.data());
                check(y16a == y16b, "H=1536/1280 16t K-slice/fused execution must be bit-deterministic");
                if (!cpu::fitq2_cpu_fast()) {
                    check(y1 == y16a, "scalar kernels: 16 threads match one thread bitwise");
                }
                if (ne >= 7) {
                    check(y1 == y16a, "H=1536/1280 fused_idx (ne=7,8,12) matches 1t bitwise");
                } else {
                    check(max_bf16_ulp(y1, y16a) <= 1,
                          "H=1536/1280 16t K-slice (ne=1..5) matches 1t within <= 1 BF16 ULP");
                }
            }
        }

        // Exercise multi-block K-slice (b_hi - b_lo > 1) + M = 7 (k0 += kFitq2SubM loop) across SwiGLU, codes {3,5,8},
        // and rot_out in {0, 1}, plus non-divisible H=640 (5 blocks) / F=640 (5 blocks) on 8t.
        for (uint8_t code : {uint8_t(3), uint8_t(5), uint8_t(kFitqCodeFq6)}) {
            for (bool ro : {false, true}) {
                constexpr int Hm = 640, Fm = 640, Nm = 7;
                auto g = make_v2_slot(code, Fm, Hm, ro, 6000u + code * 10u + uint32_t(ro));
                auto u = make_v2_slot(code, Fm, Hm, ro, 6100u + code * 10u + uint32_t(ro));
                auto d = make_v2_slot(code, Hm, Fm, ro, 6200u + code * 10u + uint32_t(ro));
                std::vector<char> blk;
                blk.insert(blk.end(), g.begin(), g.end());
                blk.insert(blk.end(), u.begin(), u.end());
                blk.insert(blk.end(), d.begin(), d.end());
                HostTierCpuLayerDesc dm{};
                dm.gate_type = dm.up_type = dm.down_type = GGML_FITQ2_EXPS;
                dm.piece[0] = g.size();
                dm.piece[2] = u.size();
                dm.piece[4] = d.size();
                dm.activation = HostTierMoeAct::SwiGLU;
                dm.swiglu_limit = 7.0f;
                dm.ff = Fm;
                std::vector<float> xm(size_t(Nm) * size_t(Hm));
                for (size_t i = 0; i < xm.size(); ++i) xm[i] = std::cos(float(i) * 0.02f) * 0.35f;
                HostTierCpuAssignment am[Nm];
                for (int t = 0; t < Nm; ++t) am[t] = {t, t, 0, blk.data()};
                HostTierCpuExec em1(Hm, Fm, 1), em8(Hm, Fm, 8);
                std::vector<uint16_t> ym1(size_t(Nm) * size_t(Hm), 0), ym8a(size_t(Nm) * size_t(Hm), 1),
                    ym8b(size_t(Nm) * size_t(Hm), 2);
                em1.run(dm, xm.data(), Nm, am, Nm, ym1.data());
                em8.run(dm, xm.data(), Nm, am, Nm, ym8a.data());
                em8.run(dm, xm.data(), Nm, am, Nm, ym8b.data());
                check(ym8a == ym8b, "SwiGLU M=6 multi-block K-slice is bit-deterministic");
                if (!cpu::fitq2_cpu_fast()) {
                    check(ym1 == ym8a, "scalar kernels: SwiGLU M=6 8t matches 1t bitwise");
                } else {
                    check(max_bf16_ulp(ym1, ym8a) <= 1,
                          "SwiGLU M=6 multi-block K-slice matches 1t within <= 1 BF16 ULP");
                }
            }
        }

        // Exercise Stage 3 band-parallel fallback with dn_chunks > 1 & rem_hb > 0 (H=1280 h_blks=10, F=128 f_blks=1
        // -> ns_dn == 1 -> band-parallel fallback; hetero nt=[6,1,1,1,1,1] -> par_idx, dn_chunks > 1, rem_hb > 0)
        // for BOTH rot_out=0 and rot_out=1: must match 1t BIT-FOR-BIT!
        for (bool ro : {false, true}) {
            constexpr int Hb = 1280, Fb = 128, NEb = 6, NTb = 6;
            std::vector<std::vector<char>> bblks(NEb);
            size_t ub = 0, db = 0;
            for (int e = 0; e < NEb; ++e) {
                auto u = make_v2_slot(3, Fb, Hb, ro, 6500u + uint32_t(ro) * 50u + uint32_t(e * 2));
                auto d = make_v2_slot(3, Hb, Fb, ro, 6501u + uint32_t(ro) * 50u + uint32_t(e * 2));
                ub = u.size();
                db = d.size();
                bblks[size_t(e)].resize(ub + db);
                std::memcpy(bblks[size_t(e)].data(), u.data(), ub);
                std::memcpy(bblks[size_t(e)].data() + ub, d.data(), db);
            }
            HostTierCpuLayerDesc dfb{};
            dfb.up_type = dfb.down_type = GGML_FITQ2_EXPS;
            dfb.piece[2] = ub;
            dfb.piece[4] = db;
            dfb.activation = HostTierMoeAct::ClampedReluSqr;
            dfb.relu_clamp = 16.0f;
            dfb.ff = Fb;
            std::vector<float> xb(size_t(NTb) * size_t(Hb));
            for (size_t i = 0; i < xb.size(); ++i) xb[i] = std::sin(float(i) * 0.017f) * 0.4f;
            std::vector<HostTierCpuAssignment> ab;
            for (int t = 0; t < NTb; ++t) ab.push_back({t, int(ab.size()), 0, bblks[0].data()});
            for (int e = 1; e < NEb; ++e) ab.push_back({0, int(ab.size()), e, bblks[size_t(e)].data()});
            HostTierCpuExec eb1(Hb, Fb, 1), eb16(Hb, Fb, 16);
            std::vector<uint16_t> yb1(ab.size() * size_t(Hb), 0), yb16(ab.size() * size_t(Hb), 0x7777u);
            eb1.run(dfb, xb.data(), NTb, ab.data(), int(ab.size()), yb1.data());
            eb16.run(dfb, xb.data(), NTb, ab.data(), int(ab.size()), yb16.data());
            // Note: Stage 1 uses K-slice on H=1280 (AVX2), while Stage 3 uses band-parallel fallback (F=128 -> ns_dn=1).
            if (!cpu::fitq2_cpu_fast()) {
                check(yb1 == yb16, "scalar kernels: Stage 3 band-parallel fallback matches 1t bitwise");
            } else {
                check(max_bf16_ulp(yb1, yb16) <= 1, "Stage 3 band-parallel fallback (rot_out=0/1, rem_hb>0) matches 1t");
            }
        }

        // Exercise scratch-cap fallback (par_flat * ns > 512) -> BOTH Stage 1 and Stage 3 run N-band parallel
        // and must match 1t BIT-FOR-BIT (`y1 == y16`) for both rot_out=0 and rot_out=1!
        for (bool ro : {false, true}) {
            constexpr int Hs = 512, Fs = 512, NEs = 3, NTs = 64;  // par_flat=192, ns=4 -> 768 > 512
            std::vector<std::vector<char>> sblks(NEs);
            size_t us = 0, ds = 0;
            for (int e = 0; e < NEs; ++e) {
                auto u = make_v2_slot(3, Fs, Hs, ro, 6800u + uint32_t(ro) * 50u + uint32_t(e * 2));
                auto d = make_v2_slot(3, Hs, Fs, ro, 6801u + uint32_t(ro) * 50u + uint32_t(e * 2));
                us = u.size();
                ds = d.size();
                sblks[size_t(e)].resize(us + ds);
                std::memcpy(sblks[size_t(e)].data(), u.data(), us);
                std::memcpy(sblks[size_t(e)].data() + us, d.data(), ds);
            }
            HostTierCpuLayerDesc dsc{};
            dsc.up_type = dsc.down_type = GGML_FITQ2_EXPS;
            dsc.piece[2] = us;
            dsc.piece[4] = ds;
            dsc.activation = HostTierMoeAct::ClampedReluSqr;
            dsc.relu_clamp = 16.0f;
            dsc.ff = Fs;
            std::vector<float> xs(size_t(NTs) * size_t(Hs));
            for (size_t i = 0; i < xs.size(); ++i) xs[i] = std::sin(float(i) * 0.013f) * 0.3f;
            std::vector<HostTierCpuAssignment> asc;
            asc.reserve(size_t(NEs * NTs));
            for (int e = 0; e < NEs; ++e) {
                for (int t = 0; t < NTs; ++t) asc.push_back({t, int(asc.size()), e, sblks[size_t(e)].data()});
            }
            HostTierCpuExec es1(Hs, Fs, 1), es16(Hs, Fs, 16);
            std::vector<uint16_t> ys1(asc.size() * size_t(Hs), 0), ys16(asc.size() * size_t(Hs), 0x6666u);
            es1.run(dsc, xs.data(), NTs, asc.data(), int(asc.size()), ys1.data());
            es16.run(dsc, xs.data(), NTs, asc.data(), int(asc.size()), ys16.data());
            check(ys1 == ys16, "scratch-cap N-band fallback (par_flat*ns > 512, rot_out=0/1) matches 1t bitwise");
        }
        std::printf("  H=1536/1280 K-slice/fused + M=6 SwiGLU + Stage 3/scratch-cap N-band fallback: OK\n");
    }

    // Exercise Stage 0 shared in_signs dedup + ne=17..20 fused/tail partition + >512 async single-wave!
    {
        constexpr int H2 = 256, F2 = 256, NE2 = 20, NT2 = 6;
        auto base_u = make_v2_slot(3, F2, H2, true, 7001);
        const size_t u_b = base_u.size(), d_b = make_v2_slot(3, H2, F2, true, 7002).size();
        const size_t in_b = size_t(H2 >> 3);
        std::vector<std::vector<char>> exps2(static_cast<size_t>(NE2));
        for (int e = 0; e < NE2; ++e) {
            auto u = make_v2_slot(3, F2, H2, true, 7100u + uint32_t(e * 2));
            auto d = make_v2_slot(3, H2, F2, true, 7101u + uint32_t(e * 2));
            // Copy identical up in_signs across all experts to exercise Stage 0 shared-in_signs dedup.
            std::memcpy(u.data() + sizeof(FitqMat), base_u.data() + sizeof(FitqMat), in_b);
            exps2[size_t(e)].resize(u_b + d_b);
            std::memcpy(exps2[size_t(e)].data(), u.data(), u_b);
            std::memcpy(exps2[size_t(e)].data() + u_b, d.data(), d_b);
        }
        HostTierCpuLayerDesc d2{};
        d2.up_type = GGML_FITQ2_EXPS;
        d2.down_type = GGML_FITQ2_EXPS;
        d2.piece[2] = u_b;
        d2.piece[4] = d_b;
        d2.activation = HostTierMoeAct::ClampedReluSqr;
        d2.relu_clamp = kClamp;
        d2.ff = F2;
        std::mt19937 rng2(4242u);
        std::uniform_real_distribution<float> xd2(-0.7f, 0.7f);
        std::vector<float> x2(size_t(NT2) * size_t(H2));
        for (float & v : x2) v = xd2(rng2);

        HostTierCpuExec e1(H2, F2, 1), e16(H2, F2, 16);
        for (int ne : {4, 17, 20}) {
            for (bool uniform_nt : {false, true}) {
                std::vector<HostTierCpuAssignment> asgs2;
                for (int e = 0; e < ne; ++e) {
                    const int nt_e = uniform_nt ? 1 : (1 + (e % 4));  // exercises fused/wave+tail across uniform & 1..4 hetero
                    for (int k = 0; k < nt_e; ++k) {
                        asgs2.push_back({(e + k) % NT2, int(asgs2.size()), e, exps2[size_t(e)].data()});
                    }
                }
                std::vector<uint16_t> y1(asgs2.size() * size_t(H2), 0);
                std::vector<uint16_t> y16(asgs2.size() * size_t(H2), 0x1111u);
                e1.run(d2, x2.data(), NT2, asgs2.data(), int(asgs2.size()), y1.data());
                e16.run(d2, x2.data(), NT2, asgs2.data(), int(asgs2.size()), y16.data());
                if (!cpu::fitq2_cpu_fast()) {
                    check(y1 == y16, "scalar kernels: shared in_signs + ne=4/17/20 matches 1t bitwise");
                } else {
                    for (size_t i = 0; i < y1.size(); ++i) {
                        check(bf16_ulp_diff(y1[i], y16[i]) <= 1, "shared in_signs + ne=4/17/20 1t vs 16t <= 1 BF16 ULP");
                    }
                }
            }
        }
        // Explicitly exercise the !wave_balanced full-par_idx fallback (ne=18 on 16t with wave_max_nt >= 5
        // even for fast 2-mat fq3p5, plus non-descending order insertion-sort path).
        {
            std::vector<HostTierCpuAssignment> asgs_unbal;
            for (int e = 0; e < 18; ++e) {
                const int nt_e = (e == 0) ? 1 : ((e % 3 == 0) ? 6 : 5);
                for (int k = 0; k < nt_e; ++k) {
                    asgs_unbal.push_back({(e + k) % NT2, int(asgs_unbal.size()), e, exps2[size_t(e)].data()});
                }
            }
            std::vector<uint16_t> y1(asgs_unbal.size() * size_t(H2), 0u);
            std::vector<uint16_t> y16(asgs_unbal.size() * size_t(H2), 0x2222u);
            e1.run(d2, x2.data(), NT2, asgs_unbal.data(), int(asgs_unbal.size()), y1.data());
            e16.run(d2, x2.data(), NT2, asgs_unbal.data(), int(asgs_unbal.size()), y16.data());
            if (!cpu::fitq2_cpu_fast()) {
                check(y1 == y16, "scalar kernels: ne=18 wave_max_nt>=5 matches 1t bitwise");
            } else {
                check(max_bf16_ulp(y1, y16) <= 1, "ne=18 wave_max_nt>=5 full-par_idx fallback <= 1 BF16 ULP");
            }
        }

        // Wide-K (H=256, F=1024) cancellation-sensitive exact 1t == 4t == 16t (both rot_out=0 and rot_out=1).
        for (bool ro : {false, true}) {
            constexpr int Hw = 256, Fw = 1024;
            auto uw = make_v2_slot(3, Fw, Hw, ro, 8100u + uint32_t(ro)), dw = make_v2_slot(3, Hw, Fw, ro, 8102u + uint32_t(ro));
            std::vector<char> bw(uw.size() + dw.size());
            std::memcpy(bw.data(), uw.data(), uw.size());
            std::memcpy(bw.data() + uw.size(), dw.data(), dw.size());
            HostTierCpuLayerDesc dwide{};
            dwide.up_type = dwide.down_type = GGML_FITQ2_EXPS;
            dwide.piece[2] = uw.size();
            dwide.piece[4] = dw.size();
            dwide.activation = HostTierMoeAct::ClampedReluSqr;
            dwide.relu_clamp = kClamp;
            dwide.ff = Fw;
            std::vector<float> xw(static_cast<size_t>(Hw), 0.0f);
            for (int i = 0; i < Hw; ++i) xw[size_t(i)] = (i & 1) ? 1.5f : -1.4999f;
            HostTierCpuExec ew1(Hw, Fw, 1), ew4(Hw, Fw, 4), ew16(Hw, Fw, 16);
            HostTierCpuAssignment aw{0, 0, 0, bw.data()};
            std::vector<uint16_t> yw1(static_cast<size_t>(Hw), 0u), yw4(static_cast<size_t>(Hw), 1u), yw16(static_cast<size_t>(Hw), 2u);
            ew1.run(dwide, xw.data(), 1, &aw, 1, yw1.data());
            ew4.run(dwide, xw.data(), 1, &aw, 1, yw4.data());
            ew16.run(dwide, xw.data(), 1, &aw, 1, yw16.data());
            if (!cpu::fitq2_cpu_fast()) {
                check(yw1 == yw4 && yw1 == yw16, "scalar kernels: wide-K 1t==4t==16t bitwise");
            } else {
                for (int i = 0; i < Hw; ++i) {
                    const float f1 = bf2f(yw1[size_t(i)]), f4 = bf2f(yw4[size_t(i)]), f16 = bf2f(yw16[size_t(i)]);
                    const float tol = std::max(1e-3f, std::fabs(f1) * 0.01f);
                    check(std::fabs(f4 - f1) <= tol && std::fabs(f16 - f1) <= tol, "wide-K K-slice matches 1t within BF16 tolerance");
                }
            }
        }

        // SwiGLU shared gate+up in_signs AND one-sided shared up / distinct gate in_signs (1t == 4t bitwise).
        for (bool same_gu : {true, false}) {
            auto g0 = make_v2_slot(3, F2, H2, true, 8200), g1 = make_v2_slot(3, F2, H2, true, 8201);
            auto u0 = make_v2_slot(3, F2, H2, true, 8202), u1 = make_v2_slot(3, F2, H2, true, 8203);
            auto dn0 = make_v2_slot(3, H2, F2, true, 8204), dn1 = make_v2_slot(3, H2, F2, true, 8205);
            std::memcpy(u1.data() + sizeof(FitqMat), u0.data() + sizeof(FitqMat), in_b);
            if (same_gu) {
                std::memcpy(g0.data() + sizeof(FitqMat), u0.data() + sizeof(FitqMat), in_b);
                std::memcpy(g1.data() + sizeof(FitqMat), u0.data() + sizeof(FitqMat), in_b);
            } else {
                g1[sizeof(FitqMat)] = char(uint8_t(g0[sizeof(FitqMat)]) ^ 0xFFu);  // force distinct gate signs
            }
            std::vector<char> s0, s1;
            s0.insert(s0.end(), g0.begin(), g0.end()); s0.insert(s0.end(), u0.begin(), u0.end()); s0.insert(s0.end(), dn0.begin(), dn0.end());
            s1.insert(s1.end(), g1.begin(), g1.end()); s1.insert(s1.end(), u1.begin(), u1.end()); s1.insert(s1.end(), dn1.begin(), dn1.end());
            HostTierCpuLayerDesc dsw{};
            dsw.gate_type = dsw.up_type = dsw.down_type = GGML_FITQ2_EXPS;
            dsw.piece[0] = g0.size(); dsw.piece[2] = u0.size(); dsw.piece[4] = dn0.size();
            dsw.activation = HostTierMoeAct::SwiGLU;
            dsw.swiglu_limit = 7.0f;
            dsw.ff = F2;
            HostTierCpuExec es1(H2, F2, 1), es4(H2, F2, 4);
            HostTierCpuAssignment asw[3] = {{0, 0, 0, s0.data()}, {1, 1, 0, s0.data()}, {0, 2, 1, s1.data()}};
            std::vector<uint16_t> ys1(3u * size_t(H2)), ys4(3u * size_t(H2), 0x5555u);
            es1.run(dsw, x2.data(), NT2, asw, 3, ys1.data());
            es4.run(dsw, x2.data(), NT2, asw, 3, ys4.data());
            check(ys1 == ys4, "SwiGLU shared/one-sided in_signs 1t==4t bitwise");
        }

        // > kMaxAssign (512) async single-wave path (wave_cap == 0 for FITQ 2.0)
        constexpr int NT_BIG = 40;
        std::vector<uint16_t> xf_big(size_t(NT_BIG) * size_t(H2));
        for (size_t i = 0; i < xf_big.size(); ++i) xf_big[i] = f32_to_fp16(xd2(rng2));
        std::vector<float> xr_big(xf_big.size());
        HostTierCpuExec::f16_to_f32(xf_big.data(), xr_big.data(), xf_big.size());
        std::vector<HostTierCpuAssignment> asgs_big;
        for (int e = 0; e < 15; ++e) {
            for (int t = 0; t < NT_BIG; ++t) asgs_big.push_back({t, int(asgs_big.size()), e, exps2[size_t(e)].data()});
        }
        check(int(asgs_big.size()) == 600, "FITQ2 async single-wave test has 600 > 512 assignments");
        std::vector<uint16_t> y_big_a(asgs_big.size() * size_t(H2), 0x3333u);
        std::vector<uint16_t> y_big_b(asgs_big.size() * size_t(H2), 0x4444u);
        e16.start_async_f16(d2, xf_big.data(), NT_BIG, asgs_big, y_big_a.data());
        check(e16.wait_async() >= 0.0, "FITQ2 >512 async completes");
        e16.start_async_f16(d2, xf_big.data(), NT_BIG, asgs_big, y_big_b.data());
        (void)e16.wait_async();
        check(y_big_a == y_big_b, "FITQ2 >512 async is bit-deterministic");
        for (size_t idx : {size_t(0), size_t(39), size_t(40), size_t(511), size_t(512), size_t(599)}) {
            HostTierCpuAssignment solo = asgs_big[idx];
            solo.out_row = 0;
            std::vector<uint16_t> ys(size_t(H2), 0);
            e1.run(d2, xr_big.data(), NT_BIG, &solo, 1, ys.data());
            for (int c = 0; c < H2; ++c) {
                if (!cpu::fitq2_cpu_fast()) {
                    check(ys[size_t(c)] == y_big_a[idx * size_t(H2) + size_t(c)],
                          "scalar kernels: FITQ2 >512 async matches solo 1t ref bitwise");
                } else {
                    check(bf16_ulp_diff(ys[size_t(c)], y_big_a[idx * size_t(H2) + size_t(c)]) <= 1,
                          "FITQ2 >512 async matches solo 1t ref within <= 1 BF16 ULP");
                }
            }
        }
        // Sparse-token start_async_f16 compaction (W=2048 with only 4 active token IDs across 5 experts,
        // duplicate token refs, and non-contiguous out_row ordering): exact bitwise match vs synchronous run().
        {
            constexpr int NT_SP = 2048;
            std::vector<uint16_t> xf_sp(size_t(NT_SP) * size_t(H2));
            for (size_t i = 0; i < xf_sp.size(); ++i) xf_sp[i] = f32_to_fp16(xd2(rng2));
            std::vector<float> xr_sp(xf_sp.size());
            HostTierCpuExec::f16_to_f32(xf_sp.data(), xr_sp.data(), xf_sp.size());
            const int sparse_toks[4] = {3, 517, 1029, 2047};
            std::vector<HostTierCpuAssignment> asgs_sp;
            for (int e = 0; e < 5; ++e) {
                for (int k = 0; k < 3; ++k) {
                    const int tok = sparse_toks[(e + k) & 3];
                    const int out_row = (14 - int(asgs_sp.size()));  // reversed out_row order
                    asgs_sp.push_back({tok, out_row, e, exps2[size_t(e)].data()});
                }
            }
            std::vector<uint16_t> y_sp_sync(asgs_sp.size() * size_t(H2), 0x1234u);
            std::vector<uint16_t> y_sp_async(asgs_sp.size() * size_t(H2), 0x5678u);
            e16.run(d2, xr_sp.data(), NT_SP, asgs_sp.data(), int(asgs_sp.size()), y_sp_sync.data());
            e16.start_async_f16(d2, xf_sp.data(), NT_SP, asgs_sp, y_sp_async.data());
            check(e16.wait_async() >= 0.0, "sparse-token start_async_f16 completes");
            check(y_sp_async == y_sp_sync, "sparse-token start_async_f16 compaction matches sync run bitwise");
        }
        // Unit-test unified fitq2_plan_fused_experts() across thread counts, formats, and edge cases.
        check(cpu::fitq2_plan_fused_experts(6, 1, 1, 1, 16, true, 0) == 0, "f_blks <= 0 rejected");
        check(cpu::fitq2_plan_fused_experts(6, 1, 1, 1, 16, true, -1) == 0, "negative f_blks rejected");
        check(cpu::fitq2_plan_fused_experts(3, 1, 4, 4, 1, true, 56) == 3, "1t always runs all fused");
        check(cpu::fitq2_plan_fused_experts(1, 1, 1, 1, 2, true, 56) == 0, "ne=1 on 2t never runs single-threaded fused");
        check(cpu::fitq2_plan_fused_experts(2, 1, 4, 4, 4, true, 56) == 0, "ne=2 on 4t keeps 1-wave K-slice");
        check(cpu::fitq2_plan_fused_experts(3, 1, 4, 4, 4, true, 56) == 3, "ne=3 on 4t fast fq3p5 uses 1-wave fused");
        check(cpu::fitq2_plan_fused_experts(4, 1, 4, 4, 8, true, 56) == 0, "ne=4 on 8t keeps 1-wave K-slice");
        check(cpu::fitq2_plan_fused_experts(5, 1, 3, 3, 8, true, 56) == 5, "ne=5 on 8t max_nt=3 fast fq3p5 uses 1-wave fused");
        check(cpu::fitq2_plan_fused_experts(5, 1, 4, 4, 8, true, 56) == 0, "ne=5 on 8t max_nt=4 (< 3T/4) uses proportional par_idx");
        check(cpu::fitq2_plan_fused_experts(6, 1, 4, 4, 8, true, 56) == 6, "ne=6 on 8t max_nt=4 (>= 3T/4) uses 1-wave fused");
        check(cpu::fitq2_plan_fused_experts(8, 1, 3, 3, 16, true, 56) == 0, "ne=8 on 16t keeps 1-wave K-slice");
        check(cpu::fitq2_plan_fused_experts(9, 1, 3, 3, 16, true, 56) == 9, "ne=9 hetero max_nt=3 fast fq3p5 uses 1-wave fused");
        check(cpu::fitq2_plan_fused_experts(10, 1, 4, 4, 16, true, 56) == 0, "ne=10 hetero max_nt=4 (< 3T/4) uses proportional par_idx");
        check(cpu::fitq2_plan_fused_experts(12, 1, 4, 4, 16, true, 56) == 12, "ne=12 hetero max_nt=4 (>= 3T/4) uses 1-wave fused");
        check(cpu::fitq2_plan_fused_experts(9, 1, 5, 5, 16, true, 56) == 0, "ne=9 hetero max_nt=5 stays on par_idx");
        check(cpu::fitq2_plan_fused_experts(9, 1, 4, 4, 16, false, 56) == 0, "non-fq3p5/SwiGLU hetero stays on par_idx");
        check(cpu::fitq2_plan_fused_experts(12, 4, 4, 4, 16, false, 56) == 12, "balanced ne=12 m=4 stays fused for all formats");
        check(cpu::fitq2_plan_fused_experts(16, 1, 6, 6, 16, false, 56) == 16, "exact multiple ne=eff_threads runs all fused");
        check(cpu::fitq2_plan_fused_experts(18, 1, 4, 3, 16, true, 56) == 16, "ne=18 wave_max_nt<=4 splits 16 fused + 2 par");
        check(cpu::fitq2_plan_fused_experts(18, 1, 6, 5, 16, true, 56) == 0, "ne=18 wave_max_nt=5 runs full par_idx");
        check(cpu::fitq2_plan_fused_experts(24, 1, 4, 3, 16, true, 56) == 16, "ne=24 (rem=8 == T/2) keeps 16 fused + 8 par");
        check(cpu::fitq2_plan_fused_experts(25, 1, 4, 3, 16, true, 56) == 25, "ne=25 (rem=9 > T/2) fast fq3p5 runs all fused");
        check(cpu::fitq2_plan_fused_experts(17, 1, 3, 3, 32, true, 56) == 17, "ne=17 on 32t max_nt=3 fast fq3p5 uses 1-wave fused");
        check(cpu::fitq2_plan_fused_experts(24, 1, 4, 4, 32, true, 56) == 24, "ne=24 on 32t max_nt=4 (>= 3T/4) uses 1-wave fused");
        check(cpu::fitq2_plan_fused_experts(16, 1, 4, 4, 32, true, 56) == 0, "ne=16 on 32t keeps 1-wave K-slice");

        // Unit-test proportional chunk planner fitq2_plan_prop_chunks() across hetero, uniform, and edge cases.
        {
            std::vector<int> ch(12, 9);
            const int bad_nt[2] = {1, 0};
            check(cpu::fitq2_plan_prop_chunks(bad_nt, 2, 56, 16, 0, ch.data()) == 0 && ch[0] == 0 && ch[1] == 0,
                  "prop_chunks rejects nt<=0 and zeroes stale out_chunks");
            check(cpu::fitq2_plan_prop_chunks(nullptr, 2, 56, 16, 0, ch.data()) == 0, "prop_chunks rejects null nts");
            check(cpu::fitq2_plan_prop_chunks(bad_nt, 0, 56, 16, 0, ch.data()) == 0, "prop_chunks rejects ne<=0");
            check(cpu::fitq2_plan_prop_chunks(bad_nt, 2, 56, 16, 0, nullptr) == 0, "prop_chunks rejects null out");
            const int het10[10] = {4, 2, 1, 1, 1, 1, 1, 1, 1, 1};
            check(cpu::fitq2_plan_prop_chunks(het10, 10, 56, 16, 0, ch.data()) == 12, "het10 allocates 12 tasks");
            check(ch[0] == 2 && ch[1] == 2 && ch[2] == 1 && ch[9] == 1, "het10 splits only heavy experts [2,2,1x8]");
            check(cpu::fitq2_plan_prop_chunks(het10, 10, 56, 1, 0, ch.data()) == 10 && ch[0] == 1, "eff_threads=1 -> 1 each");
            check(cpu::fitq2_plan_prop_chunks(het10, 10, 56, 16, 1, ch.data()) == 10 && ch[0] == 1, "max_chunks=1 -> 1 each");
            check(cpu::fitq2_plan_prop_chunks(het10, 10, 56, 8, 0, ch.data()) == 20 && ch[0] == 2 && ch[9] == 2,
                  "ne>=eff_threads hetero delegates to uniform fitq2_pick_chunks");
            const int het12[12] = {3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1};
            check(cpu::fitq2_plan_prop_chunks(het12, 12, 56, 16, 0, ch.data()) == 15, "het12 allocates 15 tasks");
            check(ch[0] == 2 && ch[1] == 2 && ch[2] == 2 && ch[3] == 1 && ch[11] == 1, "het12 splits [2,2,2,1x9]");
            const int het8[8] = {3, 2, 1, 1, 1, 1, 1, 1};
            check(cpu::fitq2_plan_prop_chunks(het8, 8, 56, 16, 0, ch.data()) == 16, "het8 allocates 16 tasks");
            for (int i = 0; i < 8; ++i) check(ch[size_t(i)] == 2, "het8 assigns 2 chunks each");
            const int het7[7] = {4, 2, 1, 1, 1, 1, 1};
            const int t7 = cpu::fitq2_plan_prop_chunks(het7, 7, 56, 16, 0, ch.data());
            check(t7 == 16 && ch[0] == 3 && ch[1] == 3 && ch[6] == 2, "het7 splits [3,3,2x5]");
            const int unif4[4] = {1, 1, 1, 1};
            check(cpu::fitq2_plan_prop_chunks(unif4, 4, 56, 16, 0, ch.data()) == 16 && ch[0] == 4, "uniform ne=4 -> 4x4");
            check(cpu::fitq2_plan_prop_chunks(het7, 7, 56, 16, 2, ch.data()) <= 14 && ch[0] <= 2, "prop_chunks respects max_chunks");
            check(cpu::fitq2_plan_prop_chunks(het7, 7, 1, 16, 0, ch.data()) == 7 && ch[0] == 1, "n_units=1 -> 1 each");
            // Unsorted tie-break, ceil(n_units/c) plateau (n_units=5), sum(ch)==ret after rollback, and INT_MAX overflow safety.
            const int unsort[4] = {1, 4, 2, 1};
            const int tu = cpu::fitq2_plan_prop_chunks(unsort, 4, 5, 8, 0, ch.data());
            check(tu == ch[0] + ch[1] + ch[2] + ch[3] && tu <= 8 && ch[1] >= ch[2] && ch[2] >= ch[0],
                  "unsorted n_units=5 plateau respects task sum and priority");
            const int big_unif[2] = {std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
            check(cpu::fitq2_plan_prop_chunks(big_unif, 2, std::numeric_limits<int>::max(), 4, 4, ch.data()) >= 2,
                  "INT_MAX uniform nts/n_units does not overflow");
            const int big_het[2] = {4, 1};
            check(cpu::fitq2_plan_prop_chunks(big_het, 2, std::numeric_limits<int>::max(), 4, 4, ch.data()) == 4,
                  "INT_MAX hetero n_units does not overflow");
            // Direct fitq2_exec_experts rejects non-positive grp.nt cleanly even on reused scratch.
            cpu::Fitq2BandScratch sc_bad;
            sc_bad.chunks = {4, 4};
            int dummy_tok = 0, dummy_out = 0;
            cpu::Fitq2ExpertGroup bad_grp{};
            bad_grp.nt = 0; bad_grp.tok = &dummy_tok; bad_grp.out_row = &dummy_out;
            bool threw = false;
            try {
                cpu::fitq2_exec_experts(&bad_grp, 1, 1, 128, 128, false, 4, nullptr, nullptr, 0.f, nullptr, nullptr,
                                        sc_bad, [](int, const std::function<void(int)> &) {});
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            check(threw, "fitq2_exec_experts rejects grp.nt <= 0");
        }

        // Unit-test LPT K-slice planner fitq2_plan_lpt_kslice() across edge, uniform, hetero, and overflow cases.
        {
            std::vector<int> ch(12, 9);
            const int h2[2] = {4, 1};
            const int bad_nt[2] = {1, 0};
            check(cpu::fitq2_plan_lpt_kslice(bad_nt, 2, 40, 16, 16, ch.data()) == 0 && ch[0] == 0 && ch[1] == 0,
                  "lpt_kslice rejects nt<=0 and zeroes out_chunks");
            check(cpu::fitq2_plan_lpt_kslice(nullptr, 2, 40, 16, 16, ch.data()) == 0, "lpt_kslice rejects null nts");
            check(cpu::fitq2_plan_lpt_kslice(h2, 0, 40, 16, 16, ch.data()) == 0, "lpt_kslice rejects ne<=0");
            ch[0] = ch[1] = 9;
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 0, 16, 16, ch.data()) == 0 && ch[0] == 0 && ch[1] == 0,
                  "lpt_kslice rejects n_units<=0 and zeroes out_chunks");
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 16, 16, nullptr) == 0, "lpt_kslice rejects null out");

            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 0, 16, ch.data()) == 4 && ch[0] == 1 && ch[1] == 1,
                  "lpt_kslice eff_threads<=0 -> 1 each");
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 1, 16, ch.data()) == 4 && ch[0] == 1 && ch[1] == 1,
                  "lpt_kslice eff_threads=1 -> 1 each");
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 16, 1, ch.data()) == 4 && ch[0] == 1 && ch[1] == 1,
                  "lpt_kslice max_chunks=1 -> 1 each");
            const int t2 = cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 16, 0, ch.data());
            check(t2 == 2 * (ch[0] + ch[1]) && ch[0] > ch[1] && ch[1] >= 1 && t2 == 16,
                  "lpt_kslice ne=2 [4,1] balances 16 tasks proportionally");

            const int h3[3] = {5, 1, 1};
            const int t3 = cpu::fitq2_plan_lpt_kslice(h3, 3, 40, 16, 16, ch.data());
            check(t3 == 2 * (ch[0] + ch[1] + ch[2]) && ch[0] > ch[1] && ch[1] == ch[2] && t3 == 16,
                  "lpt_kslice ne=3 [5,1,1] splits heavy expert more than light experts in 16 tasks");

            const int h8[8] = {5, 3, 2, 1, 1, 1, 1, 1};
            const int t8 = cpu::fitq2_plan_lpt_kslice(h8, 8, 40, 16, 16, ch.data());
            int sum8 = 0;
            for (int i = 0; i < 8; ++i) sum8 += ch[size_t(i)];
            check(t8 == 2 * sum8 && t8 > 16 && ch[0] >= ch[1] && ch[1] >= ch[7] && ch[0] >= 2 && ch[7] == 1,
                  "lpt_kslice ne=8 [5,3,2,1x5] multi-wave splits heavy experts and keeps light experts unsplit");

            const int u4[4] = {2, 2, 2, 2};
            check(cpu::fitq2_plan_lpt_kslice(u4, 4, 40, 16, 16, ch.data()) == 16 && ch[0] == 2 && ch[3] == 2,
                  "lpt_kslice uniform ne=4 -> 2 each (16 tasks)");

            // Unsorted tie-break + ceil(n_units/c) plateau (n_units=5).
            const int unsort[4] = {1, 5, 2, 1};
            const int tu = cpu::fitq2_plan_lpt_kslice(unsort, 4, 5, 16, 0, ch.data());
            check(tu == 2 * (ch[0] + ch[1] + ch[2] + ch[3]) && ch[1] >= ch[2] && ch[2] >= ch[0],
                  "lpt_kslice unsorted n_units=5 preserves priority");

            // High thread counts (32, 64, INT_MAX) and INT_MAX nts/n_units overflow safety.
            const int h4[4] = {2, 2, 2, 1};
            const int t64 = cpu::fitq2_plan_lpt_kslice(h4, 4, 64, 64, 0, ch.data());
            check(t64 > 32 && t64 == 2 * (ch[0] + ch[1] + ch[2] + ch[3]),
                  "lpt_kslice scales past 32 threads on 64-core hosts");
            const int u1[1] = {1};
            check(cpu::fitq2_plan_lpt_kslice(u1, 1, 40, std::numeric_limits<int>::max(), 4, ch.data()) == 8 &&
                      ch[0] == 4,
                  "lpt_kslice eff_threads=INT_MAX clamps cleanly without narrowing overflow");
            const int big_h[2] = {std::numeric_limits<int>::max(), 1};
            const int tb = cpu::fitq2_plan_lpt_kslice(big_h, 2, std::numeric_limits<int>::max(), 16, 4, ch.data());
            check(tb == 2 * (ch[0] + ch[1]) && ch[0] <= 4 && ch[1] <= 4 && ch[0] >= ch[1],
                  "lpt_kslice INT_MAX nts/n_units does not overflow");
            std::vector<int> many_nts(200, 1);
            many_nts[0] = 4;
            std::vector<int> many_ch(200, 0);
            int sims = 99;
            const int tm = cpu::fitq2_plan_lpt_kslice(many_nts.data(), 200, 40, 16, 16, many_ch.data(), &sims);
            check(tm >= 400 && many_ch[0] >= 1 && many_ch[199] == many_ch[0] && sims == 0,
                  "lpt_kslice base_tasks >= cap falls back cleanly with 0 LPT sims");

            // Early-return / fallback paths all report 0 multi-wave LPT simulations.
            sims = 7;
            check(cpu::fitq2_plan_lpt_kslice(bad_nt, 2, 40, 16, 16, ch.data(), &sims) == 0 && sims == 0,
                  "lpt_kslice invalid input zeroes out_lpt_sims");
            sims = 7;
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 1, 16, ch.data(), &sims) == 4 && sims == 0,
                  "lpt_kslice eff_threads=1 reports 0 LPT sims");
            sims = 7;
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 16, 1, ch.data(), &sims) == 4 && sims == 0,
                  "lpt_kslice max_chunks=1 reports 0 LPT sims");
            sims = 7;
            check(cpu::fitq2_plan_lpt_kslice(u4, 4, 40, 16, 16, ch.data(), &sims) == 16 && sims == 0,
                  "lpt_kslice uniform fallback reports 0 LPT sims");
            sims = 7;
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 300, 10, ch.data(), &sims) == 40 &&
                      ch[0] == 10 && ch[1] == 10 && sims == 0,
                  "lpt_kslice eff_threads > 256 fallback reports 0 LPT sims");
            sims = 7;
            // th=2, ne=2: base_tasks=4, task_cap=5 -> no split fits (base_tasks + 2 > task_cap) -> 0 LPT sims.
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 2, 16, ch.data(), &sims) == 4 && sims == 0,
                  "lpt_kslice base_tasks + 2 > task_cap skips wasted baseline sim");

            // Independent brute-force min_element LPT oracle for exact plan parity on selected shapes.
            auto brute_lpt_plan = [](const std::vector<int> & nts, int n_units, int th, int max_chunks,
                                     std::vector<int> & out) {
                const int ne = int(nts.size());
                const int c_lim = (max_chunks > 0) ? std::min(n_units, max_chunks) : n_units;
                out.assign(size_t(ne), 1);
                const int cap = std::min(256, std::max((3 * th) / 2, ne * 2 + th / 2));
                auto wt = [](int nt) {
                    const int64_t full = int64_t(nt) / 6, rem = int64_t(nt) % 6;
                    int64_t w = full * int64_t(25 + 7 * 5);
                    if (rem > 0) w += int64_t(25) + int64_t(7) * (rem - 1);
                    return double(w) * 0.04;
                };
                std::vector<int> cand(size_t(ne), 1);
                double base_slots = 0.0;
                for (int nt : nts) base_slots += double(nt);
                auto eval = [&]() {
                    std::vector<double> tw;
                    double tot_slots = 0.0;
                    for (int i = 0; i < ne; ++i) {
                        const int c = cand[size_t(i)], q = n_units / c, rem = n_units % c;
                        const double wi = wt(nts[size_t(i)]);
                        tw.insert(tw.end(), size_t(2 * rem), wi * (double(q) + 1.0));
                        tw.insert(tw.end(), size_t(2 * (c - rem)), wi * double(q));
                        tot_slots += double(nts[size_t(i)]) * double(c);
                    }
                    std::sort(tw.begin(), tw.end(), std::greater<double>());
                    std::vector<double> loads(size_t(th), 0.0);
                    for (double w : tw) *std::min_element(loads.begin(), loads.end()) += w;
                    return (*std::max_element(loads.begin(), loads.end())) *
                           (1.0 + 0.06 * (tot_slots / base_slots - 1.0));
                };
                int tot = ne, best = ne;
                double best_c = eval();
                while ((tot + 1) * 2 <= cap) {
                    int worst = -1;
                    double worst_w = -1.0;
                    for (int i = 0; i < ne; ++i) {
                        if (cand[size_t(i)] >= c_lim) continue;
                        const double w = wt(nts[size_t(i)]) * double(1 + (n_units - 1) / cand[size_t(i)]);
                        if (worst < 0 || w > worst_w + 1e-9 ||
                            (std::fabs(w - worst_w) <= 1e-9 && nts[size_t(i)] > nts[size_t(worst)])) {
                            worst = i;
                            worst_w = w;
                        }
                    }
                    if (worst < 0) break;
                    ++cand[size_t(worst)];
                    ++tot;
                    const double c = eval();
                    if (c < best_c - 1e-6) {
                        best_c = c;
                        best = tot;
                        out = cand;
                    }
                }
                return best * 2;
            };

            auto check_plan_bounds = [&](const std::vector<int> & got_ch, int ne, int c_lim, int got_t) {
                int sum_c = 0;
                for (int i = 0; i < ne; ++i) {
                    check(got_ch[size_t(i)] >= 1 && got_ch[size_t(i)] <= c_lim, "lpt_kslice chunk in [1, c_lim]");
                    sum_c += got_ch[size_t(i)];
                }
                check(got_t == 2 * sum_c, "lpt_kslice returned task count matches 2 * sum(out_chunks)");
            };

            std::vector<int> heavy16(33, 1);
            for (int i = 0; i < 16; ++i) heavy16[size_t(i)] = 7;
            const std::vector<std::vector<int>> parity_shapes = {
                {4, 1},
                {5, 3, 2, 1, 1, 1, 1, 1},
                {6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1},
                {6, 6, 6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1},
                heavy16,
            };
            std::vector<int> got_ch(64, 0), ref_ch;
            for (int th : {16, 32, 64, 128}) {
                for (const auto & nts : parity_shapes) {
                    const int ne = int(nts.size());
                    int n_sims = -1;
                    const int got_t = cpu::fitq2_plan_lpt_kslice(nts.data(), ne, 40, th, 0, got_ch.data(), &n_sims);
                    check_plan_bounds(got_ch, ne, 40, got_t);
                    check(n_sims >= 0 && n_sims <= cpu::kFitq2MaxLptSims, "lpt_kslice respects kFitq2MaxLptSims");
                    const int ref_t = brute_lpt_plan(nts, 40, th, 0, ref_ch);
                    check(got_t == ref_t && std::equal(ref_ch.begin(), ref_ch.end(), got_ch.begin()),
                          "lpt_kslice matches brute-force LPT plan on selected shapes");
                }
            }

            // Explicit sim-count checks: single-wave fast path (0 sims), plateau skip (<=2 sims on 16x7+17x1 @ 64t),
            // multi-wave active count (>0), odd th (m=1 single-element heap), n_units%c!=0 (41), and c_lim<n_units (8).
            int s0 = -1, s_mw = -1, s_plat = -1;
            check(cpu::fitq2_plan_lpt_kslice(h2, 2, 40, 128, 0, got_ch.data(), &s0) == 120 && s0 == 0,
                  "lpt_kslice single-wave + lower-bound pruning runs 0 multi-wave sims on [4,1] @ 128t");
            check(cpu::fitq2_plan_lpt_kslice(h8, 8, 41, 16, 0, got_ch.data(), &s_mw) ==
                      brute_lpt_plan({5, 3, 2, 1, 1, 1, 1, 1}, 41, 16, 0, ref_ch) &&
                      std::equal(ref_ch.begin(), ref_ch.end(), got_ch.begin()) && s_mw > 0,
                  "lpt_kslice non-zero remainder (n_units=41) matches brute-force and counts multi-wave sims");
            check(cpu::fitq2_plan_lpt_kslice(heavy16.data(), 33, 40, 64, 0, got_ch.data(), &s_plat) == 98 &&
                      s_plat > 0 && s_plat <= 4,
                  "lpt_kslice plateau-skip finds exact 98-task plan on 16x7+17x1 @ 64t without burning cap");
            for (int odd_th : {15, 17}) {
                int s_odd = -1;
                const int got_t = cpu::fitq2_plan_lpt_kslice(h8, 8, 40, odd_th, 8, got_ch.data(), &s_odd);
                const int ref_t = brute_lpt_plan({5, 3, 2, 1, 1, 1, 1, 1}, 40, odd_th, 8, ref_ch);
                check_plan_bounds(got_ch, 8, 8, got_t);
                check(got_t == ref_t && std::equal(ref_ch.begin(), ref_ch.end(), got_ch.begin()) &&
                          s_odd > 0 && s_odd <= cpu::kFitq2MaxLptSims,
                      "lpt_kslice odd th (m=1 heap) + max_chunks<n_units matches brute-force LPT");
            }
            // Dedicated cap-saturating shape: 64 experts (8x6, 8x3, 48x1). Exact parity at th=16,32 where
            // search finishes within cap; saturates kFitq2MaxLptSims cleanly at th=64,128.
            std::vector<int> exp64(64, 1);
            for (int i = 0; i < 8; ++i) exp64[size_t(i)] = 6;
            for (int i = 8; i < 16; ++i) exp64[size_t(i)] = 3;
            for (int th : {16, 32, 64, 128}) {
                int s64 = -1;
                const int got_t = cpu::fitq2_plan_lpt_kslice(exp64.data(), 64, 40, th, 0, got_ch.data(), &s64);
                check_plan_bounds(got_ch, 64, 40, got_t);
                check(s64 >= 1 && s64 <= cpu::kFitq2MaxLptSims, "lpt_kslice 64-expert cap respected");
                if (th <= 32) {
                    const int ref_t = brute_lpt_plan(exp64, 40, th, 0, ref_ch);
                    check(got_t == ref_t && std::equal(ref_ch.begin(), ref_ch.end(), got_ch.begin()),
                          "lpt_kslice 64-expert matches brute-force at th<=32");
                } else {
                    check(s64 == cpu::kFitq2MaxLptSims, "lpt_kslice 64-expert exercises kFitq2MaxLptSims cap");
                }
            }
        }

        // Exercise wrap-around prefetch (kPfDist=10) and 4-tile (< 16) tail sub-blocks across M=1..6 for both
        // tb <= 48 (fq1p5) and tb > 48 (fq3p5/fq5/fq6):
        // rt_hi=228 (224+4) for M=1,2, rt_hi=196 (2*96+4) for M=3,4, and rt_hi=132 (2*64+4) for M=5,6,
        // completing the final 128-row band with [rt_hi, rt_hi+4) so every row is verified bitwise.
        {
            constexpr int Rw = 3712, Cw = 256;
            for (uint8_t code : {kFitqCodeFq1p5, uint8_t(3), uint8_t(5), uint8_t(kFitqCodeFq6)}) {
                const auto slot = make_v2_slot(code, Rw, Cw, true, 9500u + code);
                cpu::Fitq2SlotView w{};
                check(cpu::fitq2_slot_parse(slot.data(), slot.size(), Rw, Cw, w), "parse 3712x256 slot");
                // Also verify valid_slot_view rejects corrupted tile_bytes.
                cpu::Fitq2SlotView bad_w = w;
                bad_w.tile_bytes += 16u;
                std::vector<float> dummy(size_t(Rw), 7.5f);
                float * dp0 = dummy.data();
                cpu::fitq2_matmul_bands(bad_w, nullptr, 1, 0, 1, &dp0);
                check(dummy[0] == 7.5f, "corrupted tile_bytes rejected without modifying output");

                std::vector<float> xw(6u * size_t(Cw));
                for (size_t i = 0; i < xw.size(); ++i) xw[i] = std::cos(float(i) * 0.017f) * 0.5f;
                std::vector<cpu::Fitq2ActBlock> acts(6u * size_t(Cw >> 7));
                cpu::fitq2_quantize_rows(xw.data(), nullptr, 6, Cw, w.in_signs, acts.data());
                for (int m : {1, 2, 3, 4, 5, 6}) {
                    const int rt_hi = (m <= 2) ? 228 : (m <= 4) ? 196 : 132;  // 4-tile < 16 tail past kRtBlk
                    const int rt_end = rt_hi + 4;                             // completes the final 128-row band
                    const int n_bands = rt_end >> 3;
                    std::vector<std::vector<float>> y_fast(size_t(m), std::vector<float>(size_t(rt_end) * 16u, -1.f));
                    std::vector<std::vector<float>> y_full(size_t(m), std::vector<float>(size_t(Rw), -2.f));
                    std::vector<float *> pf(static_cast<size_t>(m)), pf_tail(static_cast<size_t>(m)),
                        ps(static_cast<size_t>(m));
                    for (int t = 0; t < m; ++t) {
                        pf[size_t(t)] = y_fast[size_t(t)].data();
                        pf_tail[size_t(t)] = y_fast[size_t(t)].data() + size_t(rt_hi) * 16u;
                        ps[size_t(t)] = y_full[size_t(t)].data();
                    }
                    cpu::fitq2_matmul_tiles(w, acts.data(), m, 0, rt_hi, pf.data());
                    cpu::fitq2_matmul_tiles(w, acts.data(), m, rt_hi, rt_end, pf_tail.data());
                    cpu::fitq2_matmul_bands_scalar(w, acts.data(), m, 0, Rw >> 7, ps.data());
                    for (int t = 0; t < m; ++t) {
                        for (int b = 0; b < n_bands; ++b) {
                            cpu::fitq2_finalize_band(w, b, y_fast[size_t(t)].data() + size_t(b) * 128u);
                        }
                        for (int r = 0; r < n_bands * 128; ++r) {
                            check(y_fast[size_t(t)][size_t(r)] == y_full[size_t(t)][size_t(r)],
                                  "rows=3712 narrow 4-tile tail past kRtBlk matches scalar bitwise");
                        }
                    }
                }
            }
        }

        // Helper for 2-matrix ClampedReluSqr (gate_code==0) or 3-matrix SwiGLU (gate_code!=0) FITQ 2.0 fixtures.
        auto make_fitq2_layer = [&](int ne, int H_l, int F_l, uint8_t up_code, uint8_t dn_code, uint32_t seed0,
                                    std::vector<std::vector<char>> & out_exps, uint8_t gate_code = 0,
                                    bool rot_out = true) -> HostTierCpuLayerDesc {
            out_exps.resize(size_t(ne));
            size_t g_b = 0, u_b = 0, d_b = 0;
            for (int e = 0; e < ne; ++e) {
                std::vector<char> g;
                if (gate_code) {
                    g = make_v2_slot(gate_code, F_l, H_l, rot_out, seed0 + uint32_t(e * 3));
                    g_b = g.size();
                }
                auto u = make_v2_slot(up_code, F_l, H_l, rot_out, seed0 + uint32_t(e * 3 + 1));
                auto d = make_v2_slot(dn_code, H_l, F_l, rot_out, seed0 + uint32_t(e * 3 + 2));
                u_b = u.size();
                d_b = d.size();
                out_exps[size_t(e)].resize(g_b + u_b + d_b);
                if (gate_code) std::memcpy(out_exps[size_t(e)].data(), g.data(), g_b);
                std::memcpy(out_exps[size_t(e)].data() + g_b, u.data(), u_b);
                std::memcpy(out_exps[size_t(e)].data() + g_b + u_b, d.data(), d_b);
            }
            HostTierCpuLayerDesc dl{};
            dl.gate_type = gate_code ? GGML_FITQ2_EXPS : 0u;
            dl.up_type = dl.down_type = GGML_FITQ2_EXPS;
            dl.piece[0] = g_b;
            dl.piece[2] = u_b;
            dl.piece[4] = d_b;
            dl.activation = gate_code ? HostTierMoeAct::SwiGLU : HostTierMoeAct::ClampedReluSqr;
            dl.swiglu_limit = 7.0f;
            dl.relu_clamp = kClamp;
            dl.ff = F_l;
            return dl;
        };

        // Exercise heterogeneous proportional par_idx (ne=10 max_nt=4), 1-wave fused (ne=10 max_nt=3, ne=12),
        // tail-fused (ne=26), and wave_balanced (ne=18) on 16t with H=1536 + mixed fq5/fq6 non-fq3p5 path!
        {
            constexpr int Hh = 1536, Fh = 256, NEh = 26, NTh = 4;
            std::vector<std::vector<char>> hexps, hexps_u8;
            const auto dh = make_fitq2_layer(NEh, Hh, Fh, 3, 3, 9000u, hexps);
            const auto dh_u8 = make_fitq2_layer(18, Hh, Fh, 5, kFitqCodeFq6, 9200u, hexps_u8);
            std::vector<float> xh(size_t(NTh) * size_t(Hh));
            for (size_t i = 0; i < xh.size(); ++i) xh[i] = std::sin(float(i) * 0.011f) * 0.45f;
            HostTierCpuExec eh1(Hh, Fh, 1), eh16(Hh, Fh, 16);
            const std::vector<std::pair<std::vector<int>, bool>> cases = {
                {{4, 2, 1, 1, 1, 1, 1, 1, 1, 1}, false},                                                  // ne=10 max_nt=4 prop par_idx
                {{3, 2, 1, 1, 1, 1, 1, 1, 1, 1}, true},                                                   // ne=10 max_nt=3 fused
                {{3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1}, true},                                             // ne=12 fused
                {{4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false},                          // ne=18 wave+tail
                {{4, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, true},  // ne=26 tail_fused
            };
            for (const auto & [nts, expect_bitwise_avx2] : cases) {
                std::vector<HostTierCpuAssignment> ha;
                for (size_t e = 0; e < nts.size(); ++e) {
                    for (int k = 0; k < nts[e]; ++k) {
                        ha.push_back({k % NTh, int(ha.size()), int(e), hexps[e].data()});
                    }
                }
                std::vector<uint16_t> y1(ha.size() * size_t(Hh), 0u), y16a(ha.size() * size_t(Hh), 1u),
                    y16b(ha.size() * size_t(Hh), 2u);
                eh1.run(dh, xh.data(), NTh, ha.data(), int(ha.size()), y1.data());
                eh16.run(dh, xh.data(), NTh, ha.data(), int(ha.size()), y16a.data());
                eh16.run(dh, xh.data(), NTh, ha.data(), int(ha.size()), y16b.data());
                check(y16a == y16b, "hetero ne=10/12/18/26 is bit-deterministic");
                if (!cpu::fitq2_cpu_fast() || expect_bitwise_avx2) {
                    check(y1 == y16a, "hetero 1-wave/tail fused or scalar row-split (H=1536, M=1..4) matches 1t bitwise");
                } else {
                    check(max_bf16_ulp(y1, y16a) <= 1, "hetero wave+tail matches 1t within <= 1 BF16 ULP");
                }
            }
            // Mixed fq5-up + fq6-down (all_fq3p5 == false) at ne=10 and ne=18 on 16t.
            for (int ne_u8 : {10, 18}) {
                std::vector<HostTierCpuAssignment> ha;
                for (int e = 0; e < ne_u8; ++e) {
                    const int nt_e = (e < 2) ? 4 : ((e < 5) ? 2 : 1);
                    for (int k = 0; k < nt_e; ++k) ha.push_back({k % NTh, int(ha.size()), e, hexps_u8[size_t(e)].data()});
                }
                std::vector<uint16_t> y1(ha.size() * size_t(Hh), 0u), y16(ha.size() * size_t(Hh), 1u);
                eh1.run(dh_u8, xh.data(), NTh, ha.data(), int(ha.size()), y1.data());
                eh16.run(dh_u8, xh.data(), NTh, ha.data(), int(ha.size()), y16.data());
                if (!cpu::fitq2_cpu_fast()) {
                    check(y1 == y16, "scalar kernels: mixed fq5/fq6 ne=10/18 on 16t matches 1t bitwise");
                } else {
                    check(max_bf16_ulp(y1, y16) <= 1, "mixed fq5/fq6 ne=10/18 on 16t matches 1t <= 1 BF16 ULP");
                }
            }
        }

        // Wide-F (F=3584 -> f_blks=28 >= 2*14): explicitly exercise 2D (ks_k x ks_n) Stage 1 up (ne=1, both
        // ClampedReluSqr and SwiGLU) and proportional 1D N-band up + ns==1 direct bypass on Stage 3 down
        // (het10 {4, 2, 1x8} on 16t: unsplit e=2..9 must match 1t BITWISE, split e=0..1 <= 1 BF16 ULP).
        {
            constexpr int Hw2 = 512, Fw2 = 3584, NEw2 = 10, NTw2 = 4;
            std::vector<std::vector<char>> wexps;
            const auto dw2 = make_fitq2_layer(NEw2, Hw2, Fw2, 3, 3, 9600u, wexps);
            const size_t wu_b = dw2.piece[2], wd_b = dw2.piece[4];
            std::vector<float> xw2(size_t(NTw2) * size_t(Hw2));
            for (size_t i = 0; i < xw2.size(); ++i) xw2[i] = std::sin(float(i) * 0.019f) * 0.4f;
            HostTierCpuExec ew1(Hw2, Fw2, 1), ew8(Hw2, Fw2, 8), ew16(Hw2, Fw2, 16);

            // 1) ne=1 on 8t (ks_k=4, ks_n=2): ClampedReluSqr and SwiGLU
            HostTierCpuAssignment a1[2] = {{0, 0, 0, wexps[0].data()}, {1, 1, 0, wexps[0].data()}};
            std::vector<uint16_t> y1_1(2u * size_t(Hw2)), y8_1a(2u * size_t(Hw2), 1u), y8_1b(2u * size_t(Hw2), 2u);
            ew1.run(dw2, xw2.data(), NTw2, a1, 2, y1_1.data());
            ew8.run(dw2, xw2.data(), NTw2, a1, 2, y8_1a.data());
            ew8.run(dw2, xw2.data(), NTw2, a1, 2, y8_1b.data());
            check(y8_1a == y8_1b, "wide-F 2D (ks_k x ks_n) ClampedReluSqr is bit-deterministic");
            if (!cpu::fitq2_cpu_fast()) check(y1_1 == y8_1a, "scalar wide-F ne=1 matches 1t bitwise");
            else check(max_bf16_ulp(y1_1, y8_1a) <= 1, "wide-F 2D (ks_k x ks_n) ClampedReluSqr <= 1 BF16 ULP");

            auto gsw = make_v2_slot(3, Fw2, Hw2, true, 9700u);
            std::vector<char> sw_blk(gsw.size() + wu_b + wd_b);
            std::memcpy(sw_blk.data(), gsw.data(), gsw.size());
            std::memcpy(sw_blk.data() + gsw.size(), wexps[0].data(), wu_b + wd_b);
            HostTierCpuLayerDesc dsw2 = dw2;
            dsw2.gate_type = GGML_FITQ2_EXPS;
            dsw2.piece[0] = gsw.size();
            dsw2.activation = HostTierMoeAct::SwiGLU;
            dsw2.swiglu_limit = 7.0f;
            HostTierCpuAssignment a1s[2] = {{0, 0, 0, sw_blk.data()}, {2, 1, 0, sw_blk.data()}};
            ew1.run(dsw2, xw2.data(), NTw2, a1s, 2, y1_1.data());
            ew8.run(dsw2, xw2.data(), NTw2, a1s, 2, y8_1a.data());
            if (!cpu::fitq2_cpu_fast()) check(y1_1 == y8_1a, "scalar wide-F SwiGLU ne=1 matches 1t bitwise");
            else check(max_bf16_ulp(y1_1, y8_1a) <= 1, "wide-F 2D (ks_k x ks_n) SwiGLU <= 1 BF16 ULP");

            // 2) het10 {4, 2, 1x8} on 16t: proportional 1D N-band up + direct ns==1 bypass on down
            const int het10_nts[10] = {4, 2, 1, 1, 1, 1, 1, 1, 1, 1};
            std::vector<HostTierCpuAssignment> ah;
            for (int e = 0; e < 10; ++e) {
                for (int k = 0; k < het10_nts[e]; ++k) ah.push_back({k % NTw2, int(ah.size()), e, wexps[size_t(e)].data()});
            }
            std::vector<uint16_t> yh1(ah.size() * size_t(Hw2)), yh16a(ah.size() * size_t(Hw2), 1u),
                yh16b(ah.size() * size_t(Hw2), 2u);
            ew1.run(dw2, xw2.data(), NTw2, ah.data(), int(ah.size()), yh1.data());
            ew16.run(dw2, xw2.data(), NTw2, ah.data(), int(ah.size()), yh16a.data());
            ew16.run(dw2, xw2.data(), NTw2, ah.data(), int(ah.size()), yh16b.data());
            check(yh16a == yh16b, "wide-F het10 proportional par_idx is bit-deterministic");
            if (!cpu::fitq2_cpu_fast()) check(yh1 == yh16a, "scalar wide-F het10 matches 1t bitwise");
            else check(max_bf16_ulp(yh1, yh16a) <= 1, "wide-F het10 split experts <= 1 BF16 ULP");
            // Rows 6..13 belong to unsplit experts e=2..9 (up_chunks==1 && dn_chunks==1): exact bitwise match vs 1t!
            const size_t unsplit_off = 6u * size_t(Hw2);
            check(std::memcmp(yh1.data() + unsplit_off, yh16a.data() + unsplit_off,
                              8u * size_t(Hw2) * sizeof(uint16_t)) == 0,
                  "wide-F het10 unsplit experts (ns==1 bypass) match 1t bitwise");
        }

        // Wide-F 2-mat fused single-dispatch (F=5632 -> f_blks=44 >= 3*14): exercises shared_u==true,
        // min_band=7 (ne=1), min_band=14 (ne=2..5), hetero M>kFitq2SubM in both ns>1 and ns==1, all-unsplit
        // [1,1,1], fused+par composition (grp.off!=poff), parallel reduce_split_down (work>=256), non-shared
        // in_signs + rot_out=0, and split_slots > kMaxKSliceRowSlots fallback.
        {
            constexpr int Hwf = 256, Fwf = 5632, NEwf = 5, NTwf = 64;
            std::vector<std::vector<char>> fexps;
            const auto dwf = make_fitq2_layer(NEwf, Hwf, Fwf, 3, 3, 9720u, fexps);
            for (int e = 1; e < NEwf; ++e)
                std::memcpy(fexps[size_t(e)].data() + sizeof(FitqMat),
                            fexps[0].data() + sizeof(FitqMat), size_t(Hwf >> 3));
            std::vector<float> xwf(size_t(NTwf) * size_t(Hwf));
            for (size_t i = 0; i < xwf.size(); ++i) xwf[i] = std::sin(float(i) * 0.017f) * 0.35f;
            HostTierCpuExec ef1(Hwf, Fwf, 1), ef4(Hwf, Fwf, 4), ef16(Hwf, Fwf, 16);
            auto check_wf = [&](HostTierCpuExec & em, const HostTierCpuLayerDesc & d,
                                const std::vector<std::vector<char>> & exps, const std::vector<int> & nts,
                                const char * tag, int bitwise_tail = 0) {
                std::vector<HostTierCpuAssignment> a;
                for (size_t e = 0; e < nts.size(); ++e) {
                    for (int k = 0; k < nts[e]; ++k)
                        a.push_back({k % NTwf, int(a.size()), int(e), exps[e].data()});
                }
                std::vector<uint16_t> y1(a.size() * size_t(Hwf), 0u), ya(a.size() * size_t(Hwf), 1u),
                    yb(a.size() * size_t(Hwf), 2u);
                ef1.run(d, xwf.data(), NTwf, a.data(), int(a.size()), y1.data());
                em.run(d, xwf.data(), NTwf, a.data(), int(a.size()), ya.data());
                em.run(d, xwf.data(), NTwf, a.data(), int(a.size()), yb.data());
                check(ya == yb, std::string(tag) + " is bit-deterministic");
                if (!cpu::fitq2_cpu_fast()) check(y1 == ya, std::string(tag) + " scalar matches 1t bitwise");
                else check(max_bf16_ulp(y1, ya) <= 1, std::string(tag) + " matches 1t <= 1 BF16 ULP");
                if (bitwise_tail > 0) {
                    const size_t off = (a.size() - size_t(bitwise_tail)) * size_t(Hwf);
                    check(std::memcmp(y1.data() + off, ya.data() + off,
                                      size_t(bitwise_tail) * size_t(Hwf) * sizeof(uint16_t)) == 0,
                          std::string(tag) + " unsplit ns==1 experts match 1t bitwise");
                }
            };
            check_wf(ef16, dwf, fexps, {1}, "fused wide-F ne=1");
            check_wf(ef16, dwf, fexps, {2, 1}, "fused wide-F ne=2");
            check_wf(ef16, dwf, fexps, {7, 2, 1}, "fused wide-F ne=3 M=7>SubM", 1);
            check_wf(ef16, dwf, fexps, {3, 2, 1, 1, 1}, "fused wide-F ne=5 hetero");
            check_wf(ef4, dwf, fexps, {12, 7, 1}, "fused wide-F 4t mixed ns>1/ns==1 M>SubM", 8);
            check_wf(ef4, dwf, fexps, {7, 7, 1}, "fused wide-F 4t all-unsplit", 15);
            check_wf(ef4, dwf, fexps, {1, 1, 1, 1, 5}, "fused wide-F 4t fused+par");
            check_wf(ef16, dwf, fexps, {16, 16, 16}, "fused wide-F 16t parallel reduction");
            check_wf(ef16, dwf, fexps, {64, 64, 64}, "fused wide-F split_slots>512 fallback");

            // Non-shared in_signs + unrotated down (rot_out=0) inside fused path.
            std::vector<std::vector<char>> uexps;
            const auto duwf = make_fitq2_layer(2, Hwf, Fwf, 3, 3, 9760u, uexps, 0, /*rot_out=*/false);
            uexps[1][sizeof(FitqMat)] ^= char(0x5A);  // force shared_u == false
            check_wf(ef16, duwf, uexps, {3, 1}, "fused wide-F non-shared in_signs rot_out=0");
        }

        // Wide-H SwiGLU (DS41-proportioned H=2048 -> h_blks=16, F=1152 -> f_blks=9):
        // exercises uniform split_gu (ne=1..8 including ne=8 == eff_threads/2), proportional hetero Stage 1
        // prop_gu (M=5,7 crossing k0>0 + mixed ck==1 / ck>1 with bitwise check on unsplit light expert).
        {
            constexpr int Hd = 2048, Fd = 1152, NEd = 8, NTd = 7;
            std::vector<std::vector<char>> dexps;
            const auto dds = make_fitq2_layer(NEd, Hd, Fd, kFitqCodeFq3, kFitqCodeFq3p5, 9800u, dexps, kFitqCodeFq2p5);
            std::vector<float> xd(size_t(NTd) * size_t(Hd));
            for (size_t i = 0; i < xd.size(); ++i) xd[i] = std::cos(float(i) * 0.013f) * 0.4f;
            HostTierCpuExec ed1(Hd, Fd, 1), ed16(Hd, Fd, 16);
            auto check_sw = [&](const std::vector<HostTierCpuAssignment> & ad, const char * tag, int bitwise_tail = 0) {
                std::vector<uint16_t> y1(ad.size() * size_t(Hd), 0u), y16a(ad.size() * size_t(Hd), 1u),
                    y16b(ad.size() * size_t(Hd), 2u);
                ed1.run(dds, xd.data(), NTd, ad.data(), int(ad.size()), y1.data());
                ed16.run(dds, xd.data(), NTd, ad.data(), int(ad.size()), y16a.data());
                ed16.run(dds, xd.data(), NTd, ad.data(), int(ad.size()), y16b.data());
                check(y16a == y16b, std::string(tag) + " 16t is bit-deterministic");
                if (!cpu::fitq2_cpu_fast()) {
                    check(y1 == y16a, std::string(tag) + " scalar matches 1t bitwise");
                } else {
                    check(max_bf16_ulp(y1, y16a) <= 1, std::string(tag) + " matches 1t <= 1 BF16 ULP");
                }
                if (bitwise_tail > 0) {
                    const size_t off = (ad.size() - size_t(bitwise_tail)) * size_t(Hd);
                    check(std::memcmp(y1.data() + off, y16a.data() + off,
                                      size_t(bitwise_tail) * size_t(Hd) * sizeof(uint16_t)) == 0,
                          std::string(tag) + " unsplit light experts (ck==1 && ns==1) match 1t bitwise");
                }
            };
            for (int ne_d : {1, 2, 3, 4, 5, 6, 8}) {
                std::vector<HostTierCpuAssignment> ad;
                for (int e = 0; e < ne_d; ++e) ad.push_back({e % NTd, e, e, dexps[size_t(e)].data()});
                check_sw(ad, "DS41-shaped wide-H SwiGLU");
            }
            const std::vector<std::pair<std::vector<int>, int>> het_sw = {
                {{5, 1, 1}, 0},                         // 1-wave prop_gu (16 tasks)
                {{7, 2, 1, 1}, 0},                      // M=7 crosses k0+=kFitq2SubM inside prop_gu + Stage 3
                {{5, 3, 2, 1, 1, 1, 1, 1}, 5},          // multi-wave prop_gu; 5 light experts have ck==1 && ns==1
            };
            for (const auto & [nts, tail_unsplit] : het_sw) {
                std::vector<HostTierCpuAssignment> ad;
                for (size_t e = 0; e < nts.size(); ++e) {
                    for (int k = 0; k < nts[e]; ++k)
                        ad.push_back({k % NTd, int(ad.size()), int(e), dexps[e].data()});
                }
                check_sw(ad, "DS41 hetero SwiGLU prop_gu", tail_unsplit);
            }
        }
        // Hetero SwiGLU scratch-cap fallbacks:
        // 1) par_flat <= 256 but sum(nt_i * prop_chunks[i]) > 256 -> prop_gu !fits -> uniform split_gu (ks_k=1)
        // 2) par_flat > 256 -> skips K-slice -> clean N-band fallback (matches 1t BITWISE!)
        {
            constexpr int Hsc = 512, Fsc = 512, NEsc = 5, NTsc = 64;
            std::vector<std::vector<char>> sc_exps;
            const auto dsc_sw = make_fitq2_layer(NEsc, Hsc, Fsc, kFitqCodeFq3, kFitqCodeFq3, 9900u, sc_exps, kFitqCodeFq2p5);
            std::vector<float> xsc(size_t(NTsc) * size_t(Hsc));
            for (size_t i = 0; i < xsc.size(); ++i) xsc[i] = std::sin(float(i) * 0.011f) * 0.35f;
            HostTierCpuExec esc1(Hsc, Fsc, 1), esc16(Hsc, Fsc, 16);
            auto run_sc = [&](const std::vector<int> & nts, bool expect_bitwise, const char * tag) {
                std::vector<HostTierCpuAssignment> asc_sw;
                for (size_t e = 0; e < nts.size(); ++e) {
                    for (int k = 0; k < nts[e]; ++k)
                        asc_sw.push_back({k, int(asc_sw.size()), int(e), sc_exps[e].data()});
                }
                std::vector<uint16_t> y1(asc_sw.size() * size_t(Hsc), 0u), y16(asc_sw.size() * size_t(Hsc), 0x3333u);
                esc1.run(dsc_sw, xsc.data(), NTsc, asc_sw.data(), int(asc_sw.size()), y1.data());
                esc16.run(dsc_sw, xsc.data(), NTsc, asc_sw.data(), int(asc_sw.size()), y16.data());
                if (expect_bitwise || !cpu::fitq2_cpu_fast()) check(y1 == y16, std::string(tag) + " matches 1t bitwise");
                else check(max_bf16_ulp(y1, y16) <= 1, std::string(tag) + " matches 1t <= 1 BF16 ULP");
            };
            run_sc({64, 60, 56, 52}, false, "hetero SwiGLU prop_gu !fits -> uniform split_gu");
            run_sc({64, 60, 56, 52, 48}, true, "hetero SwiGLU par_flat>256 N-band fallback");
        }
        std::printf("  shared in_signs + wide-K/F + ne=10/12/17/18/20/26 prop/fused + >512/sparse async: OK\n");
    }
}

void bench_422b_expert_latency() {
    // Realistic NemoChonk-422B fq3p5 expert (L=1536, F=7168 -> ~9.67 MB total): L3-hot + cold-RAM calibrate().
    constexpr int H = 1536, F = 7168;
    const size_t u_b = make_v2_slot(3, F, H, true, 777).size();
    const size_t d_b = make_v2_slot(3, H, F, true, 778).size();
    std::vector<char> blk(u_b + d_b, 0);
    cpu::fitq2_seed_cal_slot(blk.data(), u_b, F, H, 1);
    cpu::fitq2_seed_cal_slot(blk.data() + u_b, d_b, H, F, 2);

    HostTierCpuLayerDesc desc{};
    desc.up_type = GGML_FITQ2_EXPS;
    desc.down_type = GGML_FITQ2_EXPS;
    desc.piece[2] = u_b;
    desc.piece[4] = d_b;
    desc.activation = HostTierMoeAct::ClampedReluSqr;
    desc.relu_clamp = 16.0f;
    desc.ff = F;

    const int nt = HostTierCpuExec::default_threads();
    HostTierCpuExec exec(H, F, nt);
    std::vector<float> x(static_cast<size_t>(H), 0.125f);
    std::vector<uint16_t> out(static_cast<size_t>(H), 0);
    const HostTierCpuAssignment asg = {0, 0, 0, blk.data()};
    for (int w = 0; w < 3; ++w) exec.run(desc, x.data(), 1, &asg, 1, out.data());
    constexpr int kReps = 10;
    HostTierCpuExec::StageProf sp{};
    exec.set_stage_prof(&sp);
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) exec.run(desc, x.data(), 1, &asg, 1, out.data());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / double(kReps);
    exec.set_stage_prof(nullptr);
    const double mb = double(u_b + d_b) / 1e6;
    HostTierCpuExec::StageProf csp{};
    exec.set_stage_prof(&csp);
    const auto cal = exec.calibrate(desc);
    exec.set_stage_prof(nullptr);
    const double cal_m1 = cal.estimate_ms(1), cal_m4 = cal.estimate_ms(4);
    const double ddr = exec.measure_ddr_gbps();
    std::printf("  bench 422B fq3p5 expert (%.2f MB, %d threads, DDR=%.1f GB/s): "
                "L3-hot=%.2f ms (%.1f GB/s, up=%.2f dn=%.2f), "
                "cold-RAM m1=%.2f ms (%.1f GB/s) m4=%.2f ms (%.1f GB/s) [cal up=%.1fms dn=%.1fms]\n",
                mb, nt, ddr, ms, mb / ms, sp.s1_up_ms / kReps, sp.s3_dn_ms / kReps,
                cal_m1, mb / std::max(cal_m1, 1e-6), cal_m4, mb / std::max(cal_m4, 1e-6),
                csp.s1_up_ms, csp.s3_dn_ms);
}

void bench_ds41_all_codes() {
    // DS41-Flash routed expert shape (H=5120, F=2304, SwiGLU) across all 15 FITQ 2.0 packed codes + ne=1..8 sweep.
    constexpr int H = 5120, F = 2304;
    const int nt = HostTierCpuExec::default_threads();
    HostTierCpuExec exec(H, F, nt);
    const double ddr = exec.measure_ddr_gbps();
    std::printf("  -- bench DS41 SwiGLU expert (H=%d, F=%d, %d threads, DDR=%.1f GB/s) --\n", H, F, nt, ddr);
    const uint8_t codes[] = {
        kFitqCodeFq0p5,  kFitqCodeFq0p75, kFitqCodeFq1,   kFitqCodeFq1p25, kFitqCodeFq1p5,
        kFitqCodeFq1p75, kFitqCodeFq2,    kFitqCodeFq2p5, kFitqCodeFq3,    kFitqCodeFq3p5,
        kFitqCodeFq4,    kFitqCodeFq4p5,  kFitqCodeFq5,   kFitqCodeFq5p5,  kFitqCodeFq6,
    };
    const char * names[] = {
        "fq0p5",  "fq0p75", "fq1",   "fq1p25", "fq1p5",
        "fq1p75", "fq2",    "fq2p5", "fq3",    "fq3p5",
        "fq4",    "fq4p5",  "fq5",   "fq5p5",  "fq6",
    };
    for (size_t i = 0; i < sizeof(codes); ++i) {
        const uint8_t code = codes[i];
        const size_t g_b = make_v2_slot(code, F, H, true, 900u + uint32_t(code)).size();
        const size_t u_b = g_b;
        const size_t d_b = make_v2_slot(code, H, F, true, 950u + uint32_t(code)).size();
        HostTierCpuLayerDesc desc{};
        desc.gate_type = GGML_FITQ2_EXPS;
        desc.up_type = GGML_FITQ2_EXPS;
        desc.down_type = GGML_FITQ2_EXPS;
        desc.piece[0] = g_b;
        desc.piece[2] = u_b;
        desc.piece[4] = d_b;
        desc.activation = HostTierMoeAct::SwiGLU;
        desc.ff = F;
        const auto cal = exec.calibrate(desc);
        const double mb = double(g_b + u_b + d_b) / 1e6;
        const double m1 = cal.estimate_ms(1), m4 = cal.estimate_ms(4);
        std::printf("    %-6s (code=%2u, %5.2f MB): cold-RAM m1=%.3f ms (%5.1f GB/s), m4=%.3f ms (%5.1f GB/s)\n",
                    names[i], unsigned(code), mb, m1, mb / std::max(m1, 1e-6), m4, mb / std::max(m4, 1e-6));
    }
    // Cold-RAM ne=1..8 sweep on DS41 fq2p5 (representative 2.60bpw decode/verify expert).
    const size_t g_b = make_v2_slot(kFitqCodeFq2p5, F, H, true, 991).size();
    const size_t d_b = make_v2_slot(kFitqCodeFq2p5, H, F, true, 992).size();
    const size_t tot_b = 2u * g_b + d_b;
    const int n_ring = std::max(24, int(((size_t(192) << 20) + tot_b - 1u) / tot_b));
    std::vector<char> ring(size_t(n_ring) * tot_b, 0);
    for (int i = 0; i < n_ring; ++i) {
        char * dst = ring.data() + size_t(i) * tot_b;
        cpu::fitq2_seed_cal_slot(dst, g_b, F, H, i * 3 + 1);
        cpu::fitq2_seed_cal_slot(dst + g_b, g_b, F, H, i * 3 + 2);
        cpu::fitq2_seed_cal_slot(dst + 2u * g_b, d_b, H, F, i * 3 + 3);
    }
    HostTierCpuLayerDesc desc{};
    desc.gate_type = desc.up_type = desc.down_type = GGML_FITQ2_EXPS;
    desc.piece[0] = g_b; desc.piece[2] = g_b; desc.piece[4] = d_b;
    desc.activation = HostTierMoeAct::SwiGLU;
    desc.ff = F;
    std::vector<float> x(size_t(H), 0.125f);
    std::vector<uint16_t> y(size_t(8) * size_t(H), 0);
    std::printf("  -- DS41 H=%d F=%d fq2p5 (%.2f MB/exp) cold-RAM ne=1..8 sweep --\n", H, F, double(tot_b) / 1e6);
    int cur = 0;
    for (int ne : {1, 2, 3, 4, 5, 6, 7, 8}) {
        double samples[9];
        HostTierCpuExec::StageProf sp{};
        exec.set_stage_prof(&sp);
        for (int it = 0; it < 11; ++it) {
            HostTierCpuAssignment asgs[8];
            for (int e = 0; e < ne; ++e) {
                const int rid = (cur++) % n_ring;
                asgs[e] = {0, e, rid, ring.data() + size_t(rid) * tot_b};
            }
            if (it == 2) sp = {};
            const auto t0 = std::chrono::steady_clock::now();
            exec.run(desc, x.data(), 1, asgs, ne, y.data());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 2) samples[it - 2] = ms;
        }
        exec.set_stage_prof(nullptr);
        std::sort(samples, samples + 9);
        const double med = samples[4];
        const double tot_mb = double(ne) * double(tot_b) / 1e6;
        std::printf("    ne=%d: med=%.3f ms (%.3f ms/exp, %5.1f GB/s) [up=%.2fms dn=%.2fms]\n",
                    ne, med, med / double(ne), tot_mb / std::max(med, 1e-6), sp.s1_up_ms / 9.0, sp.s3_dn_ms / 9.0);
    }
}

}  // namespace

int main(int argc, char ** argv) try {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    test_quantize_edge_cases();
    test_slot_parse_and_parity();
    test_host_tier_cpu_exec_fitq2_and_hetero_ff();
    if (do_bench) {
        bench_422b_expert_latency();
        bench_ds41_all_codes();
    }
    std::printf("cpu-fitq2: ALL PASSED\n");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
