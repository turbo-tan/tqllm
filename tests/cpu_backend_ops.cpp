// Unit tests for native tqLLM CPU SIMD backend (src/backends/cpu):
// - tqVrm (Bitloom) 4-row x 32-col Q4Tile4 AVX2 INT8 matvec & M-column GEMM vs scalar dequant oracle
// - Q8_0 / BF16 / F32 multi-column GEMM + sparse cpu_linear_rows exactness
// - SIMD Pade tanh, softcap, GeGLU, RMSNorm / L2Norm, post_norm_residual_add
// - GatedDeltaNet causal conv1d + dual-accumulator recurrence + speculative step rollback exactness
// - FP16-KV causal/SWA attention + SuffixNgramDrafter exact suffix recovery

#include "cpu_simd_kernels.hpp"
#include "cpu_kquant.hpp"
#include "dequant.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tqllm;
using namespace tqllm::cpu_backend;

void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        throw std::runtime_error(msg);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void test_q4_tile4_and_sparse_rows() {
    CpuFastPool pool(4);
    LinearScratch scratch;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);

    const int rows = 37;  // intentionally non-multiple of 4 to test tail padding!
    const int cols = 256;
    const int m = 5;      // exercises M=4 + M=1 multi-column Q4Tile4 paths!

    std::vector<float> w_f32(static_cast<size_t>(rows * cols));
    for (float & v : w_f32) v = dist(rng);

    const size_t rb = static_cast<size_t>(cols / 32) * 18u;
    std::vector<uint8_t> w_q4(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        quantize_q4_0_host(w_f32.data() + r * cols, w_q4.data() + static_cast<size_t>(r) * rb, cols);
    }

    std::vector<float> w_deq(static_cast<size_t>(rows * cols));
    dequantize_host(GGML_Q4_0, w_q4.data(), w_deq.data(), rows * cols);

    CpuMat mat;
    mat.init_view(GGML_Q4_0, cols, rows, w_q4.data(), &pool);

    std::vector<float> X(static_cast<size_t>(m * cols));
    for (float & v : X) v = dist(rng);

    std::vector<float> Y_batch(static_cast<size_t>(m * rows), 0.0f);
    cpu_linear(mat, X.data(), m, Y_batch.data(), rows, false, scratch, pool);

    for (int u = 0; u < m; ++u) {
        std::vector<float> y_single(static_cast<size_t>(rows), 0.0f);
        cpu_linear(mat, X.data() + u * cols, 1, y_single.data(), rows, false, scratch, pool);

        for (int r = 0; r < rows; ++r) {
            // M-column GEMM must match M=1 matvec bit-for-bit (or within FP32 ulp)
            const float diff_m = std::fabs(Y_batch[static_cast<size_t>(u * rows + r)] - y_single[static_cast<size_t>(r)]);
            require(diff_m < 1e-5f, "Q4Tile4 M-column GEMM != M=1 matvec");

            // Check against FP64 dequantized dot product (bounded by INT8 activation quant error < 0.5% of ||w||*||x||)
            double ref = 0.0, nw2 = 0.0, nx2 = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double wv = static_cast<double>(w_deq[static_cast<size_t>(r * cols + c)]);
                const double xv = static_cast<double>(X[static_cast<size_t>(u * cols + c)]);
                ref += wv * xv;
                nw2 += wv * wv;
                nx2 += xv * xv;
            }
            const double err = std::fabs(static_cast<double>(y_single[static_cast<size_t>(r)]) - ref);
            const double denom = std::max(1e-6, std::sqrt(nw2 * nx2));
            require(err / denom < 0.005, "Q4Tile4 accuracy vs dequantized FP64 oracle");
        }
    }

    // Sparse candidate-row projection must equal full matvec at those rows
    std::vector<uint32_t> cands = {0, 3, 16, 35, 36};
    std::vector<float> sparse_out(cands.size(), 0.0f);
    cpu_linear_rows(mat, X.data(), cands.data(), static_cast<int>(cands.size()), sparse_out.data(), scratch);
    for (size_t j = 0; j < cands.size(); ++j) {
        const float full_v = Y_batch[cands[j]];
        require(std::fabs(sparse_out[j] - full_v) < 1e-5f, "cpu_linear_rows != full matvec");
    }
}

void test_bf16_q8_and_stack() {
    CpuFastPool pool(4);
    LinearScratch scratch;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    const int rows = 19;
    const int cols = 128;
    const int m = 3;
    std::vector<uint16_t> w_bf16(static_cast<size_t>(rows * cols));
    std::vector<float> w_ref(static_cast<size_t>(rows * cols));
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        w_bf16[i] = f32_to_bf16(dist(rng));
        cpu_bf16_to_f32(&w_bf16[i], &w_ref[i], 1);
    }

    CpuMat m_bf16;
    m_bf16.init_view(GGML_BF16, cols, rows, w_bf16.data(), &pool);
    CpuMat m_q8 = CpuMat::from_bf16_to_q8_0(w_bf16.data(), cols, rows, &pool);
    CpuMat stacked = CpuMat::stack({&m_q8, &m_q8}, &pool);
    require(stacked.rows == 2 * rows, "CpuMat::stack rows");

    std::vector<float> X(static_cast<size_t>(m * cols));
    for (float & v : X) v = dist(rng);

    std::vector<float> y_bf16(static_cast<size_t>(m * rows), 0.0f);
    std::vector<float> y_q8(static_cast<size_t>(m * rows), 0.0f);
    std::vector<float> y_st(static_cast<size_t>(m * 2 * rows), 0.0f);
    cpu_linear(m_bf16, X.data(), m, y_bf16.data(), rows, false, scratch, pool);
    cpu_linear(m_q8, X.data(), m, y_q8.data(), rows, false, scratch, pool);
    cpu_linear(stacked, X.data(), m, y_st.data(), 2 * rows, false, scratch, pool);

    for (int u = 0; u < m; ++u) {
        for (int r = 0; r < rows; ++r) {
            double ref = 0.0, nw2 = 0.0, nx2 = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double wv = static_cast<double>(w_ref[static_cast<size_t>(r * cols + c)]);
                const double xv = static_cast<double>(X[static_cast<size_t>(u * cols + c)]);
                ref += wv * xv;
                nw2 += wv * wv;
                nx2 += xv * xv;
            }
            const double cs = std::max(1e-6, std::sqrt(nw2 * nx2));
            require(std::fabs(static_cast<double>(y_bf16[static_cast<size_t>(u * rows + r)]) - ref) < 1e-4,
                    "BF16 4-chain AVX2+FMA exactness");
            require(std::fabs(static_cast<double>(y_q8[static_cast<size_t>(u * rows + r)] - y_bf16[static_cast<size_t>(u * rows + r)])) / cs < 0.008,
                    "Q8_0 vs BF16 closeness");
            require(std::fabs(y_st[static_cast<size_t>(u * 2 * rows + r)] - y_q8[static_cast<size_t>(u * rows + r)]) < 1e-6f,
                    "Stacked top half exactness");
            require(std::fabs(y_st[static_cast<size_t>(u * 2 * rows + rows + r)] - y_q8[static_cast<size_t>(u * rows + r)]) < 1e-6f,
                    "Stacked bottom half exactness");
        }
    }
}

void test_simd_math_and_gdn_rollback() {
    CpuFastPool pool(4);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);

    // 1. Pade tanh & softcap accuracy
    std::vector<float> x(259), y(259), sc(259);
    for (size_t i = 0; i < x.size(); ++i) x[i] = dist(rng) * 1.5f;
    cpu_tanh_f32(x.data(), y.data(), static_cast<int>(x.size()));
    sc = x;
    cpu_softcap_f32(sc.data(), static_cast<int>(sc.size()), 30.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        require(std::fabs(y[i] - std::tanh(x[i])) < 2e-6f, "AVX2 Pade tanh max abs error < 2e-6");
        require(std::fabs(sc[i] - 30.0f * std::tanh(x[i] / 30.0f)) < 6e-5f, "AVX2 softcap accuracy");
    }

    // 2. GatedDeltaNet batch + speculative verify rollback bit-exactness!
    const int kh = 2, vh = 4, dk = 32, dv = 32, kernel = 4;
    const int width = 2 * kh * dk + vh * dv;
    const int M = 4, keep = 2;  // verify 4 tokens, accept 1 (commit 2 tokens), then step token 3 sequentially!

    std::vector<float> qkv_in(static_cast<size_t>((M + 1) * width));
    std::vector<float> z_in(static_cast<size_t>((M + 1) * vh * dv));
    std::vector<float> a_in(static_cast<size_t>((M + 1) * vh));
    std::vector<float> b_in(static_cast<size_t>((M + 1) * vh));
    std::vector<float> conv_w(static_cast<size_t>(kernel * width));
    std::vector<float> ssm_a(static_cast<size_t>(vh), -0.25f);
    std::vector<float> dt_bias(static_cast<size_t>(vh), 0.1f);
    std::vector<float> ssm_norm(static_cast<size_t>(dv), 1.0f);
    for (float & v : qkv_in) v = dist(rng) * 0.1f;
    for (float & v : z_in) v = dist(rng) * 0.2f;
    for (float & v : a_in) v = dist(rng) * 0.1f;
    for (float & v : b_in) v = dist(rng) * 0.1f;
    for (float & v : conv_w) v = dist(rng) * 0.1f;

    const size_t hist_n = static_cast<size_t>(kernel - 1) * static_cast<size_t>(width);
    const size_t state_n = static_cast<size_t>(vh * dv * dk);

    // Reference: step tokens 0, 1, and replacement token 4 sequentially one by one.
    std::vector<float> ref_hist(hist_n, 0.0f), ref_state(state_n, 0.0f);
    std::vector<float> ref_filt(static_cast<size_t>(width)), ref_out(static_cast<size_t>(vh * dv));
    for (int idx : {0, 1, 4}) {
        cpu_gdn_conv_silu_batch_f32(qkv_in.data() + idx * width, ref_hist.data(), conv_w.data(),
                                    ref_filt.data(), 1, width, kernel);
        cpu_gdn_delta_out_batch_f32(ref_filt.data(), z_in.data() + idx * vh * dv,
                                    a_in.data() + idx * vh, b_in.data() + idx * vh,
                                    ssm_a.data(), dt_bias.data(), ssm_norm.data(),
                                    ref_state.data(), ref_out.data(), 1, kh, vh, dk, dv, 1e-6f, pool);
    }

    // Speculative path: batch tokens 0..3 (M=4), roll back to step (keep - 1 = 1), then run token 4!
    std::vector<float> sp_hist(hist_n, 0.0f), sp_state(state_n, 0.0f);
    std::vector<float> save_h(static_cast<size_t>(M) * hist_n), save_s(static_cast<size_t>(M) * state_n);
    std::vector<float> sp_filt(static_cast<size_t>(M * width)), sp_out(static_cast<size_t>(M * vh * dv));
    cpu_gdn_conv_silu_batch_f32(qkv_in.data(), sp_hist.data(), conv_w.data(),
                                sp_filt.data(), M, width, kernel, &pool, save_h.data());
    cpu_gdn_delta_out_batch_f32(sp_filt.data(), z_in.data(), a_in.data(), b_in.data(),
                                ssm_a.data(), dt_bias.data(), ssm_norm.data(),
                                sp_state.data(), sp_out.data(), M, kh, vh, dk, dv, 1e-6f, pool, save_s.data());

    // Roll back to step 1 (2 committed tokens)
    std::memcpy(sp_hist.data(), save_h.data() + static_cast<size_t>(keep - 1) * hist_n, hist_n * sizeof(float));
    std::memcpy(sp_state.data(), save_s.data() + static_cast<size_t>(keep - 1) * state_n, state_n * sizeof(float));

    std::vector<float> sp_final_out(static_cast<size_t>(vh * dv));
    cpu_gdn_conv_silu_batch_f32(qkv_in.data() + 4 * width, sp_hist.data(), conv_w.data(),
                                ref_filt.data(), 1, width, kernel);
    cpu_gdn_delta_out_batch_f32(ref_filt.data(), z_in.data() + 4 * vh * dv,
                                a_in.data() + 4 * vh, b_in.data() + 4 * vh,
                                ssm_a.data(), dt_bias.data(), ssm_norm.data(),
                                sp_state.data(), sp_final_out.data(), 1, kh, vh, dk, dv, 1e-6f, pool);

    for (size_t i = 0; i < sp_final_out.size(); ++i) {
        require(sp_final_out[i] == ref_out[i], "GDN speculative rollback must be bit-identical to sequential step!");
    }

    // 3. SuffixNgramDrafter exact recovery
    SuffixNgramDrafter drafter;
    std::vector<uint32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80};
    std::vector<uint32_t> gen = {99, 20, 30, 40};
    uint32_t drafted[4] = {};
    const int nd = drafter.draft(prompt, gen, 4, drafted);
    require(nd == 4 && drafted[0] == 50 && drafted[1] == 60 && drafted[2] == 70 && drafted[3] == 80,
            "SuffixNgramDrafter 3-gram continuation from prompt");
}

void test_q6k_q4k_tile4_and_multi_gdn_snaps() {
    CpuFastPool pool(4);
    LinearScratch scratch;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    const int rows = 37;
    const int cols = 1280;
    const int nb = cols / 256;
    const int m = 19;
    std::vector<float> X(static_cast<size_t>(m * cols));
    for (float & v : X) v = fdist(rng);

    auto quant_x_for_ref = [&](int u, cpu::Xq & xq) {
        cpu::quantize_x(X.data() + static_cast<size_t>(u) * static_cast<size_t>(cols), cols, xq, 256, false);
    };

    // 1. GGML_Q6_K (type == 14) -> compact Q6Tile4
    CpuMat m6_keep;
    std::vector<uint8_t> w_q6_keep;
    {
        const size_t bb = 210u;
        const size_t rb = static_cast<size_t>(nb) * bb;
        w_q6_keep.resize(static_cast<size_t>(rows) * rb);
        auto & w_q6 = w_q6_keep;
        for (size_t i = 0; i < w_q6.size(); ++i) w_q6[i] = static_cast<uint8_t>((rng() * 17u + i) & 0xFFu);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < nb; ++k) {
                uint8_t * blk = w_q6.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(k) * bb;
                for (int s = 0; s < 16; ++s) blk[192 + s] = static_cast<uint8_t>(static_cast<int8_t>((r + k + s) % 21 - 10));
                const uint16_t d = float_to_half(0.05f * (1.0f + ((r + k) % 7) * 0.2f));
                std::memcpy(blk + 208, &d, 2);
            }
        }
        m6_keep.init_view(14u, cols, rows, w_q6.data(), &pool, true);
        const CpuMat & m6 = m6_keep;
        require(m6.has_q6_tile4, "Q6Tile4 expected on GGML_Q6_K");

        cpu::Xq xq;
        std::vector<float> ref(static_cast<size_t>(rows));
        for (int mc : {1, 2, 3, 4, 7, 8, 12, 19}) {
            std::vector<float> y(static_cast<size_t>(mc * rows), 0.0f);
            cpu_linear(m6, X.data(), mc, y.data(), rows, false, scratch, pool);
            for (int u = 0; u < mc; ++u) {
                quant_x_for_ref(u, xq);
                cpu::kq_matvec(14u, w_q6.data(), cols, xq, 0, rows, ref.data());
                for (int r = 0; r < rows; ++r) {
                    require(std::fabs(y[static_cast<size_t>(u * rows + r)] - ref[static_cast<size_t>(r)]) < 2e-4f,
                            "Q6Tile4 mismatch");
                }
            }
        }
        std::vector<float> yacc(static_cast<size_t>(m * rows), 2.5f);
        cpu_linear(m6, X.data(), m, yacc.data(), rows, true, scratch, pool);
        for (int u = 0; u < m; ++u) {
            quant_x_for_ref(u, xq);
            cpu::kq_matvec(14u, w_q6.data(), cols, xq, 0, rows, ref.data());
            for (int r = 0; r < rows; ++r) {
                require(std::fabs(yacc[static_cast<size_t>(u * rows + r)] - (2.5f + ref[static_cast<size_t>(r)])) < 2e-4f,
                        "Q6Tile4 accumulate != ref");
            }
        }
    }

    // 2. GGML_Q4_K (type == 12) -> compact Q4KTile4 + cpu_linear_group
    {
        const size_t bb = 144u;
        const size_t rb = static_cast<size_t>(nb) * bb;
        std::vector<uint8_t> w_q4k(static_cast<size_t>(rows) * rb);
        for (size_t i = 0; i < w_q4k.size(); ++i) w_q4k[i] = static_cast<uint8_t>((rng() * 13u + i) & 0xFFu);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < nb; ++k) {
                uint8_t * blk = w_q4k.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(k) * bb;
                const uint16_t d = float_to_half(0.04f * (1.0f + ((r + k) % 5) * 0.25f));
                const uint16_t dmin = float_to_half(0.02f * (1.0f + ((r * 3 + k) % 4) * 0.3f));
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 2, &dmin, 2);
            }
        }
        CpuMat m4k;
        m4k.init_view(12u, cols, rows, w_q4k.data(), &pool, true);
        require(m4k.has_q4k_tile4, "Q4KTile4 expected on GGML_Q4_K");

        cpu::Xq xq;
        std::vector<float> ref(static_cast<size_t>(rows));
        for (int mc : {1, 2, 3, 4, 7, 8, 12, 19}) {
            std::vector<float> y(static_cast<size_t>(mc * rows), 0.0f);
            cpu_linear(m4k, X.data(), mc, y.data(), rows, false, scratch, pool);
            for (int u = 0; u < mc; ++u) {
                quant_x_for_ref(u, xq);
                cpu::kq_matvec(12u, w_q4k.data(), cols, xq, 0, rows, ref.data());
                for (int r = 0; r < rows; ++r) {
                    require(std::fabs(y[static_cast<size_t>(u * rows + r)] - ref[static_cast<size_t>(r)]) < 2.5e-4f,
                            "Q4KTile4 mismatch");
                }
            }
        }
        std::vector<float> yacc(static_cast<size_t>(m * rows), -1.25f);
        cpu_linear(m4k, X.data(), m, yacc.data(), rows, true, scratch, pool);
        for (int u = 0; u < m; ++u) {
            quant_x_for_ref(u, xq);
            cpu::kq_matvec(12u, w_q4k.data(), cols, xq, 0, rows, ref.data());
            for (int r = 0; r < rows; ++r) {
                require(std::fabs(yacc[static_cast<size_t>(u * rows + r)] - (-1.25f + ref[static_cast<size_t>(r)])) < 2.5e-4f,
                        "Q4KTile4 accumulate != ref");
            }
        }

        // Mixed group: Q6Tile4 + Q4KTile4 + F32 in single cpu_linear_group call
        const int f_rows = 11;
        std::vector<float> w_f32(static_cast<size_t>(f_rows * cols));
        for (float & v : w_f32) v = fdist(rng) * 0.1f;
        CpuMat mf32;
        mf32.init_view(0u, cols, f_rows, w_f32.data(), &pool, false);

        std::vector<float> ref6(static_cast<size_t>(m * rows)), ref4(static_cast<size_t>(m * rows)), reff(static_cast<size_t>(m * f_rows));
        cpu_linear(m6_keep, X.data(), m, ref6.data(), rows, false, scratch, pool);
        cpu_linear(m4k, X.data(), m, ref4.data(), rows, false, scratch, pool);
        cpu_linear(mf32, X.data(), m, reff.data(), f_rows, false, scratch, pool);

        std::vector<float> g6(static_cast<size_t>(m * rows), 0.0f), g4(static_cast<size_t>(m * rows), 0.0f), gf(static_cast<size_t>(m * f_rows), 0.0f);
        const CpuLinearOut grp[3] = {
            {&m6_keep, g6.data(), rows, false},
            {&m4k, g4.data(), rows, false},
            {&mf32, gf.data(), f_rows, false},
        };
        cpu_linear_group(grp, 3, X.data(), m, scratch, pool);
        for (size_t i = 0; i < g6.size(); ++i) require(g6[i] == ref6[i], "cpu_linear_group Q6 mismatch");
        for (size_t i = 0; i < g4.size(); ++i) require(g4[i] == ref4[i], "cpu_linear_group Q4K mismatch");
        for (size_t i = 0; i < gf.size(); ++i) require(std::fabs(gf[i] - reff[i]) < 1e-5f, "cpu_linear_group F32 mismatch");
    }

    // 3. Multi-point GdnSnapPoint capture in a single GDN sweep (dk = 128 tiled fast path)
    {
        const int kh = 2, vh = 4, dk = 128, dv = 32, kernel = 4, n_tok = 10;
        const int width = 2 * kh * dk + vh * dv;
        const size_t hist_n = static_cast<size_t>(kernel - 1) * static_cast<size_t>(width);
        const size_t state_n = static_cast<size_t>(vh * dv * dk);
        std::vector<float> qkv(static_cast<size_t>(n_tok * width)), z(static_cast<size_t>(n_tok * vh * dv));
        std::vector<float> a(static_cast<size_t>(n_tok * vh)), b(static_cast<size_t>(n_tok * vh));
        std::vector<float> cw(static_cast<size_t>(kernel * width));
        for (float & v : qkv) v = fdist(rng) * 0.2f;
        for (float & v : z) v = fdist(rng) * 0.2f;
        for (float & v : a) v = fdist(rng) * 0.1f;
        for (float & v : b) v = fdist(rng) * 0.1f;
        for (float & v : cw) v = fdist(rng) * 0.1f;
        std::vector<float> ssm_a(vh, -0.2f), dt_bias(vh, 0.05f), ssm_norm(dv, 1.0f);

        const int snap_ts[4] = {0, 1, 3, 4};
        std::vector<std::vector<float>> sh(4, std::vector<float>(hist_n, 0.0f));
        std::vector<std::vector<float>> ss(4, std::vector<float>(state_n, 0.0f));
        GdnSnapPoint pts[4];
        for (int i = 0; i < 4; ++i) pts[i] = {snap_ts[i], sh[i].data(), ss[i].data()};

        std::vector<float> h_all(hist_n, 0.0f), s_all(state_n, 0.0f);
        std::vector<float> save_h(static_cast<size_t>(n_tok) * hist_n, 0.0f);
        std::vector<float> save_s(static_cast<size_t>(n_tok) * state_n, 0.0f);
        std::vector<float> filt(static_cast<size_t>(n_tok * width)), out(static_cast<size_t>(n_tok * vh * dv));
        cpu_gdn_conv_silu_batch_f32(qkv.data(), h_all.data(), cw.data(), filt.data(), n_tok, width, kernel, &pool, save_h.data(), pts, 4);
        cpu_gdn_delta_out_batch_f32(filt.data(), z.data(), a.data(), b.data(), ssm_a.data(), dt_bias.data(), ssm_norm.data(),
                                    s_all.data(), out.data(), n_tok, kh, vh, dk, dv, 1e-6f, pool, save_s.data(), pts, 4);

        for (int i = 0; i < 4; ++i) {
            const int len = snap_ts[i] + 1;
            std::vector<float> hr(hist_n, 0.0f), sr(state_n, 0.0f);
            std::vector<float> fr(static_cast<size_t>(len * width)), orr(static_cast<size_t>(len * vh * dv));
            cpu_gdn_conv_silu_batch_f32(qkv.data(), hr.data(), cw.data(), fr.data(), len, width, kernel, &pool);
            cpu_gdn_delta_out_batch_f32(fr.data(), z.data(), a.data(), b.data(), ssm_a.data(), dt_bias.data(), ssm_norm.data(),
                                        sr.data(), orr.data(), len, kh, vh, dk, dv, 1e-6f, pool);
            for (size_t k = 0; k < hist_n; ++k) {
                require(sh[static_cast<size_t>(i)][k] == hr[k], "GdnSnapPoint hist mismatch");
                require(save_h[static_cast<size_t>(snap_ts[i]) * hist_n + k] == hr[k], "save_hist_steps mismatch");
            }
            for (size_t k = 0; k < state_n; ++k) {
                require(ss[static_cast<size_t>(i)][k] == sr[k], "GdnSnapPoint state mismatch");
                require(save_s[static_cast<size_t>(snap_ts[i]) * state_n + k] == sr[k], "save_state_steps mismatch");
            }
        }
    }
}

// Q8_0 x int8-activation GEMM against an FP64 reference on the SAME quantized activations (cpu::quantize_x, block 32):
// the only allowed difference is FP32 accumulation order, |err| <= 2e-6 * sum_b |block term| (+1e-6). Covers the
// prefill column counts (1, 3, 16, 17, 40, 77), a row count that is not a multiple of 4 and accumulate on/off.
void test_q8_gemm_exact() {
    CpuFastPool pool(4);
    LinearScratch scratch;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> xd(-3.0f, 3.0f);
    const int rows = 70, cols = 2048, nb = cols / 32;
    std::vector<uint8_t> w(static_cast<size_t>(rows) * nb * 34u);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = w.data() + (static_cast<size_t>(r) * nb + b) * 34u;
            const uint16_t h = static_cast<uint16_t>(0x1800 + (rng() % 0x0C00));  // fp16 scales ~[2^-9, 2^-6)
            std::memcpy(blk, &h, 2);
            for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(qd(rng)));
        }
    }
    std::vector<float> wd(static_cast<size_t>(rows) * cols);
    dequantize_host(GGML_Q8_0, w.data(), wd.data(), rows * cols);
    CpuMat mat;
    mat.init_view(GGML_Q8_0, cols, rows, w.data(), &pool);
    require(mat.has_q8_tile4, "Q8_0 view packs Q8Tile4");
    for (int m : {1, 3, 16, 17, 40, 77}) {
        std::vector<float> X(static_cast<size_t>(m) * cols);
        for (float & v : X) v = xd(rng);
        for (int acc : {0, 1}) {
            std::vector<float> Y(static_cast<size_t>(m) * rows, acc ? 0.5f : 0.0f);
            cpu_linear(mat, X.data(), m, Y.data(), rows, acc != 0, scratch, pool);
            for (int u = 0; u < m; ++u) {
                cpu::Xq xq;
                cpu::quantize_x(X.data() + static_cast<size_t>(u) * cols, cols, xq, 32, false);
                for (int r = 0; r < rows; ++r) {
                    double ref = acc ? 0.5 : 0.0, mag = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        double t = 0.0;
                        for (int i = 0; i < 32; ++i)
                            t += double(wd[static_cast<size_t>(r) * cols + b * 32 + i]) * double(xq.q[static_cast<size_t>(b * 32 + i)]);
                        t *= double(xq.d[static_cast<size_t>(b)]);
                        ref += t;
                        mag += std::fabs(t);
                    }
                    const double err = std::fabs(double(Y[static_cast<size_t>(u) * rows + r]) - ref);
                    if (err > 2e-6 * mag + 1e-6) {
                        std::fprintf(stderr, "m=%d acc=%d u=%d r=%d got %.9g ref %.9g\n", m, acc, u, r, Y[static_cast<size_t>(u) * rows + r], ref);
                        require(false, "Q8_0 GEMM vs FP64 reference on quantized activations");
                    }
                }
            }
        }
    }
}

// The kernels compiled twice (cpu_simd_vec.inc: AVX2 clone + baseline clone) must agree: run each on the same input
// with the AVX2 clone, then with cpu_force_baseline_for_tests(true). Float math differs only in rounding / exp
// approximations (rel 2e-5); the FP16 / BF16 conversions are exact.
void test_avx2_matches_baseline() {
    if (!cpu_has_avx2_fma_f16c()) {
        std::printf("test_avx2_matches_baseline: no AVX2 on this CPU, baseline only\n");
        return;
    }
    CpuFastPool pool(4);
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> d(-4.0f, 4.0f);
    auto rnd = [&](size_t n) { std::vector<float> v(n); for (float & x : v) x = d(rng); return v; };
    auto close = [](const std::vector<float> & a, const std::vector<float> & b, float rel, const char * what) {
        for (size_t i = 0; i < a.size(); ++i) {
            if (!(std::fabs(a[i] - b[i]) <= rel * std::max(1.0f, std::fabs(b[i])))) {
                std::fprintf(stderr, "%s: [%zu] avx2 %.9g base %.9g\n", what, i, a[i], b[i]);
                require(false, "AVX2 clone != baseline clone");
            }
        }
    };
    auto both = [&](auto && fn, size_t n) {  // fn(out) with the AVX2 clone, then with the baseline clone
        std::vector<float> a(n, 0.0f), b(n, 0.0f);
        fn(a);
        cpu_force_baseline_for_tests(true);
        fn(b);
        cpu_force_baseline_for_tests(false);
        return std::make_pair(a, b);
    };
    const int n = 1037, dim = 2048, segs = 3;
    const auto g = rnd(n), u = rnd(n), x = rnd(size_t(dim) * segs), w = rnd(dim), sub = rnd(size_t(dim) * segs);
    {
        auto [a, b] = both([&](std::vector<float> & o) { cpu_swiglu_f32(g.data(), u.data(), o.data(), n); }, n);
        close(a, b, 2e-5f, "swiglu");
    }
    {
        auto [a, b] = both([&](std::vector<float> & o) { cpu_geglu_f32(g.data(), u.data(), o.data(), n, &pool); }, n);
        close(a, b, 2e-5f, "geglu");
    }
    {
        auto [a, b] = both([&](std::vector<float> & o) { o = g; cpu_softcap_f32(o.data(), n, 30.0f); }, n);
        close(a, b, 2e-5f, "softcap");
    }
    {
        auto [a, b] = both([&](std::vector<float> & o) { cpu_tanh_f32(g.data(), o.data(), n); }, n);
        close(a, b, 2e-5f, "tanh");
    }
    for (bool l2 : {false, true}) {
        auto [a, b] = both([&](std::vector<float> & o) {
            cpu_rmsnorm_strided_f32(x.data(), dim, o.data(), dim, w.data(), dim, segs, 1e-6f, 1.0f, l2, &pool); }, x.size());
        close(a, b, 2e-5f, l2 ? "l2norm" : "rmsnorm");
    }
    {
        auto [a, b] = both([&](std::vector<float> & o) {
            o = x; cpu_post_norm_residual_add_f32(o.data(), sub.data(), w.data(), segs, dim, 1e-6f, 0.5f); }, x.size());
        close(a, b, 2e-5f, "post_norm_residual_add");
    }
    {
        std::vector<uint16_t> ha(x.size()), hb(x.size());
        cpu_f32_to_f16(x.data(), ha.data(), x.size());
        cpu_force_baseline_for_tests(true);
        cpu_f32_to_f16(x.data(), hb.data(), x.size());
        cpu_force_baseline_for_tests(false);
        require(ha == hb, "f32_to_f16 AVX2 clone != baseline clone");
        auto [a, b] = both([&](std::vector<float> & o) { cpu_f16_to_f32(ha.data(), o.data(), ha.size()); }, x.size());
        close(a, b, 0.0f, "f16_to_f32");
        auto [c, e] = both([&](std::vector<float> & o) { cpu_bf16_to_f32(ha.data(), o.data(), ha.size()); }, x.size());
        close(c, e, 0.0f, "bf16_to_f32");
    }
    {
        // causal attention over an FP16 KV cache: 5 query tokens at positions 3..7, 4 heads on 2 KV heads, head_dim 64
        const int nt = 5, nh = 4, nkv = 2, hd = 64, cap = 16;
        const auto q = rnd(size_t(nt) * nh * hd), kf = rnd(size_t(cap) * nkv * hd), vf = rnd(size_t(cap) * nkv * hd);
        std::vector<uint16_t> k(kf.size()), v(vf.size());
        cpu_f32_to_f16(kf.data(), k.data(), k.size());
        cpu_f32_to_f16(vf.data(), v.data(), v.size());
        const uint32_t pos[nt] = {3, 4, 5, 6, 7};
        auto [a, b] = both([&](std::vector<float> & o) {
            cpu_attention_causal_f16kv(q.data(), nh * hd, hd, false, k.data(), v.data(), o.data(), nt, nh, nkv, hd, pos, cap, 0,
                                       0.125f, pool); }, q.size());
        close(a, b, 2e-5f, "attention_causal_f16kv");
    }
}

// --dense-bits 4: the Q4_0 scale search never does worse than round-to-max (ggml Q4_0) on a block, and a Q8_0 matrix
// requantized to Q4_0 runs the Q4Tile4 GEMM to its own dequantized weights (FP64 reference on the same activations).
void test_q4_0_requant() {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double e_rtm = 0.0, e_mse = 0.0;
    for (int blk = 0; blk < 2000; ++blk) {
        float x[32];
        for (float & v : x) v = nd(rng) * (blk % 7 == 0 ? 0.01f : 0.2f);
        if (blk % 5 == 0) x[blk % 32] *= 6.0f;  // an outlier
        uint8_t a[18], b[18];
        quantize_q4_0_host(x, a, 32);
        q4_0_quantize_block_mse(x, b);
        float da[32], db[32];
        dequantize_host(GGML_Q4_0, a, da, 32);
        dequantize_host(GGML_Q4_0, b, db, 32);
        double ea = 0.0, eb = 0.0;
        for (int j = 0; j < 32; ++j) {
            ea += double(x[j] - da[j]) * double(x[j] - da[j]);
            eb += double(x[j] - db[j]) * double(x[j] - db[j]);
        }
        require(eb <= ea * 1.001 + 1e-12, "Q4_0 scale search worse than round-to-max on a block");  // 0.1 %: fp16 rounding of d
        e_rtm += ea;
        e_mse += eb;
    }
    require(e_mse < 0.95 * e_rtm, "Q4_0 scale search: total squared error not below round-to-max");

    CpuFastPool pool(4);
    LinearScratch scratch;
    const int rows = 37, cols = 512, m = 9;
    std::vector<float> w(static_cast<size_t>(rows) * cols);
    for (float & v : w) v = nd(rng) * 0.05f;
    CpuMat q8 = CpuMat::from_f32_to_q8_0(w.data(), cols, rows, &pool);
    CpuMat q4 = CpuMat::requant_q4_0(GGML_Q8_0, q8.raw, cols, rows, &pool);
    require(q4.type == GGML_Q4_0 && q4.has_q4_tile4, "requant_q4_0 gives a packed Q4_0 matrix");
    std::vector<float> wd(w.size());
    dequantize_host(GGML_Q4_0, q4.raw, wd.data(), rows * cols);
    std::vector<float> X(static_cast<size_t>(m) * cols);
    for (float & v : X) v = nd(rng);
    std::vector<float> Y(static_cast<size_t>(m) * rows);
    cpu_linear(q4, X.data(), m, Y.data(), rows, false, scratch, pool);
    for (int u = 0; u < m; ++u) {
        cpu::Xq xq;
        cpu::quantize_x(X.data() + static_cast<size_t>(u) * cols, cols, xq, 32, false);
        for (int r = 0; r < rows; ++r) {
            double ref = 0.0, mag = 0.0;
            for (int b = 0; b < cols / 32; ++b) {
                double t = 0.0;
                for (int i = 0; i < 32; ++i) t += double(wd[static_cast<size_t>(r) * cols + b * 32 + i]) * double(xq.q[static_cast<size_t>(b * 32 + i)]);
                t *= double(xq.d[static_cast<size_t>(b)]);
                ref += t;
                mag += std::fabs(t);
            }
            require(std::fabs(double(Y[static_cast<size_t>(u) * rows + r]) - ref) <= 2e-6 * mag + 1e-6, "Q4_0 GEMM vs FP64 reference");
        }
    }
}

// --dense-bits 4 / 6 on 256-wide rows: Q4_K and Q6_K requantizers round-trip through dequantize_host (format check),
// error order Q6_K < Q4_K < Q4_0, and the K-quant tile GEMMs of the requantized matrices track FP64 on the dequantized
// weights (int8 activations: |err| < 1 % of ||w|| ||x||).
void test_kquant_requant() {
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int rows = 37, cols = 512, m = 5;
    std::vector<float> w(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < w.size(); ++i) w[i] = nd(rng) * 0.05f * (i % 97 == 0 ? 5.0f : 1.0f);
    CpuFastPool pool(4);
    LinearScratch scratch;
    CpuMat q8 = CpuMat::from_f32_to_q8_0(w.data(), cols, rows, &pool);
    std::vector<float> w8(w.size());
    dequantize_host(GGML_Q8_0, q8.raw, w8.data(), rows * cols);
    CpuMat m40 = CpuMat::requant_q4_0(GGML_Q8_0, q8.raw, cols, rows, &pool);
    CpuMat m4k = requant_q4_k(GGML_Q8_0, q8.raw, cols, rows, &pool);
    CpuMat m6k = requant_q6_k(GGML_Q8_0, q8.raw, cols, rows, &pool);
    require(m4k.type == 12u && m4k.has_q4k_tile4 && m6k.type == 14u && m6k.has_q6_tile4, "K-quant requant packs tiles");
    auto err = [&](const CpuMat & q) {
        std::vector<float> d(w.size());
        dequantize_host(q.type, q.raw, d.data(), rows * cols);
        double e = 0.0, n = 0.0;
        for (size_t i = 0; i < w.size(); ++i) {
            e += double(d[i] - w8[i]) * double(d[i] - w8[i]);
            n += double(w8[i]) * double(w8[i]);
        }
        return std::make_pair(std::sqrt(e / n), d);
    };
    const auto [e40, d40] = err(m40);
    const auto [e4k, d4k] = err(m4k);
    const auto [e6k, d6k] = err(m6k);
    std::printf("requant relative RMS error: Q4_0 %.4f Q4_K %.4f Q6_K %.4f\n", e40, e4k, e6k);
    require(e6k < 0.025 && e6k < e4k && e4k < e40 && e40 < 0.15, "requant error order Q6_K < Q4_K < Q4_0");
    // the Q4_K sub-block refit must take effect: it fitted with the intercept's sign flipped until 12-18 and never beat
    // the min/max start (Q4_K / Q4_0 error ratio 0.81 on this data, 0.76 with the fix)
    require(e4k < 0.78 * e40, "Q4_K least-squares refit improves on the min/max scales");
    std::vector<float> X(static_cast<size_t>(m) * cols);
    for (float & v : X) v = nd(rng);
    for (const auto * pr : {&m4k, &m6k}) {
        const CpuMat & q = *pr;
        const std::vector<float> & d = (&q == &m4k) ? d4k : d6k;
        std::vector<float> Y(static_cast<size_t>(m) * rows);
        cpu_linear(q, X.data(), m, Y.data(), rows, false, scratch, pool);
        for (int u = 0; u < m; ++u) {
            for (int r = 0; r < rows; ++r) {
                double ref = 0.0, nw = 0.0, nx = 0.0;
                for (int c = 0; c < cols; ++c) {
                    const double wv = d[static_cast<size_t>(r) * cols + c], xv = X[static_cast<size_t>(u) * cols + c];
                    ref += wv * xv;
                    nw += wv * wv;
                    nx += xv * xv;
                }
                require(std::fabs(double(Y[static_cast<size_t>(u) * rows + r]) - ref) < 0.01 * std::sqrt(nw * nx),
                        "K-quant requant GEMM vs FP64 on dequantized weights");
            }
        }
    }
}

bool set_env_var(const char * name, const char * value) {
#ifdef _WIN32
    return _putenv_s(name, value ? value : "") == 0;
#else
    return value ? (setenv(name, value, 1) == 0) : (unsetenv(name) == 0);
#endif
}

struct EnvGuard {
    const char * name;
    bool had_prev = false;
    std::string prev;

    explicit EnvGuard(const char * n) : name(n) {
#ifdef _WIN32
        char * p = nullptr;
        if (_dupenv_s(&p, nullptr, name) == 0 && p) {
            had_prev = true;
            prev = p;
        }
        std::free(p);
#else
        if (const char * p = std::getenv(name)) {
            had_prev = true;
            prev = p;
        }
#endif
    }

    ~EnvGuard() { set_env_var(name, had_prev ? prev.c_str() : nullptr); }
};

void test_default_cpu_threads_env() {
    EnvGuard guard("TQLLM_THREADS");
    require(set_env_var("TQLLM_THREADS", nullptr), "unset TQLLM_THREADS");
    const int auto_threads = default_cpu_threads();
    require(auto_threads > 0, "auto default_cpu_threads is positive");
#ifndef _WIN32
    require(set_env_var("TQLLM_THREADS", ""), "set empty TQLLM_THREADS");
    require(default_cpu_threads() == auto_threads, "empty TQLLM_THREADS falls back to auto");
#endif
    for (const char * fallback : {"   ", "abc", "0", "-4", "1junk", "2junk"}) {
        require(set_env_var("TQLLM_THREADS", fallback), "set fallback TQLLM_THREADS");
        require(default_cpu_threads() == auto_threads, "non-positive/invalid TQLLM_THREADS falls back to auto");
    }
    require(set_env_var("TQLLM_THREADS", "3"), "set TQLLM_THREADS=3");
    require(default_cpu_threads() == 3, "TQLLM_THREADS=3 respected");
    require(set_env_var("TQLLM_THREADS", "  5\t"), "set whitespace-padded TQLLM_THREADS");
    require(default_cpu_threads() == 5, "whitespace-padded TQLLM_THREADS respected");
    require(set_env_var("TQLLM_THREADS", "999"), "set high TQLLM_THREADS");
    require(default_cpu_threads() == 256, "TQLLM_THREADS clamped to 256");
}

}  // namespace

int main() {
    test_default_cpu_threads_env();
    test_q4_tile4_and_sparse_rows();
    test_bf16_q8_and_stack();
    test_q8_gemm_exact();
    test_q4_0_requant();
    test_kquant_requant();
    test_simd_math_and_gdn_rollback();
    test_q6k_q4k_tile4_and_multi_gdn_snaps();
    test_avx2_matches_baseline();
    // the whole suite again on the baseline clones (what a CPU without AVX2 runs)
    cpu_force_baseline_for_tests(true);
    test_q4_tile4_and_sparse_rows();
    test_bf16_q8_and_stack();
    test_q8_gemm_exact();
    test_q4_0_requant();
    test_kquant_requant();
    test_simd_math_and_gdn_rollback();
    test_q6k_q4k_tile4_and_multi_gdn_snaps();
    cpu_force_baseline_for_tests(false);
    std::printf("test-cpu-backend: ALL PASS\n");
    return 0;
}
