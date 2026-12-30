// AMD ROCm/HIP unit, graph-capture, and end-to-end NemoChonk parity tests for NVF4 / GGML_NVFP4G dense weights.
#include "engine.hpp"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include "hip_dense_test_util.hpp"
#include "hip_test_device.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_mini_model.hpp"
#include "nvfp4_mma_experts.cuh"
#include "quant_kernels.cuh"
#include "tqllm/model.hpp"
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace tqllm;
using hip_dense_test::check_f16_equal_zero_tolerant;
using hip_dense_test::cosine;
using hip_dense_test::expect_throw;
using hip_dense_test::hbits;
using hip_dense_test::host_e4m3_to_f32;
using hip_dense_test::host_f32_to_e4m3_sat;
using hip_dense_test::OwnedPool;
using hip_dense_test::ref_matvec;
using hip_dense_test::ScopedStream;
using hip_dense_test::ScopedTempDir;
using nemochonk_cuda_test::DevBuf;
using nemochonk_cuda_test::max_diff;
using nemochonk_cuda_test::Rng;

namespace {

constexpr uint32_t kIdNvf4 = 1018u;
constexpr float kMaxNvfp4Finite = 6.0f * 256.0f * 40.0f;

float host_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 15u];
}

uint8_t host_quant_e2m1(float v) {
    const uint8_t sign = v < 0.0f ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t mag = 0u;
    if (a >= 0.25f) {
        if (a < 0.75f) mag = 1u;
        else if (a < 1.25f) mag = 2u;
        else if (a < 1.75f) mag = 3u;
        else if (a < 2.5f) mag = 4u;
        else if (a < 3.5f) mag = 5u;
        else if (a < 5.0f) mag = 6u;
        else mag = 7u;
    }
    return uint8_t(sign | mag);
}

// Independent host OCP NVF4 row encoder matching CUDA fp.cu::dense_requant_row_k<DstFmt=2>.
void host_quant_nvf4_row(const float * in_row, int cols, uint8_t * out_w, uint8_t * out_aux,
                         float * out_dq = nullptr) {
    const int ng = cols / 16;
    float amax = 0.0f;
    std::vector<float> clamped(static_cast<size_t>(cols));
    for (int c = 0; c < cols; ++c) {
        const float v = std::isnan(in_row[c]) ? 0.0f : std::clamp(in_row[c], -kMaxNvfp4Finite, kMaxNvfp4Finite);
        clamped[size_t(c)] = v;
        amax = std::max(amax, std::fabs(v));
    }
    const float gl = amax > 0.0f ? (amax / (6.0f * 256.0f)) : 1.0f;
    const float inv_gl = 1.0f / gl;
    const bool fin_inv_gl = std::isfinite(inv_gl);
    if (out_aux) std::memcpy(out_aux + size_t(ng), &gl, sizeof(gl));

    for (int g = 0; g < ng; ++g) {
        float gm = 0.0f;
        for (int j = 0; j < 16; ++j) gm = std::max(gm, std::fabs(clamped[size_t(g * 16 + j)]));
        const float sf = gm > 0.0f ? ((fin_inv_gl ? (gm * inv_gl) : (gm / gl)) / 6.0f) : 0.0f;
        uint8_t sc = 0u;
        if (sf > 0.0f) {
            sc = uint8_t(host_f32_to_e4m3_sat(sf) & 0x7Fu);
            if (sc > 0x7Eu) sc = 0x7Eu;
        }
        const float sc_f = host_e4m3_to_f32(sc);
        const float step = sc_f * gl;
        const float inv = step > 0.0f ? (1.0f / step) : 0.0f;
        const bool fin_inv = std::isfinite(inv);
        if (out_aux) out_aux[size_t(g)] = sc;
        for (int u = 0; u < 8; ++u) {
            const float s0 = step > 0.0f ? (fin_inv ? (clamped[size_t(g * 16 + 2 * u)] * inv) : (clamped[size_t(g * 16 + 2 * u)] / step)) : 0.0f;
            const float s1 = step > 0.0f ? (fin_inv ? (clamped[size_t(g * 16 + 2 * u + 1)] * inv) : (clamped[size_t(g * 16 + 2 * u + 1)] / step)) : 0.0f;
            const uint8_t lo = host_quant_e2m1(s0);
            const uint8_t hi = host_quant_e2m1(s1);
            if (out_w) out_w[size_t(g * 8 + u)] = uint8_t(lo | (hi << 4));
            if (out_dq) {
                out_dq[size_t(g * 16 + 2 * u)] = (host_e2m1_to_f32(lo) * sc_f) * gl;
                out_dq[size_t(g * 16 + 2 * u + 1)] = (host_e2m1_to_f32(hi) * sc_f) * gl;
            }
        }
    }
}

void make_nvf4_buffers(Rng & rng, int rows, int cols, std::vector<uint8_t> & w, std::vector<uint8_t> & aux,
                       std::vector<float> & ref_w, bool edge_blocks = false) {
    const int ng = cols / 16;
    const size_t w_rb = size_t(cols) / 2u;
    const size_t a_rb = size_t(ng) + 4u;
    w.assign(size_t(rows) * w_rb, 0u);
    aux.assign(size_t(rows) * a_rb, 0u);
    ref_w.resize(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        const float gl = (edge_blocks && r == 0) ? 0.025f : (0.005f + float(rng.next() % 40u) * 0.001f);
        uint8_t * wr = w.data() + size_t(r) * w_rb;
        uint8_t * ar = aux.data() + size_t(r) * a_rb;
        std::memcpy(ar + size_t(ng), &gl, sizeof(gl));
        for (int g = 0; g < ng; ++g) {
            const bool is_zero = edge_blocks && r == 0 && g == 0;
            const bool is_subnorm = edge_blocks && r == 0 && g == 1;
            // When edge_blocks is set, sweep every positive E4M3 code 0x00..0x7E across (r, g) to cover full LUT/FP8 paths.
            const uint8_t sc = is_zero ? 0u
                             : is_subnorm ? 3u
                             : edge_blocks ? uint8_t((size_t(r) * size_t(ng) + size_t(g)) % 0x7Fu)
                             : uint8_t(0x20u + (rng.next() % 0x30u));
            ar[size_t(g)] = sc;
            const float sc_f = host_e4m3_to_f32(sc);
            for (int u = 0; u < 8; ++u) {
                const uint8_t lo = is_zero ? 0u : uint8_t((edge_blocks && r == 0 && g == 1) ? (2 * u) : (rng.next() & 15u));
                const uint8_t hi = is_zero ? 0u : uint8_t((edge_blocks && r == 0 && g == 1) ? (2 * u + 1) : (rng.next() & 15u));
                wr[size_t(g * 8 + u)] = uint8_t(lo | (hi << 4));
                ref_w[size_t(r) * size_t(cols) + size_t(g * 16 + 2 * u)] = (host_e2m1_to_f32(lo) * sc_f) * gl;
                ref_w[size_t(r) * size_t(cols) + size_t(g * 16 + 2 * u + 1)] = (host_e2m1_to_f32(hi) * sc_f) * gl;
            }
        }
    }
}

std::vector<char> make_nvfp4g_raw(Rng & rng, int rows, int cols, std::vector<float> & ref_w, bool edge_blocks = false) {
    CHECK((cols % 128) == 0);
    std::vector<uint8_t> w, aux;
    make_nvf4_buffers(rng, rows, cols, w, aux, ref_w, edge_blocks);
    return nemochonk_test::nvfp4g_blocks(w, aux, rows, cols);
}

void test_registry_and_caps() {
    const WeightFormat * f_nvf4 = weight_format(kIdNvf4);
    const WeightFormat * f_nvg = weight_format(GGML_NVFP4G);
    CHECK(f_nvf4 != nullptr && f_nvg != nullptr);
    CHECK(std::string(f_nvf4->name()) == "NVF4");
    CHECK(std::string(f_nvg->name()) == "NVFP4G");
    CHECK(f_nvf4->basis() == Basis::Plain && f_nvg->basis() == Basis::Plain);
    CHECK(expert_weight_format(GGML_NVFP4G) == nullptr);
    CHECK(expert_weight_format(kIdNvf4) == nullptr);
    CHECK(f_nvg->runtime_expert_format() == f_nvf4);
    CHECK(!f_nvf4->has_gemm());
    CHECK(!f_nvf4->has_expert_matvec() && !f_nvf4->has_expert_gemm());
    CHECK(!f_nvf4->has_load_into() && !f_nvf4->has_row_split_load_into());
    CHECK(f_nvf4->has_matvec_ld());
    CHECK(f_nvf4->dequant_rows_h_align() == 1);
    CHECK(f_nvf4->row_bytes(96) == 48u && f_nvf4->aux_row_bytes(96) == 10u);
    CHECK(f_nvf4->row_bytes(48) == 0u && f_nvf4->aux_row_bytes(48) == 0u);
    CHECK(f_nvf4->row_bytes(-32) == 0u && f_nvf4->aux_row_bytes(-32) == 0u);
    CHECK(f_nvg->row_bytes(128) == 64u && f_nvg->aux_row_bytes(128) == 12u);
    CHECK(f_nvg->row_bytes(64) == 0u && f_nvg->aux_row_bytes(64) == 0u);

    // Unported Q4 / IQ4 formats stay unregistered (fail-closed at load).
    CHECK(weight_format(GGML_Q4_0) == nullptr);
    CHECK(weight_format(GGML_Q4_K) == nullptr);
    CHECK(weight_format(GGML_IQ4_NL) == nullptr);
    CHECK(weight_format(1001u) == nullptr);

    // Routed NVF4 experts must fail closed via check_expert_support().
    expect_throw<std::runtime_error>([&] { f_nvf4->check_expert_support(); });
    expect_throw<std::runtime_error>([&] { f_nvf4->load({}, 4, 64, [](const void *, size_t) { return nullptr; }, nullptr); });

    // NemoChonk NVFP4 dense-quant capability enabled on HIP; CUDA-only NVFP4 MMA stays false.
    CHECK(nemochonk_can_nvfp4_requant());
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::NvFp4);
    CHECK(!tqllm_cuda::nvfp4_mma_available());
    std::fprintf(stderr, "nvfp4-hip: registry + fail-closed caps OK\n");
}

void test_dense_requant_from_fp() {
    Rng rng{0x4101u};
    const int rows = 131, cols = 320;
    auto vals = rng.vec(size_t(rows) * size_t(cols), 1.5f);
    // Row 0: exact zero row -> gl == 1.0f, sc == 0, all codes 0.
    for (int c = 0; c < cols; ++c) vals[size_t(c)] = 0.0f;
    // Row 1: exact E2M1 quantization boundaries & exact representable signed midpoint ties (scaled so gl == 1.0).
    for (int c = 0; c < cols; ++c) vals[size_t(cols) + size_t(c)] = 0.0f;
    vals[size_t(cols) + 0] = 6.0f * 256.0f;  // forces gl == 1.0f, group 0 sc == 256.0
    static constexpr float kMid[16] = {
        0.0f, 0.20f, 0.30f, 0.70f, 0.80f, 1.20f, 1.30f, 1.70f,
        -1.80f, -2.40f, -2.60f, -3.40f, -3.60f, -4.90f, -5.10f, -6.0f,
    };
    for (int j = 0; j < 16; ++j) vals[size_t(cols) + 16u + size_t(j)] = kMid[j];
    // Group 2: all seven exact signed midpoints with unit group step (amax == 6.0 -> sc == 1.0):
    // >= thresholds map {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} -> codes {1,2,3,4,5,6,7} and negative mirrors -> {9..15}.
    static constexpr float kExactMid[16] = {
        6.0f, -6.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
        1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5.0f, -5.0f,
    };
    for (int j = 0; j < 16; ++j) vals[size_t(cols) + 32u + size_t(j)] = kExactMid[j];
    // Row 2: dynamic range contrast (large group 0 + tiny group 1).
    vals[2u * size_t(cols) + 0] = 100.0f;
    for (int j = 0; j < 16; ++j) vals[2u * size_t(cols) + 16u + size_t(j)] = (j % 2 ? -1e-4f : 1e-4f);

    for (bool src_bf16 : {true, false}) {
        std::vector<char> raw_fp(vals.size() * 2u);
        std::vector<float> src_exact(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            if (src_bf16) {
                const __nv_bfloat16 b = __float2bfloat16_rn(vals[i]);
                std::memcpy(raw_fp.data() + i * 2u, &b, 2u);
                src_exact[i] = __bfloat162float(b);
            } else {
                const __half h = __float2half_rn(vals[i]);
                std::memcpy(raw_fp.data() + i * 2u, &h, 2u);
                src_exact[i] = __half2float(h);
            }
        }

        OwnedPool pool;
        const Mat m = load_dense_requant(raw_fp.data(), src_bf16 ? GGML_BF16 : GGML_F16, rows, cols, /*dst_fmt=*/2,
                                         [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        CHECK(m.type == kIdNvf4 && m.fmt == weight_format(kIdNvf4) && m.rows == rows && m.cols == cols && m.aux != nullptr);

        const size_t w_rb = size_t(cols) / 2u;
        const size_t a_rb = size_t(cols) / 16u + 4u;
        std::vector<uint8_t> got_w(size_t(rows) * w_rb);
        std::vector<uint8_t> got_aux(size_t(rows) * a_rb);
        CHECK(cudaMemcpy(got_w.data(), m.p, got_w.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(got_aux.data(), m.aux, got_aux.size(), cudaMemcpyDeviceToHost) == cudaSuccess);

        std::vector<uint8_t> exp_w(w_rb), exp_aux(a_rb);
        for (int r = 0; r < rows; ++r) {
            host_quant_nvf4_row(src_exact.data() + size_t(r) * size_t(cols), cols, exp_w.data(), exp_aux.data());
            CHECK(std::memcmp(got_aux.data() + size_t(r) * a_rb, exp_aux.data(), a_rb) == 0);
            CHECK(std::memcmp(got_w.data() + size_t(r) * w_rb, exp_w.data(), w_rb) == 0);
        }
        // Explicitly assert exact packed codes on row 1 group 2 (unit step == 1.0, exact >= midpoint ties).
        static constexpr uint8_t kExpExactMidBytes[8] = {0xF7u, 0x91u, 0xA2u, 0xB3u, 0xC4u, 0xD5u, 0xE6u, 0xF7u};
        CHECK(got_aux[a_rb + 2u] == 0x38u);
        CHECK(std::memcmp(got_w.data() + w_rb + 16u, kExpExactMidBytes, 8u) == 0);
    }

    // Exceptional-input boundedness: max F16 (+/-65504), large BF16 (+/-16777216), +/-Inf, NaN, all-NaN -> finite.
    for (bool src_bf16 : {true, false}) {
        const int erows = 5, ecols = 64;
        std::vector<float> ev(size_t(erows) * size_t(ecols), 0.0f);
        ev[0] = 65504.0f; ev[1] = -65504.0f; ev[2] = 1000.0f;
        ev[ecols + 0] = src_bf16 ? 16777216.0f : 65504.0f; ev[ecols + 1] = -ev[ecols];
        ev[2 * ecols + 0] = std::numeric_limits<float>::infinity();
        ev[2 * ecols + 1] = -std::numeric_limits<float>::infinity();
        ev[2 * ecols + 2] = 12.0f;
        ev[3 * ecols + 0] = std::numeric_limits<float>::quiet_NaN();
        ev[3 * ecols + 1] = 3.0f;
        for (int c = 0; c < ecols; ++c) ev[4 * ecols + c] = std::numeric_limits<float>::quiet_NaN();  // row 4: all-NaN -> 0
        std::vector<char> raw_e(ev.size() * 2u);
        for (size_t i = 0; i < ev.size(); ++i) {
            if (src_bf16) {
                const __nv_bfloat16 b = __float2bfloat16_rn(ev[i]);
                std::memcpy(raw_e.data() + i * 2u, &b, 2u);
            } else {
                const __half h = __float2half_rn(ev[i]);
                std::memcpy(raw_e.data() + i * 2u, &h, 2u);
            }
        }
        OwnedPool pool;
        const Mat me = load_dense_requant(raw_e.data(), src_bf16 ? GGML_BF16 : GGML_F16, erows, ecols, 2,
                                          [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        const size_t a_rb = size_t(ecols) / 16u + 4u;
        std::vector<uint8_t> aux_e(size_t(erows) * a_rb);
        CHECK(cudaMemcpy(aux_e.data(), me.aux, aux_e.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < erows; ++r) {
            float gl = 0.0f;
            std::memcpy(&gl, aux_e.data() + size_t(r) * a_rb + size_t(ecols) / 16u, 4u);
            CHECK(std::isfinite(gl) && gl > 0.0f && gl <= 40.0f);
            for (int g = 0; g < ecols / 16; ++g) {
                const uint8_t sc = aux_e[size_t(r) * a_rb + size_t(g)];
                CHECK(sc <= 0x7Eu);
            }
        }
        // Row 4 (all-NaN) must produce gl == 1.0f and zero scales.
        float gl_nan = 0.0f;
        std::memcpy(&gl_nan, aux_e.data() + 4u * a_rb + size_t(ecols) / 16u, 4u);
        CHECK(gl_nan == 1.0f && aux_e[4u * a_rb] == 0u);
        DevBuf<__half> d_dq{size_t(erows) * size_t(ecols)};
        me.fmt->dequant_h(me, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_dq = d_dq.download(size_t(erows) * size_t(ecols));
        for (__half hv : h_dq) CHECK(std::isfinite(__half2float(hv)));
    }

    // Tiny BF16 rows (2^-118 and 2^-130) where 1/gl and 1/step overflow FP32: direct division fallback stays accurate in matvec_f32.
    {
        const int trows = 2, tcols = 64;
        std::vector<__nv_bfloat16> src_t(size_t(trows) * size_t(tcols), __float2bfloat16_rn(0.0f));
        const float a0 = std::ldexp(1.0f, -118);
        const float a1 = std::ldexp(1.0f, -130);
        src_t[0] = __float2bfloat16_rn(a0);
        src_t[size_t(tcols)] = __float2bfloat16_rn(a1);
        std::vector<char> raw_t(src_t.size() * 2u);
        std::memcpy(raw_t.data(), src_t.data(), raw_t.size());
        OwnedPool pool;
        const Mat mt = load_dense_requant(raw_t.data(), GGML_BF16, trows, tcols, 2,
                                          [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        std::vector<__half> x_one(size_t(tcols), __float2half_rn(0.0f));
        x_one[0] = __float2half_rn(1.0f);
        DevBuf<__half> d_x{x_one.size()};
        d_x.upload(x_one);
        DevBuf<float> d_y{size_t(trows)};
        mt.fmt->matvec_f32(mt, d_x.p, d_y.p, 1, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto y = d_y.download(size_t(trows));
        CHECK(std::isfinite(y[0]) && std::fabs(y[0] - a0) <= a0 * 0.05f);
        CHECK(std::isfinite(y[1]) && std::fabs(y[1] - a1) <= a1 * 0.05f);
    }

    // Chunked launch for rows > 65535 (r0 = 0 and r0 = 65535) for both requant and dequant_h.
    {
        const int big_rows = 65540, big_cols = 64;
        std::vector<__nv_bfloat16> src_h(size_t(big_rows) * size_t(big_cols), __float2bfloat16_rn(0.0f));
        for (int r : {0, 65534, 65535, 65539}) {
            src_h[size_t(r) * size_t(big_cols) + 0] = __float2bfloat16_rn(6.0f * 256.0f);
            src_h[size_t(r) * size_t(big_cols) + 16] = __float2bfloat16_rn(float((r % 5) + 1));
        }
        const size_t w_rb = size_t(big_cols) / 2u;
        const size_t a_rb = size_t(big_cols) / 16u + 4u;
        DevBuf<__nv_bfloat16> d_src{src_h.size()};
        DevBuf<uint8_t> d_w{size_t(big_rows) * w_rb};
        DevBuf<uint8_t> d_a{size_t(big_rows) * a_rb};
        DevBuf<__half> d_dq{size_t(big_rows) * size_t(big_cols)};
        d_src.upload(src_h);
        tqllm_cuda::dense_requant_from_fp(true, 2, d_src.p, d_w.p, d_a.p, big_rows, big_cols, nullptr);
        const Mat m_big{d_w.p, kIdNvf4, big_rows, big_cols, d_a.p, weight_format(kIdNvf4)};
        m_big.fmt->dequant_h(m_big, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gw = d_w.download(size_t(big_rows) * w_rb);
        const auto ga = d_a.download(size_t(big_rows) * a_rb);
        const auto gdq = d_dq.download(size_t(big_rows) * size_t(big_cols));
        std::vector<uint8_t> ew(w_rb), ea(a_rb);
        std::vector<float> edq(static_cast<size_t>(big_cols));
        for (int r : {0, 65534, 65535, 65539}) {
            std::vector<float> row_f(static_cast<size_t>(big_cols));
            for (int c = 0; c < big_cols; ++c) row_f[size_t(c)] = __bfloat162float(src_h[size_t(r) * size_t(big_cols) + size_t(c)]);
            host_quant_nvf4_row(row_f.data(), big_cols, ew.data(), ea.data(), edq.data());
            CHECK(std::memcmp(gw.data() + size_t(r) * w_rb, ew.data(), w_rb) == 0);
            CHECK(std::memcmp(ga.data() + size_t(r) * a_rb, ea.data(), a_rb) == 0);
            for (int c = 0; c < big_cols; ++c) {
                check_f16_equal_zero_tolerant(hbits(gdq[size_t(r) * size_t(big_cols) + size_t(c)]),
                                              hbits(__float2half_rn(edq[size_t(c)])));
            }
        }
    }

    // Invalid-argument refusals on dst_fmt == 2.
    DevBuf<uint8_t> dummy{64};
    expect_throw<std::invalid_argument>([&] {
        tqllm_cuda::dense_requant_from_fp(true, 2, dummy.p, dummy.p, dummy.p, 1, 32, nullptr);
    });
    expect_throw<std::invalid_argument>([&] {
        tqllm_cuda::dense_requant_from_fp(true, 2, dummy.p, dummy.p, nullptr, 1, 64, nullptr);
    });
    expect_throw<std::invalid_argument>([&] {
        tqllm_cuda::dense_requant_from_fp(true, 2, dummy.p, dummy.p, dummy.p, 0, 64, nullptr);
    });
    expect_throw<std::invalid_argument>([&] {
        tqllm_cuda::dense_requant_from_fp(true, 2, nullptr, dummy.p, dummy.p, 1, 64, nullptr);
    });
    std::fprintf(stderr, "nvfp4-hip: dense_requant_from_fp (exact BF16/F16 + Inf/NaN + rows>65535 + refusals) OK\n");
}

void test_nvfp4g_loader_and_dequant() {
    Rng rng{0x4202u};
    const WeightFormat * f_nvf4 = weight_format(kIdNvf4);
    const WeightFormat * f_nvg = weight_format(GGML_NVFP4G);
    CHECK(f_nvf4 && f_nvg);

    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{17, 128}, {64, 1408}, {33, 4096}}) {
        std::vector<float> ref_w;
        const auto raw = make_nvfp4g_raw(rng, rows, cols, ref_w, /*edge_blocks=*/true);
        OwnedPool pool;
        const Mat m = f_nvg->load(raw, rows, cols, pool.uploader(), nullptr);
        CHECK(m.type == kIdNvf4 && m.fmt == f_nvf4 && m.rows == rows && m.cols == cols && m.aux != nullptr);

        DevBuf<__half> d_dq{size_t(rows) * size_t(cols)};
        f_nvf4->dequant_h(m, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_dq = d_dq.download(size_t(rows) * size_t(cols));
        for (size_t i = 0; i < ref_w.size(); ++i) {
            check_f16_equal_zero_tolerant(hbits(h_dq[i]), hbits(__float2half_rn(ref_w[i])));
        }

        // row_range() + dequant_rows_h() into unaligned destination offset (+1 half).
        const int r0 = rows / 3, nr = std::max(1, rows / 2);
        const Mat sub = f_nvf4->row_range(m, r0, nr);
        CHECK(sub.rows == nr && sub.cols == cols && sub.fmt == f_nvf4);
        DevBuf<__half> d_sub{size_t(nr) * size_t(cols) + 3u};
        DevBuf<__half> d_rr{size_t(nr) * size_t(cols)};
        CHECK(f_nvf4->dequant_rows_h(m, d_sub.p + 1, r0, nr, nullptr));
        f_nvf4->dequant_h(sub, d_rr.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_sub = d_sub.download(size_t(nr) * size_t(cols) + 3u);
        const auto h_rr = d_rr.download(size_t(nr) * size_t(cols));
        for (int r = 0; r < nr; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint16_t exp = hbits(__float2half_rn(ref_w[size_t(r0 + r) * size_t(cols) + size_t(c)]));
                check_f16_equal_zero_tolerant(hbits(h_sub[1u + size_t(r) * size_t(cols) + size_t(c)]), exp);
                check_f16_equal_zero_tolerant(hbits(h_rr[size_t(r) * size_t(cols) + size_t(c)]), exp);
            }
        }
        // Out-of-range row_range / dequant_rows_h refusal.
        CHECK(!f_nvf4->dequant_rows_h(m, d_rr.p, rows, 1, nullptr));
        CHECK(!f_nvf4->dequant_rows_h(m, d_rr.p, 0, 0, nullptr));
        expect_throw<std::invalid_argument>([&] { (void) f_nvf4->row_range(m, rows, 1); });
    }

    // Non-128 cols (cols=96 -> aux stride 10, cols=32 -> aux stride 6): exercises 2-byte-aligned global scales
    // on even rows, 2-byte-aligned row aux bases on odd rows, dequant_h, dequant_rows_h, row_range, and matvec_f32.
    for (int cols : {96, 32}) {
        const int rows = 15;
        std::vector<uint8_t> w, aux;
        std::vector<float> ref_w;
        make_nvf4_buffers(rng, rows, cols, w, aux, ref_w, /*edge_blocks=*/true);
        DevBuf<uint8_t> d_w{w.size()}, d_a{aux.size()};
        d_w.upload(w);
        d_a.upload(aux);
        const Mat m{d_w.p, kIdNvf4, rows, cols, d_a.p, f_nvf4};
        DevBuf<__half> d_dq{size_t(rows) * size_t(cols)};
        f_nvf4->dequant_h(m, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_dq = d_dq.download(size_t(rows) * size_t(cols));
        for (size_t i = 0; i < ref_w.size(); ++i) {
            check_f16_equal_zero_tolerant(hbits(h_dq[i]), hbits(__float2half_rn(ref_w[i])));
        }

        // Odd row0 = 1 gives a 2-byte-aligned sub.aux pointer (row0 * 10 = 10 or row0 * 6 = 6).
        const int r0 = 1, nr = 5;
        DevBuf<__half> d_sub{size_t(nr) * size_t(cols) + 2u};
        CHECK(f_nvf4->dequant_rows_h(m, d_sub.p + 1, r0, nr, nullptr));
        const Mat sub = f_nvf4->row_range(m, r0, nr);
        std::vector<__half> xh(static_cast<size_t>(cols));
        for (int c = 0; c < cols; ++c) xh[size_t(c)] = __float2half_rn(0.125f * float((c % 7) - 3));
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        DevBuf<float> d_y{size_t(nr)};
        f_nvf4->matvec_f32(sub, d_x.p, d_y.p, 1, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_sub = d_sub.download(size_t(nr) * size_t(cols) + 2u);
        CHECK(std::memcmp(h_sub.data() + 1, h_dq.data() + size_t(r0) * size_t(cols),
                          size_t(nr) * size_t(cols) * sizeof(__half)) == 0);
        const auto got_y = d_y.download(size_t(nr));
        std::vector<float> sub_ref(ref_w.begin() + ptrdiff_t(r0 * cols), ref_w.begin() + ptrdiff_t((r0 + nr) * cols));
        CHECK(max_diff(got_y, ref_matvec(sub_ref, xh, nr, cols, 1)) < 1e-4);
    }

    // CUDA multiplication-order regressions in dequant_h:
    //   1. gl = 2^127, E4M3 scale = 0x40 (2.0), zero code -> 0.0 (no intermediate scale overflow 0 * Inf = NaN).
    //   2. gl = 0x39807b43, E4M3 scale = 0x39 (1.125), nibble 7 (6.0) -> exact CUDA FP16 bits 0x16c7 (not 0x16c6).
    {
        std::vector<uint8_t> w(16u, 0u), aux(6u, 0u);
        const float huge_gl = std::ldexp(1.0f, 127);
        aux[0] = 0x40u;
        std::memcpy(aux.data() + 2u, &huge_gl, 4u);
        DevBuf<uint8_t> d_w{w.size()}, d_a{aux.size()};
        d_w.upload(w);
        d_a.upload(aux);
        const Mat m1{d_w.p, kIdNvf4, 1, 32, d_a.p, f_nvf4};
        DevBuf<__half> d_dq{32u};
        f_nvf4->dequant_h(m1, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto dq1 = d_dq.download(32u);
        for (__half hv : dq1) CHECK(std::isfinite(__half2float(hv)) && __half2float(hv) == 0.0f);

        w[0] = 0x07u;  // col 0 = nibble 7 (6.0)
        aux[0] = 0x39u;
        const uint32_t gl_bits = 0x39807b43u;
        std::memcpy(aux.data() + 2u, &gl_bits, 4u);
        d_w.upload(w);
        d_a.upload(aux);
        f_nvf4->dequant_h(m1, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(hbits(d_dq.download(1u)[0]) == 0x16c7u);
    }

    // NVFP4G loader refusals: mixed global scale, non-finite global scale, NaN E4M3 scale, bad cols, bad byte size.
    {
        std::vector<float> unused;
        auto raw_ok = make_nvfp4g_raw(rng, 2, 256, unused);
        OwnedPool pool;
        {
            auto raw_mix = raw_ok;
            const float other_gl = 9.5f;
            std::memcpy(raw_mix.data() + 76u, &other_gl, 4u);  // row 0 block 1 disagrees with block 0
            expect_throw<std::runtime_error>([&] { (void) f_nvg->load(raw_mix, 2, 256, pool.uploader(), nullptr); });
        }
        {
            auto raw_inf = raw_ok;
            const float inf_gl = std::numeric_limits<float>::infinity();
            std::memcpy(raw_inf.data(), &inf_gl, 4u);
            std::memcpy(raw_inf.data() + 76u, &inf_gl, 4u);
            expect_throw<std::runtime_error>([&] { (void) f_nvg->load(raw_inf, 2, 256, pool.uploader(), nullptr); });
        }
        {
            auto raw_nan_sc = raw_ok;
            raw_nan_sc[4u] = char(0x7Fu);  // E4M3 NaN
            expect_throw<std::runtime_error>([&] { (void) f_nvg->load(raw_nan_sc, 2, 256, pool.uploader(), nullptr); });
        }
        expect_throw<std::invalid_argument>([&] { (void) f_nvg->load(raw_ok, 2, 192, pool.uploader(), nullptr); });
        auto raw_short = raw_ok;
        raw_short.pop_back();
        expect_throw<std::invalid_argument>([&] { (void) f_nvg->load(raw_short, 2, 256, pool.uploader(), nullptr); });
    }

    // Invalid-argument refusals on matvec / matvec_ld / dequant_h.
    {
        std::vector<float> unused;
        const auto raw = make_nvfp4g_raw(rng, 4, 128, unused);
        OwnedPool pool;
        const Mat m = f_nvg->load(raw, 4, 128, pool.uploader(), nullptr);
        DevBuf<__half> d_x{128};
        DevBuf<float> d_yf{4};
        DevBuf<__nv_bfloat16> d_yb{4};
        DevBuf<__half> d_dq{4u * 128u};
        expect_throw<std::invalid_argument>([&] { f_nvf4->matvec_f32(m, d_x.p, d_yf.p, 0, nullptr); });
        expect_throw<std::invalid_argument>([&] { (void) f_nvf4->matvec_ld(m, d_x.p, d_yb.p, 1, 3, nullptr); });
        Mat bad_k = m;
        bad_k.cols = 48;
        expect_throw<std::invalid_argument>([&] { f_nvf4->matvec_f32(bad_k, d_x.p, d_yf.p, 1, nullptr); });
        expect_throw<std::invalid_argument>([&] { f_nvf4->dequant_h(bad_k, d_dq.p, nullptr); });
    }
    std::fprintf(stderr, "nvfp4-hip: NVFP4G loader + dequant_h / dequant_rows_h / row_range + refusals OK\n");
}

void test_matvec_invariance_and_graph() {
    Rng rng{0x4303u};
    const WeightFormat * f_nvf4 = weight_format(kIdNvf4);
    CHECK(f_nvf4 != nullptr);

    struct Shape { int rows, cols, n; bool check_unaligned; };
    // Covers: non-64 cols (96, aux stride 10) + blockIdx.y>0 (n=35), splitk4 + blockIdx.y>0 (256x2048 n=35),
    // RDNA4 512m cliff shapes (splitk4: 509/512/2048; non-splitk4: 2033->gx=509, 4096->gx=1024), and splitk4 boundary (2052).
    const std::vector<Shape> shapes = {
        {37, 96, 35, true},
        {256, 2048, 35, true},
        {509, 2048, 4, false},
        {512, 2048, 4, false},
        {2033, 512, 4, false},
        {2048, 4096, 4, false},
        {2052, 4096, 4, false},
        {4096, 4096, 2, false},
    };

    double worst_err = 0.0;
    for (const auto & sh : shapes) {
        std::vector<uint8_t> w, aux;
        std::vector<float> ref_w;
        make_nvf4_buffers(rng, sh.rows, sh.cols, w, aux, ref_w, sh.cols == 96);
        DevBuf<uint8_t> d_w{w.size()}, d_a{aux.size()};
        d_w.upload(w);
        d_a.upload(aux);
        const Mat m{d_w.p, kIdNvf4, sh.rows, sh.cols, d_a.p, f_nvf4};

        const auto xf = rng.vec(size_t(sh.n) * size_t(sh.cols), 0.75f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);

        const auto ref = ref_matvec(ref_w, xh, sh.rows, sh.cols, sh.n);
        DevBuf<float> d_yf{size_t(sh.n) * size_t(sh.rows)};
        DevBuf<__nv_bfloat16> d_yb{size_t(sh.n) * size_t(sh.rows)};
        f_nvf4->matvec_f32(m, d_x.p, d_yf.p, sh.n, nullptr);
        f_nvf4->matvec(m, d_x.p, d_yb.p, sh.n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto yf = d_yf.download(ref.size());
        const auto yb = d_yb.download(ref.size());
        const double err = max_diff(yf, ref);
        worst_err = std::max(worst_err, err);
        CHECK(err < 1e-2);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(__bfloat16_as_ushort(yb[i]) == __bfloat16_as_ushort(__float2bfloat16_rn(yf[i])));
        }

        // Batch-width bit invariance across narrow launches (including every column of n=35 vs n=1/8/16).
        DevBuf<float> d_y1{size_t(sh.rows)};
        for (int c = 0; c < sh.n; c += (sh.n > 16 ? 1 : sh.n)) {
            f_nvf4->matvec_f32(m, d_x.p + size_t(c) * size_t(sh.cols), d_y1.p, 1, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto y1 = d_y1.download(size_t(sh.rows));
            CHECK(std::memcmp(y1.data(), yf.data() + size_t(c) * size_t(sh.rows), size_t(sh.rows) * sizeof(float)) == 0);
        }
        if (sh.n >= 16) {
            for (int nw : {8, 16}) {
                DevBuf<float> d_yn{size_t(nw) * size_t(sh.rows)};
                f_nvf4->matvec_f32(m, d_x.p, d_yn.p, nw, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto yn = d_yn.download(size_t(nw) * size_t(sh.rows));
                CHECK(std::memcmp(yn.data(), yf.data(), size_t(nw) * size_t(sh.rows) * sizeof(float)) == 0);
            }
        }

        {
            const int ldy = sh.rows + 17;
            const __nv_bfloat16 sentinel = __float2bfloat16_rn(-19.5f);
            std::vector<__nv_bfloat16> init_ld(size_t(sh.n) * size_t(ldy), sentinel);
            DevBuf<__nv_bfloat16> d_ld{init_ld.size()};
            d_ld.upload(init_ld);
            CHECK(f_nvf4->matvec_ld(m, d_x.p, d_ld.p, sh.n, ldy, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got_ld = d_ld.download(init_ld.size());
            for (int c = 0; c < sh.n; ++c) {
                for (int r = 0; r < sh.rows; ++r) {
                    CHECK(__bfloat16_as_ushort(got_ld[size_t(c) * size_t(ldy) + size_t(r)]) ==
                          __bfloat16_as_ushort(yb[size_t(c) * size_t(sh.rows) + size_t(r)]));
                }
                for (int r = sh.rows; r < ldy; ++r) {
                    CHECK(__bfloat16_as_ushort(got_ld[size_t(c) * size_t(ldy) + size_t(r)]) ==
                          __bfloat16_as_ushort(sentinel));
                }
            }
        }

        if (sh.check_unaligned) {
            // Unaligned x (+1 half) and unaligned w (+1 byte): exercises scalar fallback and splitk4 alignment guard.
            DevBuf<__half> d_xu{xh.size() + 4u};
            CHECK(cudaMemcpy(d_xu.p + 1, xh.data(), xh.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
            DevBuf<uint8_t> d_wu{w.size() + 4u};
            CHECK(cudaMemcpy(d_wu.p + 1, w.data(), w.size(), cudaMemcpyHostToDevice) == cudaSuccess);
            const Mat m_wu{d_wu.p + 1, kIdNvf4, sh.rows, sh.cols, d_a.p, f_nvf4};
            DevBuf<float> d_yu{ref.size()}, d_ywu{ref.size()};
            f_nvf4->matvec_f32(m, d_xu.p + 1, d_yu.p, sh.n, nullptr);
            f_nvf4->matvec_f32(m_wu, d_x.p, d_ywu.p, sh.n, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto yu = d_yu.download(ref.size());
            const auto ywu = d_ywu.download(ref.size());
            if (sh.cols < 2048) {
                CHECK(std::memcmp(yu.data(), yf.data(), ref.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(ywu.data(), yf.data(), ref.size() * sizeof(float)) == 0);
            } else {
                CHECK(max_diff(yu, ref) < 1e-2 && max_diff(ywu, ref) < 1e-2);
            }
        }

        // HIP Graph capture + multi-replay on splitk4 shape (256x2048); poison and verify BOTH outputs.
        if (sh.rows == 256 && sh.cols == 2048) {
            DevBuf<__half> d_dq_ref{size_t(sh.rows) * size_t(sh.cols)};
            f_nvf4->dequant_h(m, d_dq_ref.p, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto dq_ref = d_dq_ref.download(size_t(sh.rows) * size_t(sh.cols));

            ScopedStream st;
            DevBuf<float> d_yg{ref.size()};
            DevBuf<__half> d_dg{size_t(sh.rows) * size_t(sh.cols)};
            cudaGraph_t gr = capture_graph(st.s, [&] {
                f_nvf4->matvec_f32(m, d_x.p, d_yg.p, sh.n, st.s);
                f_nvf4->dequant_h(m, d_dg.p, st.s);
            });
            GraphExec gx(instantiate_graph(gr));
            for (int rep = 0; rep < 3; ++rep) {
                CHECK(cudaMemsetAsync(d_yg.p, 0xA5, ref.size() * sizeof(float), st.s) == cudaSuccess);
                CHECK(cudaMemsetAsync(d_dg.p, 0x5A, dq_ref.size() * sizeof(__half), st.s) == cudaSuccess);
                CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                const auto yg = d_yg.download(ref.size());
                const auto dg = d_dg.download(dq_ref.size());
                CHECK(std::memcmp(yg.data(), yf.data(), ref.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(dg.data(), dq_ref.data(), dq_ref.size() * sizeof(__half)) == 0);
            }
        }
    }

    // LM-head scale shape (rows=131072 -> gx=32768 -> padded 32776) with trailing canary rows.
    {
        const int rows = 131072, cols = 64, n = 2, ldy = rows + 16;
        std::vector<uint8_t> w, aux;
        std::vector<float> ref_w;
        make_nvf4_buffers(rng, rows, cols, w, aux, ref_w);
        DevBuf<uint8_t> d_w{w.size()}, d_a{aux.size()};
        d_w.upload(w);
        d_a.upload(aux);
        const Mat m{d_w.p, kIdNvf4, rows, cols, d_a.p, f_nvf4};
        const auto xf = rng.vec(size_t(n) * size_t(cols), 0.75f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        const __nv_bfloat16 sentinel = __float2bfloat16_rn(-11.25f);
        std::vector<__nv_bfloat16> init_ld(size_t(n) * size_t(ldy), sentinel);
        DevBuf<__nv_bfloat16> d_ld{init_ld.size()};
        d_ld.upload(init_ld);
        CHECK(f_nvf4->matvec_ld(m, d_x.p, d_ld.p, n, ldy, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = d_ld.download(init_ld.size());
        for (int c = 0; c < n; ++c) {
            for (int r : {0, 1, 65535, 65536, rows - 1}) {
                double acc = 0.0;
                for (int k = 0; k < cols; ++k) {
                    acc += double(ref_w[size_t(r) * size_t(cols) + size_t(k)]) *
                           double(__half2float(xh[size_t(c) * size_t(cols) + size_t(k)]));
                }
                const float g = __bfloat162float(got[size_t(c) * size_t(ldy) + size_t(r)]);
                const float rf = __bfloat162float(__float2bfloat16_rn(float(acc)));
                CHECK(std::fabs(g - rf) <= std::max(2e-2f, std::fabs(rf) * 2e-2f));
            }
            for (int r = rows; r < ldy; ++r) {
                CHECK(__bfloat16_as_ushort(got[size_t(c) * size_t(ldy) + size_t(r)]) == __bfloat16_as_ushort(sentinel));
            }
        }
    }
    std::fprintf(stderr, "nvfp4-hip: matvec/matvec_ld/splitk4/multi-tile/cliff/LM-head/unaligned/graph OK (worst_err=%.6f)\n",
                 worst_err);
}

// Requantizes eligible dense BF16/F16 tensors in a NemoChonk GGUF through the host NVF4 oracle (rounded back to BF16)
// so NemoChonkCpuRef produces an independent NVF4-quantized reference for --dense-quant nvfp4.
GgufFile requant_nemochonk_gguf_to_nvf4_bf16(const GgufFile & src) {
    GgufFile out = src;
    int n_quant = 0;
    for (auto & [name, t] : out.tensors) {
        if (t.ne.size() != 2 || (t.type != GGML_BF16 && t.type != GGML_F16)) continue;
        if (name == "token_embd.weight" || nemochonk_name_is_dense_quant_sensitive(name)) continue;
        const int cols = int(t.ne[0]), rows = int(t.ne[1]);
        if (!nemochonk_should_quantize_dense_mat(t.type, rows, cols, NemoChonkDenseQuant::NvFp4, false)) continue;
        const std::vector<char> raw = out.read(t);
        std::vector<float> row_in(static_cast<size_t>(cols)), row_dq(static_cast<size_t>(cols));
        auto bf_out = std::make_shared<std::vector<char>>(size_t(rows) * size_t(cols) * 2u);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const size_t idx = size_t(r) * size_t(cols) + size_t(c);
                if (t.type == GGML_BF16) {
                    __nv_bfloat16 b{};
                    std::memcpy(&b, raw.data() + idx * 2u, 2u);
                    row_in[size_t(c)] = __bfloat162float(b);
                } else {
                    __half h{};
                    std::memcpy(&h, raw.data() + idx * 2u, 2u);
                    row_in[size_t(c)] = __half2float(h);
                }
            }
            host_quant_nvf4_row(row_in.data(), cols, nullptr, nullptr, row_dq.data());
            for (int c = 0; c < cols; ++c) {
                const size_t idx = size_t(r) * size_t(cols) + size_t(c);
                const __nv_bfloat16 b = __float2bfloat16_rn(row_dq[size_t(c)]);
                std::memcpy(bf_out->data() + idx * 2u, &b, 2u);
            }
        }
        t.type = GGML_BF16;
        t.bytes = bf_out->size();
        t.make = [bf_out] { return *bf_out; };
        ++n_quant;
    }
    CHECK(n_quant >= 18);
    return out;
}

void test_nemochonk_dense_quant_nvfp4_e2e() {
    using namespace nemochonk_test;
    ScopedTempDir tmp("tqllm_test_nvfp4_hip_");

    constexpr int latent = 128, ff_exp = 256, ctx = 64;
    GgufWriter gw = mini_nemochonk(latent, ff_exp, ctx, [](GgufWriter & g, nemochonk_test::Rng & rng, const std::string & pl) {
        add_mxfp4_experts(g, rng, pl, latent, ff_exp);
    });
    const auto gguf_path = tmp.dir / "mini_nvfp4_dq.gguf";
    gw.write(gguf_path.string());

    const GgufFile g = gguf_open(gguf_path.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);

    const std::vector<int32_t> ids = {3, 17, 5, 42, 9, 31, 12, 4, 22, 8, 19, 11, 7, 25, 51, 39, 14, 28, 6, 33};
    const std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    const int V = cfg.vocab;

    NemoChonkCpuRef cpu_bf16(g, cfg);
    const auto ref_bf16 = cpu_bf16.forward_sequence(ids);
    const GgufFile g_nv_ref = requant_nemochonk_gguf_to_nvf4_bf16(g);
    NemoChonkCpuRef cpu_nv(g_nv_ref, cfg);
    const auto ref_nv = cpu_nv.forward_sequence(ids);

    // 1. Compare --dense-quant off vs nvfp4 vs auto (auto must stay conservative and NOT pick nvfp4).
    EngineOptions opts_off;
    opts_off.fit = false;
    opts_off.fit_target_mb = 64;
    opts_off.dense_quant = "off";
    Model m_off(gguf_path.string(), "", uint32_t(ctx), 1, opts_off);

    EngineOptions opts_nv = opts_off;
    opts_nv.dense_quant = "nvfp4";
    Model m_nv(gguf_path.string(), "", uint32_t(ctx), 1, opts_nv);

    EngineOptions opts_auto = opts_off;
    opts_auto.dense_quant = "auto";
    Model m_auto(gguf_path.string(), "", uint32_t(ctx), 1, opts_auto);

    std::vector<float> lg_off, lg_nv, lg_auto;
    m_off.spec_begin(u_ids, 1u, 0);
    CHECK(m_off.first_logits(lg_off));
    (void) m_off.spec_finish();

    m_nv.spec_begin(u_ids, 1u, 0);
    CHECK(m_nv.first_logits(lg_nv));
    const auto spec_nv = m_nv.spec_finish();

    m_auto.spec_begin(u_ids, 1u, 0);
    CHECK(m_auto.first_logits(lg_auto));
    (void) m_auto.spec_finish();

    CHECK(spec_nv.size() == 1u && lg_nv.size() == size_t(V));
    CHECK(std::memcmp(lg_nv.data(), lg_off.data(), lg_nv.size() * sizeof(float)) != 0);
    CHECK(std::memcmp(lg_nv.data(), lg_auto.data(), lg_nv.size() * sizeof(float)) != 0);

    std::vector<float> ref_bf16_last(ref_bf16.end() - ptrdiff_t(V), ref_bf16.end());
    std::vector<float> ref_nv_last(ref_nv.end() - ptrdiff_t(V), ref_nv.end());
    const double cos_pf_bf16 = cosine(ref_bf16_last, lg_nv);
    const double cos_pf_nv = cosine(ref_nv_last, lg_nv);
    CHECK(cos_pf_bf16 > 0.90 && cos_pf_nv > 0.999);

    // 2. Direct engine with NemoChonkDenseQuant::NvFp4: incremental decode (20 steps) + HIP graph capture/replay + verify.
    auto eng = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                     size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                     NemoChonkDenseQuant::NvFp4);
    std::vector<float> step_logits(size_t(u_ids.size()) * size_t(V));
    std::vector<uint32_t> nv_greedy(u_ids.size());
    for (size_t t = 0; t < u_ids.size(); ++t) {
        nv_greedy[t] = eng->step(u_ids[t], uint32_t(t), true, nullptr);
        CHECK(cudaMemcpy(step_logits.data() + t * size_t(V), eng->logits(), size_t(V) * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    const auto gs = nemochonk_decode_graph_stats(*eng);
    CHECK(gs.captures >= 1u && gs.replays > 0u);
    const double cos_dec_nv = cosine(ref_nv, step_logits);
    CHECK(cos_dec_nv > 0.999);
    std::vector<float> dec_last(step_logits.end() - ptrdiff_t(V), step_logits.end());
    const double pf_vs_dec = max_diff(dec_last, lg_nv);
    CHECK(pf_vs_dec < 0.05 && nv_greedy.back() == spec_nv[0]);

    // 3. 4-token verify + commit + continuation must agree with incremental decode.
    for (size_t t = 0; t < 6; ++t) (void) eng->step(u_ids[t], uint32_t(t), false, nullptr);
    uint32_t v_next[4] = {};
    eng->verify(u_ids.data() + 6, 4, 6u, v_next);
    for (int i = 0; i < 4; ++i) CHECK(v_next[i] == nv_greedy[size_t(6 + i)]);
    eng->commit(2);
    CHECK(eng->step(u_ids[8], 8u, true, nullptr) == nv_greedy[8]);
    CHECK(eng->step(u_ids[9], 9u, true, nullptr) == nv_greedy[9]);

    // 4. Stored GGML_NVFP4G dense tensors in a NemoChonk GGUF (loaded with --dense-quant off):
    //    exercise BOTH batched prefill (n=20, permanent dequant_half + dequant_h + hipBLASLt GEMM) AND single-token decode.
    {
        GgufFile g_nvg_stored = g;
        nemochonk_cuda_test::Rng qrng{0x4404u};
        for (const char * nm : {"output.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.2.attn_q.weight"}) {
            auto & t = g_nvg_stored.tensors.at(nm);
            const int c_dim = int(t.ne[0]), r_dim = int(t.ne[1]);
            std::vector<float> unused_ref;
            auto raw = std::make_shared<std::vector<char>>(make_nvfp4g_raw(qrng, r_dim, c_dim, unused_ref));
            t.type = GGML_NVFP4G;
            t.bytes = raw->size();
            t.make = [raw] { return *raw; };
        }
        NemoChonkCpuRef ref_st(g_nvg_stored, cfg);
        const auto ref_st_logits = ref_st.forward_sequence(ids);
        auto eng_st = make_nemochonk_engine(g_nvg_stored, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                            size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                            NemoChonkDenseQuant::Off);
        std::vector<float> st_pf;
        eng_st->spec_begin(u_ids, 1u, 0);
        CHECK(eng_st->first_logits(st_pf));
        (void) eng_st->spec_finish(nullptr);

        std::vector<float> st_last(static_cast<size_t>(V));
        for (size_t t = 0; t < u_ids.size(); ++t) (void) eng_st->step(u_ids[t], uint32_t(t), t + 1 == u_ids.size(), nullptr);
        CHECK(cudaMemcpy(st_last.data(), eng_st->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> ref_st_last(ref_st_logits.end() - ptrdiff_t(V), ref_st_logits.end());
        CHECK(cosine(ref_st_last, st_pf) > 0.9999);
        CHECK(cosine(ref_st_last, st_last) > 0.9999);
        CHECK(max_diff(st_pf, st_last) < 0.05);
    }

    // 5. End-to-end load refusal for GGML_NVFP4G routed expert tensors on HIP (fail-closed with explicit diagnostic).
    {
        GgufWriter gw_bad = mini_nemochonk(latent, ff_exp, ctx, [](GgufWriter & gw_e, nemochonk_test::Rng & rng, const std::string & pl) {
            auto make_exp_nvg = [&](int rows, int cols) {
                const size_t nb = size_t(MiniDims::n_exp) * size_t(rows) * size_t(cols / 128);
                std::vector<char> raw(nb * 76u, 0);
                const float gl = 0.01f;
                for (size_t b = 0; b < nb; ++b) {
                    uint8_t * blk = reinterpret_cast<uint8_t *>(raw.data()) + b * 76u;
                    std::memcpy(blk, &gl, 4u);
                    for (int g = 0; g < 8; ++g) blk[4u + size_t(g)] = 0x38u;
                    for (int j = 0; j < 64; ++j) blk[12u + size_t(j)] = uint8_t(rng.next_u32() & 0xFFu);
                }
                return raw;
            };
            gw_e.add_tensor(pl + "ffn_up_exps.weight", GGML_NVFP4G, {latent, ff_exp, MiniDims::n_exp}, make_exp_nvg(ff_exp, latent));
            gw_e.add_tensor(pl + "ffn_down_exps.weight", GGML_NVFP4G, {ff_exp, latent, MiniDims::n_exp}, make_exp_nvg(latent, ff_exp));
        });
        const auto bad_path = tmp.dir / "mini_nvfp4g_exps_bad.gguf";
        gw_bad.write(bad_path.string());
        bool refused = false;
        try {
            Model m_bad(bad_path.string(), "", uint32_t(ctx), 1, opts_off);
        } catch (const std::runtime_error & e) {
            refused = std::string(e.what()).find("unsupported routed expert") != std::string::npos;
        }
        CHECK(refused);
    }

    std::fprintf(stderr,
                 "nvfp4-hip: NemoChonk --dense-quant nvfp4 != off/auto + stored NVFP4G + expert refusal OK "
                 "(cos_pf_bf16=%.4f cos_pf_nv=%.6f cos_dec_nv=%.6f pf_vs_dec=%.5f graph=%llu/%llu)\n",
                 cos_pf_bf16, cos_pf_nv, cos_dec_nv, pf_vs_dec,
                 static_cast<unsigned long long>(gs.captures), static_cast<unsigned long long>(gs.replays));
}

}  // namespace

int main() {
    if (tqllm::hip_select_wave32_device() < 0) {
        std::puts("SKIP: no wave32 RDNA3/RDNA4 HIP device available");
        return 77;
    }

    test_registry_and_caps();
    test_dense_requant_from_fp();
    test_nvfp4g_loader_and_dequant();
    test_matvec_invariance_and_graph();
    test_nemochonk_dense_quant_nvfp4_e2e();
    std::puts("PASS: nvfp4-hip");
    return 0;
}
