// AMD ROCm/HIP unit, graph-capture, and end-to-end NemoChonk parity tests for NVF4 / GGML_NVFP4G dense and routed-expert weights.
#include "cpu_iq.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include "hip_dense_test_util.hpp"
#include "hip_test_device.hpp"
#include "moe_kernels.cuh"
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
using nemochonk_cuda_test::round_bf16;

namespace {

inline double bf16_ulp(float v) {
    const float av = std::fabs(v);
    if (av == 0.0f) return 0.0;
    int exp = 0;
    (void) std::frexp(av, &exp);
    return double(std::ldexp(1.0f, std::max(exp - 8, -133)));
}

template <typename T>
void check_bits_eq(const std::vector<T> & a, const std::vector<T> & b) {
    CHECK(a.size() == b.size());
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

std::vector<__half> rand_f16_vec(Rng & rng, size_t count, float amp) {
    const auto xf = rng.vec(count, amp);
    std::vector<__half> xh(count);
    for (size_t i = 0; i < count; ++i) xh[i] = __float2half_rn(xf[i]);
    return xh;
}

void check_bf16_near(float got, float ref_bf) {
    CHECK(std::isfinite(got) && std::fabs(double(got) - double(ref_bf)) <= bf16_ulp(ref_bf) * 1.01 + 1e-4);
}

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
    CHECK(expert_weight_format(GGML_NVFP4G) == f_nvg);
    CHECK(expert_weight_format(kIdNvf4) == f_nvf4);
    CHECK(f_nvg->runtime_expert_format() == f_nvf4);
    CHECK(!f_nvf4->has_gemm());
    CHECK(f_nvf4->has_expert_matvec() && f_nvf4->has_expert_matvec2());
    CHECK(f_nvf4->has_expert_dedup() && f_nvf4->has_expert_gemm());
    CHECK(f_nvg->has_load_into() && f_nvg->has_row_split_load_into());
    CHECK(!f_nvf4->has_load_into() && !f_nvf4->has_row_split_load_into());
    CHECK(f_nvf4->has_matvec_ld());
    CHECK(f_nvf4->dequant_rows_h_align() == 1);
    CHECK(f_nvf4->row_bytes(96) == 48u && f_nvf4->aux_row_bytes(96) == 10u);
    CHECK(f_nvf4->row_bytes(48) == 0u && f_nvf4->aux_row_bytes(48) == 0u);
    CHECK(f_nvf4->row_bytes(-32) == 0u && f_nvf4->aux_row_bytes(-32) == 0u);
    CHECK(f_nvg->row_bytes(128) == 64u && f_nvg->aux_row_bytes(128) == 12u);
    CHECK(f_nvg->row_bytes(64) == 0u && f_nvg->aux_row_bytes(64) == 0u);

    // Unported Q4 / K-quant formats stay unregistered (fail-closed at load).
    CHECK(weight_format(GGML_Q4_0) == nullptr);
    CHECK(weight_format(GGML_Q3_K) == nullptr);
    CHECK(weight_format(GGML_IQ3_S) == nullptr);
    CHECK(weight_format(1001u) == nullptr);

    // Routed NVF4 / NVFP4G expert support checks succeed on wave32 HIP; direct NVF4::load() stays refused.
    f_nvf4->check_expert_support();
    f_nvg->check_expert_support();
    expect_throw<std::runtime_error>([&] { f_nvf4->load({}, 4, 64, [](const void *, size_t) { return nullptr; }, nullptr); });

    // NemoChonk NVFP4 dense-quant capability enabled on HIP; CUDA-only NVFP4 MMA stays false.
    CHECK(nemochonk_can_nvfp4_requant());
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::NvFp4);
    CHECK(!tqllm_cuda::nvfp4_mma_available());
    std::fprintf(stderr, "nvfp4-hip: registry + routed-expert caps OK\n");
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

    // NVFP4G::load_into() full + row-split (matching MixedExpertCache::repack_half) + 1-row zero probe + refusals.
    {
        for (auto [rows, cols] : std::vector<std::pair<int, int>>{{24, 256}, {16, 1408}}) {
            std::vector<float> ref_w;
            const auto raw = make_nvfp4g_raw(rng, rows, cols, ref_w, /*edge_blocks=*/true);
            OwnedPool pool;
            const Mat m_load = f_nvg->load(raw, rows, cols, pool.uploader(), nullptr);
            const size_t w_bytes = size_t(rows) * f_nvg->row_bytes(cols);
            const size_t a_bytes = size_t(rows) * f_nvg->aux_row_bytes(cols);
            std::vector<uint8_t> exp_w(w_bytes), exp_a(a_bytes);
            CHECK(cudaMemcpy(exp_w.data(), m_load.p, w_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(exp_a.data(), m_load.aux, a_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);

            std::vector<uint8_t> got_w(w_bytes, 0xCCu), got_a(a_bytes, 0xCCu);
            Mat m_into{};
            CHECK(f_nvg->load_into(raw.data(), raw.size(), rows, cols,
                                   got_w.data(), got_w.size(), got_a.data(), got_a.size(), m_into));
            CHECK(m_into.p == got_w.data() && m_into.aux == got_a.data() &&
                  m_into.type == kIdNvf4 && m_into.fmt == f_nvf4 && m_into.rows == rows && m_into.cols == cols);
            CHECK(got_w == exp_w && got_a == exp_a);

            // Row-split load_into (two rows/2 halves) must match full load_into byte-for-byte.
            std::vector<uint8_t> split_w(w_bytes, 0xDDu), split_a(a_bytes, 0xDDu);
            const int half_r = rows / 2;
            const size_t half_raw = raw.size() / 2u, half_w = w_bytes / 2u, half_a = a_bytes / 2u;
            for (int part = 0; part < 2; ++part) {
                Mat mp{};
                CHECK(f_nvg->load_into(raw.data() + size_t(part) * half_raw, half_raw, half_r, cols,
                                       split_w.data() + size_t(part) * half_w, half_w,
                                       split_a.data() + size_t(part) * half_a, half_a, mp));
                CHECK(mp.fmt == f_nvf4 && mp.type == kIdNvf4 && mp.rows == half_r && mp.cols == cols);
            }
            CHECK(split_w == exp_w && split_a == exp_a);

            // Binary compatibility with HostTierCpuExec's cpu_iq AVX2+scalar NVFP4G matmul on load_into() output.
            if (cols == 256) {
                const auto xf = rng.vec(static_cast<size_t>(cols), 0.25f);
                const float * xp[1] = {xf.data()};
                std::vector<float> y_cpu(static_cast<size_t>(rows), 0.0f);
                float * yp[1] = {y_cpu.data()};
                tqllm::cpu::iq_bank_matmul(GGML_NVFP4G, got_w.data(), got_a.data(), cols, xp, 1, 0, rows, yp);
                for (int r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < cols; ++c) {
                        acc += double(ref_w[size_t(r) * size_t(cols) + size_t(c)]) * double(xf[size_t(c)]);
                    }
                    CHECK(std::isfinite(y_cpu[size_t(r)]) && std::fabs(double(y_cpu[size_t(r)]) - acc) < 1e-4);
                }
            }
        }
        // Negative finite E4M3 scales (0x80..0xFE) + negative finite gl: load_into() and GPU matvec match host oracle.
        {
            const int rows = 4, cols = 128;
            std::vector<uint8_t> w(size_t(rows) * 64u), aux(size_t(rows) * 12u);
            std::vector<float> ref_w(size_t(rows) * size_t(cols));
            for (int r = 0; r < rows; ++r) {
                const float gl = -0.02f * float(r + 1);
                std::memcpy(aux.data() + size_t(r) * 12u + 8u, &gl, 4u);
                for (int g = 0; g < 8; ++g) {
                    const uint8_t sc = uint8_t(0x80u | ((0x28u + r * 8 + g) & 0x7Eu));  // negative finite E4M3
                    aux[size_t(r) * 12u + size_t(g)] = sc;
                    const float sc_f = host_e4m3_to_f32(sc);
                    for (int u = 0; u < 8; ++u) {
                        const uint8_t lo = uint8_t((r + g + 2 * u) & 15u);
                        const uint8_t hi = uint8_t((r + g + 2 * u + 1) & 15u);
                        w[size_t(r) * 64u + size_t(g * 8 + u)] = uint8_t(lo | (hi << 4));
                        ref_w[size_t(r) * size_t(cols) + size_t(g * 16 + 2 * u)] = (host_e2m1_to_f32(lo) * sc_f) * gl;
                        ref_w[size_t(r) * size_t(cols) + size_t(g * 16 + 2 * u + 1)] = (host_e2m1_to_f32(hi) * sc_f) * gl;
                    }
                }
            }
            const auto raw = nemochonk_test::nvfp4g_blocks(w, aux, rows, cols);
            std::vector<uint8_t> gw(w.size()), ga(aux.size());
            Mat mo{};
            CHECK(f_nvg->load_into(raw.data(), raw.size(), rows, cols, gw.data(), gw.size(), ga.data(), ga.size(), mo));
            CHECK(gw == w && ga == aux);
            DevBuf<uint8_t> d_w{gw.size()}, d_a{ga.size()};
            d_w.upload(gw); d_a.upload(ga);
            const auto xh = rand_f16_vec(rng, static_cast<size_t>(cols), 0.5f);
            DevBuf<__half> d_x{xh.size()};
            d_x.upload(xh);
            DevBuf<float> d_y{size_t(rows)};
            const Mat mn{d_w.p, kIdNvf4, rows, cols, d_a.p, f_nvf4};
            f_nvf4->matvec_f32(mn, d_x.p, d_y.p, 1, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(max_diff(d_y.download(size_t(rows)), ref_matvec(ref_w, xh, rows, cols, 1)) < 1e-4);
        }
        // Single-row zero probe (MixedExpertCache::State::probe_one_projection path).
        {
            const int cols = 256;
            const std::vector<char> zraw(size_t(cols / 128) * 76u, 0);
            std::vector<uint8_t> zw(f_nvg->row_bytes(cols), 0xFFu), za(f_nvg->aux_row_bytes(cols), 0xFFu);
            Mat mz{};
            CHECK(f_nvg->load_into(zraw.data(), zraw.size(), 1, cols, zw.data(), zw.size(), za.data(), za.size(), mz));
            CHECK(mz.fmt == f_nvf4 && mz.type == kIdNvf4);
            for (uint8_t b : zw) CHECK(b == 0u);
            for (uint8_t b : za) CHECK(b == 0u);
        }
        // load_into refusals must return false cleanly.
        {
            std::vector<float> unused;
            auto raw = make_nvfp4g_raw(rng, 2, 256, unused);
            std::vector<uint8_t> w(2u * f_nvg->row_bytes(256)), a(2u * f_nvg->aux_row_bytes(256));
            Mat mo{};
            CHECK(!f_nvg->load_into(nullptr, raw.size(), 2, 256, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_nvg->load_into(raw.data(), raw.size(), 2, 256, nullptr, w.size(), a.data(), a.size(), mo));
            CHECK(!f_nvg->load_into(raw.data(), raw.size(), 2, 256, w.data(), w.size(), nullptr, a.size(), mo));
            CHECK(!f_nvg->load_into(raw.data(), raw.size(), 0, 256, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_nvg->load_into(raw.data(), raw.size(), 2, 192, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_nvg->load_into(raw.data(), raw.size() - 1u, 2, 256, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_nvg->load_into(raw.data(), raw.size(), 2, 256, w.data(), w.size() - 1u, a.data(), a.size(), mo));
            CHECK(!f_nvg->load_into(raw.data(), raw.size(), 2, 256, w.data(), w.size(), a.data(), a.size() - 1u, mo));
            auto mix = raw;
            const float diff_gl = 3.25f;
            std::memcpy(mix.data() + 76u, &diff_gl, 4u);
            CHECK(!f_nvg->load_into(mix.data(), mix.size(), 2, 256, w.data(), w.size(), a.data(), a.size(), mo));
            for (float bad_gl : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
                auto bad_raw = raw;
                std::memcpy(bad_raw.data(), &bad_gl, 4u);
                std::memcpy(bad_raw.data() + 76u, &bad_gl, 4u);
                CHECK(!f_nvg->load_into(bad_raw.data(), bad_raw.size(), 2, 256, w.data(), w.size(), a.data(), a.size(), mo));
            }
            auto nan_sc = raw;
            nan_sc[4u] = char(0xFFu);
            CHECK(!f_nvg->load_into(nan_sc.data(), nan_sc.size(), 2, 256, w.data(), w.size(), a.data(), a.size(), mo));
        }
    }
    std::fprintf(stderr, "nvfp4-hip: NVFP4G loader + load_into (full/row-split/zero-probe) + dequant + refusals OK\n");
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

void test_nvfp4_expert_matvec(Rng & rng, const WeightFormat * f_nvf4) {
    // Covers kW=8 (k=32 nb=1<kW, k=96 2B-aligned aux stride 10B, k=256 rows=41 & rows=1 wave32 smask),
    // kW=16 (k=1024), kW=32 (k=3072), dedup nc=1/2/4, per_expert=false/true, -1 & out-of-range e==E sentinels,
    // bank-bounds / format / alignment refusals, and dynamic-routing HIP graph replay.
    static constexpr std::pair<int, int> kExpCases[] = {
        {32, 9}, {96, 17}, {256, 41}, {256, 1}, {1024, 41}, {3072, 41},
    };
    const __nv_bfloat16 sentinel = __float2bfloat16_rn(-5.25f);
    for (const auto [k, rows] : kExpCases) {
        const int E = 4, n = 5, topk = 2, total = n * topk;
        std::vector<uint8_t> wa, aa, wb, ab;
        std::vector<float> ref_a, ref_b;
        make_nvf4_buffers(rng, E * rows, k, wa, aa, ref_a, k == 96);
        make_nvf4_buffers(rng, E * rows, k, wb, ab, ref_b, k == 96);
        const auto xh = rand_f16_vec(rng, size_t(total) * size_t(k), 0.15f);
        // Expert 0 appears 4x (nc=4 LDS path), expert 1 appears 2x (nc=2 reg path), expert 2 appears 1x (nc=1),
        // expert 3 appears twice on the same token, and slot 5 is -1 (untouched sentinel).
        const std::vector<int> ids = {0, 1, 0, 2, 0, -1, 1, 0, 3, 3};
        const std::vector<int> slot_of = {0, 1, 2, 3};
        std::vector<__nv_bfloat16> init_y(size_t(total) * size_t(rows), sentinel);

        DevBuf<uint8_t> d_wa{wa.size()}, d_aa{aa.size()}, d_wb{wb.size()}, d_ab{ab.size()};
        DevBuf<__half> d_x{xh.size()};
        DevBuf<int> d_ids{ids.size()}, d_slot_of{slot_of.size()}, d_slots{size_t(total)};
        DevBuf<int> d_dmap_gu{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
        DevBuf<int> d_dmap_dn{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
        DevBuf<__nv_bfloat16> d_ya{init_y.size()}, d_yb{init_y.size()};
        DevBuf<__nv_bfloat16> d_ya2{init_y.size()}, d_yb2{init_y.size()};
        DevBuf<__nv_bfloat16> d_yda{init_y.size()}, d_ydb{init_y.size()}, d_yd1{init_y.size()};
        DevBuf<__nv_bfloat16> d_ype{init_y.size()}, d_ydpe{init_y.size()};
        d_wa.upload(wa); d_aa.upload(aa); d_wb.upload(wb); d_ab.upload(ab);
        d_x.upload(xh); d_ids.upload(ids); d_slot_of.upload(slot_of);
        d_ya.upload(init_y); d_yb.upload(init_y); d_ya2.upload(init_y); d_yb2.upload(init_y);
        d_yda.upload(init_y); d_ydb.upload(init_y); d_yd1.upload(init_y);
        d_ype.upload(init_y); d_ydpe.upload(init_y);

        const Mat ma{d_wa.p, kIdNvf4, E * rows, k, d_aa.p, f_nvf4};
        const Mat mb{d_wb.p, kIdNvf4, E * rows, k, d_ab.p, f_nvf4};
        f_nvf4->expert_matvec(ma, d_x.p, d_ya.p, rows, d_ids.p, n, topk, false, nullptr);
        f_nvf4->expert_matvec(mb, d_x.p, d_yb.p, rows, d_ids.p, n, topk, false, nullptr);
        f_nvf4->expert_matvec2(ma, mb, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
        tqllm_cuda::moe_dedup_maps(d_ids.p, d_slot_of.p, total, topk, d_slots.p, d_dmap_gu.p, d_dmap_dn.p, total, nullptr);
        f_nvf4->expert_matvec_dedup(ma, d_x.p, d_yd1.p, rows, d_dmap_gu.p, total, nullptr);
        f_nvf4->expert_matvec_dedup2(ma, mb, d_x.p, d_yda.p, d_ydb.p, rows, d_dmap_gu.p, total, nullptr);
        f_nvf4->expert_matvec(ma, d_x.p, d_ype.p, rows, d_ids.p, n, topk, true, nullptr);
        f_nvf4->expert_matvec_dedup(ma, d_x.p, d_ydpe.p, rows, d_dmap_dn.p, total, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto ya = d_ya.download(init_y.size());
        const auto yb = d_yb.download(init_y.size());
        const auto ype = d_ype.download(init_y.size());
        check_bits_eq(ya, d_ya2.download(init_y.size()));
        check_bits_eq(yb, d_yb2.download(init_y.size()));
        check_bits_eq(ya, d_yd1.download(init_y.size()));
        check_bits_eq(ya, d_yda.download(init_y.size()));
        check_bits_eq(yb, d_ydb.download(init_y.size()));
        check_bits_eq(ype, d_ydpe.download(init_y.size()));

        for (int a = 0; a < total; ++a) {
            const int e = ids[size_t(a)];
            const int xr_sh = a / topk;
            for (int r = 0; r < rows; ++r) {
                const size_t y_idx = size_t(a) * size_t(rows) + size_t(r);
                if (e < 0) {
                    CHECK(__bfloat16_as_ushort(ya[y_idx]) == __bfloat16_as_ushort(sentinel));
                    CHECK(__bfloat16_as_ushort(yb[y_idx]) == __bfloat16_as_ushort(sentinel));
                    CHECK(__bfloat16_as_ushort(ype[y_idx]) == __bfloat16_as_ushort(sentinel));
                    continue;
                }
                double acc_a = 0.0, acc_b = 0.0, acc_p = 0.0;
                for (int j = 0; j < k; ++j) {
                    const double xs = double(__half2float(xh[size_t(xr_sh) * size_t(k) + size_t(j)]));
                    const double xp = double(__half2float(xh[size_t(a) * size_t(k) + size_t(j)]));
                    const double wa_v = double(ref_a[(size_t(e) * size_t(rows) + size_t(r)) * size_t(k) + size_t(j)]);
                    const double wb_v = double(ref_b[(size_t(e) * size_t(rows) + size_t(r)) * size_t(k) + size_t(j)]);
                    acc_a += wa_v * xs;
                    acc_b += wb_v * xs;
                    acc_p += wa_v * xp;
                }
                check_bf16_near(__bfloat162float(ya[y_idx]), round_bf16(float(acc_a)));
                check_bf16_near(__bfloat162float(yb[y_idx]), round_bf16(float(acc_b)));
                check_bf16_near(__bfloat162float(ype[y_idx]), round_bf16(float(acc_p)));
            }
        }

        if (k == 256 && rows == 41) {
            // Alignment, bank-bounds, paired-format, and mismatched-shape refusals.
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec(ma, d_x.p + 1, d_ya.p, rows, d_ids.p, n, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec_dedup(ma, d_x.p + 1, d_yd1.p, rows, d_dmap_gu.p, total, nullptr);
            });
            Mat ma_unalign = ma;
            ma_unalign.p = d_wa.p + 1;
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec(ma_unalign, d_x.p, d_ya.p, rows, d_ids.p, n, topk, false, nullptr);
            });
            Mat mb_unalign = mb;
            mb_unalign.p = d_wb.p + 1;
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec2(ma, mb_unalign, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec(ma, d_x.p, d_ya.p, E * rows + 1, d_ids.p, n, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec_dedup(ma, d_x.p, d_yd1.p, E * rows + 1, d_dmap_gu.p, total, nullptr);
            });
            Mat mb_short = mb;
            mb_short.rows = rows;  // a.rows (4*41) != b.rows (41)
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec2(ma, mb_short, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec_dedup2(ma, mb_short, d_x.p, d_yda.p, d_ydb.p, rows, d_dmap_gu.p, total, nullptr);
            });
            Mat mb_fmt = mb;
            mb_fmt.fmt = weight_format(GGML_NVFP4G);
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec2(ma, mb_fmt, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
            });
            Mat mb_cols = mb;
            mb_cols.cols = k - 32;
            expect_throw<std::runtime_error>([&] {
                f_nvf4->expert_matvec2(ma, mb_cols, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
            });
            expect_throw<std::runtime_error>([&] {
                f_nvf4->expert_matvec_dedup2(ma, mb_cols, d_x.p, d_yda.p, d_ydb.p, rows, d_dmap_gu.p, total, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_nvf4->expert_matvec(ma, d_x.p, d_ya.p, rows, d_ids.p, 32768, 2, false, nullptr);
            });

            // One-past-end device slot ID (e == E) must be skipped safely leaving the sentinel untouched.
            {
                std::vector<int> oob_ids = ids;
                oob_ids[5] = E;  // one-past-end slot ID
                DevBuf<int> d_oob_ids{oob_ids.size()};
                d_oob_ids.upload(oob_ids);
                DevBuf<__nv_bfloat16> d_yoob{init_y.size()};
                d_yoob.upload(init_y);
                f_nvf4->expert_matvec(ma, d_x.p, d_yoob.p, rows, d_oob_ids.p, n, topk, false, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                check_bits_eq(d_yoob.download(init_y.size()), ya);

                std::vector<int> oob_dmap(size_t(tqllm_cuda::kDedupStride), 0);
                oob_dmap[0] = E; oob_dmap[1] = 1; oob_dmap[2] = 0; oob_dmap[2 + tqllm_cuda::kDedupCols] = 5;
                DevBuf<int> d_oob_dmap{oob_dmap.size()};
                d_oob_dmap.upload(oob_dmap);
                d_yoob.upload(init_y);
                f_nvf4->expert_matvec_dedup(ma, d_x.p, d_yoob.p, rows, d_oob_dmap.p, 1, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                check_bits_eq(d_yoob.download(init_y.size()), init_y);
            }

            // HIP Graph capture + poisoned replays including dynamic routing mutation on replay #2.
            {
                ScopedStream st;
                DevBuf<int> d_gids{ids.size()};
                d_gids.upload(ids);
                DevBuf<__nv_bfloat16> d_ga{init_y.size()}, d_gb{init_y.size()}, d_gda{init_y.size()}, d_gdb{init_y.size()};
                cudaGraph_t gr = capture_graph(st.s, [&] {
                    f_nvf4->expert_matvec2(ma, mb, d_x.p, d_ga.p, d_gb.p, rows, d_gids.p, n, topk, st.s);
                    f_nvf4->expert_matvec_dedup2(ma, mb, d_x.p, d_gda.p, d_gdb.p, rows, d_dmap_gu.p, total, st.s);
                });
                GraphExec gx(instantiate_graph(gr));
                for (int rep = 0; rep < 2; ++rep) {
                    d_ga.upload(init_y); d_gb.upload(init_y); d_gda.upload(init_y); d_gdb.upload(init_y);
                    CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                    CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                    check_bits_eq(d_ga.download(init_y.size()), ya);
                    check_bits_eq(d_gb.download(init_y.size()), yb);
                    check_bits_eq(d_gda.download(init_y.size()), ya);
                    check_bits_eq(d_gdb.download(init_y.size()), yb);
                }
                // Mutate routing IDs (swap slot 0 -> expert 2, slot 5 -> expert 1) and replay without re-capture.
                std::vector<int> ids2 = ids;
                ids2[0] = 2; ids2[5] = 1;
                d_gids.upload(ids2);
                d_ga.upload(init_y); d_gb.upload(init_y);
                CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                DevBuf<__nv_bfloat16> d_ref2a{init_y.size()}, d_ref2b{init_y.size()};
                d_ref2a.upload(init_y); d_ref2b.upload(init_y);
                f_nvf4->expert_matvec2(ma, mb, d_x.p, d_ref2a.p, d_ref2b.p, rows, d_gids.p, n, topk, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                check_bits_eq(d_ga.download(init_y.size()), d_ref2a.download(init_y.size()));
                check_bits_eq(d_gb.download(init_y.size()), d_ref2b.download(init_y.size()));
            }
        }
    }

    // Dedup boundary cases: groups=129 > kDedupGridGroups (active at 0 and 128), nc=8 (max kDedupCols),
    // nc=0 (no-op), rec[1]=10 (>8 clamped to 8), plus RDNA4 512m cliff shape (rows=2048, k=2080 -> gx=512 -> 520).
    {
        const int E = 2, rows = 17, k = 128, n_tok = 10, groups = 129;
        std::vector<uint8_t> w, aux;
        std::vector<float> ref_w;
        make_nvf4_buffers(rng, E * rows, k, w, aux, ref_w);
        const auto xh = rand_f16_vec(rng, size_t(n_tok) * size_t(k), 0.2f);
        constexpr int kDC = tqllm_cuda::kDedupCols;
        constexpr int kDS = tqllm_cuda::kDedupStride;
        std::vector<int> dmap(size_t(groups) * size_t(kDS), -1);
        dmap[0] = 0; dmap[1] = 10;  // clamped to kDC=8 -> writes out rows 0..7, leaves 8 untouched
        for (int c = 0; c < kDC; ++c) { dmap[size_t(2 + c)] = c; dmap[size_t(2 + kDC + c)] = c; }
        dmap[size_t(kDS) + 0] = 0; dmap[size_t(kDS) + 1] = 0;  // nc=0 no-op
        dmap[128u * size_t(kDS) + 0] = 1;  // second grid-stride pass of blockIdx.y==0
        dmap[128u * size_t(kDS) + 1] = 1;
        dmap[128u * size_t(kDS) + 2] = 9;
        dmap[128u * size_t(kDS) + 2 + kDC] = 9;

        std::vector<__nv_bfloat16> init_y(size_t(n_tok) * size_t(rows), sentinel);
        DevBuf<uint8_t> d_w{w.size()}, d_a{aux.size()};
        DevBuf<__half> d_x{xh.size()};
        DevBuf<int> d_dmap{dmap.size()};
        DevBuf<__nv_bfloat16> d_yd{init_y.size()}, d_ym{init_y.size()};
        d_w.upload(w); d_a.upload(aux); d_x.upload(xh); d_dmap.upload(dmap);
        d_yd.upload(init_y); d_ym.upload(init_y);
        const Mat m{d_w.p, kIdNvf4, E * rows, k, d_a.p, f_nvf4};
        f_nvf4->expert_matvec_dedup(m, d_x.p, d_yd.p, rows, d_dmap.p, groups, nullptr);
        const std::vector<int> ids_ref = {0, 0, 0, 0, 0, 0, 0, 0, -1, 1};
        DevBuf<int> d_ids_ref{ids_ref.size()};
        d_ids_ref.upload(ids_ref);
        f_nvf4->expert_matvec(m, d_x.p, d_ym.p, rows, d_ids_ref.p, n_tok, 1, true, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto yd = d_yd.download(init_y.size());
        check_bits_eq(yd, d_ym.download(init_y.size()));
        for (int r = 0; r < rows; ++r) {
            CHECK(__bfloat16_as_ushort(yd[8u * size_t(rows) + size_t(r)]) == __bfloat16_as_ushort(sentinel));
        }

        // RDNA4 512m cliff padding in dispatch_subwave (rows=2048, k=2080 -> kW=32 -> gx=512 -> padded 520).
        const int cr = 2048, ck = 2080;
        std::vector<uint8_t> cw, ca;
        std::vector<float> cref_w;
        make_nvf4_buffers(rng, cr, ck, cw, ca, cref_w);
        const auto cxh = rand_f16_vec(rng, static_cast<size_t>(ck), 0.1f);
        DevBuf<uint8_t> d_cw{cw.size()}, d_ca{ca.size()};
        DevBuf<__half> d_cx{cxh.size()};
        DevBuf<int> d_cids{1u};
        const std::vector<int> cids = {0};
        d_cw.upload(cw); d_ca.upload(ca); d_cx.upload(cxh); d_cids.upload(cids);
        std::vector<__nv_bfloat16> cy_init(size_t(cr) + 32u, sentinel);
        DevBuf<__nv_bfloat16> d_cy{cy_init.size()};
        d_cy.upload(cy_init);
        const Mat cm{d_cw.p, kIdNvf4, cr, ck, d_ca.p, f_nvf4};
        f_nvf4->expert_matvec(cm, d_cx.p, d_cy.p, cr, d_cids.p, 1, 1, false, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto cy = d_cy.download(cy_init.size());
        for (int r : {0, 511, 1024, 2047}) {
            double acc = 0.0;
            for (int j = 0; j < ck; ++j) {
                acc += double(cref_w[size_t(r) * size_t(ck) + size_t(j)]) * double(__half2float(cxh[size_t(j)]));
            }
            check_bf16_near(__bfloat162float(cy[size_t(r)]), round_bf16(float(acc)));
        }
        for (int r = cr; r < cr + 32; ++r) {
            CHECK(__bfloat16_as_ushort(cy[size_t(r)]) == __bfloat16_as_ushort(sentinel));
        }
    }
}

void test_nvfp4_expert_gemm(Rng & rng, const WeightFormat * f_nvf4) {
    // All 1..4 WMMA col-group counts, interior -1 sentinels, trailing canary, per_expert=false/true,
    // clamp>0 & clamp<=0 (bit-exact when clamp==0), non-64 k=96 (2B-aligned aux stride 10B),
    // counts>cap clamping against validated cap output, negative/zero counts, refusals, and dynamic graph replay.
    for (auto [rows, k] : std::vector<std::pair<int, int>>{{135, 1024}, {19, 96}}) {
        const int E = 8, topk = 2;
        const std::vector<int> h_counts = {0, 1, 17, 32, 43, 49, 64, 130};
        const int cap = 130;
        int total_asg = 0;
        for (int c : h_counts) total_asg += c;
        const int out_rows = total_asg + 1;  // trailing canary row must remain untouched
        std::vector<int> h_groups(size_t(E) * size_t(cap), -1);
        int cur = 0;
        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                if ((e == 2 && j == 5) || (e == 5 && j == 33)) continue;
                h_groups[size_t(e) * size_t(cap) + size_t(j)] = cur++;
            }
        }
        std::vector<uint8_t> w, aux;
        std::vector<float> ref_w;
        make_nvf4_buffers(rng, E * rows, k, w, aux, ref_w, k == 96);
        const auto xh = rand_f16_vec(rng, size_t(total_asg) * size_t(k), 0.12f);

        const size_t y_elems = size_t(out_rows) * size_t(rows);
        DevBuf<uint8_t> d_w{w.size()}, d_a{aux.size()};
        DevBuf<__half> d_x{xh.size()}, d_yact{y_elems}, d_yact_dev{y_elems};
        DevBuf<int> d_cnt{h_counts.size()}, d_grp{h_groups.size()};
        DevBuf<__nv_bfloat16> d_ydev{y_elems}, d_yhost{y_elems};
        d_w.upload(w); d_a.upload(aux); d_x.upload(xh); d_cnt.upload(h_counts); d_grp.upload(h_groups);
        const Mat m{d_w.p, kIdNvf4, E * rows, k, d_a.p, f_nvf4};

        if (k == 1024) {
            // Empty capacity/experts return cleanly with null pointers; negative dimensions are rejected.
            CHECK(f_nvf4->expert_gemm(m, d_x.p, d_ydev.p, rows, nullptr, nullptr, 0, E, topk, false, nullptr));
            CHECK(f_nvf4->expert_gemm(m, d_x.p, d_ydev.p, rows, nullptr, nullptr, cap, 0, topk, false, nullptr));
            expect_throw<std::invalid_argument>([&] {
                (void) f_nvf4->expert_gemm(m, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, -1, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_nvf4->expert_gemm(m, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, -1, topk, false, nullptr);
            });
            // Bank-bounds & alignment refusals across all 3 GEMM hooks (both x+1 and w+1).
            expect_throw<std::invalid_argument>([&] {
                (void) f_nvf4->expert_gemm(m, d_x.p, d_ydev.p, rows + 1, d_cnt.p, d_grp.p, cap, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_nvf4->expert_gemm_with_host_counts(m, d_x.p, d_ydev.p, rows + 1, d_cnt.p, h_counts.data(),
                                                           d_grp.p, cap, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_nvf4->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_yact.p, rows + 1, 16.0f, d_cnt.p,
                                                              h_counts.data(), d_grp.p, cap, E, topk, false, nullptr);
            });
            Mat m_unalign = m;
            m_unalign.p = d_w.p + 1;
            expect_throw<std::invalid_argument>([&] {
                (void) f_nvf4->expert_gemm(m_unalign, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, E, topk, false, nullptr);
            });
            for (const int * hc : {static_cast<const int *>(nullptr), h_counts.data()}) {
                expect_throw<std::invalid_argument>([&] {
                    (void) f_nvf4->expert_gemm_with_host_counts(m, d_x.p + 1, d_ydev.p, rows,
                                                               d_cnt.p, hc, d_grp.p, cap, E, topk, false, nullptr);
                });
            }
        }

        const uint16_t kCanary = 0x5A5Au;
        std::vector<__nv_bfloat16> ydev_per_exp_ref;
        for (bool per_exp : {false, true}) {
            const float clamp = per_exp ? 0.0f : 16.0f;
            CHECK(cudaMemset(d_ydev.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_yhost.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_yact.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_yact_dev.p, 0x5A, y_elems * 2u) == cudaSuccess);

            const int * host_dev_cnt = per_exp ? nullptr : d_cnt.p;
            CHECK(f_nvf4->expert_gemm(m, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, E, topk, per_exp, nullptr));
            CHECK(f_nvf4->expert_gemm_with_host_counts(m, d_x.p, d_yhost.p, rows, host_dev_cnt, h_counts.data(),
                                                       d_grp.p, cap, E, topk, per_exp, nullptr));
            CHECK(f_nvf4->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_yact.p, rows, clamp, host_dev_cnt,
                                                         h_counts.data(), d_grp.p, cap, E, topk, per_exp, nullptr));
            CHECK(f_nvf4->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_yact_dev.p, rows, clamp, d_cnt.p,
                                                         nullptr, d_grp.p, cap, E, topk, per_exp, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const auto ydev = d_ydev.download(y_elems);
            const auto yhost = d_yhost.download(y_elems);
            const auto yact = d_yact.download(y_elems);
            const auto yact_dev = d_yact_dev.download(y_elems);
            check_bits_eq(ydev, yhost);
            check_bits_eq(yact, yact_dev);
            if (per_exp) ydev_per_exp_ref = ydev;

            std::vector<uint8_t> written(size_t(out_rows), 0u);
            for (int e = 0; e < E; ++e) {
                for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                    const int a = h_groups[size_t(e) * size_t(cap) + size_t(j)];
                    if (a < 0) continue;
                    written[size_t(a)] = 1u;
                    const int xr = per_exp ? a : (a / topk);
                    for (int r = 0; r < rows; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < k; ++c) {
                            acc += double(ref_w[(size_t(e) * size_t(rows) + size_t(r)) * size_t(k) + size_t(c)]) *
                                   double(__half2float(xh[size_t(xr) * size_t(k) + size_t(c)]));
                        }
                        const size_t y_idx = size_t(a) * size_t(rows) + size_t(r);
                        const float gy = __bfloat162float(ydev[y_idx]);
                        check_bf16_near(gy, round_bf16(float(acc)));
                        if (clamp <= 0.0f) {
                            const __half want_h = __float2half_rn(gy > 0.0f ? gy * gy : 0.0f);
                            CHECK(hbits(yact[y_idx]) == hbits(want_h));
                        } else {
                            const float ract = (gy > 0.0f) ? std::pow(clamp * std::tanh(gy / clamp), 2.0f) : 0.0f;
                            const float ga = __half2float(yact[y_idx]);
                            const float ref_h = __half2float(__float2half_rn(ract));
                            CHECK(std::isfinite(ga) &&
                                  std::fabs(double(ga) - double(ref_h)) <= std::max(1e-3, std::fabs(double(ref_h)) * 2e-3));
                        }
                    }
                }
            }
            for (int a = 0; a < out_rows; ++a) {
                if (written[size_t(a)]) continue;
                for (int r = 0; r < rows; ++r) {
                    const size_t y_idx = size_t(a) * size_t(rows) + size_t(r);
                    CHECK(__bfloat16_as_ushort(ydev[y_idx]) == kCanary && hbits(yact[y_idx]) == kCanary);
                }
            }

            // HIP Graph capture + poisoned replays including dynamic count mutation on replay #2.
            if (k == 1024 && !per_exp) {
                ScopedStream st;
                DevBuf<int> d_gcnt{h_counts.size()};
                d_gcnt.upload(h_counts);
                DevBuf<__nv_bfloat16> d_gg{y_elems};
                DevBuf<__half> d_ga{y_elems};
                cudaGraph_t gr = capture_graph(st.s, [&] {
                    CHECK(f_nvf4->expert_gemm(m, d_x.p, d_gg.p, rows, d_gcnt.p, d_grp.p, cap, E, topk, false, st.s));
                    CHECK(f_nvf4->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_ga.p, rows, clamp, d_gcnt.p, nullptr,
                                                                 d_grp.p, cap, E, topk, false, st.s));
                });
                GraphExec gx(instantiate_graph(gr));
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK(cudaMemsetAsync(d_gg.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                    CHECK(cudaMemsetAsync(d_ga.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                    CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                    CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                    check_bits_eq(d_gg.download(y_elems), ydev);
                    check_bits_eq(d_ga.download(y_elems), yact);
                }
                // Mutate counts[1] = 0 so expert 1's slot stays canary on replay while expert 7 still computes.
                std::vector<int> counts2 = h_counts;
                counts2[1] = 0;
                d_gcnt.upload(counts2);
                CHECK(cudaMemsetAsync(d_gg.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                const auto gg2 = d_gg.download(y_elems);
                const int a_exp1 = h_groups[size_t(1) * size_t(cap)];
                CHECK(__bfloat16_as_ushort(gg2[size_t(a_exp1) * size_t(rows)]) == kCanary);
                const int a_exp7 = h_groups[size_t(7) * size_t(cap)];
                CHECK(__bfloat16_as_ushort(gg2[size_t(a_exp7) * size_t(rows)]) ==
                      __bfloat16_as_ushort(ydev[size_t(a_exp7) * size_t(rows)]));
            }
        }

        // counts > capacity clamping + negative count on empty expert + all-zero host_counts (nb_tiles == 0).
        if (k == 1024) {
            std::vector<int> over_counts = h_counts;
            over_counts[0] = -5;        // negative count on empty expert -> skipped cleanly
            over_counts[7] = cap + 37;  // clamped to cap -> must match validated ydev_per_exp_ref bit-for-bit!
            DevBuf<int> d_over{over_counts.size()};
            d_over.upload(over_counts);
            CHECK(cudaMemset(d_ydev.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_yhost.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(f_nvf4->expert_gemm(m, d_x.p, d_ydev.p, rows, d_over.p, d_grp.p, cap, E, topk, true, nullptr));
            CHECK(f_nvf4->expert_gemm_with_host_counts(m, d_x.p, d_yhost.p, rows, nullptr, over_counts.data(),
                                                       d_grp.p, cap, E, topk, true, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            check_bits_eq(d_ydev.download(y_elems), ydev_per_exp_ref);
            check_bits_eq(d_yhost.download(y_elems), ydev_per_exp_ref);

            const std::vector<int> zero_counts(size_t(E), 0);
            CHECK(cudaMemset(d_yhost.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(f_nvf4->expert_gemm_with_host_counts(m, d_x.p, d_yhost.p, rows, nullptr, zero_counts.data(),
                                                       d_grp.p, cap, E, topk, true, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            for (__nv_bfloat16 b : d_yhost.download(y_elems)) CHECK(__bfloat16_as_ushort(b) == kCanary);
        }
    }
}

void test_nvfp4_expert_gemm_multiflush_and_grid_stride(const WeightFormat * f_nvf4) {
    // 1. Multi-flush host-counts GEMM (> 768 packed tiles: 400 experts x 2 tiles = 800 tiles).
    {
        const int mE = 400, mRows = 64, mK = 32, mCap = 65, mTotal = mE * mCap;
        const size_t w_rb = size_t(mK) / 2u, a_rb = size_t(mK) / 16u + 4u;
        std::vector<int> m_counts(size_t(mE), mCap);
        std::vector<int> m_groups(static_cast<size_t>(mTotal));
        for (int i = 0; i < mTotal; ++i) m_groups[size_t(i)] = i;
        std::vector<uint8_t> mw(size_t(mE) * size_t(mRows) * w_rb, 0u);
        std::vector<uint8_t> ma(size_t(mE) * size_t(mRows) * a_rb, 0u);
        for (int e = 0; e < mE; ++e) {
            const uint8_t nib = uint8_t(1 + (e % 7));
            const uint8_t byte_v = uint8_t(nib | (nib << 4));
            const uint8_t sc = uint8_t(0x30u + ((e / 7) % 16));  // E4M3 0.5 .. 1.875
            const float gl = 0.25f + 0.0625f * float((e / 112) % 4);
            for (int r = 0; r < mRows; ++r) {
                const size_t row_idx = size_t(e) * size_t(mRows) + size_t(r);
                std::memset(mw.data() + row_idx * w_rb, byte_v, w_rb);
                uint8_t * ar = ma.data() + row_idx * a_rb;
                ar[0] = sc; ar[1] = sc;
                std::memcpy(ar + 2u, &gl, 4u);
            }
        }
        std::vector<__half> mx(size_t(mTotal) * size_t(mK));
        for (int e = 0; e < mE; ++e) {
            for (int j = 0; j < mCap; ++j) {
                const __half xhv = __float2half_rn((j < 64) ? 0.125f : 0.375f);
                const size_t base = size_t(e * mCap + j) * size_t(mK);
                for (int c = 0; c < mK; ++c) mx[base + size_t(c)] = xhv;
            }
        }
        DevBuf<uint8_t> dm_w{mw.size()}, dm_a{ma.size()};
        DevBuf<__half> dm_x{mx.size()};
        DevBuf<int> dm_cnt{m_counts.size()}, dm_grp{m_groups.size()};
        DevBuf<__nv_bfloat16> dm_yh{size_t(mTotal) * size_t(mRows)}, dm_yd{size_t(mTotal) * size_t(mRows)};
        dm_w.upload(mw); dm_a.upload(ma); dm_x.upload(mx); dm_cnt.upload(m_counts); dm_grp.upload(m_groups);
        const Mat mm{dm_w.p, kIdNvf4, mE * mRows, mK, dm_a.p, f_nvf4};
        CHECK(cudaMemset(dm_yh.p, 0x5A, size_t(mTotal) * size_t(mRows) * 2u) == cudaSuccess);
        CHECK(cudaMemset(dm_yd.p, 0x5A, size_t(mTotal) * size_t(mRows) * 2u) == cudaSuccess);
        CHECK(f_nvf4->expert_gemm_with_host_counts(mm, dm_x.p, dm_yh.p, mRows, nullptr, m_counts.data(),
                                                   dm_grp.p, mCap, mE, 1, true, nullptr));
        CHECK(f_nvf4->expert_gemm(mm, dm_x.p, dm_yd.p, mRows, dm_cnt.p, dm_grp.p, mCap, mE, 1, true, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto yh = dm_yh.download(size_t(mTotal) * size_t(mRows));
        check_bits_eq(yh, dm_yd.download(size_t(mTotal) * size_t(mRows)));
        for (int e = 0; e < mE; ++e) {
            const float sc_f = host_e4m3_to_f32(uint8_t(0x30u + ((e / 7) % 16)));
            const float gl = 0.25f + 0.0625f * float((e / 112) % 4);
            const float wv = (host_e2m1_to_f32(uint8_t(1 + (e % 7))) * sc_f) * gl;
            for (int j : {0, 63, 64}) {
                const float xv = (j < 64) ? 0.125f : 0.375f;
                const float want = round_bf16(32.0f * wv * xv);
                const float got0 = __bfloat162float(yh[size_t(e * mCap + j) * size_t(mRows)]);
                const float gotL = __bfloat162float(yh[size_t(e * mCap + j) * size_t(mRows) + size_t(mRows - 1)]);
                CHECK(got0 == want && gotL == want);
            }
        }
    }

    // 2. Device-counts grid-stride (total_y = 65536 > 65535 -> e=0 and e=65535 share blockIdx.y==0 and exercise
    //    the inter-tile LDS reuse barrier) + packed-range fallback when experts > kMaxExperts (16384).
    {
        const int gE = 65536, gRows = 4, gK = 32, gCap = 1;
        std::vector<uint8_t> gw(size_t(gE) * size_t(gRows) * 16u, 0u);
        std::vector<uint8_t> ga(size_t(gE) * size_t(gRows) * 6u, 0u);
        auto set_exp = [&](int e, uint8_t nib, float gl) {
            const uint8_t byte_v = uint8_t(nib | (nib << 4));
            for (int r = 0; r < gRows; ++r) {
                const size_t idx = size_t(e) * size_t(gRows) + size_t(r);
                std::memset(gw.data() + idx * 16u, byte_v, 16u);
                ga[idx * 6u + 0u] = 0x38u; ga[idx * 6u + 1u] = 0x38u;
                std::memcpy(ga.data() + idx * 6u + 2u, &gl, 4u);
            }
        };
        set_exp(0, 2u, 0.5f);      // w = 1.0 * 1.0 * 0.5 = 0.5
        set_exp(65535, 4u, 0.25f); // w = 2.0 * 1.0 * 0.25 = 0.5
        std::vector<int> gcnt(size_t(gE), 0), ggrp(size_t(gE), -1);
        gcnt[0] = 1; ggrp[0] = 0;
        gcnt[65535] = 1; ggrp[65535] = 1;
        std::vector<__half> gx(2u * size_t(gK));
        for (int c = 0; c < gK; ++c) {
            gx[size_t(c)] = __float2half_rn(0.25f);       // out 0 = 32 * 0.5 * 0.25 = 4.0
            gx[size_t(gK + c)] = __float2half_rn(0.75f);  // out 1 = 32 * 0.5 * 0.75 = 12.0
        }
        DevBuf<uint8_t> d_gw{gw.size()}, d_ga{ga.size()};
        DevBuf<__half> d_gx{gx.size()};
        DevBuf<int> d_gcnt{gcnt.size()}, d_ggrp{ggrp.size()};
        DevBuf<__nv_bfloat16> d_gy{2u * size_t(gRows)}, d_gyh{2u * size_t(gRows)};
        d_gw.upload(gw); d_ga.upload(ga); d_gx.upload(gx); d_gcnt.upload(gcnt); d_ggrp.upload(ggrp);
        const Mat gm{d_gw.p, kIdNvf4, gE * gRows, gK, d_ga.p, f_nvf4};
        CHECK(cudaMemset(d_gy.p, 0x5A, 2u * size_t(gRows) * 2u) == cudaSuccess);
        CHECK(cudaMemset(d_gyh.p, 0x5A, 2u * size_t(gRows) * 2u) == cudaSuccess);
        expect_throw<std::invalid_argument>([&] {
            (void) f_nvf4->expert_gemm_with_host_counts(gm, d_gx.p, d_gyh.p, gRows, nullptr, gcnt.data(),
                                                        d_ggrp.p, gCap, gE, 1, true, nullptr);
        });
        CHECK(f_nvf4->expert_gemm(gm, d_gx.p, d_gy.p, gRows, d_gcnt.p, d_ggrp.p, gCap, gE, 1, true, nullptr));
        CHECK(f_nvf4->expert_gemm_with_host_counts(gm, d_gx.p, d_gyh.p, gRows, d_gcnt.p, gcnt.data(),
                                                   d_ggrp.p, gCap, gE, 1, true, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gy = d_gy.download(2u * size_t(gRows));
        check_bits_eq(gy, d_gyh.download(2u * size_t(gRows)));
        for (int r = 0; r < gRows; ++r) {
            CHECK(__bfloat162float(gy[size_t(r)]) == 4.0f);
            CHECK(__bfloat162float(gy[size_t(gRows + r)]) == 12.0f);
        }
    }
}

void test_nvfp4_expert_extreme_scales(const WeightFormat * f_nvf4) {
    // Extreme scales (gl=2^127, sc=0x40=2.0, zero weights -> 0.0f, NO 0*Inf=NaN) across matvec, dedup,
    // device-counts GEMM, host-counts GEMM, and clamped ReLU^2 (clamp==0 and clamp>0 with NaN -> +0.0h & +Inf -> clamp^2).
    const int E = 1, rows = 4, k = 32, cap = 3;
    std::vector<uint8_t> ew(size_t(rows) * 16u, 0u);
    std::vector<uint8_t> ea(size_t(rows) * 6u, 0u);
    const float huge_gl = std::ldexp(1.0f, 127);
    ea[0] = 0x40u; ea[1] = 0x40u;
    std::memcpy(ea.data() + 2u, &huge_gl, 4u);
    const float normal_gl = 0.5f;
    for (int r = 1; r < rows; ++r) {
        std::memset(ew.data() + size_t(r) * 16u, 0x22u, 16u);  // nibbles 2 -> 1.0
        uint8_t * ar = ea.data() + size_t(r) * 6u;
        ar[0] = 0x38u; ar[1] = 0x38u;
        std::memcpy(ar + 2u, &normal_gl, 4u);
    }
    std::vector<__half> ex(size_t(cap) * size_t(k), __float2half_rn(0.25f));
    ex[size_t(k)] = __float2half_rn(std::numeric_limits<float>::quiet_NaN());
    for (int c = 0; c < k; ++c) ex[2u * size_t(k) + size_t(c)] = __float2half_rn(65504.0f);
    const float inf_push_gl = std::ldexp(1.0f, 124);
    std::memcpy(ea.data() + 3u * 6u + 2u, &inf_push_gl, 4u);

    const std::vector<int> ecnt = {cap}, egrp = {0, 1, 2}, eids = {0};
    std::vector<int> edmap(size_t(tqllm_cuda::kDedupStride), 0);
    edmap[0] = 0; edmap[1] = 1; edmap[2] = 0; edmap[2 + tqllm_cuda::kDedupCols] = 0;

    DevBuf<uint8_t> d_ew{ew.size()}, d_ea{ea.size()};
    DevBuf<__half> d_ex{ex.size()}, d_eya0{size_t(cap) * size_t(rows)}, d_eya16{size_t(cap) * size_t(rows)};
    DevBuf<int> d_ecnt{ecnt.size()}, d_egrp{egrp.size()}, d_eids{eids.size()}, d_edmap{edmap.size()};
    DevBuf<__nv_bfloat16> d_eyh{size_t(cap) * size_t(rows)}, d_eyd{size_t(cap) * size_t(rows)};
    DevBuf<__nv_bfloat16> d_emv{size_t(rows)}, d_edd{size_t(rows)};
    d_ew.upload(ew); d_ea.upload(ea); d_ex.upload(ex);
    d_ecnt.upload(ecnt); d_egrp.upload(egrp); d_eids.upload(eids); d_edmap.upload(edmap);
    const Mat em{d_ew.p, kIdNvf4, rows, k, d_ea.p, f_nvf4};

    f_nvf4->expert_matvec(em, d_ex.p, d_emv.p, rows, d_eids.p, 1, 1, true, nullptr);
    f_nvf4->expert_matvec_dedup(em, d_ex.p, d_edd.p, rows, d_edmap.p, 1, nullptr);
    CHECK(f_nvf4->expert_gemm(em, d_ex.p, d_eyd.p, rows, d_ecnt.p, d_egrp.p, cap, E, 1, true, nullptr));
    CHECK(f_nvf4->expert_gemm_with_host_counts(em, d_ex.p, d_eyh.p, rows, d_ecnt.p, ecnt.data(),
                                               d_egrp.p, cap, E, 1, true, nullptr));
    CHECK(f_nvf4->expert_gemm_clamped_relu_sqr_h(em, d_ex.p, d_eya0.p, rows, 0.0f, d_ecnt.p, ecnt.data(),
                                                 d_egrp.p, cap, E, 1, true, nullptr));
    CHECK(f_nvf4->expert_gemm_clamped_relu_sqr_h(em, d_ex.p, d_eya16.p, rows, 16.0f, d_ecnt.p, ecnt.data(),
                                                 d_egrp.p, cap, E, 1, true, nullptr));
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    const auto emv = d_emv.download(size_t(rows));
    const auto edd = d_edd.download(size_t(rows));
    const auto eyh = d_eyh.download(size_t(cap) * size_t(rows));
    const auto eyd = d_eyd.download(size_t(cap) * size_t(rows));
    const auto eya0 = d_eya0.download(size_t(cap) * size_t(rows));
    const auto eya16 = d_eya16.download(size_t(cap) * size_t(rows));
    check_bits_eq(emv, edd);
    check_bits_eq(eyh, eyd);
    CHECK(__bfloat162float(emv[0]) == 0.0f && __bfloat162float(eyh[0]) == 0.0f);
    CHECK(hbits(eya0[0]) == 0x0000u && hbits(eya16[0]) == 0x0000u);
    CHECK(std::isnan(__bfloat162float(eyh[size_t(rows)])));
    CHECK(hbits(eya0[size_t(rows)]) == 0x0000u && hbits(eya16[size_t(rows)]) == 0x0000u);
    for (int r : {1, 2}) {
        CHECK(__bfloat162float(emv[size_t(r)]) == 4.0f && __bfloat162float(eyh[size_t(r)]) == 4.0f);
        CHECK(__half2float(eya0[size_t(r)]) == 16.0f);
        CHECK(std::isnan(__bfloat162float(eyh[size_t(rows + r)])));
        CHECK(hbits(eya0[size_t(rows + r)]) == 0x0000u && hbits(eya16[size_t(rows + r)]) == 0x0000u);
    }
    CHECK(std::isinf(__bfloat162float(eyh[2u * size_t(rows) + 3u])) && __bfloat162float(eyh[2u * size_t(rows) + 3u]) > 0.0f);
    CHECK(__half2float(eya16[2u * size_t(rows) + 3u]) == 256.0f);
}

void test_nvfp4_expert_kernels() {
    Rng rng{0x4505u};
    const WeightFormat * f_nvf4 = weight_format(kIdNvf4);
    CHECK(f_nvf4 != nullptr);
    test_nvfp4_expert_matvec(rng, f_nvf4);
    test_nvfp4_expert_gemm(rng, f_nvf4);
    test_nvfp4_expert_gemm_multiflush_and_grid_stride(f_nvf4);
    test_nvfp4_expert_extreme_scales(f_nvf4);
    std::fprintf(stderr, "nvfp4-hip: expert_matvec/2/dedup/dedup2 + expert_gemm/host_counts/clamped_relu_sqr_h + graph OK\n");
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

    auto run_prefill = [&](auto & target, std::vector<float> & logits) {
        target.spec_begin(u_ids, 1u, 0);
        CHECK(target.first_logits(logits));
        return target.spec_finish();
    };
    auto run_prefill_eng = [&](Engine & target, std::vector<float> & logits) {
        target.spec_begin(u_ids, 1u, 0);
        CHECK(target.first_logits(logits));
        return target.spec_finish(nullptr);
    };
    auto verify_decode_and_verify = [&](Engine & target, const std::vector<float> & ref_seq,
                                        const std::vector<float> & pf_logits, uint32_t pf_tok,
                                        double min_cos, std::vector<float> * out_last,
                                        std::vector<uint32_t> * out_greedy, double * out_cos_dec,
                                        double * out_pf_vs_dec) {
        std::vector<float> step_logits(u_ids.size() * size_t(V));
        std::vector<uint32_t> greedy(u_ids.size());
        for (size_t t = 0; t < u_ids.size(); ++t) {
            greedy[t] = target.step(u_ids[t], uint32_t(t), true, nullptr);
            CHECK(cudaMemcpy(step_logits.data() + t * size_t(V), target.logits(), size_t(V) * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        const auto st = nemochonk_decode_graph_stats(target);
        CHECK(st.captures >= 1u && st.replays > 0u);
        const double c_dec = cosine(ref_seq, step_logits);
        CHECK(c_dec > min_cos);
        std::vector<float> dec_last(step_logits.end() - ptrdiff_t(V), step_logits.end());
        const double pvd = max_diff(dec_last, pf_logits);
        CHECK(pvd < 0.05 && greedy.back() == pf_tok);

        for (size_t t = 0; t < 6; ++t) (void) target.step(u_ids[t], uint32_t(t), false, nullptr);
        uint32_t v_next[4] = {};
        target.verify(u_ids.data() + 6, 4, 6u, v_next);
        for (int i = 0; i < 4; ++i) CHECK(v_next[i] == greedy[size_t(6 + i)]);
        target.commit(2);
        CHECK(target.step(u_ids[8], 8u, true, nullptr) == greedy[8]);
        CHECK(target.step(u_ids[9], 9u, true, nullptr) == greedy[9]);
        if (out_last) *out_last = std::move(dec_last);
        if (out_greedy) *out_greedy = std::move(greedy);
        if (out_cos_dec) *out_cos_dec = c_dec;
        if (out_pf_vs_dec) *out_pf_vs_dec = pvd;
        return st;
    };

    std::vector<float> lg_off, lg_nv, lg_auto;
    (void) run_prefill(m_off, lg_off);
    const auto spec_nv = run_prefill(m_nv, lg_nv);
    (void) run_prefill(m_auto, lg_auto);

    CHECK(spec_nv.size() == 1u && lg_nv.size() == size_t(V));
    CHECK(std::memcmp(lg_nv.data(), lg_off.data(), lg_nv.size() * sizeof(float)) != 0);
    CHECK(std::memcmp(lg_nv.data(), lg_auto.data(), lg_nv.size() * sizeof(float)) != 0);

    std::vector<float> ref_bf16_last(ref_bf16.end() - ptrdiff_t(V), ref_bf16.end());
    std::vector<float> ref_nv_last(ref_nv.end() - ptrdiff_t(V), ref_nv.end());
    const double cos_pf_bf16 = cosine(ref_bf16_last, lg_nv);
    const double cos_pf_nv = cosine(ref_nv_last, lg_nv);
    CHECK(cos_pf_bf16 > 0.90 && cos_pf_nv > 0.999);

    // 2-3. Direct engine with NemoChonkDenseQuant::NvFp4: 20-step decode + HIP graph capture/replay + 4-tok verify/commit.
    auto eng = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                     size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                     NemoChonkDenseQuant::NvFp4);
    double cos_dec_nv = 0.0, pf_vs_dec = 0.0;
    const auto gs = verify_decode_and_verify(*eng, ref_nv, lg_nv, spec_nv[0], 0.999,
                                             nullptr, nullptr, &cos_dec_nv, &pf_vs_dec);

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
        (void) run_prefill_eng(*eng_st, st_pf);

        std::vector<float> st_last(static_cast<size_t>(V));
        for (size_t t = 0; t < u_ids.size(); ++t) (void) eng_st->step(u_ids[t], uint32_t(t), t + 1 == u_ids.size(), nullptr);
        CHECK(cudaMemcpy(st_last.data(), eng_st->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> ref_st_last(ref_st_logits.end() - ptrdiff_t(V), ref_st_logits.end());
        CHECK(cosine(ref_st_last, st_pf) > 0.9999);
        CHECK(cosine(ref_st_last, st_last) > 0.9999);
        CHECK(max_diff(st_pf, st_last) < 0.05);
    }

    // 5. End-to-end NemoChonk with GGML_NVFP4G routed experts:
    //    (a) all-VRAM with BF16 dense (--dense-quant off): prefill (expert_gemm_clamped_relu_sqr_h + expert_gemm_with_host_counts)
    //        + 20-step incremental decode with HIP graph capture/replay (expert_matvec) + 4-tok verify/commit vs NemoChonkCpuRef.
    //    (b) all-VRAM with --dense-quant nvfp4 + GGML_NVFP4G routed experts vs host-requantized NemoChonkCpuRef.
    //    (c) low-VRAM partial-bank MixedExpertCache (3/6 VRAM slots: forced evictions + NVFP4G::load_into() + row-split repack_half).
    {
        nemochonk_cuda_test::Rng erng{0x4606u};
        GgufWriter gw_exp = mini_nemochonk(latent, ff_exp, ctx, [&](GgufWriter & gw_e, nemochonk_test::Rng &, const std::string & pl) {
            auto make_exp_nvg = [&](int rows, int cols) {
                std::vector<float> unused;
                return make_nvfp4g_raw(erng, MiniDims::n_exp * rows, cols, unused, /*edge_blocks=*/false);
            };
            gw_e.add_tensor(pl + "ffn_up_exps.weight", GGML_NVFP4G, {latent, ff_exp, MiniDims::n_exp}, make_exp_nvg(ff_exp, latent));
            gw_e.add_tensor(pl + "ffn_down_exps.weight", GGML_NVFP4G, {ff_exp, latent, MiniDims::n_exp}, make_exp_nvg(latent, ff_exp));
        });
        const auto exp_path = tmp.dir / "mini_nvfp4g_routed_exps.gguf";
        gw_exp.write(exp_path.string());

        const GgufFile g_exp = gguf_open(exp_path.string());
        const NemoChonkConfig cfg_exp = nemochonk_parse_config(g_exp);
        nemochonk_validate_schema(g_exp, cfg_exp);

        NemoChonkCpuRef cpu_exp(g_exp, cfg_exp);
        const auto ref_exp = cpu_exp.forward_sequence(ids);
        std::vector<float> ref_exp_last(ref_exp.end() - ptrdiff_t(V), ref_exp.end());

        // (a) All-VRAM BF16 dense + GGML_NVFP4G routed experts.
        auto eng_exp = make_nemochonk_engine(g_exp, cfg_exp, uint32_t(ctx), {0, uint32_t(cfg_exp.n_layer)}, {},
                                             size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                             NemoChonkDenseQuant::Off);
        std::vector<float> exp_pf, exp_dec_last;
        std::vector<uint32_t> exp_greedy;
        const auto exp_pf_tok = run_prefill_eng(*eng_exp, exp_pf);
        CHECK(exp_pf_tok.size() == 1u && cosine(ref_exp_last, exp_pf) > 0.9999);
        (void) verify_decode_and_verify(*eng_exp, ref_exp, exp_pf, exp_pf_tok[0], 0.9999,
                                        &exp_dec_last, &exp_greedy, nullptr, nullptr);

        // (b) Combined --dense-quant nvfp4 + GGML_NVFP4G routed experts.
        {
            const GgufFile g_exp_nv = requant_nemochonk_gguf_to_nvf4_bf16(g_exp);
            NemoChonkCpuRef cpu_exp_nv(g_exp_nv, cfg_exp);
            const auto ref_exp_nv = cpu_exp_nv.forward_sequence(ids);
            std::vector<float> ref_exp_nv_last(ref_exp_nv.end() - ptrdiff_t(V), ref_exp_nv.end());

            Model m_both(exp_path.string(), "", uint32_t(ctx), 1, opts_nv);
            std::vector<float> both_pf;
            (void) run_prefill(m_both, both_pf);
            CHECK(cosine(ref_exp_nv_last, both_pf) > 0.999);
        }

        // (c) Partial-VRAM MixedExpertCache (3/6 slots in VRAM -> evictions + NVFP4G::load_into() + row-split repack_half).
        {
            // One expert slot = up (ff_exp * (latent/2 + latent/16 + 4)) + down (latent * (ff_exp/2 + ff_exp/16 + 4)) = 38400 B.
            // Budget 120 KiB forces 3/6 slots in VRAM while the remaining 3 experts stream via load_into() / row-split repack.
            const size_t tight_budget = 120u << 10;
            auto eng_tier = make_nemochonk_engine(g_exp, cfg_exp, uint32_t(ctx), {0, uint32_t(cfg_exp.n_layer)}, {},
                                                  tight_budget, size_t(64) << 20, nullptr, 0, false, true, -1,
                                                  NemoChonkDenseQuant::Off);
            CHECK(nemochonk_bank_capacity(*eng_tier, MiniDims::moe_block) == 3);
            std::vector<float> tier_pf;
            const auto tier_pf_tok = run_prefill_eng(*eng_tier, tier_pf);
            CHECK(tier_pf_tok.size() == 1u && max_diff(tier_pf, exp_pf) < 0.05 && tier_pf_tok[0] == exp_pf_tok[0]);

            std::vector<float> tier_dec_last(static_cast<size_t>(V));
            for (size_t t = 0; t < u_ids.size(); ++t) {
                const uint32_t tok = eng_tier->step(u_ids[t], uint32_t(t), t + 1 == u_ids.size(), nullptr);
                if (t + 1 == u_ids.size()) CHECK(tok == exp_greedy.back());
            }
            CHECK(cudaMemcpy(tier_dec_last.data(), eng_tier->logits(), size_t(V) * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cosine(ref_exp_last, tier_dec_last) > 0.9999 && max_diff(tier_dec_last, exp_dec_last) < 0.05);
        }
    }

    std::fprintf(stderr,
                 "nvfp4-hip: NemoChonk --dense-quant nvfp4 + stored NVFP4G + routed NVFP4G (VRAM + partial-bank evictions) OK "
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
    test_nvfp4_expert_kernels();
    test_nemochonk_dense_quant_nvfp4_e2e();
    std::puts("PASS: nvfp4-hip");
    return 0;
}
