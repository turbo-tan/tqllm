// AMD ROCm/HIP unit, graph-capture, and end-to-end NemoChonk parity tests for Q8_0 / Q8E dense and routed-expert weights.
#include "cpu_kquant.hpp"
#include "device_caps.hpp"
#include "engine.hpp"
#include "fp8_gemm.cuh"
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
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace tqllm;
using hip_dense_test::cosine;
using hip_dense_test::expect_throw;
using hip_dense_test::hbits;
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
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
                uint64_t va = 0, vb = 0;
                std::memcpy(&va, &a[i], sizeof(T));
                std::memcpy(&vb, &b[i], sizeof(T));
                std::fprintf(stderr, "check_bits_eq mismatch at [%zu/%zu]: a=0x%llx b=0x%llx\n",
                             i, a.size(), static_cast<unsigned long long>(va), static_cast<unsigned long long>(vb));
                break;
            }
        }
        CHECK(false);
    }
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

float host_swiglu_bf16_f32(float g_f32, float u_f32) {
    const float g = round_bf16(g_f32);
    const float u = round_bf16(u_f32);
    return (g / (1.0f + std::exp(-g))) * u;
}

void check_f16_near(float got, float ref_f32) {
    const float ref_h = __half2float(__float2half_rn(ref_f32));
    CHECK(std::isfinite(got) &&
          std::fabs(double(got) - double(ref_h)) <= std::max(1.5e-3, std::fabs(double(ref_h)) * 4e-3));
}

constexpr uint32_t kIdI8h = 1000u;
constexpr uint32_t kIdQ8e = 1020u;
constexpr float kMaxQ8Finite = 127.0f * 515.5f;

float host_f16_to_f32(uint16_t bits) {
    __half h{};
    std::memcpy(&h, &bits, 2u);
    return __half2float(h);
}

uint16_t host_f32_to_f16_bits(float v) {
    return hbits(__float2half_rn(v));
}

std::vector<char> make_q8_0_raw(Rng & rng, int rows, int cols, std::vector<float> & ref_w, bool edge_blocks = false) {
    const int nb = cols / 32;
    std::vector<char> raw(size_t(rows) * size_t(nb) * 34u, 0);
    ref_w.resize(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            char * blk = raw.data() + (size_t(r) * size_t(nb) + size_t(b)) * 34u;
            const bool is_zero = edge_blocks && r == 0 && b == 0;
            const bool is_min_i8 = edge_blocks && r == 0 && b == 1;
            const float d_in = is_zero ? 0.0f : (0.002f + float(rng.next() % 100u) * 0.0005f);
            const uint16_t db = host_f32_to_f16_bits(d_in);
            const float d = host_f16_to_f32(db);
            std::memcpy(blk, &db, 2u);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = is_zero ? int8_t(0)
                               : (is_min_i8 && j == 0) ? int8_t(-128)
                               : int8_t(int(rng.next() % 256u) - 128);
                blk[2 + j] = char(q);
                ref_w[size_t(r) * size_t(cols) + size_t(b * 32 + j)] = float(q) * d;
            }
        }
    }
    return raw;
}

void test_registry_and_caps() {
    const WeightFormat * f_q8 = weight_format(GGML_Q8_0);
    const WeightFormat * f_q8e = weight_format(kIdQ8e);
    CHECK(f_q8 != nullptr && f_q8e != nullptr);
    CHECK(weight_format(kIdI8h) == nullptr);  // HIP keeps compact Q8E directly, no dead I8H format
    CHECK(std::string(f_q8->name()) == "Q8_0");
    CHECK(std::string(f_q8e->name()) == "Q8E");
    CHECK(expert_weight_format(GGML_Q8_0) == f_q8e);
    CHECK(expert_weight_format(kIdQ8e) == f_q8e);
    CHECK(f_q8e->runtime_expert_format() == f_q8e);
    CHECK(!f_q8e->has_gemm());
    CHECK(f_q8e->has_expert_matvec() && f_q8e->has_expert_matvec2() && f_q8e->has_expert_matvec2_swiglu());
    CHECK(f_q8e->has_expert_dedup() && f_q8e->has_expert_matvec_dedup2_swiglu() && f_q8e->has_expert_gemm());
    CHECK(f_q8e->has_load_into() && f_q8e->has_row_split_load_into());
    CHECK(f_q8e->has_matvec_ld());
    CHECK(f_q8e->dequant_rows_h_align() == 1);
    CHECK(f_q8e->row_bytes(96) == 96u && f_q8e->aux_row_bytes(96) == 6u);
    CHECK(f_q8e->row_bytes(48) == 0u && f_q8e->aux_row_bytes(48) == 0u);
    CHECK(f_q8e->row_bytes(-32) == 0u && f_q8e->aux_row_bytes(-32) == 0u);

    // Routed experts on Q8E are supported natively on wave32 HIP.
    f_q8e->check_expert_support();

    // NemoChonk dense-quant capability checks on HIP: Off, Q8_0, Fp8 & NvFp4 are all supported.
    CHECK(nemochonk_can_dense_requant());
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::Off);
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::Q8_0);
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::Fp8);
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::NvFp4);
    std::fprintf(stderr, "q8-hip: registry + routed-expert caps OK\n");
}

void test_dense_requant_from_fp() {
    Rng rng{0x9101u};
    const int rows = 131, cols = 320;
    auto vals = rng.vec(size_t(rows) * size_t(cols), 1.5f);
    // Row 0 blk 0: exact zero block.
    for (int j = 0; j < 32; ++j) vals[size_t(j)] = 0.0f;
    // Row 0 blk 1: scale == 1.0 (amax == 127) with half-way ties-to-even values (+/-0.5, +/-1.5, +/-2.5).
    for (int j = 0; j < 32; ++j) vals[32u + size_t(j)] = 0.0f;
    vals[32u + 0] = 127.0f;  vals[32u + 1] = -127.0f;
    vals[32u + 2] = 0.5f;    vals[32u + 3] = -0.5f;
    vals[32u + 4] = 1.5f;    vals[32u + 5] = -1.5f;
    vals[32u + 6] = 2.5f;    vals[32u + 7] = -2.5f;
    vals[32u + 8] = 3.5f;    vals[32u + 9] = -3.5f;
    // Row 0 blk 2: subnormal FP16 scale (~7.87e-7 < 6.1e-5).
    for (int j = 0; j < 32; ++j) vals[64u + size_t(j)] = (j == 0 ? 1e-4f : (j % 2 ? -5e-5f : 2.5e-5f));
    // Row 1 blk 0: symmetric normal extremes.
    vals[size_t(cols) + 0] = 3.75f;
    vals[size_t(cols) + 1] = -3.75f;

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
        const Mat m = load_dense_requant(raw_fp.data(), src_bf16 ? GGML_BF16 : GGML_F16, rows, cols, /*dst_fmt=*/0,
                                         [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        CHECK(m.type == kIdQ8e && m.fmt == weight_format(kIdQ8e) && m.rows == rows && m.cols == cols);

        std::vector<int8_t> got_q(size_t(rows) * size_t(cols));
        std::vector<__half> got_sc(size_t(rows) * size_t(cols / 32));
        CHECK(cudaMemcpy(got_q.data(), m.p, got_q.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(got_sc.data(), m.aux, got_sc.size() * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);

        // Exact bit-for-bit verification against CPU IEEE-754 RNE block-32 requantization reference.
        const int nb = cols / 32;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float vv = std::clamp(src_exact[size_t(r) * size_t(cols) + size_t(b * 32 + j)],
                                                -kMaxQ8Finite, kMaxQ8Finite);
                    amax = std::max(amax, std::fabs(vv));
                }
                const __half exp_dh = __float2half_rn(amax / 127.0f);
                CHECK(hbits(got_sc[size_t(r) * size_t(nb) + size_t(b)]) == hbits(exp_dh));
                const float d = __half2float(exp_dh);
                const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float v = std::clamp(src_exact[size_t(r) * size_t(cols) + size_t(b * 32 + j)],
                                               -kMaxQ8Finite, kMaxQ8Finite);
                    const float scaled = std::clamp(v * inv, -127.0f, 127.0f);
                    const int q_ref = int(std::nearbyint(scaled));
                    const int q_got = int(got_q[size_t(r) * size_t(cols) + size_t(b * 32 + j)]);
                    CHECK(q_got == q_ref);
                }
            }
        }
        // Explicitly assert ties-to-even outputs on row 0 blk 1 (scale == 1.0): 0.5->0, 1.5->2, 2.5->2, 3.5->4.
        CHECK(got_q[32u + 2] == 0 && got_q[32u + 3] == 0);
        CHECK(got_q[32u + 4] == 2 && got_q[32u + 5] == -2);
        CHECK(got_q[32u + 6] == 2 && got_q[32u + 7] == -2);
        CHECK(got_q[32u + 8] == 4 && got_q[32u + 9] == -4);
    }

    // Exceptional-input boundedness: max F16 (+/-65504), large BF16 (+/-16777216), +/-Inf, NaN must NEVER produce
    // nonfinite scales, UB integer codes, or nonfinite dequantized FP16 weights.
    for (bool src_bf16 : {true, false}) {
        const int erows = 4, ecols = 64;
        std::vector<float> ev(size_t(erows) * size_t(ecols), 0.0f);
        ev[0] = 65504.0f; ev[1] = -65504.0f; ev[2] = 1000.0f;                          // row 0: max F16
        ev[ecols + 0] = src_bf16 ? 16777216.0f : 65504.0f; ev[ecols + 1] = -ev[ecols]; // row 1: large BF16
        ev[2 * ecols + 0] = std::numeric_limits<float>::infinity();
        ev[2 * ecols + 1] = -std::numeric_limits<float>::infinity();
        ev[2 * ecols + 2] = 12.0f;                                                      // row 2: +/-Inf
        ev[3 * ecols + 0] = std::numeric_limits<float>::quiet_NaN();
        ev[3 * ecols + 1] = 1.0f;                                                       // row 3: NaN + finite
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
        const Mat me = load_dense_requant(raw_e.data(), src_bf16 ? GGML_BF16 : GGML_F16, erows, ecols, 0,
                                          [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        std::vector<__half> sc_e(size_t(erows) * size_t(ecols / 32));
        std::vector<int8_t> q_e(size_t(erows) * size_t(ecols));
        CHECK(cudaMemcpy(sc_e.data(), me.aux, sc_e.size() * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(q_e.data(), me.p, q_e.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (__half s : sc_e) {
            const float sf = __half2float(s);
            CHECK(std::isfinite(sf) && sf >= 0.0f && sf <= 515.5f);
        }
        CHECK(q_e[3 * ecols + 0] == 0 && q_e[3 * ecols + 1] == 127);
        DevBuf<__half> d_dq{size_t(erows) * size_t(ecols)};
        me.fmt->dequant_h(me, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_dq = d_dq.download(size_t(erows) * size_t(ecols));
        for (__half hv : h_dq) CHECK(std::isfinite(__half2float(hv)));
    }

    // Chunked launch for rows > 65535 (r0 = 0 and r0 = 65535).
    {
        const int big_rows = 65540, big_cols = 64;
        std::vector<__nv_bfloat16> src_h(size_t(big_rows) * size_t(big_cols), __float2bfloat16_rn(0.0f));
        for (int r : {0, 65534, 65535, 65539}) {
            src_h[size_t(r) * size_t(big_cols) + 0] = __float2bfloat16_rn(127.0f);
            src_h[size_t(r) * size_t(big_cols) + 1] = __float2bfloat16_rn(float((r % 17) - 8));
        }
        DevBuf<__nv_bfloat16> d_src{src_h.size()};
        DevBuf<uint8_t> d_w{size_t(big_rows) * size_t(big_cols)};
        DevBuf<__half> d_sc{size_t(big_rows) * size_t(big_cols / 32)};
        d_src.upload(src_h);
        tqllm_cuda::dense_requant_from_fp(true, 0, d_src.p, d_w.p, d_sc.p, big_rows, big_cols, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gw = d_w.download(size_t(big_rows) * size_t(big_cols));
        const auto gs = d_sc.download(size_t(big_rows) * size_t(big_cols / 32));
        for (int r : {0, 65534, 65535, 65539}) {
            CHECK(hbits(gs[size_t(r) * 2u]) == host_f32_to_f16_bits(1.0f));
            CHECK(int8_t(gw[size_t(r) * size_t(big_cols) + 0]) == 127);
            CHECK(int8_t(gw[size_t(r) * size_t(big_cols) + 1]) == int8_t((r % 17) - 8));
        }
    }

    // Refusal paths on dense_requant_from_fp: bad dst_fmt, alignment, or null pointers throw invalid_argument.
    DevBuf<uint8_t> dummy{64};
    for (auto && bad : std::vector<std::pair<int, int>>{{3, 64}, {0, 32}, {1, 16}}) {
        expect_throw<std::invalid_argument>([&] {
            tqllm_cuda::dense_requant_from_fp(true, bad.first, dummy.p, dummy.p, dummy.p, 1, bad.second, nullptr);
        });
    }
    expect_throw<std::invalid_argument>([&] {
        tqllm_cuda::dense_requant_from_fp(true, 1, dummy.p, dummy.p, nullptr, 0, 32, nullptr);
    });
    expect_throw<std::invalid_argument>([&] {
        tqllm_cuda::dense_requant_from_fp(true, 1, nullptr, dummy.p, nullptr, 1, 32, nullptr);
    });
    std::fprintf(stderr, "q8-hip: dense_requant_from_fp (exact RNE/ties/subnormal/overflow/rows>65535 + refusals) OK\n");
}

void test_dequant_and_loaders() {
    Rng rng{0x9202u};
    const WeightFormat * f_q8 = weight_format(GGML_Q8_0);
    const WeightFormat * f_q8e = weight_format(kIdQ8e);
    CHECK(f_q8 && f_q8e);

    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{17, 96}, {64, 1408}, {33, 4096}}) {
        std::vector<float> ref_w;
        const auto raw = make_q8_0_raw(rng, rows, cols, ref_w, /*edge_blocks=*/true);
        OwnedPool pool;
        const Mat m_q8e = f_q8e->load(raw, rows, cols, pool.uploader(), nullptr);
        const Mat m_q8 = f_q8->load(raw, rows, cols, pool.uploader(), nullptr);
        CHECK(m_q8e.type == kIdQ8e && m_q8e.fmt == f_q8e);
        CHECK(m_q8.type == kIdQ8e && m_q8.fmt == f_q8e);

        DevBuf<__half> d_dq_q8e{size_t(rows) * size_t(cols)};
        DevBuf<__half> d_dq_q8{size_t(rows) * size_t(cols)};
        f_q8e->dequant_h(m_q8e, d_dq_q8e.p, nullptr);
        f_q8e->dequant_h(m_q8, d_dq_q8.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_q8e = d_dq_q8e.download(size_t(rows) * size_t(cols));
        const auto h_q8 = d_dq_q8.download(size_t(rows) * size_t(cols));
        for (size_t i = 0; i < ref_w.size(); ++i) {
            const uint16_t exp = host_f32_to_f16_bits(ref_w[i]);
            CHECK(hbits(h_q8e[i]) == exp && hbits(h_q8[i]) == exp);
        }

        // row_range() + dequant_rows_h() into unaligned destination offset.
        const int r0 = rows / 3, nr = std::max(1, rows / 2);
        const Mat sub = f_q8e->row_range(m_q8e, r0, nr);
        CHECK(sub.rows == nr && sub.cols == cols && sub.fmt == f_q8e);
        DevBuf<__half> d_sub{size_t(nr) * size_t(cols) + 3u};
        DevBuf<__half> d_rr{size_t(nr) * size_t(cols)};
        CHECK(f_q8e->dequant_rows_h(m_q8e, d_sub.p + 1, r0, nr, nullptr));
        f_q8e->dequant_h(sub, d_rr.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_sub = d_sub.download(size_t(nr) * size_t(cols) + 3u);
        const auto h_rr = d_rr.download(size_t(nr) * size_t(cols));
        for (int r = 0; r < nr; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint16_t exp = host_f32_to_f16_bits(ref_w[size_t(r0 + r) * size_t(cols) + size_t(c)]);
                CHECK(hbits(h_sub[1u + size_t(r) * size_t(cols) + size_t(c)]) == exp);
                CHECK(hbits(h_rr[size_t(r) * size_t(cols) + size_t(c)]) == exp);
            }
        }
    }

    // Invalid-argument refusals on matvec / matvec_ld / dequant_h.
    {
        std::vector<float> ref_w;
        const auto raw = make_q8_0_raw(rng, 4, 64, ref_w);
        OwnedPool pool;
        const Mat m = f_q8e->load(raw, 4, 64, pool.uploader(), nullptr);
        DevBuf<__half> d_x{64};
        DevBuf<float> d_yf{4};
        DevBuf<__nv_bfloat16> d_yb{4};
        DevBuf<__half> d_dq{4u * 64u};
        auto expect_invalid = [](auto && fn) {
            bool threw = false;
            try { fn(); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
        };
        expect_invalid([&] { f_q8e->matvec_f32(m, d_x.p, d_yf.p, 0, nullptr); });
        expect_invalid([&] { (void) f_q8e->matvec_ld(m, d_x.p, d_yb.p, 1, 3, nullptr); });
        Mat bad_k = m;
        bad_k.cols = 48;
        expect_invalid([&] { f_q8e->matvec_f32(bad_k, d_x.p, d_yf.p, 1, nullptr); });
        expect_invalid([&] { f_q8e->dequant_h(bad_k, d_dq.p, nullptr); });
    }

    // Q8E::load_into() full + row-split (matching MixedExpertCache::repack_half) + 1-row zero probe +
    // binary compatibility with HostTierCpuExec's cpu_kquant kQ8e matvec + invalid-argument refusals.
    {
        for (auto [rows, cols] : std::vector<std::pair<int, int>>{{24, 96}, {16, 1408}}) {
            std::vector<float> ref_w;
            const auto raw = make_q8_0_raw(rng, rows, cols, ref_w, /*edge_blocks=*/true);
            OwnedPool pool;
            const Mat m_load = f_q8e->load(raw, rows, cols, pool.uploader(), nullptr);
            const size_t w_bytes = size_t(rows) * f_q8e->row_bytes(cols);
            const size_t a_bytes = size_t(rows) * f_q8e->aux_row_bytes(cols);
            std::vector<uint8_t> exp_w(w_bytes), exp_a(a_bytes);
            CHECK(cudaMemcpy(exp_w.data(), m_load.p, w_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(exp_a.data(), m_load.aux, a_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);

            std::vector<uint8_t> got_w(w_bytes, 0xCCu), got_a(a_bytes, 0xCCu);
            Mat m_into{};
            CHECK(f_q8e->load_into(raw.data(), raw.size(), rows, cols,
                                   got_w.data(), got_w.size(), got_a.data(), got_a.size(), m_into));
            CHECK(m_into.p == got_w.data() && m_into.aux == got_a.data() &&
                  m_into.type == kIdQ8e && m_into.fmt == f_q8e && m_into.rows == rows && m_into.cols == cols);
            CHECK(got_w == exp_w && got_a == exp_a);

            // Row-split load_into (two rows/2 halves) must match full load_into byte-for-byte.
            std::vector<uint8_t> split_w(w_bytes, 0xDDu), split_a(a_bytes, 0xDDu);
            const int half_r = rows / 2;
            const size_t half_raw = raw.size() / 2u, half_w = w_bytes / 2u, half_a = a_bytes / 2u;
            for (int part = 0; part < 2; ++part) {
                Mat mp{};
                CHECK(f_q8e->load_into(raw.data() + size_t(part) * half_raw, half_raw, half_r, cols,
                                       split_w.data() + size_t(part) * half_w, half_w,
                                       split_a.data() + size_t(part) * half_a, half_a, mp));
                CHECK(mp.fmt == f_q8e && mp.type == kIdQ8e && mp.rows == half_r && mp.cols == cols);
            }
            CHECK(split_w == exp_w && split_a == exp_a);

            // Binary compatibility with cpu_kquant kQ8e (used by HostExpertTier CPU execution).
            if (cols == 96) {
                const auto xf = rng.vec(static_cast<size_t>(cols), 0.25f);
                tqllm::cpu::Xq xq;
                tqllm::cpu::quantize_x(xf.data(), cols, xq, /*block=*/32, /*fill_qk=*/false);
                std::vector<float> y_cpu(static_cast<size_t>(rows), 0.0f);
                std::vector<float> y_raw(static_cast<size_t>(rows), 0.0f);
                tqllm::cpu::kq_matvec(tqllm::cpu::kQ8e, got_w.data(), got_a.data(), cols, xq, 0, rows, y_cpu.data());
                tqllm::cpu::kq_matvec(GGML_Q8_0, reinterpret_cast<const uint8_t *>(raw.data()), nullptr, cols, xq,
                                      0, rows, y_raw.data());
                check_bits_eq(y_cpu, y_raw);
                for (int r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < cols; ++c) {
                        acc += double(ref_w[size_t(r) * size_t(cols) + size_t(c)]) * double(xf[size_t(c)]);
                    }
                    CHECK(std::isfinite(y_cpu[size_t(r)]) &&
                          std::fabs(double(y_cpu[size_t(r)]) - acc) <= std::max(5e-2, std::fabs(acc) * 2e-2));
                }
            }
        }
        // Single-row zero probe (MixedExpertCache::State::probe_one_projection path).
        {
            const int cols = 256;
            const std::vector<char> zraw(size_t(cols / 32) * 34u, 0);
            std::vector<uint8_t> zw(f_q8e->row_bytes(cols), 0xFFu), za(f_q8e->aux_row_bytes(cols), 0xFFu);
            Mat mz{};
            CHECK(f_q8e->load_into(zraw.data(), zraw.size(), 1, cols, zw.data(), zw.size(), za.data(), za.size(), mz));
            CHECK(mz.fmt == f_q8e && mz.type == kIdQ8e);
            for (uint8_t b : zw) CHECK(b == 0u);
            for (uint8_t b : za) CHECK(b == 0u);
        }
        // load_into refusals must return false cleanly.
        {
            std::vector<float> unused;
            auto raw = make_q8_0_raw(rng, 2, 128, unused);
            std::vector<uint8_t> w(2u * f_q8e->row_bytes(128)), a(2u * f_q8e->aux_row_bytes(128));
            Mat mo{};
            CHECK(!f_q8e->load_into(nullptr, raw.size(), 2, 128, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size(), 2, 128, nullptr, w.size(), a.data(), a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size(), 2, 128, w.data(), w.size(), nullptr, a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size(), 0, 128, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size(), 2, 48, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size() - 1u, 2, 128, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size() + 1u, 2, 128, w.data(), w.size(), a.data(), a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size(), 2, 128, w.data(), w.size() - 1u, a.data(), a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size(), 2, 128, w.data(), w.size() + 1u, a.data(), a.size(), mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size(), 2, 128, w.data(), w.size(), a.data(), a.size() - 1u, mo));
            CHECK(!f_q8e->load_into(raw.data(), raw.size(), 2, 128, w.data(), w.size(), a.data(), a.size() + 1u, mo));
        }
    }
    std::fprintf(stderr, "q8-hip: loaders (Q8_0/Q8E) + load_into (full/row-split/kQ8e) + dequant_h/rows + refusals OK\n");
}

void test_matvec_invariance_and_graph() {
    Rng rng{0x9303u};
    const WeightFormat * f_q8e = weight_format(kIdQ8e);
    CHECK(f_q8e != nullptr);

    struct Shape { int rows, cols, n; bool check_ld; bool check_unaligned; };
    // Covers: non-64 cols (96) + blockIdx.y>0 (n=35), splitk4 + blockIdx.y>0 (256x2048 n=35),
    // RDNA4 512m cliff shapes (509, 512, 2033, 2048, 2052, 4096), and LM-head rows=131072 (gx=32768->32776).
    const std::vector<Shape> shapes = {
        {37, 96, 35, true, true},
        {256, 2048, 35, true, true},
        {509, 2048, 4, true, false},
        {512, 2048, 4, true, false},
        {2033, 2048, 4, true, false},
        {2048, 4096, 4, true, false},
        {2052, 4096, 4, true, false},
        {4096, 4096, 2, true, false},
    };

    double worst_err = 0.0;
    for (const auto & sh : shapes) {
        std::vector<float> ref_w;
        const auto raw = make_q8_0_raw(rng, sh.rows, sh.cols, ref_w, sh.cols == 96);
        OwnedPool pool;
        const Mat m = f_q8e->load(raw, sh.rows, sh.cols, pool.uploader(), nullptr);

        const auto xf = rng.vec(size_t(sh.n) * size_t(sh.cols), 0.75f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);

        const auto ref = ref_matvec(ref_w, xh, sh.rows, sh.cols, sh.n);
        DevBuf<float> d_yf{size_t(sh.n) * size_t(sh.rows)};
        DevBuf<__nv_bfloat16> d_yb{size_t(sh.n) * size_t(sh.rows)};
        f_q8e->matvec_f32(m, d_x.p, d_yf.p, sh.n, nullptr);
        f_q8e->matvec(m, d_x.p, d_yb.p, sh.n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto yf = d_yf.download(ref.size());
        const auto yb = d_yb.download(ref.size());
        const double err = max_diff(yf, ref);
        worst_err = std::max(worst_err, err);
        CHECK(err < 5e-3);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(__bfloat16_as_ushort(yb[i]) == __bfloat16_as_ushort(__float2bfloat16_rn(yf[i])));
        }

        // Batch-width bit invariance across narrow launches (including every column of n=35 vs n=1/8/16).
        DevBuf<float> d_y1{size_t(sh.rows)};
        for (int c = 0; c < sh.n; c += (sh.n > 16 ? 1 : sh.n)) {
            f_q8e->matvec_f32(m, d_x.p + size_t(c) * size_t(sh.cols), d_y1.p, 1, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto y1 = d_y1.download(size_t(sh.rows));
            CHECK(std::memcmp(y1.data(), yf.data() + size_t(c) * size_t(sh.rows), size_t(sh.rows) * sizeof(float)) == 0);
        }
        if (sh.n >= 16) {
            for (int nw : {8, 16}) {
                DevBuf<float> d_yn{size_t(nw) * size_t(sh.rows)};
                f_q8e->matvec_f32(m, d_x.p, d_yn.p, nw, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto yn = d_yn.download(size_t(nw) * size_t(sh.rows));
                CHECK(std::memcmp(yn.data(), yf.data(), size_t(nw) * size_t(sh.rows) * sizeof(float)) == 0);
            }
        }

        if (sh.check_ld) {
            const int ldy = sh.rows + 17;
            const __nv_bfloat16 sentinel = __float2bfloat16_rn(-19.5f);
            std::vector<__nv_bfloat16> init_ld(size_t(sh.n) * size_t(ldy), sentinel);
            DevBuf<__nv_bfloat16> d_ld{init_ld.size()};
            d_ld.upload(init_ld);
            CHECK(f_q8e->matvec_ld(m, d_x.p, d_ld.p, sh.n, ldy, nullptr));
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
            // +1 half (2-byte offset): forces scalar path on non-splitk4 and disables splitk4 on wide-K shapes.
            DevBuf<__half> d_xu{xh.size() + 4u};
            CHECK(cudaMemcpy(d_xu.p + 1, xh.data(), xh.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
            DevBuf<float> d_yu{ref.size()};
            f_q8e->matvec_f32(m, d_xu.p + 1, d_yu.p, sh.n, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto yu = d_yu.download(ref.size());
            if (sh.cols < 2048) {
                CHECK(std::memcmp(yu.data(), yf.data(), ref.size() * sizeof(float)) == 0);
            } else {
                CHECK(max_diff(yu, ref) < 5e-3);
            }
        }

        // HIP Graph capture + multi-replay on splitk4 shape (256x2048) using RAII capture_graph / GraphExec;
        // poison and verify BOTH matvec output AND dequant_h output on every replay.
        if (sh.rows == 256 && sh.cols == 2048) {
            DevBuf<__half> d_dq_ref{size_t(sh.rows) * size_t(sh.cols)};
            f_q8e->dequant_h(m, d_dq_ref.p, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto dq_ref = d_dq_ref.download(size_t(sh.rows) * size_t(sh.cols));

            ScopedStream st;
            DevBuf<float> d_yg{ref.size()};
            DevBuf<__half> d_dg{size_t(sh.rows) * size_t(sh.cols)};
            cudaGraph_t gr = capture_graph(st.s, [&] {
                f_q8e->matvec_f32(m, d_x.p, d_yg.p, sh.n, st.s);
                f_q8e->dequant_h(m, d_dg.p, st.s);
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
        std::vector<float> ref_w;
        const auto raw = make_q8_0_raw(rng, rows, cols, ref_w);
        OwnedPool pool;
        const Mat m = f_q8e->load(raw, rows, cols, pool.uploader(), nullptr);
        const auto xf = rng.vec(size_t(n) * size_t(cols), 0.75f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        const __nv_bfloat16 sentinel = __float2bfloat16_rn(-11.25f);
        std::vector<__nv_bfloat16> init_ld(size_t(n) * size_t(ldy), sentinel);
        DevBuf<__nv_bfloat16> d_ld{init_ld.size()};
        d_ld.upload(init_ld);
        CHECK(f_q8e->matvec_ld(m, d_x.p, d_ld.p, n, ldy, nullptr));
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
                CHECK(std::fabs(g - rf) <= std::max(1e-2f, std::fabs(rf) * 2e-2f));
            }
            for (int r = rows; r < ldy; ++r) {
                CHECK(__bfloat16_as_ushort(got[size_t(c) * size_t(ldy) + size_t(r)]) == __bfloat16_as_ushort(sentinel));
            }
        }
    }
    std::fprintf(stderr, "q8-hip: matvec/matvec_ld/splitk4/multi-tile/cliff/LM-head/unaligned/graph OK (worst_err=%.6f)\n",
                 worst_err);
}

Mat load_q8e_mat(Rng & rng, const WeightFormat * f_q8e, OwnedPool & pool,
                 int rows, int cols, std::vector<float> & ref_w, bool edge_blocks = false) {
    const auto raw = make_q8_0_raw(rng, rows, cols, ref_w, edge_blocks);
    return f_q8e->load(raw, rows, cols, pool.uploader(), nullptr);
}

void test_q8_expert_matvec(Rng & rng, const WeightFormat * f_q8e) {
    // Covers kW=8 (k=32 nb=1<kW, k=96 non-64, k=256 rows=41 & rows=1), kW=16 (k=1024), kW=32 (k=3072),
    // matvec, matvec2, matvec2_swiglu, dedup (nc=1/2/4), dedup2, dedup2_swiglu, per_expert=false/true,
    // -1 & e==E sentinels, bank/format/alignment refusals, can_expert_matvec2, and dynamic-routing HIP graph replay.
    static constexpr std::pair<int, int> kExpCases[] = {
        {32, 9}, {96, 17}, {256, 41}, {256, 1}, {1024, 41}, {3072, 41},
    };
    const __nv_bfloat16 sentinel_bf = __float2bfloat16_rn(-5.25f);
    const __half sentinel_h = __float2half_rn(-3.75f);
    for (const auto [k, rows] : kExpCases) {
        const int E = 4, n = 5, topk = 2, total = n * topk;
        OwnedPool pool;
        std::vector<float> ref_a, ref_b;
        const Mat ma = load_q8e_mat(rng, f_q8e, pool, E * rows, k, ref_a, k == 96);
        const Mat mb = load_q8e_mat(rng, f_q8e, pool, E * rows, k, ref_b, k == 96);
        const auto xh = rand_f16_vec(rng, size_t(total) * size_t(k), 0.15f);
        // Expert 0 appears 4x (nc=4 LDS), expert 1 appears 2x (nc=2 reg), expert 2 appears 1x (nc=1),
        // expert 3 appears twice on the same token, and slot 5 is -1 (untouched sentinel).
        const std::vector<int> ids = {0, 1, 0, 2, 0, -1, 1, 0, 3, 3};
        const std::vector<int> slot_of = {0, 1, 2, 3};
        std::vector<__nv_bfloat16> init_y(size_t(total) * size_t(rows), sentinel_bf);
        std::vector<__half> init_ax(size_t(total) * size_t(rows), sentinel_h);

        DevBuf<__half> d_x{xh.size()};
        DevBuf<int> d_ids{ids.size()}, d_slot_of{slot_of.size()}, d_slots{size_t(total)};
        DevBuf<int> d_dmap_gu{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
        DevBuf<int> d_dmap_dn{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
        DevBuf<__nv_bfloat16> d_ya{init_y.size()}, d_yb{init_y.size()};
        DevBuf<__nv_bfloat16> d_ya2{init_y.size()}, d_yb2{init_y.size()};
        DevBuf<__nv_bfloat16> d_yda{init_y.size()}, d_ydb{init_y.size()}, d_yd1{init_y.size()};
        DevBuf<__nv_bfloat16> d_ype{init_y.size()}, d_ydpe{init_y.size()};
        DevBuf<__half> d_sw{init_ax.size()}, d_dsw{init_ax.size()};
        d_x.upload(xh); d_ids.upload(ids); d_slot_of.upload(slot_of);
        d_ya.upload(init_y); d_yb.upload(init_y); d_ya2.upload(init_y); d_yb2.upload(init_y);
        d_yda.upload(init_y); d_ydb.upload(init_y); d_yd1.upload(init_y);
        d_ype.upload(init_y); d_ydpe.upload(init_y);
        d_sw.upload(init_ax); d_dsw.upload(init_ax);

        f_q8e->expert_matvec(ma, d_x.p, d_ya.p, rows, d_ids.p, n, topk, false, nullptr);
        f_q8e->expert_matvec(mb, d_x.p, d_yb.p, rows, d_ids.p, n, topk, false, nullptr);
        f_q8e->expert_matvec2(ma, mb, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
        f_q8e->expert_matvec2_swiglu(ma, mb, d_x.p, d_sw.p, rows, d_ids.p, n, topk, nullptr);
        tqllm_cuda::moe_dedup_maps(d_ids.p, d_slot_of.p, total, topk, d_slots.p, d_dmap_gu.p, d_dmap_dn.p, total, nullptr);
        f_q8e->expert_matvec_dedup(ma, d_x.p, d_yd1.p, rows, d_dmap_gu.p, total, nullptr);
        f_q8e->expert_matvec_dedup2(ma, mb, d_x.p, d_yda.p, d_ydb.p, rows, d_dmap_gu.p, total, nullptr);
        f_q8e->expert_matvec_dedup2_swiglu(ma, mb, d_x.p, d_dsw.p, rows, d_dmap_gu.p, total, nullptr);
        f_q8e->expert_matvec(ma, d_x.p, d_ype.p, rows, d_ids.p, n, topk, true, nullptr);
        f_q8e->expert_matvec_dedup(ma, d_x.p, d_ydpe.p, rows, d_dmap_dn.p, total, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto ya = d_ya.download(init_y.size());
        const auto yb = d_yb.download(init_y.size());
        const auto ype = d_ype.download(init_y.size());
        const auto sw = d_sw.download(init_ax.size());
        check_bits_eq(ya, d_ya2.download(init_y.size()));
        check_bits_eq(yb, d_yb2.download(init_y.size()));
        check_bits_eq(ya, d_yd1.download(init_y.size()));
        check_bits_eq(ya, d_yda.download(init_y.size()));
        check_bits_eq(yb, d_ydb.download(init_y.size()));
        check_bits_eq(ype, d_ydpe.download(init_y.size()));
        check_bits_eq(sw, d_dsw.download(init_ax.size()));

        for (int a = 0; a < total; ++a) {
            const int e = ids[size_t(a)];
            const int xr_sh = a / topk;
            for (int r = 0; r < rows; ++r) {
                const size_t y_idx = size_t(a) * size_t(rows) + size_t(r);
                if (e < 0) {
                    CHECK(__bfloat16_as_ushort(ya[y_idx]) == __bfloat16_as_ushort(sentinel_bf));
                    CHECK(__bfloat16_as_ushort(yb[y_idx]) == __bfloat16_as_ushort(sentinel_bf));
                    CHECK(__bfloat16_as_ushort(ype[y_idx]) == __bfloat16_as_ushort(sentinel_bf));
                    CHECK(hbits(sw[y_idx]) == hbits(sentinel_h));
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
                const float sw_ref = host_swiglu_bf16_f32(__bfloat162float(ya[y_idx]), __bfloat162float(yb[y_idx]));
                check_f16_near(__half2float(sw[y_idx]), sw_ref);
            }
        }

        if (k == 256 && rows == 41) {
            // can_expert_matvec2 predicate matches check_paired_banks() preconditions.
            CHECK(f_q8e->can_expert_matvec2(ma, mb, rows));
            CHECK(!f_q8e->can_expert_matvec2(ma, mb, 0));
            CHECK(!f_q8e->can_expert_matvec2(ma, mb, E * rows + 1));
            Mat mb_short = mb;
            mb_short.rows = rows;
            CHECK(!f_q8e->can_expert_matvec2(ma, mb_short, rows));
            Mat mb_fmt = mb;
            mb_fmt.fmt = weight_format(GGML_Q8_0);
            CHECK(!f_q8e->can_expert_matvec2(ma, mb_fmt, rows));
            Mat mb_cols = mb;
            mb_cols.cols = k - 32;
            CHECK(!f_q8e->can_expert_matvec2(ma, mb_cols, rows));

            // Alignment, bank-bounds, paired-format, and mismatched-shape refusals.
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec(ma, d_x.p + 1, d_ya.p, rows, d_ids.p, n, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec_dedup(ma, d_x.p + 1, d_yd1.p, rows, d_dmap_gu.p, total, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec2_swiglu(ma, mb, d_x.p + 1, d_sw.p, rows, d_ids.p, n, topk, nullptr);
            });
            Mat ma_unalign = ma;
            ma_unalign.p = static_cast<const uint8_t *>(ma.p) + 1;
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec(ma_unalign, d_x.p, d_ya.p, rows, d_ids.p, n, topk, false, nullptr);
            });
            Mat ma_aux_unalign = ma;
            ma_aux_unalign.aux = static_cast<const uint8_t *>(ma.aux) + 1;
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec(ma_aux_unalign, d_x.p, d_ya.p, rows, d_ids.p, n, topk, false, nullptr);
            });
            Mat mb_unalign = mb;
            mb_unalign.p = static_cast<const uint8_t *>(mb.p) + 1;
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec2(ma, mb_unalign, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec(ma, d_x.p, d_ya.p, E * rows + 1, d_ids.p, n, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec_dedup(ma, d_x.p, d_yd1.p, E * rows + 1, d_dmap_gu.p, total, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec2(ma, mb_short, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec2_swiglu(ma, mb_short, d_x.p, d_sw.p, rows, d_ids.p, n, topk, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec_dedup2(ma, mb_short, d_x.p, d_yda.p, d_ydb.p, rows, d_dmap_gu.p, total, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec_dedup2_swiglu(ma, mb_short, d_x.p, d_dsw.p, rows, d_dmap_gu.p, total, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec2(ma, mb_fmt, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
            });
            expect_throw<std::runtime_error>([&] {
                f_q8e->expert_matvec2(ma, mb_cols, d_x.p, d_ya2.p, d_yb2.p, rows, d_ids.p, n, topk, nullptr);
            });
            expect_throw<std::runtime_error>([&] {
                f_q8e->expert_matvec_dedup2_swiglu(ma, mb_cols, d_x.p, d_dsw.p, rows, d_dmap_gu.p, total, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec(ma, d_x.p, d_ya.p, rows, d_ids.p, 32768, 2, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                f_q8e->expert_matvec_dedup2_swiglu(ma, mb, d_x.p, d_dsw.p, rows, d_dmap_gu.p, 0, nullptr);
            });

            // One-past-end device slot ID (e == E) must be skipped safely leaving the sentinel untouched.
            {
                std::vector<int> oob_ids = ids;
                oob_ids[5] = E;
                DevBuf<int> d_oob_ids{oob_ids.size()};
                d_oob_ids.upload(oob_ids);
                DevBuf<__nv_bfloat16> d_yoob{init_y.size()};
                DevBuf<__half> d_swoob{init_ax.size()};
                d_yoob.upload(init_y);
                d_swoob.upload(init_ax);
                f_q8e->expert_matvec(ma, d_x.p, d_yoob.p, rows, d_oob_ids.p, n, topk, false, nullptr);
                f_q8e->expert_matvec2_swiglu(ma, mb, d_x.p, d_swoob.p, rows, d_oob_ids.p, n, topk, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                check_bits_eq(d_yoob.download(init_y.size()), ya);
                check_bits_eq(d_swoob.download(init_ax.size()), sw);

                std::vector<int> oob_dmap(size_t(tqllm_cuda::kDedupStride), 0);
                oob_dmap[0] = E; oob_dmap[1] = 1; oob_dmap[2] = 0; oob_dmap[2 + tqllm_cuda::kDedupCols] = 5;
                DevBuf<int> d_oob_dmap{oob_dmap.size()};
                d_oob_dmap.upload(oob_dmap);
                d_yoob.upload(init_y);
                d_swoob.upload(init_ax);
                f_q8e->expert_matvec_dedup(ma, d_x.p, d_yoob.p, rows, d_oob_dmap.p, 1, nullptr);
                f_q8e->expert_matvec_dedup2_swiglu(ma, mb, d_x.p, d_swoob.p, rows, d_oob_dmap.p, 1, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                check_bits_eq(d_yoob.download(init_y.size()), init_y);
                check_bits_eq(d_swoob.download(init_ax.size()), init_ax);
            }

            // HIP Graph capture + poisoned replays including dynamic routing mutation on BOTH ids and dedup map.
            {
                ScopedStream st;
                DevBuf<int> d_gids{ids.size()};
                d_gids.upload(ids);
                DevBuf<int> d_gdmap_gu{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
                DevBuf<int> d_gdmap_dn{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
                tqllm_cuda::moe_dedup_maps(d_gids.p, d_slot_of.p, total, topk, d_slots.p,
                                           d_gdmap_gu.p, d_gdmap_dn.p, total, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                DevBuf<__nv_bfloat16> d_ga{init_y.size()}, d_gb{init_y.size()}, d_gda{init_y.size()}, d_gdb{init_y.size()};
                DevBuf<__half> d_gsw{init_ax.size()}, d_gdsw{init_ax.size()};
                cudaGraph_t gr = capture_graph(st.s, [&] {
                    f_q8e->expert_matvec2(ma, mb, d_x.p, d_ga.p, d_gb.p, rows, d_gids.p, n, topk, st.s);
                    f_q8e->expert_matvec2_swiglu(ma, mb, d_x.p, d_gsw.p, rows, d_gids.p, n, topk, st.s);
                    f_q8e->expert_matvec_dedup2(ma, mb, d_x.p, d_gda.p, d_gdb.p, rows, d_gdmap_gu.p, total, st.s);
                    f_q8e->expert_matvec_dedup2_swiglu(ma, mb, d_x.p, d_gdsw.p, rows, d_gdmap_gu.p, total, st.s);
                });
                GraphExec gx(instantiate_graph(gr));
                for (int rep = 0; rep < 2; ++rep) {
                    d_ga.upload(init_y); d_gb.upload(init_y); d_gda.upload(init_y); d_gdb.upload(init_y);
                    d_gsw.upload(init_ax); d_gdsw.upload(init_ax);
                    CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                    CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                    check_bits_eq(d_ga.download(init_y.size()), ya);
                    check_bits_eq(d_gb.download(init_y.size()), yb);
                    check_bits_eq(d_gsw.download(init_ax.size()), sw);
                    check_bits_eq(d_gda.download(init_y.size()), ya);
                    check_bits_eq(d_gdb.download(init_y.size()), yb);
                    check_bits_eq(d_gdsw.download(init_ax.size()), sw);
                }
                // Mutate routing IDs AND rebuild captured dedup map before replay without re-capture.
                std::vector<int> ids2 = ids;
                ids2[0] = 2; ids2[5] = 1; ids2[8] = -1;
                d_gids.upload(ids2);
                tqllm_cuda::moe_dedup_maps(d_gids.p, d_slot_of.p, total, topk, d_slots.p,
                                           d_gdmap_gu.p, d_gdmap_dn.p, total, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                d_ga.upload(init_y); d_gb.upload(init_y); d_gda.upload(init_y); d_gdb.upload(init_y);
                d_gsw.upload(init_ax); d_gdsw.upload(init_ax);
                CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                DevBuf<__nv_bfloat16> d_ref2a{init_y.size()}, d_ref2b{init_y.size()};
                DevBuf<__half> d_ref2sw{init_ax.size()};
                d_ref2a.upload(init_y); d_ref2b.upload(init_y); d_ref2sw.upload(init_ax);
                f_q8e->expert_matvec2(ma, mb, d_x.p, d_ref2a.p, d_ref2b.p, rows, d_gids.p, n, topk, nullptr);
                f_q8e->expert_matvec2_swiglu(ma, mb, d_x.p, d_ref2sw.p, rows, d_gids.p, n, topk, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto ref2a = d_ref2a.download(init_y.size());
                const auto ref2b = d_ref2b.download(init_y.size());
                const auto ref2sw = d_ref2sw.download(init_ax.size());
                check_bits_eq(d_ga.download(init_y.size()), ref2a);
                check_bits_eq(d_gb.download(init_y.size()), ref2b);
                check_bits_eq(d_gsw.download(init_ax.size()), ref2sw);
                check_bits_eq(d_gda.download(init_y.size()), ref2a);
                check_bits_eq(d_gdb.download(init_y.size()), ref2b);
                check_bits_eq(d_gdsw.download(init_ax.size()), ref2sw);
            }
        }
    }

    // Dedup boundary cases: groups=129 > kDedupGridGroups with LDS s_acc reuse across passes (nc=8 pass 0,
    // nc=4 pass 1 at gi=128), nc=0 and negative nc=-3 no-ops, both dedup & dedup2_swiglu,
    // plus RDNA4 512m cliff shape (rows=2048, k=2080 -> kW=32 -> gx=512 -> 520).
    {
        const int E = 2, rows = 17, k = 128, n_tok = 13, groups = 129;
        OwnedPool pool;
        std::vector<float> unused_a, unused_b;
        const Mat ma = load_q8e_mat(rng, f_q8e, pool, E * rows, k, unused_a);
        const Mat mb = load_q8e_mat(rng, f_q8e, pool, E * rows, k, unused_b);
        const auto xh = rand_f16_vec(rng, size_t(n_tok) * size_t(k), 0.2f);
        constexpr int kDC = tqllm_cuda::kDedupCols;
        constexpr int kDS = tqllm_cuda::kDedupStride;
        std::vector<int> dmap(size_t(groups) * size_t(kDS), -1);
        dmap[0] = 0; dmap[1] = 10;  // clamped to kDC=8 -> writes out rows 0..7, leaves 8 untouched
        for (int c = 0; c < kDC; ++c) { dmap[size_t(2 + c)] = c; dmap[size_t(2 + kDC + c)] = c; }
        dmap[size_t(kDS) + 0] = 0; dmap[size_t(kDS) + 1] = 0;    // nc=0 no-op
        dmap[2u * size_t(kDS) + 0] = 1; dmap[2u * size_t(kDS) + 1] = -3;  // negative nc no-op
        dmap[128u * size_t(kDS) + 0] = 1;  // second grid-stride pass of blockIdx.y==0 using LDS path (nc=4)
        dmap[128u * size_t(kDS) + 1] = 4;
        for (int c = 0; c < 4; ++c) {
            dmap[128u * size_t(kDS) + size_t(2 + c)] = 9 + c;
            dmap[128u * size_t(kDS) + size_t(2 + kDC + c)] = 9 + c;
        }

        std::vector<__nv_bfloat16> init_y(size_t(n_tok) * size_t(rows), sentinel_bf);
        std::vector<__half> init_ax(size_t(n_tok) * size_t(rows), sentinel_h);
        DevBuf<__half> d_x{xh.size()};
        DevBuf<int> d_dmap{dmap.size()};
        DevBuf<__nv_bfloat16> d_yd{init_y.size()}, d_ym{init_y.size()};
        DevBuf<__half> d_dsw{init_ax.size()}, d_msw{init_ax.size()};
        d_x.upload(xh); d_dmap.upload(dmap);
        d_yd.upload(init_y); d_ym.upload(init_y); d_dsw.upload(init_ax); d_msw.upload(init_ax);
        f_q8e->expert_matvec_dedup(ma, d_x.p, d_yd.p, rows, d_dmap.p, groups, nullptr);
        f_q8e->expert_matvec_dedup2_swiglu(ma, mb, d_x.p, d_dsw.p, rows, d_dmap.p, groups, nullptr);
        const std::vector<int> ids_ref = {0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 1, 1, 1};
        DevBuf<int> d_ids_ref{ids_ref.size()};
        d_ids_ref.upload(ids_ref);
        f_q8e->expert_matvec(ma, d_x.p, d_ym.p, rows, d_ids_ref.p, n_tok, 1, true, nullptr);
        f_q8e->expert_matvec2_swiglu(ma, mb, d_x.p, d_msw.p, rows, d_ids_ref.p, n_tok, 1, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto yd = d_yd.download(init_y.size());
        const auto dsw = d_dsw.download(init_ax.size());
        check_bits_eq(yd, d_ym.download(init_y.size()));
        check_bits_eq(dsw, d_msw.download(init_ax.size()));
        for (int r = 0; r < rows; ++r) {
            CHECK(__bfloat16_as_ushort(yd[8u * size_t(rows) + size_t(r)]) == __bfloat16_as_ushort(sentinel_bf));
            CHECK(hbits(dsw[8u * size_t(rows) + size_t(r)]) == hbits(sentinel_h));
        }

        // RDNA4 512m cliff padding in dispatch_subwave (rows=2048, k=2080 -> kW=32 -> gx=512 -> padded 520).
        const int cr = 2048, ck = 2080;
        std::vector<float> cref_w;
        const Mat cm = load_q8e_mat(rng, f_q8e, pool, cr, ck, cref_w);
        const auto cxh = rand_f16_vec(rng, static_cast<size_t>(ck), 0.1f);
        DevBuf<__half> d_cx{cxh.size()};
        DevBuf<int> d_cids{1u};
        const std::vector<int> cids = {0};
        d_cx.upload(cxh); d_cids.upload(cids);
        std::vector<__nv_bfloat16> cy_init(size_t(cr) + 32u, sentinel_bf);
        DevBuf<__nv_bfloat16> d_cy{cy_init.size()};
        d_cy.upload(cy_init);
        f_q8e->expert_matvec(cm, d_cx.p, d_cy.p, cr, d_cids.p, 1, 1, false, nullptr);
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
            CHECK(__bfloat16_as_ushort(cy[size_t(r)]) == __bfloat16_as_ushort(sentinel_bf));
        }
    }
}

void test_q8_expert_gemm(Rng & rng, const WeightFormat * f_q8e) {
    // Covers all 1..4 WMMA col-group counts, interior -1 sentinels, trailing canary, per_expert=false/true,
    // clamp>0 & clamp<=0, fused gate+up SwiGLU (expert_gemm_gateup across 1..5 32-col tiles),
    // non-64 k=96, counts>cap clamping, negative/zero counts, refusals, and dynamic graph replay.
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
        OwnedPool pool;
        std::vector<float> ref_g, ref_u;
        const Mat mg = load_q8e_mat(rng, f_q8e, pool, E * rows, k, ref_g, k == 96);
        const Mat mu = load_q8e_mat(rng, f_q8e, pool, E * rows, k, ref_u, k == 96);
        const auto xh = rand_f16_vec(rng, size_t(total_asg) * size_t(k), 0.12f);

        const size_t y_elems = size_t(out_rows) * size_t(rows);
        DevBuf<__half> d_x{xh.size()};
        DevBuf<__half> d_yact{y_elems}, d_yact_dev{y_elems}, d_ygu{y_elems};
        DevBuf<int> d_cnt{h_counts.size()}, d_grp{h_groups.size()};
        DevBuf<__nv_bfloat16> d_ydev{y_elems}, d_yhost{y_elems}, d_yu{y_elems};
        d_x.upload(xh); d_cnt.upload(h_counts); d_grp.upload(h_groups);

        if (k == 1024) {
            CHECK(f_q8e->expert_gemm(mg, d_x.p, d_ydev.p, rows, nullptr, nullptr, 0, E, topk, false, nullptr));
            CHECK(f_q8e->expert_gemm(mg, d_x.p, d_ydev.p, rows, nullptr, nullptr, cap, 0, topk, false, nullptr));
            CHECK(f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows, nullptr, nullptr, 0, E, topk, nullptr));
            CHECK(f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows, nullptr, nullptr, cap, 0, topk, nullptr));
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, -1, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, -1, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, -1, E, topk, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows, nullptr, d_grp.p, cap, E, topk, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm(mg, d_x.p, d_ydev.p, rows + 1, d_cnt.p, d_grp.p, cap, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_with_host_counts(mg, d_x.p, d_ydev.p, rows + 1, d_cnt.p, h_counts.data(),
                                                          d_grp.p, cap, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_clamped_relu_sqr_h(mg, d_x.p, d_yact.p, rows + 1, 16.0f, d_cnt.p,
                                                             h_counts.data(), d_grp.p, cap, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows + 1, d_cnt.p, d_grp.p, cap, E, topk, nullptr);
            });
            Mat m_unalign = mg;
            m_unalign.p = static_cast<const uint8_t *>(mg.p) + 1;
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm(m_unalign, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_gateup(m_unalign, mu, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr);
            });
            Mat mu_unalign = mu;
            mu_unalign.p = static_cast<const uint8_t *>(mu.p) + 1;
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_gateup(mg, mu_unalign, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr);
            });
            Mat m_aux_unalign = mg;
            m_aux_unalign.aux = static_cast<const uint8_t *>(mg.aux) + 1;
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm(m_aux_unalign, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, E, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_gateup(m_aux_unalign, mu, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr);
            });
            Mat mu_aux_unalign = mu;
            mu_aux_unalign.aux = static_cast<const uint8_t *>(mu.aux) + 1;
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_gateup(mg, mu_aux_unalign, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                (void) f_q8e->expert_gemm_gateup(mg, mu, d_x.p + 1, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr);
            });
            for (const int * hc : {static_cast<const int *>(nullptr), h_counts.data()}) {
                expect_throw<std::invalid_argument>([&] {
                    (void) f_q8e->expert_gemm_with_host_counts(mg, d_x.p + 1, d_ydev.p, rows,
                                                              d_cnt.p, hc, d_grp.p, cap, E, topk, false, nullptr);
                });
            }
            // Mismatched gate/up format/shape returns false cleanly without launching.
            Mat mu_diff = mu;
            mu_diff.cols = k - 32;
            CHECK(!f_q8e->expert_gemm_gateup(mg, mu_diff, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr));
            mu_diff = mu;
            mu_diff.rows = rows;
            CHECK(!f_q8e->expert_gemm_gateup(mg, mu_diff, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr));
            mu_diff = mu;
            mu_diff.fmt = weight_format(GGML_Q8_0);
            CHECK(!f_q8e->expert_gemm_gateup(mg, mu_diff, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr));
        }

        const uint16_t kCanary = 0x5A5Au;
        std::vector<__nv_bfloat16> ydev_per_exp_ref;
        std::vector<__half> ygu_ref;
        for (bool per_exp : {false, true}) {
            const float clamp = per_exp ? 0.0f : 16.0f;
            CHECK(cudaMemset(d_ydev.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_yhost.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_yact.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_yact_dev.p, 0x5A, y_elems * 2u) == cudaSuccess);
            if (!per_exp) {
                CHECK(cudaMemset(d_yu.p, 0x5A, y_elems * 2u) == cudaSuccess);
                CHECK(cudaMemset(d_ygu.p, 0x5A, y_elems * 2u) == cudaSuccess);
            }

            const int * host_dev_cnt = per_exp ? nullptr : d_cnt.p;
            CHECK(f_q8e->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, E, topk, per_exp, nullptr));
            CHECK(f_q8e->expert_gemm_with_host_counts(mg, d_x.p, d_yhost.p, rows, host_dev_cnt, h_counts.data(),
                                                      d_grp.p, cap, E, topk, per_exp, nullptr));
            CHECK(f_q8e->expert_gemm_clamped_relu_sqr_h(mg, d_x.p, d_yact.p, rows, clamp, host_dev_cnt,
                                                        h_counts.data(), d_grp.p, cap, E, topk, per_exp, nullptr));
            CHECK(f_q8e->expert_gemm_clamped_relu_sqr_h(mg, d_x.p, d_yact_dev.p, rows, clamp, d_cnt.p,
                                                        nullptr, d_grp.p, cap, E, topk, per_exp, nullptr));
            if (!per_exp) {
                CHECK(f_q8e->expert_gemm(mu, d_x.p, d_yu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, false, nullptr));
                CHECK(f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr));
            }
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const auto ydev = d_ydev.download(y_elems);
            const auto yhost = d_yhost.download(y_elems);
            const auto yact = d_yact.download(y_elems);
            const auto yact_dev = d_yact_dev.download(y_elems);
            const auto yu = !per_exp ? d_yu.download(y_elems) : std::vector<__nv_bfloat16>{};
            const auto ygu = !per_exp ? d_ygu.download(y_elems) : std::vector<__half>{};
            check_bits_eq(ydev, yhost);
            check_bits_eq(yact, yact_dev);
            if (per_exp) ydev_per_exp_ref = ydev;
            else ygu_ref = ygu;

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
                            acc += double(ref_g[(size_t(e) * size_t(rows) + size_t(r)) * size_t(k) + size_t(c)]) *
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
                            check_f16_near(__half2float(yact[y_idx]), ract);
                        }
                        if (!per_exp) {
                            const float sw_ref = host_swiglu_bf16_f32(gy, __bfloat162float(yu[y_idx]));
                            check_f16_near(__half2float(ygu[y_idx]), sw_ref);
                        }
                    }
                }
            }
            for (int a = 0; a < out_rows; ++a) {
                if (written[size_t(a)]) continue;
                for (int r = 0; r < rows; ++r) {
                    const size_t y_idx = size_t(a) * size_t(rows) + size_t(r);
                    CHECK(__bfloat16_as_ushort(ydev[y_idx]) == kCanary && hbits(yact[y_idx]) == kCanary);
                    if (!per_exp) CHECK(hbits(ygu[y_idx]) == kCanary);
                }
            }

            // HIP Graph capture + poisoned replays including dynamic count mutation on replay #2.
            if (k == 1024 && !per_exp) {
                ScopedStream st;
                DevBuf<int> d_gcnt{h_counts.size()};
                d_gcnt.upload(h_counts);
                DevBuf<__nv_bfloat16> d_gg{y_elems};
                DevBuf<__half> d_ga{y_elems}, d_ggu{y_elems};
                cudaGraph_t gr = capture_graph(st.s, [&] {
                    CHECK(f_q8e->expert_gemm(mg, d_x.p, d_gg.p, rows, d_gcnt.p, d_grp.p, cap, E, topk, false, st.s));
                    CHECK(f_q8e->expert_gemm_clamped_relu_sqr_h(mg, d_x.p, d_ga.p, rows, clamp, d_gcnt.p, nullptr,
                                                                d_grp.p, cap, E, topk, false, st.s));
                    CHECK(f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_ggu.p, rows, d_gcnt.p, d_grp.p, cap, E, topk, st.s));
                });
                GraphExec gx(instantiate_graph(gr));
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK(cudaMemsetAsync(d_gg.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                    CHECK(cudaMemsetAsync(d_ga.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                    CHECK(cudaMemsetAsync(d_ggu.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                    CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                    CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                    check_bits_eq(d_gg.download(y_elems), ydev);
                    check_bits_eq(d_ga.download(y_elems), yact);
                    check_bits_eq(d_ggu.download(y_elems), ygu);
                }
                std::vector<int> counts2 = h_counts;
                counts2[1] = 0;
                d_gcnt.upload(counts2);
                CHECK(cudaMemsetAsync(d_gg.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                CHECK(cudaMemsetAsync(d_ga.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                CHECK(cudaMemsetAsync(d_ggu.p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
                CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                const auto gg2 = d_gg.download(y_elems);
                const auto ga2 = d_ga.download(y_elems);
                const auto ggu2 = d_ggu.download(y_elems);
                const int a_exp1 = h_groups[size_t(1) * size_t(cap)];
                const int a_exp7 = h_groups[size_t(7) * size_t(cap)];
                for (int r = 0; r < rows; ++r) {
                    const size_t i1 = size_t(a_exp1) * size_t(rows) + size_t(r);
                    CHECK(__bfloat16_as_ushort(gg2[i1]) == kCanary && hbits(ga2[i1]) == kCanary && hbits(ggu2[i1]) == kCanary);
                    const size_t i7 = size_t(a_exp7) * size_t(rows) + size_t(r);
                    CHECK(__bfloat16_as_ushort(gg2[i7]) == __bfloat16_as_ushort(ydev[i7]));
                    CHECK(hbits(ga2[i7]) == hbits(yact[i7]));
                    CHECK(hbits(ggu2[i7]) == hbits(ygu[i7]));
                }
            }
        }

        // counts > capacity clamping + negative count on empty expert + all-zero host_counts (nb_tiles == 0).
        if (k == 1024) {
            std::vector<int> over_counts = h_counts;
            over_counts[0] = -5;
            over_counts[7] = cap + 37;
            DevBuf<int> d_over{over_counts.size()};
            d_over.upload(over_counts);
            CHECK(cudaMemset(d_ydev.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_yhost.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_ygu.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(f_q8e->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_over.p, d_grp.p, cap, E, topk, true, nullptr));
            CHECK(f_q8e->expert_gemm_with_host_counts(mg, d_x.p, d_yhost.p, rows, nullptr, over_counts.data(),
                                                      d_grp.p, cap, E, topk, true, nullptr));
            CHECK(f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows, d_over.p, d_grp.p, cap, E, topk, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            check_bits_eq(d_ydev.download(y_elems), ydev_per_exp_ref);
            check_bits_eq(d_yhost.download(y_elems), ydev_per_exp_ref);
            check_bits_eq(d_ygu.download(y_elems), ygu_ref);

            const std::vector<int> zero_counts(size_t(E), 0);
            CHECK(cudaMemset(d_yhost.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(f_q8e->expert_gemm_with_host_counts(mg, d_x.p, d_yhost.p, rows, nullptr, zero_counts.data(),
                                                      d_grp.p, cap, E, topk, true, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            for (__nv_bfloat16 b : d_yhost.download(y_elems)) CHECK(__bfloat16_as_ushort(b) == kCanary);
        }
    }
}

void test_q8_expert_epilogue_exact(const WeightFormat * f_q8e) {
    // 1. Exact BF16-sensitive SwiGLU bit-identity across matvec2_swiglu, dedup2_swiglu, and expert_gemm_gateup.
    //    Row 0: g = 1.0, u = 1.0 + 2^-9 -> BF16(u) = 1.0 -> FP16 0x39d9 (unrounded would be 0x39dc, 3 ULPs off).
    //    Row 1: g = 1.0 + 3*2^-9 -> BF16(g) = 1.0 + 2^-7, u = 1.0 + 3*2^-9 -> BF16(u) = 1.0 + 2^-7 (rounds UP).
    //    Row 2: g = -100.0 (expf(-g) overflows -> +Inf -> 0.0h), u = 2.0.
    //    Row 3: g = +20.0 (sigmoid -> 1.0), u = 2.0 -> exact 40.0h.
    {
        const int rows = 4, k = 32;
        std::vector<int8_t> wg(size_t(rows) * size_t(k), 0), wu(size_t(rows) * size_t(k), 0);
        std::vector<__half> ag(size_t(rows), __float2half_rn(1.0f)), au(size_t(rows), __float2half_rn(1.0f));
        std::vector<__half> xh(size_t(k), __float2half_rn(0.0f));
        xh[0] = __float2half_rn(1.0f);
        xh[1] = __float2half_rn(std::ldexp(1.0f, -9));  // exact FP16 2^-9

        wg[0 * k + 0] = 1;                             wu[0 * k + 0] = 1; wu[0 * k + 1] = 1;
        wg[1 * k + 0] = 1; wg[1 * k + 1] = 3;          wu[1 * k + 0] = 1; wu[1 * k + 1] = 3;
        wg[2 * k + 0] = -100;                          wu[2 * k + 0] = 2;
        wg[3 * k + 0] = 20;                            wu[3 * k + 0] = 2;

        DevBuf<int8_t> d_wg{wg.size()}, d_wu{wu.size()};
        DevBuf<__half> d_ag{ag.size()}, d_au{au.size()}, d_x{xh.size()};
        DevBuf<__half> d_mv{size_t(rows)}, d_dd{size_t(rows)}, d_gm{size_t(rows)};
        d_wg.upload(wg); d_ag.upload(ag); d_wu.upload(wu); d_au.upload(au); d_x.upload(xh);

        const std::vector<int> ids = {0}, cnt = {1}, grp = {0};
        std::vector<int> dmap(size_t(tqllm_cuda::kDedupStride), 0);
        dmap[0] = 0; dmap[1] = 1; dmap[2] = 0; dmap[2 + tqllm_cuda::kDedupCols] = 0;
        DevBuf<int> d_ids{ids.size()}, d_cnt{cnt.size()}, d_grp{grp.size()}, d_dmap{dmap.size()};
        d_ids.upload(ids); d_cnt.upload(cnt); d_grp.upload(grp); d_dmap.upload(dmap);

        const Mat mg{d_wg.p, kIdQ8e, rows, k, d_ag.p, f_q8e};
        const Mat mu{d_wu.p, kIdQ8e, rows, k, d_au.p, f_q8e};
        f_q8e->expert_matvec2_swiglu(mg, mu, d_x.p, d_mv.p, rows, d_ids.p, 1, 1, nullptr);
        f_q8e->expert_matvec_dedup2_swiglu(mg, mu, d_x.p, d_dd.p, rows, d_dmap.p, 1, nullptr);
        CHECK(f_q8e->expert_gemm_gateup(mg, mu, d_x.p, d_gm.p, rows, d_cnt.p, d_grp.p, 1, 1, 1, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto h_mv = d_mv.download(size_t(rows));
        const auto h_dd = d_dd.download(size_t(rows));
        const auto h_gm = d_gm.download(size_t(rows));
        for (int r = 0; r < rows; ++r) {
            hip_dense_test::check_f16_equal_zero_tolerant(hbits(h_mv[size_t(r)]), hbits(h_dd[size_t(r)]));
            hip_dense_test::check_f16_equal_zero_tolerant(hbits(h_mv[size_t(r)]), hbits(h_gm[size_t(r)]));
        }

        const uint16_t exp0 = hbits(__float2half_rn(host_swiglu_bf16_f32(1.0f, 1.0f + std::ldexp(1.0f, -9))));
        const uint16_t exp1 = hbits(__float2half_rn(host_swiglu_bf16_f32(1.0f + 3.0f * std::ldexp(1.0f, -9),
                                                                         1.0f + 3.0f * std::ldexp(1.0f, -9))));
        CHECK(exp0 == 0x39d9u);
        CHECK(hbits(h_mv[0]) == exp0 && hbits(h_dd[0]) == exp0 && hbits(h_gm[0]) == exp0);
        CHECK(hbits(h_mv[1]) == exp1 && hbits(h_dd[1]) == exp1 && hbits(h_gm[1]) == exp1);
        CHECK(__half2float(h_mv[2]) == 0.0f && __half2float(h_dd[2]) == 0.0f && __half2float(h_gm[2]) == 0.0f);
        CHECK(hbits(h_mv[3]) == hbits(__float2half_rn(40.0f)) &&
              hbits(h_dd[3]) == hbits(__float2half_rn(40.0f)) &&
              hbits(h_gm[3]) == hbits(__float2half_rn(40.0f)));
    }

    // 2. Deterministic exceptional clamped ReLU^2 cases across NaN, -Inf, negative, 0, normal positive,
    //    saturation (+500), and +Inf under clamp_scale in {16.0f, 0.0f, -4.0f, qNaN} on both packed & device paths.
    {
        const int rows = 7, k = 32;
        std::vector<int8_t> w(size_t(rows) * size_t(k), 0);
        for (int r = 0; r < rows; ++r) w[size_t(r) * size_t(k)] = 1;
        auto h_from_bits = [](uint16_t b) {
            __half h{};
            std::memcpy(&h, &b, 2u);
            return h;
        };
        const std::vector<__half> aux = {
            h_from_bits(0x7E00u),          // row 0: qNaN
            h_from_bits(0xFC00u),          // row 1: -Inf
            __float2half_rn(-3.5f),        // row 2: negative
            __float2half_rn(0.0f),         // row 3: +0.0
            __float2half_rn(3.5f),         // row 4: positive non-saturated
            __float2half_rn(500.0f),       // row 5: positive saturated (500^2 -> +Inf unclamped, 256 clamped)
            h_from_bits(0x7C00u),          // row 6: +Inf
        };
        std::vector<__half> xh(size_t(k), __float2half_rn(0.0f));
        xh[0] = __float2half_rn(1.0f);

        DevBuf<int8_t> d_w{w.size()};
        DevBuf<__half> d_a{aux.size()}, d_x{xh.size()}, d_yh{size_t(rows)}, d_yd{size_t(rows)};
        d_w.upload(w); d_a.upload(aux); d_x.upload(xh);
        const std::vector<int> cnt = {1}, grp = {0};
        DevBuf<int> d_cnt{cnt.size()}, d_grp{grp.size()};
        d_cnt.upload(cnt); d_grp.upload(grp);
        const Mat m{d_w.p, kIdQ8e, rows, k, d_a.p, f_q8e};

        const float clamps[4] = {16.0f, 0.0f, -4.0f, std::numeric_limits<float>::quiet_NaN()};
        for (float cl : clamps) {
            CHECK(f_q8e->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_yh.p, rows, cl, d_cnt.p, cnt.data(),
                                                        d_grp.p, 1, 1, 1, true, nullptr));
            CHECK(f_q8e->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_yd.p, rows, cl, d_cnt.p, nullptr,
                                                        d_grp.p, 1, 1, 1, true, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto yh = d_yh.download(size_t(rows));
            check_bits_eq(yh, d_yd.download(size_t(rows)));
            // Rows 0..3 (NaN, -Inf, -3.5, 0.0) must all produce exact +0.0h (0x0000).
            for (int r = 0; r < 4; ++r) CHECK(hbits(yh[size_t(r)]) == 0x0000u);
            if (cl > 0.0f) {
                const float r4 = std::pow(cl * std::tanh(3.5f / cl), 2.0f);
                check_f16_near(__half2float(yh[4]), r4);
                CHECK(hbits(yh[5]) == hbits(__float2half_rn(cl * cl)));
                CHECK(hbits(yh[6]) == hbits(__float2half_rn(cl * cl)));
            } else {
                CHECK(hbits(yh[4]) == hbits(__float2half_rn(12.25f)));
                CHECK(hbits(yh[5]) == 0x7C00u);  // +Inf
                CHECK(hbits(yh[6]) == 0x7C00u);  // +Inf
            }
        }
    }
}

void test_q8_expert_gemm_multiflush_and_grid_stride(const WeightFormat * f_q8e) {
    // 1. Multi-flush host-counts GEMM (> 768 packed tiles: 400 experts x 2 tiles = 800 tiles),
    //    covering both BF16 GEMM and clamped ReLU^2 FP16 GEMM.
    {
        const int mE = 400, mRows = 64, mK = 32, mCap = 65, mTotal = mE * mCap;
        std::vector<int> m_counts(size_t(mE), mCap);
        std::vector<int> m_groups(static_cast<size_t>(mTotal));
        for (int i = 0; i < mTotal; ++i) m_groups[size_t(i)] = i;
        std::vector<int8_t> mw(size_t(mE) * size_t(mRows) * size_t(mK), 0);
        std::vector<__half> ma(size_t(mE) * size_t(mRows), __float2half_rn(0.0f));
        for (int e = 0; e < mE; ++e) {
            const int8_t qv = int8_t(1 + (e % 15));
            const __half sc = __float2half_rn(0.0625f * float(1 + ((e / 15) % 8)));
            for (int r = 0; r < mRows; ++r) {
                const size_t row_idx = size_t(e) * size_t(mRows) + size_t(r);
                std::memset(mw.data() + row_idx * size_t(mK), qv, size_t(mK));
                ma[row_idx] = sc;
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
        DevBuf<int8_t> dm_w{mw.size()};
        DevBuf<__half> dm_a{ma.size()}, dm_x{mx.size()};
        DevBuf<__half> dm_ah{size_t(mTotal) * size_t(mRows)}, dm_ad{size_t(mTotal) * size_t(mRows)};
        DevBuf<int> dm_cnt{m_counts.size()}, dm_grp{m_groups.size()};
        DevBuf<__nv_bfloat16> dm_yh{size_t(mTotal) * size_t(mRows)}, dm_yd{size_t(mTotal) * size_t(mRows)};
        dm_w.upload(mw); dm_a.upload(ma); dm_x.upload(mx); dm_cnt.upload(m_counts); dm_grp.upload(m_groups);
        const Mat mm{dm_w.p, kIdQ8e, mE * mRows, mK, dm_a.p, f_q8e};
        CHECK(cudaMemset(dm_yh.p, 0x5A, size_t(mTotal) * size_t(mRows) * 2u) == cudaSuccess);
        CHECK(cudaMemset(dm_yd.p, 0x5A, size_t(mTotal) * size_t(mRows) * 2u) == cudaSuccess);
        CHECK(cudaMemset(dm_ah.p, 0x5A, size_t(mTotal) * size_t(mRows) * 2u) == cudaSuccess);
        CHECK(cudaMemset(dm_ad.p, 0x5A, size_t(mTotal) * size_t(mRows) * 2u) == cudaSuccess);
        CHECK(f_q8e->expert_gemm_with_host_counts(mm, dm_x.p, dm_yh.p, mRows, nullptr, m_counts.data(),
                                                  dm_grp.p, mCap, mE, 1, true, nullptr));
        CHECK(f_q8e->expert_gemm(mm, dm_x.p, dm_yd.p, mRows, dm_cnt.p, dm_grp.p, mCap, mE, 1, true, nullptr));
        CHECK(f_q8e->expert_gemm_clamped_relu_sqr_h(mm, dm_x.p, dm_ah.p, mRows, 0.0f, nullptr, m_counts.data(),
                                                    dm_grp.p, mCap, mE, 1, true, nullptr));
        CHECK(f_q8e->expert_gemm_clamped_relu_sqr_h(mm, dm_x.p, dm_ad.p, mRows, 0.0f, dm_cnt.p, nullptr,
                                                    dm_grp.p, mCap, mE, 1, true, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto yh = dm_yh.download(size_t(mTotal) * size_t(mRows));
        const auto ah = dm_ah.download(size_t(mTotal) * size_t(mRows));
        check_bits_eq(yh, dm_yd.download(size_t(mTotal) * size_t(mRows)));
        check_bits_eq(ah, dm_ad.download(size_t(mTotal) * size_t(mRows)));
        for (int e = 0; e < mE; ++e) {
            const float wv = float(1 + (e % 15)) * (0.0625f * float(1 + ((e / 15) % 8)));
            for (int j : {0, 63, 64}) {
                const float xv = (j < 64) ? 0.125f : 0.375f;
                const float want = round_bf16(32.0f * wv * xv);
                const float got0 = __bfloat162float(yh[size_t(e * mCap + j) * size_t(mRows)]);
                const float gotL = __bfloat162float(yh[size_t(e * mCap + j) * size_t(mRows) + size_t(mRows - 1)]);
                CHECK(got0 == want && gotL == want);
                CHECK(hbits(ah[size_t(e * mCap + j) * size_t(mRows)]) == hbits(__float2half_rn(want * want)));
            }
        }
    }

    // 2. Device-counts grid-stride (total_y = 65536 > 65535 -> e=0 and e=65535 share blockIdx.y==0) with
    //    gRows=19 (multi-wave), gK=64 (nb=2, exercises inter-block barrier), distinct effective weights across
    //    experts AND distinct gate/up banks, covering expert_gemm, host_counts fallback, clamped_relu_sqr_h, & gateup.
    {
        const int gE = 65536, gRows = 19, gK = 64, gCap = 1, gNb = gK / 32;
        std::vector<int8_t> wg(size_t(gE) * size_t(gRows) * size_t(gK), 0);
        std::vector<int8_t> wu(size_t(gE) * size_t(gRows) * size_t(gK), 0);
        std::vector<__half> ag(size_t(gE) * size_t(gRows) * size_t(gNb), __float2half_rn(0.0f));
        std::vector<__half> au(size_t(gE) * size_t(gRows) * size_t(gNb), __float2half_rn(0.0f));
        auto set_exp = [&](std::vector<int8_t> & w, std::vector<__half> & a, int e, int8_t qv, float sc) {
            const __half sh = __float2half_rn(sc);
            for (int r = 0; r < gRows; ++r) {
                const size_t idx = size_t(e) * size_t(gRows) + size_t(r);
                std::memset(w.data() + idx * size_t(gK), qv, size_t(gK));
                for (int b = 0; b < gNb; ++b) a[idx * size_t(gNb) + size_t(b)] = sh;
            }
        };
        set_exp(wg, ag, 0, 2, 0.125f);      // gate e=0:     w = 0.25  -> dot(x=0.25) = 64 * 0.25 * 0.25 = 4.0
        set_exp(wg, ag, 65535, 3, 0.25f);   // gate e=65535: w = 0.75  -> dot(x=0.25) = 64 * 0.75 * 0.25 = 12.0
        set_exp(wu, au, 0, 4, 0.125f);      // up   e=0:     w = 0.50  -> dot(x=0.25) = 64 * 0.50 * 0.25 = 8.0
        set_exp(wu, au, 65535, 2, 0.125f);  // up   e=65535: w = 0.25  -> dot(x=0.25) = 64 * 0.25 * 0.25 = 4.0
        std::vector<int> gcnt(size_t(gE), 0), ggrp(size_t(gE), -1);
        gcnt[0] = 1; ggrp[0] = 0;
        gcnt[65535] = 1; ggrp[65535] = 1;
        std::vector<__half> gx(2u * size_t(gK), __float2half_rn(0.25f));
        DevBuf<int8_t> d_wg{wg.size()}, d_wu{wu.size()};
        DevBuf<__half> d_ag{ag.size()}, d_au{au.size()}, d_gx{gx.size()};
        DevBuf<__half> d_gact{2u * size_t(gRows)}, d_ggu{2u * size_t(gRows)};
        DevBuf<int> d_gcnt{gcnt.size()}, d_ggrp{ggrp.size()};
        DevBuf<__nv_bfloat16> d_gy{2u * size_t(gRows)}, d_gyh{2u * size_t(gRows)};
        d_wg.upload(wg); d_ag.upload(ag); d_wu.upload(wu); d_au.upload(au);
        d_gx.upload(gx); d_gcnt.upload(gcnt); d_ggrp.upload(ggrp);
        const Mat mg{d_wg.p, kIdQ8e, gE * gRows, gK, d_ag.p, f_q8e};
        const Mat mu{d_wu.p, kIdQ8e, gE * gRows, gK, d_au.p, f_q8e};
        CHECK(cudaMemset(d_gy.p, 0x5A, 2u * size_t(gRows) * 2u) == cudaSuccess);
        CHECK(cudaMemset(d_gyh.p, 0x5A, 2u * size_t(gRows) * 2u) == cudaSuccess);
        CHECK(cudaMemset(d_gact.p, 0x5A, 2u * size_t(gRows) * 2u) == cudaSuccess);
        CHECK(cudaMemset(d_ggu.p, 0x5A, 2u * size_t(gRows) * 2u) == cudaSuccess);
        expect_throw<std::invalid_argument>([&] {
            (void) f_q8e->expert_gemm_with_host_counts(mg, d_gx.p, d_gyh.p, gRows, nullptr, gcnt.data(),
                                                       d_ggrp.p, gCap, gE, 1, true, nullptr);
        });
        CHECK(f_q8e->expert_gemm(mg, d_gx.p, d_gy.p, gRows, d_gcnt.p, d_ggrp.p, gCap, gE, 1, true, nullptr));
        CHECK(f_q8e->expert_gemm_with_host_counts(mg, d_gx.p, d_gyh.p, gRows, d_gcnt.p, gcnt.data(),
                                                  d_ggrp.p, gCap, gE, 1, true, nullptr));
        CHECK(f_q8e->expert_gemm_clamped_relu_sqr_h(mg, d_gx.p, d_gact.p, gRows, 0.0f, d_gcnt.p, gcnt.data(),
                                                    d_ggrp.p, gCap, gE, 1, true, nullptr));
        CHECK(f_q8e->expert_gemm_gateup(mg, mu, d_gx.p, d_ggu.p, gRows, d_gcnt.p, d_ggrp.p, gCap, gE, 1, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gy = d_gy.download(2u * size_t(gRows));
        const auto gact = d_gact.download(2u * size_t(gRows));
        const auto ggu = d_ggu.download(2u * size_t(gRows));
        check_bits_eq(gy, d_gyh.download(2u * size_t(gRows)));
        const uint16_t sw0 = hbits(__float2half_rn(host_swiglu_bf16_f32(4.0f, 8.0f)));
        const uint16_t sw1 = hbits(__float2half_rn(host_swiglu_bf16_f32(12.0f, 4.0f)));
        for (int r = 0; r < gRows; ++r) {
            CHECK(__bfloat162float(gy[size_t(r)]) == 4.0f);
            CHECK(__bfloat162float(gy[size_t(gRows + r)]) == 12.0f);
            CHECK(hbits(gact[size_t(r)]) == hbits(__float2half_rn(16.0f)));
            CHECK(hbits(gact[size_t(gRows + r)]) == hbits(__float2half_rn(144.0f)));
            CHECK(hbits(ggu[size_t(r)]) == sw0);
            CHECK(hbits(ggu[size_t(gRows + r)]) == sw1);
        }
    }

    // 3. Q8PackedTileBatch boundary maxima: max expert id e=16383 (kMaxExperts-1), max capacity offset
    //    j=262143 (kMaxCapacity-1 -> j0=262080, tc=64), and capacity=262145 fallback + host-only refusal.
    {
        // (a) e = 16383 (14-bit max packed expert id).
        const int maxE = 16384, rows = 4, k = 32;
        std::vector<int8_t> w(size_t(maxE) * size_t(rows) * size_t(k), 0);
        std::vector<__half> a(size_t(maxE) * size_t(rows), __float2half_rn(0.0f));
        for (int r = 0; r < rows; ++r) {
            const size_t idx = size_t(maxE - 1) * size_t(rows) + size_t(r);
            std::memset(w.data() + idx * size_t(k), 3, size_t(k));
            a[idx] = __float2half_rn(0.25f);  // w = 0.75 -> dot(x=0.25) = 32 * 0.75 * 0.25 = 6.0
        }
        std::vector<int> cnt(size_t(maxE), 0), grp(size_t(maxE), -1);
        cnt[maxE - 1] = 1;
        grp[maxE - 1] = 0;
        std::vector<__half> xh(size_t(k), __float2half_rn(0.25f));
        DevBuf<int8_t> d_w{w.size()};
        DevBuf<__half> d_a{a.size()}, d_x{xh.size()};
        DevBuf<int> d_grp{grp.size()};
        DevBuf<__nv_bfloat16> d_y{size_t(rows)};
        d_w.upload(w); d_a.upload(a); d_x.upload(xh); d_grp.upload(grp);
        const Mat m{d_w.p, kIdQ8e, maxE * rows, k, d_a.p, f_q8e};
        CHECK(f_q8e->expert_gemm_with_host_counts(m, d_x.p, d_y.p, rows, nullptr, cnt.data(),
                                                  d_grp.p, 1, maxE, 1, true, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        for (__nv_bfloat16 b : d_y.download(size_t(rows))) CHECK(__bfloat162float(b) == 6.0f);

        // (b) capacity = 262144 (exact max packed j0=262080, slot 262143) and capacity = 262145 (fallback / refusal).
        const int cap_max = 262144, cap_over = 262145;
        std::vector<int8_t> wc(size_t(rows) * size_t(k), 2);
        std::vector<__half> ac(size_t(rows), __float2half_rn(0.5f));  // w = 1.0
        std::vector<__half> xc(2u * size_t(k));
        for (int c = 0; c < k; ++c) {
            xc[size_t(c)] = __float2half_rn(0.25f);       // a=0 -> 32 * 1.0 * 0.25 = 8.0
            xc[size_t(k + c)] = __float2half_rn(0.5f);    // a=1 -> 32 * 1.0 * 0.5  = 16.0
        }
        std::vector<int> cgrp(size_t(cap_over), -1);
        cgrp[cap_max - 1] = 0;
        cgrp[cap_over - 1] = 1;
        const std::vector<int> ccnt_max = {cap_max}, ccnt_over = {cap_over};
        DevBuf<int8_t> d_wc{wc.size()};
        DevBuf<__half> d_ac{ac.size()}, d_xc{xc.size()};
        DevBuf<int> d_cgrp{cgrp.size()}, d_ccnt_over{ccnt_over.size()};
        DevBuf<__nv_bfloat16> d_yc{2u * size_t(rows)};
        d_wc.upload(wc); d_ac.upload(ac); d_xc.upload(xc); d_cgrp.upload(cgrp); d_ccnt_over.upload(ccnt_over);
        const Mat mc{d_wc.p, kIdQ8e, rows, k, d_ac.p, f_q8e};

        CHECK(cudaMemset(d_yc.p, 0x5A, 2u * size_t(rows) * 2u) == cudaSuccess);
        CHECK(f_q8e->expert_gemm_with_host_counts(mc, d_xc.p, d_yc.p, rows, nullptr, ccnt_max.data(),
                                                  d_cgrp.p, cap_max, 1, 1, true, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto yc1 = d_yc.download(2u * size_t(rows));
        for (int r = 0; r < rows; ++r) {
            CHECK(__bfloat162float(yc1[size_t(r)]) == 8.0f);
            CHECK(__bfloat16_as_ushort(yc1[size_t(rows + r)]) == 0x5A5Au);
        }

        expect_throw<std::invalid_argument>([&] {
            (void) f_q8e->expert_gemm_with_host_counts(mc, d_xc.p, d_yc.p, rows, nullptr, ccnt_over.data(),
                                                       d_cgrp.p, cap_over, 1, 1, true, nullptr);
        });
        CHECK(cudaMemset(d_yc.p, 0x5A, 2u * size_t(rows) * 2u) == cudaSuccess);
        CHECK(f_q8e->expert_gemm_with_host_counts(mc, d_xc.p, d_yc.p, rows, d_ccnt_over.p, ccnt_over.data(),
                                                  d_cgrp.p, cap_over, 1, 1, true, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto yc2 = d_yc.download(2u * size_t(rows));
        for (int r = 0; r < rows; ++r) {
            CHECK(__bfloat162float(yc2[size_t(r)]) == 8.0f);
            CHECK(__bfloat162float(yc2[size_t(rows + r)]) == 16.0f);
        }
    }
}

void test_q8_expert_kernels() {
    Rng rng{0x9505u};
    const WeightFormat * f_q8e = weight_format(kIdQ8e);
    CHECK(f_q8e != nullptr);
    test_q8_expert_matvec(rng, f_q8e);
    test_q8_expert_gemm(rng, f_q8e);
    test_q8_expert_epilogue_exact(f_q8e);
    test_q8_expert_gemm_multiflush_and_grid_stride(f_q8e);
    std::fprintf(stderr,
                 "q8-hip: expert_matvec/2/2_swiglu/dedup/dedup2/dedup2_swiglu + expert_gemm/host_counts/clamped/gateup + graph OK\n");
}

void test_nemochonk_dense_quant_q8_e2e() {
    using namespace nemochonk_test;
    ScopedTempDir tmp("tqllm_test_q8_hip_");

    constexpr int latent = 128, ff_exp = 256, ctx = 64;
    GgufWriter gw = mini_nemochonk(latent, ff_exp, ctx, [](GgufWriter & g, nemochonk_test::Rng & rng, const std::string & pl) {
        add_mxfp4_experts(g, rng, pl, latent, ff_exp);
    });
    const auto gguf_path = tmp.dir / "mini_q8_dq.gguf";
    gw.write(gguf_path.string());

    const GgufFile g = gguf_open(gguf_path.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);

    const std::vector<int32_t> ids = {3, 17, 5, 42, 9, 31, 12, 4, 22, 8, 19, 11, 7, 25, 51, 39, 14, 28, 6, 33};
    const std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    NemoChonkCpuRef cpu_ref(g, cfg);
    const auto ref_logits = cpu_ref.forward_sequence(ids);
    const int V = cfg.vocab;

    // 1. Compare --dense-quant off vs q8_0 vs auto (on non-gfx12 auto == q8_0 bit-for-bit; on gfx12 auto == fp8).
    EngineOptions opts_off;
    opts_off.fit = false;
    opts_off.fit_target_mb = 64;
    opts_off.dense_quant = "off";
    Model m_off(gguf_path.string(), "", uint32_t(ctx), 1, opts_off);

    EngineOptions opts_q8 = opts_off;
    opts_q8.dense_quant = "q8_0";
    Model m_q8(gguf_path.string(), "", uint32_t(ctx), 1, opts_q8);

    EngineOptions opts_auto = opts_off;
    opts_auto.dense_quant = "auto";
    Model m_auto(gguf_path.string(), "", uint32_t(ctx), 1, opts_auto);

    std::vector<float> lg_off, lg_q8, lg_auto;
    m_off.spec_begin(u_ids, 1u, 0);
    CHECK(m_off.first_logits(lg_off));
    (void) m_off.spec_finish();

    m_q8.spec_begin(u_ids, 1u, 0);
    CHECK(m_q8.first_logits(lg_q8));
    const auto spec_q8 = m_q8.spec_finish();

    m_auto.spec_begin(u_ids, 1u, 0);
    CHECK(m_auto.first_logits(lg_auto));
    const auto spec_auto = m_auto.spec_finish();

    CHECK(spec_q8.size() == 1u && spec_auto.size() == 1u);
    CHECK(lg_q8.size() == size_t(V) && lg_auto.size() == size_t(V) && lg_off.size() == size_t(V));
    CHECK(std::memcmp(lg_q8.data(), lg_off.data(), lg_q8.size() * sizeof(float)) != 0);
    CHECK(std::memcmp(lg_auto.data(), lg_off.data(), lg_auto.size() * sizeof(float)) != 0);
    if (!tqllm_cuda::Fp8Gemm::mxfp8_supported()) {
        CHECK(spec_q8 == spec_auto);
        CHECK(std::memcmp(lg_q8.data(), lg_auto.data(), lg_q8.size() * sizeof(float)) == 0);
    }

    std::vector<float> ref_last(ref_logits.end() - ptrdiff_t(V), ref_logits.end());
    const double cos_pf = cosine(ref_last, lg_q8);
    CHECK(cos_pf > 0.999);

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

    // 2-3. Direct engine with NemoChonkDenseQuant::Q8_0: 20-step decode + HIP graph capture/replay + 4-tok verify/commit.
    auto eng = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                     size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                     NemoChonkDenseQuant::Q8_0);
    double cos_dec = 0.0, pf_vs_dec = 0.0;
    const auto gs = verify_decode_and_verify(*eng, ref_logits, lg_q8, spec_q8[0], 0.999,
                                             nullptr, nullptr, &cos_dec, &pf_vs_dec);

    // 4. Stored GGML_Q8_0 dense tensors in a NemoChonk GGUF (loaded with --dense-quant off) match CPU ref.
    {
        GgufFile g_q8_stored = g;
        nemochonk_cuda_test::Rng qrng{0x9404u};
        for (const char * nm : {"output.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.2.attn_q.weight"}) {
            auto & t = g_q8_stored.tensors.at(nm);
            const int c_dim = int(t.ne[0]), r_dim = int(t.ne[1]);
            std::vector<float> unused_ref;
            auto raw = std::make_shared<std::vector<char>>(make_q8_0_raw(qrng, r_dim, c_dim, unused_ref));
            t.type = GGML_Q8_0;
            t.bytes = raw->size();
            t.make = [raw] { return *raw; };
        }
        NemoChonkCpuRef ref_st(g_q8_stored, cfg);
        const auto ref_st_logits = ref_st.forward_sequence(ids);
        auto eng_st = make_nemochonk_engine(g_q8_stored, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                            size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                            NemoChonkDenseQuant::Off);
        std::vector<float> st_last(static_cast<size_t>(V));
        for (size_t t = 0; t < u_ids.size(); ++t) (void) eng_st->step(u_ids[t], uint32_t(t), t + 1 == u_ids.size(), nullptr);
        CHECK(cudaMemcpy(st_last.data(), eng_st->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> ref_st_last(ref_st_logits.end() - ptrdiff_t(V), ref_st_logits.end());
        CHECK(cosine(ref_st_last, st_last) > 0.9999);
    }

    // 5. End-to-end NemoChonk with GGML_Q8_0 routed experts:
    //    (a) all-VRAM BF16 dense + GGML_Q8_0 routed experts: prefill (expert_gemm_clamped_relu_sqr_h +
    //        expert_gemm_with_host_counts) + 20-step decode with HIP graph capture/replay + 4-tok verify/commit.
    //    (b) all-VRAM --dense-quant q8_0 + GGML_Q8_0 routed experts vs NemoChonkCpuRef.
    //    (c) low-VRAM partial-bank MixedExpertCache (3/6 VRAM slots: forced evictions + Q8E::load_into() +
    //        row-split repack_half).
    {
        nemochonk_cuda_test::Rng erng{0x9606u};
        GgufWriter gw_exp = mini_nemochonk(latent, ff_exp, ctx, [&](GgufWriter & gw_e, nemochonk_test::Rng &, const std::string & pl) {
            auto make_exp_q8 = [&](int rows, int cols) {
                std::vector<float> unused;
                return make_q8_0_raw(erng, MiniDims::n_exp * rows, cols, unused, /*edge_blocks=*/false);
            };
            gw_e.add_tensor(pl + "ffn_up_exps.weight", GGML_Q8_0, {latent, ff_exp, MiniDims::n_exp}, make_exp_q8(ff_exp, latent));
            gw_e.add_tensor(pl + "ffn_down_exps.weight", GGML_Q8_0, {ff_exp, latent, MiniDims::n_exp}, make_exp_q8(latent, ff_exp));
        });
        const auto exp_path = tmp.dir / "mini_q8_routed_exps.gguf";
        gw_exp.write(exp_path.string());

        const GgufFile g_exp = gguf_open(exp_path.string());
        const NemoChonkConfig cfg_exp = nemochonk_parse_config(g_exp);
        nemochonk_validate_schema(g_exp, cfg_exp);

        NemoChonkCpuRef cpu_exp(g_exp, cfg_exp);
        const auto ref_exp = cpu_exp.forward_sequence(ids);
        std::vector<float> ref_exp_last(ref_exp.end() - ptrdiff_t(V), ref_exp.end());

        // (a) All-VRAM BF16 dense + GGML_Q8_0 routed experts.
        auto eng_exp = make_nemochonk_engine(g_exp, cfg_exp, uint32_t(ctx), {0, uint32_t(cfg_exp.n_layer)}, {},
                                             size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                             NemoChonkDenseQuant::Off);
        std::vector<float> exp_pf, exp_dec_last;
        std::vector<uint32_t> exp_greedy;
        eng_exp->spec_begin(u_ids, 1u, 0);
        CHECK(eng_exp->first_logits(exp_pf));
        const auto exp_pf_tok = eng_exp->spec_finish(nullptr);
        CHECK(exp_pf_tok.size() == 1u && cosine(ref_exp_last, exp_pf) > 0.9999);
        (void) verify_decode_and_verify(*eng_exp, ref_exp, exp_pf, exp_pf_tok[0], 0.9999,
                                        &exp_dec_last, &exp_greedy, nullptr, nullptr);

        // (b) Combined --dense-quant q8_0 + GGML_Q8_0 routed experts.
        {
            Model m_both(exp_path.string(), "", uint32_t(ctx), 1, opts_q8);
            std::vector<float> both_pf;
            m_both.spec_begin(u_ids, 1u, 0);
            CHECK(m_both.first_logits(both_pf));
            (void) m_both.spec_finish();
            CHECK(cosine(ref_exp_last, both_pf) > 0.999);
        }

        // (c) Partial-VRAM MixedExpertCache (3/6 slots in VRAM -> evictions + Q8E::load_into() + row-split repack_half).
        {
            // One Q8E expert slot = up (256*(128+8)=34816 B) + down (128*(256+16)=34816 B) = 69632 B.
            // Budget 224 KiB forces 3/6 slots in VRAM while the remaining 3 experts stream via load_into() / row-split.
            const size_t tight_budget = 224u << 10;
            auto eng_tier = make_nemochonk_engine(g_exp, cfg_exp, uint32_t(ctx), {0, uint32_t(cfg_exp.n_layer)}, {},
                                                  tight_budget, size_t(64) << 20, nullptr, 0, false, true, -1,
                                                  NemoChonkDenseQuant::Off);
            CHECK(nemochonk_bank_capacity(*eng_tier, MiniDims::moe_block) == 3);
            std::vector<float> tier_pf;
            eng_tier->spec_begin(u_ids, 1u, 0);
            CHECK(eng_tier->first_logits(tier_pf));
            const auto tier_pf_tok = eng_tier->spec_finish(nullptr);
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
                 "q8-hip: NemoChonk --dense-quant q8_0 != off (auto=%s) + stored Q8_0 + routed Q8_0 (VRAM + partial-bank) OK "
                 "(cos_pf=%.6f cos_dec=%.6f pf_vs_dec=%.5f graph=%llu/%llu)\n",
                 tqllm_cuda::Fp8Gemm::mxfp8_supported() ? "fp8" : "q8_0",
                 cos_pf, cos_dec, pf_vs_dec,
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
    test_dequant_and_loaders();
    test_matvec_invariance_and_graph();
    test_q8_expert_kernels();
    test_nemochonk_dense_quant_q8_e2e();
    std::puts("PASS: q8-hip");
    return 0;
}
