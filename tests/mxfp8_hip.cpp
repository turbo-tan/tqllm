// AMD ROCm/HIP unit, RDNA4 FP8 WMMA, graph-capture, and end-to-end NemoChonk parity tests for MXFP8 (GGML_MXFP8).
#include "device_caps.hpp"
#include "engine.hpp"
#include "fp8_gemm.cuh"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include "hip_caps_rules.hpp"
#include "hip_dense_test_util.hpp"
#include "hip_test_device.hpp"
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
#include <limits>
#include <memory>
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

namespace {

constexpr float kMxfp8Max = 448.0f;
constexpr float kMaxMxfp8Finite = 240.0f * 256.0f;

float host_e4m3_to_f32(uint8_t b) {
    const uint32_t s = uint32_t(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    if (e == 15u && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0u) {
        const float v = float(m) * (1.0f / 512.0f);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4u);
        u |= s;
        float out = 0.0f;
        std::memcpy(&out, &u, 4u);
        return out;
    }
    const uint32_t u = s | ((e + 120u) << 23) | (m << 20);
    float out = 0.0f;
    std::memcpy(&out, &u, 4u);
    return out;
}

uint8_t host_f32_to_e4m3_sat(float x) {
    if (std::isnan(x)) return 0u;
    uint32_t xb = 0;
    std::memcpy(&xb, &x, 4u);
    const uint8_t sign = uint8_t((xb >> 24) & 0x80u);
    const float ax = std::fabs(x);
    if (ax >= kMxfp8Max) return uint8_t(sign | 0x7Eu);
    if (ax < 0.015625f) {
        const int q = int(std::nearbyint(ax * 512.0f));
        return uint8_t(sign | uint8_t(q));
    }
    const uint32_t ab = xb & 0x7FFFFFFFu;
    const uint32_t f_exp = (ab >> 23) & 0xFFu;
    const uint32_t f_man = ab & 0x7FFFFFu;
    const uint32_t round_bias = 0x7FFFFu + ((f_man >> 20) & 1u);
    const uint32_t rounded = ((f_exp - 120u) << 3) + ((f_man + round_bias) >> 20);
    const uint32_t clamped = std::min<uint32_t>(rounded, 0x7Eu);
    return uint8_t(sign | uint8_t(clamped));
}

float host_e8m0_to_f32(uint8_t s) {
    return std::ldexp(1.0f, int(s) - 127);
}

void host_ue8m0_from_amax(float amax, uint8_t & sc_u8, float & inv) {
    sc_u8 = 127u;
    inv = 1.0f;
    if (amax > 0.0f) {
        const float need = amax * (1.0f / kMxfp8Max);
        uint32_t bits = 0;
        std::memcpy(&bits, &need, 4u);
        int exp_unbiased = int((bits >> 23) & 0xFFu) - 127;
        if (bits & 0x7FFFFFu) ++exp_unbiased;
        int e_biased = std::clamp(exp_unbiased + 127, 1, 253);
        sc_u8 = uint8_t(e_biased);
        inv = std::ldexp(1.0f, 127 - e_biased);
    }
}

// Single independent host OCP MXFP8 block-32 encoder used across requant, WMMA, and E2E CPU-ref tests.
void host_quant_mxfp8_block32(const float * in32, uint8_t * out_q, uint8_t & out_sc,
                              float * out_dq = nullptr, float clamp_max = 0.0f) {
    float vals[32];
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = in32[j];
        if (clamp_max > 0.0f) {
            v = std::isnan(v) ? 0.0f : std::clamp(v, -clamp_max, clamp_max);
        }
        vals[j] = v;
        amax = std::max(amax, std::fabs(v));
    }
    float inv = 1.0f;
    host_ue8m0_from_amax(amax, out_sc, inv);
    const float d = host_e8m0_to_f32(out_sc);
    for (int j = 0; j < 32; ++j) {
        const uint8_t q = (amax > 0.0f) ? host_f32_to_e4m3_sat(vals[j] * inv) : 0u;
        if (out_q) out_q[j] = q;
        if (out_dq) out_dq[j] = host_e4m3_to_f32(q) * d;
    }
}

std::vector<char> make_mxfp8_raw(Rng & rng, int rows, int cols, std::vector<float> & ref_w, bool edge_blocks = false) {
    const int nb = cols / 32;
    const size_t rb = size_t(cols) + size_t(nb);
    std::vector<char> raw(size_t(rows) * rb, 0);
    ref_w.resize(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        auto * dst = reinterpret_cast<uint8_t *>(raw.data() + size_t(r) * rb);
        for (int b = 0; b < nb; ++b) {
            const bool is_zero = edge_blocks && r == 0 && b == 0;
            const bool is_tiny = edge_blocks && r == 0 && b == 2;
            const uint8_t sc = is_zero ? 127u : (is_tiny ? 114u : uint8_t(120u + (rng.next() % 10u)));
            dst[size_t(cols) + size_t(b)] = sc;
            const float d = host_e8m0_to_f32(sc);
            for (int j = 0; j < 32; ++j) {
                uint8_t q = 0u;
                if (!is_zero) {
                    const uint32_t raw_q = rng.next() & 0xFFu;
                    q = ((raw_q & 0x7Fu) == 0x7Fu) ? uint8_t(raw_q & 0xFEu) : uint8_t(raw_q);
                    if (edge_blocks && r == 0 && b == 1) q = uint8_t((j < 16) ? j : (0x80u | j));  // subnormals + normals
                }
                dst[size_t(b) * 32u + size_t(j)] = q;
                ref_w[size_t(r) * size_t(cols) + size_t(b) * 32u + size_t(j)] = host_e4m3_to_f32(q) * d;
            }
        }
    }
    return raw;
}

void test_registry_and_caps() {
    const WeightFormat * f_mx = weight_format(GGML_MXFP8);
    CHECK(f_mx != nullptr);
    CHECK(std::string(f_mx->name()) == "MXFP8");
    CHECK(f_mx->basis() == Basis::Plain);
    CHECK(!f_mx->has_gemm());
    CHECK(!f_mx->has_expert_matvec());
    CHECK(!f_mx->has_expert_gemm());
    CHECK(f_mx->has_matvec_ld());
    CHECK(f_mx->dequant_rows_h_align() == 1);
    CHECK(f_mx->row_bytes(96) == 99u && f_mx->row_bytes(48) == 0u && f_mx->row_bytes(-32) == 0u);

    // Routed MXFP8 experts must fail closed via check_expert_support().
    expect_throw<std::runtime_error>([&] { f_mx->check_expert_support(); });

    CHECK(nemochonk_can_fp8_requant());
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::Fp8);
    CHECK(!tqllm_cuda::Fp8Gemm::supported());
    CHECK(!tqllm_cuda::Fp8Gemm::default_on());

    // Fail-closed CUDA-only FP8 free functions and methods.
    expect_throw<std::runtime_error>([] { tqllm_cuda::fp8_quant_rows(nullptr, 1, 32, 32, nullptr, nullptr, nullptr); });
    expect_throw<std::runtime_error>([] { tqllm_cuda::fp8_scale_out(nullptr, 1, 1, 1, nullptr, nullptr, 1.0f, nullptr); });
    expect_throw<std::runtime_error>([] {
        tqllm_cuda::fp8_h_to_bf16_scaled(nullptr, nullptr, 1, 1, nullptr, nullptr, 1.0f, nullptr);
    });
    {
        tqllm_cuda::Fp8Gemm uninit;
        CHECK(uninit.evict_res_to(0u) == 0u && !uninit.needs_shrink(0u, 32u, 1, 1, 0u));
        expect_throw<std::logic_error>([&] { uninit.quant_x(nullptr, 32, 1, 32, nullptr); });
        expect_throw<std::logic_error>([&] { uninit.gemm_mxfp8_packed_f32(nullptr, 16, 32, 1, nullptr, 16, nullptr); });
        expect_throw<std::runtime_error>([&] { uninit.run(nullptr, 16, 32, nullptr, 32, 1, nullptr, 16, nullptr); });
        expect_throw<std::runtime_error>([&] { uninit.gemm(nullptr, nullptr, 16, 32, 1, nullptr, 16, nullptr, nullptr); });
        expect_throw<std::runtime_error>([&] { uninit.gemm_bf16(nullptr, nullptr, 16, 32, 1, nullptr, 16, nullptr); });
        expect_throw<std::runtime_error>([&] { uninit.gemm_f32(nullptr, nullptr, 16, 32, 1, nullptr, 16, nullptr); });
        expect_throw<std::runtime_error>([&] { (void) uninit.shrink_to(0u, 32u, 1, 1, 0u, 0u); });
    }

    int dev = 0;
    CHECK(hipGetDevice(&dev) == hipSuccess);
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, dev) == hipSuccess);
    const bool expect_wmma = hip_mxfp8_wmma_supported(prop.gcnArchName, prop.warpSize);
    CHECK(tqllm_cuda::Fp8Gemm::mxfp8_supported() == expect_wmma);
    CHECK(tqllm_cuda::Fp8Gemm::mxfp8_supported() == expect_wmma);  // cached second call
    std::fprintf(stderr, "mxfp8-hip: registry + caps OK (arch=%s mxfp8_wmma=%d)\n",
                 prop.gcnArchName, int(expect_wmma));
}

void test_dense_requant_from_fp() {
    Rng rng{0x8101u};
    const int rows = 131, cols = 288;  // cols % 32 == 0 and cols % 64 != 0 (tests 32-col alignment)
    auto vals = rng.vec(size_t(rows) * size_t(cols), 1.5f);
    for (int j = 0; j < 32; ++j) vals[size_t(j)] = 0.0f;  // Row 0 blk 0: exact zero block
    for (int j = 0; j < 32; ++j) vals[32u + size_t(j)] = 0.0f;
    vals[32u + 0] = 448.0f;           vals[32u + 1] = -448.0f;
    vals[32u + 2] = 1.0f / 1024.0f;   vals[32u + 3] = 3.0f / 1024.0f;   // subnormal RNE ties
    vals[32u + 4] = 15.0f / 1024.0f;  vals[32u + 5] = 1.9375f;          // boundary carry -> 2^-6 and 2.0
    vals[32u + 6] = 432.0f;           vals[32u + 7] = -432.0f;          // top tie -> +/-448
    for (int j = 0; j < 32; ++j) vals[64u + size_t(j)] = (j == 0 ? 1e-4f : (j % 2 ? -5e-5f : 2.5e-5f));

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
        const Mat m = load_dense_requant(raw_fp.data(), src_bf16 ? GGML_BF16 : GGML_F16, rows, cols, /*dst_fmt=*/1,
                                         [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        CHECK(m.type == GGML_MXFP8 && m.fmt == weight_format(GGML_MXFP8) && m.aux == nullptr);
        const size_t rb = size_t(cols) + size_t(cols / 32);
        std::vector<uint8_t> got(size_t(rows) * rb);
        CHECK(cudaMemcpy(got.data(), m.p, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < rows; ++r) {
            const uint8_t * gr = got.data() + size_t(r) * rb;
            for (int b = 0; b < cols / 32; ++b) {
                uint8_t exp_q[32];
                uint8_t exp_sc = 127u;
                host_quant_mxfp8_block32(src_exact.data() + size_t(r) * size_t(cols) + size_t(b) * 32u,
                                         exp_q, exp_sc, nullptr, kMaxMxfp8Finite);
                CHECK(gr[size_t(cols) + size_t(b)] == exp_sc);
                for (int j = 0; j < 32; ++j) {
                    const uint8_t gq = gr[size_t(b) * 32u + size_t(j)];
                    CHECK(gq == exp_q[j] || ((gq & 0x7Fu) == 0u && (exp_q[j] & 0x7Fu) == 0u));
                }
            }
        }
    }

    // Exceptional values: +/-Inf, NaN, and huge finite BF16/F16 must dequantize to finite FP16.
    for (bool src_bf16 : {true, false}) {
        const int erows = 4, ecols = 32;
        std::vector<float> ev(size_t(erows) * size_t(ecols), 0.0f);
        ev[0] = src_bf16 ? 1e30f : 65504.0f;
        ev[1] = -ev[0];
        ev[1u * size_t(ecols)] = std::numeric_limits<float>::infinity();
        ev[2u * size_t(ecols)] = -std::numeric_limits<float>::infinity();
        ev[3u * size_t(ecols)] = std::numeric_limits<float>::quiet_NaN();
        ev[3u * size_t(ecols) + 1u] = 1.5f;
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
        const Mat me = load_dense_requant(raw_e.data(), src_bf16 ? GGML_BF16 : GGML_F16, erows, ecols, 1,
                                          [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        DevBuf<__half> d_dq{size_t(erows) * size_t(ecols)};
        me.fmt->dequant_h(me, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto dq = d_dq.download(size_t(erows) * size_t(ecols));
        for (__half h : dq) CHECK(std::isfinite(__half2float(h)));
        CHECK(std::fabs(__half2float(dq[0]) - kMaxMxfp8Finite) < 1e-2f);
        CHECK(std::fabs(__half2float(dq[1]) + kMaxMxfp8Finite) < 1e-2f);
        CHECK(__half2float(dq[3u * size_t(ecols)]) == 0.0f);
        CHECK(std::fabs(__half2float(dq[3u * size_t(ecols) + 1u]) - 1.5f) < 1e-2f);
    }

    // Chunked launch path for rows > 65535.
    {
        const int big_rows = 65540, c_dim = 32;
        std::vector<__nv_bfloat16> h_src(size_t(big_rows) * size_t(c_dim), __float2bfloat16_rn(0.0f));
        for (int r : {0, 65534, 65535, 65539}) {
            h_src[size_t(r) * size_t(c_dim) + 0u] = __float2bfloat16_rn(2.0f);
            h_src[size_t(r) * size_t(c_dim) + 1u] = __float2bfloat16_rn(-1.0f);
        }
        DevBuf<__nv_bfloat16> d_src{h_src.size()};
        d_src.upload(h_src);
        const size_t rb = size_t(c_dim) + 1u;
        DevBuf<uint8_t> d_w{size_t(big_rows) * rb};
        tqllm_cuda::dense_requant_from_fp(true, 1, d_src.p, d_w.p, nullptr, big_rows, c_dim, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = d_w.download(size_t(big_rows) * rb);
        for (int r : {0, 65534, 65535, 65539}) {
            const uint8_t * gr = got.data() + size_t(r) * rb;
            const float d = host_e8m0_to_f32(gr[c_dim]);
            CHECK(std::fabs(host_e4m3_to_f32(gr[0]) * d - 2.0f) < 1e-5f);
            CHECK(std::fabs(host_e4m3_to_f32(gr[1]) * d + 1.0f) < 1e-5f);
        }
    }
    std::fprintf(stderr, "mxfp8-hip: dense_requant_from_fp (BF16/F16, exact OCP E4M3fn, Inf/NaN, rows>65535) OK\n");
}

void test_dequant_matvec_and_graph() {
    Rng rng{0x8201u};
    const WeightFormat * f_mx = weight_format(GGML_MXFP8);
    CHECK(f_mx != nullptr);

    // 1. Dequant, dequant_rows_h (aligned & unaligned out+1), row_range, and refusal checks.
    for (int cols : {96, 512}) {
        const int rows = 73;
        std::vector<float> ref_w;
        const auto raw = make_mxfp8_raw(rng, rows, cols, ref_w, /*edge_blocks=*/true);
        OwnedPool pool;
        const Mat m = f_mx->load(raw, rows, cols, pool.uploader(), nullptr);
        DevBuf<__half> d_dq{size_t(rows) * size_t(cols)};
        f_mx->dequant_h(m, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto dq = d_dq.download(size_t(rows) * size_t(cols));
        for (size_t i = 0; i < ref_w.size(); ++i) {
            const uint16_t got_b = hbits(dq[i]);
            const uint16_t ref_b = hbits(__float2half_rn(ref_w[i]));
            const bool both_zero = ((got_b & 0x7FFFu) == 0u) && ((ref_b & 0x7FFFu) == 0u);
            CHECK(got_b == ref_b || both_zero);
        }

        const int r0 = 13, nr = 29;
        DevBuf<__half> d_sub{size_t(nr) * size_t(cols) + 2u};
        CHECK(f_mx->dequant_rows_h(m, d_sub.p + 1, r0, nr, nullptr));  // unaligned out + 1
        CHECK(f_mx->dequant_rows_h(m, d_sub.p, r0, 0, nullptr));       // zero-row no-op
        CHECK(!f_mx->dequant_rows_h(m, d_sub.p, -1, 1, nullptr));
        CHECK(!f_mx->dequant_rows_h(m, d_sub.p, rows, 1, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto sub = d_sub.download(size_t(nr) * size_t(cols) + 2u);
        CHECK(std::memcmp(sub.data() + 1, dq.data() + size_t(r0) * size_t(cols),
                          size_t(nr) * size_t(cols) * sizeof(__half)) == 0);

        const Mat mr = f_mx->row_range(m, r0, nr);
        CHECK(mr.rows == nr && mr.cols == cols);
        DevBuf<__half> d_rr{size_t(nr) * size_t(cols)};
        f_mx->dequant_h(mr, d_rr.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto rr = d_rr.download(size_t(nr) * size_t(cols));
        CHECK(std::memcmp(rr.data(), dq.data() + size_t(r0) * size_t(cols), rr.size() * sizeof(__half)) == 0);

        if (cols == 96) {
            expect_throw<std::invalid_argument>([&] { (void) f_mx->load(raw, rows, 48, pool.uploader(), nullptr); });
            expect_throw<std::invalid_argument>([&] { (void) f_mx->load(std::vector<char>(10, 0), rows, cols, pool.uploader(), nullptr); });
            DevBuf<__half> d_x{size_t(cols)};
            DevBuf<__nv_bfloat16> d_y{size_t(rows)};
            expect_throw<std::invalid_argument>([&] { f_mx->matvec(m, d_x.p, d_y.p, 0, nullptr); });
            expect_throw<std::invalid_argument>([&] { (void) f_mx->matvec_ld(m, d_x.p, d_y.p, 1, rows - 1, nullptr); });
            Mat bad_k = m;
            bad_k.cols = 48;
            expect_throw<std::invalid_argument>([&] { f_mx->matvec(bad_k, d_x.p, d_y.p, 1, nullptr); });
        }
    }

    // 2. Matvec / matvec_ld / splitk4 / multi-tile n=35 / RDNA4 cliff / unaligned x / HIP graph capture.
    struct Shape { int rows, cols, n; bool check_ld, check_unaligned; };
    const Shape shapes[] = {
        {37,   96,   35, true,  true},   // non-512-multiple k + multi-tile blockIdx.y > 0 + unaligned x
        {509,  512,  5,  true,  false},  // non-4-multiple rows (gx=128) + odd batch width
        {512,  2048, 35, true,  true},   // splitk4 + RDNA4 cliff (gx=512 -> 520) + multi-tile + unaligned fallback
        {2033, 512,  4,  true,  false},  // RDNA4 cliff (gx=509 -> 517)
        {2048, 2048, 8,  true,  false},  // splitk4 cliff (gx=2048 -> 2056)
        {256,  2048, 16, false, false},  // splitk4 + HIP graph capture
        {2100, 2048, 19, true,  false},  // non-splitk4 wide-K + 16+3 tail
    };

    double worst_err = 0.0;
    for (const auto & sh : shapes) {
        std::vector<float> ref_w;
        const auto raw = make_mxfp8_raw(rng, sh.rows, sh.cols, ref_w, sh.rows < 100);
        OwnedPool pool;
        const Mat m = f_mx->load(raw, sh.rows, sh.cols, pool.uploader(), nullptr);

        const auto xf = rng.vec(size_t(sh.n) * size_t(sh.cols), 1.0f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        const auto ref = ref_matvec(ref_w, xh, sh.rows, sh.cols, sh.n);

        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        DevBuf<float> d_yf{ref.size()};
        DevBuf<__nv_bfloat16> d_yb{ref.size()};
        f_mx->matvec_f32(m, d_x.p, d_yf.p, sh.n, nullptr);
        f_mx->matvec(m, d_x.p, d_yb.p, sh.n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto yf = d_yf.download(ref.size());
        const auto yb = d_yb.download(ref.size());
        const double err = max_diff(yf, ref);
        worst_err = std::max(worst_err, err);
        CHECK(err < 5e-3);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(__bfloat16_as_ushort(yb[i]) == __bfloat16_as_ushort(__float2bfloat16_rn(yf[i])));
        }

        // Batch-width bit invariance across narrow launches.
        DevBuf<float> d_y1{size_t(sh.rows)};
        for (int c = 0; c < sh.n; c += (sh.n > 16 ? 1 : sh.n)) {
            f_mx->matvec_f32(m, d_x.p + size_t(c) * size_t(sh.cols), d_y1.p, 1, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto y1 = d_y1.download(size_t(sh.rows));
            CHECK(std::memcmp(y1.data(), yf.data() + size_t(c) * size_t(sh.rows), size_t(sh.rows) * sizeof(float)) == 0);
        }

        if (sh.check_ld) {
            const int ldy = sh.rows + 17;
            const __nv_bfloat16 sentinel = __float2bfloat16_rn(-19.5f);
            std::vector<__nv_bfloat16> init_ld(size_t(sh.n) * size_t(ldy), sentinel);
            DevBuf<__nv_bfloat16> d_ld{init_ld.size()};
            d_ld.upload(init_ld);
            CHECK(f_mx->matvec_ld(m, d_x.p, d_ld.p, sh.n, ldy, nullptr));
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
            DevBuf<__half> d_xu{xh.size() + 4u};
            CHECK(cudaMemcpy(d_xu.p + 1, xh.data(), xh.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
            DevBuf<float> d_yu{ref.size()};
            f_mx->matvec_f32(m, d_xu.p + 1, d_yu.p, sh.n, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto yu = d_yu.download(ref.size());
            if (sh.cols < 2048) CHECK(std::memcmp(yu.data(), yf.data(), ref.size() * sizeof(float)) == 0);
            else CHECK(max_diff(yu, ref) < 5e-3);
        }

        if (sh.rows == 256 && sh.cols == 2048) {
            DevBuf<__half> d_dq_ref{size_t(sh.rows) * size_t(sh.cols)};
            f_mx->dequant_h(m, d_dq_ref.p, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto dq_ref = d_dq_ref.download(size_t(sh.rows) * size_t(sh.cols));

            ScopedStream st;
            DevBuf<float> d_yg{ref.size()};
            DevBuf<__half> d_dg{size_t(sh.rows) * size_t(sh.cols)};
            cudaGraph_t gr = capture_graph(st.s, [&] {
                f_mx->matvec_f32(m, d_x.p, d_yg.p, sh.n, st.s);
                f_mx->dequant_h(m, d_dg.p, st.s);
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
        const auto raw = make_mxfp8_raw(rng, rows, cols, ref_w);
        OwnedPool pool;
        const Mat m = f_mx->load(raw, rows, cols, pool.uploader(), nullptr);
        const auto xf = rng.vec(size_t(n) * size_t(cols), 0.75f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        const __nv_bfloat16 sentinel = __float2bfloat16_rn(-11.25f);
        std::vector<__nv_bfloat16> init_ld(size_t(n) * size_t(ldy), sentinel);
        DevBuf<__nv_bfloat16> d_ld{init_ld.size()};
        d_ld.upload(init_ld);
        CHECK(f_mx->matvec_ld(m, d_x.p, d_ld.p, n, ldy, nullptr));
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
    std::fprintf(stderr, "mxfp8-hip: dequant/matvec/splitk4/cliff/LM-head/graph OK (worst_err=%.6f)\n", worst_err);
}

void test_fp8_gemm_wmma() {
    if (!tqllm_cuda::Fp8Gemm::mxfp8_supported()) {
        tqllm_cuda::Fp8Gemm g;
        expect_throw<std::runtime_error>([&] { g.init(64u * 64u, 32u * 64u, 64, 32, 0); });
        std::fprintf(stderr, "mxfp8-hip: non-gfx12 Fp8Gemm::init refusal OK\n");
        return;
    }
    Rng rng{0x8301u};
    const WeightFormat * f_mx = weight_format(GGML_MXFP8);
    CHECK(f_mx != nullptr);

    tqllm_cuda::Fp8Gemm gemm;
    gemm.init(/*max_w=*/512u * 512u, /*max_x=*/256u * 512u, /*max_rows=*/512, /*max_tok=*/256, 0);
    CHECK(gemm.mxfp8());
    CHECK(gemm.w8_cap() == 0u && gemm.mx_sw_cap() == 0u);  // HIP reads packed_w directly (zero unpack buffer)
    CHECK(gemm.scratch_bytes() == gemm.x8_cap() + gemm.mx_sx_cap());

    struct GemmShape { int m, n, k, ldy_extra, ldx_extra; bool unaligned_w, unaligned_x, last_row_nan; };
    const GemmShape shapes[] = {
        {1,    1,   32,  3,  1, false, true,  false},  // minimal non-16 M/N, single-K (K==BK), scalar quant_x
        {131,  19,  512, 5,  1, false, true,  true},   // aligned_k512 128x32x64 + non-16 M/N + scalar quant_x + NaN guard
        {131,  67,  512, 7,  0, true,  false, true},   // unaligned packed_w+1 fallback (64x64x32) + non-16 M/N + NaN guard
        {144,  16,  512, 0,  0, false, false, false},  // aligned_k512 small-N (128x32x64 double-buf)
        {272,  64,  512, 13, 8, false, false, false},  // aligned_k512 N=64 boundary + strided ldy & ldx
        {304,  144, 512, 7,  0, false, false, false},  // aligned_k512 large-N (128x128x64) + graph capture
        {144,  80,  96,  5,  4, false, false, false},  // odd-K fallback (64x64x32, k % 512 != 0)
        {1104, 144, 64,  3,  0, false, false, false},  // >8 M-tiles crossing GROUP_M=8 with multiple N tiles
    };

    double worst_rel = 0.0;
    for (const auto & sh : shapes) {
        std::vector<float> ref_w;
        auto raw = make_mxfp8_raw(rng, sh.m, sh.k, ref_w, sh.k == 96);
        // Inject E4M3fn NaN (0x7F) into row M-1 col 0 to verify OOB LDS zero-masking never leaks NaNs to valid rows.
        if (sh.last_row_nan && sh.m > 1) {
            const size_t rb = size_t(sh.k) + size_t(sh.k / 32);
            raw[size_t(sh.m - 1) * rb] = char(0x7Fu);
        }
        OwnedPool pool;
        const Mat mw = f_mx->load(raw, sh.m, sh.k, pool.uploader(), nullptr);
        DevBuf<uint8_t> d_wu{sh.unaligned_w ? (raw.size() + 1u) : 1u};
        const uint8_t * wp = static_cast<const uint8_t *>(mw.p);
        if (sh.unaligned_w) {
            CHECK(cudaMemcpy(d_wu.p + 1, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
            wp = d_wu.p + 1;
        }

        const int ldx = sh.k + sh.ldx_extra;
        const int ldy = sh.m + sh.ldy_extra;
        const auto xf = rng.vec(size_t(sh.n) * size_t(ldx), 1.0f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);

        std::vector<float> x_mxfp8(size_t(sh.n) * size_t(sh.k), 0.0f);
        for (int t = 0; t < sh.n; ++t) {
            for (int b = 0; b < sh.k / 32; ++b) {
                float blk[32];
                for (int j = 0; j < 32; ++j) blk[j] = __half2float(xh[size_t(t) * size_t(ldx) + size_t(b) * 32u + size_t(j)]);
                uint8_t sc = 127u;
                host_quant_mxfp8_block32(blk, nullptr, sc, x_mxfp8.data() + size_t(t) * size_t(sh.k) + size_t(b) * 32u);
            }
        }

        DevBuf<__half> d_x{xh.size() + (sh.unaligned_x ? 1u : 0u)};
        CHECK(cudaMemcpy(d_x.p + (sh.unaligned_x ? 1u : 0u), xh.data(), xh.size() * sizeof(__half),
                         cudaMemcpyHostToDevice) == cudaSuccess);
        const __half * xp = d_x.p + (sh.unaligned_x ? 1u : 0u);
        const float kSentinel = -77.25f;
        std::vector<float> init_y(size_t(sh.n) * size_t(ldy), kSentinel);
        DevBuf<float> d_y{init_y.size()};
        d_y.upload(init_y);

        gemm.quant_x(xp, ldx, sh.n, sh.k, nullptr);
        gemm.gemm_mxfp8_packed_f32(wp, sh.m, sh.k, sh.n, d_y.p, ldy, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = d_y.download(init_y.size());

        const int valid_m = sh.last_row_nan ? (sh.m - 1) : sh.m;
        double max_abs = 0.0, max_ref = 1e-6;
        for (int t = 0; t < sh.n; ++t) {
            for (int r = 0; r < valid_m; ++r) {
                double acc = 0.0;
                for (int k = 0; k < sh.k; ++k) {
                    acc += double(ref_w[size_t(r) * size_t(sh.k) + size_t(k)]) *
                           double(x_mxfp8[size_t(t) * size_t(sh.k) + size_t(k)]);
                }
                const float g = got[size_t(t) * size_t(ldy) + size_t(r)];
                CHECK(std::isfinite(g));
                max_abs = std::max(max_abs, std::fabs(double(g) - acc));
                max_ref = std::max(max_ref, std::fabs(acc));
            }
            for (int r = sh.m; r < ldy; ++r) {
                CHECK(got[size_t(t) * size_t(ldy) + size_t(r)] == kSentinel);
            }
        }
        const double rel = max_abs / max_ref;
        worst_rel = std::max(worst_rel, rel);
        CHECK(rel < 1e-3);

        if (sh.m == 304 && sh.n == 144) {
            ScopedStream st;
            DevBuf<float> d_yg{init_y.size()};
            cudaGraph_t gr = capture_graph(st.s, [&] {
                gemm.quant_x(xp, ldx, sh.n, sh.k, st.s);
                gemm.gemm_mxfp8_packed_f32(wp, sh.m, sh.k, sh.n, d_yg.p, ldy, st.s);
            });
            GraphExec gx(instantiate_graph(gr));
            for (int rep = 0; rep < 2; ++rep) {
                d_yg.upload(init_y);
                CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                const auto yg = d_yg.download(init_y.size());
                CHECK(std::memcmp(yg.data(), got.data(), got.size() * sizeof(float)) == 0);
            }
        }
    }

    // Extreme stored UE8M0 scale (sc_w=254 -> 2^127, sc_x=128 -> 2.0, unscaled dot=0.5 -> finite 2^127 without sw*sb Inf).
    {
        const int m = 16, n = 16, k = 32;
        std::vector<uint8_t> raw(size_t(m) * 33u, 0u);
        raw[0] = 0x38u;  // E4M3fn 1.0
        raw[32] = 254u;  // 2^127
        DevBuf<uint8_t> d_w{raw.size()};
        d_w.upload(raw);
        std::vector<__half> xh(size_t(n) * size_t(k), __float2half_rn(0.0f));
        xh[0] = __float2half_rn(1.0f);
        xh[1] = __float2half_rn(512.0f);  // forces sc_x = 128 (scale 2.0), so x[0] = 0.5 * 2.0
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        DevBuf<float> d_y{size_t(n) * size_t(m)};
        gemm.quant_x(d_x.p, k, n, k, nullptr);
        gemm.gemm_mxfp8_packed_f32(d_w.p, m, k, n, d_y.p, m, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = d_y.download(size_t(n) * size_t(m));
        CHECK(std::isfinite(got[0]) && std::fabs(got[0] - std::ldexp(1.0f, 127)) == 0.0f);
        for (int r = 1; r < m; ++r) CHECK(std::isfinite(got[size_t(r)]) && got[size_t(r)] == 0.0f);
    }

    // Exceptional quant_x inputs (NaN, +/-Inf, +/-65504, zero row, subnormals) must produce finite outputs.
    {
        const int m = 16, n = 4, k = 32;
        std::vector<uint8_t> raw(size_t(m) * 33u, 0u);
        for (int r = 0; r < m; ++r) { raw[size_t(r) * 33u + 0u] = 0x38u; raw[size_t(r) * 33u + 32u] = 127u; }
        DevBuf<uint8_t> d_w{raw.size()};
        d_w.upload(raw);
        std::vector<__half> xh(size_t(n) * size_t(k), __float2half_rn(0.0f));
        xh[0] = __float2half_rn(std::numeric_limits<float>::quiet_NaN());
        xh[1] = __float2half_rn(2.0f);
        xh[size_t(k) + 0u] = __float2half_rn(std::numeric_limits<float>::infinity());
        xh[size_t(k) * 2u + 0u] = __float2half_rn(-std::numeric_limits<float>::infinity());
        xh[size_t(k) * 3u + 0u] = __float2half_rn(1e-5f);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        DevBuf<float> d_y{size_t(n) * size_t(m)};
        gemm.quant_x(d_x.p, k, n, k, nullptr);
        gemm.gemm_mxfp8_packed_f32(d_w.p, m, k, n, d_y.p, m, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = d_y.download(size_t(n) * size_t(m));
        for (float v : got) CHECK(std::isfinite(v));
        CHECK(got[0] == 0.0f);
        CHECK(std::fabs(got[size_t(m)] - 65536.0f) < 1e-2f);
        CHECK(std::fabs(got[size_t(m) * 2u] + 65536.0f) < 1e-2f);
    }

    // quant_x multi-chunk row boundary (tok = 65535 * 8 + 1 = 524281) with odd stride ldx = 33.
    {
        const int tok = 65535 * 8 + 1, k = 32, ldx = 33, m = 16;
        std::vector<__half> xh(size_t(tok) * size_t(ldx), __float2half_rn(0.0f));
        for (int t : {0, 524279, 524280}) {
            xh[size_t(t) * size_t(ldx) + 0u] = __float2half_rn(3.0f);
            xh[size_t(t) * size_t(ldx) + 1u] = __float2half_rn(-2.0f);
        }
        std::vector<uint8_t> raw(size_t(m) * 33u, 0u);
        raw[0] = 0x38u; raw[1] = 0x38u; raw[32] = 127u;  // row 0 sums x[0] + x[1]
        DevBuf<uint8_t> d_w{raw.size()};
        d_w.upload(raw);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        DevBuf<float> d_y{size_t(tok) * size_t(m)};
        gemm.quant_x(d_x.p, ldx, tok, k, nullptr);
        gemm.gemm_mxfp8_packed_f32(d_w.p, m, k, tok, d_y.p, m, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        for (int t : {0, 524279, 524280}) {
            float y0 = 0.0f;
            CHECK(cudaMemcpy(&y0, d_y.p + size_t(t) * size_t(m), sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::fabs(y0 - 1.0f) < 1e-3f);
        }
        CHECK(gemm.shrink_x() > 0u);
    }

    // Async grow + shrink_x on a non-blocking stream, re-init, argument refusals, and capture-time growth refusal.
    {
        ScopedStream st;
        DevBuf<uint8_t> d_w{16u * 528u};
        CHECK(cudaMemset(d_w.p, 0, 16u * 528u) == cudaSuccess);
        DevBuf<__half> d_x1{64u * 512u};
        DevBuf<__half> d_x2{320u * 512u};
        CHECK(cudaMemset(d_x1.p, 0, 64u * 512u * sizeof(__half)) == cudaSuccess);
        CHECK(cudaMemset(d_x2.p, 0, 320u * 512u * sizeof(__half)) == cudaSuccess);
        DevBuf<float> d_y{320u * 16u};
        gemm.quant_x(d_x1.p, 512, 64, 512, st.s);
        gemm.gemm_mxfp8_packed_f32(d_w.p, 16, 512, 64, d_y.p, 16, st.s);
        // Grow while previous stream work is in flight, then shrink back.
        gemm.quant_x(d_x2.p, 512, 320, 512, st.s);
        gemm.gemm_mxfp8_packed_f32(d_w.p, 16, 512, 320, d_y.p, 16, st.s);
        CHECK(gemm.shrink_x() > 0u);
        CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);

        // Argument validation refusals.
        expect_throw<std::invalid_argument>([&] { gemm.quant_x(d_x1.p, 31, 1, 32, nullptr); });
        expect_throw<std::invalid_argument>([&] { gemm.quant_x(d_x1.p, 48, 1, 48, nullptr); });
        expect_throw<std::invalid_argument>([&] { gemm.gemm_mxfp8_packed_f32(d_w.p, 16, 512, 1, d_y.p, 15, nullptr); });
        expect_throw<std::invalid_argument>([&] { gemm.gemm_mxfp8_packed_f32(d_w.p, 16, 512, 320, d_y.p, 16, nullptr); });

        // Re-init cleanly replaces buffers.
        gemm.init(512u * 512u, 256u * 512u, 512, 256, 0);
        CHECK(gemm.mxfp8() && gemm.x8_cap() == 256u * 512u);

        // Oversized quant_x during graph capture must refuse cleanly without growing.
        DevBuf<__half> d_big{512u * 512u};
        CHECK(cudaStreamBeginCapture(st.s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        expect_throw<std::runtime_error>([&] { gemm.quant_x(d_big.p, 512, 512, 512, st.s); });
        cudaGraph_t gr = nullptr;
        (void) cudaStreamEndCapture(st.s, &gr);
        if (gr) (void) cudaGraphDestroy(gr);
        (void) cudaGetLastError();
    }
    std::fprintf(stderr, "mxfp8-hip: RDNA4 Fp8Gemm WMMA (edge/unaligned/GROUP_M/extreme-scale/chunk/graph) OK (worst_rel=%.6f)\n",
                 worst_rel);
}

void test_nemochonk_dense_quant_fp8_e2e() {
    using namespace nemochonk_test;
    ScopedTempDir tmp("tqllm_test_mxfp8_hip_");

    constexpr int latent = 128, ff_exp = 256, ctx = 64;
    GgufWriter gw = mini_nemochonk(latent, ff_exp, ctx, [](GgufWriter & g, nemochonk_test::Rng & rng, const std::string & pl) {
        add_mxfp4_experts(g, rng, pl, latent, ff_exp);
    });
    const auto gguf_path = tmp.dir / "mini_mxfp8_dq.gguf";
    gw.write(gguf_path.string());

    const GgufFile g = gguf_open(gguf_path.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);

    // 20 tokens > 16 so prefill exercises Fp8Gemm::gemm_mxfp8_packed_f32 (16-tok WMMA + 4-tok matvec tail).
    const std::vector<int32_t> ids = {3, 17, 5, 42, 9, 31, 12, 4, 22, 8, 19, 11, 7, 25, 51, 39, 14, 28, 6, 33};
    const std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    NemoChonkCpuRef cpu_ref(g, cfg);
    const auto ref_logits = cpu_ref.forward_sequence(ids);
    const int V = cfg.vocab;

    EngineOptions opts_off;
    opts_off.fit = false;
    opts_off.fit_target_mb = 64;
    opts_off.dense_quant = "off";
    Model m_off(gguf_path.string(), "", uint32_t(ctx), 1, opts_off);

    EngineOptions opts_fp8 = opts_off;
    opts_fp8.dense_quant = "fp8";
    Model m_fp8(gguf_path.string(), "", uint32_t(ctx), 1, opts_fp8);

    EngineOptions opts_auto = opts_off;
    opts_auto.dense_quant = "auto";
    Model m_auto(gguf_path.string(), "", uint32_t(ctx), 1, opts_auto);

    std::vector<float> lg_off, lg_fp8, lg_auto;
    m_off.spec_begin(u_ids, 1u, 0);
    CHECK(m_off.first_logits(lg_off));
    (void) m_off.spec_finish();

    m_fp8.spec_begin(u_ids, 1u, 0);
    CHECK(m_fp8.first_logits(lg_fp8));
    const auto spec_fp8 = m_fp8.spec_finish();

    m_auto.spec_begin(u_ids, 1u, 0);
    CHECK(m_auto.first_logits(lg_auto));
    const auto spec_auto = m_auto.spec_finish();

    CHECK(spec_fp8.size() == 1u && spec_auto.size() == 1u);
    CHECK(std::memcmp(lg_fp8.data(), lg_off.data(), lg_fp8.size() * sizeof(float)) != 0);
    if (tqllm_cuda::Fp8Gemm::mxfp8_supported()) {
        // On RDNA4 (gfx12xx), --dense-quant auto resolves to fp8 bit-for-bit.
        CHECK(spec_fp8 == spec_auto);
        CHECK(std::memcmp(lg_fp8.data(), lg_auto.data(), lg_fp8.size() * sizeof(float)) == 0);
    }

    // Build an independent host MXFP8-quantized GGUF mirroring --dense-quant fp8 to verify cosine parity
    // against both the BF16 CPU reference and the MXFP8-quantized CPU reference.
    GgufFile g_mx_ref = g;
    int n_ref_quant = 0;
    for (auto & [nm, t] : g_mx_ref.tensors) {
        if (t.type != GGML_BF16 || t.ne.size() != 2 || nm == "token_embd.weight" ||
            nemochonk_name_is_dense_quant_sensitive(nm)) continue;
        const int c_dim = int(t.ne[0]), r_dim = int(t.ne[1]);
        if (!nemochonk_should_quantize_dense_mat(GGML_BF16, r_dim, c_dim, NemoChonkDenseQuant::Fp8, false)) continue;
        const auto bf_raw = g_mx_ref.read(t);
        const size_t rb = size_t(c_dim) + size_t(c_dim / 32);
        auto mx_raw = std::make_shared<std::vector<char>>(size_t(r_dim) * rb, 0);
        for (int r = 0; r < r_dim; ++r) {
            auto * dst = reinterpret_cast<uint8_t *>(mx_raw->data() + size_t(r) * rb);
            for (int b = 0; b < c_dim / 32; ++b) {
                float blk[32];
                for (int j = 0; j < 32; ++j) {
                    __nv_bfloat16 bv{};
                    std::memcpy(&bv, bf_raw.data() + (size_t(r) * size_t(c_dim) + size_t(b) * 32u + size_t(j)) * 2u, 2u);
                    blk[j] = __bfloat162float(bv);
                }
                uint8_t sc = 127u;
                host_quant_mxfp8_block32(blk, dst + size_t(b) * 32u, sc, nullptr, kMaxMxfp8Finite);
                dst[size_t(c_dim) + size_t(b)] = sc;
            }
        }
        t.type = GGML_MXFP8;
        t.bytes = mx_raw->size();
        t.make = [mx_raw] { return *mx_raw; };
        ++n_ref_quant;
    }
    CHECK(n_ref_quant >= 18);
    NemoChonkCpuRef mx_cpu_ref(g_mx_ref, cfg);
    const auto mx_ref_logits = mx_cpu_ref.forward_sequence(ids);
    std::vector<float> ref_last(ref_logits.end() - ptrdiff_t(V), ref_logits.end());
    std::vector<float> mx_ref_last(mx_ref_logits.end() - ptrdiff_t(V), mx_ref_logits.end());
    const double cos_pf_bf16 = cosine(ref_last, lg_fp8);
    const double cos_pf_mx = cosine(mx_ref_last, lg_fp8);
    CHECK(cos_pf_bf16 > 0.98 && cos_pf_mx > 0.998);

    // 2. Direct engine with NemoChonkDenseQuant::Fp8: incremental decode + HIP graph capture/replay + 4-tok verify.
    auto eng = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                     size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                     NemoChonkDenseQuant::Fp8);
    std::vector<float> step_logits(size_t(u_ids.size()) * size_t(V));
    std::vector<uint32_t> fp8_greedy(u_ids.size());
    for (size_t t = 0; t < u_ids.size(); ++t) {
        fp8_greedy[t] = eng->step(u_ids[t], uint32_t(t), true, nullptr);
        CHECK(cudaMemcpy(step_logits.data() + t * size_t(V), eng->logits(), size_t(V) * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    const auto gs = nemochonk_decode_graph_stats(*eng);
    CHECK(gs.captures >= 1u && gs.replays > 0u);
    const double cos_dec = cosine(mx_ref_logits, step_logits);
    CHECK(cos_dec > 0.9999);
    std::vector<float> dec_last(step_logits.end() - ptrdiff_t(V), step_logits.end());
    const double cos_pf_dec = cosine(dec_last, lg_fp8);
    CHECK(cos_pf_dec > 0.998 && fp8_greedy.back() == spec_fp8[0]);

    for (size_t t = 0; t < 6; ++t) (void) eng->step(u_ids[t], uint32_t(t), false, nullptr);
    uint32_t v_next[4] = {};
    eng->verify(u_ids.data() + 6, 4, 6u, v_next);
    for (int i = 0; i < 4; ++i) CHECK(v_next[i] == fp8_greedy[size_t(6 + i)]);
    eng->commit(2);
    CHECK(eng->step(u_ids[8], 8u, true, nullptr) == fp8_greedy[8]);
    CHECK(eng->step(u_ids[9], 9u, true, nullptr) == fp8_greedy[9]);

    // 3. Stored GGML_MXFP8 dense tensors in a NemoChonk GGUF (loaded with --dense-quant off) match CPU ref.
    {
        GgufFile g_st = g;
        nemochonk_cuda_test::Rng mrng{0x8404u};
        for (const char * nm : {"output.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.2.attn_q.weight"}) {
            auto & t = g_st.tensors.at(nm);
            const int c_dim = int(t.ne[0]), r_dim = int(t.ne[1]);
            std::vector<float> unused_ref;
            auto raw = std::make_shared<std::vector<char>>(make_mxfp8_raw(mrng, r_dim, c_dim, unused_ref));
            t.type = GGML_MXFP8;
            t.bytes = raw->size();
            t.make = [raw] { return *raw; };
        }
        NemoChonkCpuRef ref_st(g_st, cfg);
        const auto ref_st_logits = ref_st.forward_sequence(ids);
        auto eng_st = make_nemochonk_engine(g_st, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                            size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                            NemoChonkDenseQuant::Off);
        std::vector<float> st_last(static_cast<size_t>(V));
        for (size_t t = 0; t < u_ids.size(); ++t) (void) eng_st->step(u_ids[t], uint32_t(t), t + 1 == u_ids.size(), nullptr);
        CHECK(cudaMemcpy(st_last.data(), eng_st->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> ref_st_last(ref_st_logits.end() - ptrdiff_t(V), ref_st_logits.end());
        CHECK(cosine(ref_st_last, st_last) > 0.9999);
    }

    // 4. End-to-end load refusal for GGML_MXFP8 routed expert tensors on HIP (fail-closed).
    {
        GgufWriter gw_bad = mini_nemochonk(latent, ff_exp, ctx, [](GgufWriter & gw_e, nemochonk_test::Rng & rng, const std::string & pl) {
            auto make_exp_mx = [&](int rows, int cols) {
                const size_t rb = size_t(cols) + size_t(cols / 32);
                std::vector<char> raw(size_t(MiniDims::n_exp) * size_t(rows) * rb, 0);
                for (size_t r = 0; r < size_t(MiniDims::n_exp) * size_t(rows); ++r) {
                    auto * dst = reinterpret_cast<uint8_t *>(raw.data() + r * rb);
                    for (int c = 0; c < cols; ++c) dst[c] = uint8_t(rng.next_u32() & 0x3Fu);
                    for (int b = 0; b < cols / 32; ++b) dst[cols + b] = 123u;
                }
                return raw;
            };
            gw_e.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP8, {latent, ff_exp, MiniDims::n_exp}, make_exp_mx(ff_exp, latent));
            gw_e.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP8, {ff_exp, latent, MiniDims::n_exp}, make_exp_mx(latent, ff_exp));
        });
        const auto bad_path = tmp.dir / "mini_mxfp8_exps_bad.gguf";
        gw_bad.write(bad_path.string());
        expect_throw<std::exception>([&] { Model m_bad(bad_path.string(), "", uint32_t(ctx), 1, opts_off); });
    }

    std::fprintf(stderr,
                 "mxfp8-hip: NemoChonk --dense-quant fp8 != off (auto=%s) + stored MXFP8 + expert refusal OK "
                 "(cos_pf_bf16=%.6f cos_pf_mx=%.6f cos_dec_mx=%.6f cos_pf_dec=%.6f graph=%llu/%llu)\n",
                 tqllm_cuda::Fp8Gemm::mxfp8_supported() ? "fp8" : "q8_0",
                 cos_pf_bf16, cos_pf_mx, cos_dec, cos_pf_dec,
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
    test_dequant_matvec_and_graph();
    test_fp8_gemm_wmma();
    test_nemochonk_dense_quant_fp8_e2e();
    std::puts("PASS: mxfp8-hip");
    return 0;
}
