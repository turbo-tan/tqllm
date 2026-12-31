// Native AMD ROCm/HIP wave32 K-quant (Q4_K/K4, Q5_K/K5, Q6_K/K6) and IQ4 (IQ4_XS/IQ4N, IQ4_NL/IQ4L)
// dense + routed-expert verification suite:
//   - registry, capabilities, row/aux strides, can_expert_matvec2, load_into / row-split & CPU tier binary compat
//   - dequant_h / dequant_rows_h vs dequantize_host
//   - dense matvec / matvec_ld / matvec_f32 batch-width invariance, splitk4, RDNA4 cliff, unaligned fallback, HIP graph
//   - routed expert_matvec / matvec2 / matvec2_swiglu / dedup / dedup2 / dedup2_swiglu
//   - WMMA grouped expert_gemm / with_host_counts / clamped_relu_sqr_h / gateup, exact BF16 SwiGLU & clamped ReLU^2 edges
//   - dynamic HIP graph capture/replay, multi-flush/grid-stride/packed-maxima, and NemoChonk E2E (VRAM + partial-bank)
#include "cpu_iq.hpp"
#include "cpu_kquant.hpp"
#include "dequant.hpp"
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
#include "nemochonk_test_util.hpp"
#include "quant_kernels.cuh"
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
#include <vector>

namespace {

using hip_dense_test::OwnedPool;
using hip_dense_test::ScopedStream;
using hip_dense_test::ScopedTempDir;
using hip_dense_test::check_f16_equal_zero_tolerant;
using hip_dense_test::cosine;
using hip_dense_test::expect_throw;
using hip_dense_test::hbits;
using hip_dense_test::ref_matvec;
using nemochonk_cuda_test::DevBuf;
using nemochonk_cuda_test::Rng;
using nemochonk_cuda_test::max_diff;
using nemochonk_cuda_test::round_bf16;
using nemochonk_test::GgufWriter;
using nemochonk_test::MiniDims;
using nemochonk_test::mini_nemochonk;
using namespace tqllm;

constexpr uint32_t kIdK4 = 1003u;
constexpr uint32_t kIdIq4n = 1008u;
constexpr uint32_t kIdIq4l = 1009u;
constexpr uint32_t kIdK5 = 1010u;
constexpr uint32_t kIdK6 = 1011u;

struct FmtSpec {
    uint32_t gguf_type;
    uint32_t engine_id;
    const char * loader_name;
    const char * runtime_name;
    int col_align;
    int blk_elems;
    size_t raw_blk;
    size_t w_blk;
    size_t aux_blk;
};

constexpr FmtSpec kAllFmts[5] = {
    {GGML_Q4_K,   kIdK4,   "Q4_K",   "K4",   256, 256, 144u, 128u, 16u},
    {GGML_Q5_K,   kIdK5,   "Q5_K",   "K5",   256, 256, 176u, 160u, 16u},
    {GGML_Q6_K,   kIdK6,   "Q6_K",   "K6",   256, 256, 210u, 192u, 20u},
    {GGML_IQ4_XS, kIdIq4n, "IQ4_XS", "IQ4N", 256, 256, 136u, 128u,  8u},
    {GGML_IQ4_NL, kIdIq4l, "IQ4_NL", "IQ4L",  32,  32,  18u,  16u,  2u},
};

uint16_t bfbits(__nv_bfloat16 b) {
    return __bfloat16_as_ushort(b);
}

int signed_mag_order(uint16_t u) {
    return (u & 0x8000u) ? (0x8000 - int(u)) : int(u);
}

int bf16_ulp(float a, float b) {
    return std::abs(signed_mag_order(bfbits(__float2bfloat16_rn(a))) -
                    signed_mag_order(bfbits(__float2bfloat16_rn(b))));
}

int f16_ulp(uint16_t ua, uint16_t ub) {
    if (((ua & 0x7FFFu) == 0u) && ((ub & 0x7FFFu) == 0u)) return 0;
    return std::abs(signed_mag_order(ua) - signed_mag_order(ub));
}

template <class T>
void check_bits_eq(const std::vector<T> & a, const std::vector<T> & b) {
    CHECK(a.size() == b.size());
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

std::vector<__half> rand_f16_vec(Rng & rng, size_t n, float amp = 0.25f) {
    const auto vf = rng.vec(n, amp);
    std::vector<__half> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __float2half_rn(vf[i]);
    return out;
}

double dot_f64_row(const float * w_row, const __half * x_row, int k) {
    double acc = 0.0;
    for (int c = 0; c < k; ++c) acc += double(w_row[c]) * double(__half2float(x_row[c]));
    return acc;
}

void check_bf16_near(float got, float ref) {
    CHECK(std::isfinite(got) && std::isfinite(ref));
    const double tol = std::max(2e-3, std::fabs(double(ref)) * 1.5e-2);
    CHECK(bf16_ulp(got, ref) <= 2 || std::fabs(double(got) - double(ref)) <= tol);
}

void check_f16_near(float got, float ref) {
    CHECK(std::isfinite(got) && std::isfinite(ref));
    const double tol = std::max(2e-3, std::fabs(double(ref)) * 6e-3);
    CHECK(std::fabs(double(got) - double(ref)) <= tol);
}

float host_swiglu_bf16_f32(float g_in, float u_in) {
    const float g = round_bf16(g_in);
    const float u = round_bf16(u_in);
    return __half2float(__float2half_rn((g / (1.0f + std::exp(-g))) * u));
}

// Synthetic raw GGUF block generators exercising every bit field & edge value.
std::vector<char> make_raw_blocks(const FmtSpec & sp, Rng & rng, int rows, int cols,
                                  std::vector<float> * ref_out, float scale_amp = 0.015f) {
    CHECK(rows > 0 && cols > 0 && (cols % sp.blk_elems) == 0);
    const size_t nb = size_t(rows) * size_t(cols / sp.blk_elems);
    std::vector<char> raw(nb * sp.raw_blk, 0);
    auto u8 = [&](uint32_t bound) -> uint8_t { return uint8_t(rng.next() % bound); };
    for (size_t b = 0; b < nb; ++b) {
        auto * dst = reinterpret_cast<uint8_t *>(raw.data()) + b * sp.raw_blk;
        if (sp.gguf_type == GGML_Q4_K) {
            const uint16_t hd = float_to_half(scale_amp * (0.25f + float(u8(16)) / 15.0f));
            const uint16_t hdm = float_to_half(scale_amp * (0.15f + float(u8(16)) / 15.0f));
            std::memcpy(dst, &hd, 2u);
            std::memcpy(dst + 2u, &hdm, 2u);
            for (int i = 0; i < 12; ++i) dst[4 + i] = u8(256u);
            for (int i = 0; i < 128; ++i) dst[16 + i] = u8(256u);
            if (b == 0u) {  // zero block
                std::memset(dst, 0, sp.raw_blk);
            } else if (b == 1u) {  // all nibbles & high-scale bits exercised deterministically
                const uint16_t h1 = float_to_half(0.0078125f);
                const uint16_t h2 = float_to_half(0.00390625f);
                std::memcpy(dst, &h1, 2u);
                std::memcpy(dst + 2u, &h2, 2u);
                for (int i = 0; i < 12; ++i) dst[4 + i] = uint8_t(0xC0u | ((i * 7 + 3) & 0x3Fu));
                for (int i = 0; i < 128; ++i) dst[16 + i] = uint8_t(((i & 15) << 4) | ((15 - i) & 15));
            }
        } else if (sp.gguf_type == GGML_Q5_K) {
            const uint16_t hd = float_to_half(scale_amp * 0.5f * (0.25f + float(u8(16)) / 15.0f));
            const uint16_t hdm = float_to_half(scale_amp * 0.5f * (0.15f + float(u8(16)) / 15.0f));
            std::memcpy(dst, &hd, 2u);
            std::memcpy(dst + 2u, &hdm, 2u);
            for (int i = 0; i < 12; ++i) dst[4 + i] = u8(256u);
            for (int i = 0; i < 32; ++i) dst[16 + i] = u8(256u);
            for (int i = 0; i < 128; ++i) dst[48 + i] = u8(256u);
            if (b == 0u) {
                std::memset(dst, 0, sp.raw_blk);
            } else if (b == 1u) {
                const uint16_t h1 = float_to_half(0.00390625f);
                const uint16_t h2 = float_to_half(0.001953125f);
                std::memcpy(dst, &h1, 2u);
                std::memcpy(dst + 2u, &h2, 2u);
                for (int i = 0; i < 12; ++i) dst[4 + i] = uint8_t(0xFFu - i * 9u);
                for (int i = 0; i < 32; ++i) dst[16 + i] = uint8_t(0xA5u ^ uint8_t(i * 17u));
                for (int i = 0; i < 128; ++i) dst[48 + i] = uint8_t(((i * 3) & 0xF0u) | ((i * 5) & 0x0Fu));
            }
        } else if (sp.gguf_type == GGML_Q6_K) {
            for (int i = 0; i < 128; ++i) dst[i] = u8(256u);
            for (int i = 0; i < 64; ++i) dst[128 + i] = u8(256u);
            for (int i = 0; i < 16; ++i) dst[192 + i] = uint8_t(int8_t(int(u8(63u)) - 31));
            const uint16_t hd = float_to_half(scale_amp * 0.25f * (0.25f + float(u8(16)) / 15.0f));
            std::memcpy(dst + 208u, &hd, 2u);
            if (b == 0u) {
                std::memset(dst, 0, sp.raw_blk);
            } else if (b == 1u) {
                for (int i = 0; i < 128; ++i) dst[i] = uint8_t(((i & 15) << 4) | ((i * 7) & 15));
                for (int i = 0; i < 64; ++i) dst[128 + i] = uint8_t(0xE4u ^ uint8_t(i * 11u));
                for (int i = 0; i < 16; ++i) dst[192 + i] = uint8_t(int8_t((i & 1) ? (12 + i) : -(15 + i)));
                const uint16_t h1 = float_to_half(0.001953125f);
                std::memcpy(dst + 208u, &h1, 2u);
            }
        } else if (sp.gguf_type == GGML_IQ4_XS) {
            const uint16_t hd = float_to_half(scale_amp * 0.08f * (0.25f + float(u8(16)) / 15.0f));
            const uint16_t sh = uint16_t(rng.next() & 0xFFFFu);
            std::memcpy(dst, &hd, 2u);
            std::memcpy(dst + 2u, &sh, 2u);
            for (int i = 0; i < 4; ++i) dst[4 + i] = u8(256u);
            for (int i = 0; i < 128; ++i) dst[8 + i] = u8(256u);
            if (b == 0u) {
                std::memset(dst, 0, sp.raw_blk);
            } else if (b == 1u) {
                const uint16_t h1 = float_to_half(0.0009765625f);
                const uint16_t sh1 = 0xE41Bu;
                std::memcpy(dst, &h1, 2u);
                std::memcpy(dst + 2u, &sh1, 2u);
                dst[4] = 0xF0u; dst[5] = 0x1Eu; dst[6] = 0xC3u; dst[7] = 0x87u;
                for (int i = 0; i < 128; ++i) dst[8 + i] = uint8_t(((i & 15) << 4) | ((15 - (i & 15))));
            }
        } else {  // GGML_IQ4_NL
            const uint16_t hd = float_to_half(scale_amp * 0.2f * (0.25f + float(u8(16)) / 15.0f) * ((b & 1) ? -1.0f : 1.0f));
            std::memcpy(dst, &hd, 2u);
            for (int i = 0; i < 16; ++i) dst[2 + i] = u8(256u);
            if (b == 0u) {
                std::memset(dst, 0, sp.raw_blk);
            } else if (b == 1u) {
                const uint16_t h1 = float_to_half(0.00390625f);
                std::memcpy(dst, &h1, 2u);
                for (int i = 0; i < 16; ++i) dst[2 + i] = uint8_t(((i & 15) << 4) | ((15 - i) & 15));
            }
        }
    }
    if (ref_out) {
        ref_out->resize(size_t(rows) * size_t(cols));
        dequantize_host(sp.gguf_type, raw.data(), ref_out->data(), int64_t(rows) * int64_t(cols));
    }
    return raw;
}

// Construct one raw superblock/block whose weights are uniform across all elements (for exact epilogue fixtures).
void fill_constant_block(const FmtSpec & sp, uint8_t * dst, float val) {
    std::memset(dst, 0, sp.raw_blk);
    if (sp.gguf_type == GGML_Q4_K || sp.gguf_type == GGML_Q5_K) {
        const size_t qs_off = (sp.gguf_type == GGML_Q4_K) ? 16u : 48u;
        if (val >= 0.0f) {
            const uint16_t hd = float_to_half(val);
            std::memcpy(dst, &hd, 2u);
            for (int i = 0; i < 4; ++i) dst[4 + i] = 1u;
            for (int i = 0; i < 4; ++i) dst[12 + i] = 1u;
            std::memset(dst + qs_off, 0x11u, 128u);
        } else {
            const uint16_t hdm = float_to_half(-val);
            std::memcpy(dst + 2u, &hdm, 2u);
            for (int i = 0; i < 4; ++i) dst[8 + i] = 1u;
            for (int i = 0; i < 4; ++i) dst[12 + i] = 0x10u;
        }
    } else if (sp.gguf_type == GGML_Q6_K) {
        // code = 33 -> code - 32 = +1; scales = +1; d = val.
        // ql low/high nibble = 1 (0x11), qh 2-bit pairs = 2 (0xAA) -> (1 | (2<<4)) = 33.
        std::memset(dst, 0x11u, 128u);
        std::memset(dst + 128u, 0xAAu, 64u);
        std::memset(dst + 192u, 1u, 16u);
        const uint16_t hd = float_to_half(val);
        std::memcpy(dst + 208u, &hd, 2u);
    } else if (sp.gguf_type == GGML_IQ4_XS) {
        // kvalues_iq4nl[8] == +1; ls = 33 -> (ls - 32) = +1; d = val.
        const uint16_t hd = float_to_half(val);
        const uint16_t sh = 0xAAAAu;  // 2 bits = 2 (32) for each ib = 0..7
        std::memcpy(dst, &hd, 2u);
        std::memcpy(dst + 2u, &sh, 2u);
        std::memset(dst + 4u, 0x11u, 4u);  // low 4 bits = 1 -> ls = 32 + 1 = 33
        std::memset(dst + 8u, 0x88u, 128u);  // nibble 8 -> kvalues[8] = +1
    } else {  // GGML_IQ4_NL
        const uint16_t hd = float_to_half(val);
        std::memcpy(dst, &hd, 2u);
        std::memset(dst + 2u, 0x88u, 16u);  // nibble 8 -> kvalues[8] = +1
    }
}

void test_registry_and_caps() {
    for (const FmtSpec & sp : kAllFmts) {
        const WeightFormat * fl = weight_format(sp.gguf_type);
        const WeightFormat * fr = weight_format(sp.engine_id);
        CHECK(fl != nullptr && fr != nullptr);
        CHECK(std::string(fl->name()) == sp.loader_name);
        CHECK(std::string(fr->name()) == sp.runtime_name);
        CHECK(fl->basis() == Basis::Plain && fr->basis() == Basis::Plain);
        CHECK(fl->runtime_expert_format() == fr);
        CHECK(expert_weight_format(sp.gguf_type) == fl);
        CHECK(fr->u4h_id() == -1);
        CHECK(fr->max_exact_cols() == 16 && fr->max_batch_cols() == 16);
        CHECK(fr->has_matvec_ld() && !fr->has_gemm());
        CHECK(fr->dequant_rows_h_align() == 1);
        CHECK(fr->has_expert_matvec() && fr->has_expert_matvec2());
        CHECK(fr->has_expert_matvec2_swiglu() && fr->has_expert_dedup());
        CHECK(fr->has_expert_matvec_dedup2_swiglu() && fr->has_expert_gemm());
        CHECK(fl->has_load_into() && fl->has_row_split_load_into());
        CHECK(!fr->has_load_into() && !fr->has_row_split_load_into());

        // has_native_expert_gemm stays false so DS41 uses hipBLASLt above 256 tokens/expert.
        Mat dummy{nullptr, sp.engine_id, 512, 256, nullptr, fr};
        CHECK(!fr->has_native_expert_gemm(dummy, 64));

        // can_expert_matvec2 enforces matching rows, valid aligned cols, format, and rows > 0.
        Mat a{nullptr, sp.engine_id, 128, 256, nullptr, fr};
        Mat b = a;
        CHECK(fr->can_expert_matvec2(a, b, 32));
        CHECK(!fr->can_expert_matvec2(a, b, 0));
        CHECK(!fr->can_expert_matvec2(a, b, 129));
        b.rows = 64;
        CHECK(!fr->can_expert_matvec2(a, b, 32));
        b = a;
        b.cols = 512;
        CHECK(!fr->can_expert_matvec2(a, b, 32));
        b = a;
        b.fmt = fl;
        CHECK(!fr->can_expert_matvec2(a, b, 32));
        // Equal-but-invalid column width is rejected.
        Mat a_bad_c{nullptr, sp.engine_id, 128, sp.col_align - 16, nullptr, fr};
        CHECK(!fr->can_expert_matvec2(a_bad_c, a_bad_c, 32));

        // row_bytes / aux_row_bytes alignment contracts.
        const size_t exp_w = size_t(256 / sp.blk_elems) * sp.w_blk;
        const size_t exp_a = size_t(256 / sp.blk_elems) * sp.aux_blk;
        CHECK(fr->row_bytes(256) == exp_w && fr->aux_row_bytes(256) == exp_a);
        CHECK(fl->row_bytes(256) == exp_w && fl->aux_row_bytes(256) == exp_a);
        CHECK(fr->row_bytes(0) == 0u && fr->aux_row_bytes(0) == 0u);
        CHECK(fr->row_bytes(-256) == 0u && fr->aux_row_bytes(-256) == 0u);
        CHECK(fl->row_bytes(0) == 0u && fl->aux_row_bytes(0) == 0u);
        if (sp.gguf_type == GGML_IQ4_NL) {
            CHECK(fr->row_bytes(32) == 16u && fr->aux_row_bytes(32) == 2u);
            CHECK(fr->row_bytes(16) == 0u && fr->aux_row_bytes(16) == 0u);
            CHECK(fl->row_bytes(128) == 64u && fl->aux_row_bytes(128) == 8u);
            CHECK(fl->row_bytes(64) == 0u && fl->aux_row_bytes(64) == 0u);
        } else {
            CHECK(fr->row_bytes(128) == 0u && fr->aux_row_bytes(128) == 0u);
            CHECK(fl->row_bytes(128) == 0u && fl->aux_row_bytes(128) == 0u);
        }

        // Expert support succeeds; runtime load() and loader matvec()/dequant_h() throw.
        fl->check_expert_support();
        fr->check_expert_support();
        expect_throw<std::runtime_error>([&] { fr->load({}, 4, 256, [](const void *, size_t) { return nullptr; }, nullptr); });
        expect_throw<std::runtime_error>([&] { fl->matvec(dummy, nullptr, nullptr, 1, nullptr); });
        expect_throw<std::runtime_error>([&] { fl->dequant_h(dummy, nullptr, nullptr); });
    }
    std::fprintf(stderr, "kquant-hip: registry + caps + can_expert_matvec2 OK\n");
}

void test_loaders_dequant_and_cpu_compat() {
    Rng rng{0x5101u};
    for (const FmtSpec & sp : kAllFmts) {
        const WeightFormat * fl = weight_format(sp.gguf_type);
        const WeightFormat * fr = weight_format(sp.engine_id);
        const int rows = 20, cols = 512;
        std::vector<float> ref_w;
        const auto raw = make_raw_blocks(sp, rng, rows, cols, &ref_w);

        OwnedPool pool;
        const Mat m = fl->load(raw, rows, cols, pool.uploader(), nullptr);
        CHECK(m.type == sp.engine_id && m.fmt == fr && m.rows == rows && m.cols == cols && m.p && m.aux);

        // 1. dequant_h exact FP16-bit match vs dequantize_host (zero-tolerant for +-0).
        DevBuf<__half> d_out{size_t(rows) * size_t(cols)};
        fr->dequant_h(m, d_out.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_h = d_out.download(size_t(rows) * size_t(cols));
        for (size_t i = 0; i < ref_w.size(); ++i) {
            const uint16_t exp_b = hbits(__float2half_rn(ref_w[i]));
            check_f16_equal_zero_tolerant(hbits(got_h[i]), exp_b);
        }

        // 1b. Unaligned w and out (+1 byte / +1 half) dequant_h matches bit-for-bit.
        const size_t w_rb_all = size_t(rows) * fl->row_bytes(cols);
        DevBuf<uint8_t> d_wu{w_rb_all + 1u};
        CHECK(cudaMemcpy(d_wu.p + 1, m.p, w_rb_all, cudaMemcpyDeviceToDevice) == cudaSuccess);
        DevBuf<__half> d_ou{size_t(rows) * size_t(cols) + 1u};
        Mat mu_unaligned = m;
        mu_unaligned.p = d_wu.p + 1;
        fr->dequant_h(mu_unaligned, d_ou.p + 1, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<__half> got_u(size_t(rows) * size_t(cols));
        CHECK(cudaMemcpy(got_u.data(), d_ou.p + 1, got_u.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
        check_bits_eq(got_u, got_h);

        // 1c. Exact FP16 boundary dequantization (min subnormal, min normal, max finite, overflow -> +-Inf, NaN).
        {
            const int erows = 6, ecols = 256;
            const int n_blk_row = ecols / sp.blk_elems;
            std::vector<char> eraw(size_t(erows) * size_t(n_blk_row) * sp.raw_blk, 0);
            const float edge_vals[6] = {
                5.96046448e-8f,   // FP16 min subnormal (0x0001)
                6.103515625e-5f,  // FP16 min normal    (0x0400)
                65504.0f,         // FP16 max finite    (0x7BFF)
                std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::quiet_NaN(),
            };
            for (int r = 0; r < erows; ++r) {
                for (int b = 0; b < n_blk_row; ++b) {
                    fill_constant_block(sp, reinterpret_cast<uint8_t *>(eraw.data()) +
                                        (size_t(r) * size_t(n_blk_row) + size_t(b)) * sp.raw_blk, edge_vals[r]);
                }
            }
            const Mat me = fl->load(eraw, erows, ecols, pool.uploader(), nullptr);
            DevBuf<__half> d_e{size_t(erows) * size_t(ecols)};
            fr->dequant_h(me, d_e.p, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto ge = d_e.download(size_t(erows) * size_t(ecols));
            CHECK(hbits(ge[0 * ecols]) == 0x0001u);
            CHECK(hbits(ge[1 * ecols]) == 0x0400u);
            CHECK(hbits(ge[2 * ecols]) == 0x7BFFu);
            CHECK(hbits(ge[3 * ecols]) == 0x7C00u);
            CHECK(hbits(ge[4 * ecols]) == 0xFC00u);
            CHECK(std::isnan(__half2float(ge[5 * ecols])));
        }

        // 2. dequant_rows_h slice parity + invalid slice rejection.
        const int row0 = 5, nrows = 7;
        DevBuf<__half> d_sub{size_t(nrows) * size_t(cols)};
        CHECK(fr->dequant_rows_h(m, d_sub.p, row0, nrows, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto sub_h = d_sub.download(size_t(nrows) * size_t(cols));
        CHECK(std::memcmp(sub_h.data(), got_h.data() + size_t(row0) * size_t(cols), sub_h.size() * 2u) == 0);
        CHECK(!fr->dequant_rows_h(m, d_sub.p, -1, nrows, nullptr));
        CHECK(!fr->dequant_rows_h(m, d_sub.p, rows - 2, 4, nullptr));

        // 2b. Odd row0 dequant_rows_h with 2B/4B-aligned aux strides: K6 (cols=256, 20B aux) and IQ4L (cols=96, 6B aux).
        if (sp.gguf_type == GGML_Q6_K) {
            std::vector<float> ref256;
            const auto raw256 = make_raw_blocks(sp, rng, 7, 256, &ref256);
            const Mat m256 = fl->load(raw256, 7, 256, pool.uploader(), nullptr);
            DevBuf<__half> d256{3u * 256u};
            CHECK(fr->dequant_rows_h(m256, d256.p, 3, 3, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto g256 = d256.download(3u * 256u);
            for (size_t i = 0; i < g256.size(); ++i) {
                check_f16_equal_zero_tolerant(hbits(g256[i]), hbits(__float2half_rn(ref256[3u * 256u + i])));
            }
        }

        // 3. IQ4_NL dense load supports cols % 32 == 0 (e.g. cols = 96), odd-row0 dequant_rows_h, and rows > 65535 dequant_h.
        if (sp.gguf_type == GGML_IQ4_NL) {
            std::vector<float> ref96;
            const auto raw96 = make_raw_blocks(sp, rng, 6, 96, &ref96);
            const Mat m96 = fl->load(raw96, 6, 96, pool.uploader(), nullptr);
            CHECK(m96.type == kIdIq4l && m96.fmt == fr);
            DevBuf<__half> d96{6u * 96u}, d96s{3u * 96u};
            fr->dequant_h(m96, d96.p, nullptr);
            CHECK(fr->dequant_rows_h(m96, d96s.p, 1, 3, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto g96 = d96.download(6u * 96u);
            const auto g96s = d96s.download(3u * 96u);
            for (size_t i = 0; i < ref96.size(); ++i) {
                check_f16_equal_zero_tolerant(hbits(g96[i]), hbits(__float2half_rn(ref96[i])));
            }
            CHECK(std::memcmp(g96s.data(), g96.data() + 96u, g96s.size() * 2u) == 0);
            std::vector<uint8_t> tmp_w(6u * 48u), tmp_a(6u * 6u);
            Mat dummy_out{};
            CHECK(!fl->load_into(raw96.data(), raw96.size(), 6, 96, tmp_w.data(), tmp_w.size(),
                                 tmp_a.data(), tmp_a.size(), dummy_out));

            // rows > 65535 dequant_h exercises the chunked flat grid launcher.
            const int big_r = 70000;
            std::vector<char> raw_big(size_t(big_r) * sp.raw_blk, 0);
            fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw_big.data()), 0.5f);
            fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw_big.data()) + size_t(big_r - 1) * sp.raw_blk, 1.5f);
            const Mat mbig = fl->load(raw_big, big_r, 32, pool.uploader(), nullptr);
            DevBuf<__half> d_big{size_t(big_r) * 32u};
            fr->dequant_h(mbig, d_big.p, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            __half h_first{}, h_last{};
            CHECK(cudaMemcpy(&h_first, d_big.p, 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(&h_last, d_big.p + size_t(big_r - 1) * 32u, 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(hbits(h_first) == hbits(__float2half_rn(0.5f)));
            CHECK(hbits(h_last) == hbits(__float2half_rn(1.5f)));
        }

        // 4. load_into() exact byte match with load() + 2-half row-split load_into() + refusal checks.
        const size_t w_bytes = size_t(rows) * fl->row_bytes(cols);
        const size_t a_bytes = size_t(rows) * fl->aux_row_bytes(cols);
        std::vector<uint8_t> dev_w(w_bytes), dev_a(a_bytes);
        CHECK(cudaMemcpy(dev_w.data(), m.p, w_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(dev_a.data(), m.aux, a_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);

        std::vector<uint8_t> li_w(w_bytes, 0xCCu), li_a(a_bytes, 0xCCu);
        Mat li_mat{};
        CHECK(fl->load_into(raw.data(), raw.size(), rows, cols, li_w.data(), li_w.size(),
                            li_a.data(), li_a.size(), li_mat));
        CHECK(li_mat.type == sp.engine_id && li_mat.fmt == fr && li_mat.p == li_w.data() && li_mat.aux == li_a.data());
        check_bits_eq(li_w, dev_w);
        check_bits_eq(li_a, dev_a);

        // Row-split load_into() across two halves (rows/2 + rows/2) is byte-identical.
        const int half_r = rows / 2;
        std::vector<uint8_t> sp_w(w_bytes, 0u), sp_a(a_bytes, 0u);
        Mat m0{}, m1{};
        CHECK(fl->load_into(raw.data(), raw.size() / 2u, half_r, cols,
                            sp_w.data(), w_bytes / 2u, sp_a.data(), a_bytes / 2u, m0));
        CHECK(fl->load_into(raw.data() + raw.size() / 2u, raw.size() / 2u, rows - half_r, cols,
                            sp_w.data() + w_bytes / 2u, w_bytes / 2u, sp_a.data() + a_bytes / 2u, a_bytes / 2u, m1));
        check_bits_eq(sp_w, li_w);
        check_bits_eq(sp_a, li_a);

        // Refusals: null, bad cols, undersized and oversized byte sizes.
        CHECK(!fl->load_into(nullptr, raw.size(), rows, cols, li_w.data(), w_bytes, li_a.data(), a_bytes, li_mat));
        CHECK(!fl->load_into(raw.data(), raw.size() - 1u, rows, cols, li_w.data(), w_bytes, li_a.data(), a_bytes, li_mat));
        CHECK(!fl->load_into(raw.data(), raw.size() + 1u, rows, cols, li_w.data(), w_bytes, li_a.data(), a_bytes, li_mat));
        CHECK(!fl->load_into(raw.data(), raw.size(), rows, cols, li_w.data(), w_bytes - 1u, li_a.data(), a_bytes, li_mat));
        CHECK(!fl->load_into(raw.data(), raw.size(), rows, cols, li_w.data(), w_bytes + 1u, li_a.data(), a_bytes, li_mat));
        CHECK(!fl->load_into(raw.data(), raw.size(), rows, cols, li_w.data(), w_bytes, li_a.data(), a_bytes - 1u, li_mat));
        CHECK(!fl->load_into(raw.data(), raw.size(), rows, cols, li_w.data(), w_bytes, li_a.data(), a_bytes + 1u, li_mat));
        expect_throw<std::invalid_argument>([&] {
            std::vector<char> bad(raw.size() - 1u);
            (void) fl->load(bad, rows, cols, pool.uploader(), nullptr);
        });
        expect_throw<std::invalid_argument>([&] {
            (void) fl->load(raw, rows, sp.col_align - 16, pool.uploader(), nullptr);
        });

        // 5. Binary compatibility with CPU HostExpertTier kernels (cpu::kq_matvec / cpu::iq_bank_matmul).
        const auto xf = rng.vec(size_t(cols), 0.4f);
        std::vector<float> ref_y(size_t(rows), 0.0f);
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += double(ref_w[size_t(r) * size_t(cols) + size_t(c)]) * double(xf[size_t(c)]);
            ref_y[size_t(r)] = float(acc);
        }
        std::vector<float> cpu_y(size_t(rows), 0.0f);
        if (sp.gguf_type == GGML_Q4_K || sp.gguf_type == GGML_Q5_K || sp.gguf_type == GGML_Q6_K) {
            cpu::Xq xq;
            cpu::quantize_x(xf.data(), cols, xq, 256, /*fill_qk=*/true);
            cpu::kq_matvec(sp.engine_id, li_w.data(), li_a.data(), cols, xq, 0, rows, cpu_y.data());
            CHECK(cosine(ref_y, cpu_y) > 0.999);
        } else {
            const float * xp[1] = {xf.data()};
            float * yp[1] = {cpu_y.data()};
            cpu::iq_bank_matmul(sp.gguf_type, li_w.data(), li_a.data(), cols, xp, 1, 0, rows, yp);
            CHECK(max_diff(ref_y, cpu_y) < 1e-4);
        }
    }
    std::fprintf(stderr, "kquant-hip: loaders + dequant_h/rows + load_into/row-split + CPU tier compat OK\n");
}

void test_dense_matvec_all_formats() {
    Rng rng{0x5202u};
    for (const FmtSpec & sp : kAllFmts) {
        const WeightFormat * fl = weight_format(sp.gguf_type);
        const WeightFormat * fr = weight_format(sp.engine_id);
        OwnedPool pool;

        struct Shape { int rows; int cols; };
        std::vector<Shape> shapes = {{131, 512}, {256, 2048}};  // general + splitk4
        if (sp.gguf_type == GGML_Q4_K || sp.gguf_type == GGML_IQ4_XS) shapes.push_back({2048, 256});  // RDNA4 cliff (gx=512)
        if (sp.gguf_type == GGML_IQ4_NL) shapes.push_back({37, 96});  // non-128 cols multiple of 32

        for (const Shape & sh : shapes) {
            std::vector<float> ref_w;
            const auto raw = make_raw_blocks(sp, rng, sh.rows, sh.cols, &ref_w);
            const Mat m = fl->load(raw, sh.rows, sh.cols, pool.uploader(), nullptr);

            const int max_n = (sh.rows == 2048) ? 2 : 17;
            const auto xh = rand_f16_vec(rng, size_t(max_n) * size_t(sh.cols), 0.25f);
            DevBuf<__half> d_x{xh.size()};
            d_x.upload(xh);
            const auto ref_f = ref_matvec(ref_w, xh, sh.rows, sh.cols, max_n);

            // n = 1 reference for batch-width bit-invariance.
            DevBuf<float> d_f1{size_t(sh.rows)}, d_fn{size_t(max_n) * size_t(sh.rows)};
            DevBuf<__nv_bfloat16> d_b1{size_t(sh.rows)}, d_bn{size_t(max_n) * size_t(sh.rows)};
            fr->matvec_f32(m, d_x.p, d_f1.p, 1, nullptr);
            fr->matvec(m, d_x.p, d_b1.p, 1, nullptr);
            fr->matvec_f32(m, d_x.p, d_fn.p, max_n, nullptr);
            fr->matvec(m, d_x.p, d_bn.p, max_n, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const auto f1 = d_f1.download(size_t(sh.rows));
            const auto b1 = d_b1.download(size_t(sh.rows));
            const auto fn = d_fn.download(size_t(max_n) * size_t(sh.rows));
            const auto bn = d_bn.download(size_t(max_n) * size_t(sh.rows));

            // Column 0 is bit-identical between n=1 and n=max_n.
            CHECK(std::memcmp(f1.data(), fn.data(), size_t(sh.rows) * sizeof(float)) == 0);
            CHECK(std::memcmp(b1.data(), bn.data(), size_t(sh.rows) * sizeof(__nv_bfloat16)) == 0);

            // Numerical accuracy vs FP64 reference.
            for (size_t i = 0; i < fn.size(); ++i) {
                const double tol = std::max(1e-4, std::fabs(double(ref_f[i])) * 1e-3);
                CHECK(std::fabs(double(fn[i]) - double(ref_f[i])) <= tol);
                CHECK(bfbits(bn[i]) == bfbits(__float2bfloat16_rn(fn[i])));
            }

            // Unaligned x (+1 half -> 2-byte aligned, not 16-byte aligned) fallback matches bit-for-bit on both
            // regular (k=512) and splitk4 (k=2048) reduction topologies.
            if (sh.rows == 131 || sh.cols == 2048) {
                DevBuf<__half> d_xu{size_t(sh.cols) + 1u};
                CHECK(cudaMemcpy(d_xu.p + 1, xh.data(), size_t(sh.cols) * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
                DevBuf<float> d_fu{size_t(sh.rows)};
                fr->matvec_f32(m, d_xu.p + 1, d_fu.p, 1, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                check_bits_eq(d_fu.download(size_t(sh.rows)), f1);
            }

            // matvec_ld with canary padding rows + HIP graph replay on the first shape.
            if (sh.rows == 131) {
                const int ldy = sh.rows + 13;
                const int n_ld = 7;
                DevBuf<__nv_bfloat16> d_ld{size_t(n_ld) * size_t(ldy)};
                CHECK(cudaMemset(d_ld.p, 0x5A, size_t(n_ld) * size_t(ldy) * 2u) == cudaSuccess);
                CHECK(fr->matvec_ld(m, d_x.p, d_ld.p, n_ld, ldy, nullptr));
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto got_ld = d_ld.download(size_t(n_ld) * size_t(ldy));
                for (int c = 0; c < n_ld; ++c) {
                    for (int r = 0; r < sh.rows; ++r) {
                        CHECK(bfbits(got_ld[size_t(c) * size_t(ldy) + size_t(r)]) ==
                              bfbits(bn[size_t(c) * size_t(sh.rows) + size_t(r)]));
                    }
                    for (int r = sh.rows; r < ldy; ++r) {
                        CHECK(bfbits(got_ld[size_t(c) * size_t(ldy) + size_t(r)]) == 0x5A5Au);
                    }
                }

                // HIP Graph capture + poisoned replay.
                ScopedStream st;
                DevBuf<__nv_bfloat16> d_g{size_t(n_ld) * size_t(sh.rows)};
                cudaGraph_t gr = capture_graph(st.s, [&] {
                    fr->matvec(m, d_x.p, d_g.p, n_ld, st.s);
                });
                GraphExec gx(instantiate_graph(gr));
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK(cudaMemsetAsync(d_g.p, 0x5A, size_t(n_ld) * size_t(sh.rows) * 2u, st.s) == cudaSuccess);
                    CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                    CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                    const auto gg = d_g.download(size_t(n_ld) * size_t(sh.rows));
                    CHECK(std::memcmp(gg.data(), bn.data(), gg.size() * 2u) == 0);
                }

                // Refusal checks.
                expect_throw<std::invalid_argument>([&] { fr->matvec(m, d_x.p, d_b1.p, 0, nullptr); });
                expect_throw<std::invalid_argument>([&] { (void) fr->matvec_ld(m, d_x.p, d_b1.p, 1, sh.rows - 1, nullptr); });
            }
        }
    }
    std::fprintf(stderr, "kquant-hip: dense matvec + invariance + splitk4 + cliff + ldy + graph OK\n");
}

void test_expert_matvec_and_dedup(const FmtSpec & sp, Rng & rng) {
    const WeightFormat * fl = weight_format(sp.gguf_type);
    const WeightFormat * fr = weight_format(sp.engine_id);
    const int E = 6, rows = 67, topk = 3, n_tok = 9;
    const int total = n_tok * topk;
    const uint16_t kCanary = 0x5A5Au;

    // Exercise all three sub-wave widths: kW = 8 (256), kW = 16 (1024), kW = 32 (2560).
    for (int k : {256, 1024, 2560}) {
        OwnedPool pool;
        std::vector<float> ref_a, ref_b;
        const auto raw_a = make_raw_blocks(sp, rng, E * rows, k, &ref_a);
        const auto raw_b = make_raw_blocks(sp, rng, E * rows, k, &ref_b);
        const Mat ma = fl->load(raw_a, E * rows, k, pool.uploader(), nullptr);
        const Mat mb = fl->load(raw_b, E * rows, k, pool.uploader(), nullptr);

        const auto xh_shared = rand_f16_vec(rng, size_t(n_tok) * size_t(k), 0.18f);
        const auto xh_per_exp = rand_f16_vec(rng, size_t(total) * size_t(k), 0.18f);
        DevBuf<__half> d_xs{xh_shared.size()}, d_xp{xh_per_exp.size()};
        d_xs.upload(xh_shared);
        d_xp.upload(xh_per_exp);

        // Route table covering exact nc = 8, 5, 3, 2, 1, 2 in dedup + negative (-1, -7) & OOB (E) skipped slots.
        std::vector<int> ids(size_t(total), -1);
        for (int i = 0; i < 8; ++i) ids[size_t(i)] = 0;         // nc = 8
        for (int i = 8; i < 13; ++i) ids[size_t(i)] = 1;        // nc = 5
        for (int i = 13; i < 16; ++i) ids[size_t(i)] = 2;       // nc = 3
        ids[16] = 3; ids[17] = 3;                               // nc = 2
        ids[18] = 4;                                            // nc = 1 (singleton fast path)
        ids[19] = -1;                                           // skipped negative
        ids[20] = E;                                            // skipped OOB
        ids[21] = 5; ids[22] = 5;                               // nc = 2
        ids[23] = -7; ids[24] = -1; ids[25] = E + 1; ids[26] = -2;
        DevBuf<int> d_ids{ids.size()};
        d_ids.upload(ids);

        auto build_dmap = [&](const std::vector<int> & route_ids, int pad_to_groups) {
            std::vector<int> dmap;
            int ng = 0;
            for (int e = 0; e < E; ++e) {
                std::vector<int> slots;
                for (int a = 0; a < total; ++a) if (route_ids[size_t(a)] == e) slots.push_back(a);
                for (size_t off = 0; off < slots.size(); off += size_t(tqllm_cuda::kDedupCols)) {
                    const int nc = int(std::min<size_t>(size_t(tqllm_cuda::kDedupCols), slots.size() - off));
                    std::vector<int> rec(size_t(tqllm_cuda::kDedupStride), 0);
                    rec[0] = e;
                    rec[1] = nc;
                    for (int c = 0; c < nc; ++c) {
                        const int a = slots[off + size_t(c)];
                        rec[size_t(2 + c)] = a / topk;
                        rec[size_t(2 + tqllm_cuda::kDedupCols + c)] = a;
                    }
                    dmap.insert(dmap.end(), rec.begin(), rec.end());
                    ++ng;
                }
            }
            if (pad_to_groups > 0) {
                CHECK(ng <= pad_to_groups);
                for (; ng < pad_to_groups; ++ng) {
                    std::vector<int> rec(size_t(tqllm_cuda::kDedupStride), 0);
                    rec[0] = -1;
                    dmap.insert(dmap.end(), rec.begin(), rec.end());
                }
            }
            return std::make_pair(std::move(dmap), ng);
        };
        auto [dmap_gu, n_groups] = build_dmap(ids, 0);
        // Append skip records (nc = 0, nc = -3, e = -1, e = E) + malformed negative in_row/out_row records across both chunks (nc = 6).
        for (auto [se, snc] : std::vector<std::pair<int, int>>{{0, 0}, {0, -3}, {-1, 2}, {E, 1}}) {
            std::vector<int> rec(size_t(tqllm_cuda::kDedupStride), 0);
            rec[0] = se;
            rec[1] = snc;
            dmap_gu.insert(dmap_gu.end(), rec.begin(), rec.end());
            ++n_groups;
        }
        {
            std::vector<int> rec(size_t(tqllm_cuda::kDedupStride), -1);
            rec[0] = 0;
            rec[1] = 6;
            // Every lane has either in_row < 0 or out_row < 0 across chunks [0..3] and [4..5]; must not write to canary slots 19/20.
            rec[2 + 0] = -1; rec[2 + tqllm_cuda::kDedupCols + 0] = 19;
            rec[2 + 1] = 0;  rec[2 + tqllm_cuda::kDedupCols + 1] = -1;
            rec[2 + 4] = -1; rec[2 + tqllm_cuda::kDedupCols + 4] = 20;
            rec[2 + 5] = 1;  rec[2 + tqllm_cuda::kDedupCols + 5] = -1;
            dmap_gu.insert(dmap_gu.end(), rec.begin(), rec.end());
            ++n_groups;
        }
        DevBuf<int> d_dmap{dmap_gu.size()};
        d_dmap.upload(dmap_gu);

        const size_t y_elems = size_t(total) * size_t(rows);
        DevBuf<__nv_bfloat16> d_ya{y_elems}, d_yb{y_elems}, d_y2a{y_elems}, d_y2b{y_elems};
        DevBuf<__nv_bfloat16> d_da{y_elems}, d_db{y_elems}, d_d2a{y_elems}, d_d2b{y_elems}, d_yp{y_elems};
        DevBuf<__half> d_sw{y_elems}, d_dsw{y_elems};
        for (auto * p : {&d_ya, &d_yb, &d_y2a, &d_y2b, &d_da, &d_db, &d_d2a, &d_d2b, &d_yp}) {
            CHECK(cudaMemset(p->p, 0x5A, y_elems * 2u) == cudaSuccess);
        }
        CHECK(cudaMemset(d_sw.p, 0x5A, y_elems * 2u) == cudaSuccess);
        CHECK(cudaMemset(d_dsw.p, 0x5A, y_elems * 2u) == cudaSuccess);

        fr->expert_matvec(ma, d_xs.p, d_ya.p, rows, d_ids.p, n_tok, topk, false, nullptr);
        fr->expert_matvec(mb, d_xs.p, d_yb.p, rows, d_ids.p, n_tok, topk, false, nullptr);
        fr->expert_matvec(ma, d_xp.p, d_yp.p, rows, d_ids.p, n_tok, topk, true, nullptr);
        fr->expert_matvec2(ma, mb, d_xs.p, d_y2a.p, d_y2b.p, rows, d_ids.p, n_tok, topk, nullptr);
        fr->expert_matvec2_swiglu(ma, mb, d_xs.p, d_sw.p, rows, d_ids.p, n_tok, topk, nullptr);
        fr->expert_matvec_dedup(ma, d_xs.p, d_da.p, rows, d_dmap.p, n_groups, nullptr);
        fr->expert_matvec_dedup(mb, d_xs.p, d_db.p, rows, d_dmap.p, n_groups, nullptr);
        fr->expert_matvec_dedup2(ma, mb, d_xs.p, d_d2a.p, d_d2b.p, rows, d_dmap.p, n_groups, nullptr);
        fr->expert_matvec_dedup2_swiglu(ma, mb, d_xs.p, d_dsw.p, rows, d_dmap.p, n_groups, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto ya = d_ya.download(y_elems);
        const auto yb = d_yb.download(y_elems);
        const auto yp = d_yp.download(y_elems);
        const auto sw = d_sw.download(y_elems);
        const auto dsw = d_dsw.download(y_elems);

        // Exact bit-identity across single, paired, and dedup variants.
        check_bits_eq(ya, d_y2a.download(y_elems));
        check_bits_eq(yb, d_y2b.download(y_elems));
        check_bits_eq(ya, d_da.download(y_elems));
        check_bits_eq(yb, d_db.download(y_elems));
        check_bits_eq(ya, d_d2a.download(y_elems));
        check_bits_eq(yb, d_d2b.download(y_elems));
        for (size_t i = 0; i < y_elems; ++i) check_f16_equal_zero_tolerant(hbits(sw[i]), hbits(dsw[i]));

        // Verify active slots vs host FP64 reference and skipped slots keep canary.
        for (int a = 0; a < total; ++a) {
            const int e = ids[size_t(a)];
            if (e < 0 || e >= E) {
                for (int r = 0; r < rows; ++r) {
                    const size_t idx = size_t(a) * size_t(rows) + size_t(r);
                    CHECK(bfbits(ya[idx]) == kCanary && bfbits(yp[idx]) == kCanary && hbits(sw[idx]) == kCanary);
                }
                continue;
            }
            const int xs_row = a / topk;
            for (int r = 0; r < rows; ++r) {
                const size_t w_off = (size_t(e) * size_t(rows) + size_t(r)) * size_t(k);
                const double acc_a = dot_f64_row(&ref_a[w_off], &xh_shared[size_t(xs_row) * size_t(k)], k);
                const double acc_b = dot_f64_row(&ref_b[w_off], &xh_shared[size_t(xs_row) * size_t(k)], k);
                const double acc_p = dot_f64_row(&ref_a[w_off], &xh_per_exp[size_t(a) * size_t(k)], k);
                const size_t idx = size_t(a) * size_t(rows) + size_t(r);
                check_bf16_near(__bfloat162float(ya[idx]), round_bf16(float(acc_a)));
                check_bf16_near(__bfloat162float(yb[idx]), round_bf16(float(acc_b)));
                check_bf16_near(__bfloat162float(yp[idx]), round_bf16(float(acc_p)));
                const float want_sw = host_swiglu_bf16_f32(__bfloat162float(ya[idx]), __bfloat162float(yb[idx]));
                CHECK(f16_ulp(hbits(sw[idx]), hbits(__float2half_rn(want_sw))) <= 1);
            }
        }

        // Dynamic HIP graph capture + replay with mutated ids AND mutated dmap on k == 1024.
        if (k == 1024) {
            ScopedStream st;
            DevBuf<int> d_gids{ids.size()}, d_gdmap{dmap_gu.size()};
            d_gids.upload(ids);
            d_gdmap.upload(dmap_gu);
            DevBuf<__nv_bfloat16> d_ga{y_elems}, d_gb{y_elems}, d_gda{y_elems};
            DevBuf<__half> d_gsw{y_elems}, d_gdsw{y_elems};
            cudaGraph_t gr = capture_graph(st.s, [&] {
                fr->expert_matvec2(ma, mb, d_xs.p, d_ga.p, d_gb.p, rows, d_gids.p, n_tok, topk, st.s);
                fr->expert_matvec2_swiglu(ma, mb, d_xs.p, d_gsw.p, rows, d_gids.p, n_tok, topk, st.s);
                fr->expert_matvec_dedup(ma, d_xs.p, d_gda.p, rows, d_gdmap.p, n_groups, st.s);
                fr->expert_matvec_dedup2_swiglu(ma, mb, d_xs.p, d_gdsw.p, rows, d_gdmap.p, n_groups, st.s);
            });
            GraphExec gx(instantiate_graph(gr));

            // Replay #1 matches captured baseline.
            for (auto * p : {&d_ga, &d_gb, &d_gda}) CHECK(cudaMemsetAsync(p->p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
            for (auto * p : {&d_gsw, &d_gdsw}) CHECK(cudaMemsetAsync(p->p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
            CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
            CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
            check_bits_eq(d_ga.download(y_elems), ya);
            check_bits_eq(d_gb.download(y_elems), yb);
            check_bits_eq(d_gda.download(y_elems), ya);
            check_bits_eq(d_gsw.download(y_elems), sw);
            check_bits_eq(d_gdsw.download(y_elems), dsw);

            // Replay #2 mutates both d_gids and d_gdmap dynamically.
            std::vector<int> ids2 = ids;
            ids2[0] = 3;
            ids2[18] = 5;
            auto [dmap2, g2] = build_dmap(ids2, n_groups);
            CHECK(g2 == n_groups);
            d_gids.upload(ids2);
            d_gdmap.upload(dmap2);
            for (auto * p : {&d_ga, &d_gb, &d_gda}) CHECK(cudaMemsetAsync(p->p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
            for (auto * p : {&d_gsw, &d_gdsw}) CHECK(cudaMemsetAsync(p->p, 0x5A, y_elems * 2u, st.s) == cudaSuccess);
            CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
            CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);

            // Compare mutated replay against fresh uncaptured launches.
            DevBuf<__nv_bfloat16> d_ref2{y_elems};
            DevBuf<__half> d_sw2{y_elems};
            CHECK(cudaMemset(d_ref2.p, 0x5A, y_elems * 2u) == cudaSuccess);
            CHECK(cudaMemset(d_sw2.p, 0x5A, y_elems * 2u) == cudaSuccess);
            fr->expert_matvec(ma, d_xs.p, d_ref2.p, rows, d_gids.p, n_tok, topk, false, nullptr);
            fr->expert_matvec2_swiglu(ma, mb, d_xs.p, d_sw2.p, rows, d_gids.p, n_tok, topk, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto ref2 = d_ref2.download(y_elems);
            const auto sw2 = d_sw2.download(y_elems);
            check_bits_eq(d_ga.download(y_elems), ref2);
            check_bits_eq(d_gda.download(y_elems), ref2);
            check_bits_eq(d_gsw.download(y_elems), sw2);
            const auto gdsw2 = d_gdsw.download(y_elems);
            for (size_t i = 0; i < y_elems; ++i) check_f16_equal_zero_tolerant(hbits(gdsw2[i]), hbits(sw2[i]));

            // Malformed negative in_row / out_row canary check across nc = 1, 2, 4 + rec[1] > kDedupCols clamping.
            {
                std::vector<int> bad_dmap(size_t(4) * size_t(tqllm_cuda::kDedupStride), -1);
                // Group 0: nc=1 with negative in_row -> skipped, canary preserved.
                bad_dmap[0] = 0; bad_dmap[1] = 1; bad_dmap[2] = -1; bad_dmap[2 + tqllm_cuda::kDedupCols] = 0;
                // Group 1: nc=2 with col0 valid (out=1) and col1 negative out_row -> col0 computed, slot 2 untouched.
                int * r1 = bad_dmap.data() + size_t(tqllm_cuda::kDedupStride);
                r1[0] = 1; r1[1] = 2; r1[2] = 0; r1[3] = 1;
                r1[2 + tqllm_cuda::kDedupCols] = 1; r1[3 + tqllm_cuda::kDedupCols] = -1;
                // Group 2: nc=4 (LDS path) with col0 negative in_row, col1 valid (out=3), col2 negative out_row, col3 valid (out=4).
                int * r2 = bad_dmap.data() + 2u * size_t(tqllm_cuda::kDedupStride);
                r2[0] = 2; r2[1] = 4;
                r2[2] = -1; r2[3] = 2; r2[4] = 3; r2[5] = 4;
                r2[2 + tqllm_cuda::kDedupCols] = 2; r2[3 + tqllm_cuda::kDedupCols] = 3;
                r2[4 + tqllm_cuda::kDedupCols] = -2; r2[5 + tqllm_cuda::kDedupCols] = 4;
                // Group 3: rec[1] = kDedupCols + 3 (clamped to kDedupCols) with 1 valid col (out=5), rest negative.
                int * r3 = bad_dmap.data() + 3u * size_t(tqllm_cuda::kDedupStride);
                r3[0] = 3; r3[1] = tqllm_cuda::kDedupCols + 3;
                r3[2] = 1; r3[2 + tqllm_cuda::kDedupCols] = 5;

                DevBuf<int> d_bad{bad_dmap.size()};
                d_bad.upload(bad_dmap);
                const size_t n_slots = 6u;
                DevBuf<__nv_bfloat16> d_bd1{n_slots * size_t(rows)}, d_bd2a{n_slots * size_t(rows)}, d_bd2b{n_slots * size_t(rows)};
                DevBuf<__half> d_bdsw{n_slots * size_t(rows)};
                for (auto * p : {&d_bd1, &d_bd2a, &d_bd2b}) CHECK(cudaMemset(p->p, 0x5A, n_slots * size_t(rows) * 2u) == cudaSuccess);
                CHECK(cudaMemset(d_bdsw.p, 0x5A, n_slots * size_t(rows) * 2u) == cudaSuccess);
                fr->expert_matvec_dedup(ma, d_xs.p, d_bd1.p, rows, d_bad.p, 4, nullptr);
                fr->expert_matvec_dedup2(ma, mb, d_xs.p, d_bd2a.p, d_bd2b.p, rows, d_bad.p, 4, nullptr);
                fr->expert_matvec_dedup2_swiglu(ma, mb, d_xs.p, d_bdsw.p, rows, d_bad.p, 4, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto bd1 = d_bd1.download(n_slots * size_t(rows));
                const auto bd2a = d_bd2a.download(n_slots * size_t(rows));
                const auto bdsw = d_bdsw.download(n_slots * size_t(rows));
                check_bits_eq(bd1, bd2a);
                // Slots 0 and 2 were skipped -> canary preserved.
                for (int sl : {0, 2}) {
                    for (int r = 0; r < rows; ++r) {
                        CHECK(bfbits(bd1[size_t(sl) * size_t(rows) + size_t(r)]) == kCanary);
                        CHECK(hbits(bdsw[size_t(sl) * size_t(rows) + size_t(r)]) == kCanary);
                    }
                }
                // Valid slots (1->e1/x0, 3->e2/x2, 4->e2/x4, 5->e3/x1) match host reference.
                const std::pair<int, std::pair<int, int>> valid_slots[4] = {
                    {1, {1, 0}}, {3, {2, 2}}, {4, {2, 4}}, {5, {3, 1}}
                };
                for (auto [sl, ex] : valid_slots) {
                    const auto [e_v, x_v] = ex;
                    for (int r = 0; r < rows; ++r) {
                        const size_t w_off = (size_t(e_v) * size_t(rows) + size_t(r)) * size_t(k);
                        const double acc_a = dot_f64_row(&ref_a[w_off], &xh_shared[size_t(x_v) * size_t(k)], k);
                        check_bf16_near(__bfloat162float(bd1[size_t(sl) * size_t(rows) + size_t(r)]), round_bf16(float(acc_a)));
                    }
                }
            }

            // Multi-pass dedup grid-stride (groups > 128) with nc = 4 on pass 2 (exercises LDS s_acc reuse).
            const int g_many = tqllm_cuda::kDedupGridGroups + 5;
            std::vector<int> dmap_many(size_t(g_many) * size_t(tqllm_cuda::kDedupStride), 0);
            for (int gi = 0; gi < g_many; ++gi) {
                int * rec = dmap_many.data() + size_t(gi) * size_t(tqllm_cuda::kDedupStride);
                if (gi == 0 || gi == tqllm_cuda::kDedupGridGroups) {
                    rec[0] = (gi == 0) ? 1 : 2;
                    rec[1] = 4;
                    for (int c = 0; c < 4; ++c) {
                        rec[2 + c] = c;
                        rec[2 + tqllm_cuda::kDedupCols + c] = (gi == 0) ? c : (4 + c);
                    }
                } else {
                    rec[0] = -1;
                }
            }
            DevBuf<int> d_dm{dmap_many.size()};
            d_dm.upload(dmap_many);
            DevBuf<__nv_bfloat16> d_ym{size_t(8) * size_t(rows)};
            CHECK(cudaMemset(d_ym.p, 0x5A, size_t(8) * size_t(rows) * 2u) == cudaSuccess);
            fr->expert_matvec_dedup(ma, d_xs.p, d_ym.p, rows, d_dm.p, g_many, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto ym = d_ym.download(size_t(8) * size_t(rows));
            for (int slot = 0; slot < 8; ++slot) {
                const int e = (slot < 4) ? 1 : 2;
                const int xs_r = slot & 3;
                for (int r = 0; r < rows; ++r) {
                    const size_t w_off = (size_t(e) * size_t(rows) + size_t(r)) * size_t(k);
                    const double acc = dot_f64_row(&ref_a[w_off], &xh_shared[size_t(xs_r) * size_t(k)], k);
                    check_bf16_near(__bfloat162float(ym[size_t(slot) * size_t(rows) + size_t(r)]), round_bf16(float(acc)));
                }
            }

            // Refusal checks: misaligned w/x/aux, mismatched banks, n*topk>65535, groups<=0.
            Mat ma_bad_p = ma;
            ma_bad_p.p = static_cast<const uint8_t *>(ma.p) + 1;
            expect_throw<std::invalid_argument>([&] {
                fr->expert_matvec(ma_bad_p, d_xs.p, d_ya.p, rows, d_ids.p, n_tok, topk, false, nullptr);
            });
            Mat ma_bad_a = ma;
            ma_bad_a.aux = static_cast<const uint8_t *>(ma.aux) + 1;
            expect_throw<std::invalid_argument>([&] {
                fr->expert_matvec(ma_bad_a, d_xs.p, d_ya.p, rows, d_ids.p, n_tok, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                fr->expert_matvec(ma, d_xs.p + 1, d_ya.p, rows, d_ids.p, n_tok, topk, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                fr->expert_matvec(ma, d_xs.p, d_ya.p, rows, d_ids.p, 32768, 2, false, nullptr);
            });
            expect_throw<std::invalid_argument>([&] {
                fr->expert_matvec_dedup(ma, d_xs.p, d_da.p, rows, d_dmap.p, 0, nullptr);
            });
            Mat mb_short = mb;
            mb_short.rows = rows * (E - 1);
            CHECK(!fr->can_expert_matvec2(ma, mb_short, rows));
            expect_throw<std::invalid_argument>([&] {
                fr->expert_matvec2(ma, mb_short, d_xs.p, d_y2a.p, d_y2b.p, rows, d_ids.p, n_tok, topk, nullptr);
            });
        }
    }
}

void test_expert_gemm(const FmtSpec & sp, Rng & rng) {
    const WeightFormat * fl = weight_format(sp.gguf_type);
    const WeightFormat * fr = weight_format(sp.engine_id);
    const int E = 8, rows = 141, k = 512, topk = 2;
    // Include negative count (e=0 -> -3 -> skipped) and count > capacity (e=7 -> 80 clipped to cap=72).
    const std::vector<int> h_counts = {-3, 1, 15, 16, 17, 63, 64, 80};
    const int cap = 72;
    int total_asg = 0;
    for (int c : h_counts) total_asg += std::max(0, std::min(c, cap));
    const int out_rows = total_asg + 6;
    std::vector<int> h_groups(size_t(E) * size_t(cap), -1);
    int cur = 0;
    for (int e = 0; e < E; ++e) {
        const int eff = std::max(0, std::min(h_counts[size_t(e)], cap));
        for (int j = 0; j < eff; ++j) {
            h_groups[size_t(e) * size_t(cap) + size_t(j)] = (e == 5 && j == 3) ? -1 : cur++;
        }
    }

    OwnedPool pool;
    std::vector<float> ref_g, ref_u;
    const auto raw_g = make_raw_blocks(sp, rng, E * rows, k, &ref_g);
    const auto raw_u = make_raw_blocks(sp, rng, E * rows, k, &ref_u);
    const Mat mg = fl->load(raw_g, E * rows, k, pool.uploader(), nullptr);
    const Mat mu = fl->load(raw_u, E * rows, k, pool.uploader(), nullptr);

    const auto xh = rand_f16_vec(rng, size_t(total_asg) * size_t(k), 0.15f);
    DevBuf<__half> d_x{xh.size()};
    d_x.upload(xh);
    DevBuf<int> d_cnt{h_counts.size()}, d_grp{h_groups.size()};
    d_cnt.upload(h_counts);
    d_grp.upload(h_groups);

    const size_t y_elems = size_t(out_rows) * size_t(rows);
    DevBuf<__nv_bfloat16> d_ydev{y_elems}, d_yhost{y_elems}, d_yu{y_elems};
    DevBuf<__half> d_yact{y_elems}, d_yact_dev{y_elems}, d_ygu{y_elems};
    const uint16_t kCanary = 0x5A5Au;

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
        CHECK(fr->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, E, topk, per_exp, nullptr));
        CHECK(fr->expert_gemm_with_host_counts(mg, d_x.p, d_yhost.p, rows, host_dev_cnt, h_counts.data(),
                                               d_grp.p, cap, E, topk, per_exp, nullptr));
        CHECK(fr->expert_gemm_clamped_relu_sqr_h(mg, d_x.p, d_yact.p, rows, clamp, host_dev_cnt,
                                                 h_counts.data(), d_grp.p, cap, E, topk, per_exp, nullptr));
        CHECK(fr->expert_gemm_clamped_relu_sqr_h(mg, d_x.p, d_yact_dev.p, rows, clamp, d_cnt.p,
                                                 nullptr, d_grp.p, cap, E, topk, per_exp, nullptr));
        if (!per_exp) {
            CHECK(fr->expert_gemm(mu, d_x.p, d_yu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, false, nullptr));
            CHECK(fr->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr));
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

        std::vector<uint8_t> written(size_t(out_rows), 0u);
        for (int e = 0; e < E; ++e) {
            const int eff = std::max(0, std::min(h_counts[size_t(e)], cap));
            for (int j = 0; j < eff; ++j) {
                const int a = h_groups[size_t(e) * size_t(cap) + size_t(j)];
                if (a < 0) continue;
                written[size_t(a)] = 1u;
                const int xr = per_exp ? a : (a / topk);
                for (int r = 0; r < rows; ++r) {
                    const size_t w_off = (size_t(e) * size_t(rows) + size_t(r)) * size_t(k);
                    const double acc = dot_f64_row(&ref_g[w_off], &xh[size_t(xr) * size_t(k)], k);
                    const size_t y_idx = size_t(a) * size_t(rows) + size_t(r);
                    const float gy = __bfloat162float(ydev[y_idx]);
                    check_bf16_near(gy, round_bf16(float(acc)));
                    if (clamp <= 0.0f) {
                        CHECK(hbits(yact[y_idx]) == hbits(__float2half_rn(gy > 0.0f ? gy * gy : 0.0f)));
                    } else {
                        const float ract = (gy > 0.0f) ? std::pow(clamp * std::tanh(gy / clamp), 2.0f) : 0.0f;
                        check_f16_near(__half2float(yact[y_idx]), ract);
                    }
                    if (!per_exp) {
                        const float sw_ref = host_swiglu_bf16_f32(gy, __bfloat162float(yu[y_idx]));
                        CHECK(f16_ulp(hbits(ygu[y_idx]), hbits(__float2half_rn(sw_ref))) <= 1);
                    }
                }
            }
        }
        for (int a = 0; a < out_rows; ++a) {
            if (written[size_t(a)]) continue;
            for (int r = 0; r < rows; ++r) {
                const size_t y_idx = size_t(a) * size_t(rows) + size_t(r);
                CHECK(bfbits(ydev[y_idx]) == kCanary && hbits(yact[y_idx]) == kCanary);
                if (!per_exp) CHECK(hbits(ygu[y_idx]) == kCanary);
            }
        }

        // Dynamic HIP graph capture + count mutation replay.
        if (!per_exp) {
            ScopedStream st;
            DevBuf<int> d_gcnt{h_counts.size()};
            d_gcnt.upload(h_counts);
            DevBuf<__nv_bfloat16> d_gg{y_elems};
            DevBuf<__half> d_ga{y_elems}, d_ggu{y_elems};
            cudaGraph_t gr = capture_graph(st.s, [&] {
                CHECK(fr->expert_gemm(mg, d_x.p, d_gg.p, rows, d_gcnt.p, d_grp.p, cap, E, topk, false, st.s));
                CHECK(fr->expert_gemm_clamped_relu_sqr_h(mg, d_x.p, d_ga.p, rows, clamp, d_gcnt.p, nullptr,
                                                         d_grp.p, cap, E, topk, false, st.s));
                CHECK(fr->expert_gemm_gateup(mg, mu, d_x.p, d_ggu.p, rows, d_gcnt.p, d_grp.p, cap, E, topk, st.s));
            });
            GraphExec gx(instantiate_graph(gr));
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
            const int a1 = h_groups[size_t(1) * size_t(cap)];
            const int a7 = h_groups[size_t(7) * size_t(cap)];
            for (int r = 0; r < rows; ++r) {
                const size_t i1 = size_t(a1) * size_t(rows) + size_t(r);
                CHECK(bfbits(gg2[i1]) == kCanary && hbits(ga2[i1]) == kCanary && hbits(ggu2[i1]) == kCanary);
                const size_t i7 = size_t(a7) * size_t(rows) + size_t(r);
                CHECK(bfbits(gg2[i7]) == bfbits(ydev[i7]) && hbits(ga2[i7]) == hbits(yact[i7]) &&
                      hbits(ggu2[i7]) == hbits(ygu[i7]));
            }
        }
    }

    // Zero experts / capacity are no-ops; invalid shapes, negative args, and mismatched/misaligned banks throw.
    CHECK(fr->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, 0, E, topk, false, nullptr));
    CHECK(fr->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, 0, topk, false, nullptr));
    CHECK(fr->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, 0, E, topk, nullptr));
    expect_throw<std::invalid_argument>([&] {
        (void) fr->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, -1, topk, false, nullptr);
    });
    expect_throw<std::invalid_argument>([&] {
        (void) fr->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, -1, E, topk, false, nullptr);
    });
    expect_throw<std::invalid_argument>([&] {
        (void) fr->expert_gemm(mg, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, E + 1, topk, false, nullptr);
    });
    expect_throw<std::invalid_argument>([&] {
        (void) fr->expert_gemm_with_host_counts(mg, d_x.p, d_ydev.p, rows, nullptr, nullptr, d_grp.p, cap, E, topk, false, nullptr);
    });
    Mat mu_diff = mu;
    mu_diff.rows = rows;
    CHECK(!fr->expert_gemm_gateup(mg, mu_diff, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr));
    Mat mg_bad = mg;
    mg_bad.p = static_cast<const uint8_t *>(mg.p) + 1;
    expect_throw<std::invalid_argument>([&] {
        (void) fr->expert_gemm(mg_bad, d_x.p, d_ydev.p, rows, d_cnt.p, d_grp.p, cap, E, topk, false, nullptr);
    });
    expect_throw<std::invalid_argument>([&] {
        (void) fr->expert_gemm_gateup(mg_bad, mu, d_x.p, d_ygu.p, rows, d_cnt.p, d_grp.p, cap, E, topk, nullptr);
    });
}

void test_epilogue_exact_and_packed_limits() {
    // 1. Exact BF16-sensitive SwiGLU bit-identity across all 5 formats (matvec2_swiglu, dedup2_swiglu, expert_gemm_gateup).
    // Row 0: g = 1.0, u = 1 + 2^-9 -> BF16(u) = 1.0 -> FP16(0x39d9), whereas skipping BF16 gives 0x39dc.
    // Row 1: g = 1.0 + 2^-8, u = 2.0 -> BF16(g) rounds to 1.0 + 2^-7.
    // Row 2: g = -100.0 (expf(-g) = +Inf -> 0), u = 2.0 -> 0.0h.
    // Row 3: g = +20.0, u = 2.0 -> ~40.0h.
    for (const FmtSpec & sp : kAllFmts) {
        const WeightFormat * fl = weight_format(sp.gguf_type);
        const WeightFormat * fr = weight_format(sp.engine_id);
        const int rows = 4, k = 256;
        const int n_blk_row = k / sp.blk_elems;
        std::vector<char> raw_g(size_t(rows) * size_t(n_blk_row) * sp.raw_blk, 0);
        std::vector<char> raw_u(size_t(rows) * size_t(n_blk_row) * sp.raw_blk, 0);
        const float g_vals[4] = {1.0f, 1.0f + 1.0f / 256.0f, -100.0f, 20.0f};
        const float u_vals[4] = {1.0f + 1.0f / 512.0f, 2.0f, 2.0f, 2.0f};
        for (int r = 0; r < rows; ++r) {
            fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw_g.data()) + size_t(r) * size_t(n_blk_row) * sp.raw_blk, g_vals[r]);
            fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw_u.data()) + size_t(r) * size_t(n_blk_row) * sp.raw_blk, u_vals[r]);
        }
        OwnedPool pool;
        const Mat mg = fl->load(raw_g, rows, k, pool.uploader(), nullptr);
        const Mat mu = fl->load(raw_u, rows, k, pool.uploader(), nullptr);

        std::vector<__half> xh(size_t(k), __float2half_rn(0.0f));
        xh[0] = __float2half_rn(1.0f);
        DevBuf<__half> d_x{size_t(k)};
        d_x.upload(xh);

        const std::vector<int> ids = {0}, counts = {1}, groups = {0};
        std::vector<int> dmap(size_t(tqllm_cuda::kDedupStride), 0);
        dmap[0] = 0; dmap[1] = 1; dmap[2] = 0; dmap[2 + tqllm_cuda::kDedupCols] = 0;
        DevBuf<int> d_ids{1u}, d_cnt{1u}, d_grp{1u}, d_dmap{dmap.size()};
        d_ids.upload(ids); d_cnt.upload(counts); d_grp.upload(groups); d_dmap.upload(dmap);

        DevBuf<__half> d_mv{size_t(rows)}, d_dd{size_t(rows)}, d_gm{size_t(rows)};
        fr->expert_matvec2_swiglu(mg, mu, d_x.p, d_mv.p, rows, d_ids.p, 1, 1, nullptr);
        fr->expert_matvec_dedup2_swiglu(mg, mu, d_x.p, d_dd.p, rows, d_dmap.p, 1, nullptr);
        CHECK(fr->expert_gemm_gateup(mg, mu, d_x.p, d_gm.p, rows, d_cnt.p, d_grp.p, 1, 1, 1, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto mv = d_mv.download(size_t(rows));
        const auto dd = d_dd.download(size_t(rows));
        const auto gm = d_gm.download(size_t(rows));
        const uint16_t exp0 = hbits(__float2half_rn(host_swiglu_bf16_f32(g_vals[0], u_vals[0])));
        const uint16_t exp1 = hbits(__float2half_rn(host_swiglu_bf16_f32(g_vals[1], u_vals[1])));
        const uint16_t exp3 = hbits(__float2half_rn(host_swiglu_bf16_f32(g_vals[3], u_vals[3])));
        CHECK(exp0 == 0x39D9u);
        CHECK(hbits(mv[0]) == 0x39D9u && hbits(dd[0]) == 0x39D9u && hbits(gm[0]) == 0x39D9u);
        CHECK(hbits(mv[1]) == exp1 && hbits(dd[1]) == exp1 && hbits(gm[1]) == exp1);
        check_f16_equal_zero_tolerant(hbits(mv[2]), 0x0000u);
        check_f16_equal_zero_tolerant(hbits(dd[2]), 0x0000u);
        check_f16_equal_zero_tolerant(hbits(gm[2]), 0x0000u);
        CHECK(hbits(mv[3]) == exp3 && hbits(dd[3]) == exp3 && hbits(gm[3]) == exp3);
    }

    // 2. Exceptional clamped ReLU^2 epilogue (NaN, -Inf, -3.5, 0, +3.5, +500 saturation, +Inf) under clamp {16, 0, -4}
    //    across all 5 formats (affine-min K4/K5, dual-scale K6, single-scale IQ4N/IQ4L).
    for (const FmtSpec & sp : kAllFmts) {
        const WeightFormat * fl = weight_format(sp.gguf_type);
        const WeightFormat * fr = weight_format(sp.engine_id);
        const int rows = 7, k = 256;
        const int n_blk_row = k / sp.blk_elems;
        std::vector<char> raw(size_t(rows) * size_t(n_blk_row) * sp.raw_blk, 0);
        const float vals[7] = {
            std::numeric_limits<float>::quiet_NaN(),
            -std::numeric_limits<float>::infinity(),
            -3.5f, 0.0f, 3.5f, 500.0f,
            std::numeric_limits<float>::infinity()
        };
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < n_blk_row; ++b) {
                fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw.data()) +
                                    (size_t(r) * size_t(n_blk_row) + size_t(b)) * sp.raw_blk, vals[r]);
            }
        }
        OwnedPool pool;
        const Mat m = fl->load(raw, rows, k, pool.uploader(), nullptr);
        std::vector<__half> xh(size_t(k), __float2half_rn(0.0f));
        // Put 1/16 at the start of every 16-weight half-block so every scale group (including K6's 16-weight
        // sub-blocks) has nonzero dot (avoiding 0 * +Inf = NaN) while summing to exactly 1.0 * val.
        for (int h = 0; h < 16; ++h) xh[size_t(h) * 16u] = __float2half_rn(0.0625f);
        DevBuf<__half> d_x{size_t(k)};
        d_x.upload(xh);
        const std::vector<int> counts = {1}, groups = {0};
        DevBuf<int> d_cnt{1u}, d_grp{1u};
        d_cnt.upload(counts); d_grp.upload(groups);
        DevBuf<__half> d_out_dev{size_t(rows)}, d_out_host{size_t(rows)};

        for (float clamp : {16.0f, 0.0f, -4.0f}) {
            CHECK(fr->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_out_dev.p, rows, clamp, d_cnt.p, nullptr,
                                                     d_grp.p, 1, 1, 1, true, nullptr));
            CHECK(fr->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_out_host.p, rows, clamp, nullptr, counts.data(),
                                                     d_grp.p, 1, 1, 1, true, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto od = d_out_dev.download(size_t(rows));
            const auto oh = d_out_host.download(size_t(rows));
            check_bits_eq(od, oh);
            for (int r = 0; r <= 3; ++r) CHECK(hbits(od[size_t(r)]) == 0x0000u);
            const float exp4 = (clamp > 0.0f) ? std::pow(clamp * std::tanh(3.5f / clamp), 2.0f) : (3.5f * 3.5f);
            check_f16_near(__half2float(od[4]), exp4);
            if (clamp > 0.0f) CHECK(hbits(od[5]) == hbits(__float2half_rn(256.0f)));
            else CHECK(hbits(od[5]) == 0x7C00u);
            if (clamp > 0.0f) CHECK(hbits(od[6]) == hbits(__float2half_rn(256.0f)));
            else CHECK(hbits(od[6]) == 0x7C00u);
        }
    }

    // 2b. Infinite activations (+Inf) on affine-min formats (K4, K5): unfactored fallback avoids spurious -0*Inf=NaN
    //     for positive weights (m0=0, q=1 -> +Inf -> clamped 256.0h) and negative weights (s0=0, m0=1 -> -Inf -> 0.0h).
    for (int fi : {0, 1}) {
        const FmtSpec & sp = kAllFmts[fi];
        const WeightFormat * fl = weight_format(sp.gguf_type);
        const WeightFormat * fr = weight_format(sp.engine_id);
        const int rows = 2, k = 256;
        std::vector<char> raw(size_t(rows) * sp.raw_blk, 0);
        fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw.data()), 1.0f);                // s0=1, m0=0, q=1
        fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw.data()) + sp.raw_blk, -1.0f);  // s0=0, m0=1, q=0
        OwnedPool pool;
        const Mat m = fl->load(raw, rows, k, pool.uploader(), nullptr);
        std::vector<__half> xh(size_t(k), __float2half_rn(0.0f));
        xh[0] = __float2half_rn(std::numeric_limits<float>::infinity());
        DevBuf<__half> d_x{size_t(k)};
        d_x.upload(xh);

        const std::vector<int> ids = {0}, counts = {1}, groups = {0};
        std::vector<int> dmap(size_t(tqllm_cuda::kDedupStride), 0);
        dmap[0] = 0; dmap[1] = 1; dmap[2] = 0; dmap[2 + tqllm_cuda::kDedupCols] = 0;
        DevBuf<int> d_ids{1u}, d_cnt{1u}, d_grp{1u}, d_dmap{dmap.size()};
        d_ids.upload(ids); d_cnt.upload(counts); d_grp.upload(groups); d_dmap.upload(dmap);

        DevBuf<float> d_df{size_t(rows)};
        DevBuf<__nv_bfloat16> d_mv{size_t(rows)}, d_dd{size_t(rows)}, d_gm{size_t(rows)};
        DevBuf<__half> d_act{size_t(rows)}, d_sw{size_t(rows)};
        fr->matvec_f32(m, d_x.p, d_df.p, 1, nullptr);
        fr->expert_matvec(m, d_x.p, d_mv.p, rows, d_ids.p, 1, 1, false, nullptr);
        fr->expert_matvec_dedup(m, d_x.p, d_dd.p, rows, d_dmap.p, 1, nullptr);
        fr->expert_matvec2_swiglu(m, m, d_x.p, d_sw.p, rows, d_ids.p, 1, 1, nullptr);
        CHECK(fr->expert_gemm(m, d_x.p, d_gm.p, rows, d_cnt.p, d_grp.p, 1, 1, 1, false, nullptr));
        CHECK(fr->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_act.p, rows, 16.0f, d_cnt.p, nullptr,
                                                 d_grp.p, 1, 1, 1, false, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto df = d_df.download(size_t(rows));
        const auto mv = d_mv.download(size_t(rows));
        const auto dd = d_dd.download(size_t(rows));
        const auto gm = d_gm.download(size_t(rows));
        const auto act = d_act.download(size_t(rows));
        const auto sw = d_sw.download(size_t(rows));
        CHECK(std::isinf(df[0]) && df[0] > 0.0f && std::isinf(df[1]) && df[1] < 0.0f);
        CHECK(bfbits(mv[0]) == 0x7F80u && bfbits(mv[1]) == 0xFF80u);
        check_bits_eq(mv, dd);
        check_bits_eq(mv, gm);
        CHECK(hbits(act[0]) == hbits(__float2half_rn(256.0f)) && hbits(act[1]) == 0x0000u);
        CHECK(hbits(sw[0]) == 0x7C00u);  // (+Inf / (1 + 0)) * (+Inf) = +Inf
    }

    // 3. Multi-flush (>768 host tiles), packed maxima (e=16383, j0=262143), >65535 grid-stride (distinct weights/banks),
    //    and oversized capacity=262145 fallback/refusal (using IQ4L with k=32 for minimal memory).
    {
        const FmtSpec & sp = kAllFmts[4];  // IQ4_NL -> IQ4L (k = 32)
        const WeightFormat * fl = weight_format(sp.gguf_type);
        const WeightFormat * fr = weight_format(sp.engine_id);
        OwnedPool pool;

        // (a) Multi-flush: 800 experts x 1 assignment (>768 KqPackedTileBatch::kMax).
        {
            const int mE = 800, mRows = 4, mK = 32, mCap = 1;
            std::vector<char> raw(size_t(mE) * size_t(mRows) * sp.raw_blk, 0);
            for (int e = 0; e < mE; ++e) {
                const float wv = (e == 0) ? 0.5f : (e == 767 ? 1.5f : (e == 799 ? 2.0f : 0.25f));
                for (int r = 0; r < mRows; ++r) {
                    fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw.data()) +
                                        (size_t(e) * size_t(mRows) + size_t(r)) * sp.raw_blk, wv);
                }
            }
            const Mat m = fl->load(raw, mE * mRows, mK, pool.uploader(), nullptr);
            std::vector<__half> xh(size_t(mE) * size_t(mK), __float2half_rn(0.0f));
            for (int e = 0; e < mE; ++e) xh[size_t(e) * size_t(mK)] = __float2half_rn(2.0f);
            std::vector<int> hc(size_t(mE), 1), hg(size_t(mE), 0);
            for (int e = 0; e < mE; ++e) hg[size_t(e)] = e;
            DevBuf<__half> d_x{xh.size()}, d_ya{size_t(mE) * size_t(mRows)};
            DevBuf<__nv_bfloat16> d_y{size_t(mE) * size_t(mRows)};
            DevBuf<int> d_g{hg.size()};
            d_x.upload(xh); d_g.upload(hg);
            CHECK(fr->expert_gemm_with_host_counts(m, d_x.p, d_y.p, mRows, nullptr, hc.data(), d_g.p, mCap, mE, 1, true, nullptr));
            CHECK(fr->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_ya.p, mRows, 0.0f, nullptr, hc.data(), d_g.p, mCap, mE, 1, true, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto gy = d_y.download(size_t(mE) * size_t(mRows));
            const auto ga = d_ya.download(size_t(mE) * size_t(mRows));
            CHECK(bfbits(gy[0]) == bfbits(__float2bfloat16_rn(1.0f)));
            CHECK(bfbits(gy[size_t(767) * size_t(mRows)]) == bfbits(__float2bfloat16_rn(3.0f)));
            CHECK(bfbits(gy[size_t(799) * size_t(mRows)]) == bfbits(__float2bfloat16_rn(4.0f)));
            CHECK(hbits(ga[size_t(799) * size_t(mRows)]) == hbits(__float2half_rn(16.0f)));
        }

        // (b) Packed maximum expert index (16383) and maximum assignment position (262143) + capacity 262145 fallback/refusal.
        {
            const int pE = 16384, pRows = 2, pK = 32;
            std::vector<char> raw(size_t(pE) * size_t(pRows) * sp.raw_blk, 0);
            fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw.data()) + size_t(16383) * size_t(pRows) * sp.raw_blk, 1.5f);
            const Mat m = fl->load(raw, pE * pRows, pK, pool.uploader(), nullptr);
            std::vector<__half> xh(2u * size_t(pK), __float2half_rn(0.0f));
            xh[0] = __float2half_rn(2.0f);
            xh[size_t(pK)] = __float2half_rn(4.0f);
            std::vector<int> hc(size_t(pE), 0), hg(size_t(pE), -1);
            hc[16383] = 1;
            hg[16383] = 0;
            DevBuf<__half> d_x{xh.size()};
            DevBuf<__nv_bfloat16> d_y{size_t(pRows)};
            DevBuf<int> d_g{hg.size()};
            d_x.upload(xh); d_g.upload(hg);
            CHECK(fr->expert_gemm_with_host_counts(m, d_x.p, d_y.p, pRows, nullptr, hc.data(), d_g.p, 1, pE, 1, false, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(bfbits(d_y.download(size_t(pRows))[0]) == bfbits(__float2bfloat16_rn(3.0f)));

            // Capacity = 262144 (max packed) and 262145 (fallback with device counts, throw with counts == nullptr).
            // Assign distinct output slots (0 for index 262143, 1 for index 262144) so there is zero write race and
            // both the packed tail and oversized tail tiles are independently verified.
            const int cE = 1, cCapMax = 262144, cCapOver = 262145;
            std::vector<char> raw1(size_t(pRows) * sp.raw_blk, 0);
            fill_constant_block(sp, reinterpret_cast<uint8_t *>(raw1.data()), 1.25f);
            const Mat m1 = fl->load(raw1, pRows, pK, pool.uploader(), nullptr);
            std::vector<int> hg_big(size_t(cCapOver), -1);
            hg_big[262143] = 0;
            hg_big[262144] = 1;
            DevBuf<int> d_gb{hg_big.size()}, d_cb{1u};
            d_gb.upload(hg_big);
            const std::vector<int> hc_max = {cCapMax}, hc_over = {cCapOver};
            d_cb.upload(hc_over);
            DevBuf<__nv_bfloat16> d_y2{2u * size_t(pRows)};
            CHECK(cudaMemset(d_y2.p, 0x5A, 2u * size_t(pRows) * 2u) == cudaSuccess);
            CHECK(fr->expert_gemm_with_host_counts(m1, d_x.p, d_y2.p, pRows, nullptr, hc_max.data(),
                                                   d_gb.p, cCapMax, cE, 1, false, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto gy_max = d_y2.download(2u * size_t(pRows));
            CHECK(bfbits(gy_max[0]) == bfbits(__float2bfloat16_rn(2.5f)));
            CHECK(bfbits(gy_max[size_t(pRows)]) == 0x5A5Au);
            expect_throw<std::invalid_argument>([&] {
                (void) fr->expert_gemm_with_host_counts(m1, d_x.p, d_y2.p, pRows, nullptr, hc_over.data(),
                                                        d_gb.p, cCapOver, cE, 1, false, nullptr);
            });
            CHECK(cudaMemset(d_y2.p, 0x5A, 2u * size_t(pRows) * 2u) == cudaSuccess);
            CHECK(fr->expert_gemm_with_host_counts(m1, d_x.p, d_y2.p, pRows, d_cb.p, hc_over.data(),
                                                   d_gb.p, cCapOver, cE, 1, false, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto gy_over = d_y2.download(2u * size_t(pRows));
            CHECK(bfbits(gy_over[0]) == bfbits(__float2bfloat16_rn(2.5f)));
            CHECK(bfbits(gy_over[size_t(pRows)]) == bfbits(__float2bfloat16_rn(5.0f)));
        }

        // (c) Grid-stride > 65535 experts with 18 rows (>16 -> 2 waves), k = 64 (nb = 2 -> inner K-barrier),
        //     distinct effective weights on pass 1 vs pass 2, and distinct gate/up banks.
        {
            const int gE = 65536, gRows = 18, gK = 64, gCap = 1;
            const int n_blk_row = gK / sp.blk_elems;
            std::vector<char> raw_g(size_t(gE) * size_t(gRows) * size_t(n_blk_row) * sp.raw_blk, 0);
            std::vector<char> raw_u(size_t(gE) * size_t(gRows) * size_t(n_blk_row) * sp.raw_blk, 0);
            auto set_exp = [&](std::vector<char> & buf, int e, float v0, float v1) {
                for (int r = 0; r < gRows; ++r) {
                    uint8_t * dst = reinterpret_cast<uint8_t *>(buf.data()) +
                                    (size_t(e) * size_t(gRows) + size_t(r)) * size_t(n_blk_row) * sp.raw_blk;
                    fill_constant_block(sp, dst, v0);
                    fill_constant_block(sp, dst + sp.raw_blk, v1);
                }
            };
            set_exp(raw_g, 0, 0.5f, 0.25f);       // sum = 0.75 * 2 = 1.5
            set_exp(raw_u, 0, 1.0f, 0.5f);        // sum = 1.5  * 2 = 3.0
            set_exp(raw_g, 65535, 1.5f, 0.5f);    // sum = 2.0  * 2 = 4.0
            set_exp(raw_u, 65535, 0.25f, 0.75f);  // sum = 1.0  * 2 = 2.0
            const Mat mg = fl->load(raw_g, gE * gRows, gK, pool.uploader(), nullptr);
            const Mat mu = fl->load(raw_u, gE * gRows, gK, pool.uploader(), nullptr);

            std::vector<__half> xh(size_t(2) * size_t(gK), __float2half_rn(0.0f));
            xh[0] = __float2half_rn(2.0f); xh[32] = __float2half_rn(2.0f);
            xh[size_t(gK) + 0] = __float2half_rn(2.0f); xh[size_t(gK) + 32] = __float2half_rn(2.0f);
            std::vector<int> cnt(size_t(gE), 0), grp(size_t(gE), -1);
            cnt[0] = 1; grp[0] = 0;
            cnt[65535] = 1; grp[65535] = 1;
            DevBuf<__half> d_x{xh.size()}, d_ya{size_t(2) * size_t(gRows)}, d_ygu{size_t(2) * size_t(gRows)};
            DevBuf<__nv_bfloat16> d_y{size_t(2) * size_t(gRows)};
            DevBuf<int> d_c{cnt.size()}, d_g{grp.size()};
            d_x.upload(xh); d_c.upload(cnt); d_g.upload(grp);

            CHECK(fr->expert_gemm(mg, d_x.p, d_y.p, gRows, d_c.p, d_g.p, gCap, gE, 1, false, nullptr));
            CHECK(fr->expert_gemm_clamped_relu_sqr_h(mg, d_x.p, d_ya.p, gRows, 0.0f, d_c.p, nullptr,
                                                     d_g.p, gCap, gE, 1, false, nullptr));
            CHECK(fr->expert_gemm_gateup(mg, mu, d_x.p, d_ygu.p, gRows, d_c.p, d_g.p, gCap, gE, 1, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const auto gy = d_y.download(size_t(2) * size_t(gRows));
            const auto ga = d_ya.download(size_t(2) * size_t(gRows));
            const auto ggu = d_ygu.download(size_t(2) * size_t(gRows));
            const uint16_t exp_gu0 = hbits(__float2half_rn(host_swiglu_bf16_f32(1.5f, 3.0f)));
            const uint16_t exp_gu1 = hbits(__float2half_rn(host_swiglu_bf16_f32(4.0f, 2.0f)));
            for (int r = 0; r < gRows; ++r) {
                CHECK(bfbits(gy[size_t(r)]) == bfbits(__float2bfloat16_rn(1.5f)));
                CHECK(bfbits(gy[size_t(gRows) + size_t(r)]) == bfbits(__float2bfloat16_rn(4.0f)));
                CHECK(hbits(ga[size_t(r)]) == hbits(__float2half_rn(2.25f)));
                CHECK(hbits(ga[size_t(gRows) + size_t(r)]) == hbits(__float2half_rn(16.0f)));
                CHECK(hbits(ggu[size_t(r)]) == exp_gu0);
                CHECK(hbits(ggu[size_t(gRows) + size_t(r)]) == exp_gu1);
            }
        }

        // (d) Grid-stride > 65535 on K4 (kNeedXSum == true, kScPlanes == 2, nb = 8).
        {
            const FmtSpec & k4 = kAllFmts[0];
            const WeightFormat * fl4 = weight_format(k4.gguf_type);
            const WeightFormat * fr4 = weight_format(k4.engine_id);
            const int gE = 65536, gRows = 2, gK = 256, gCap = 1;
            std::vector<char> raw4(size_t(gE) * size_t(gRows) * k4.raw_blk, 0);
            fill_constant_block(k4, reinterpret_cast<uint8_t *>(raw4.data()), 1.0f);
            fill_constant_block(k4, reinterpret_cast<uint8_t *>(raw4.data()) + size_t(65535) * size_t(gRows) * k4.raw_blk, -2.0f);
            OwnedPool pool4;
            const Mat m4 = fl4->load(raw4, gE * gRows, gK, pool4.uploader(), nullptr);
            std::vector<__half> x4(size_t(2) * size_t(gK), __float2half_rn(0.0f));
            x4[0] = __float2half_rn(3.0f);
            x4[size_t(gK)] = __float2half_rn(2.0f);
            std::vector<int> cnt(size_t(gE), 0), grp(size_t(gE), -1);
            cnt[0] = 1; grp[0] = 0;
            cnt[65535] = 1; grp[65535] = 1;
            DevBuf<__half> d_x4{x4.size()};
            DevBuf<__nv_bfloat16> d_y4{size_t(2) * size_t(gRows)};
            DevBuf<int> d_c{cnt.size()}, d_g{grp.size()};
            d_x4.upload(x4); d_c.upload(cnt); d_g.upload(grp);
            CHECK(fr4->expert_gemm(m4, d_x4.p, d_y4.p, gRows, d_c.p, d_g.p, gCap, gE, 1, false, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto gy4 = d_y4.download(size_t(2) * size_t(gRows));
            CHECK(bfbits(gy4[0]) == bfbits(__float2bfloat16_rn(3.0f)));
            CHECK(bfbits(gy4[size_t(gRows)]) == bfbits(__float2bfloat16_rn(-4.0f)));
        }
    }
    std::fprintf(stderr, "kquant-hip: exact BF16 SwiGLU + clamped ReLU^2 edges + multi-flush/maxima/grid-stride OK\n");
}

void test_nemochonk_kquant_e2e() {
    ScopedTempDir tmp("tqllm_kquant_hip_e2e_");
    const int latent = 256, ff_exp = 256, ctx = 64;
    const std::vector<int32_t> ids = {3, 17, 5, 42, 9, 31, 12, 4, 22, 8, 19, 11, 7, 25, 51, 39, 14, 28, 6, 33};
    const std::vector<uint32_t> u_ids(ids.begin(), ids.end());

    // Exercise all 5 GGUF formats as routed experts in NemoChonk (plus Q5_K/Q6_K dense tensors on Q4_K model).
    for (int fi = 0; fi < 5; ++fi) {
        const FmtSpec & sp = kAllFmts[fi];
        Rng erng{0x9700u + uint32_t(fi) * 17u};
        GgufWriter gw = mini_nemochonk(latent, ff_exp, ctx, [&](GgufWriter & gw_e, nemochonk_test::Rng &, const std::string & pl) {
            auto make_exp = [&](int rows, int cols) {
                return make_raw_blocks(sp, erng, MiniDims::n_exp * rows, cols, nullptr, 0.008f);
            };
            gw_e.add_tensor(pl + "ffn_up_exps.weight", sp.gguf_type, {latent, ff_exp, MiniDims::n_exp}, make_exp(ff_exp, latent));
            gw_e.add_tensor(pl + "ffn_down_exps.weight", sp.gguf_type, {ff_exp, latent, MiniDims::n_exp}, make_exp(latent, ff_exp));
        });
        const auto path = tmp.dir / (std::string("mini_") + sp.loader_name + ".gguf");
        gw.write(path.string());

        GgufFile g = gguf_open(path.string());
        // On Q4_K run, also replace dense projections with stored Q5_K, Q6_K, IQ4_XS (cols 512/256), and IQ4_NL (cols 128).
        if (sp.gguf_type == GGML_Q4_K) {
            for (auto [nm, idx] : std::vector<std::pair<const char *, int>>{
                     {"blk.0.ffn_down.weight", 1}, {"blk.2.ffn_down_shexp.weight", 2},
                     {"blk.2.attn_output.weight", 3}, {"blk.0.ffn_up.weight", 4}}) {
                auto & t = g.tensors.at(nm);
                const int c_dim = int(t.ne[0]), r_dim = int(t.ne[1]);
                auto raw = std::make_shared<std::vector<char>>(make_raw_blocks(kAllFmts[idx], erng, r_dim, c_dim, nullptr, 0.008f));
                t.type = kAllFmts[idx].gguf_type;
                t.bytes = raw->size();
                t.make = [raw] { return *raw; };
            }
        }
        const NemoChonkConfig cfg = nemochonk_parse_config(g);
        nemochonk_validate_schema(g, cfg);
        const int V = cfg.vocab;

        NemoChonkCpuRef cpu_ref(g, cfg);
        const auto ref_seq = cpu_ref.forward_sequence(ids);
        std::vector<float> ref_last(ref_seq.end() - ptrdiff_t(V), ref_seq.end());

        // (a) All-VRAM prefill + 20-step decode with HIP graph capture/replay + 4-token verify/commit.
        auto eng = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                         size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                         NemoChonkDenseQuant::Off);
        nemochonk_preload_banks(*eng);
        CHECK(nemochonk_bank_full(*eng, MiniDims::moe_block));
        std::vector<float> pf_logits;
        eng->spec_begin(u_ids, 1u, 0);
        CHECK(eng->first_logits(pf_logits));
        const auto pf_tok = eng->spec_finish(nullptr);
        CHECK(pf_tok.size() == 1u && cosine(ref_last, pf_logits) > 0.999);

        std::vector<float> step_logits(u_ids.size() * size_t(V));
        std::vector<uint32_t> greedy(u_ids.size());
        for (size_t t = 0; t < u_ids.size(); ++t) {
            greedy[t] = eng->step(u_ids[t], uint32_t(t), true, nullptr);
            CHECK(cudaMemcpy(step_logits.data() + t * size_t(V), eng->logits(), size_t(V) * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        const auto gs = nemochonk_decode_graph_stats(*eng);
        CHECK(gs.captures >= 1u && gs.replays > 0u);
        CHECK(cosine(ref_seq, step_logits) > 0.999);
        std::vector<float> dec_last(step_logits.end() - ptrdiff_t(V), step_logits.end());
        CHECK(max_diff(dec_last, pf_logits) < 0.05 && greedy.back() == pf_tok[0]);

        for (size_t t = 0; t < 6; ++t) (void) eng->step(u_ids[t], uint32_t(t), false, nullptr);
        uint32_t v_next[4] = {};
        eng->verify(u_ids.data() + 6, 4, 6u, v_next);
        for (int i = 0; i < 4; ++i) CHECK(v_next[i] == greedy[size_t(6 + i)]);
        eng->commit(2);
        CHECK(eng->step(u_ids[8], 8u, true, nullptr) == greedy[8]);

        // (b) Partial-VRAM MixedExpertCache (3/6 slots -> evictions + load_into() + row-split repack) for Q4_K and IQ4_XS.
        if (sp.gguf_type == GGML_Q4_K || sp.gguf_type == GGML_IQ4_XS) {
            const WeightFormat * fl = weight_format(sp.gguf_type);
            const size_t slot_bytes = size_t(ff_exp) * (fl->row_bytes(latent) + fl->aux_row_bytes(latent)) +
                                      size_t(latent) * (fl->row_bytes(ff_exp) + fl->aux_row_bytes(ff_exp));
            const size_t tight_budget = slot_bytes * 3u + (slot_bytes / 2u);
            auto eng_tier = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                                  tight_budget, size_t(64) << 20, nullptr, 0, false, true, -1,
                                                  NemoChonkDenseQuant::Off);
            CHECK(nemochonk_bank_capacity(*eng_tier, MiniDims::moe_block) == 3);
            std::vector<float> tier_pf;
            eng_tier->spec_begin(u_ids, 1u, 0);
            CHECK(eng_tier->first_logits(tier_pf));
            const auto tier_pf_tok = eng_tier->spec_finish(nullptr);
            CHECK(tier_pf_tok.size() == 1u && max_diff(tier_pf, pf_logits) < 0.05 && tier_pf_tok[0] == pf_tok[0]);

            std::vector<float> tier_dec_last(static_cast<size_t>(V));
            for (size_t t = 0; t < u_ids.size(); ++t) {
                const uint32_t tok = eng_tier->step(u_ids[t], uint32_t(t), t + 1 == u_ids.size(), nullptr);
                if (t + 1 == u_ids.size()) CHECK(tok == greedy.back());
            }
            CHECK(cudaMemcpy(tier_dec_last.data(), eng_tier->logits(), size_t(V) * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cosine(ref_last, tier_dec_last) > 0.999 && max_diff(tier_dec_last, dec_last) < 0.05);
        }
    }
    std::fprintf(stderr, "kquant-hip: NemoChonk E2E (Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL routed + Q5_K/Q6_K dense + partial-bank) OK\n");
}

}  // namespace

int main() {
    if (tqllm::hip_select_wave32_device() < 0) {
        std::puts("SKIP: no wave32 RDNA3/RDNA4 HIP device available");
        return 77;
    }

    test_registry_and_caps();
    test_loaders_dequant_and_cpu_compat();
    test_dense_matvec_all_formats();
    Rng rng{0x5303u};
    for (const FmtSpec & sp : kAllFmts) {
        test_expert_matvec_and_dedup(sp, rng);
        test_expert_gemm(sp, rng);
    }
    std::fprintf(stderr, "kquant-hip: all 5 formats expert matvec/dedup/SwiGLU/WMMA GEMM/gateup + dynamic graph OK\n");
    test_epilogue_exact_and_packed_limits();
    test_nemochonk_kquant_e2e();
    std::puts("PASS: kquant-hip");
    return 0;
}
