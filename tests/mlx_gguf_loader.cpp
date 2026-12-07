// Loader paths for llama.cpp-converted Qwen4 GGUFs on the MLX backend (GitHub #160 / #161):
// 1. a 1-D F32 / BF16 tensor (ffn_gate_inp_shexp, [2048]) loads as a [1, n] matrix and multiplies like one
//    (before: "linear weights must be a matrix"); other ranks still throw;
// 2. dequant_q4matrix_f16 of a Q8_0 / Q6_K matrix (gdn alpha / beta rows of ssm_beta_alpha) equals the host decoder
//    (before: "invalid Q8_0 matrix types", the kernels take FP32 input only).
#include "kv_tier.hpp"
#include "mlx_qwen4_helpers.hpp"
#include "weights.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include <mlx/mlx.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

namespace {
int failures = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

uint16_t to_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return uint16_t(u >> 16);
}

void test_vector_as_row() {
    const int n = 64;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> w(n), x(3 * n);
    for (auto& v : w) v = d(rng);
    for (auto& v : x) v = d(rng);
    auto X = mx::array(x.data(), {3, n}, mx::float32);
    for (uint32_t type : {uint32_t(tqllm::GGML_F32), uint32_t(tqllm::GGML_BF16)}) {
        tqllm::GgufTensor t;
        t.type = type;
        t.ne = {uint64_t(n)};
        std::vector<uint8_t> raw;
        std::vector<float> wref = w;
        if (type == tqllm::GGML_F32) {
            raw.resize(size_t(n) * 4);
            std::memcpy(raw.data(), w.data(), raw.size());
        } else {
            raw.resize(size_t(n) * 2);
            for (int i = 0; i < n; ++i) {
                const uint16_t b = to_bf16(w[size_t(i)]);
                std::memcpy(raw.data() + 2 * i, &b, 2);
                const uint32_t u = uint32_t(b) << 16;
                std::memcpy(&wref[size_t(i)], &u, 4);
            }
        }
        Matrix m = mx::array(0.0f);
        try {
            m = load_matrix(t, {raw.data(), raw.size()});
        } catch (const std::exception& e) {
            std::fprintf(stderr, "load_matrix 1-D type %u: %s\n", type, e.what());
            check(false, "1-D plain tensor loads");
            continue;
        }
        const auto* a = std::get_if<mx::array>(&m);
        check(a && a->ndim() == 2 && a->shape(0) == 1 && a->shape(1) == n, "1-D plain tensor is a [1, n] matrix");
        auto y = linear(m, X);
        mx::eval(y);
        check(y.shape(0) == 3 && y.shape(1) == 1, "1-D matrix linear shape");
        for (int r = 0; r < 3; ++r) {
            double ref = 0;
            for (int i = 0; i < n; ++i) ref += double(x[size_t(r * n + i)]) * wref[size_t(i)];
            check(std::fabs(y.data<float>()[r] - ref) < 1e-4, "1-D matrix linear value");
        }
    }
    tqllm::GgufTensor t3;
    t3.type = tqllm::GGML_F32;
    t3.ne = {4, 2, 2};
    std::vector<uint8_t> raw(16 * 4, 0);
    bool threw = false;
    try { load_matrix(t3, {raw.data(), raw.size()}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "3-D tensor still rejected");
}

void check_dequant(uint32_t type, int rows, int cols, std::vector<uint8_t> raw, const char* what) {
    tqllm::GgufTensor t;
    t.type = type;
    t.ne = {uint64_t(cols), uint64_t(rows)};
    Qwen4Matrix q{mx::array(0.0f), std::nullopt, std::nullopt, 0, 0, "", load_matrix(t, {raw.data(), raw.size()}), std::nullopt};
    std::vector<float> host(size_t(rows) * cols);
    tqllm::dequantize_host(type, raw.data(), host.data(), int64_t(host.size()));
    mx::array got(0.0f);
    try {
        got = mx::contiguous(mx::astype(dequant_q4matrix_f16(q), mx::float32));
        mx::eval(got);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", what, e.what());
        check(false, what);
        return;
    }
    if (got.ndim() != 2 || got.shape(0) != rows || got.shape(1) != cols) {
        std::fprintf(stderr, "%s: shape [%d, %d], want [%d, %d]\n", what, got.shape(0), got.ndim() > 1 ? got.shape(1) : 0, rows, cols);
        check(false, what);
        return;
    }
    double worst = 0;
    for (size_t i = 0; i < host.size(); ++i) {
        const float want = float(mx::float16_t(host[i]));
        worst = std::max(worst, double(std::fabs(got.data<float>()[i] - want)) / std::max(1e-3, double(std::fabs(want))));
    }
    if (worst > 1e-3)
        std::fprintf(stderr, "%s: worst rel %.3g (first got %g want %g)\n", what, worst, got.data<float>()[0], host[0]);
    check(worst <= 1e-3, what);
}

void test_quant_dequant_f16() {
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> byte(0, 255);
    {
        const int rows = 6, cols = 128;
        std::vector<uint8_t> raw(size_t(rows) * (cols / 32) * 34);
        for (size_t b = 0; b < raw.size(); b += 34) {
            const uint16_t d = 0x2266;  // ~0.0125 FP16
            std::memcpy(&raw[b], &d, 2);
            for (int j = 2; j < 34; ++j) raw[b + j] = uint8_t(byte(rng));
        }
        check_dequant(tqllm::GGML_Q8_0, rows, cols, raw, "Q8_0 dequant_q4matrix_f16 == host");
    }
    {
        const int rows = 4, cols = 512;
        std::vector<uint8_t> raw(size_t(rows) * (cols / 256) * 210);
        for (size_t b = 0; b < raw.size(); b += 210) {
            for (int j = 0; j < 208; ++j) raw[b + j] = uint8_t(byte(rng));
            for (int j = 192; j < 208; ++j) raw[b + j] = uint8_t(int8_t(byte(rng) % 64 - 32));
            const uint16_t d = 0x1E66;  // ~0.0062 FP16
            std::memcpy(&raw[b + 208], &d, 2);
        }
        check_dequant(tqllm::GGML_Q6_K, rows, cols, raw, "Q6_K dequant_q4matrix_f16 == host");
    }
}
}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_vector_as_row();
    test_quant_dequant_f16();
    if (failures) {
        std::fprintf(stderr, "mlx_gguf_loader: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("MLX_GGUF_LOADER_PASS\n");
    return 0;
}
