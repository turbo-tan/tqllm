#include "nax_affine.hpp"
#include "matrix_unit.hpp"
#include <mlx/random.h>
#include "tq4.hpp"
#include "q6.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;
namespace {
uint16_t bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float bf16_value(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
std::vector<float> rows_of(const mx::array& y) {
    auto c = mx::contiguous(mx::astype(y, mx::float32));
    mx::eval(c);
    return std::vector<float>(c.data<float>(), c.data<float>() + c.size());
}
bool run(int rows, int k, int bits, int group, std::mt19937& rng) {
    const int levels = 1 << bits, gpr = k / group;
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (auto& c : codes) c = uint8_t(rng() % levels);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f), xd(-2.0f, 2.0f);
    std::vector<uint16_t> s(size_t(rows) * gpr), b(s.size());
    for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(i % 7 ? sd(rng) : sd(rng) * 1e-3f); b[i] = bf16_bits(bd(rng));}
    auto w = nax_affine_load(nax_affine_pack(codes, s, b, rows, k, bits, group), rows, k, bits, group);
    const int m = 40;
    std::vector<float> x(size_t(m) * k);
    for (auto& v : x) v = float(mx::float16_t(xd(rng)));
    auto full = rows_of(nax_affine_matmul(w, mx::array(x.data(), {m, k}, mx::float32)));
    double worst = 0, peak = 0;
    for (int r = 0; r < m; ++r)
        for (int n = 0; n < rows; ++n) {
            double acc = 0;
            for (int c = 0; c < k; ++c) {
                const size_t g = size_t(n) * gpr + c / group;
                const float v = float(mx::float16_t(std::fma(float(codes[size_t(n) * k + c]), bf16_value(s[g]), bf16_value(b[g]))));
                acc += double(v) * x[size_t(r) * k + c];
            }
            peak = std::max(peak, std::abs(acc));
            worst = std::max(worst, std::abs(acc - full[size_t(r) * rows + n]));
        }
    // every output row depends only on its own input row: compare one-row, 8-row and 16-row calls bitwise
    size_t mismatches = 0;
    for (int mm : {1, 8, 16}) {
        for (int start : {0, 33 - std::min(33, mm - 1)}) {
            if (start + mm > m) continue;
            auto part = rows_of(nax_affine_matmul(w, mx::array(x.data() + size_t(start) * k, {mm, k}, mx::float32)));
            for (int r = 0; r < mm; ++r)
                mismatches += std::memcmp(&part[size_t(r) * rows], &full[size_t(start + r) * rows], size_t(rows) * 4) != 0;
        }
    }
    std::printf("NAX affine rows=%d k=%d bits=%d group=%d rel_err=%.3e row_mismatches=%zu\n", rows, k, bits, group,
                worst / peak, mismatches);
    return worst / peak < 1e-3 && mismatches == 0;
}
// real FFN-down shape (split-K active): rows of a 1-row, 8-row and 40-row call must agree bitwise
bool run_invariance(int rows, int k, std::mt19937& rng) {
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (auto& c : codes) c = uint8_t(rng() & 15u);
    std::vector<uint16_t> s(size_t(rows) * (k / 128)), b(s.size());
    for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(0.01f + float(rng() % 100) * 1e-4f); b[i] = bf16_bits(float(int(rng() % 200) - 100) * 1e-3f);}
    auto w = nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, 128), rows, k, 4, 128);
    const int m = 40;
    std::vector<float> x(size_t(m) * k);
    std::uniform_real_distribution<float> xd(-2.0f, 2.0f);
    for (auto& v : x) v = xd(rng);
    auto full = rows_of(nax_affine_matmul(w, mx::array(x.data(), {m, k}, mx::float32)));
    size_t mismatches = 0;
    for (int mm : {1, 8, 16})
        for (int start : {0, 33 - std::min(33, mm - 1)}) {
            auto part = rows_of(nax_affine_matmul(w, mx::array(x.data() + size_t(start) * k, {mm, k}, mx::float32)));
            for (int r = 0; r < mm; ++r)
                mismatches += std::memcmp(&part[size_t(r) * rows], &full[size_t(start + r) * rows], size_t(rows) * 4) != 0;
        }
    std::printf("NAX affine invariance rows=%d k=%d splits=%d row_mismatches=%zu\n", rows, k, nax_affine_splits(w), mismatches);
    return mismatches == 0;
}
// rows picked from a stored payload give the same products as those rows of the full matrix
bool run_select(int bits, int group, std::mt19937& rng) {
    const int rows = 512, k = 512, gpr = k / group;
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (auto& c : codes) c = uint8_t(rng() % (1u << bits));
    std::vector<uint16_t> s(size_t(rows) * gpr), b(s.size());
    for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(0.01f + float(rng() % 100) * 1e-4f); b[i] = bf16_bits(float(int(rng() % 200) - 100) * 1e-3f);}
    auto payload = nax_affine_pack(codes, s, b, rows, k, bits, group);
    auto full = nax_affine_load(payload, rows, k, bits, group);
    std::vector<uint32_t> keep(128);
    for (auto& r : keep) r = uint32_t(rng() % rows);
    auto sub = nax_affine_select_rows(payload, rows, k, bits, group, keep);
    std::vector<float> x(size_t(3) * k);
    for (auto& v : x) v = float(int(rng() % 2001) - 1000) * 1e-3f;
    auto yf = rows_of(nax_affine_matmul(full, mx::array(x.data(), {3, k}, mx::float32)));
    auto ys = rows_of(nax_affine_matmul(sub, mx::array(x.data(), {3, k}, mx::float32)));
    double worst = 0, peak = 0;
    for (int m = 0; m < 3; ++m)
        for (int j = 0; j < 128; ++j) {
            const double a = yf[size_t(m) * rows + keep[j]], c = ys[size_t(m) * 128 + j];
            peak = std::max(peak, std::abs(a));
            worst = std::max(worst, std::abs(a - c));
        }
    std::printf("NAX affine select rows bits=%d group=%d rel_err=%.3e\n", bits, group, worst / peak);
    return worst / peak < 1e-5;
}
// TQ4 codebook weights on the matrix unit equal the existing TQ4 kernel, and stay row-independent
bool run_tq4(int rows, int k, std::mt19937& rng) {
    std::vector<uint8_t> codes(size_t(rows) * (k / 2));
    for (auto& c : codes) c = uint8_t(rng());
    std::vector<mx::float16_t> scales(size_t(rows) * (k / 128));
    for (auto& v : scales) v = mx::float16_t(0.01f + float(rng() % 100) * 4e-4f);
    Tq4Weights t{mx::array(codes.data(), {rows, k / 2}, mx::uint8), mx::array(scales.data(), {rows, k / 128}, mx::float16), true};
    auto w = nax_from_tq4(t);
    const int m = 40;  // covers the 16-row and the 32-row (prefill) kernels
    std::vector<float> x(size_t(m) * k);
    for (auto& v : x) v = float(mx::float16_t(float(int(rng() % 2001) - 1000) * 1e-3f));
    auto X = mx::array(x.data(), {m, k}, mx::float32);
    auto got = rows_of(nax_affine_matmul(w, X));
    auto ref = rows_of(tq4_matmul(t, X));
    double worst = 0, peak = 0;
    for (size_t i = 0; i < got.size(); ++i) {peak = std::max(peak, double(std::abs(ref[i]))); worst = std::max(worst, double(std::abs(ref[i] - got[i])));}
    size_t mismatches = 0;
    for (int r = 0; r < m; ++r) {
        auto one = rows_of(nax_affine_matmul(w, mx::array(x.data() + size_t(r) * k, {1, k}, mx::float32)));
        mismatches += std::memcmp(one.data(), &got[size_t(r) * rows], size_t(rows) * 4) != 0;
    }
    std::printf("NAX TQ4 rows=%d k=%d rel_err_vs_tq4_matmul=%.3e row_mismatches=%zu\n", rows, k, worst / peak, mismatches);
    return worst / peak < 2e-3 && mismatches == 0;
}

// dequantized FP16 values equal the host decode bitwise; the GEMM path matches the row kernel on a prefill chunk
bool run_gemm(int rows, int k, int bits, int group, std::mt19937& rng) {
    const int levels = 1 << bits, gpr = k / group;
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (auto& c : codes) c = uint8_t(rng() % levels);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f), xd(-2.0f, 2.0f);
    std::vector<uint16_t> s(size_t(rows) * gpr), b(s.size());
    for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng));}
    auto w = nax_affine_load(nax_affine_pack(codes, s, b, rows, k, bits, group), rows, k, bits, group);
    auto deq = mx::contiguous(nax_affine_dequant(w));
    mx::eval(deq);
    size_t bad = 0;
    const auto* dq = deq.data<mx::float16_t>();
    for (int n = 0; n < rows; ++n)
        for (int c = 0; c < k; ++c) {
            const size_t g = size_t(n) * gpr + c / group;
            const auto expect = mx::float16_t(std::fma(float(codes[size_t(n) * k + c]), bf16_value(s[g]), bf16_value(b[g])));
            bad += std::memcmp(&expect, &dq[size_t(n) * k + c], 2) != 0;
        }
    const int m = 64;
    std::vector<float> x(size_t(m) * k);
    for (auto& v : x) v = float(mx::float16_t(xd(rng)));
    auto X = mx::array(x.data(), {m, k}, mx::float32);
    auto ref = rows_of(nax_affine_matmul(w, X, true)), got = rows_of(nax_affine_gemm(w, X, true));
    double worst = 0, peak = 0;
    for (size_t i = 0; i < ref.size(); ++i) {peak = std::max(peak, double(std::abs(ref[i]))); worst = std::max(worst, double(std::abs(ref[i] - got[i])));}
    std::printf("NAX gemm rows=%d k=%d bits=%d group=%d dequant_mismatches=%zu rel_err_vs_row_kernel=%.3e\n", rows, k, bits, group, bad, worst / peak);
    return bad == 0 && worst / peak < 1e-2;  // FP16 GEMM output vs the row kernel's FP32 accumulate
}
// microseconds per 1024-row chunk at the FFN-down shape: row kernel vs dequantize + GEMM
void bench_gemm(int rows, int k, std::mt19937& rng) {
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (auto& c : codes) c = uint8_t(rng() & 15u);
    std::vector<uint16_t> s(size_t(rows) * (k / 128)), b(s.size());
    for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(0.01f); b[i] = bf16_bits(-0.05f);}
    auto w = nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, 128), rows, k, 4, 128);
    auto X = mx::random::normal({1024, k});
    mx::eval(X);
    for (int path : {0, 1}) {
        auto call = [&] {return path ? nax_affine_gemm(w, X, true) : nax_affine_matmul(w, X, true);};
        mx::eval(call());
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) mx::eval(call());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 5;
        std::printf("NAX_PREFILL_BENCH %s rows=%d k=%d m=1024 %.0f us (%.1f GB/s weight-equivalent at 4 bit)\n",
                    path ? "gemm" : "row_kernel", rows, k, us, double(rows) * k * 0.5 / us * 1e-3);
    }
}

// Decode / verify shapes: the 16-row kernel pads any m <= 16 to a 16-row tile, so this prints what one matmul costs
// per input-row count (us, weight GB/s, effective TFLOPS) - the numbers the step attends to.
void bench_rows(int rows, int k, std::mt19937& rng) {
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (auto& c : codes) c = uint8_t(rng() & 15u);
    std::vector<uint16_t> s(size_t(rows) * (k / 64)), b(s.size());
    for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(0.01f); b[i] = bf16_bits(-0.05f);}
    auto w = nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, 64), rows, k, 4, 64);
    const double gb = double(nax_affine_bytes(rows, k, 4, 64)) * 1e-9;
    for (int m : {1, 2, 4, 8, 16, 32}) {
        auto X = mx::random::normal({m, k});
        mx::eval(X);
        auto call = [&] {return nax_affine_matmul(w, X, true);};
        mx::eval(call());
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) mx::eval(call());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 5;
        std::printf("NAX_ROWS_BENCH rows=%d k=%d group=64 m=%d %.1f us %.1f GB/s %.1f TFLOPS\n", rows, k, m, us, gb / us * 1e6,
                    2.0 * m * rows * k / us * 1e-6);
    }
}

// The staged prefill kernel (weights dequantized once into threadgroup memory, several simdgroups per tile) at the
// verify's row count: if it beats the row kernel at m = 16, the verify could use it.
void bench_staged(int rows, int k, std::mt19937& rng) {
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (auto& c : codes) c = uint8_t(rng() & 15u);
    std::vector<uint16_t> s(size_t(rows) * (k / 64)), b(s.size());
    for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(0.01f); b[i] = bf16_bits(-0.05f);}
    auto w = nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, 64), rows, k, 4, 64);
    const double gb = double(nax_affine_bytes(rows, k, 4, 64)) * 1e-9;
    for (int m : {16, 32}) {
        auto X = mx::random::normal({m, k});
        mx::eval(X);
        for (int rs : {16, 32}) for (int sgs : {4, 8}) {
            auto call = [&] {return nax_affine_prefill(w, X, 0, std::nullopt, rs, 64, sgs);};
            mx::eval(call());
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) mx::eval(call());
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 5;
            std::printf("NAX_STAGED_BENCH rows=%d k=%d m=%d rs=%d sgs=%d %.1f us %.1f GB/s %.1f TFLOPS\n", rows, k, m, rs, sgs, us,
                        gb / us * 1e6, 2.0 * m * rows * k / us * 1e-6);
        }
    }
}

// fused FP16 rotation equals tq4_rotate rounded to FP16 (to an FP16 ulp: summation order differs), rows independent
bool run_rotate(std::mt19937& rng) {
    bool ok = true;
    for (int m : {1, 8, 40}) for (int k : {128, 5120, 17408}) {
        std::vector<float> x(size_t(m) * k);
        std::uniform_real_distribution<float> xd(-3.0f, 3.0f);
        for (auto& v : x) v = xd(rng);
        auto X = mx::array(x.data(), {m, k}, mx::float32);
        auto ref = rows_of(mx::astype(tq4_rotate(X), mx::float32));
        auto got = rows_of(mx::astype(tq4_rotate_half(X), mx::float32));
        double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, std::abs(ref[i] - got[i]) / (std::abs(ref[i]) * 9.8e-4 + 6e-5));
        size_t mismatches = 0;
        if (m > 1) {
            auto one = rows_of(mx::astype(tq4_rotate_half(mx::array(x.data() + k, {1, k}, mx::float32)), mx::float32));
            mismatches = std::memcmp(one.data(), &got[size_t(k)], size_t(k) * 4) != 0;
        }
        std::printf("TQ4 rotate_half m=%d k=%d worst_fp16_ulps=%.2f row_mismatch=%zu\n", m, k, worst, mismatches);
        ok = ok && worst <= 1.01 && mismatches == 0;
    }
    return ok;
}

// Q6_K head repacked for the matrix unit matches q6_matmul (FP32 reference) up to FP16 weight/input rounding; rows independent
bool run_q6(int rows, int k, std::mt19937& rng) {
    std::vector<uint8_t> blocks(size_t(rows) * (k / 256) * 210);
    for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = uint8_t(rng());
    for (size_t b = 0; b < blocks.size() / 210; ++b) {
        const mx::float16_t d(0.0005f + float(rng() % 100) * 1e-5f);
        std::memcpy(&blocks[b * 210 + 208], &d, 2);
    }
    auto w = load_q6_blocks(blocks, rows, k);
    auto n = nax_from_q6(w);
    const int m = 9;
    std::vector<float> x(size_t(m) * k);
    for (auto& v : x) v = float(mx::float16_t(float(int(rng() % 2001) - 1000) * 1e-3f));
    auto X = mx::array(x.data(), {m, k}, mx::float32);
    auto got = rows_of(nax_affine_matmul(n, X)), ref = rows_of(q6_matmul(w, X));
    double worst = 0, peak = 0;
    for (size_t i = 0; i < got.size(); ++i) {peak = std::max(peak, double(std::abs(ref[i]))); worst = std::max(worst, double(std::abs(ref[i] - got[i])));}
    size_t mismatches = 0;
    for (int r = 0; r < m; ++r) {
        auto one = rows_of(nax_affine_matmul(n, mx::array(x.data() + size_t(r) * k, {1, k}, mx::float32)));
        mismatches += std::memcmp(one.data(), &got[size_t(r) * rows], size_t(rows) * 4) != 0;
    }
    std::printf("NAX Q6 head rows=%d k=%d rel_err_vs_q6_matmul=%.3e row_mismatches=%zu\n", rows, k, worst / peak, mismatches);
    return worst / peak < 2e-3 && mismatches == 0;
}
// MLX quantize output repacked on the GPU (nax_affine_from_quantized) equals the host pack of the same codes word for
// word, and its 16-row product matches quantized_matmul
bool run_from_quantized(int rows, int k, std::mt19937& rng) {
    std::uniform_real_distribution<float> wd(-0.1f, 0.1f);
    std::vector<float> w(size_t(rows) * k);
    for (auto& v : w) v = wd(rng);
    auto q = mx::quantize(mx::astype(mx::array(w.data(), {rows, k}, mx::float32), mx::bfloat16), 64, 4, "affine");
    mx::eval(q);
    auto got = nax_affine_from_quantized(q[0], q[1], q[2], 64);
    auto cq = mx::contiguous(q[0]), sq = mx::contiguous(mx::view(q[1], mx::uint16)), bq = mx::contiguous(mx::view(q[2], mx::uint16));
    mx::eval(cq, sq, bq);
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t((cq.data<uint32_t>()[i / 8] >> (4 * (i % 8))) & 15u);
    std::vector<uint16_t> sc(sq.data<uint16_t>(), sq.data<uint16_t>() + sq.size()), bi(bq.data<uint16_t>(), bq.data<uint16_t>() + bq.size());
    auto want = nax_affine_load(nax_affine_pack(codes, sc, bi, rows, k, 4, 64), rows, k, 4, 64);
    auto bytes_equal = [](const mx::array& a, const mx::array& b) {
        auto ca = mx::contiguous(a), cb = mx::contiguous(b);
        mx::eval(ca, cb);
        return ca.nbytes() == cb.nbytes() && std::memcmp(ca.data<void>(), cb.data<void>(), ca.nbytes()) == 0;
    };
    const bool same = bytes_equal(got.words, want.words) && bytes_equal(got.scales, want.scales) && bytes_equal(got.biases, want.biases);
    std::vector<float> x(size_t(16) * k);
    for (auto& v : x) v = float(mx::float16_t(wd(rng) * 10.0f));
    auto X = mx::array(x.data(), {16, k}, mx::float32);
    auto y = rows_of(nax_affine_matmul(got, X, false));
    auto ref = rows_of(mx::quantized_matmul(X, q[0], q[1], q[2], true, 64, 4, "affine"));
    double worst = 0, peak = 0;
    for (size_t i = 0; i < y.size(); ++i) {peak = std::max(peak, double(std::abs(ref[i]))); worst = std::max(worst, double(std::abs(ref[i] - y[i])));}
    std::printf("NAX from quantized rows=%d k=%d words_equal_host_pack=%d rel_err_vs_quantized_matmul=%.3e\n", rows, k, int(same), worst / peak);
    return same && worst / peak < 2e-3;
}
// stored codes repacked into MLX's layout (nax_affine_to_mlx) equal the host MLX packing of the same codes word for word,
// FP16 scales / biases are the BF16 values, and the prefill product on quantized_matmul matches the dequant + GEMM path
bool run_to_mlx(int rows, int k, int group, std::mt19937& rng) {
    const int gpr = k / group;
    std::vector<uint8_t> codes(size_t(rows) * k);
    for (auto& c : codes) c = uint8_t(rng() & 15u);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f), xd(-2.0f, 2.0f);
    std::vector<uint16_t> s(size_t(rows) * gpr), b(s.size());
    for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng));}
    auto w = nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, group), rows, k, 4, group);
    auto q = nax_affine_to_mlx(w);
    auto cq = mx::contiguous(q.codes), sq = mx::contiguous(q.scales), bq = mx::contiguous(q.biases);
    mx::eval(cq, sq, bq);
    size_t bad_words = 0, bad_scales = 0;
    for (size_t i = 0; i < size_t(rows) * k / 8; ++i) {
        uint32_t want = 0;
        for (int e = 0; e < 8; ++e) want |= uint32_t(codes[i * 8 + e]) << (4 * e);
        bad_words += cq.data<uint32_t>()[i] != want;
    }
    // exact in FP16's normal range; below it (|v| < 6.1e-5) FP16 subnormals round by at most half their step, 3e-8
    for (size_t i = 0; i < s.size(); ++i)
        bad_scales += std::abs(float(sq.data<mx::float16_t>()[i]) - bf16_value(s[i])) > 3e-8f ||
                      std::abs(float(bq.data<mx::float16_t>()[i]) - bf16_value(b[i])) > 3e-8f;
    const int m = 64;
    std::vector<float> x(size_t(m) * k);
    for (auto& v : x) v = float(mx::float16_t(xd(rng)));
    auto X = mx::array(x.data(), {m, k}, mx::float32);
    auto ref = rows_of(nax_affine_gemm(w, X, false));
    auto y = rows_of(mx::astype(nax_affine_qmm(q, X), mx::float32));
    double worst = 0, peak = 0;
    for (size_t i = 0; i < y.size(); ++i) {peak = std::max(peak, double(std::abs(ref[i]))); worst = std::max(worst, double(std::abs(ref[i] - y[i])));}
    std::printf("NAX to MLX rows=%d k=%d group=%d bad_words=%zu bad_scales=%zu qmm_rel_err_vs_gemm=%.3e\n", rows, k, group,
                bad_words, bad_scales, worst / peak);
    return bad_words == 0 && bad_scales == 0 && worst / peak < 2e-3;
}
// the prefill kernel on the stored codes matches the dequant + GEMM path (affine and TQ4), every tile shape, an uneven
// row count (partial row tiles) and partial column threadgroups
bool run_prefill(int rows, int k, int group, bool tq4, int m, std::mt19937& rng) {
    NaxAffine w = [&] {
        if (tq4) {
            std::vector<uint8_t> codes(size_t(rows) * (k / 2));
            for (auto& c : codes) c = uint8_t(rng());
            std::vector<mx::float16_t> scales(size_t(rows) * (k / 128));
            for (auto& v : scales) v = mx::float16_t(0.01f + float(rng() % 100) * 4e-4f);
            return nax_from_tq4(Tq4Weights{mx::array(codes.data(), {rows, k / 2}, mx::uint8), mx::array(scales.data(), {rows, k / 128}, mx::float16), true});
        }
        std::vector<uint8_t> codes(size_t(rows) * k);
        for (auto& c : codes) c = uint8_t(rng() & 15u);
        std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f);
        std::vector<uint16_t> s(size_t(rows) * (k / group)), b(s.size());
        for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng));}
        return nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, group), rows, k, 4, group);
    }();
    std::uniform_real_distribution<float> xd(-2.0f, 2.0f);
    std::vector<float> x(size_t(m) * k);
    for (auto& v : x) v = float(mx::float16_t(xd(rng)));
    auto X = mx::array(x.data(), {m, k}, mx::float32);
    auto ref = rows_of(nax_affine_gemm(w, X, false));
    std::vector<float> g(size_t(m) * rows);
    for (auto& v : g) v = float(mx::float16_t(xd(rng)));
    auto G = mx::array(g.data(), {m, rows}, mx::float32);
    double worst_all = 0;
    for (auto [rs, tn, sgs, tb, pf] : {std::array{32, 64, 4, 1, 1}, std::array{16, 64, 8, 1, 0}, std::array{16, 32, 2, 1, 1},
                                       std::array{32, 64, 4, 0, 1}, std::array{16, 32, 2, 0, 0}, std::array{32, 64, 8, 0, 0}})
        for (int ep = 0; ep < 3; ++ep) {
            auto y = rows_of(mx::astype(nax_affine_prefill(w, X, ep, ep ? std::optional<mx::array>(G) : std::nullopt, rs, tn, sgs, tb, pf), mx::float32));
            double worst = 0, peak = 0;
            for (size_t i = 0; i < y.size(); ++i) {
                const float want = ep == 1 ? ref[i] * g[i] / (1.0f + std::exp(-g[i])) : ep == 2 ? ref[i] + g[i] : ref[i];
                peak = std::max(peak, double(std::abs(want)));
                worst = std::max(worst, double(std::abs(want - y[i])));
            }
            std::printf("NAX prefill rows=%d k=%d group=%d tq4=%d m=%d tile %dx%d sg %d tb %d pf %d epilogue %d rel_err_vs_gemm=%.3e\n", rows, k,
                        group, int(tq4), m, rs, tn, sgs, tb, pf, ep, worst / peak);
            worst_all = std::max(worst_all, worst / peak);
        }
    // rows are independent (the wrapper pads a partial row tile): the m rows equal the first m rows of a longer input
    auto more = mx::concatenate({X, mx::random::uniform(-2.0f, 2.0f, {131, k})}, 0);
    const bool same = mx::array_equal(nax_affine_prefill(w, X), mx::slice(nax_affine_prefill(w, more), {0, 0}, {m, rows})).item<bool>();
    std::printf("NAX prefill rows=%d k=%d m=%d rows independent of the row tile: %s\n", rows, k, m, same ? "yes" : "NO");
    return worst_all < 2e-3 && same;
}
bool run_embedding(std::mt19937& rng) {
    const int rows = 300, k = 256;
    std::vector<uint8_t> payload(affine8_embedding_bytes(rows, k));
    for (int i = 0; i < rows * k; ++i) payload[i] = uint8_t(rng());
    std::vector<uint16_t> sb(size_t(rows) * (k / 64) * 2);
    for (auto& v : sb) v = bf16_bits(std::uniform_real_distribution<float>(-0.05f, 0.05f)(rng) * (rng() % 5 ? 1.0f : 1e-4f));
    std::memcpy(payload.data() + rows * k, sb.data(), sb.size() * 2);
    auto table = affine8_embedding_load(payload, rows, k);
    std::vector<uint32_t> tokens = {0, 299, 17, 17};
    auto got = rows_of(affine8_embedding(table, tokens));
    double worst = 0;
    for (size_t t = 0; t < tokens.size(); ++t)
        for (int c = 0; c < k; ++c) {
            const size_t g = size_t(tokens[t]) * (k / 64) + c / 64;
            const double ref = double(payload[size_t(tokens[t]) * k + c]) * bf16_value(sb[g]) + bf16_value(sb[size_t(rows) * (k / 64) + g]);
            worst = std::max(worst, std::abs(ref - got[t * k + c]));
        }
    std::printf("affine8 embedding max_abs_err=%.3e\n", worst);
    return worst < 1e-5;
}
}

// gate + up + SwiGLU in one launch (nax_affine_swiglu) equals the two row-kernel matmuls followed by
// bf16(bf16(silu(bf16 gate)) * bf16 up) within one BF16 rounding of the activation, and every row is bitwise equal to its
// own 1-row call (affine 4-bit and TQ4; the 27B FFN shape among them)
bool run_swiglu(int rows, int k, bool tq4, std::mt19937& rng) {
    auto make = [&]() -> NaxAffine {
        if (tq4) {
            std::vector<uint8_t> codes(size_t(rows) * (k / 2));
            for (auto& c : codes) c = uint8_t(rng());
            std::vector<mx::float16_t> scales(size_t(rows) * (k / 128));
            for (auto& v : scales) v = mx::float16_t(0.01f + float(rng() % 100) * 4e-4f);
            return nax_from_tq4(Tq4Weights{mx::array(codes.data(), {rows, k / 2}, mx::uint8), mx::array(scales.data(), {rows, k / 128}, mx::float16), true});
        }
        std::vector<uint8_t> codes(size_t(rows) * k);
        for (auto& c : codes) c = uint8_t(rng() & 15u);
        std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f);
        std::vector<uint16_t> s(size_t(rows) * (k / 64)), b(s.size());
        for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng));}
        return nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, 64), rows, k, 4, 64);
    };
    auto g = make(), u = make();
    std::uniform_real_distribution<float> xd(-2.0f, 2.0f);
    const int m = 16;
    std::vector<float> x(size_t(m) * k);
    for (auto& v : x) v = float(mx::float16_t(xd(rng)));
    auto X = mx::array(x.data(), {m, k}, mx::float32);
    auto got = rows_of(nax_affine_swiglu(g, u, X));
    auto gv = rows_of(nax_affine_matmul(g, X, true)), uv = rows_of(nax_affine_matmul(u, X, true));
    double worst = 0, peak = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float act = bf16_value(bf16_bits(gv[i] / (1.0f + std::exp(-gv[i]))));
        // the kernel hands the BF16 value on as FP16 (ffn_down's matmul input): the reference takes the same rounding,
        // so values past the FP16 range compare as the same inf the old FP32 -> FP16 cast produced
        const float ref = float(mx::float16_t(bf16_value(bf16_bits(act * uv[i]))));
        if (std::isinf(ref) && std::isinf(got[i]) && (ref > 0) == (got[i] > 0)) continue;
        worst = std::max(worst, double(std::fabs(got[i] - ref))); peak = std::max(peak, double(std::fabs(ref)));
    }
    int mismatches = 0;
    for (int r = 0; r < m; ++r) {
        auto one = rows_of(nax_affine_swiglu(g, u, mx::array(x.data() + size_t(r) * k, {1, k}, mx::float32)));
        if (std::memcmp(one.data(), got.data() + size_t(r) * rows, size_t(rows) * sizeof(float))) ++mismatches;
    }
    std::printf("NAX_SWIGLU rows=%d k=%d tq4=%d rel=%.2e row_mismatches=%d\n", rows, k, int(tq4), worst / std::max(peak, 1e-30), mismatches);
    return mismatches == 0 && worst / std::max(peak, 1e-30) < 1e-2;
}
// 17-32 verify rows take kernels whose tile is 32 rows wide: every row must still be the same row computed alone, or
// the wider verify is not the one-row step it claims to be.
bool run_row_invariance(int rows, int k, bool tq4, std::mt19937& rng) {
    auto make = [&]() -> NaxAffine {
        if (tq4) {
            std::vector<uint8_t> codes(size_t(rows) * (k / 2));
            for (auto& c : codes) c = uint8_t(rng());
            std::vector<mx::float16_t> scales(size_t(rows) * (k / 128));
            for (auto& v : scales) v = mx::float16_t(0.01f + float(rng() % 100) * 4e-4f);
            return nax_from_tq4(Tq4Weights{mx::array(codes.data(), {rows, k / 2}, mx::uint8), mx::array(scales.data(), {rows, k / 128}, mx::float16), true});
        }
        std::vector<uint8_t> codes(size_t(rows) * k);
        for (auto& c : codes) c = uint8_t(rng() & 15u);
        std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f);
        std::vector<uint16_t> s(size_t(rows) * (k / 64)), b(s.size());
        for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng));}
        return nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, 64), rows, k, 4, 64);
    };
    auto g = make();
    std::uniform_real_distribution<float> xd(-2.0f, 2.0f);
    int cells = 0, mismatches = 0;
    for (int m : {17, 24, 32}) {
        std::vector<float> x(size_t(m) * k);
        for (auto& v : x) v = float(mx::float16_t(xd(rng)));
        auto X = mx::array(x.data(), {m, k}, mx::float32);
        auto got = rows_of(nax_affine_matmul(g, X, true));
        for (int r = 0; r < m; ++r) {
            auto one = rows_of(nax_affine_matmul(g, mx::array(x.data() + size_t(r) * k, {1, k}, mx::float32), true));
            ++cells;
            if (std::memcmp(one.data(), got.data() + size_t(r) * rows, size_t(rows) * sizeof(float))) ++mismatches;
        }
    }
    std::printf("%s NAX_ROW_INVARIANCE rows=%d k=%d tq4=%d: %d-row projections == one row at a time, bit for bit: %d / %d\n",
                mismatches ? "FAIL" : "PASS", rows, k, int(tq4), 32, cells - mismatches, cells);
    return mismatches == 0;
}

// prompt rows 17-32 (nax_affine_matmul prompt = true): one 32-row matrix op per weight fragment; equal to the row-invariant
// kernel within FP rounding (a different sum order), affine 4-bit and TQ4
bool run_rows32(int rows, int k, bool tq4, std::mt19937& rng) {
    NaxAffine w = [&]() -> NaxAffine {
        if (tq4) {
            std::vector<uint8_t> codes(size_t(rows) * (k / 2));
            for (auto& c : codes) c = uint8_t(rng());
            std::vector<mx::float16_t> scales(size_t(rows) * (k / 128));
            for (auto& v : scales) v = mx::float16_t(0.01f + float(rng() % 100) * 4e-4f);
            return nax_from_tq4(Tq4Weights{mx::array(codes.data(), {rows, k / 2}, mx::uint8), mx::array(scales.data(), {rows, k / 128}, mx::float16), true});
        }
        std::vector<uint8_t> codes(size_t(rows) * k);
        for (auto& c : codes) c = uint8_t(rng() & 15u);
        std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f);
        std::vector<uint16_t> sc(size_t(rows) * (k / 64)), b(sc.size());
        for (size_t i = 0; i < sc.size(); ++i) {sc[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng));}
        return nax_affine_load(nax_affine_pack(codes, sc, b, rows, k, 4, 64), rows, k, 4, 64);
    }();
    std::uniform_real_distribution<float> xd(-2.0f, 2.0f);
    double worst_all = 0;
    for (int m : {17, 24, 32}) {
        std::vector<float> x(size_t(m) * k);
        for (auto& v : x) v = float(mx::float16_t(xd(rng)));
        auto X = mx::array(x.data(), {m, k}, mx::float32);
        auto ref = rows_of(nax_affine_matmul(w, X, false, false)), got = rows_of(nax_affine_matmul(w, X, false, true));
        double worst = 0, peak = 0;
        for (size_t i = 0; i < ref.size(); ++i) {peak = std::max(peak, double(std::abs(ref[i]))); worst = std::max(worst, double(std::abs(ref[i] - got[i])));}
        worst_all = std::max(worst_all, worst / peak);
    }
    const bool ok = worst_all < 1e-3;
    std::printf("%s NAX_ROWS32 rows=%d k=%d tq4=%d: 32-row op (prompt) vs row kernel, m 17 / 24 / 32, rel_err %.3e\n", ok ? "PASS" : "FAIL", rows, k, int(tq4), worst_all);
    return ok;
}

// The 17-32 row verify runs gate / up and SwiGLU as separate launches where AR (1-16 rows) runs the fused kernel.
// nax_affine_swiglu itself refuses more than 16 rows, so at 17-32 rows the reference is the fused kernel applied to
// each row on its own: every cell of the composed fallback must equal it bit for bit.
bool run_ffn_fallback(int rows, int k, bool tq4, std::mt19937& rng) {
    auto make = [&]() -> NaxAffine {
        if (tq4) {
            std::vector<uint8_t> codes(size_t(rows) * (k / 2));
            for (auto& c : codes) c = uint8_t(rng());
            std::vector<mx::float16_t> scales(size_t(rows) * (k / 128));
            for (auto& v : scales) v = mx::float16_t(0.01f + float(rng() % 100) * 4e-4f);
            return nax_from_tq4(Tq4Weights{mx::array(codes.data(), {rows, k / 2}, mx::uint8), mx::array(scales.data(), {rows, k / 128}, mx::float16), true});
        }
        std::vector<uint8_t> codes(size_t(rows) * k);
        for (auto& c : codes) c = uint8_t(rng() & 15u);
        std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f);
        std::vector<uint16_t> s(size_t(rows) * (k / 64)), b(s.size());
        for (size_t i = 0; i < s.size(); ++i) {s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng));}
        return nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, 64), rows, k, 4, 64);
    };
    auto g = make(), u = make();
    std::uniform_real_distribution<float> xd(-2.0f, 2.0f);
    int cells = 0, mismatches = 0;
    for (int m : {1, 8, 16}) {
        std::vector<float> x(size_t(m) * k);
        for (auto& v : x) v = float(mx::float16_t(xd(rng)));
        auto X = mx::array(x.data(), {m, k}, mx::float32);
        auto got = rows_of(nax_affine_swiglu(g, u, X));
        auto gv = rows_of(nax_affine_matmul(g, X, true)), uv = rows_of(nax_affine_matmul(u, X, true));
        for (size_t i = 0; i < got.size(); ++i) {
            const float act = bf16_value(bf16_bits(gv[i] / (1.0f + std::exp(-gv[i]))));
            const float ref = float(mx::float16_t(bf16_value(bf16_bits(act * uv[i]))));
            ++cells;
            if (std::memcmp(&ref, &got[i], sizeof(float))) ++mismatches;
        }
    }
    for (int m : {17, 24, 32}) {
        std::vector<float> x(size_t(m) * k);
        for (auto& v : x) v = float(mx::float16_t(xd(rng)));
        auto gv = rows_of(nax_affine_matmul(g, mx::array(x.data(), {m, k}, mx::float32), true));
        auto uv = rows_of(nax_affine_matmul(u, mx::array(x.data(), {m, k}, mx::float32), true));
        for (int r = 0; r < m; ++r) {
            auto one = rows_of(nax_affine_swiglu(g, u, mx::array(x.data() + size_t(r) * k, {1, k}, mx::float32)));
            for (int c = 0; c < rows; ++c) {
                const size_t i = size_t(r) * rows + c;
                const float act = bf16_value(bf16_bits(gv[i] / (1.0f + std::exp(-gv[i]))));
                const float ref = float(mx::float16_t(bf16_value(bf16_bits(act * uv[i]))));
                ++cells;
                if (std::memcmp(&ref, &one[size_t(c)], sizeof(float))) ++mismatches;
            }
        }
    }
    std::printf("%s NAX_FFN_FALLBACK rows=%d k=%d tq4=%d: fused SwiGLU (<=16) and 17-32 row fallback vs one row, bit for bit: %d / %d\n",
                mismatches ? "FAIL" : "PASS", rows, k, int(tq4), cells - mismatches, cells);
    return mismatches == 0;
}

// Compare packed split-K fragments with the full 16-row path, including
// the partial final output block containing the four injection values.
bool run_hc_split_rows() {
    std::mt19937 rng(7341);
    constexpr int k = 1024, rows = 288, group = 64;
    std::vector<uint8_t> codes(rows * k);
    for (auto& c : codes) c = uint8_t(rng() % 16);
    std::vector<uint16_t> scales(rows * k / group, bf16_bits(0.015625f)), bias(scales.size(), bf16_bits(-0.125f));
    auto w = nax_affine_load(nax_affine_pack(codes, scales, bias, rows, k, 4, group), rows, k, 4, group);
    std::vector<float> x(32 * k);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (int split : {1, 2, 4, 8}) {
        w.split = split;
        auto run_rows = [&](int m, int offset = 0) {
            auto both = nax_affine_hc_down_inject(w, mx::array(x.data() + offset * k, {m, k}, mx::float32), 4, 256, true, true);
            return std::pair{rows_of(both.first), rows_of(both.second)};
        };
        auto ref = run_rows(16);
        const auto tail = run_rows(16, 16);
        ref.first.insert(ref.first.end(), tail.first.begin(), tail.first.end());
        ref.second.insert(ref.second.end(), tail.second.begin(), tail.second.end());
        for (int m : {1, 4, 7, 8, 9, 17, 32}) {
            auto got = run_rows(m);
            const size_t n = size_t(m);
            if (std::memcmp(got.first.data(), ref.first.data(), n * 256 * sizeof(float)) ||
                std::memcmp(got.second.data(), ref.second.data(), n * 4 * sizeof(float))) {
                std::fprintf(stderr, "hc split mismatch split=%d m=%d\n", split, m);
                return false;
            }
        }
    }
    // Grid split-K path (Qwen4-35B shape: rows=288, k=8192, MXFP4 group=32, split=0 -> gsplit=8, tsplit=4).
    // Verify both bit-equality across m=1..32 and numerical parity against single-stage split=8.
    {
        constexpr int k2 = 8192, rows2 = 288;
        std::vector<uint32_t> wv(size_t(rows2) * (k2 / 8));
        for (auto& v : wv) v = rng();
        std::vector<uint8_t> sv(size_t(rows2) * (k2 / 32));
        for (auto& s : sv) s = uint8_t(120 + (rng() % 8));
        auto w2 = nax_mxfp4_from_quantized(mx::array(wv.data(), {rows2, k2 / 8}, mx::uint32),
                                           mx::array(sv.data(), {rows2, k2 / 32}, mx::uint8));
        std::vector<float> x2(32 * k2);
        for (auto& v : x2) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        auto run_rows2 = [&](const NaxAffine& mat, int m, int offset = 0) {
            auto both = nax_affine_hc_down_inject(mat, mx::array(x2.data() + offset * k2, {m, k2}, mx::float32), 4, 256, true, true);
            return std::pair{rows_of(both.first), rows_of(both.second)};
        };
        auto ref2 = run_rows2(w2, 16);
        const auto tail2 = run_rows2(w2, 16, 16);
        ref2.first.insert(ref2.first.end(), tail2.first.begin(), tail2.first.end());
        ref2.second.insert(ref2.second.end(), tail2.second.begin(), tail2.second.end());
        for (int m : {1, 4, 7, 8, 9, 16, 17, 32}) {
            auto got = run_rows2(w2, m);
            const size_t n = size_t(m);
            if (std::memcmp(got.first.data(), ref2.first.data(), n * 256 * sizeof(float)) ||
                std::memcmp(got.second.data(), ref2.second.data(), n * 4 * sizeof(float))) {
                std::fprintf(stderr, "hc grid split-K row invariance mismatch m=%d\n", m);
                return false;
            }
        }
        auto w_ref = w2;
        w_ref.split = 8;
        auto base = run_rows2(w_ref, 8);
        float max_l = 0.0f, max_i = 0.0f;
        for (size_t i = 0; i < base.first.size(); ++i) max_l = std::max(max_l, std::fabs(base.first[i] - ref2.first[i]));
        for (size_t i = 0; i < base.second.size(); ++i) max_i = std::max(max_i, std::fabs(base.second[i] - ref2.second[i]));
        std::printf("PASS HC_GRID_SPLITK max_low_diff=%.6g max_inj_diff=%.6g\n", max_l, max_i);
        if (max_l > 2e-2f || max_i > 2e-2f) {
            std::fprintf(stderr, "hc grid split-K parity mismatch low=%.6g inj=%.6g\n", max_l, max_i);
            return false;
        }
    }
    return true;
}

bool run_hc_up_mix_prefill(int m, int hc, int hidden, int k, bool mxfp4, std::mt19937& rng) {
    const int rows = hc * hidden;
    NaxAffine w = [&]() -> NaxAffine {
        std::vector<uint8_t> codes(size_t(rows) * k);
        for (auto& c : codes) c = uint8_t(rng() & 15u);
        std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.15f, 0.15f);
        if (mxfp4) {
            auto ws = mx::zeros({rows, k / 8}, mx::uint32);
            auto sc = mx::zeros({rows, k / 32}, mx::uint8);
            std::vector<uint32_t> wv(size_t(rows) * (k / 8), 0u);
            for (size_t r = 0; r < size_t(rows); ++r)
                for (int c = 0; c < k; ++c)
                    wv[r * (k / 8) + c / 8] |= uint32_t(codes[r * k + c] & 15u) << (4 * (c % 8));
            std::vector<uint8_t> sv(size_t(rows) * (k / 32));
            for (auto& s : sv) s = uint8_t(120 + (rng() % 8));
            return nax_mxfp4_from_quantized(mx::array(wv.data(), {rows, k / 8}, mx::uint32),
                                            mx::array(sv.data(), {rows, k / 32}, mx::uint8));
        }
        std::vector<uint16_t> s(size_t(rows) * (k / 64)), b(s.size());
        for (size_t i = 0; i < s.size(); ++i) { s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng)); }
        return nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, 64), rows, k, 4, 64);
    }();
    std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
    std::vector<float> xv(size_t(m) * k), nv(size_t(m) * hc * hidden);
    for (auto& v : xv) v = float(mx::float16_t(xd(rng)));
    for (auto& v : nv) v = float(mx::float16_t(xd(rng)));
    auto L = mx::astype(mx::array(xv.data(), {m, k}, mx::float32), mx::float16);
    auto N = mx::astype(mx::array(nv.data(), {m, hc, hidden}, mx::float32), mx::float16);
    auto logits = mx::reshape(nax_affine_prefill(w, L, 0, std::nullopt, 32, 64, 4, 1, 1, 1), {m, hc, hidden});
    auto ref = mx::mean(mx::multiply(mx::astype(N, mx::float32), mx::sigmoid(mx::astype(logits, mx::float32))), 1);
    auto got = nax_affine_hc_up_mix_prefill(w, N, L, hc, 1);
    auto rv = rows_of(ref), gv = rows_of(got);
    double worst = 0.0, peak = 0.0;
    for (size_t i = 0; i < rv.size(); ++i) {
        peak = std::max(peak, double(std::abs(rv[i])));
        worst = std::max(worst, double(std::abs(rv[i] - gv[i])));
    }
    const double rel = worst / std::max(peak, 1e-6);
    const bool ok = rel < 2e-3;
    std::printf("%s NAX_HC_UP_MIX_PF m=%d hc=%d hidden=%d k=%d mxfp4=%d rel_err=%.3e\n",
                ok ? "PASS" : "FAIL", m, hc, hidden, k, int(mxfp4), rel);
    return ok;
}

bool run_non128_rows(int rows, int k, int group, std::mt19937& rng) {
    const int gpr = k / group;
    auto make = [&]() -> std::tuple<NaxAffine, std::vector<uint8_t>, std::vector<uint16_t>, std::vector<uint16_t>> {
        std::vector<uint8_t> codes(size_t(rows) * k);
        for (auto& c : codes) c = uint8_t(rng() & 15u);
        std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.2f, 0.2f);
        std::vector<uint16_t> s(size_t(rows) * gpr), b(s.size());
        for (size_t i = 0; i < s.size(); ++i) { s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng)); }
        auto w = nax_affine_load(nax_affine_pack(codes, s, b, rows, k, 4, group), rows, k, 4, group);
        return {std::move(w), std::move(codes), std::move(s), std::move(b)};
    };
    auto [w, codes, s, b] = make();
    auto [u, ucodes, us, ub] = make();
    (void)ucodes; (void)us; (void)ub;

    // 1. nax_affine_dequant bitwise
    auto deq = mx::contiguous(nax_affine_dequant(w));
    mx::eval(deq);
    size_t bad_deq = 0;
    const auto* dq = deq.data<mx::float16_t>();
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < k; ++c) {
            const size_t g = size_t(r) * gpr + c / group;
            const auto expect = mx::float16_t(std::fma(float(codes[size_t(r) * k + c]), bf16_value(s[g]), bf16_value(b[g])));
            bad_deq += std::memcmp(&expect, &dq[size_t(r) * k + c], 2) != 0;
        }
    }

    // 2. nax_affine_to_mlx
    auto q = nax_affine_to_mlx(w);
    auto cq = mx::contiguous(q.codes), sq = mx::contiguous(q.scales), bq = mx::contiguous(q.biases);
    mx::eval(cq, sq, bq);
    size_t bad_words = 0, bad_scales = 0;
    for (size_t i = 0; i < size_t(rows) * k / 8; ++i) {
        uint32_t want = 0;
        for (int e = 0; e < 8; ++e) want |= uint32_t(codes[i * 8 + e]) << (4 * e);
        bad_words += cq.data<uint32_t>()[i] != want;
    }
    for (size_t i = 0; i < s.size(); ++i) {
        bad_scales += std::abs(float(sq.data<mx::float16_t>()[i]) - bf16_value(s[i])) > 3e-8f ||
                      std::abs(float(bq.data<mx::float16_t>()[i]) - bf16_value(b[i])) > 3e-8f;
    }

    bool ok = (bad_deq == 0 && bad_words == 0 && bad_scales == 0);
    std::uniform_real_distribution<float> xd(-2.0f, 2.0f);
    for (int m : {1, 16, 24, 65}) {
        std::vector<float> x(size_t(m) * k);
        for (auto& v : x) v = float(mx::float16_t(xd(rng)));
        auto X = mx::array(x.data(), {m, k}, mx::float32);
        auto ref = rows_of(nax_affine_gemm(w, X, false));
        auto qmm = rows_of(mx::astype(nax_affine_qmm(q, X), mx::float32));
        double w_qmm = 0.0, peak = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            peak = std::max(peak, double(std::abs(ref[i])));
            w_qmm = std::max(w_qmm, double(std::abs(ref[i] - qmm[i])));
        }
        const double rel_qmm = w_qmm / std::max(peak, 1e-6);
        ok = ok && (rel_qmm < 2e-3);

        if (m5_matrix_unit()) {
            auto mm = rows_of(nax_affine_matmul(w, X, false, m == 24));
            double w_mm = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) w_mm = std::max(w_mm, double(std::abs(ref[i] - mm[i])));
            const double rel_mm = w_mm / std::max(peak, 1e-6);
            ok = ok && (rel_mm < 2e-3);

            if (m == 16) {
                auto mm_inv = rows_of(nax_affine_matmul(w, X, false, false));
                for (int r = 0; r < m; ++r) {
                    auto one = rows_of(nax_affine_matmul(w, mx::array(x.data() + size_t(r) * k, {1, k}, mx::float32), false, false));
                    if (std::memcmp(one.data(), &mm_inv[size_t(r) * rows], size_t(rows) * sizeof(float)) != 0) ok = false;
                }
                auto sw = rows_of(nax_affine_swiglu(w, u, X));
                auto gv = rows_of(nax_affine_matmul(w, X, true)), uv = rows_of(nax_affine_matmul(u, X, true));
                double w_sw = 0.0, p_sw = 0.0;
                for (size_t i = 0; i < sw.size(); ++i) {
                    const float act = bf16_value(bf16_bits(gv[i] / (1.0f + std::exp(-gv[i]))));
                    const float rsw = float(mx::float16_t(bf16_value(bf16_bits(act * uv[i]))));
                    if (std::isinf(rsw) && std::isinf(sw[i]) && (rsw > 0) == (sw[i] > 0)) continue;
                    p_sw = std::max(p_sw, double(std::abs(rsw)));
                    w_sw = std::max(w_sw, double(std::abs(rsw - sw[i])));
                }
                for (int r = 0; r < m; ++r) {
                    auto one = rows_of(nax_affine_swiglu(w, u, mx::array(x.data() + size_t(r) * k, {1, k}, mx::float32)));
                    if (std::memcmp(one.data(), &sw[size_t(r) * rows], size_t(rows) * sizeof(float)) != 0) ok = false;
                }
                ok = ok && (w_sw / std::max(p_sw, 1e-6) < 1e-2);
            }

            std::vector<float> gv_in(size_t(m) * rows);
            for (auto& v : gv_in) v = float(mx::float16_t(xd(rng)));
            auto G = mx::array(gv_in.data(), {m, rows}, mx::float32);
            for (int ep : {0, 1, 2}) {
                auto pf = rows_of(mx::astype(
                    nax_affine_prefill(w, X, ep, ep ? std::optional<mx::array>(G) : std::nullopt, 32, 32, 4, 1, 1, 1),
                    mx::float32));
                double w_pf = 0.0, p_pf = 0.0;
                for (size_t i = 0; i < pf.size(); ++i) {
                    const float want = ep == 1 ? ref[i] * gv_in[i] / (1.0f + std::exp(-gv_in[i]))
                                     : (ep == 2 ? ref[i] + gv_in[i] : ref[i]);
                    p_pf = std::max(p_pf, double(std::abs(want)));
                    w_pf = std::max(w_pf, double(std::abs(want - pf[i])));
                }
                ok = ok && (w_pf / std::max(p_pf, 1e-6) < 2e-3);
            }
        }
    }
    std::printf("%s NAX_NON128 rows=%d k=%d group=%d bad_deq=%zu bad_words=%zu bad_scales=%zu\n",
                ok ? "PASS" : "FAIL", rows, k, group, bad_deq, bad_words, bad_scales);
    return ok;
}

bool run_from_quantized_padded(int rows, int align, int k, bool mxfp4, std::mt19937& rng) {
    const int expected_rows = ((rows + align - 1) / align) * align;
    const int group = mxfp4 ? 32 : 64;
    std::uniform_real_distribution<float> wd(-0.15f, 0.15f), xd(-1.5f, 1.5f);
    std::vector<float> w_raw(size_t(rows) * k);
    for (auto& v : w_raw) v = wd(rng);
    auto w_bf = mx::astype(mx::array(w_raw.data(), {rows, k}, mx::float32), mx::bfloat16);
    auto q = mx::quantize(w_bf, group, 4, mxfp4 ? "mxfp4" : "affine");
    mx::eval(q);
    NaxAffine nw = mxfp4 ? nax_mxfp4_from_quantized_padded(q[0], q[1], align)
                         : nax_affine_from_quantized_padded(q[0], q[1], q[2], group, align);
    bool ok = (nw.rows == expected_rows && nw.columns == k);
    auto deq_ref = mx::astype(mx::dequantize(q[0], q[1], mxfp4 ? std::nullopt : std::optional<mx::array>(q[2]),
                                             group, 4, mxfp4 ? "mxfp4" : "affine"), mx::float16);
    auto deq_got = nax_affine_dequant(nw);
    auto deq_active = mx::slice(deq_got, {0, 0}, {rows, k});
    auto deq_err = mx::max(mx::abs(mx::subtract(mx::astype(deq_active, mx::float32), mx::astype(deq_ref, mx::float32))));
    float pad_max = 0.0f;
    if (expected_rows > rows) {
        auto pad_slice = mx::slice(deq_got, {rows, 0}, {expected_rows, k});
        auto pm = mx::max(mx::abs(mx::astype(pad_slice, mx::float32)));
        mx::eval(pm);
        pad_max = pm.item<float>();
    }
    mx::eval(deq_err);
    ok = ok && deq_err.item<float>() < 1e-3f && pad_max == 0.0f;

    if (m5_matrix_unit()) {
        const int tn = (align % 64 == 0) ? 64 : 32;
        for (int m : {24, 65}) {
            std::vector<float> x_raw(size_t(m) * k);
            for (auto& v : x_raw) v = float(mx::float16_t(xd(rng)));
            auto X = mx::array(x_raw.data(), {m, k}, mx::float16);
            auto ref = rows_of(mx::astype(
                mx::quantized_matmul(X, q[0], q[1], mxfp4 ? std::nullopt : std::optional<mx::array>(q[2]),
                                     true, group, 4, mxfp4 ? "mxfp4" : "affine"),
                mx::float32));
            auto got_arr = m <= 32 ? nax_affine_matmul(nw, X, false, m > 16)
                                   : mx::astype(nax_affine_prefill(nw, X, 0, std::nullopt, 32, tn, 4, 1, 1, 1), mx::float32);
            auto got = rows_of(got_arr);
            double worst = 0.0, peak = 0.0, pad_out = 0.0;
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < rows; ++c) {
                    const double rv = ref[size_t(r) * rows + c], gv = got[size_t(r) * expected_rows + c];
                    peak = std::max(peak, std::abs(rv));
                    worst = std::max(worst, std::abs(rv - gv));
                }
                for (int c = rows; c < expected_rows; ++c)
                    pad_out = std::max(pad_out, std::abs(double(got[size_t(r) * expected_rows + c])));
            }
            ok = ok && (worst / std::max(peak, 1e-6) < 2e-3) && pad_out == 0.0;
        }
    }
    std::printf("%s NAX_PADDED rows=%d->%d align=%d k=%d mxfp4=%d deq_err=%.2e pad_max=%.2e\n",
                ok ? "PASS" : "FAIL", rows, expected_rows, align, k, int(mxfp4), deq_err.item<float>(), pad_max);
    return ok;
}

bool run_col_gemv(std::mt19937& rng) {
    // kind: 0 = affine (g=64), 1 = mxfp4 (g=32), 2 = tq4 (g=128)
    struct ShapeCase { int rows, k, kind; };
    bool ok = true;
    for (const ShapeCase& sc : {
             ShapeCase{256, 2048, 0},
             ShapeCase{256, 2048, 1},
             ShapeCase{256, 2048, 2},
             ShapeCase{248320, 128, 1},
             ShapeCase{256, 512, 0},
         }) {
        NaxAffine w = [&]() -> NaxAffine {
            if (sc.kind == 2) {
                std::vector<uint8_t> codes(size_t(sc.rows) * (sc.k / 2));
                for (auto& c : codes) c = uint8_t(rng());
                std::vector<mx::float16_t> scales(size_t(sc.rows) * (sc.k / 128));
                for (auto& v : scales) v = mx::float16_t(0.01f + float(rng() % 100) * 4e-4f);
                return nax_from_tq4(Tq4Weights{mx::array(codes.data(), {sc.rows, sc.k / 2}, mx::uint8),
                                               mx::array(scales.data(), {sc.rows, sc.k / 128}, mx::float16), true});
            }
            if (sc.kind == 1) {
                std::vector<uint32_t> wv(size_t(sc.rows) * (sc.k / 8), 0u);
                for (auto& u : wv) u = uint32_t(rng());
                std::vector<uint8_t> sv(size_t(sc.rows) * (sc.k / 32));
                for (auto& s : sv) s = uint8_t(120 + (rng() % 8));
                return nax_mxfp4_from_quantized(mx::array(wv.data(), {sc.rows, sc.k / 8}, mx::uint32),
                                                mx::array(sv.data(), {sc.rows, sc.k / 32}, mx::uint8));
            }
            std::vector<uint8_t> codes(size_t(sc.rows) * sc.k);
            for (auto& c : codes) c = uint8_t(rng() & 15u);
            std::uniform_real_distribution<float> sd(0.002f, 0.02f), bd(-0.15f, 0.15f);
            std::vector<uint16_t> s(size_t(sc.rows) * (sc.k / 64)), b(s.size());
            for (size_t i = 0; i < s.size(); ++i) { s[i] = bf16_bits(sd(rng)); b[i] = bf16_bits(bd(rng)); }
            return nax_affine_load(nax_affine_pack(codes, s, b, sc.rows, sc.k, 4, 64), sc.rows, sc.k, 4, 64);
        }();
        auto deq_f32 = mx::astype(nax_affine_dequant(w), mx::float32);
        mx::eval(deq_f32);

        std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
        std::vector<float> x16_raw(size_t(16) * sc.k);
        for (auto& v : x16_raw) v = xd(rng);
        auto X_base = mx::array(x16_raw.data(), {16, sc.k}, mx::float32);

        for (mx::Dtype in_dt : {mx::float16, mx::bfloat16, mx::float32}) {
            auto X16 = mx::astype(X_base, in_dt);
            mx::eval(X16);
            auto ref16 = rows_of(mx::matmul(mx::astype(X16, mx::float32), mx::transpose(deq_f32)));

            for (int out_mode : {0, 1, 2}) {
                const mx::Dtype want_dt = out_mode == 1 ? mx::float16 : (out_mode == 2 ? mx::bfloat16 : mx::float32);
                const bool round_bf16 = (out_mode == 2);
                std::vector<mx::array> y_m1;
                y_m1.reserve(16);
                for (int r = 0; r < 16; ++r) {
                    y_m1.push_back(nax_affine_col(w, mx::slice(X16, {r, 0}, {r + 1, sc.k}), round_bf16, out_mode));
                }
                mx::eval(y_m1);

                for (int m : {1, 4, 8, 16}) {
                    if (sc.rows == 248320 && in_dt != mx::float16 && m > 1 && m < 16) continue;
                    auto ym = nax_affine_col(w, mx::slice(X16, {0, 0}, {m, sc.k}), round_bf16, out_mode);
                    mx::eval(ym);
                    bool dt_ok = (ym.dtype() == want_dt && ym.shape() == mx::Shape{m, sc.rows});
                    size_t row_mis = 0;
                    for (int r = 0; r < m; ++r) {
                        if (!mx::array_equal(mx::slice(ym, {r, 0}, {r + 1, sc.rows}), y_m1[size_t(r)]).item<bool>()) {
                            ++row_mis;
                        }
                    }
                    double worst = 0.0, peak = 0.0;
                    if (m == 16) {
                        auto got = rows_of(ym);
                        for (size_t i = 0; i < got.size(); ++i) {
                            peak = std::max(peak, double(std::abs(ref16[i])));
                            worst = std::max(worst, double(std::abs(ref16[i] - got[i])));
                        }
                    }
                    const double tol = (out_mode == 2 || round_bf16) ? 2e-2 : (out_mode == 1 ? 5e-3 : 2e-3);
                    const double rel = m == 16 ? worst / std::max(peak, 1e-6) : 0.0;
                    const bool pass = dt_ok && row_mis == 0 && (m != 16 || rel < tol);
                    if (!pass || (m == 16 && out_mode == 0 && in_dt == mx::float16)) {
                        std::printf("%s NAX_COL rows=%d k=%d kind=%d in=%s m=%d om=%d rel=%.3e row_mis=%zu\n",
                                    pass ? "PASS" : "FAIL", sc.rows, sc.k, sc.kind,
                                    in_dt == mx::float16 ? "f16" : (in_dt == mx::bfloat16 ? "bf16" : "f32"),
                                    m, out_mode, rel, row_mis);
                    }
                    ok = ok && pass;
                }
            }
        }
    }
    return ok;
}

bool run_prefill_int8(std::mt19937& rng) {
    if (!m5_matrix_unit()) return true;
    struct I8Case { int rows, k, tn; bool tq4; };
    bool ok = true;
    for (const I8Case& sc : {
             I8Case{256, 512, 64, false},
             I8Case{256, 512, 64, true},
             I8Case{288, 256, 32, false},
         }) {
        NaxAffine w = [&]() -> NaxAffine {
            if (sc.tq4) {
                std::vector<uint8_t> codes(size_t(sc.rows) * (sc.k / 2));
                for (auto& c : codes) c = uint8_t(rng());
                std::vector<mx::float16_t> scales(size_t(sc.rows) * (sc.k / 128));
                for (auto& v : scales) v = mx::float16_t(0.01f + float(rng() % 100) * 4e-4f);
                return nax_from_tq4(Tq4Weights{mx::array(codes.data(), {sc.rows, sc.k / 2}, mx::uint8),
                                               mx::array(scales.data(), {sc.rows, sc.k / 128}, mx::float16), true});
            }
            std::vector<uint32_t> wv(size_t(sc.rows) * (sc.k / 8), 0u);
            for (auto& u : wv) u = uint32_t(rng());
            std::vector<uint8_t> sv(size_t(sc.rows) * (sc.k / 32));
            for (auto& s : sv) s = uint8_t(120 + (rng() % 8));
            return nax_mxfp4_from_quantized(mx::array(wv.data(), {sc.rows, sc.k / 8}, mx::uint32),
                                            mx::array(sv.data(), {sc.rows, sc.k / 32}, mx::uint8));
        }();
        std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
        for (int m : {128, 257}) {
            std::vector<float> xv(size_t(m) * sc.k), gv(size_t(m) * sc.rows);
            for (auto& v : xv) v = xd(rng);
            for (auto& v : gv) v = xd(rng);
            auto X_f32 = mx::array(xv.data(), {m, sc.k}, mx::float32);
            auto G_f16 = mx::astype(mx::array(gv.data(), {m, sc.rows}, mx::float32), mx::float16);
            for (mx::Dtype in_dt : {mx::float16, mx::bfloat16}) {
                auto X = mx::astype(X_f32, in_dt);
                auto qx = nax_affine_quantize_int8(X, 128, w.mxfp4 ? 0.5f : 1.0f);
                const bool qx_ok = qx.codes.dtype() == mx::int8 && qx.scales.dtype() == mx::float32 &&
                                   qx.rows == m && qx.columns == sc.k && qx.mp == ((m + 127) / 128) * 128;
                ok = ok && qx_ok;

                for (int ep : {0, 1, 2}) {
                    std::optional<mx::array> aux = ep ? std::optional<mx::array>(G_f16) : std::nullopt;
                    auto ref = rows_of(mx::astype(nax_affine_prefill(w, X, ep, aux, 32, sc.tn, 4, 1, 1, 1), mx::float32));
                    for (int out_mode : {0, 1, 2}) {
                        const mx::Dtype want_dt = out_mode == 1 ? mx::float16 : (out_mode == 2 ? mx::bfloat16 : mx::float32);
                        auto r1 = nax_affine_prefill_int8_q(w, qx, ep, aux, out_mode, 32, sc.tn, 4, 1);
                        auto r2 = nax_affine_prefill_int8(w, X, ep, aux, out_mode, 32, sc.tn, 4, 1);
                        const bool eq = mx::array_equal(r1, r2).item<bool>();
                        const bool fin = mx::all(mx::isfinite(r1)).item<bool>();
                        const bool dt_ok = r1.dtype() == want_dt && r1.shape() == mx::Shape{m, sc.rows};
                        auto got = rows_of(r1);
                        double worst = 0.0, peak = 0.0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            peak = std::max(peak, double(std::abs(ref[i])));
                            worst = std::max(worst, double(std::abs(ref[i] - got[i])));
                        }
                        const double rel = worst / std::max(peak, 1e-6);
                        const bool pass = dt_ok && eq && fin && rel < 3e-2;
                        if (!pass || (ep == 0 && out_mode == 1 && in_dt == mx::float16)) {
                            std::printf("%s NAX_PREFILL_INT8 rows=%d k=%d tn=%d tq4=%d m=%d in=%s ep=%d om=%d rel=%.3e eq=%d fin=%d\n",
                                        pass ? "PASS" : "FAIL", sc.rows, sc.k, sc.tn, int(sc.tq4), m,
                                        in_dt == mx::float16 ? "f16" : "bf16", ep, out_mode, rel, int(eq), int(fin));
                        }
                        ok = ok && pass;
                    }
                }
            }
        }
    }
    return ok;
}

// nax_nopad switch: for each m, the overlap path (force_nopad=true) must produce bit-identical output to the padded path.
// Tests both nax_affine_prefill (MXFP4, row-tile sgs=4 rs=16 tile=64) and nax_affine_hc_up_mix_prefill.
bool run_nopad_check(std::mt19937& rng) {
    // FFN-gate shape [17408, 2048] MXFP4 (like Qwen4-35B GDN qkvz)
    const int rows = 17408, k = 2048, hc = 4, hidden = rows / hc;
    std::vector<uint32_t> wv(size_t(rows) * (k / 8), 0u);
    for (auto& w : wv) w = rng();
    std::vector<uint8_t> sv(size_t(rows) * (k / 32));
    for (auto& s : sv) s = uint8_t(120 + (rng() % 8));
    auto w = nax_mxfp4_from_quantized(mx::array(wv.data(), {rows, k / 8}, mx::uint32),
                                      mx::array(sv.data(), {rows, k / 32}, mx::uint8));
    std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
    bool all_ok = true;
    for (int m : {3943, 3956, 3331, 2549, 257, 4096}) {
        std::vector<float> xv(size_t(m) * k), nv(size_t(m) * hc * hidden);
        for (auto& v : xv) v = float(mx::float16_t(xd(rng)));
        for (auto& v : nv) v = float(mx::float16_t(xd(rng)));
        auto X = mx::astype(mx::array(xv.data(), {m, k}, mx::float32), mx::float16);
        auto N = mx::astype(mx::array(nv.data(), {m, hc, hidden}, mx::float32), mx::float16);
        // nax_affine_prefill: padded vs nopad (force_nopad=true)
        auto ypad = nax_affine_prefill(w, X, 0, std::nullopt, 32, 64, 4, 1, 1, 1, false);
        auto ynop = nax_affine_prefill(w, X, 0, std::nullopt, 32, 64, 4, 1, 1, 1, true);
        bool eq_pf = mx::array_equal(ypad, ynop).item<bool>();
        // nax_affine_hc_up_mix_prefill: padded vs nopad
        auto hpad = nax_affine_hc_up_mix_prefill(w, N, X, hc, 1, false);
        auto hnop = nax_affine_hc_up_mix_prefill(w, N, X, hc, 1, true);
        bool eq_hc = mx::array_equal(hpad, hnop).item<bool>();
        bool ok = eq_pf && eq_hc;
        all_ok = all_ok && ok;
        std::printf("%s NAX_NOPAD_CHECK m=%d pf_bit_identical=%s hc_bit_identical=%s\n",
                    ok ? "PASS" : "FAIL", m, eq_pf ? "yes" : "NO", eq_hc ? "yes" : "NO");
    }
    return all_ok;
}

int main() {
    std::mt19937 rng(7);
    bool ok = run(256, 512, 4, 128, rng) && run(128, 256, 4, 64, rng) && run(256, 512, 6, 64, rng) && run_invariance(5120, 17408, rng) && run_invariance(1024, 5120, rng) && run_select(6, 64, rng) && run_select(4, 128, rng) && run_tq4(256, 512, rng) && run_tq4(5120, 2048, rng) && run_rotate(rng) && run_q6(256, 512, rng) && run_q6(2048, 5120, rng) && run_gemm(256, 512, 4, 128, rng) && run_gemm(256, 512, 6, 64, rng) && run_gemm(1024, 5120, 4, 128, rng) && run_embedding(rng) && run_from_quantized(256, 512, rng) && run_from_quantized(16384 + 512, 1024, rng) && run_to_mlx(256, 512, 64, rng) && run_to_mlx(256, 512, 128, rng) && run_to_mlx(5120, 2048, 64, rng) && run_prefill(256, 512, 64, false, 1910, rng) && run_prefill(5120, 2048, 64, false, 300, rng) && run_prefill(256, 512, 128, true, 77, rng) && run_prefill(256, 512, 64, false, 2048, rng) && run_prefill(256, 512, 128, true, 256, rng) && run_swiglu(256, 512, false, rng) && run_swiglu(256, 512, true, rng) && run_swiglu(17408, 5120, false, rng) && run_swiglu(17408, 5120, true, rng) &&
        run_row_invariance(5120, 17408, false, rng) && run_row_invariance(5120, 17408, true, rng) &&
        run_ffn_fallback(5120, 17408, false, rng) && run_ffn_fallback(5120, 17408, true, rng) &&
        run_rows32(17408, 5120, false, rng) && run_rows32(5120, 17408, false, rng) && run_rows32(17408, 5120, true, rng) && run_rows32(5120, 17408, true, rng) &&
        run_hc_up_mix_prefill(256, 4, 2048, 256, false, rng) && run_hc_up_mix_prefill(2048, 4, 2048, 256, true, rng) &&
        run_non128_rows(32, 256, 64, rng) && run_non128_rows(96, 256, 64, rng) && run_non128_rows(288, 256, 64, rng) &&
        run_from_quantized_padded(257, 32, 256, false, rng) && run_from_quantized_padded(257, 32, 256, true, rng) &&
        run_from_quantized_padded(96, 128, 256, false, rng) && run_from_quantized_padded(96, 128, 256, true, rng) &&
        run_hc_split_rows() && run_col_gemv(rng) && run_prefill_int8(rng) && run_nopad_check(rng);
    bench_gemm(17408, 5120, rng);
    bench_gemm(5120, 17408, rng);
    bench_rows(17408, 5120, rng);
    bench_rows(5120, 17408, rng);
    bench_rows(5120, 5120, rng);
    bench_staged(17408, 5120, rng);
    bench_staged(5120, 17408, rng);
    std::puts(ok ? "MLX_NAX_AFFINE_PASS" : "MLX_NAX_AFFINE_FAIL");
    return ok ? 0 : 1;
}
