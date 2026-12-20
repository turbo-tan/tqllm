// CPU K-quant expert matvec (src/experts/cpu_kquant.hpp): the AVX2 path equals the portable one, both stay within the
// int8-activation error of an fp32 dot on dequantize_host's values, for Q2_K / Q3_K / Q4_K / Q5_K / Q6_K; the native K4 / K5 /
// K6 layouts (the pinned host-expert set, packed by the loaders' kpack.hpp) give the GGUF blocks' results bit for bit, on
// both paths; speed on an expert-sized matrix.
#include "../src/experts/cpu_kquant.hpp"
#include "dequant.hpp"
#include "kpack.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
static int failures = 0;
int main() {
    std::mt19937 rng(7);
    const int rows = 64, cols = 4096;
    {
        // The last Inkling activation block is short. Its unused group sums
        // must be zero, including when the output object is reused.
        const int width = 1152;
        std::vector<float> activations(width);
        for (auto & value : activations) value = float(int(rng() % 4097) - 2048) / 512.f;
        std::fill_n(activations.begin(), 256, 0.f);
        tqllm::cpu::Xq xq;
        xq.sum16.assign(80, -1);
        tqllm::cpu::quantize_x(activations.data(), width, xq);
        for (int offset = 0; offset < width; offset += 256) {
            const int n = std::min(256, width - offset);
            float maxabs = 0;
            for (int j = 0; j < n; ++j) maxabs = std::max(maxabs, std::abs(activations[offset + j]));
            const float scale = maxabs / 127.f;
            const float inv = scale > 0.f ? 1.f / scale : 0.f;
            bool same = scale == xq.d[offset / 256];
            for (int g = 0; g < 16; ++g) {
                int sum = 0;
                for (int j = g * 16; j < (g + 1) * 16 && j < n; ++j) {
                    const long v = std::clamp(std::lrintf(activations[offset + j] * inv), -127l, 127l);
                    same &= v == xq.q[offset + j];
                    sum += int(v);
                }
                same &= sum == xq.sum16[offset / 16 + g];
            }
            if (!same) {
                std::fprintf(stderr, "FAIL Inkling activation quantization block %d\n", offset / 256);
                ++failures;
            }
        }
    }

    for (uint32_t type : {10u, 11u, 12u, 13u, 14u}) {
        const int64_t rb = tqllm::cpu::kq_row_bytes(type, cols);
        std::vector<uint8_t> W(size_t(rb * rows));
        for (auto & b : W) b = uint8_t(rng());
        const int bb = int(rb / (cols / 256));
        for (int64_t blk = 0; blk < int64_t(W.size()) / bb; ++blk) {  // sane fp16 scales (random bytes can be inf / nan)
            uint8_t * p = W.data() + blk * bb;
            const uint16_t d = uint16_t(0x1400 + rng() % 0x0800), m = uint16_t(0x1000 + rng() % 0x0800);
            const int off = type == 10 ? 80 : type == 11 ? 108 : type == 14 ? 208 : 0;
            std::memcpy(p + off, &d, 2);
            if (type != 11 && type != 14) std::memcpy(p + off + 2, &m, 2);
        }
        std::vector<float> x(cols), wrow(cols);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = nd(rng);
        tqllm::cpu::Xq xq;
        tqllm::cpu::quantize_x(x.data(), cols, xq);
        std::vector<float> fast(rows), ref(rows);
        tqllm::cpu::kq_matvec(type, W.data(), cols, xq, 0, rows, fast.data());
        tqllm::cpu::kq_matvec_scalar(type, W.data(), cols, xq, 0, rows, ref.data());
        double worst = 0, scale = 0;
        for (int r = 0; r < rows; ++r) {
            tqllm::dequantize_host(type, W.data() + r * rb, wrow.data(), cols);
            double exact = 0;
            for (int c = 0; c < cols; ++c) exact += double(wrow[c]) * x[c];
            worst = std::max(worst, std::fabs(double(fast[r]) - exact));
            scale = std::max(scale, std::fabs(exact));
            // the AVX2 build contracts d * isum - dmin * msum into FMAs, the portable one may not: the two can differ in the last bits
            // of a cancelling difference, so the bar is relative to the row scale
            if (std::fabs(fast[r] - ref[r]) > 1e-4f * std::max(1.f, std::fabs(ref[r]))) { std::fprintf(stderr, "FAIL type %u row %d: avx2 %g vs scalar %g\n", type, r, fast[r], ref[r]); ++failures; break; }
        }
        const double rel = worst / std::max(scale, 1e-9);
        std::printf("type %u: max |kq - fp32 dot| %.3g of %.3g (%.2f %%)\n", type, worst, scale, 100 * rel);
        if (rel > 0.02) { std::fprintf(stderr, "FAIL type %u: error %.3f %% over 2 %%\n", type, 100 * rel); ++failures; }
    }
    // NVFP4 (Inkling-2's experts): 2304 columns and 1152 (an activation block of 128 at the end); AVX2 == portable bit for bit
    for (int C : {2304, 1152}) {
        const int R = 48;
        const int64_t rb = tqllm::cpu::kq_row_bytes(40, C);
        std::vector<uint8_t> W(size_t(rb * R));
        for (auto & b : W) b = uint8_t(rng());
        for (int64_t blk = 0; blk < int64_t(W.size()) / 36; ++blk)
            for (int g = 0; g < 4; ++g) W[size_t(blk * 36 + g)] = uint8_t(0x20 + rng() % 0x30);  // scales 2^-3 .. 2^3
        std::vector<float> x(C), wrow(C), fast(R), ref(R);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = nd(rng);
        tqllm::cpu::Xq xq;
        tqllm::cpu::quantize_x(x.data(), C, xq);
        tqllm::cpu::kq_matvec(40, W.data(), C, xq, 0, R, fast.data());
        tqllm::cpu::kq_matvec_scalar(40, W.data(), C, xq, 0, R, ref.data());
        if (std::memcmp(fast.data(), ref.data(), size_t(R) * 4)) { std::fprintf(stderr, "FAIL NVFP4 %d cols: avx2 != scalar\n", C); ++failures; }
        double worst = 0, scale = 0;
        for (int r = 0; r < R; ++r) {
            tqllm::dequantize_host(40, W.data() + r * rb, wrow.data(), C);
            double exact = 0;
            for (int c = 0; c < C; ++c) exact += double(wrow[c]) * x[c];
            worst = std::max(worst, std::fabs(double(fast[r]) - exact));
            scale = std::max(scale, std::fabs(exact));
        }
        std::printf("NVFP4 %d cols: max |kq - fp32 dot| %.3g of %.3g (%.2f %%)\n", C, worst, scale, 100 * worst / scale);
        if (worst > 0.02 * scale) { std::fprintf(stderr, "FAIL NVFP4 %d cols: error over 2 %%\n", C); ++failures; }
    }
    // MXFP4 (type 39, DSpark routed experts): block 32 and 256, AVX2 == portable bit for bit, kq_matmul m=1..6 == kq_matvec
    // Includes C=320 (10 blocks = 2x4 + 2 tail) and odd R=37 to exercise both 4-block and 2-row unroll tails.
    for (int C : {5120, 2304, 320, 64}) {
        const int R = (C == 320) ? 37 : 48;
        const int64_t rb = tqllm::cpu::kq_row_bytes(39, C);
        std::vector<uint8_t> W(size_t(rb * R));
        for (auto & b : W) b = uint8_t(rng());
        for (int64_t blk = 0; blk < int64_t(W.size()) / 17; ++blk)
            W[size_t(blk * 17)] = uint8_t(124 + rng() % 8);  // E8M0 scales 2^-4 .. 2^3
        for (int ablk : {32, 256}) {
            if (C < ablk) continue;
            std::vector<float> x(static_cast<size_t>(C)), wrow(static_cast<size_t>(C)), fast(R), ref(R);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto & v : x) v = nd(rng);
            tqllm::cpu::Xq xq;
            tqllm::cpu::quantize_x(x.data(), C, xq, ablk);
            tqllm::cpu::kq_matvec(39, W.data(), C, xq, 0, R, fast.data());
            tqllm::cpu::kq_matvec_scalar(39, W.data(), C, xq, 0, R, ref.data());
            if (std::memcmp(fast.data(), ref.data(), size_t(R) * 4)) {
                std::fprintf(stderr, "FAIL MXFP4 %d cols blk=%d: avx2 != scalar\n", C, ablk); ++failures;
            }
            double worst = 0, scale = 0;
            for (int r = 0; r < R; ++r) {
                tqllm::dequantize_host(39, W.data() + r * rb, wrow.data(), C);
                double exact = 0;
                for (int c = 0; c < C; ++c) exact += double(wrow[size_t(c)]) * x[size_t(c)];
                worst = std::max(worst, std::fabs(double(fast[size_t(r)]) - exact));
                scale = std::max(scale, std::fabs(exact));
            }
            const double bar = (ablk == 32 ? 0.015 : 0.025) * std::max(scale, 1e-9);
            if (worst > bar) {
                std::fprintf(stderr, "FAIL MXFP4 %d cols blk=%d: error %.3f %%\n", C, ablk, 100 * worst / std::max(scale, 1e-9));
                ++failures;
            }
            for (int M : {1, 2, 3, 4, 5, 6}) {
                std::vector<tqllm::cpu::Xq> xs(static_cast<size_t>(M));
                std::vector<std::vector<float>> ym(static_cast<size_t>(M), std::vector<float>(R)),
                    yv(static_cast<size_t>(M), std::vector<float>(R));
                std::vector<const tqllm::cpu::Xq *> xp;
                std::vector<float *> yp;
                for (int j = 0; j < M; ++j) {
                    std::vector<float> xv(static_cast<size_t>(C));
                    for (auto & v : xv) v = nd(rng);
                    tqllm::cpu::quantize_x(xv.data(), C, xs[size_t(j)], ablk);
                    xp.push_back(&xs[size_t(j)]);
                    yp.push_back(ym[size_t(j)].data());
                    tqllm::cpu::kq_matvec(39, W.data(), C, xs[size_t(j)], 0, R, yv[size_t(j)].data());
                }
                tqllm::cpu::kq_matmul(39, W.data(), C, xp.data(), M, 0, R, yp.data());
                for (int j = 0; j < M; ++j) {
                    if (std::memcmp(ym[size_t(j)].data(), yv[size_t(j)].data(), size_t(R) * 4)) {
                        std::fprintf(stderr, "FAIL MXFP4 %d cols blk=%d M=%d tok=%d: matmul != matvec\n", C, ablk, M, j);
                        ++failures;
                    }
                }
            }
        }
    }
    {   // Q8_0 experts: signed extrema and an incomplete 256-value activation block.
        constexpr int cols = 1152, rows = 11;
        const auto rb = tqllm::cpu::kq_row_bytes(8, cols);
        std::vector<uint8_t> weights(rb * rows);
        for (size_t i = 0; i < weights.size(); i += 34) {
            const uint16_t scale = uint16_t(0x1800 + rng() % 0x1000);
            std::memcpy(weights.data() + i, &scale, 2);
            for (int j = 0; j < 32; ++j) weights[i + 2 + j] = uint8_t(rng());
            weights[i + 2] = 0x80;
        }
        std::vector<float> activations(cols), fast(rows), scalar(rows), unpacked(cols);
        for (float & value : activations) value = std::uniform_real_distribution<float>(-2, 2)(rng);
        tqllm::cpu::Xq x;
        tqllm::cpu::quantize_x(activations.data(), cols, x);
        tqllm::cpu::kq_matvec(8, weights.data(), cols, x, 2, rows, fast.data());
        tqllm::cpu::kq_matvec_scalar(8, weights.data(), cols, x, 2, rows, scalar.data());
        if (std::memcmp(fast.data(), scalar.data(), (rows - 2) * sizeof(float))) {
            std::fprintf(stderr, "FAIL Q8_0 AVX2 != scalar\n");
            ++failures;
        }
        for (int r = 2; r < rows; ++r) {
            tqllm::dequantize_host(8, weights.data() + r * rb, unpacked.data(), cols);
            double expected = 0, magnitude = 0;
            for (int i = 0; i < cols; ++i) {
                const double term = double(unpacked[i]) * x.d[i / 256] * x.q[i];
                expected += term;
                magnitude += std::abs(term);
            }
            if (std::abs(fast[r - 2] - expected) > magnitude * 1e-6) {
                std::fprintf(stderr, "FAIL Q8_0 CPU expert oracle\n");
                ++failures;
            }
        }
    }
    // native layouts: Q4_K -> K4, Q5_K -> K5, Q6_K -> K6, rows [5, 37) of 64 (row addressing), x over 4096 and 512 values
    for (const uint32_t gg : {12u, 13u, 14u})
        for (const int kc : {4096, 512}) {
            const uint32_t kt = gg == 12 ? tqllm::cpu::kK4 : gg == 13 ? tqllm::cpu::kK5 : tqllm::cpu::kK6;
            const int64_t rb = tqllm::cpu::kq_row_bytes(gg, kc), nb = int64_t(rows) * kc / 256, bb = rb / (kc / 256);
            std::vector<uint8_t> W(size_t(rb * rows));
            for (auto & b : W) b = uint8_t(rng());
            for (int64_t blk = 0; blk < nb; ++blk) {
                uint8_t * p = W.data() + blk * bb;
                const uint16_t d = uint16_t(0x1400 + rng() % 0x0800), m = uint16_t(0x1000 + rng() % 0x0800);
                std::memcpy(p + (gg == 14 ? 208 : 0), &d, 2);
                if (gg != 14) std::memcpy(p + 2, &m, 2);
            }
            const int cb = int(tqllm::cpu::kq_row_bytes(kt, 256)), ab = int(tqllm::cpu::kq_aux_row_bytes(kt, 256));
            std::vector<uint8_t> codes(size_t(nb * cb)), aux(size_t(nb * ab));
            for (int64_t blk = 0; blk < nb; ++blk) {
                const uint8_t * src = W.data() + blk * bb;
                uint8_t * c = codes.data() + blk * cb, * a = aux.data() + blk * ab;
                if (gg == 12) tqllm::kpack::q4k(src, c, a);
                else if (gg == 13) tqllm::kpack::q5k(src, c, a);
                else tqllm::kpack::q6k(src, c, a);
            }
            std::vector<float> x(static_cast<size_t>(kc));
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto & v : x) v = nd(rng);
            tqllm::cpu::Xq xq;
            tqllm::cpu::quantize_x(x.data(), kc, xq);
            const int r0 = 5, r1 = 37;
            std::vector<float> g_fast(r1 - r0), g_ref(r1 - r0), k_fast(r1 - r0), k_ref(r1 - r0);
            tqllm::cpu::kq_matvec(gg, W.data(), kc, xq, r0, r1, g_fast.data());
            tqllm::cpu::kq_matvec_scalar(gg, W.data(), kc, xq, r0, r1, g_ref.data());
            tqllm::cpu::kq_matvec(kt, codes.data(), aux.data(), kc, xq, r0, r1, k_fast.data());
            tqllm::cpu::kq_matvec_scalar(kt, codes.data(), aux.data(), kc, xq, r0, r1, k_ref.data());
            const bool ok_fast = !std::memcmp(g_fast.data(), k_fast.data(), g_fast.size() * 4);
            const bool ok_ref = !std::memcmp(g_ref.data(), k_ref.data(), g_ref.size() * 4);
            std::printf("type %u as engine %u, %d cols: avx2 %s, scalar %s\n", gg, kt, kc, ok_fast ? "bit-identical" : "DIFFERS",
                        ok_ref ? "bit-identical" : "DIFFERS");
            if (!ok_fast || !ok_ref) ++failures;
        }
    {  // speed: one GLM expert gate matrix, 2048 x 4096 Q2_K, single thread
        const int R = 2048, C = 4096;
        std::vector<uint8_t> W(size_t(tqllm::cpu::kq_row_bytes(10, C) * R), 0x55);
        std::vector<float> x(C, 0.5f), y(R);
        tqllm::cpu::Xq xq;
        tqllm::cpu::quantize_x(x.data(), C, xq);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) tqllm::cpu::kq_matvec(10, W.data(), C, xq, 0, R, y.data());
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 20;
        std::printf("Q2_K 2048x4096, one thread: %.2f ms (%.1f GB/s)\n", s * 1e3, double(W.size()) / s / 1e9);
    }
    {  // kq_matmul == kq_matvec per token (bit for bit), and its speed on a 35B expert (512 x 2048 Q4_K / 2048 x 512 Q5_K, Q6_K)
        for (uint32_t type : {12u, 13u, 14u, 40u}) {
            const std::pair<int, int> shapes[] = {
                type == 40 ? std::pair{1152, 2304} : std::pair{512, 2048},
                type == 40 ? std::pair{2304, 1152} : std::pair{2048, 512}
            };
            for (const auto & [R, C] : shapes) {
                const int64_t rb = tqllm::cpu::kq_row_bytes(type, C);
                std::vector<uint8_t> W(size_t(rb * R));
                for (auto & b : W) b = uint8_t(rng());
                const int bb = int(rb / (C / 256));
                for (int64_t blk = 0; type != 40 && blk < int64_t(W.size()) / bb; ++blk) {
                    const uint16_t h = uint16_t(0x1400 + rng() % 0x400);
                    std::memcpy(&W[size_t(blk * bb) + (type == 14 ? 208 : 0)], &h, 2);
                    if (type != 14) std::memcpy(&W[size_t(blk * bb) + 2], &h, 2);
                }
                const int M = 7;  // the 4-, 2- and 1-token passes
                std::vector<tqllm::cpu::Xq> xs(M);
                std::vector<std::vector<float>> ym(M, std::vector<float>(R)), yv(M, std::vector<float>(R));
                std::vector<const tqllm::cpu::Xq *> xp;
                std::vector<float *> yp;
                for (int j = 0; j < M; ++j) {
                    std::vector<float> x(C);
                    for (auto & v : x) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
                    tqllm::cpu::quantize_x(x.data(), C, xs[size_t(j)]);
                    xp.push_back(&xs[size_t(j)]); yp.push_back(ym[size_t(j)].data());
                    tqllm::cpu::kq_matvec(type, W.data(), C, xs[size_t(j)], 0, R, yv[size_t(j)].data());
                }
                tqllm::cpu::kq_matmul(type, W.data(), C, xp.data(), M, 0, R, yp.data());
                for (int j = 0; j < M; ++j)
                    if (std::memcmp(ym[size_t(j)].data(), yv[size_t(j)].data(), size_t(R) * 4)) {
                        std::fprintf(stderr, "FAIL type %u %dx%d: kq_matmul token %d != kq_matvec\n", type, R, C, j); ++failures;
                    }
                const auto t0 = std::chrono::steady_clock::now();
                const int reps = 20;
                for (int i = 0; i < reps; ++i) tqllm::cpu::kq_matmul(type, W.data(), C, xp.data(), M, 0, R, yp.data());
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
                std::printf("kq_matmul type %u %dx%d x %d tokens, one thread: %.3f ms, %.1f GMAC/s\n", type, R, C, M, sec * 1e3,
                            double(R) * C * M / sec / 1e9);
            }
        }
    }
    {  // the same expert in the pinned K4 / K5 layout
        std::vector<uint8_t> gu(size_t(tqllm::cpu::kq_row_bytes(tqllm::cpu::kK4, 2048) * 1024), 0x37), ga(size_t(tqllm::cpu::kq_aux_row_bytes(tqllm::cpu::kK4, 2048) * 1024), 0x11);
        std::vector<uint8_t> dn(size_t(tqllm::cpu::kq_row_bytes(tqllm::cpu::kK5, 512) * 2048), 0x37), da(size_t(tqllm::cpu::kq_aux_row_bytes(tqllm::cpu::kK5, 512) * 2048), 0x11);
        std::vector<float> x(2048, 0.25f), y(2048);
        tqllm::cpu::Xq xq, aq;
        tqllm::cpu::quantize_x(x.data(), 2048, xq);
        tqllm::cpu::quantize_x(x.data(), 512, aq);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 50; ++i) {
            tqllm::cpu::kq_matvec(tqllm::cpu::kK4, gu.data(), ga.data(), 2048, xq, 0, 1024, y.data());
            tqllm::cpu::kq_matvec(tqllm::cpu::kK5, dn.data(), da.data(), 512, aq, 0, 2048, y.data());
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 50;
        std::printf("K4/K5 expert (pinned layout), one thread: %.0f us (%.1f GB/s)\n", s * 1e6, double(gu.size() + ga.size() + dn.size() + da.size()) / s / 1e9);
    }
    {  // Split bank layouts kMxfp4Split and kQ8e match raw kMXFP4 and kQ8 bit-for-bit across scalar, AVX2, and m = 1..7
        constexpr int R = 48, C = 512, r0 = 5, r1 = 41, M = 7;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<tqllm::cpu::Xq> xs(M);
        std::vector<const tqllm::cpu::Xq *> xp(M);
        for (int j = 0; j < M; ++j) {
            std::vector<float> x(C);
            for (auto & v : x) v = nd(rng);
            tqllm::cpu::quantize_x(x.data(), C, xs[size_t(j)], 32);
            xp[size_t(j)] = &xs[size_t(j)];
        }
        // kMxfp4Split vs kMXFP4 (39)
        {
            const int nb = R * (C / 32);
            std::vector<uint8_t> raw(size_t(nb) * 17u), w(size_t(nb) * 16u), aux(static_cast<size_t>(nb), 0);
            for (int b = 0; b < nb; ++b) {
                raw[size_t(b) * 17u] = uint8_t(118 + rng() % 14);
                aux[size_t(b)] = raw[size_t(b) * 17u];
                for (int k = 0; k < 16; ++k) {
                    const uint8_t q = uint8_t(rng());
                    raw[size_t(b) * 17u + 1u + size_t(k)] = q;
                    w[size_t(b) * 16u + size_t(k)] = q;
                }
            }
            for (int m = 1; m <= M; ++m) {
                std::vector<std::vector<float>> yr(size_t(m), std::vector<float>(size_t(r1 - r0)));
                std::vector<std::vector<float>> ys(size_t(m), std::vector<float>(size_t(r1 - r0)));
                std::vector<float *> yrp(static_cast<size_t>(m), nullptr), ysp(static_cast<size_t>(m), nullptr);
                for (int j = 0; j < m; ++j) { yrp[size_t(j)] = yr[size_t(j)].data(); ysp[size_t(j)] = ys[size_t(j)].data(); }
                tqllm::cpu::kq_matmul(39, raw.data(), nullptr, C, xp.data(), m, r0, r1, yrp.data());
                tqllm::cpu::kq_matmul(tqllm::cpu::kMxfp4Split, w.data(), aux.data(), C, xp.data(), m, r0, r1, ysp.data());
                for (int j = 0; j < m; ++j)
                    if (std::memcmp(yr[size_t(j)].data(), ys[size_t(j)].data(), size_t(r1 - r0) * 4u) != 0) {
                        std::fprintf(stderr, "FAIL kMxfp4Split m=%d tok=%d differs from MXFP4\n", m, j);
                        ++failures;
                    }
            }
            std::vector<float> s_raw(size_t(r1 - r0)), s_sp(size_t(r1 - r0));
            tqllm::cpu::kq_matvec_scalar(39, raw.data(), nullptr, C, xs[0], r0, r1, s_raw.data());
            tqllm::cpu::kq_matvec_scalar(tqllm::cpu::kMxfp4Split, w.data(), aux.data(), C, xs[0], r0, r1, s_sp.data());
            if (std::memcmp(s_raw.data(), s_sp.data(), s_raw.size() * 4u) != 0) {
                std::fprintf(stderr, "FAIL kMxfp4Split scalar differs from MXFP4 scalar\n");
                ++failures;
            }
            bool threw = false;
            try {
                float * yp0 = s_sp.data();
                tqllm::cpu::kq_matmul(tqllm::cpu::kMxfp4Split, w.data(), nullptr, C, xp.data(), 1, r0, r1, &yp0);
            } catch (const std::invalid_argument &) { threw = true; }
            if (!threw) { std::fprintf(stderr, "FAIL kMxfp4Split null aux did not throw\n"); ++failures; }
            // Verify fast AVX2+FMA mxfp4_split_matmul_fma matches bit-exact kMxfp4Split within 1e-5 across m=1..7,
            // testing BOTH unpacked Xq (thread_local fallback) and pack_mxfp4=true, plus a non-4-multiple row tail (37).
            std::vector<tqllm::cpu::Xq> xs_packed(M);
            std::vector<const tqllm::cpu::Xq *> xpp(M);
            for (int j = 0; j < M; ++j) {
                std::vector<float> x(C);
                for (int c = 0; c < C; ++c) x[size_t(c)] = float(xs[size_t(j)].q[size_t(c)]) * xs[size_t(j)].d[size_t(c / 32)];
                tqllm::cpu::quantize_x(x.data(), C, xs_packed[size_t(j)], 32, /*fill_qk=*/false, /*pack_mxfp4=*/true);
                xpp[size_t(j)] = &xs_packed[size_t(j)];
            }
            const int r1_tail = r0 + 37;  // 37 % 4 == 1 exercises 4-row loop + scalar tail
            for (int use_packed = 0; use_packed <= 1; ++use_packed) {
                const auto & cur_xp = use_packed ? xpp : xp;
                const int cur_r1 = use_packed ? r1_tail : r1;
                for (int m = 1; m <= M; ++m) {
                    std::vector<std::vector<float>> y_ref(size_t(m), std::vector<float>(size_t(cur_r1 - r0)));
                    std::vector<std::vector<float>> y_fma(size_t(m), std::vector<float>(size_t(cur_r1 - r0)));
                    std::vector<float *> yrp(static_cast<size_t>(m), nullptr), yfp(static_cast<size_t>(m), nullptr);
                    for (int j = 0; j < m; ++j) { yrp[size_t(j)] = y_ref[size_t(j)].data(); yfp[size_t(j)] = y_fma[size_t(j)].data(); }
                    tqllm::cpu::kq_matmul(tqllm::cpu::kMxfp4Split, w.data(), aux.data(), C, cur_xp.data(), m, r0, cur_r1, yrp.data());
                    tqllm::cpu::mxfp4_split_matmul_fma(w.data(), aux.data(), C, cur_xp.data(), m, r0, cur_r1, yfp.data());
                    for (int j = 0; j < m; ++j) {
                        for (int r = 0; r < cur_r1 - r0; ++r) {
                            const float ref_v = y_ref[size_t(j)][size_t(r)];
                            const float got_v = y_fma[size_t(j)][size_t(r)];
                            if (!std::isfinite(got_v) || std::fabs(got_v - ref_v) > 1e-5f * std::max(1.0f, std::fabs(ref_v))) {
                                std::fprintf(stderr, "FAIL mxfp4_split_matmul_fma packed=%d m=%d tok=%d r=%d: got=%g ref=%g\n",
                                             use_packed, m, j, r, got_v, ref_v);
                                ++failures;
                                break;
                            }
                        }
                    }
                }
            }
        }
        // kQ8e vs Q8_0 (8)
        {
            const int nb = R * (C / 32);
            std::vector<uint8_t> raw(size_t(nb) * 34u), w(size_t(nb) * 32u), aux(size_t(nb) * 2u);
            for (int b = 0; b < nb; ++b) {
                const uint16_t d = uint16_t(0x1800 + rng() % 0x0800);
                std::memcpy(raw.data() + size_t(b) * 34u, &d, 2);
                std::memcpy(aux.data() + size_t(b) * 2u, &d, 2);
                for (int k = 0; k < 32; ++k) {
                    const uint8_t q = uint8_t(rng());
                    raw[size_t(b) * 34u + 2u + size_t(k)] = q;
                    w[size_t(b) * 32u + size_t(k)] = q;
                }
            }
            for (int m = 1; m <= M; ++m) {
                std::vector<std::vector<float>> yr(size_t(m), std::vector<float>(size_t(r1 - r0)));
                std::vector<std::vector<float>> ys(size_t(m), std::vector<float>(size_t(r1 - r0)));
                std::vector<float *> yrp(static_cast<size_t>(m), nullptr), ysp(static_cast<size_t>(m), nullptr);
                for (int j = 0; j < m; ++j) { yrp[size_t(j)] = yr[size_t(j)].data(); ysp[size_t(j)] = ys[size_t(j)].data(); }
                tqllm::cpu::kq_matmul(8, raw.data(), nullptr, C, xp.data(), m, r0, r1, yrp.data());
                tqllm::cpu::kq_matmul(tqllm::cpu::kQ8e, w.data(), aux.data(), C, xp.data(), m, r0, r1, ysp.data());
                for (int j = 0; j < m; ++j)
                    if (std::memcmp(yr[size_t(j)].data(), ys[size_t(j)].data(), size_t(r1 - r0) * 4u) != 0) {
                        std::fprintf(stderr, "FAIL kQ8e m=%d tok=%d differs from Q8_0\n", m, j);
                        ++failures;
                    }
            }
            std::vector<float> s_raw(size_t(r1 - r0)), s_sp(size_t(r1 - r0));
            tqllm::cpu::kq_matvec_scalar(8, raw.data(), nullptr, C, xs[0], r0, r1, s_raw.data());
            tqllm::cpu::kq_matvec_scalar(tqllm::cpu::kQ8e, w.data(), aux.data(), C, xs[0], r0, r1, s_sp.data());
            if (std::memcmp(s_raw.data(), s_sp.data(), s_raw.size() * 4u) != 0) {
                std::fprintf(stderr, "FAIL kQ8e scalar differs from Q8_0 scalar\n");
                ++failures;
            }
            bool threw = false;
            try {
                float * yp0 = s_sp.data();
                tqllm::cpu::kq_matmul(tqllm::cpu::kQ8e, w.data(), nullptr, C, xp.data(), 1, r0, r1, &yp0);
            } catch (const std::invalid_argument &) { threw = true; }
            if (!threw) { std::fprintf(stderr, "FAIL kQ8e null aux did not throw\n"); ++failures; }
        }
        std::puts("kMxfp4Split & kQ8e split bank layouts: bit-identical across m=1..7");
    }
    {  // quantize_x_prepare / quantize_x_range: partial blocks, subnormals, NaN/Inf, stale qk clearing, bounds checks.
        if (!tqllm::cpu::kq_needs_qk(tqllm::cpu::kK4) || !tqllm::cpu::kq_needs_qk(tqllm::cpu::kK5) ||
            !tqllm::cpu::kq_needs_qk(tqllm::cpu::kK6) || tqllm::cpu::kq_needs_qk(tqllm::cpu::kMxfp4Split) ||
            tqllm::cpu::kq_needs_qk(tqllm::cpu::kQ8e) || tqllm::cpu::kq_needs_qk(10u)) {
            std::fprintf(stderr, "FAIL kq_needs_qk classification\n");
            ++failures;
        }
        // Partial non-16-multiple tail (256 + 17 = 273) & block=32 range equivalence against quantize_x.
        for (int blk : {256, 32}) {
            const int cols = (blk == 256) ? 273 : 512;
            std::vector<float> x(static_cast<size_t>(cols));
            for (int i = 0; i < cols; ++i) x[size_t(i)] = std::uniform_real_distribution<float>(-3.f, 3.f)(rng);
            tqllm::cpu::Xq ref, rng_q;
            tqllm::cpu::quantize_x(x.data(), cols, ref, blk, /*fill_qk=*/false);
            // Pre-populate rng_q.qk to verify quantize_x_prepare clears stale K-order storage.
            rng_q.qk.assign(256, 7);
            tqllm::cpu::quantize_x_prepare(rng_q, cols, blk);
            if (!rng_q.qk.empty()) {
                std::fprintf(stderr, "FAIL quantize_x_prepare did not clear stale qk\n");
                ++failures;
            }
            if (blk == 256) {
                tqllm::cpu::quantize_x_range(x.data(), 0, 256, rng_q);
                tqllm::cpu::quantize_x_range(x.data() + 256, 256, 17, rng_q);
            } else {
                tqllm::cpu::quantize_x_range(x.data(), 0, 256, rng_q);
                tqllm::cpu::quantize_x_range(x.data() + 256, 256, 256, rng_q);
            }
            if (rng_q.d != ref.d || rng_q.q != ref.q || rng_q.sum16 != ref.sum16) {
                std::fprintf(stderr, "FAIL quantize_x_range mismatch vs quantize_x (blk=%d, cols=%d)\n", blk, cols);
                ++failures;
            }
        }
        // Subnormal positive activations (d = 1e-37 / 127 => 1/d overflows to +inf): must keep +127, not flip to -127.
        {
            std::vector<float> sub(32, 1e-37f);
            tqllm::cpu::Xq xq;
            tqllm::cpu::quantize_x(sub.data(), 32, xq, 32, /*fill_qk=*/false);
            bool ok = (xq.d.size() == 1 && xq.d[0] > 0.f && std::isfinite(xq.d[0]));
            for (int8_t v : xq.q) ok = ok && (v == 127);
            for (int16_t s : xq.sum16) ok = ok && (s == 16 * 127);
            if (!ok) {
                std::fprintf(stderr, "FAIL subnormal positive quantize_x sign/magnitude (d=%.3e q0=%d)\n",
                             xq.d.empty() ? -1.f : xq.d[0], xq.q.empty() ? 0 : int(xq.q[0]));
                ++failures;
            }
        }
        // Non-finite inputs (NaN and +Inf) must zero cleanly without producing garbage.
        for (float bad_v : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            std::vector<float> bad(32, 1.0f);
            bad[7] = bad_v;
            tqllm::cpu::Xq xq;
            tqllm::cpu::quantize_x(bad.data(), 32, xq, 32, /*fill_qk=*/false);
            bool ok = (xq.d.size() == 1 && xq.d[0] == 0.f);
            for (int8_t v : xq.q) ok = ok && (v == 0);
            for (int16_t s : xq.sum16) ok = ok && (s == 0);
            if (!ok) {
                std::fprintf(stderr, "FAIL non-finite quantize_x did not zero block\n");
                ++failures;
            }
        }
        // Invalid range arguments throw invalid_argument.
        {
            std::vector<float> x(64, 1.0f);
            tqllm::cpu::Xq xq;
            tqllm::cpu::quantize_x_prepare(xq, 64, 32);
            bool threw_align = false, threw_oob = false;
            try { tqllm::cpu::quantize_x_range(x.data(), 16, 32, xq); } catch (const std::invalid_argument &) { threw_align = true; }
            try { tqllm::cpu::quantize_x_range(x.data(), 32, 64, xq); } catch (const std::invalid_argument &) { threw_oob = true; }
            if (!threw_align || !threw_oob) {
                std::fprintf(stderr, "FAIL quantize_x_range bounds/alignment validation\n");
                ++failures;
            }
            // Parallel sliced quantize_x_prepare(..., pack_mxfp4=true) + quantize_x_range must match quantize_x bitwise.
            std::vector<float> xm(256);
            for (float & v : xm) v = std::uniform_real_distribution<float>(-3.0f, 3.0f)(rng);
            tqllm::cpu::Xq ref_mx, slice_mx;
            tqllm::cpu::quantize_x(xm.data(), 256, ref_mx, 32, false, /*pack_mxfp4=*/true);
            tqllm::cpu::quantize_x_prepare(slice_mx, 256, 32, /*pack_mxfp4=*/true);
            for (int off = 0; off < 256; off += 64) {
                tqllm::cpu::quantize_x_range(xm.data() + off, off, 64, slice_mx);
            }
            if (slice_mx.q != ref_mx.q || slice_mx.d != ref_mx.d ||
                slice_mx.mx_slo != ref_mx.mx_slo || slice_mx.mx_shi != ref_mx.mx_shi ||
                slice_mx.mx_alo != ref_mx.mx_alo || slice_mx.mx_ahi != ref_mx.mx_ahi ||
                slice_mx.mx_slo.size() != 128u) {
                std::fprintf(stderr, "FAIL quantize_x_range pack_mxfp4=true mismatch vs quantize_x\n");
                ++failures;
            }
            bool threw_mx_align = false;
            try { tqllm::cpu::quantize_x_range(xm.data(), 32, 32, slice_mx); }
            catch (const std::invalid_argument &) { threw_mx_align = true; }
            if (!threw_mx_align) {
                std::fprintf(stderr, "FAIL quantize_x_range did not reject 32-col slice with pack_mxfp4=true\n");
                ++failures;
            }
        }
    }
    {  // Column-major split MXFP4: mxfp4_raw_to_col bit-exactness + build_sparse_mxfp4_act + mxfp4_col_sparse_matmul.
        static constexpr float kE2m1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        auto e8m0_f32 = [](uint8_t e) -> float {
            const uint32_t bits = (e >= 2u) ? (uint32_t(e - 1u) << 23) : (uint32_t(e + 1u) << 21);
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            return f;
        };
        const int R = 256, C = 160;
        const int nb = C / 32;
        std::vector<uint8_t> raw(size_t(R) * size_t(nb) * 17u);
        for (uint8_t & b : raw) b = uint8_t(rng() & 255u);
        // Exercise normal scales and edge scales (0, 1, 2, 127, 254, 255).
        const uint8_t edge_sc[6] = {0u, 1u, 2u, 127u, 254u, 255u};
        for (int r = 0; r < R; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t sc = uint8_t(124 + int(rng() % 7));
                if (r < 6 && b == 0) sc = edge_sc[r];
                raw[(size_t(r) * size_t(nb) + size_t(b)) * 17u] = sc;
            }
        }
        std::vector<uint8_t> w_col(size_t(C) * size_t(R / 2), 0xA5u);
        std::vector<uint8_t> a_col(size_t(nb) * size_t(R), 0x5Au);
        tqllm::cpu::mxfp4_raw_to_col(raw.data(), R, C, w_col.data(), a_col.data());

        // Verify 4-quarter row-sliced mxfp4_raw_to_col_rows produces bit-identical output to full mxfp4_raw_to_col.
        {
            std::vector<uint8_t> w_q(w_col.size(), 0x33u), a_q(a_col.size(), 0xCCu);
            const int rq = R / 4;
            for (int q = 0; q < 4; ++q) {
                const int r0 = q * rq;
                const uint8_t * sub_raw = raw.data() + size_t(r0) * size_t(nb) * 17u;
                tqllm::cpu::mxfp4_raw_to_col_rows(sub_raw, R, C, r0, r0 + rq, w_q.data(), a_q.data());
            }
            if (w_q != w_col || a_q != a_col) {
                std::fprintf(stderr, "FAIL mxfp4_raw_to_col_rows 4-quarter mismatch vs full mxfp4_raw_to_col\n");
                ++failures;
            }
        }

        // Verify bit-exact nibble and scale placement for every (r, f) in [R, C].
        bool transpose_ok = true;
        for (int r = 0; r < R && transpose_ok; ++r) {
            const int rb = r >> 5, ri = r & 31;
            for (int f = 0; f < C && transpose_ok; ++f) {
                const int fb = f >> 5, fi = f & 31;
                const uint8_t * raw_blk = raw.data() + (size_t(r) * size_t(nb) + size_t(fb)) * 17u;
                const uint8_t raw_byte = raw_blk[1 + (fi & 15)];
                const uint8_t raw_nib = (fi < 16) ? (raw_byte & 0xFu) : (raw_byte >> 4);
                const uint8_t col_byte = w_col[size_t(f) * size_t(R / 2) + size_t(rb) * 16u + size_t(ri & 15)];
                const uint8_t col_nib = (ri < 16) ? (col_byte & 0xFu) : (col_byte >> 4);
                if (raw_nib != col_nib || raw_blk[0] != a_col[size_t(fb) * size_t(R) + size_t(r)]) {
                    std::fprintf(stderr, "FAIL mxfp4_raw_to_col mismatch at r=%d f=%d\n", r, f);
                    transpose_ok = false;
                    ++failures;
                }
            }
        }

        // Replace extreme edge scales 254/255 with finite-product scales before FP32 matmul reference check,
        // while keeping e=0, 1, 2, 127 active (and keeping e=255 in a zero-weight row to check 0*large=0).
        for (int r = 0; r < 6; ++r) {
            uint8_t * raw_blk = raw.data() + (size_t(r) * size_t(nb)) * 17u;
            if (r == 4) raw_blk[0] = 128u;
            if (r == 5) {
                raw_blk[0] = 255u;
                std::memset(raw_blk + 1, 0, 16);  // weight=0 with scale=2^127 -> exact 0, never NaN
            }
        }
        tqllm::cpu::mxfp4_raw_to_col(raw.data(), R, C, w_col.data(), a_col.data());

        // Dequantize full [R, C] FP32 matrix for exact reference dots (e8m0_f32 already includes the /2 for 2*E2M1).
        std::vector<float> Wf(size_t(R) * size_t(C));
        for (int r = 0; r < R; ++r) {
            for (int f = 0; f < C; ++f) {
                const int fb = f >> 5, fi = f & 31;
                const uint8_t * raw_blk = raw.data() + (size_t(r) * size_t(nb) + size_t(fb)) * 17u;
                const uint8_t b = raw_blk[1 + (fi & 15)];
                const uint8_t nib = (fi < 16) ? (b & 0xFu) : (b >> 4);
                Wf[size_t(r) * size_t(C) + size_t(f)] = (2.0f * kE2m1[nib]) * e8m0_f32(raw_blk[0]);
            }
        }

        // Test N = 1..4 across 0%, 75%, and 100% sparsity, on both full rows and sliced [32, 224).
        const int r0 = 32, r1 = 224;
        for (int sparsity_pct : {0, 75, 100}) {
            for (int N = 1; N <= 4; ++N) {
                std::vector<std::vector<float>> act(size_t(N), std::vector<float>(size_t(C), 0.0f));
                std::vector<const float *> ap(static_cast<size_t>(N), nullptr);
                for (int j = 0; j < N; ++j) {
                    for (int f = 0; f < C; ++f) {
                        const int roll = int(rng() % 100u);
                        if (roll >= sparsity_pct) act[size_t(j)][size_t(f)] = std::uniform_real_distribution<float>(0.01f, 4.0f)(rng);
                        else if ((roll & 1) == 0) act[size_t(j)][size_t(f)] = -0.5f;  // negative must be ignored
                    }
                    ap[size_t(j)] = act[size_t(j)].data();
                }
                tqllm::cpu::SparseMxfp4Act sa;
                tqllm::cpu::build_sparse_mxfp4_act(N, C, ap.data(), sa);
                std::vector<std::vector<float>> y_full(size_t(N), std::vector<float>(size_t(R), 77.0f));
                std::vector<std::vector<float>> y_sub(size_t(N), std::vector<float>(size_t(r1 - r0), 77.0f));
                std::vector<float *> yfp(static_cast<size_t>(N), nullptr), ysp(static_cast<size_t>(N), nullptr);
                for (int j = 0; j < N; ++j) {
                    yfp[size_t(j)] = y_full[size_t(j)].data();
                    ysp[size_t(j)] = y_sub[size_t(j)].data();
                }
                tqllm::cpu::mxfp4_col_sparse_matmul(w_col.data(), a_col.data(), R, C, sa, 0, R, yfp.data());
                tqllm::cpu::mxfp4_col_sparse_matmul(w_col.data(), a_col.data(), R, C, sa, r0, r1, ysp.data());

                for (int j = 0; j < N; ++j) {
                    // Sliced rows [r0, r1) must be bit-identical to full [0, R).
                    if (std::memcmp(y_sub[size_t(j)].data(), y_full[size_t(j)].data() + r0, size_t(r1 - r0) * 4u) != 0) {
                        std::fprintf(stderr, "FAIL mxfp4_col_sparse_matmul slice mismatch (sp=%d N=%d j=%d)\n",
                                     sparsity_pct, N, j);
                        ++failures;
                    }
                    double se = 0.0, sref = 0.0;
                    for (int r = 0; r < R; ++r) {
                        double ref = 0.0;
                        for (int f = 0; f < C; ++f) {
                            const float a = act[size_t(j)][size_t(f)];
                            if (a > 0.0f) ref += double(Wf[size_t(r) * size_t(C) + size_t(f)]) * double(a);
                        }
                        const float got = y_full[size_t(j)][size_t(r)];
                        if (!std::isfinite(got)) {
                            std::fprintf(stderr, "FAIL mxfp4_col_sparse_matmul non-finite (sp=%d N=%d r=%d)\n",
                                         sparsity_pct, N, r);
                            ++failures;
                            break;
                        }
                        if (sparsity_pct == 100 && got != 0.0f) {
                            std::fprintf(stderr, "FAIL mxfp4_col_sparse_matmul 100%% sparse non-zero\n");
                            ++failures;
                            break;
                        }
                        const double d = double(got) - ref;
                        se += d * d;
                        sref += ref * ref;
                    }
                    const double rel = sref > 0.0 ? std::sqrt(se / sref) : 0.0;
                    if (rel > 5e-3) {
                        std::fprintf(stderr, "FAIL mxfp4_col_sparse_matmul rel=%.4e (sp=%d N=%d j=%d)\n",
                                     rel, sparsity_pct, N, j);
                        ++failures;
                    }
                }
            }
        }

        // Edge cases in build_sparse_mxfp4_act: subnormals, NaN, +Inf must produce finite zero-safe results.
        {
            std::vector<float> a_edge(size_t(C), 0.0f);
            a_edge[0] = 1e-37f;  // subnormal group scale
            a_edge[33] = std::numeric_limits<float>::quiet_NaN();
            a_edge[65] = std::numeric_limits<float>::infinity();
            a_edge[97] = 1.5f;
            const float * ap0 = a_edge.data();
            tqllm::cpu::SparseMxfp4Act sa;
            tqllm::cpu::build_sparse_mxfp4_act(1, C, &ap0, sa);
            std::vector<float> y(size_t(R), 0.0f);
            float * yp0 = y.data();
            tqllm::cpu::mxfp4_col_sparse_matmul(w_col.data(), a_col.data(), R, C, sa, 0, R, &yp0);
            for (int r = 0; r < R; ++r) {
                if (!std::isfinite(y[size_t(r)])) {
                    std::fprintf(stderr, "FAIL mxfp4_col_sparse_matmul non-finite on edge act r=%d\n", r);
                    ++failures;
                    break;
                }
            }
        }
        // Verify unaligned 128-row slice [32, 160) and 128+32 combined R=160 in mxfp4_raw_to_col_rows.
        {
            constexpr int R160 = 160;
            std::vector<uint8_t> raw160(raw.begin(), raw.begin() + ptrdiff_t(size_t(R160) * size_t(nb) * 17u));
            std::vector<uint8_t> wc_ref(size_t(C) * size_t(R160 / 2), 0x11u);
            std::vector<uint8_t> ac_ref(size_t(nb) * size_t(R160), 0x22u);
            tqllm::cpu::mxfp4_raw_to_col(raw160.data(), R160, C, wc_ref.data(), ac_ref.data());

            std::vector<uint8_t> wc_sl(wc_ref.size(), 0x77u), ac_sl(ac_ref.size(), 0x88u);
            tqllm::cpu::mxfp4_raw_to_col_rows(raw160.data(), R160, C, 0, 32, wc_sl.data(), ac_sl.data());
            tqllm::cpu::mxfp4_raw_to_col_rows(raw160.data() + size_t(32) * size_t(nb) * 17u, R160, C, 32, 160,
                                              wc_sl.data(), ac_sl.data());
            if (wc_sl != wc_ref || ac_sl != ac_ref) {
                std::fprintf(stderr, "FAIL mxfp4_raw_to_col_rows unaligned [32, 160) mismatch vs full R=160\n");
                ++failures;
            }
        }

        // Verify N=1 sparse matmul across 256-row + 128-row + 32-row tail combinations, unaligned [32, 288),
        // and odd g.cnt at prefetch boundaries (n_tot in {8, 9, 10, 16, 17, 18}).
        {
            constexpr int R448 = 448;
            std::vector<uint8_t> raw448(size_t(R448) * size_t(nb) * 17u);
            for (int r = 0; r < R448; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t * dst = raw448.data() + (size_t(r) * size_t(nb) + size_t(b)) * 17u;
                    dst[0] = uint8_t(125 + int(rng() % 5));
                    for (int k = 0; k < 16; ++k) dst[1 + k] = uint8_t(rng() & 255u);
                }
            }
            std::vector<uint8_t> wc448(size_t(C) * size_t(R448 / 2));
            std::vector<uint8_t> ac448(size_t(nb) * size_t(R448));
            tqllm::cpu::mxfp4_raw_to_col(raw448.data(), R448, C, wc448.data(), ac448.data());

            std::vector<float> Wf448(size_t(R448) * size_t(C));
            for (int r = 0; r < R448; ++r) {
                for (int f = 0; f < C; ++f) {
                    const int fb = f >> 5, fi = f & 31;
                    const uint8_t * blk = raw448.data() + (size_t(r) * size_t(nb) + size_t(fb)) * 17u;
                    const uint8_t b = blk[1 + (fi & 15)];
                    const uint8_t nib = (fi < 16) ? (b & 0xFu) : (b >> 4);
                    Wf448[size_t(r) * size_t(C) + size_t(f)] = (2.0f * kE2m1[nib]) * e8m0_f32(blk[0]);
                }
            }
            const std::pair<int, int> slices[] = {{0, 32}, {0, 288}, {0, 384}, {0, 416}, {32, 288}};
            for (int n_tot : {8, 9, 10, 16, 17, 18}) {
                std::vector<float> act(size_t(C), 0.0f);
                // Place n_tot active columns across groups with odd counts to stress pair+tail+prefetch bounds.
                for (int k = 0; k < n_tot; ++k) {
                    const int f = (k < 5) ? k : (32 + (k - 5) * 3);
                    if (f < C) act[size_t(f)] = 0.25f + 0.17f * float(k);
                }
                const float * ap0 = act.data();
                tqllm::cpu::SparseMxfp4Act sa;
                tqllm::cpu::build_sparse_mxfp4_act(1, C, &ap0, sa);
                std::vector<float> y_all(size_t(R448), 0.0f);
                float * yall_p = y_all.data();
                tqllm::cpu::mxfp4_col_sparse_matmul(wc448.data(), ac448.data(), R448, C, sa, 0, R448, &yall_p);
                for (const auto & [sr0, sr1] : slices) {
                    std::vector<float> y_sl(size_t(sr1 - sr0), 99.0f);
                    float * ysl_p = y_sl.data();
                    tqllm::cpu::mxfp4_col_sparse_matmul(wc448.data(), ac448.data(), R448, C, sa, sr0, sr1, &ysl_p);
                    if (std::memcmp(y_sl.data(), y_all.data() + sr0, size_t(sr1 - sr0) * 4u) != 0) {
                        std::fprintf(stderr, "FAIL mxfp4_col_sparse_matmul n=1 slice [%d,%d) n_tot=%d != full\n",
                                     sr0, sr1, n_tot);
                        ++failures;
                    }
                    double se = 0.0, sref = 0.0;
                    for (int r = sr0; r < sr1; ++r) {
                        double ref = 0.0;
                        for (int f = 0; f < C; ++f) {
                            if (act[size_t(f)] > 0.0f) ref += double(Wf448[size_t(r) * size_t(C) + size_t(f)]) * double(act[size_t(f)]);
                        }
                        const double d = double(y_sl[size_t(r - sr0)]) - ref;
                        se += d * d;
                        sref += ref * ref;
                    }
                    const double rel = sref > 0.0 ? std::sqrt(se / sref) : 0.0;
                    if (rel > 5e-3) {
                        std::fprintf(stderr, "FAIL mxfp4_col_sparse_matmul n=1 slice [%d,%d) n_tot=%d rel=%.4e\n",
                                     sr0, sr1, n_tot, rel);
                        ++failures;
                    }
                }
            }
        }
        std::puts("mxfp4_raw_to_col & mxfp4_col_sparse_matmul: ok");
    }
    // Dynamic zero-row / zero-block d == +/-0.0 skip parity across Q2_K..Q6_K, Q8_0, K4..K6, Q8E:
    // verifies 0.0 bit-exactness (memcmp == 0) between AVX2 matvec/matmul and scalar across 0%/50%/75%/100% dead rows,
    // partial-zero blocks, -0.0 (0x8000) scales, and affine d == -0.0 with dmin != 0.
    {
        auto put16 = [](uint8_t * p, uint16_t v) { std::memcpy(p, &v, 2); };
        constexpr int R = 32, C = 512, M = 6;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<tqllm::cpu::Xq> xs256(M), xs32(M);
        std::vector<const tqllm::cpu::Xq *> xp256(M), xp32(M);
        for (int j = 0; j < M; ++j) {
            std::vector<float> x(C);
            for (float & v : x) v = nd(rng);
            if (j == 0) std::fill_n(x.data() + 256, 256, 0.f);  // exercise xd == 0 skip
            tqllm::cpu::quantize_x(x.data(), C, xs256[size_t(j)], 256, /*fill_qk=*/true);
            tqllm::cpu::quantize_x(x.data(), C, xs32[size_t(j)], 32, /*fill_qk=*/false);
            xp256[size_t(j)] = &xs256[size_t(j)];
            xp32[size_t(j)] = &xs32[size_t(j)];
        }
        const uint32_t ktypes[] = {8u, 10u, 11u, 12u, 13u, 14u, tqllm::cpu::kK4, tqllm::cpu::kK5, tqllm::cpu::kK6, tqllm::cpu::kQ8e};
        for (uint32_t ty : ktypes) {
            const bool is_q8 = (ty == 8u || ty == tqllm::cpu::kQ8e);
            const bool is_split = (ty == tqllm::cpu::kK4 || ty == tqllm::cpu::kK5 || ty == tqllm::cpu::kK6 || ty == tqllm::cpu::kQ8e);
            const int nb = C / (is_q8 ? 32 : 256);
            const int64_t rb = tqllm::cpu::kq_row_bytes(ty, C);
            const int64_t ab = tqllm::cpu::kq_aux_row_bytes(ty, C);
            const int64_t wb = rb / nb;
            const int64_t hab = is_split ? (ab / nb) : 0;
            std::vector<uint8_t> W0(size_t(rb * R)), A0(size_t(ab * R));
            for (auto & v : W0) v = uint8_t(rng());
            for (auto & v : A0) v = uint8_t(rng());
            auto set_d = [&](uint8_t * wblk, uint8_t * ablk, uint16_t dv, uint16_t mv, bool set_m) {
                if (ty == 8u) { put16(wblk, dv); }
                else if (ty == tqllm::cpu::kQ8e) { put16(ablk, dv); }
                else if (ty == 10u) { put16(wblk + 80, dv); if (set_m) put16(wblk + 82, mv); }
                else if (ty == 11u) { put16(wblk + 108, dv); }
                else if (ty == 12u || ty == 13u) { put16(wblk, dv); if (set_m) put16(wblk + 2, mv); }
                else if (ty == 14u) { put16(wblk + 208, dv); }
                else if (ty == tqllm::cpu::kK4 || ty == tqllm::cpu::kK5) { put16(ablk, dv); if (set_m) put16(ablk + 2, mv); }
                else if (ty == tqllm::cpu::kK6) { put16(ablk + 16, dv); }
            };
            for (int r = 0; r < R; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint16_t d = uint16_t(0x1600u + (rng() % 0x0600u));
                    const uint16_t m = uint16_t(0x1400u + (rng() % 0x0600u));
                    set_d(W0.data() + size_t(r * nb + b) * size_t(wb),
                          is_split ? (A0.data() + size_t(r * nb + b) * size_t(hab)) : nullptr, d, m, true);
                }
            }
            const auto & x_vec = is_q8 ? xs32 : xs256;
            const auto & x_ptrs = is_q8 ? xp32 : xp256;
            for (int dead_pct : {0, 50, 75, 100}) {
                std::vector<uint8_t> W = W0, A = A0;
                std::vector<uint8_t> is_dead(size_t(R), 0u);
                for (int r = 0; r < R; ++r) {
                    const bool dead = (dead_pct == 100) || (dead_pct > 0 && ((r * 19 + 5) % 100) < dead_pct);
                    const uint16_t zbits = (r & 1) ? 0x8000u : 0x0000u;
                    if (dead) {
                        is_dead[size_t(r)] = 1u;
                        for (int b = 0; b < nb; ++b)
                            set_d(W.data() + size_t(r * nb + b) * size_t(wb),
                                  is_split ? (A.data() + size_t(r * nb + b) * size_t(hab)) : nullptr, zbits, zbits, true);
                    } else if (dead_pct == 50 && (r % 4) == 0) {
                        set_d(W.data() + size_t(r * nb) * size_t(wb),
                              is_split ? (A.data() + size_t(r * nb) * size_t(hab)) : nullptr, 0x8000u, 0x8000u, true);
                    } else if (dead_pct == 50 && (r % 4) == 2 &&
                               (ty == 10u || ty == 12u || ty == 13u || ty == tqllm::cpu::kK4 || ty == tqllm::cpu::kK5)) {
                        // Affine block with d == -0.0 and dmin != 0 must NOT skip.
                        set_d(W.data() + size_t(r * nb) * size_t(wb),
                              is_split ? (A.data() + size_t(r * nb) * size_t(hab)) : nullptr, 0x8000u, 0x2000u, false);
                    }
                }
                std::vector<std::vector<float>> y_sc(M, std::vector<float>(R, -1.f));
                std::vector<std::vector<float>> y_av(M, std::vector<float>(R, -2.f));
                std::vector<std::vector<float>> y_mm(M, std::vector<float>(R, -3.f));
                std::vector<float *> y_mmp(M);
                for (int j = 0; j < M; ++j) {
                    y_mmp[size_t(j)] = y_mm[size_t(j)].data();
                    tqllm::cpu::kq_matvec_scalar(ty, W.data(), is_split ? A.data() : nullptr, C, x_vec[size_t(j)], 0, R, y_sc[size_t(j)].data());
                    tqllm::cpu::kq_matvec(ty, W.data(), is_split ? A.data() : nullptr, C, x_vec[size_t(j)], 0, R, y_av[size_t(j)].data());
                }
                tqllm::cpu::kq_matmul(ty, W.data(), is_split ? A.data() : nullptr, C, x_ptrs.data(), M, 0, R, y_mmp.data());
                for (int j = 0; j < M; ++j) {
                    if (std::memcmp(y_sc[size_t(j)].data(), y_av[size_t(j)].data(), size_t(R) * 4u) != 0 ||
                        std::memcmp(y_sc[size_t(j)].data(), y_mm[size_t(j)].data(), size_t(R) * 4u) != 0) {
                        std::fprintf(stderr, "FAIL kquant zero-skip type=%u dead=%d%% tok=%d mismatch vs scalar\n", ty, dead_pct, j);
                        ++failures;
                    }
                    for (int r = 0; r < R; ++r) {
                        if (is_dead[size_t(r)]) {
                            uint32_t bits = 1u;
                            std::memcpy(&bits, &y_mm[size_t(j)][size_t(r)], 4);
                            if (bits != 0u) {
                                std::fprintf(stderr, "FAIL kquant zero-skip type=%u dead row %d not +0.0f\n", ty, r);
                                ++failures;
                            }
                        }
                    }
                }
            }
        }
        std::puts("kquant zero-row/block d==0 skip: ok");
    }
    if (failures) return 1;
    std::puts("cpu_kquant: ok");
    return 0;
}
