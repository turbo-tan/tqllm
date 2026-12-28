#pragma once

#include "quant_kernels.cuh"
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include "weight_format.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace tqllm_test {

template <class T>
inline std::vector<T> copy_to_host(const T * d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

inline void run_i8h_wide_checks(int & failures) {
    {
        const int lr = 256, st = 4, rows = lr + st, cols = 8192, nc = 17;
        std::vector<int8_t> hw(size_t(rows) * cols); std::vector<__half> hsc(size_t(rows) * (cols / 16)), hx(size_t(nc) * cols);
        std::mt19937 g(99);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = int8_t((g() % 11) - 5);
        for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = __float2half(0.01f * float((g() % 7) + 1));
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(0.05f * float(int(g() % 9) - 4));
        int8_t * dw; __half * dsc, * dx, * dl0, * dl1; float * di0, * di1;
        cudaMalloc(&dw, hw.size()); cudaMalloc(&dsc, hsc.size() * 2); cudaMalloc(&dx, hx.size() * 2);
        cudaMalloc(&dl0, size_t(nc) * lr * 2); cudaMalloc(&dl1, size_t(nc) * lr * 2);
        cudaMalloc(&di0, size_t(nc) * st * 4); cudaMalloc(&di1, size_t(nc) * st * 4);
        cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        for (int test_nc : {8, 12, 16}) {
            tqllm_cuda::i8h_matvec_fast_split(dw, dsc, dx, dl0, di0, lr, st, cols, test_nc, nullptr);
            auto a0 = copy_to_host(dl0, size_t(test_nc) * lr); auto b0 = copy_to_host(di0, size_t(test_nc) * st);
            for (int c = 0; c < test_nc; ++c) {
                tqllm_cuda::i8h_matvec_fast_split(dw, dsc, dx + size_t(c) * cols, dl1, di1, lr, st, cols, 1, nullptr);
                auto l1 = copy_to_host(dl1, lr); auto i1 = copy_to_host(di1, st);
                if (std::memcmp(l1.data(), a0.data() + size_t(c) * lr, size_t(lr) * sizeof(__half)) != 0 ||
                    std::memcmp(i1.data(), b0.data() + size_t(c) * st, size_t(st) * sizeof(float)) != 0) ++failures;
            }
        }
        for (int mma_nc : {8, 9, 12, 16}) {
            tqllm_cuda::i8h_matvec_fast_split(dw, dsc, dx, dl0, di0, lr, st, cols, mma_nc, nullptr);
            tqllm_cuda::i8h_mma_split_k4(dw, dsc, dx, dl1, di1, lr, st, cols, mma_nc, nullptr);
            auto a0 = copy_to_host(dl0, size_t(mma_nc) * lr), a1 = copy_to_host(dl1, size_t(mma_nc) * lr);
            auto b0 = copy_to_host(di0, size_t(mma_nc) * st), b1 = copy_to_host(di1, size_t(mma_nc) * st);
            float max_l = 0.f, max_i = 0.f;
            for (size_t i = 0; i < a0.size(); ++i) max_l = std::max(max_l, std::fabs(__half2float(a0[i]) - __half2float(a1[i])));
            for (size_t i = 0; i < b0.size(); ++i) max_i = std::max(max_i, std::fabs(b0[i] - b1[i]));
            for (int c = 0; c < mma_nc; ++c) {
                tqllm_cuda::i8h_mma_split_k4(dw, dsc, dx + size_t(c) * cols, dl1, di1, lr, st, cols, 1, nullptr);
                auto m1 = copy_to_host(dl1, lr); auto mi1 = copy_to_host(di1, st);
                if (std::memcmp(m1.data(), a1.data() + size_t(c) * lr, size_t(lr) * sizeof(__half)) != 0 ||
                    std::memcmp(mi1.data(), b1.data() + size_t(c) * st, size_t(st) * sizeof(float)) != 0) ++failures;
            }
            if (max_l > 5e-3f || max_i > 5e-3f) ++failures;
            std::printf("i8h_mma_split_k4 nc=%d check: max_l=%.2e max_i=%.2e %s\n", mma_nc, max_l, max_i,
                        (max_l <= 5e-3f && max_i <= 5e-3f && !failures) ? "OK" : "FAIL");
        }
        {
            // Real-row exactness and --exact off verify-width parity: same rows across n = 1..16 must be bit-identical.
            auto run_split_rule = [&](bool exact, int toks, const __half * xp, __half * dl, float * di) {
                const bool mma = tqllm::flashnext::i8h_use_mma(exact, true, (lr + st) > 512, toks, 32);
                const auto k = tqllm::flashnext::i8h_kernel(mma, true, toks, cols);
                if (k == tqllm::flashnext::I8hKernel::Mma)
                    tqllm_cuda::i8h_mma_split_k4(dw, dsc, xp, dl, di, lr, st, cols, toks, nullptr);
                else
                    tqllm_cuda::i8h_matvec_fast_split(dw, dsc, xp, dl, di, lr, st, cols, toks, nullptr);
            };
            run_split_rule(true, 3, dx, dl0, di0);
            run_split_rule(true, 4, dx, dl1, di1);
            auto l3 = copy_to_host(dl0, size_t(3) * lr), l4 = copy_to_host(dl1, size_t(4) * lr);
            auto i3 = copy_to_host(di0, size_t(3) * st), i4 = copy_to_host(di1, size_t(4) * st);
            const bool eq = std::memcmp(l3.data(), l4.data(), size_t(3) * lr * sizeof(__half)) == 0 &&
                            std::memcmp(i3.data(), i4.data(), size_t(3) * st * sizeof(float)) == 0;
            if (!eq) ++failures;
            std::printf("i8h down_inject exact 3-vs-4 row parity: %s\n", eq ? "OK" : "FAIL");
            for (int toks : {1, 4, 8, 16}) {
                run_split_rule(false, toks, dx, dl1, di1);
                auto lk = copy_to_host(dl1, size_t(toks) * lr);
                auto ik = copy_to_host(di1, size_t(toks) * st);
                bool veq = true;
                for (int c = 0; c < toks; ++c) {
                    run_split_rule(false, 1, dx + size_t(c) * cols, dl0, di0);
                    auto l1 = copy_to_host(dl0, lr);
                    auto i1 = copy_to_host(di0, st);
                    veq &= std::memcmp(l1.data(), lk.data() + size_t(c) * lr, size_t(lr) * sizeof(__half)) == 0 &&
                           std::memcmp(i1.data(), ik.data() + size_t(c) * st, size_t(st) * sizeof(float)) == 0;
                }
                if (!veq) ++failures;
                std::printf("i8h down_inject non-exact 1-vs-%d verify parity: %s\n", toks, veq ? "OK" : "FAIL");
            }
            const bool split_exact_guard = !tqllm::flashnext::i8h_use_mma(true, true, (lr + st) > 512, 17, 32) &&
                                           tqllm::flashnext::i8h_use_mma(false, true, (lr + st) > 512, 17, 32);
            run_split_rule(true, 17, dx, dl1, di1);
            auto l17e = copy_to_host(dl1, size_t(17) * lr);
            auto i17e = copy_to_host(di1, size_t(17) * st);
            bool e17_ok = split_exact_guard;
            for (int c = 0; c < 17; ++c) {
                run_split_rule(true, 1, dx + size_t(c) * cols, dl0, di0);
                auto l1 = copy_to_host(dl0, lr);
                auto i1 = copy_to_host(di0, st);
                e17_ok &= std::memcmp(l1.data(), l17e.data() + size_t(c) * lr, size_t(lr) * sizeof(__half)) == 0 &&
                          std::memcmp(i1.data(), i17e.data() + size_t(c) * st, size_t(st) * sizeof(float)) == 0;
            }
            if (!e17_ok) ++failures;
            std::printf("i8h down_inject exact-vs-nonexact guard at 17: %s\n", e17_ok ? "OK" : "FAIL");
        }
        cudaFree(dw); cudaFree(dsc); cudaFree(dx); cudaFree(dl0); cudaFree(dl1); cudaFree(di0); cudaFree(di1);
    }
    {
        const int rows = 512, cols = 2048, nc = 24;
        std::vector<int8_t> hwg(size_t(rows) * cols), hwu(size_t(rows) * cols);
        std::vector<__half> hsg(size_t(rows) * (cols / 16)), hsu(size_t(rows) * (cols / 16)), hx(size_t(nc) * cols);
        std::mt19937 g(101);
        for (size_t i = 0; i < hwg.size(); ++i) { hwg[i] = int8_t((g() % 9) - 4); hwu[i] = int8_t((g() % 9) - 4); }
        for (size_t i = 0; i < hsg.size(); ++i) { hsg[i] = __float2half(0.01f * float((g() % 7) + 1)); hsu[i] = __float2half(0.01f * float((g() % 7) + 1)); }
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(0.05f * float(int(g() % 9) - 4));
        int8_t * dwg, * dwu; __half * dsg, * dsu, * dx, * dh0, * dh1; float * dy0, * dy1;
        cudaMalloc(&dwg, hwg.size()); cudaMalloc(&dwu, hwu.size());
        cudaMalloc(&dsg, hsg.size() * 2); cudaMalloc(&dsu, hsu.size() * 2); cudaMalloc(&dx, hx.size() * 2);
        cudaMalloc(&dy0, size_t(nc) * rows * 4); cudaMalloc(&dy1, size_t(nc) * rows * 4);
        cudaMalloc(&dh0, size_t(nc) * rows * 2); cudaMalloc(&dh1, size_t(nc) * rows * 2);
        cudaMemcpy(dwg, hwg.data(), hwg.size(), cudaMemcpyHostToDevice); cudaMemcpy(dwu, hwu.data(), hwu.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsg, hsg.data(), hsg.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dsu, hsu.data(), hsu.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        for (int test_nc : {8, 9, 12, 16}) {
            tqllm_cuda::i8h_gate_up_swiglu(dwg, dsg, dwu, dsu, dx, dy0, dh0, rows, cols, test_nc, nullptr);
            auto y0 = copy_to_host(dy0, size_t(test_nc) * rows); auto h0 = copy_to_host(dh0, size_t(test_nc) * rows);
            for (int c = 0; c < test_nc; ++c) {
                tqllm_cuda::i8h_gate_up_swiglu(dwg, dsg, dwu, dsu, dx + size_t(c) * cols, dy1, dh1, rows, cols, 1, nullptr);
                auto s0 = copy_to_host(dy1, rows); auto sh0 = copy_to_host(dh1, rows);
                if (std::memcmp(s0.data(), y0.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0 ||
                    std::memcmp(sh0.data(), h0.data() + size_t(c) * rows, size_t(rows) * sizeof(__half)) != 0) ++failures;
            }
            tqllm_cuda::i8h_mma_pair(dwg, dsg, dwu, dsu, dx, dy0, dy1, rows, cols, test_nc, nullptr);
            auto pa = copy_to_host(dy0, size_t(test_nc) * rows); auto pb = copy_to_host(dy1, size_t(test_nc) * rows);
            for (int c = 0; c < test_nc; ++c) {
                float * ya1, * yb1; cudaMalloc(&ya1, rows * 4); cudaMalloc(&yb1, rows * 4);
                tqllm_cuda::i8h_mma_pair(dwg, dsg, dwu, dsu, dx + size_t(c) * cols, ya1, yb1, rows, cols, 1, nullptr);
                auto sa = copy_to_host(ya1, rows); auto sb = copy_to_host(yb1, rows);
                if (std::memcmp(sa.data(), pa.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0 ||
                    std::memcmp(sb.data(), pb.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0) ++failures;
                cudaFree(ya1); cudaFree(yb1);
            }
        }
        for (int mma_nc : {8, 9, 12, 16, 20, 24}) {
            tqllm_cuda::i8h_gate_up_swiglu(dwg, dsg, dwu, dsu, dx, dy0, dh0, rows, cols, mma_nc, nullptr);
            tqllm_cuda::i8h_mma_swiglu(dwg, dsg, dwu, dsu, dx, dy1, dh1, rows, cols, mma_nc, nullptr);
            auto y0 = copy_to_host(dy0, size_t(mma_nc) * rows), y1 = copy_to_host(dy1, size_t(mma_nc) * rows);
            auto h1 = copy_to_host(dh1, size_t(mma_nc) * rows);
            float max_y = 0.f;
            for (size_t i = 0; i < y0.size(); ++i) max_y = std::max(max_y, std::fabs(y0[i] - y1[i]));
            for (int c = 0; c < mma_nc; ++c) {
                tqllm_cuda::i8h_mma_swiglu(dwg, dsg, dwu, dsu, dx + size_t(c) * cols, dy1, dh1, rows, cols, 1, nullptr);
                auto s1 = copy_to_host(dy1, rows); auto sh1 = copy_to_host(dh1, rows);
                if (std::memcmp(s1.data(), y1.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0 ||
                    std::memcmp(sh1.data(), h1.data() + size_t(c) * rows, size_t(rows) * sizeof(__half)) != 0) ++failures;
            }
            if (max_y > 5e-3f) ++failures;
            std::printf("i8h_mma_swiglu + pair nc=%d check: max_y=%.2e %s\n", mma_nc, max_y, (max_y <= 5e-3f && !failures) ? "OK" : "FAIL");
        }
        {
            // Real-row exactness and --exact off 1..16 parity on shared_expert (default max_fast_tok=32).
            auto run_shexp_rule = [&](bool exact, int toks, const __half * xp, float * dy, __half * dh) {
                const bool mma = tqllm::flashnext::i8h_use_mma(exact, true, rows > 1024 || cols > 2048,
                                                               (rows >= 256 && cols >= 2048) ? toks : 0);
                const auto k = tqllm::flashnext::i8h_kernel(mma, true, toks, cols);
                if (k == tqllm::flashnext::I8hKernel::Mma)
                    tqllm_cuda::i8h_mma_swiglu(dwg, dsg, dwu, dsu, xp, dy, dh, rows, cols, toks, nullptr);
                else
                    tqllm_cuda::i8h_gate_up_swiglu(dwg, dsg, dwu, dsu, xp, dy, dh, rows, cols, toks, nullptr);
            };
            run_shexp_rule(true, 3, dx, dy0, dh0);
            run_shexp_rule(true, 4, dx, dy1, dh1);
            auto y3 = copy_to_host(dy0, size_t(3) * rows), y4 = copy_to_host(dy1, size_t(4) * rows);
            auto h3 = copy_to_host(dh0, size_t(3) * rows), h4 = copy_to_host(dh1, size_t(4) * rows);
            const bool eq = std::memcmp(y3.data(), y4.data(), size_t(3) * rows * sizeof(float)) == 0 &&
                            std::memcmp(h3.data(), h4.data(), size_t(3) * rows * sizeof(__half)) == 0;
            if (!eq) ++failures;
            std::printf("i8h shared_expert exact 3-vs-4 row parity: %s\n", eq ? "OK" : "FAIL");
            run_shexp_rule(false, 16, dx, dy1, dh1);
            auto y16 = copy_to_host(dy1, size_t(16) * rows); auto h16 = copy_to_host(dh1, size_t(16) * rows);
            bool veq16 = !tqllm::flashnext::i8h_use_mma(true, true, rows > 1024 || cols > 2048, 17) &&
                         tqllm::flashnext::i8h_use_mma(false, true, rows > 1024 || cols > 2048, 17);
            for (int c = 0; c < 16; ++c) {
                run_shexp_rule(false, 1, dx + size_t(c) * cols, dy0, dh0);
                auto y1 = copy_to_host(dy0, rows); auto h1 = copy_to_host(dh0, rows);
                veq16 &= std::memcmp(y1.data(), y16.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) == 0 &&
                         std::memcmp(h1.data(), h16.data() + size_t(c) * rows, size_t(rows) * sizeof(__half)) == 0;
            }
            if (!veq16) ++failures;
            std::printf("i8h shared_expert non-exact 1-vs-16 parity + 17 guard: %s\n", veq16 ? "OK" : "FAIL");
        }
        if (tqllm::weight_format(8) != nullptr) {
            const auto * raw_g = reinterpret_cast<const uint8_t *>(dwg);
            for (int test_nc : {9, 12, 16}) {
                tqllm_cuda::u4h_pair_matvec_f32(15, false, raw_g, dsg, rows, dy0, raw_g, dsu, rows, dy1, dx, cols, test_nc, nullptr);
                auto pa = copy_to_host(dy0, size_t(test_nc) * rows); auto pb = copy_to_host(dy1, size_t(test_nc) * rows);
                float * ya1, * yb1; cudaMalloc(&ya1, rows * 4); cudaMalloc(&yb1, rows * 4);
                for (int c = 0; c < test_nc; ++c) {
                    tqllm_cuda::u4h_pair_matvec_f32(15, false, raw_g, dsg, rows, ya1, raw_g, dsu, rows, yb1, dx + size_t(c) * cols, cols, 1, nullptr);
                    auto sa = copy_to_host(ya1, rows); auto sb = copy_to_host(yb1, rows);
                    if (std::memcmp(sa.data(), pa.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0 ||
                        std::memcmp(sb.data(), pb.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0) ++failures;
                }
                cudaFree(ya1); cudaFree(yb1);
            }
            std::printf("u4h_pair_matvec_f32 nc=9,12,16 check: %s\n", failures ? "FAIL" : "OK");
        }
        cudaFree(dwg); cudaFree(dwu); cudaFree(dsg); cudaFree(dsu); cudaFree(dx); cudaFree(dy0); cudaFree(dy1); cudaFree(dh0); cudaFree(dh1);
    }
    {
        const int h = 2048, st = 4, lr = 256, nc = 16;
        const auto * k6f = tqllm::weight_format(14);
        if (k6f) {
            std::vector<char> raw(size_t(st * h) * (lr / 256) * 210);
            std::mt19937 g(77);
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = char(g() & 255);
            for (size_t b = 0; b < size_t(st * h); ++b) {
                const __half hd = __float2half(0.01f);
                std::memcpy(&raw[b * 210 + 208], &hd, 2);
            }
            std::vector<void *> allocs;
            tqllm::Mat m = k6f->load(raw, st * h, lr, [&](const void * p, size_t n) {
                void * dp = nullptr; cudaMalloc(&dp, n); cudaMemcpy(dp, p, n, cudaMemcpyHostToDevice); allocs.push_back(dp); return static_cast<const void *>(dp);
            }, nullptr);
            std::vector<__half> hlow(size_t(nc) * lr);
            std::vector<float> hrsx(size_t(nc) * st * h), hrs(size_t(nc) * st), hgam(size_t(st) * h);
            for (auto & v : hlow) v = __float2half(0.05f * float(int(g() % 9) - 4));
            for (auto & v : hrsx) v = 0.1f * float(int(g() % 7) - 3);
            for (auto & v : hrs) v = 0.25f;
            for (auto & v : hgam) v = 1.0f;
            __half * dlow, * dmh0, * dmh1; float * drsx, * drs, * dgam, * dm0, * dm1;
            cudaMalloc(&dlow, hlow.size() * 2); cudaMalloc(&drsx, hrsx.size() * 4);
            cudaMalloc(&drs, hrs.size() * 4); cudaMalloc(&dgam, hgam.size() * 4);
            cudaMalloc(&dm0, size_t(nc) * h * 4); cudaMalloc(&dm1, size_t(nc) * h * 4);
            cudaMalloc(&dmh0, size_t(nc) * h * 2); cudaMalloc(&dmh1, size_t(nc) * h * 2);
            cudaMemcpy(dlow, hlow.data(), hlow.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(drsx, hrsx.data(), hrsx.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(drs, hrs.data(), hrs.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dgam, hgam.data(), hgam.size() * 4, cudaMemcpyHostToDevice);
            for (int test_nc : {8, 9, 12, 16}) {
                tqllm_cuda::k6_mma_hc_up_mix_rs(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), false,
                                                 dlow, drsx, drs, dgam, dm0, dmh0, h, test_nc, nullptr);
                auto y0 = copy_to_host(dm0, size_t(test_nc) * h); auto h0 = copy_to_host(dmh0, size_t(test_nc) * h);
                for (int c = 0; c < test_nc; ++c) {
                    tqllm_cuda::k6_mma_hc_up_mix_rs(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), false,
                                                     dlow + size_t(c) * lr, drsx + size_t(c) * st * h, drs + size_t(c) * st, dgam, dm1, dmh1, h, 1, nullptr);
                    auto s1 = copy_to_host(dm1, h); auto sh1 = copy_to_host(dmh1, h);
                    if (std::memcmp(s1.data(), y0.data() + size_t(c) * h, size_t(h) * 4) != 0 ||
                        std::memcmp(sh1.data(), h0.data() + size_t(c) * h, size_t(h) * 2) != 0) ++failures;
                }
            }
            std::printf("k6_mma_hc_up_mix_rs nc=8,12,16 check: %s\n", failures ? "FAIL" : "OK");
            cudaFree(dlow); cudaFree(drsx); cudaFree(drs); cudaFree(dgam); cudaFree(dm0); cudaFree(dm1); cudaFree(dmh0); cudaFree(dmh1);
            for (void * p : allocs) cudaFree(p);
        }
    }
    {
        // Bit-exactness across every u4h tuner candidate (1, 2, 4, 5, 11, 12) and every width 1..16 vs 1-column NW=8,
        // both untiled and tiled (including rows=8192 where tiled FMT=15 9..16 cols uses NW=4 MT=2).
        const int rows = 8192, cols = 1024, max_nc = 16;
        std::vector<int8_t> hw(size_t(rows) * cols);
        std::vector<__half> hsc(size_t(rows) * (cols / 16)), hx(size_t(max_nc) * cols);
        std::mt19937 g(313);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = int8_t((g() % 13) - 6);
        for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = __float2half(0.01f * float((g() % 7) + 1));
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(0.05f * float(int(g() % 9) - 4));
        uint8_t * dw_u, * dw_t; __half * dsc, * dx; __nv_bfloat16 * dy_ref, * dy_got;
        cudaMalloc(&dw_u, hw.size()); cudaMalloc(&dw_t, hw.size());
        cudaMalloc(&dsc, hsc.size() * 2); cudaMalloc(&dx, hx.size() * 2);
        cudaMalloc(&dy_ref, size_t(max_nc) * rows * sizeof(__nv_bfloat16));
        cudaMalloc(&dy_got, size_t(max_nc) * rows * sizeof(__nv_bfloat16));
        cudaMemcpy(dw_u, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dw_t, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        tqllm_cuda::u4h_dense_tile(dw_t, 15, rows, cols, nullptr);
        std::vector<__nv_bfloat16> ref(size_t(max_nc) * rows);
        for (int c = 0; c < max_nc; ++c) {
            tqllm_cuda::u4h_family_matvec_bf16(15, dw_u, dsc, dx + size_t(c) * cols, dy_ref + size_t(c) * rows, rows, cols, 1, nullptr, 0, 1);
        }
        ref = copy_to_host(dy_ref, ref.size());
        int bad = 0;
        for (bool tiled : {false, true}) {
            const uint8_t * wp = tiled ? dw_t : dw_u;
            for (int mt : {1, 2, 4, 5, 11, 12}) {
                for (int nc = 1; nc <= 8; ++nc) {
                    if (tiled) tqllm_cuda::u4h_dense_tiled_matvec_bf16(15, wp, dsc, dx, dy_got, rows, cols, nc, nullptr, 0, mt);
                    else tqllm_cuda::u4h_family_matvec_bf16(15, wp, dsc, dx, dy_got, rows, cols, nc, nullptr, 0, mt);
                    auto got = copy_to_host(dy_got, size_t(nc) * rows);
                    if (std::memcmp(got.data(), ref.data(), size_t(nc) * rows * sizeof(__nv_bfloat16)) != 0) ++bad;
                }
            }
            for (int nc = 9; nc <= 16; ++nc) {
                if (tiled) tqllm_cuda::u4h_dense_tiled_matvec_bf16(15, wp, dsc, dx, dy_got, rows, cols, nc, nullptr, 0, -1);
                else tqllm_cuda::u4h_family_matvec_bf16(15, wp, dsc, dx, dy_got, rows, cols, nc, nullptr, 0, -1);
                auto got = copy_to_host(dy_got, size_t(nc) * rows);
                if (std::memcmp(got.data(), ref.data(), size_t(nc) * rows * sizeof(__nv_bfloat16)) != 0) ++bad;
            }
        }
        if (bad) failures += bad;
        std::printf("u4h_matvec_k exactness (mt 1,2,4,5,11,12 x nc 1..16, untiled+tiled): %s (bad=%d)\n", bad ? "FAIL" : "OK", bad);
        cudaFree(dw_u); cudaFree(dw_t); cudaFree(dsc); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_got);
    }
}

}  // namespace tqllm_test
