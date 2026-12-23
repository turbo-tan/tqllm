#pragma once

#include "quant_kernels.cuh"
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
    {   // Check i8h_mma_split_k4 and i8h_mma_swiglu against non-MMA references
        const int lr = 256, st = 4, rows = lr + st, cols = 8192, nc = 8;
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
        tqllm_cuda::i8h_matvec_fast_split(dw, dsc, dx, dl0, di0, lr, st, cols, nc, nullptr);
        tqllm_cuda::i8h_mma_split_k4(dw, dsc, dx, dl1, di1, lr, st, cols, nc, nullptr);
        auto a0 = copy_to_host(dl0, size_t(nc) * lr), a1 = copy_to_host(dl1, size_t(nc) * lr);
        auto b0 = copy_to_host(di0, size_t(nc) * st), b1 = copy_to_host(di1, size_t(nc) * st);
        float max_l = 0.f, max_i = 0.f;
        for (size_t i = 0; i < a0.size(); ++i) max_l = std::max(max_l, std::fabs(__half2float(a0[i]) - __half2float(a1[i])));
        for (size_t i = 0; i < b0.size(); ++i) max_i = std::max(max_i, std::fabs(b0[i] - b1[i]));
        for (int c = 0; c < nc; ++c) {
            tqllm_cuda::i8h_matvec_fast_split(dw, dsc, dx + size_t(c) * cols, dl0, di0, lr, st, cols, 1, nullptr);
            auto l1 = copy_to_host(dl0, lr); auto i1 = copy_to_host(di0, st);
            if (std::memcmp(l1.data(), a0.data() + size_t(c) * lr, size_t(lr) * sizeof(__half)) != 0 ||
                std::memcmp(i1.data(), b0.data() + size_t(c) * st, size_t(st) * sizeof(float)) != 0) ++failures;
            tqllm_cuda::i8h_mma_split_k4(dw, dsc, dx + size_t(c) * cols, dl1, di1, lr, st, cols, 1, nullptr);
            auto m1 = copy_to_host(dl1, lr); auto mi1 = copy_to_host(di1, st);
            if (std::memcmp(m1.data(), a1.data() + size_t(c) * lr, size_t(lr) * sizeof(__half)) != 0 ||
                std::memcmp(mi1.data(), b1.data() + size_t(c) * st, size_t(st) * sizeof(float)) != 0) ++failures;
        }
        if (max_l > 5e-3f || max_i > 5e-3f) ++failures;
        std::printf("i8h_mma_split_k4 check: max_l=%.2e max_i=%.2e %s\n", max_l, max_i, (max_l <= 5e-3f && max_i <= 5e-3f) ? "OK" : "FAIL");
        cudaFree(dw); cudaFree(dsc); cudaFree(dx); cudaFree(dl0); cudaFree(dl1); cudaFree(di0); cudaFree(di1);
    }
    {
        const int rows = 512, cols = 2048, nc = 8;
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
        tqllm_cuda::i8h_gate_up_swiglu(dwg, dsg, dwu, dsu, dx, dy0, dh0, rows, cols, nc, nullptr);
        tqllm_cuda::i8h_mma_swiglu(dwg, dsg, dwu, dsu, dx, dy1, dh1, rows, cols, nc, nullptr);
        auto y0 = copy_to_host(dy0, size_t(nc) * rows), y1 = copy_to_host(dy1, size_t(nc) * rows);
        auto h0 = copy_to_host(dh0, size_t(nc) * rows), h1 = copy_to_host(dh1, size_t(nc) * rows);
        float max_y = 0.f;
        for (size_t i = 0; i < y0.size(); ++i) max_y = std::max(max_y, std::fabs(y0[i] - y1[i]));
        for (int c = 0; c < nc; ++c) {
            tqllm_cuda::i8h_gate_up_swiglu(dwg, dsg, dwu, dsu, dx + size_t(c) * cols, dy0, dh0, rows, cols, 1, nullptr);
            auto s0 = copy_to_host(dy0, rows); auto sh0 = copy_to_host(dh0, rows);
            if (std::memcmp(s0.data(), y0.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0 ||
                std::memcmp(sh0.data(), h0.data() + size_t(c) * rows, size_t(rows) * sizeof(__half)) != 0) ++failures;
            tqllm_cuda::i8h_mma_swiglu(dwg, dsg, dwu, dsu, dx + size_t(c) * cols, dy1, dh1, rows, cols, 1, nullptr);
            auto s1 = copy_to_host(dy1, rows); auto sh1 = copy_to_host(dh1, rows);
            if (std::memcmp(s1.data(), y1.data() + size_t(c) * rows, size_t(rows) * sizeof(float)) != 0 ||
                std::memcmp(sh1.data(), h1.data() + size_t(c) * rows, size_t(rows) * sizeof(__half)) != 0) ++failures;
        }
        if (max_y > 5e-3f) ++failures;
        std::printf("i8h_mma_swiglu check: max_y=%.2e %s\n", max_y, max_y <= 5e-3f ? "OK" : "FAIL");
        cudaFree(dwg); cudaFree(dwu); cudaFree(dsg); cudaFree(dsu); cudaFree(dx); cudaFree(dy0); cudaFree(dy1); cudaFree(dh0); cudaFree(dh1);
    }
}

}  // namespace tqllm_test
