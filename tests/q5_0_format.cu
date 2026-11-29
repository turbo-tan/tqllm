// Q5_0 (GGUF 6) loader: random blocks load into I8H exactly (dequantised rows == the host dequantiser bit for bit, as
// FP16), and the f32 matvec matches an fp64 reference of the same weights. ISTA's GSQ-RCO Flash-Next Q2_0 file holds
// shared-expert projections in Q5_0; before this loader the engine stopped at load ("projection format unsupported").
#include "formats/weight/dequant.hpp"
#include "formats/weight/weight_format.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }

int main() {
    const int rows = 96, cols = 2560, nb = cols / 32, n = 3;
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<char> raw(size_t(rows) * nb * 22);
    for (size_t b = 0; b < size_t(rows) * nb; ++b) {
        char * blk = raw.data() + b * 22;
        const __half d = __float2half(0.002f * (1.f + std::fabs(nd(rng))));
        std::memcpy(blk, &d, 2);
        for (int i = 2; i < 22; ++i) blk[i] = char(byte(rng));
    }
    const auto * fmt = tqllm::weight_format(6);
    if (!fmt) { std::printf("FAIL: no Q5_0 format (GGUF type 6)\n"); return 1; }
    std::vector<float> w(size_t(rows) * cols);
    tqllm::dequantize_host(6, raw.data(), w.data(), int64_t(w.size()));
    std::vector<void *> keep;
    tqllm::Upload up = [&](const void * h, size_t bytes) { void * p; check(cudaMalloc(&p, bytes)); check(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice)); keep.push_back(p); return static_cast<const void *>(p); };
    const tqllm::Mat m = fmt->load(raw, rows, cols, up, nullptr);
    __half * dw; check(cudaMalloc(&dw, w.size() * 2));
    m.fmt->dequant_h(m, dw, nullptr);
    std::vector<__half> got(w.size());
    check(cudaMemcpy(got.data(), dw, got.size() * 2, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        const __half e = __float2half(w[i]);
        if (std::memcmp(&e, &got[i], 2)) ++bad;
    }
    std::vector<__half> x(size_t(n) * cols);
    for (auto & v : x) v = __float2half(nd(rng));
    __half * dx; float * dy;
    check(cudaMalloc(&dx, x.size() * 2)); check(cudaMalloc(&dy, size_t(n) * rows * 4));
    check(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    m.fmt->matvec_f32(m, dx, dy, n, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<float> y(size_t(n) * rows);
    check(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int t = 0; t < n; ++t)
        for (int r = 0; r < rows; ++r) {
            double s = 0, mag = 0;
            for (int c = 0; c < cols; ++c) { const double p = double(w[size_t(r) * cols + c]) * __half2float(x[size_t(t) * cols + c]); s += p; mag += std::fabs(p); }
            worst = std::max(worst, std::fabs(y[size_t(t) * rows + r] - s) / (mag / std::sqrt(double(cols)) + 1e-6));
        }
    const bool ok = bad == 0 && worst < 2e-2;
    std::printf("Q5_0 -> I8H: %zu of %zu weights differ from the host dequantiser, matvec worst rel err %.2e: %s\n", bad, w.size(), worst, ok ? "PASS" : "FAIL");
    for (void * p : keep) cudaFree(p);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    return ok ? 0 : 1;
}
