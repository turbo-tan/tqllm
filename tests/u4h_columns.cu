// u4h-family matvec with 9..64 columns (several sequences' verify rows) must give each column the bits of a one-column
// launch: short matrices split their column tiles over CTAs, longer ones keep every tile in one CTA (16 / 24 / 32-column
// kernels; 33..64 columns as two 32-column blocks per row block). Formats 13 (IQ4_NL-like) and 15 (8-bit) at the Flash-Next dense shapes.
// The grouped expert GEMM: each count from 1 to 130 gives the bits of a full block and writes nothing else, and a block with 8 inputs
// costs clearly less than one with 64 (device time).
#include "formats/weight/quant_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
static bool grouped_gemm() {
    // 5: IQ3_XXS and 18: 8-bit, at the expert shapes of NemoChonk Nano. One launch holds experts with 1..130 inputs.
    std::mt19937 rng(11); std::uniform_int_distribution<int> byte(0, 255); std::normal_distribution<float> nd(0.f, 1.f);
    const int cap = 192, experts = 130, rows = 192, cols = 768;
    bool ok = true;
    for (int fmt : {5, 18}) {
        std::vector<uint8_t> w(size_t(experts) * rows * cols), aux(size_t(experts) * rows * cols / 4);
        for (auto & b : w) b = uint8_t(byte(rng));
        auto * ah = reinterpret_cast<__half *>(aux.data());
        for (size_t i = 0; i < aux.size() / 2; ++i) ah[i] = __float2half(0.002f + 0.01f * std::abs(nd(rng)));
        std::vector<__half> x(size_t(cap) * cols); for (auto & v : x) v = __float2half(nd(rng));
        std::vector<int> groups(size_t(experts) * cap), full(experts, cap), counts(experts);
        // every expert reads the same inputs and writes its own rows of y
        std::vector<__half> xe(size_t(experts) * cap * cols);
        for (int e = 0; e < experts; ++e) {
            counts[size_t(e)] = e + 1;
            std::copy(x.begin(), x.end(), xe.begin() + ptrdiff_t(size_t(e) * cap * cols));
            for (int c = 0; c < cap; ++c) groups[size_t(e) * cap + c] = e * cap + c;
        }
        uint8_t * dw = nullptr, * da = nullptr; __half * dx = nullptr; int * dg = nullptr, * df = nullptr, * dc = nullptr;
        __nv_bfloat16 * ya = nullptr, * yb = nullptr;
        const size_t yn = size_t(experts) * cap * rows;
        cudaMalloc(&dw, w.size()); cudaMalloc(&da, aux.size()); cudaMalloc(&dx, xe.size() * 2); cudaMalloc(&dg, groups.size() * 4);
        cudaMalloc(&df, full.size() * 4); cudaMalloc(&dc, counts.size() * 4); cudaMalloc(&ya, yn * 2); cudaMalloc(&yb, yn * 2);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); cudaMemcpy(da, aux.data(), aux.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, xe.data(), xe.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dg, groups.data(), groups.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(df, full.data(), full.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dc, counts.data(), counts.size() * 4, cudaMemcpyHostToDevice);
        const auto run = [&](const int * n, __nv_bfloat16 * y, int used) {
            tqllm_cuda::k_expert_gemm(fmt, dw, da, dx, y, rows, cols, n, dg, cap, used, 1, true, nullptr);
        };
        cudaMemset(ya, 0xa5, yn * 2); cudaMemset(yb, 0x5a, yn * 2);  // two fills: columns that both launches leave out differ
        run(df, ya, experts); run(dc, yb, experts); cudaDeviceSynchronize();
        std::vector<uint16_t> a(yn), b(yn);
        cudaMemcpy(a.data(), ya, yn * 2, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), yb, yn * 2, cudaMemcpyDeviceToHost);
        for (int e = 0; e < experts && ok; ++e) {
            const size_t at = size_t(e) * cap * rows, used = size_t(counts[size_t(e)]) * rows, all = size_t(cap) * rows;
            const bool same = !std::memcmp(a.data() + at, b.data() + at, used * 2);
            const bool clean = std::all_of(b.begin() + ptrdiff_t(at + used), b.begin() + ptrdiff_t(at + all), [](uint16_t v) { return v == 0x5a5a; });
            if (!same || !clean) { std::printf("FAIL: grouped GEMM fmt %d, %d inputs: %s\n", fmt, e + 1, same ? "writes past its inputs" : "other bits than a full block"); ok = false; }
        }
        // Device time, the minimum of interleaved runs. 16 experts: their weights (under 3 MB) stay in the L2 cache of every card with
        // these kernels, so memory speed does not decide.
        cudaEvent_t t0 = nullptr, t1 = nullptr;
        cudaEventCreate(&t0); cudaEventCreate(&t1);
        const auto ms = [&](int n) {
            std::fill(counts.begin(), counts.end(), n);
            cudaMemcpy(dc, counts.data(), counts.size() * 4, cudaMemcpyHostToDevice);
            constexpr int warm = 5, timed = 50;
            for (int i = 0; i < warm; ++i) run(dc, yb, 16);
            cudaEventRecord(t0);
            for (int i = 0; i < timed; ++i) run(dc, yb, 16);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            float all = 0; cudaEventElapsedTime(&all, t0, t1);
            return double(all) / timed;
        };
        double few = 1e9, many = 1e9;
        for (int i = 0; i < 12; ++i) { few = std::min(few, ms(8)); many = std::min(many, ms(64)); }
        std::printf("grouped GEMM fmt %d: %.4f ms with 8 inputs per expert, %.4f ms with 64\n", fmt, few, many);
        if (few > 0.5 * many) { std::printf("FAIL: grouped GEMM fmt %d: a nearly empty block costs as much as a full one\n", fmt); ok = false; }
        cudaEventDestroy(t0); cudaEventDestroy(t1);
        for (void * p : {(void *)dw, (void *)da, (void *)dx, (void *)dg, (void *)df, (void *)dc, (void *)ya, (void *)yb}) cudaFree(p);
    }
    return ok;
}

int main() {
    std::mt19937 rng(7); std::uniform_int_distribution<int> byte(0, 255); std::normal_distribution<float> nd(0.f, 1.f);
    struct Shape { int rows, k; };
    const Shape shapes[] = {{320, 10240}, {640, 2560}, {512, 2560}, {2560, 640}, {10240, 2560}, {1792, 1024}};
    const int widths[] = {9, 12, 16, 20, 24, 32, 33, 40, 48, 56, 64};
    bool ok = true;
    int cc_major = 0; cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    for (int fmt : {13, 15}) for (const auto & sh : shapes) {
        if (fmt == 13 && cc_major < 8) continue;  // IQ4_NL-like has only the tensor-core kernel (sm_80+)
        const int rows = sh.rows, k = sh.k, maxc = 64;
        std::vector<uint8_t> w(size_t(rows) * k); for (auto & b : w) b = uint8_t(byte(rng));
        std::vector<__half> aux(size_t(rows) * k / 4); for (auto & a : aux) a = __float2half(0.002f + 0.01f * std::abs(nd(rng)));
        std::vector<__half> x(size_t(maxc) * k); for (auto & v : x) v = __float2half(nd(rng));
        uint8_t * dw = nullptr; __half * da = nullptr, * dx = nullptr; float * y1 = nullptr, * y2 = nullptr;
        cudaMalloc(&dw, w.size()); cudaMalloc(&da, aux.size() * 2); cudaMalloc(&dx, x.size() * 2);
        cudaMalloc(&y1, size_t(maxc) * rows * 4); cudaMalloc(&y2, size_t(maxc) * rows * 4);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); cudaMemcpy(da, aux.data(), aux.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
        for (int c = 0; c < maxc; ++c) tqllm_cuda::u4h_family_matvec_f32(fmt, dw, da, dx + size_t(c) * k, y1 + size_t(c) * rows, rows, k, 1, nullptr);
        for (int n : widths) {
            cudaMemset(y2, 0xff, size_t(maxc) * rows * 4);
            tqllm_cuda::u4h_family_matvec_f32(fmt, dw, da, dx, y2, rows, k, n, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> a(size_t(n) * rows), b(a.size());
            cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost);
            if (std::memcmp(a.data(), b.data(), a.size() * 4)) { std::printf("FAIL: fmt %d, %d x %d, %d columns differ from one-column launches\n", fmt, rows, k, n); ok = false; }
        }
        cudaFree(dw); cudaFree(da); cudaFree(dx); cudaFree(y1); cudaFree(y2);
    }
    if (cc_major >= 8) ok = grouped_gemm() && ok;
    else std::puts("SKIP: IQ4_NL-like columns and the grouped GEMM: needs the sm_80+ tensor-core kernels");
    if (cudaGetLastError() != cudaSuccess) { std::puts("FAIL: CUDA error"); ok = false; }
    std::puts(ok ? "u4h columns: PASS (9..64 columns bit-identical to one-column launches, split and unsplit grids)" : "u4h columns: FAIL");
    return ok ? 0 : 1;
}
