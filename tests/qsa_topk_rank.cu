// QSA indexer top-k on score bits (qsa_topk_bits) against a host full sort of the same keys (score << 32 | ~index,
// descending): the first min(complete blocks, cap) keys in order, for decode / verify rows at 2K-128K positions, with
// many tied scores (coarse values and zeros) and the decode cap (513), the full cap (1024) and the
// wide one (2048: a budget of 8188 positions). Both paths: one block per
// row (0) and the per-split sorts and their merge (1, decode at depth). Run several times: a missing block barrier in the
// sort made it fail run to run (12-07).
#include "qwen4exp_kernels.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
int main() {
    std::mt19937 rng(3); int bad = 0, cases = 0; const int ratio = 4;
    for (int path : {0, 1})
    for (int first : {2100, 8190, 9000, 32373, 105603, 131000}) for (int tokens : {1, 3, 8}) for (int cap : {512, 513, 1024, 1025, 2048}) for (int coarse : {0, 1, 2}) {
        const int blocks = (first + tokens) / ratio;
        std::vector<uint32_t> sc(size_t(tokens) * blocks);
        std::uniform_real_distribution<float> u(0.f, 4.f);
        // coarse 2: a few distinct scores only (thousands of ties in the threshold bin, broken by the index)
        for (auto & v : sc) { float f = u(rng); if (coarse == 1) f = float(int(f * 8)) / 8; if (coarse == 2) f = float(int(f)); if (rng() % 10 == 0) f = 0.f; std::memcpy(&v, &f, 4); }
        uint32_t * ds; uint64_t * dout, * part; const int kCap = tqllm_cuda::qsa_topk_stride(cap);
        cudaMalloc(&ds, sc.size() * 4); cudaMalloc(&dout, size_t(tokens) * kCap * 8); cudaMalloc(&part, size_t(tokens) * tqllm_cuda::kQsaTopkSplits * kCap * 8);
        cudaMemcpy(ds, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice); cudaMemset(dout, 0, size_t(tokens) * kCap * 8);
        tqllm_cuda::qsa_topk_bits(ds, dout, blocks, tokens, first, ratio, cap, nullptr, part, path);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("CUDA error"); return 1; }
        std::vector<uint64_t> out(size_t(tokens) * kCap); cudaMemcpy(out.data(), dout, out.size() * 8, cudaMemcpyDeviceToHost);
        for (int t = 0; t < tokens; ++t) {
            const int complete = (first + t + 1) / ratio, need = std::min(complete, cap);
            std::vector<uint64_t> keys;
            for (int i = 0; i < complete; ++i) keys.push_back((uint64_t(sc[size_t(t) * blocks + i]) << 32) | uint32_t(~uint32_t(i)));
            std::sort(keys.begin(), keys.end(), std::greater<uint64_t>());
            if (std::memcmp(keys.data(), out.data() + size_t(t) * kCap, size_t(need) * 8)) { ++bad; std::printf("FAIL path %d first %d row %d cap %d coarse %d\n", path, first, t, cap, coarse); }
            ++cases;
        }
        cudaFree(ds); cudaFree(dout); cudaFree(part);
    }
    {   // BENCH: a 3-row verify block at 105K positions, decode cap 512
        const int first = 105603, tokens = 3, blocks = (first + tokens) / ratio; constexpr int kCap = 1024;
        std::vector<uint32_t> sc(size_t(tokens) * blocks);
        std::uniform_real_distribution<float> u(0.f, 4.f);
        for (auto & v : sc) { const float f = u(rng); std::memcpy(&v, &f, 4); }
        uint32_t * ds; uint64_t * dout, * part; cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaMalloc(&ds, sc.size() * 4); cudaMalloc(&dout, size_t(tokens) * kCap * 8); cudaMalloc(&part, size_t(tokens) * tqllm_cuda::kQsaTopkSplits * kCap * 8);
        cudaMemcpy(ds, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
        for (int cap_b : {512, 513}) for (int path : {0, 1}) {
            for (int i = 0; i < 5; ++i) tqllm_cuda::qsa_topk_bits(ds, dout, blocks, tokens, first, ratio, cap_b, nullptr, part, path);
            cudaEventRecord(e0);
            for (int i = 0; i < 100; ++i) tqllm_cuda::qsa_topk_bits(ds, dout, blocks, tokens, first, ratio, cap_b, nullptr, part, path);
            cudaEventRecord(e1); cudaEventSynchronize(e1); float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("BENCH qsa_topk cap %d path %d: %.1f us per call (3 rows, 105K positions)\n", cap_b, path, ms * 10.f);
        }
        cudaFree(ds); cudaFree(dout); cudaFree(part);
    }
    std::printf("qsa_topk_rank: %d rows, %d differ\n%s\n", cases, bad, bad ? "QSA_TOPK_RANK FAIL" : "QSA_TOPK_RANK PASS");
    return bad ? 1 : 0;
}
