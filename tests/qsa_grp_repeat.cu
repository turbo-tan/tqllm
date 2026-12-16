// --exact on promises the same text on every run. With a VMM K/V buffer (TQFN_KV_HOST) some of a prompt's picks may sit in
// host memory (free memory decides which pages), and those slices read through QsaGather, which renumbers rows in claim
// order (atomics). Read by the grouped kernel, a row's rounding then followed its slice and the claim order: the same 10K-token
// prompt gave other text per request and per run (3090). A VMM buffer now always reads per query (kv_reads_per_query): the
// gathered result must equal the in-place one bit for bit, on every repeat (Flash-Next Qwen4-35B-A3B shape: 16 heads,
// 2 kv heads, dim 256, 64 queries x 2051 picks over 9K cells).
#include "qwen4exp_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main() {
    int dev = 0, major = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8) { std::printf("qsa_grp_repeat: skipped (sm < 80)\n"); return 77; }
    const int heads = 16, kvh = 2, dim = 256, tokens = 64, width = 2051, cut0 = 9000, reps = 8;
    const int cells = cut0 + tokens;
    const size_t row = size_t(kvh) * dim * sizeof(__nv_bfloat16);
    std::mt19937 rng(20261215);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__nv_bfloat16> k(size_t(cells) * kvh * dim), v(k.size());
    for (auto & x : k) x = __float2bfloat16(nd(rng));
    for (auto & x : v) x = __float2bfloat16(nd(rng));
    std::vector<float> q(size_t(tokens) * heads * dim);
    for (auto & x : q) x = 0.2f * nd(rng);
    // each query picks `width` distinct cells below its cut, in score order (not cell order), as the indexer does; the
    // queries overlap heavily, so many picks race to claim the same cell
    std::vector<int32_t> pos(size_t(tokens) * width); std::vector<uint8_t> val(pos.size(), 1);
    std::vector<int32_t> all(cells);
    for (int t = 0; t < tokens; ++t) {
        const int cut = cut0 + t;
        for (int c = 0; c < cut; ++c) all[size_t(c)] = c;
        std::shuffle(all.begin(), all.begin() + cut, rng);
        for (int i = 0; i < width; ++i) pos[size_t(t) * width + i] = all[size_t(i)];
    }
    __nv_bfloat16 * dk, * dv; float * dq, * dout; int32_t * dp; uint8_t * dval;
    cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2); cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dout, q.size() * 4);
    cudaMalloc(&dp, pos.size() * 4); cudaMalloc(&dval, val.size());
    cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);
    tqllm_cuda::QsaGather gather(cells, row);
    // in place, per query (any_host: the engine's flag for a VMM buffer)
    std::vector<float> ref(q.size()), got(q.size());
    tqllm_cuda::QsaDeviceSelection in_place; in_place.positions = dp; in_place.valid = dval; in_place.width = width;
    tqllm_cuda::qsa_attention_grouped(dq, dk, dv, in_place, nullptr, nullptr, dout, tokens, cut0, heads, kvh, dim, nullptr, true);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error\n"); return 1; }
    cudaMemcpy(ref.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
    int differ = 0;
    for (int r = 0; r < reps; ++r) {
        cudaMemset(dout, 0xff, q.size() * 4);
        gather.run(dp, dval, tokens, width, cut0, dk, dv, nullptr);
        tqllm_cuda::QsaDeviceSelection sel; sel.positions = gather.positions(); sel.valid = dval; sel.width = width;
        tqllm_cuda::qsa_attention_grouped(dq, static_cast<const __nv_bfloat16 *>(gather.keys()), static_cast<const __nv_bfloat16 *>(gather.values()),
                                          sel, nullptr, nullptr, dout, tokens, tokens * width + 1, heads, kvh, dim, nullptr, true);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error\n"); return 1; }
        cudaMemcpy(got.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        differ += std::memcmp(ref.data(), got.data(), q.size() * 4) != 0;
    }
    const bool ok = differ == 0;
    std::printf("QSA gather %d queries x %d picks, per-query reads: %d of %d gathered runs differ from in place\n", tokens, width, differ, reps);
    std::printf("qsa_grp_repeat: %s\n", ok ? "PASS" : "FAIL");
    cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dout); cudaFree(dp); cudaFree(dval);
    return ok ? 0 : 1;
}
