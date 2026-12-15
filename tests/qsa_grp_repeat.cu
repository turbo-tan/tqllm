// --exact on promises the same text on every run. With part of the K/V in host memory (TQFN_KV_HOST, VMM pages), prefill
// slices of 32+ queries read their selected rows through QsaGather and then the grouped Tensor-Core kernel, which tiles and
// sums by compact row. The gather numbered rows in claim order (atomics), so the same prompt summed in another order on
// every run (10K-token prompt on a 3090: prefill residual differs from the first QSA layer). The gather now numbers those
// rows in cell order: checked directly (row order follows cell order), and end to end (gather + grouped attention, the
// Flash-Next Qwen4-35B-A3B shape: 16 heads, 2 kv heads, dim 256, 64 queries x 2051 picks, bit-identical over repeats).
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
    std::vector<float> first(q.size()), again(q.size());
    std::vector<int32_t> remap(pos.size());
    bool ordered = true; int differ = 0;
    for (int r = 0; r < reps; ++r) {
        gather.run(dp, dval, tokens, width, cut0, dk, dv, nullptr);
        tqllm_cuda::QsaDeviceSelection sel; sel.positions = gather.positions(); sel.valid = dval; sel.width = width;
        tqllm_cuda::qsa_attention_grouped(dq, static_cast<const __nv_bfloat16 *>(gather.keys()), static_cast<const __nv_bfloat16 *>(gather.values()),
                                          sel, nullptr, nullptr, dout, tokens, tokens * width + 1, heads, kvh, dim, nullptr, false);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error\n"); return 1; }
        cudaMemcpy(remap.data(), gather.positions(), remap.size() * 4, cudaMemcpyDeviceToHost);
        // compact row of every cell: the cells' rows must rise with the cell index
        std::vector<int> row_of(size_t(cells), -1);
        for (size_t i = 0; i < pos.size(); ++i) if (remap[i] >= 0) row_of[size_t(pos[i])] = remap[i];
        int last = -1;
        for (int c = 0; c < cells; ++c) if (row_of[size_t(c)] >= 0) { ordered = ordered && row_of[size_t(c)] == last + 1; last = row_of[size_t(c)]; }
        cudaMemcpy(r ? again.data() : first.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        if (r && std::memcmp(first.data(), again.data(), q.size() * 4) != 0) ++differ;
    }
    const bool ok = ordered && differ == 0;
    std::printf("QSA gather %d queries x %d picks: compact rows %s; gather + grouped attention: %d of %d repeats differ\n",
                tokens, width, ordered ? "in cell order" : "NOT in cell order", differ, reps - 1);
    std::printf("qsa_grp_repeat: %s\n", ok ? "PASS" : "FAIL");
    cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dout); cudaFree(dp); cudaFree(dval);
    return ok ? 0 : 1;
}
