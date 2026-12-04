// tqSense embedding mode: the embedder reads a base matrix in place from the chat engine, which holds Q8_0 as I8H (int8 +
// the per-32 FP16 scale repeated per 16; src/formats/weight/i8h.cpp). Decoded to BF16 (pplx_i8h_to_bf16) it must give the
// same bits as the GGUF's Q8_0 blocks through the embedder's own decoder (embed_multi_q8_0), or the shared base would not
// be the base the embedding model was measured with.
#include "formats/weight/quant_kernels.cuh"
#include "models/qwen/qwen35/pplx_embed.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    const int rows = 96, cols = 4096, nb = rows * cols / 32;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> q8(size_t(nb) * 34);
    std::vector<int8_t> q(size_t(rows) * cols);
    std::vector<__half> sc(size_t(rows) * cols / 16);
    for (int b = 0; b < nb; ++b) {  // scales over several binades (and a few subnormal FP16 ones), int8 over the full range
        const __half d = __float2half_rn(std::ldexp(0.5f + 0.5f * std::fabs(nd(rng)), -int(rng() % 24)));
        std::memcpy(&q8[size_t(b) * 34], &d, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t v = int8_t(int(rng() % 255) - 127);
            q8[size_t(b) * 34 + 2 + i] = uint8_t(v);
            q[size_t(b) * 32 + i] = v;
        }
        sc[2 * size_t(b)] = sc[2 * size_t(b) + 1] = d;  // the Q8_0 loader's I8H scales
    }
    std::vector<uint32_t> idx(rows);
    for (int i = 0; i < rows; ++i) idx[size_t(i)] = uint32_t(i);
    void *dq8, *dq, *ds, *dix, *da, *db;
    cudaMalloc(&dq8, q8.size()); cudaMalloc(&dq, q.size()); cudaMalloc(&ds, sc.size() * 2); cudaMalloc(&dix, idx.size() * 4);
    cudaMalloc(&da, q.size() * 2); cudaMalloc(&db, q.size() * 2);
    cudaMemcpy(dq8, q8.data(), q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dix, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice);
    tqllm_cuda::embed_multi_q8_0(dq8, static_cast<const uint32_t *>(dix), rows, static_cast<__nv_bfloat16 *>(da), cols, nullptr);
    tqllm::pplx_i8h_to_bf16(dq, ds, q.size(), db);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("tqsense-embed: CUDA error\n"); return 1; }
    std::vector<uint16_t> a(q.size()), b(q.size());
    cudaMemcpy(a.data(), da, a.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), db, b.size() * 2, cudaMemcpyDeviceToHost);
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
    std::printf("tqsense-embed: I8H -> BF16 vs Q8_0 -> BF16 over %zu values: %zu differ -> %s\n", a.size(), diff, diff ? "FAIL" : "PASS");
    for (void * p : {dq8, dq, ds, dix, da, db}) cudaFree(p);
    return diff ? 1 : 0;
}
