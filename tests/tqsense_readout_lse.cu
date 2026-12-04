// tqSense readouts: the device log-softmax pick (readout_lse.cu) equals the host logprobs path (read_first_logprobs: max
// and sum of exp in double over the full vocabulary) for every column and candidate, columns ld apart with ld > vocab.
#include "models/qwen/qwen35/readout_lse.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    const int vocab = 248320, ld = 248832, cols = 37;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 4.f);
    std::vector<float> lg(size_t(cols) * ld, 1e30f);  // padding past vocab must not count
    for (int c = 0; c < cols; ++c)
        for (int i = 0; i < vocab; ++i) lg[size_t(c) * ld + i] = nd(rng) + (c % 5 == 0 && i == c ? 40.f : 0.f);
    std::vector<uint32_t> ids;
    std::vector<int> off{0};
    for (int c = 0; c < cols; ++c) {
        for (int k = 0; k < c % 4; ++k) ids.push_back(uint32_t(rng() % vocab));  // 0..3 candidates (some columns none)
        if (c % 5 == 0) ids.push_back(uint32_t(c));
        ids.push_back(uint32_t(vocab - 1));
        off.push_back(int(ids.size()));
    }
    float * d_lg; uint32_t * d_ids; int * d_off; double * d_out;
    cudaMalloc(&d_lg, lg.size() * 4); cudaMalloc(&d_ids, ids.size() * 4); cudaMalloc(&d_off, off.size() * 4); cudaMalloc(&d_out, ids.size() * 8);
    cudaMemcpy(d_lg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_off, off.data(), off.size() * 4, cudaMemcpyHostToDevice);
    // two launches over column groups (as the engine runs them): the second reads its offsets from off + 20
    tqllm_cuda::readout_logprobs(d_lg, ld, vocab, 20, d_ids, d_off, d_out, nullptr);
    tqllm_cuda::readout_logprobs(d_lg + size_t(20) * ld, ld, vocab, cols - 20, d_ids, d_off + 20, d_out, nullptr);
    std::vector<double> got(ids.size());
    cudaMemcpy(got.data(), d_out, got.size() * 8, cudaMemcpyDeviceToHost);
    if (cudaGetLastError() != cudaSuccess) { std::fprintf(stderr, "CUDA error\n"); return 1; }
    double worst = 0;
    for (int c = 0; c < cols; ++c) {
        const float * l = lg.data() + size_t(c) * ld;
        double mx = -INFINITY, z = 0;
        for (int i = 0; i < vocab; ++i) mx = std::max(mx, double(l[i]));
        for (int i = 0; i < vocab; ++i) z += std::exp(double(l[i]) - mx);
        const double lse = mx + std::log(z);
        for (int k = off[c]; k < off[c + 1]; ++k) worst = std::max(worst, std::fabs(got[k] - (double(l[ids[k]]) - lse)));
    }
    std::printf("readout log-softmax: %zu candidates over %d columns, max |device - host| = %.3g\n", ids.size(), cols, worst);
    return worst <= 1e-9 ? 0 : 1;
}
