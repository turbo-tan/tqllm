// fn_softmax_peak (the MTP draft confidence) vs a double-precision host reference, and the build's default stream.
#include "qwen4exp_kernels.cuh"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
#error "CUDA builds use the per-thread default stream (no legacy stream): CUDA_API_PER_THREAD_DEFAULT_STREAM must be defined"
#endif

int main() {
    int failures = 0;
    std::mt19937 rng(7);
    for (int n : {1, 31, 1024, 65536, 151936}) for (float spread : {0.5f, 4.f, 40.f}) {
        std::normal_distribution<float> d(0.f, spread);
        std::vector<float> x(n); for (auto & v : x) v = d(rng);
        if (n > 1) x[n / 3] += 3 * spread;  // a clear winner on some rows
        double mx = -INFINITY; int want_id = 0;
        for (int i = 0; i < n; ++i) if (x[i] > mx) { mx = double(x[i]); want_id = i; }
        double s = 0; for (float v : x) s += std::exp(double(v) - mx);
        const double want = 1.0 / s;
        float * dx = nullptr, * dout = nullptr; uint32_t * did = nullptr;
        cudaMalloc(&dx, n * 4); cudaMalloc(&dout, 4 * (1 + tqllm_cuda::kFnSoftmaxPeakScratch)); cudaMalloc(&did, 4);
        cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice);
        tqllm_cuda::fn_softmax_peak(dx, n, dout, nullptr, did);
        float got = 0; uint32_t got_id = 0;
        cudaMemcpy(&got, dout, 4, cudaMemcpyDeviceToHost); cudaMemcpy(&got_id, did, 4, cudaMemcpyDeviceToHost);
        cudaFree(dx); cudaFree(dout); cudaFree(did);
        if (cudaGetLastError() != cudaSuccess || !(std::fabs(got - want) <= 1e-5 + 1e-4 * want) || int(got_id) != want_id) {
            std::printf("FAIL n %d spread %.1f: peak %.8f (ref %.8f) id %u (ref %d)\n", n, spread, got, want, got_id, want_id); ++failures;
        }
    }
    std::printf("softmax peak: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
