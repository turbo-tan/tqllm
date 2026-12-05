// fn_softmax_peak (the MTP draft confidence and token) vs a double-precision host reference and the host argmax, bit for bit
// vs the one-block kernel it replaced (one 1024-thread block: the same per-thread order and butterflies), and the build's
// default stream.
#include "qwen4exp_kernels.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
#error "CUDA builds use the per-thread default stream (no legacy stream): CUDA_API_PER_THREAD_DEFAULT_STREAM must be defined"
#endif

// the previous one-block fn_softmax_peak_k (reference for the bits of the 32-block version)
__global__ void peak_one_block_k(const float * x, int n, float * out, uint32_t * out_id) {
    __shared__ float red[32]; __shared__ uint32_t rid[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float m = -INFINITY; uint32_t bi = 0;
    for (int i = tid; i < n; i += blockDim.x) { const float v = x[i]; if (v > m || (v == m && uint32_t(i) < bi)) { m = v; bi = uint32_t(i); } }
    for (int d = 16; d; d >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, m, d); const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, d); if (ov > m || (ov == m && oi < bi)) { m = ov; bi = oi; } }
    if (!lane) { red[warp] = m; rid[warp] = bi; } __syncthreads();
    if (tid < 32) { float v = tid < nw ? red[tid] : -INFINITY; uint32_t vi = tid < nw ? rid[tid] : 0u;
        for (int d = 16; d; d >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, d); const uint32_t oi = __shfl_xor_sync(0xffffffffu, vi, d); if (ov > v || (ov == v && oi < vi)) { v = ov; vi = oi; } }
        if (!tid) { red[0] = v; *out_id = vi; } }
    __syncthreads(); const float mx = red[0]; __syncthreads();
    float s = 0.f; for (int i = tid; i < n; i += blockDim.x) s += __expf(x[i] - mx);
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (!lane) red[warp] = s; __syncthreads();
    if (tid < 32) { float v = tid < nw ? red[tid] : 0.f; for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d); if (!tid) *out = 1.f / v; }
}

int main() {
    int failures = 0;
    std::mt19937 rng(7);
    for (int n : {1, 31, 1024, 65536, 151936, 248320}) for (float spread : {0.5f, 4.f, 40.f}) {
        std::normal_distribution<float> d(0.f, spread);
        std::vector<float> x(n); for (auto & v : x) v = d(rng);
        if (n > 1) x[n / 3] += 3 * spread;  // a clear winner on some rows
        if (n > 2 && spread > 1.f) x[2 * n / 3] = x[n / 3];  // a tie for the top: the lower index wins
        double mx = -INFINITY; for (float v : x) mx = std::max(mx, double(v));
        double s = 0; for (float v : x) s += std::exp(double(v) - mx);
        const double want = 1.0 / s;
        size_t want_id = 0; for (size_t i = 1; i < x.size(); ++i) if (x[i] > x[want_id]) want_id = i;
        float * dx = nullptr, * dout = nullptr, * dref = nullptr; uint32_t * did = nullptr;
        cudaMalloc(&dx, n * 4); cudaMalloc(&dout, 4 * (1 + tqllm_cuda::kFnSoftmaxPeakScratch)); cudaMalloc(&dref, 4); cudaMalloc(&did, 8);
        cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice);
        tqllm_cuda::fn_softmax_peak(dx, n, dout, nullptr, did);
        peak_one_block_k<<<1, 1024>>>(dx, n, dref, did + 1);
        float got = 0, ref = 0; uint32_t ids[2] = {};
        cudaMemcpy(&got, dout, 4, cudaMemcpyDeviceToHost); cudaMemcpy(&ref, dref, 4, cudaMemcpyDeviceToHost); cudaMemcpy(ids, did, 8, cudaMemcpyDeviceToHost);
        cudaFree(dx); cudaFree(dout); cudaFree(dref); cudaFree(did);
        if (cudaGetLastError() != cudaSuccess || !(std::fabs(got - want) <= 1e-5 + 1e-4 * want) || ids[0] != want_id) {
            std::printf("FAIL n %d spread %.1f: peak %.8f id %u, reference %.8f id %zu\n", n, spread, got, ids[0], want, want_id); ++failures;
        }
        if (std::memcmp(&got, &ref, 4) != 0 || ids[0] != ids[1]) {
            std::printf("FAIL n %d spread %.1f: 32 blocks %.9g id %u, one block %.9g id %u (bits differ)\n", n, spread, got, ids[0], ref, ids[1]); ++failures;
        }
    }
    std::printf("softmax peak: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
