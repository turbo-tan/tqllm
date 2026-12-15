// u4h-bench: time the u4h matvec on decode-sized shapes and print achieved weight bandwidth (GB/s), per MT tiling.
// Weight values do not matter for speed (random bytes); x is zero. Each timing reads a matrix set larger than L2 so
// every launch streams its weights from DRAM, as a decode step does.
//   u4h-bench [ncols]        (default 1; the decode verify block is 2-8 columns)
#include "src/formats/weight/quant_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int ncols = argc > 1 ? std::atoi(argv[1]) : 1;
    // Qwen4-35B-A3B decode shapes (rows x k) seen in the tuner log on a 3090, plus the dense LM-head-like and tiny ones
    const int shapes[][2] = {{2048, 4096}, {2048, 512}, {4096, 2048}, {5632, 2048}, {8192, 2048},
                             {22528, 512}, {256, 8192}, {32, 2048}, {4, 8192}, {16, 4096}};
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    __half * x; CK(cudaMalloc(&x, size_t(8) * 8192 * sizeof(__half))); CK(cudaMemset(x, 0, size_t(8) * 8192 * sizeof(__half)));
    __nv_bfloat16 * y; CK(cudaMalloc(&y, size_t(8) * 32768 * sizeof(__nv_bfloat16)));
    std::printf("ncols %d\n%-13s %8s  %s\n", ncols, "rows x k", "MB", "MT1 / MT2 / MT4 / MT5(prefetch): us (GB/s)");
    for (const auto & sh : shapes) {
        const int rows = sh[0], k = sh[1];
        const size_t wbytes = size_t(rows) * k / 2, sbytes = size_t(rows) * (k / 32) * sizeof(__half2);
        const int copies = int(64e6 / double(wbytes + sbytes)) + 2;  // > 64 MB in all: past the 6 MB L2
        std::vector<uint8_t *> w(copies); std::vector<__half2 *> sm(copies);
        for (int i = 0; i < copies; ++i) {
            CK(cudaMalloc(&w[i], wbytes)); CK(cudaMalloc(&sm[i], sbytes));
            CK(cudaMemset(w[i], 0x5A, wbytes)); CK(cudaMemset(sm[i], 0x30, sbytes));
        }
        std::printf("%5d x %-5d %8.2f ", rows, k, (wbytes + sbytes) / 1e6);
        for (int mt : {1, 2, 4, 5}) {
            for (int i = 0; i < copies; ++i) tqllm_cuda::u4h_matvec_mt(w[i], sm[i], x, y, rows, k, ncols, mt, s);
            const int reps = 4;
            CK(cudaEventRecord(a, s));
            for (int r = 0; r < reps; ++r)
                for (int i = 0; i < copies; ++i) tqllm_cuda::u4h_matvec_mt(w[i], sm[i], x, y, rows, k, ncols, mt, s);
            CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); CK(cudaGetLastError());
            float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
            const double us = 1e3 * ms / (reps * copies);
            std::printf(" %6.1f (%4.0f)", us, (wbytes + sbytes) / (us * 1e3));
        }
        std::printf("\n");
        for (int i = 0; i < copies; ++i) { CK(cudaFree(w[i])); CK(cudaFree(sm[i])); }
    }
    return 0;
}
