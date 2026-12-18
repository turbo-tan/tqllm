#pragma once
#include "device_free.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace tqllm {
// cudaMemGetInfo corrected for unified memory (device_free.hpp); 0 on error
inline size_t device_free_bytes(size_t * total_out = nullptr) {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { cudaGetLastError(); fr = tot = 0; }
    int dev = 0, integrated = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
    std::string text;
    if (integrated) { std::ifstream mi("/proc/meminfo"); text.assign(std::istreambuf_iterator<char>(mi), std::istreambuf_iterator<char>()); }
    if (total_out) *total_out = tot;
    return usable_free_bytes(fr, tot, integrated != 0, text);
}

// Measure sustained pinned-host -> device PCIe H2D bandwidth (~15 ms on discrete GPUs).
// Returns fallback_gbps on host-coherent GPUs (e.g. GB10) or if any allocation/copy probe fails.
// Always synchronizes `ps` before freeing temporary buffers so partial async copy failures never
// leave DMA reading freed host/device memory, and clears any probe CUDA error before returning.
inline double measure_pcie_h2d_gbps(cudaStream_t ps, double fallback_gbps = 12.0) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return fallback_gbps;
    }
    int coherent = 0;
    if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        coherent = 0;
    }
    if (coherent) return fallback_gbps;

    constexpr size_t kProbeBytes = size_t(16) << 20;
    constexpr int kWarmups = 4;
    constexpr int kSamples = 5;
    double gbps = fallback_gbps;
    void * h_tmp = nullptr;
    void * d_tmp = nullptr;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    const bool ok_alloc = cudaMallocHost(&h_tmp, kProbeBytes) == cudaSuccess &&
                          cudaMalloc(&d_tmp, kProbeBytes) == cudaSuccess &&
                          cudaEventCreate(&ev0) == cudaSuccess &&
                          cudaEventCreate(&ev1) == cudaSuccess;
    if (ok_alloc) {
        std::memset(h_tmp, 0, kProbeBytes);
        bool ok = true;
        for (int w = 0; w < kWarmups && ok; ++w) {
            ok = cudaMemcpyAsync(d_tmp, h_tmp, kProbeBytes, cudaMemcpyHostToDevice, ps) == cudaSuccess;
        }
        if (ok) ok = cudaStreamSynchronize(ps) == cudaSuccess;
        std::vector<double> samples;
        samples.reserve(size_t(kSamples));
        for (int r = 0; r < kSamples && ok; ++r) {
            const bool ok_copy =
                cudaEventRecord(ev0, ps) == cudaSuccess &&
                cudaMemcpyAsync(d_tmp, h_tmp, kProbeBytes, cudaMemcpyHostToDevice, ps) == cudaSuccess &&
                cudaMemcpyAsync(d_tmp, h_tmp, kProbeBytes, cudaMemcpyHostToDevice, ps) == cudaSuccess &&
                cudaEventRecord(ev1, ps) == cudaSuccess &&
                cudaEventSynchronize(ev1) == cudaSuccess;
            float ms = 0.0f;
            if (ok_copy && cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.05f) {
                samples.push_back((2.0 * double(kProbeBytes)) / (double(ms) * 1.0e6));
            } else {
                ok = false;
            }
        }
        // Always drain `ps` before freeing d_tmp/h_tmp in case a warmup or sample burst failed mid-way.
        const bool sync_ok = cudaStreamSynchronize(ps) == cudaSuccess;
        if (!samples.empty()) {
            std::sort(samples.begin(), samples.end());
            // Upper quartile (index 3 of 5) filters P-state ramp-up without trusting a single outlier.
            gbps = std::clamp(samples[(samples.size() * 3u) / 4u], 4.0, 128.0);
        }
        if (!ok || !sync_ok || samples.empty()) (void)cudaGetLastError();
    } else {
        (void)cudaGetLastError();
    }
    if (ev0) (void)cudaEventDestroy(ev0);
    if (ev1) (void)cudaEventDestroy(ev1);
    if (d_tmp) (void)cudaFree(d_tmp);
    if (h_tmp) (void)cudaFreeHost(h_tmp);
    return gbps;
}
}  // namespace tqllm
