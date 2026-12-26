// tile_expert_rows_device (resident GB10 banks tiled in place) must write the same bytes as the host tile_expert_rows the
// packed-experts path uses, expert by expert, for every tileable format's block size.
#include "quant_kernels.cuh"
#include "models/qwen/qwen4exp/prefill_plan.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <random>
#include <vector>
int main() {
    int bad = 0;
    std::mt19937 g(5);
    for (int fmt : {4, 5, 10, 14, 16, 0, 1}) {
        const int bpb = tqllm_cuda::tiled_block_bytes(fmt);
        if (!bpb) continue;
        for (auto [rows, k, count] : {std::array<int, 3>{640, 2560, 3}, std::array<int, 3>{2560, 640, 2}, std::array<int, 3>{32, 128, 5}}) {
            const size_t stride = size_t(rows) * (k / 32) * bpb;
            std::vector<char> h(stride * count), want(h.size());
            for (auto & c : h) c = char(g() & 255);
            for (int e = 0; e < count; ++e) tqllm_cuda::tile_expert_rows(h.data() + e * stride, want.data() + e * stride, rows, k, bpb);
            char * d = nullptr; cudaMalloc(&d, h.size()); cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice);
            tqllm_cuda::tile_expert_rows_device(d, count, rows, k, bpb, nullptr);
            std::vector<char> got(h.size()); cudaMemcpy(got.data(), d, got.size(), cudaMemcpyDeviceToHost); cudaFree(d);
            if (std::memcmp(got.data(), want.data(), got.size())) { std::printf("FAIL: fmt %d (bpb %d) %d x %d x %d\n", fmt, bpb, count, rows, k); ++bad; }
        }
        {   // by blocks of a multiple of 16 rows (the output head's copies): the bytes of one tiling
            const int rows = 80, k = 256; const size_t row = size_t(k / 32) * bpb;
            std::vector<char> h(rows * row), want(h.size()), got(h.size());
            for (auto & c : h) c = char(g() & 255);
            tqllm_cuda::tile_expert_rows(h.data(), want.data(), rows, k, bpb);
            char * d = nullptr; cudaMalloc(&d, h.size()); cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice);
            for (int r0 = 0; r0 < rows; r0 += 32) tqllm_cuda::tile_expert_rows_device(d + r0 * row, 1, std::min(32, rows - r0), k, bpb, nullptr);
            cudaMemcpy(got.data(), d, got.size(), cudaMemcpyDeviceToHost); cudaFree(d);
            if (got != want) { std::printf("FAIL: fmt %d (bpb %d) tiled by row blocks\n", fmt, bpb); ++bad; }
        }
    }
    if (cudaGetLastError() != cudaSuccess) { std::puts("FAIL: CUDA error"); ++bad; }
    {   // a head copy whose tiling finds no room (2 TB asked for): no copy, and no error left for the next check
        char * d = nullptr; cudaMalloc(&d, 4096); bool pending = false;
        const auto copy = tqllm::head_copy_or_none([&]() -> std::unique_ptr<int> {
            tqllm_cuda::tile_expert_rows_device(d, 1 << 30, 16, 4096, 1, nullptr); return std::make_unique<int>(1); },
            [&] { pending = cudaPeekAtLastError() != cudaSuccess; tqllm_cuda::clear_device_error(); });
        if (copy || !pending || cudaPeekAtLastError() != cudaSuccess) { std::printf("FAIL: forced allocation failure: copy %d, error pending %d, left %d\n", copy != nullptr, pending, int(cudaPeekAtLastError())); ++bad; }
        cudaFree(d);
    }
    std::puts(bad ? "tile device: FAIL" : "tile device: PASS (in-place device tiling = host tile_expert_rows)");
    return bad ? 1 : 0;
}
