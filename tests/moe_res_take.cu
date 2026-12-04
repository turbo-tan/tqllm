// moe_res_take (src/experts/moe_kernels.cuh): grouped prompt chunks with adaptive residency move each assignment of a
// pool-resident host expert to the pool (its slot), leave the others in the host set, and pass hot assignments (-1) through.
#include "../src/experts/moe_kernels.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); } while (0)

int main() {
    const int n_cold = 40, count = 1000;
    std::mt19937 rng(3);
    std::vector<int> table(n_cold), cold(count);
    for (auto & t : table) t = rng() % 3 ? int(rng() % 500) : -1;
    for (auto & c : cold) c = rng() % 4 ? int(rng() % n_cold) : -1;
    int *dc, *dt, *dp;
    CK(cudaMalloc(&dc, count * 4)); CK(cudaMalloc(&dt, n_cold * 4)); CK(cudaMalloc(&dp, count * 4));
    CK(cudaMemcpy(dc, cold.data(), count * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dt, table.data(), n_cold * 4, cudaMemcpyHostToDevice));
    tqllm_cuda::moe_res_take(dc, dt, dp, count, nullptr);
    std::vector<int> c2(count), p2(count);
    CK(cudaMemcpy(c2.data(), dc, count * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(p2.data(), dp, count * 4, cudaMemcpyDeviceToHost));
    int fails = 0, moved = 0;
    for (int a = 0; a < count; ++a) {
        const int s = cold[size_t(a)] >= 0 ? table[size_t(cold[size_t(a)])] : -1;
        const int want_c = s >= 0 ? -1 : cold[size_t(a)];
        if (p2[size_t(a)] != s || c2[size_t(a)] != want_c) { if (fails++ < 5) std::fprintf(stderr, "FAIL assignment %d\n", a); }
        moved += s >= 0;
    }
    std::printf("moe_res_take: %d of %d assignments to the pool\n", moved, count);
    if (fails) return 1;
    std::puts("moe_res_take: ok");
    return 0;
}
