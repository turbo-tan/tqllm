// Inkling-2 dedup grouping (expert_mma_groups) reads only ids[0 .. A): ids sit at the very end of a VMM mapping with nothing
// mapped after it, so a read past A faults (illegal address) instead of passing silently. Also checks the groups themselves.
#include "inkling2_kernels.cuh"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

namespace ik = tqllm_cuda::inkling2;

static bool ok_drv(CUresult r, const char * what) {
    if (r == CUDA_SUCCESS) return true;
    const char * s = nullptr; cuGetErrorString(r, &s); std::fprintf(stderr, "%s: %s\n", what, s ? s : "?"); return false;
}

int main() {
    int dev = 0;
    if (cudaSetDevice(0) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) { std::puts("no CUDA device: skip"); return 77; }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    if (!ok_drv(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity")) return 77;
    // reserve two granules, map only the first: the second stays unmapped right behind ids
    CUdeviceptr base = 0; CUmemGenericAllocationHandle h{};
    if (!ok_drv(cuMemAddressReserve(&base, 2 * gran, 0, 0, 0), "reserve") || !ok_drv(cuMemCreate(&h, gran, &prop, 0), "create") ||
        !ok_drv(cuMemMap(base, gran, 0, h, 0), "map")) return 77;
    CUmemAccessDesc acc{}; acc.location = prop.location; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!ok_drv(cuMemSetAccess(base, gran, &acc, 1), "access")) return 77;

    // 3 tokens x top-4: expert 7 on every token, expert 2 twice
    const std::vector<int> ids = {7, 1, 2, 3, 4, 7, 2, 5, 6, 8, 7, 9};
    const int A = int(ids.size());
    int * d_ids = reinterpret_cast<int *>(base + gran) - A;
    if (cudaMemcpy(d_ids, ids.data(), A * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
    const int words = 1 + A * (1 + ik::kSmallN);
    int * d_groups = nullptr;
    if (cudaMalloc(&d_groups, words * sizeof(int)) != cudaSuccess) return 1;
    cudaMemset(d_groups, 0, words * sizeof(int));
    ik::expert_mma_groups(d_ids, A, d_groups, 0);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { std::fprintf(stderr, "FAIL: dedup grouping read past ids[A): %s\n", cudaGetErrorString(e)); return 1; }

    std::vector<int> g(words);
    cudaMemcpy(g.data(), d_groups, words * sizeof(int), cudaMemcpyDeviceToHost);
    // leaders in assignment order: 7{0,5,10} 1{1} 2{2,6} 3{3} 4{4} 5{7} 6{8} 8{9} 9{11}
    const std::vector<std::vector<int>> want = {{0, 5, 10}, {1}, {2, 6}, {3}, {4}, {7}, {8}, {9}, {11}};
    int bad = g[0] != int(want.size());
    for (size_t k = 0; !bad && k < want.size(); ++k) {
        const int * gr = g.data() + 1 + k * (1 + ik::kSmallN);
        bad |= gr[0] != int(want[k].size());
        for (size_t m = 0; !bad && m < want[k].size(); ++m) bad |= gr[1 + m] != want[k][m];
    }
    if (bad) { std::fprintf(stderr, "FAIL: wrong groups (count %d)\n", g[0]); return 1; }
    cudaFree(d_groups);
    cuMemUnmap(base, gran); cuMemRelease(h); cuMemAddressFree(base, 2 * gran);
    std::puts("dedup_groups_bounds: ok");
    return 0;
}
