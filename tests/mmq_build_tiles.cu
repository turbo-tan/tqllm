// mmq_build_tiles_device (the device tile list of mmq_expert_gemm without host counts: the Qwen4 engine's prompt read
// on fully resident banks) must list, in slot order, one tile (slot, j) per jb assignments of every slot, fill the rest
// of the bound with (-1, 0), and write nothing past the bound. The output and a guard after it are poisoned before
// every launch, so a hole or a misplaced tile cannot hide behind the previous launch's list. Run plain, and under
// compute-sanitizer racecheck (-DTQLLM_TEST_RACECHECK=ON): a race between the warps that place the tiles fails
// there even when the list comes out right.
#include "quant_kernels.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }

int main(int argc, char **argv) {
    int devices = 0;
    const cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && devices == 0)) {
        std::puts("mmq_build_tiles: no CUDA device");
        return 77;
    }
    if (status != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(status));
        return 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--check-device") return 0;
    constexpr int kGuard = 4096, kPoison = 0x5a5a5a5a, kLaunches = 8;
    std::mt19937 rng(7);
    int cases = 0, bad = 0;
    for (int slots : {1, 5, 31, 255, 256, 257, 384, 512, 1000})
    for (int jb : {8, 16, 64, 128}) for (int shape = 0; shape < 4; ++shape) {
        std::vector<int> counts(static_cast<size_t>(slots));
        for (int z = 0; z < slots; ++z) {
            if (shape == 0) {
                const int count = int(rng() % 41);
                counts[size_t(z)] = rng() % 3 != 0 ? count : 0;  // spread, a third empty
            } else if (shape == 1) {
                counts[size_t(z)] = z == slots / 2 ? 3 * jb + 1 : 0;  // one slot holds everything
            } else if (shape == 2) {
                counts[size_t(z)] = jb + 1;  // the production bound is exactly the number of tiles
            }
        }
        int total_assigns = 0, tiles = 0;
        for (int c : counts) total_assigns += c, tiles += (c + jb - 1) / jb;
        // Give the empty case a buffer too, so it must fill the entire list with sentinels.
        const int bound = total_assigns ? tqllm_cuda::mmq_device_tiles_bound(total_assigns, slots, jb) : slots;
        if (tiles > bound) throw std::runtime_error("mmq_device_tiles_bound below the tile count");
        const size_t n = size_t(bound) + kGuard;
        int * dc = nullptr; int2 * dt = nullptr;
        check(cudaMalloc(&dc, counts.size() * sizeof(int)));
        check(cudaMalloc(&dt, n * sizeof(int2)));
        check(cudaMemcpy(dc, counts.data(), counts.size() * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<int2> got(n);
        for (int launch = 0; launch < kLaunches; ++launch) {
            check(cudaMemset(dt, 0x5a, n * sizeof(int2)));
            tqllm_cuda::mmq_build_tiles_device(dc, slots, jb, dt, bound, nullptr);
            check(cudaGetLastError());
            check(cudaMemcpy(got.data(), dt, n * sizeof(int2), cudaMemcpyDeviceToHost));
            int wrong = 0;
            size_t at = 0;
            for (int z = 0; z < slots; ++z)
                for (int j = 0; j < (counts[size_t(z)] + jb - 1) / jb; ++j, ++at)
                    wrong += got[at].x != z || got[at].y != j;
            for (; at < size_t(bound); ++at) wrong += got[at].x != -1 || got[at].y != 0;
            for (; at < n; ++at) wrong += got[at].x != kPoison || got[at].y != kPoison;
            if (wrong) {
                if (!bad) std::fprintf(stderr, "FAIL: slots %d jb %d shape %d launch %d: %d wrong entries\n", slots, jb, shape, launch, wrong);
                ++bad;
            }
        }
        check(cudaFree(dc)); check(cudaFree(dt));
        ++cases;
    }
    std::printf("mmq_build_tiles: %d cases x %d launches, %d failed launches\n", cases, kLaunches, bad);
    return bad ? 1 : 0;
}
