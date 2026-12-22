// --vram-budget where NVML does not list this process (containers, WSL): what was allocated between setting the budget and
// the first question counts too. Fred's review of #402: the first question used to be the starting point.
#include "device_free_cuda.hpp"
#include "engine/registry.hpp"

#include <cstdio>

using namespace tqllm;

int main() {
    constexpr size_t MiB = size_t(1) << 20, block = 1024 * MiB, slack = 1536 * MiB;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) { std::puts("vram_start: no GPU"); return 77; }
    int failures = 0;
    auto check = [&](bool ok, const char * what, size_t got) {
        if (!ok) { std::fprintf(stderr, "FAIL %s: %zu MiB\n", what, got / MiB); ++failures; }
    };
    (void) engines();  // sets what a budget reads first
    const VramBudget budget(8192 * MiB);
    void * p = nullptr;
    if (cudaMalloc(&p, block) != cudaSuccess) { std::puts("vram_start: 1 GiB is not free"); return 77; }
    const size_t taken = detail::VramStart::get().taken(), listed = device_process_used_bytes(), room = vram_room_bytes();
    // other programs on a unified-memory machine move its free memory, so only a wide band can be asked for
    check(taken >= block * 3 / 4 && taken <= block + slack, "counted without NVML's process list", taken);
    check(!listed || listed >= block, "NVML's own figure", listed);
    check(room <= 8192 * MiB - block * 3 / 4, "room left under the budget", room);
    bool refused = false;
    try { (void) require_vram_room(8192 * MiB, "a test buffer"); } catch (const std::runtime_error &) { refused = true; }
    check(refused, "a buffer past the budget is refused", 0);
    cudaFree(p);
    std::printf("vram_start: %s (counted %zu MiB, NVML %zu MiB)\n", failures ? "FAILED" : "ok", taken / MiB, listed / MiB);
    return failures ? 1 : 0;
}
