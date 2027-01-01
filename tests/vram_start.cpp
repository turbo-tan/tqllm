// --vram-budget where NVML does not list this process (containers, WSL): what was allocated between setting the budget and
// the first question counts too. Fred's review of #402: the first question used to be the starting point.
#include "device_free_cuda.hpp"
#include "engine/registry.hpp"

#include <cctype>
#include <cstdio>
#include <string>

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
    {
        const std::string id1 = gpu_identity();
        const std::string id2 = gpu_identity();
        int dev = 0;
        char bus_id[64] = {};
        const bool has_pci = (cudaGetDevice(&dev) == cudaSuccess &&
                              cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), dev) == cudaSuccess && bus_id[0]);
        if (!has_pci) (void) cudaGetLastError();
        std::string pci(bus_id);
        for (char & c : pci) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        const std::string marker = "|pci=" + pci;
        const size_t pos = id1.find(marker);
        bool width_ok = true;
        if (has_pci && pos != std::string::npos) {
            const std::string tail = id1.substr(pos + marker.size());
            if (!tail.empty()) {
                int w = 0;
                width_ok = (tail[0] == 'x' && std::sscanf(tail.c_str() + 1, "%d", &w) == 1 && w > 0 && w <= 32);
            }
        }
        check(!id1.empty() && id1 == id2 && (!has_pci || (pos != std::string::npos && width_ok)),
              "gpu_identity includes exact PCI bus ID and valid optional link width", 0);
        // Directly verify exact-BDF formatting (non-zero function + width) and fallback (no fabricated .0, no sysfs probe).
        const char uuid[16] = {};
        int probes = 0;
        const std::string exact = detail::format_gpu_identity("TestGPU", uuid, "0000:0B:00.2", 0, 11, 0, false,
                                                              [&](const std::string & p) { ++probes; return p == "0000:0b:00.2" ? 8 : 0; });
        check(probes == 1 && exact.find("|pci=0000:0b:00.2x8") != std::string::npos,
              "format_gpu_identity lowercases exact BDF and appends valid link width", 0);
        const std::string fb = detail::format_gpu_identity("TestGPU", uuid, nullptr, 0, 4, 0, false,
                                                           [&](const std::string &) { ++probes; return 16; });
        check(probes == 1 && fb.size() >= 15 && fb.compare(fb.size() - 15, 15, "|pci=0000:04:00") == 0,
              "format_gpu_identity fallback omits function and skips link-width probe", 0);
    }
    cudaFree(p);
    std::printf("vram_start: %s (counted %zu MiB, NVML %zu MiB)\n", failures ? "FAILED" : "ok", taken / MiB, listed / MiB);
    return failures ? 1 : 0;
}
