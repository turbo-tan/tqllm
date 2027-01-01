#pragma once
#include "device_free.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace tqllm {
namespace detail {
struct NvmlApi {
    void * lib = nullptr;
    int (*get_handle)(const char *, void **) = nullptr;
    int (*get_procs_v3)(void *, unsigned int *, void *) = nullptr;
    int (*get_procs_v2)(void *, unsigned int *, void *) = nullptr;
    int (*get_memory)(void *, void *) = nullptr;
    bool ok = false;
    NvmlApi() {
        lib = os::load_library("libnvidia-ml.so.1");
        if (!lib) lib = os::load_library("nvml.dll");
        if (!lib) return;
        auto init = reinterpret_cast<int (*)()>(os::library_symbol(lib, "nvmlInit_v2"));
        if (!init) init = reinterpret_cast<int (*)()>(os::library_symbol(lib, "nvmlInit"));
        get_handle = reinterpret_cast<int (*)(const char *, void **)>(
            os::library_symbol(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        get_procs_v3 = reinterpret_cast<int (*)(void *, unsigned int *, void *)>(
            os::library_symbol(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
        get_procs_v2 = reinterpret_cast<int (*)(void *, unsigned int *, void *)>(
            os::library_symbol(lib, "nvmlDeviceGetComputeRunningProcesses_v2"));
        if (!get_procs_v2) {
            get_procs_v2 = reinterpret_cast<int (*)(void *, unsigned int *, void *)>(
                os::library_symbol(lib, "nvmlDeviceGetComputeRunningProcesses"));
        }
        get_memory = reinterpret_cast<int (*)(void *, void *)>(os::library_symbol(lib, "nvmlDeviceGetMemoryInfo"));
        ok = init && get_handle && init() == 0;
    }
};
inline const NvmlApi & nvml_api() { static const NvmlApi api; return api; }
inline void * nvml_handle(int dev) {  // null when unavailable; asks no CUDA context
    char pci[64] = {};
    if (cudaDeviceGetPCIBusId(pci, sizeof(pci), dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    void * handle = nullptr;
    const auto & nvml = nvml_api();
    return nvml.ok && nvml.get_handle(pci, &handle) == 0 ? handle : nullptr;
}
}  // namespace detail

// Per-process GPU VRAM reported by NVML for this process on the active CUDA device (matching
// `nvidia-smi --query-compute-apps=pid,used_gpu_memory`), or 0 when NVML / per-process accounting is unavailable.
inline size_t device_process_used_bytes() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    const auto & nvml = detail::nvml_api();
    void * handle = detail::nvml_handle(dev);
    if (!handle) return 0;
    const unsigned int self_pid = static_cast<unsigned int>(os::process_id());
    constexpr unsigned long long kNotAvail = ~0ULL;
    if (nvml.get_procs_v3) {
        struct ProcV3 {
            unsigned int pid;
            unsigned long long used_bytes;
            unsigned int gi;
            unsigned int ci;
        };
        unsigned int count = 64;
        std::vector<ProcV3> list(count);
        int rc = nvml.get_procs_v3(handle, &count, list.data());
        if (rc == 7 && count > list.size()) {  // NVML_ERROR_INSUFFICIENT_SIZE == 7
            list.resize(count + 8);
            count = static_cast<unsigned int>(list.size());
            rc = nvml.get_procs_v3(handle, &count, list.data());
        }
        if (rc == 0) {
            for (unsigned int i = 0; i < count && i < list.size(); ++i) {
                if (list[i].pid == self_pid && list[i].used_bytes != kNotAvail) {
                    return static_cast<size_t>(list[i].used_bytes);
                }
            }
            return 0;
        }
    }
    if (nvml.get_procs_v2) {
        struct ProcV2 {
            unsigned int pid;
            unsigned long long used_bytes;
        };
        unsigned int count = 64;
        std::vector<ProcV2> list(count);
        int rc = nvml.get_procs_v2(handle, &count, list.data());
        if (rc == 7 && count > list.size()) {
            list.resize(count + 8);
            count = static_cast<unsigned int>(list.size());
            rc = nvml.get_procs_v2(handle, &count, list.data());
        }
        if (rc == 0) {
            for (unsigned int i = 0; i < count && i < list.size(); ++i) {
                if (list[i].pid == self_pid && list[i].used_bytes != kNotAvail) {
                    return static_cast<size_t>(list[i].used_bytes);
                }
            }
        }
    }
    return 0;
}

namespace detail {
// Format "<name>|<uuid>[|pci=<bdf>[x<width>]]" from GPU properties; skips link-width lookup when exact BDF is unknown.
template <class WidthFn>
inline std::string format_gpu_identity(const char * name, const char (&uuid)[16],
                                       const char * pci_bus_id, int pci_domain, int pci_bus, int pci_device,
                                       bool integrated, WidthFn && link_width_fn) {
    std::string id = std::string(name ? name : "") + '|';
    char hex[3];
    for (char b : uuid) { std::snprintf(hex, sizeof hex, "%02x", unsigned(uint8_t(b))); id += hex; }
    std::string pci;
    bool exact_bdf = false;
    if (pci_bus_id && pci_bus_id[0]) {
        pci = pci_bus_id;
        for (char & c : pci) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        exact_bdf = true;
    } else if (pci_domain || pci_bus || pci_device) {
        char bdf[32];
        // Device properties lack the PCI function; omit ".func" and skip sysfs rather than guessing .0.
        std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x",
                      unsigned(pci_domain), unsigned(pci_bus) & 0xFFu, unsigned(pci_device) & 0xFFu);
        pci = bdf;
    }
    if (!pci.empty()) {
        id += "|pci=" + pci;
        if (exact_bdf && !integrated) {
            const int width = link_width_fn(pci);
            if (width > 0 && width <= 32) id += 'x' + std::to_string(width);
        }
    }
    return id;
}
}  // namespace detail

// Name, UUID, and PCIe topology of the current GPU, "" when unknown: which card and link a stored measurement belongs to.
inline std::string gpu_identity() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { (void)cudaGetLastError(); return {}; }
    char bus_id[64] = {};
    const bool has_bus = (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), dev) == cudaSuccess && bus_id[0]);
    if (!has_bus) (void)cudaGetLastError();
    auto read_link_width = [](const std::string & pci) -> int {
#if defined(__linux__)
        std::ifstream wf("/sys/bus/pci/devices/" + pci + "/current_link_width");
        int width = 0;
        if (wf >> width) return width;
#else
        (void)pci;
#endif
        return 0;
    };
    return detail::format_gpu_identity(prop.name, prop.uuid.bytes, has_bus ? bus_id : nullptr,
                                       prop.pciDomainID, prop.pciBusID, prop.pciDeviceID,
                                       prop.integrated != 0, read_link_width);
}

namespace detail {
struct DeviceMemory { size_t free = 0, total = 0; };
inline DeviceMemory device_memory() {  // cudaMemGetInfo corrected for unified memory (device_free.hpp); zeros on error
    DeviceMemory m;
    if (cudaMemGetInfo(&m.free, &m.total) != cudaSuccess) { cudaGetLastError(); m.free = m.total = 0; }
    int dev = 0, integrated = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
    std::string text;
    if (integrated) { std::ifstream mi("/proc/meminfo"); text.assign(std::istreambuf_iterator<char>(mi), std::istreambuf_iterator<char>()); }
    m.free = usable_free_bytes(m.free, m.total, integrated != 0, text);
    return m;
}
// Where NVML does not list this process (a container has its own process ids, WSL lists none), its memory is what the card
// lost since the ceiling was set: before this process's first allocation, so nothing is missed. The card's own count is read
// on every card without starting CUDA there; a unified-memory GPU has none, and its free memory stands in.
struct VramStart {
    struct Card { size_t used = 0, free = 0; bool counted = false, read = false; };
    std::mutex mu;
    std::array<Card, 64> cards{};
    static bool count(int dev, size_t & used) {
        struct { unsigned long long total, free, used; } m{};
        void * handle = nvml_handle(dev);
        if (!handle || !nvml_api().get_memory || nvml_api().get_memory(handle, &m) != 0) return false;
        used = size_t(m.used);
        return true;
    }
    void read(int dev) {  // under mu
        Card & c = cards[size_t(dev) % cards.size()];
        if (c.read) return;
        c.counted = count(dev, c.used);
        if (!c.counted) c.free = device_memory().free;
        c.read = true;
    }
    static VramStart & get() { static VramStart s; return s; }
    static void before_first_allocation() {
        int n = 0, now = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || cudaGetDevice(&now) != cudaSuccess) { (void)cudaGetLastError(); return; }
        auto & s = get();
        std::lock_guard<std::mutex> lk(s.mu);
        size_t used = 0;
        for (int d = 0; d < std::min(n, int(s.cards.size())); ++d) if (d == now || count(d, used)) s.read(d);
    }
    size_t taken() {  // on the current device
        constexpr size_t kContext = size_t(416) << 20;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) (void)cudaGetLastError();
        std::lock_guard<std::mutex> lk(mu);
        read(dev);
        const Card & c = cards[size_t(dev) % cards.size()];
        if (size_t used = 0; c.counted && count(dev, used)) return used > c.used ? used - c.used : 0;
        const size_t free = device_memory().free;
        return (c.free > free ? c.free - free : 0) + kContext;  // asking for the free memory made the CUDA context
    }
};
}  // namespace detail

// This process's device memory on the current card.
inline size_t process_vram_bytes() {
    const size_t listed = device_process_used_bytes();
    return listed ? listed : detail::VramStart::get().taken();
}
// What this process may still take under --vram-budget, whatever the card has free (no ceiling: no limit).
inline size_t vram_room_bytes() {
    const size_t ceiling = vram_ceiling();
    return room_under(ceiling, ceiling ? process_vram_bytes() : 0);
}
// Throws when the ceiling has no room for `bytes`, else returns the room.
inline size_t require_vram_room(size_t bytes, const char * what) {
    const size_t room = vram_room_bytes();
    if (bytes > room)  // "out of memory": the context fit tries a smaller one
        throw std::runtime_error(std::string("out of memory: ") + what + " (--vram-budget " + std::to_string(vram_ceiling() >> 20) + " MiB)");
    return room;
}
// Device memory a plan can count on: free on the card and under --vram-budget; the total likewise. 0 on error.
inline size_t device_free_bytes(size_t * total_out = nullptr) {
    const auto m = detail::device_memory();
    if (total_out) *total_out = size_under_ceiling(m.total);
    return std::min(m.free, vram_room_bytes());
}

// The same without the correction for unified memory: what cudaMemGetInfo says, under --vram-budget.
inline size_t driver_free_bytes(size_t * total_out = nullptr) {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { cudaGetLastError(); fr = tot = 0; }
    if (total_out) *total_out = size_under_ceiling(tot);
    return std::min(fr, vram_room_bytes());
}

// Gives the async allocator's cached blocks back to the device, so that device_free_bytes() counts them. Copies and kernels
// must be done with them first (cudaDeviceSynchronize). dev < 0: the current device.
inline cudaError_t trim_device_pool(int dev = -1) {
    if (dev < 0)
        if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) return e;
    cudaMemPool_t pool = nullptr;
    if (const cudaError_t e = cudaDeviceGetDefaultMemPool(&pool, dev); e != cudaSuccess) return e;
    return cudaMemPoolTrimTo(pool, 0);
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
