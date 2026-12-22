#pragma once
#include "device_free.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace tqllm {
// Per-process GPU VRAM reported by NVML for this process on the active CUDA device (matching
// `nvidia-smi --query-compute-apps=pid,used_gpu_memory`), or 0 when NVML / per-process accounting is unavailable.
inline size_t device_process_used_bytes() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    char pci[64] = {};
    if (cudaDeviceGetPCIBusId(pci, sizeof(pci), dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    struct NvmlApi {
        void * lib = nullptr;
        int (*get_handle)(const char *, void **) = nullptr;
        int (*get_procs_v3)(void *, unsigned int *, void *) = nullptr;
        int (*get_procs_v2)(void *, unsigned int *, void *) = nullptr;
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
            ok = init && get_handle && (get_procs_v3 || get_procs_v2) && init() == 0;
        }
    };
    static NvmlApi nvml;
    if (!nvml.ok) return 0;
    void * handle = nullptr;
    if (nvml.get_handle(pci, &handle) != 0 || !handle) return 0;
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

// Name and id of the current GPU, "" when unknown: which card a stored measurement belongs to.
inline std::string gpu_identity() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { (void)cudaGetLastError(); return {}; }
    std::string id = std::string(prop.name) + '|';
    char hex[3];
    for (char b : prop.uuid.bytes) { std::snprintf(hex, sizeof hex, "%02x", unsigned(uint8_t(b))); id += hex; }
    return id;
}

namespace detail {
struct DeviceMemory { size_t free = 0, total = 0, first = 0; };  // first: free at this process's first question
inline DeviceMemory device_memory() {  // cudaMemGetInfo corrected for unified memory (device_free.hpp); zeros on error
    DeviceMemory m;
    if (cudaMemGetInfo(&m.free, &m.total) != cudaSuccess) { cudaGetLastError(); m.free = m.total = 0; }
    int dev = 0, integrated = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
    std::string text;
    if (integrated) { std::ifstream mi("/proc/meminfo"); text.assign(std::istreambuf_iterator<char>(mi), std::istreambuf_iterator<char>()); }
    m.free = usable_free_bytes(m.free, m.total, integrated != 0, text);
    static std::array<std::atomic<size_t>, 64> first{};
    size_t none = 0;
    if (first[size_t(dev) % first.size()].compare_exchange_strong(none, m.free)) none = m.free;
    m.first = none;
    return m;
}
// This process's device memory. NVML knows it, except in a container (it lists the host's process ids): then what went
// since its first question, plus a CUDA context.
inline size_t process_vram_bytes(const DeviceMemory & m) {
    if (const size_t b = device_process_used_bytes()) return b;
    return (m.first > m.free ? m.first - m.free : 0) + (size_t(416) << 20);
}
}  // namespace detail

inline size_t process_vram_bytes() { return detail::process_vram_bytes(detail::device_memory()); }
// What this process may still take under --vram-budget, whatever the card has free (no ceiling: no limit).
inline size_t vram_room_bytes() {
    const size_t ceiling = vram_ceiling();
    return ceiling ? room_under(ceiling, process_vram_bytes()) : room_under(0, 0);
}
inline void require_vram_room(size_t bytes, const char * what) {
    if (bytes > vram_room_bytes())  // "out of memory": the context fit tries a smaller one
        throw std::runtime_error(std::string("out of memory: ") + what + " (--vram-budget " + std::to_string(vram_ceiling() >> 20) + " MiB)");
}
// Device memory a plan can count on: free on the card and under --vram-budget; the total likewise. 0 on error.
inline size_t device_free_bytes(size_t * total_out = nullptr) {
    const auto m = detail::device_memory();
    const size_t ceiling = vram_ceiling();
    if (total_out) *total_out = ceiling ? std::min(m.total, ceiling) : m.total;
    return ceiling ? std::min(m.free, room_under(ceiling, detail::process_vram_bytes(m))) : m.free;
}

// The same without the correction for unified memory: what cudaMemGetInfo says, under --vram-budget.
inline size_t driver_free_bytes(size_t * total_out = nullptr) {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { cudaGetLastError(); fr = tot = 0; }
    const size_t ceiling = vram_ceiling();
    if (total_out) *total_out = ceiling ? std::min(tot, ceiling) : tot;
    return ceiling ? std::min(fr, vram_room_bytes()) : fr;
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
