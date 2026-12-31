#pragma once
// Minimal CUDA runtime spelling aliases for compiling shared host/runtime code on AMD ROCm/HIP.
// Isolated BEFORE PRIVATE on HIP targets so mixed CUDA+ROCm hosts never resolve NVIDIA headers here.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <hip/hip_runtime_api.h>
#endif

#include <atomic>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define TQLLM_HIP_SHIM_API __attribute__((visibility("default")))
#else
#define TQLLM_HIP_SHIM_API
#endif

#ifndef CUDART_CB
#define CUDART_CB
#endif

// Types
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaGraphNode_t = hipGraphNode_t;
using cudaMemPool_t = hipMemPool_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
using cudaPointerAttributes = hipPointerAttribute_t;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaStreamCaptureMode = hipStreamCaptureMode;
using cudaMemcpyKind = hipMemcpyKind;

struct cudaGraphExecUpdateResultInfo {
    hipGraphExecUpdateResult result = hipGraphExecUpdateSuccess;
    hipGraphNode_t errorNode = nullptr;
    hipGraphNode_t errorFromNode = nullptr;
};

// Status & error codes
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorOperatingSystem hipErrorOperatingSystem
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorInvalidConfiguration hipErrorInvalidConfiguration
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaErrorUnknown hipErrorUnknown
#define cudaErrorStreamCaptureInvalidated hipErrorStreamCaptureInvalidated
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorGraphExecUpdateFailure hipErrorGraphExecUpdateFailure

// Flags, enums, and device attributes
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamPerThread hipStreamPerThread
#define cudaStreamLegacy hipStreamLegacy
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecordExternal hipEventRecordExternal
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaMemoryTypeManaged hipMemoryTypeManaged
#define cudaGraphExecUpdateSuccess hipGraphExecUpdateSuccess
#define cudaMemcpyHostToHost hipMemcpyHostToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrMemoryPoolsSupported hipDeviceAttributeMemoryPoolsSupported
#define cudaDevAttrPageableMemoryAccessUsesHostPageTables hipDeviceAttributePageableMemoryAccessUsesHostPageTables
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrReservedSharedMemoryPerBlock hipDeviceAttributeReservedSharedMemPerBlock
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaMemPoolAttrReservedMemCurrent hipMemPoolAttrReservedMemCurrent
#define cudaMemPoolAttrUsedMemCurrent hipMemPoolAttrUsedMemCurrent
#define cudaMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold

namespace tqllm_hip_shim {

inline cudaStream_t normalize_stream(cudaStream_t s) noexcept {
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
    if (!s) return hipStreamPerThread;
#endif
    return s;
}

// Temporarily switches the calling thread to Relaxed capture mode so synchronous fallback or reset calls on an
// independent stream never invalidate a sibling stream's active capture on the same thread (including Global mode).
struct ScopedRelaxedCapture {
    hipStreamCaptureMode prev = hipStreamCaptureModeRelaxed;
    bool active = false;
    ScopedRelaxedCapture() noexcept {
        hipStreamCaptureMode m = hipStreamCaptureModeRelaxed;
        if (hipThreadExchangeStreamCaptureMode(&m) == hipSuccess) {
            prev = m;
            active = (prev != hipStreamCaptureModeRelaxed);
        }
    }
    ~ScopedRelaxedCapture() {
        if (active) {
            hipStreamCaptureMode restore = prev;
            (void) hipThreadExchangeStreamCaptureMode(&restore);
        }
    }
    ScopedRelaxedCapture(const ScopedRelaxedCapture &) = delete;
    ScopedRelaxedCapture & operator=(const ScopedRelaxedCapture &) = delete;
};

// Per-thread tracker mapping active capture origins to their capture ID and forked child streams.
// ROCm 7.1.1's hipStreamQuery(child) only invalidates `child` (not its origin) and hipStreamEndCapture leaves
// invalidated streams stuck at status 2. Tracking origins and forked children per thread lets us propagate
// invalidation across all streams sharing the same capture ID (leaving independent sibling captures intact)
// and reset both origin and children cleanly when capture ends.
struct CaptureTable {
    struct Entry {
        cudaStream_t origin = nullptr;
        unsigned long long id = 0;
        bool invalidated = false;
        std::vector<cudaStream_t> children;
    };
    std::vector<Entry> entries;

    bool empty() const noexcept { return entries.empty(); }

    void erase_stream(cudaStream_t s) noexcept {
        for (size_t i = 0; i < entries.size(); ) {
            if (entries[i].origin == s) {
                entries[i] = std::move(entries.back());
                entries.pop_back();
                continue;
            }
            auto & ch = entries[i].children;
            for (size_t j = 0; j < ch.size(); ) {
                if (ch[j] == s) {
                    ch[j] = ch.back();
                    ch.pop_back();
                } else {
                    ++j;
                }
            }
            ++i;
        }
    }

    void add(cudaStream_t origin, unsigned long long id) {
        erase_stream(origin);
        entries.push_back(Entry{origin, id, false, {}});
    }

    Entry * find_by_id(unsigned long long id) noexcept {
        if (id == 0ull) return nullptr;
        for (auto & e : entries) {
            if (e.id == id) return &e;
        }
        return nullptr;
    }

    Entry * find_by_stream(cudaStream_t s) noexcept {
        for (auto & e : entries) {
            if (e.origin == s) return &e;
            for (cudaStream_t c : e.children) {
                if (c == s) return &e;
            }
        }
        return nullptr;
    }

    bool pop(cudaStream_t origin, Entry & out) noexcept {
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].origin == origin) {
                out = std::move(entries[i]);
                entries[i] = std::move(entries.back());
                entries.pop_back();
                return true;
            }
        }
        return false;
    }

    void record_child(Entry & e, cudaStream_t child) {
        if (e.origin == child) return;
        const unsigned long long keep_id = e.id;
        for (auto & other : entries) {
            if (other.id == keep_id) continue;
            auto & ch = other.children;
            for (size_t j = 0; j < ch.size(); ) {
                if (ch[j] == child) {
                    ch[j] = ch.back();
                    ch.pop_back();
                } else {
                    ++j;
                }
            }
        }
        for (cudaStream_t c : e.children) {
            if (c == child) return;
        }
        e.children.push_back(child);
    }
};

TQLLM_HIP_SHIM_API inline CaptureTable & capture_table() noexcept {
    thread_local CaptureTable tbl;
    return tbl;
}

inline bool is_stream_invalidated(cudaStream_t target, unsigned long long expected_cid) noexcept {
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    unsigned long long cid = 0ull;
    return hipStreamGetCaptureInfo_v2(target, &st, &cid, nullptr, nullptr, nullptr) == hipSuccess &&
           st == hipStreamCaptureStatusInvalidated && (cid == 0ull || cid == expected_cid);
}

inline bool is_group_invalidated(const CaptureTable::Entry & e) noexcept {
    if (e.invalidated || is_stream_invalidated(e.origin, e.id)) return true;
    for (cudaStream_t c : e.children) {
        if (is_stream_invalidated(c, e.id)) return true;
    }
    return false;
}

inline bool invalidate_if_active(cudaStream_t target, unsigned long long expected_cid) noexcept {
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    unsigned long long cid = 0ull;
    if (hipStreamGetCaptureInfo_v2(target, &st, &cid, nullptr, nullptr, nullptr) == hipSuccess &&
        st == hipStreamCaptureStatusActive && cid == expected_cid) {
        (void) hipStreamQuery(target);
        return true;
    }
    return false;
}

inline void reset_invalidated_stream(cudaStream_t s) noexcept {
    ScopedRelaxedCapture relaxed;
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &st) == hipSuccess && st == hipStreamCaptureStatusInvalidated) {
        if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) == hipSuccess) {
            cudaGraph_t empty = nullptr;
            if (hipStreamEndCapture(s, &empty) == hipSuccess && empty) (void) hipGraphDestroy(empty);
        }
    }
}

// Rejects an operation when stream `s` itself is capturing (invalidating active capture on `s`, its origin, and
// any forked siblings sharing the same capture ID, while preserving independent sibling captures and setting
// hipGetLastError()) or already invalidated, matching cudaMemcpyPeerAsync's capture contract.
inline bool reject_if_capturing(cudaStream_t s, hipError_t & out_err) {
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    unsigned long long cid = 0ull;
    const hipError_t ce = hipStreamGetCaptureInfo_v2(s, &cap, &cid, nullptr, nullptr, nullptr);
    if (ce != hipSuccess) {
        out_err = ce;
        return true;
    }
    if (cap == hipStreamCaptureStatusActive) {
        auto & tbl = capture_table();
        auto * entry = tbl.find_by_id(cid);
        if (entry && entry->origin != s) tbl.record_child(*entry, s);
        const bool already_invalidated = (entry != nullptr) && is_group_invalidated(*entry);
        out_err = hipStreamQuery(s);  // invalidates s + sets hipGetLastError() -> hipErrorStreamCaptureUnsupported
        if (entry) {
            entry->invalidated = true;
            const unsigned long long eid = entry->id;
            if (entry->origin != s) (void) invalidate_if_active(entry->origin, eid);
            for (cudaStream_t c : entry->children) {
                if (c != s) (void) invalidate_if_active(c, eid);
            }
        }
        if (already_invalidated) {
            out_err = hipMemcpyAsync(nullptr, nullptr, 0, hipMemcpyDeviceToDevice, s);
        }
        return true;
    }
    if (cap != hipStreamCaptureStatusNone) {
        // Already invalidated: if `s` is a tracked member whose origin/siblings stayed Active (e.g. after raw
        // cudaStreamQuery(child)), propagate invalidation to matching capture IDs before recording Invalidated.
        auto & tbl = capture_table();
        auto * entry = (cid != 0ull) ? tbl.find_by_id(cid) : tbl.find_by_stream(s);
        if (entry) {
            entry->invalidated = true;
            const unsigned long long eid = entry->id;
            if (entry->origin != s) (void) invalidate_if_active(entry->origin, eid);
            for (cudaStream_t c : entry->children) {
                if (c != s) (void) invalidate_if_active(c, eid);
            }
        }
        out_err = hipMemcpyAsync(nullptr, nullptr, 0, hipMemcpyDeviceToDevice, s);
        return true;
    }
    return false;
}

// Preserves stream-device affinity for synchronous allocation fallbacks when the caller switched devices.
// Skip sentinel handles (nullptr, hipStreamPerThread, hipStreamLegacy): ROCm 7.1.1 dereferences hipStreamLegacy
// in hipStreamGetDevice (SIGSEGV), and all three sentinel streams are bound to the current device.
struct ScopedStreamDevice {
    int prev_dev = -1;
    bool switched = false;
    hipError_t err = hipSuccess;
    explicit ScopedStreamDevice(cudaStream_t s) noexcept {
        if (!s || s == hipStreamPerThread || s == hipStreamLegacy) return;
        hipDevice_t stream_dev = -1;
        err = hipStreamGetDevice(s, &stream_dev);
        if (err != hipSuccess) return;
        int cur_dev = -1;
        err = hipGetDevice(&cur_dev);
        if (err != hipSuccess || cur_dev == stream_dev) return;
        err = hipSetDevice(stream_dev);
        if (err == hipSuccess) {
            prev_dev = cur_dev;
            switched = true;
        }
    }
    ~ScopedStreamDevice() {
        if (switched) (void) hipSetDevice(prev_dev);
    }
    ScopedStreamDevice(const ScopedStreamDevice &) = delete;
    ScopedStreamDevice & operator=(const ScopedStreamDevice &) = delete;
};

// Monotonic per-thread generation ID (immune to OS TID / pthread_t reuse after a worker thread exits).
TQLLM_HIP_SHIM_API inline uint64_t current_thread_epoch() noexcept {
    static std::atomic<uint64_t> next_epoch{1};
    thread_local const uint64_t epoch = next_epoch.fetch_add(1, std::memory_order_relaxed);
    return epoch;
}

// Tracks the thread epoch that instantiated each live cudaGraphExec_t.
// Heap-allocated singleton avoids static-destruction-order hazards when global graph caches tear down at exit.
struct GraphExecTable {
    std::mutex mu;
    std::vector<std::pair<cudaGraphExec_t, uint64_t>> entries;

    bool record(cudaGraphExec_t exec) noexcept {
        const uint64_t epoch = current_thread_epoch();
        std::lock_guard<std::mutex> lk(mu);
        for (auto & kv : entries) {
            if (kv.first == exec) {
                kv.second = epoch;
                return true;
            }
        }
        try {
            entries.emplace_back(exec, epoch);
            return true;
        } catch (...) {
            return false;
        }
    }

    void erase(cudaGraphExec_t exec) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].first == exec) {
                entries[i] = entries.back();
                entries.pop_back();
                return;
            }
        }
    }

    bool same_thread_or_unknown(cudaGraphExec_t exec) noexcept {
        const uint64_t epoch = current_thread_epoch();
        std::lock_guard<std::mutex> lk(mu);
        for (const auto & kv : entries) {
            if (kv.first == exec) return kv.second == epoch;
        }
        return true;
    }
};

TQLLM_HIP_SHIM_API inline GraphExecTable & graph_exec_table() noexcept {
    static auto * tbl = new GraphExecTable();
    return *tbl;
}

// ROCm 7.1.1 has two graph-stream issues when replaying graphs with parallel branches across worker threads:
//  1) hipGraphLaunch(exec, hipStreamPerThread) caches the calling thread's raw thread_local hip::Stream*
//     inside exec->parallel_streams_, causing a UAF (SIGSEGV / std::bad_variant_access) on replay after that
//     worker thread exits (e.g. HTTP worker threads in tqserve).
//  2) UpdateStreams appends to exec->streams_ without clearing, so launching the same exec on a different
//     stream leaves parallel branches bound to the first launch stream.
// Relaying non-capturing PTDS launches through one process-lifetime non-blocking stream per device keeps every
// exec on one stable, never-destroyed stream across all worker threads. Each launch uses an owned (ev_in, ev_out)
// fence pair recycled strictly after hipEventQuery(ev_out) == hipSuccess (ev_out is recorded only on the
// persistent relay stream, never on PTDS, avoiding both hipEventQuery UAF on exited PTDS streams and HIP UB
// from re-recording an in-flight event).
struct DeviceGraphRelay {
    struct Fence {
        hipEvent_t ev_in = nullptr;
        hipEvent_t ev_out = nullptr;
    };

    int dev = -1;
    hipStream_t stream = nullptr;
    std::mutex submit_mu;  // serializes WaitEvent(stream, ev_in) -> GraphLaunch -> EventRecord(ev_out, stream)
    std::mutex fence_mu;   // protects free_fences and in_flight only; never held across HIP calls
    std::vector<Fence> free_fences;
    std::vector<Fence> in_flight;

    static void destroy_fence(const Fence & f) noexcept {
        ScopedRelaxedCapture relaxed;
        if (f.ev_out) (void) hipEventDestroy(f.ev_out);
        if (f.ev_in) (void) hipEventDestroy(f.ev_in);
    }

    bool acquire_fence(Fence & out, hipError_t & out_err) noexcept {
        out_err = hipSuccess;
        size_t to_check = 0;
        {
            std::lock_guard<std::mutex> lk(fence_mu);
            if (!free_fences.empty()) {
                out = free_fences.back();
                free_fences.pop_back();
                return true;
            }
            to_check = in_flight.size();
        }
        auto restore_or_destroy = [&](const Fence & item) noexcept {
            bool failed = false;
            {
                std::lock_guard<std::mutex> lk(fence_mu);
                try {
                    in_flight.insert(in_flight.begin(), item);
                } catch (...) {
                    failed = true;
                }
            }
            if (failed) destroy_fence(item);
        };
        ScopedRelaxedCapture relaxed;
        const hipError_t prior = hipPeekAtLastError();
        std::vector<Fence> busy;
        bool found = false;
        for (size_t i = 0; i < to_check; ++i) {
            Fence f{};
            {
                std::lock_guard<std::mutex> lk(fence_mu);
                if (in_flight.empty()) break;
                f = in_flight.front();
                in_flight.erase(in_flight.begin());
            }
            const hipError_t q = hipEventQuery(f.ev_out);
            if (q == hipSuccess) {
                out = f;
                found = true;
                break;
            }
            if (q == hipErrorNotReady) {
                if (prior == hipSuccess && hipPeekAtLastError() == hipErrorNotReady) (void) hipGetLastError();
                try {
                    busy.push_back(f);
                } catch (...) {
                    release_in_flight(f);
                }
                continue;
            }
            restore_or_destroy(f);
            for (auto it = busy.rbegin(); it != busy.rend(); ++it) restore_or_destroy(*it);
            out_err = q;
            return false;
        }
        for (auto it = busy.rbegin(); it != busy.rend(); ++it) restore_or_destroy(*it);
        if (found) return true;

        Fence fresh{};
        hipError_t e = hipEventCreateWithFlags(&fresh.ev_in, hipEventDisableTiming);
        if (e == hipSuccess) e = hipEventCreateWithFlags(&fresh.ev_out, hipEventDisableTiming);
        if (e != hipSuccess) {
            destroy_fence(fresh);
            out_err = e;
            return false;
        }
        out = fresh;
        return true;
    }

    void release_free(const Fence & f) noexcept {
        bool overflow = false;
        {
            std::lock_guard<std::mutex> lk(fence_mu);
            try {
                free_fences.push_back(f);
            } catch (...) {
                overflow = true;
            }
        }
        if (overflow) destroy_fence(f);
    }

    void release_in_flight(const Fence & f) noexcept {
        bool overflow = false;
        {
            std::lock_guard<std::mutex> lk(fence_mu);
            try {
                in_flight.push_back(f);
            } catch (...) {
                overflow = true;
            }
        }
        if (overflow) destroy_fence(f);
    }
};

struct GraphRelayRegistry {
    std::mutex mu;
    std::vector<DeviceGraphRelay *> by_dev;

    DeviceGraphRelay * get(int dev, hipError_t & out_err) noexcept {
        out_err = hipSuccess;
        if (dev < 0) {
            out_err = hipErrorInvalidDevice;
            return nullptr;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            if (size_t(dev) < by_dev.size() && by_dev[size_t(dev)]) return by_dev[size_t(dev)];
        }

        DeviceGraphRelay * r = nullptr;
        try {
            r = new DeviceGraphRelay();
        } catch (...) {
            out_err = hipErrorMemoryAllocation;
            return nullptr;
        }
        r->dev = dev;
        {
            ScopedRelaxedCapture relaxed;
            const hipError_t e = hipStreamCreateWithFlags(&r->stream, hipStreamNonBlocking);
            if (e != hipSuccess) {
                delete r;
                out_err = e;
                return nullptr;
            }
        }

        DeviceGraphRelay * winner = nullptr;
        bool failed_insert = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (size_t(dev) < by_dev.size() && by_dev[size_t(dev)]) {
                winner = by_dev[size_t(dev)];
            } else {
                try {
                    if (size_t(dev) >= by_dev.size()) by_dev.resize(size_t(dev) + 1u, nullptr);
                    by_dev[size_t(dev)] = r;
                    winner = r;
                } catch (...) {
                    failed_insert = true;
                }
            }
        }
        if (winner == r) return r;
        {
            ScopedRelaxedCapture relaxed;
            (void) hipStreamDestroy(r->stream);
        }
        delete r;
        if (failed_insert) {
            out_err = hipErrorMemoryAllocation;
            return nullptr;
        }
        return winner;
    }
};

TQLLM_HIP_SHIM_API inline GraphRelayRegistry * graph_relay_registry() noexcept {
    try {
        static auto * reg = new GraphRelayRegistry();
        return reg;
    } catch (...) {
        return nullptr;
    }
}

}  // namespace tqllm_hip_shim

// Signature-adapted wrappers (CUDA 12.x -> ROCm/HIP 7.x)
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t * out, cudaGraph_t graph, unsigned long long flags = 0) {
    const hipError_t e = flags ? hipGraphInstantiateWithFlags(out, graph, flags)
                               : hipGraphInstantiate(out, graph, nullptr, nullptr, 0);
    if (e == hipSuccess && out && *out) {
        if (!tqllm_hip_shim::graph_exec_table().record(*out)) {
            (void) hipGraphExecDestroy(*out);
            *out = nullptr;
            return hipErrorMemoryAllocation;
        }
    }
    return e;
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
    if (exec) tqllm_hip_shim::graph_exec_table().erase(exec);
    return hipGraphExecDestroy(exec);
}
inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph,
                                       cudaGraphExecUpdateResultInfo * resultInfo) {
    // ROCm 7.1.1 hipGraphExecUpdate can report hipSuccess when updating an exec instantiated on a
    // different (or exited) thread, leaving stale per-thread stream state inside the exec that crashes
    // on the next hipGraphLaunch_spt (SIGSEGV / std::bad_variant_access). Reject cross-thread updates
    // so callers (e.g. DecodeGraphs::try_launch) destroy and re-instantiate once on the active thread.
    if (hGraphExec && hGraph && !tqllm_hip_shim::graph_exec_table().same_thread_or_unknown(hGraphExec)) {
        if (resultInfo) {
            resultInfo->result = hipGraphExecUpdateErrorTopologyChanged;
            resultInfo->errorNode = nullptr;
            resultInfo->errorFromNode = nullptr;
        }
        return hipErrorGraphExecUpdateFailure;
    }
    hipGraphNode_t err_node = nullptr;
    hipGraphExecUpdateResult res = hipGraphExecUpdateSuccess;
    const hipError_t e = hipGraphExecUpdate(hGraphExec, hGraph, &err_node, &res);
    if (resultInfo) {
        resultInfo->result = res;
        resultInfo->errorNode = err_node;
        resultInfo->errorFromNode = nullptr;
    }
    if (e != hipSuccess) return e;
    return (res == hipGraphExecUpdateSuccess) ? hipSuccess : hipErrorGraphExecUpdateFailure;
}
// hipEventRecordWithFlags is not remapped under HIP_API_PER_THREAD_DEFAULT_STREAM, so route null stream explicitly.
inline cudaError_t cudaEventRecordWithFlags(cudaEvent_t ev, cudaStream_t s = nullptr, unsigned int flags = 0) {
    return hipEventRecordWithFlags(ev, tqllm_hip_shim::normalize_stream(s), flags);
}
// On ROCm 7.1.1 (gfx1201), the default pool (release threshold 0) hits HSA_STATUS_ERROR_MEMORY_FAULT
// when hipMallocAsync/hipFreeAsync reuse trimmed addresses alongside hipMalloc/hipFree.
// To retest on a newer runtime, use native hipMallocAsync/hipFreeAsync in the 25-cycle interleave loop
// in tests/hip_device.hip, rebuild test-hip-device and run ctest -R '^hip-device$' on gfx1201.
// Keep the capture checks separate: ihipMallocAsync rejects active capture with hipErrorStreamCaptureUnsupported.
// Route through capture-checked, stream-device-affine hipMalloc + stream-synchronized hipFree outside capture.
// Ownership contract for cudaFreeAsync: returns cudaSuccess iff ptr was freed; if synchronization fails, returns
// that error without calling hipFree so fallback deleters (e.g. NemoChonkAsyncFree) never double-free.
inline cudaError_t cudaMallocAsync(void ** ptr, size_t bytes, cudaStream_t s) {
    s = tqllm_hip_shim::normalize_stream(s);
    hipError_t cap_err = hipSuccess;
    if (tqllm_hip_shim::reject_if_capturing(s, cap_err)) {
        if (ptr) *ptr = nullptr;
        return cap_err;
    }
    tqllm_hip_shim::ScopedRelaxedCapture relaxed;
    tqllm_hip_shim::ScopedStreamDevice dev_guard(s);
    if (dev_guard.err != hipSuccess) {
        if (ptr) *ptr = nullptr;
        return dev_guard.err;
    }
    return hipMalloc(ptr, bytes);
}
inline cudaError_t cudaFreeAsync(void * ptr, cudaStream_t s) {
    if (!ptr) return hipSuccess;
    s = tqllm_hip_shim::normalize_stream(s);
    hipError_t cap_err = hipSuccess;
    if (tqllm_hip_shim::reject_if_capturing(s, cap_err)) return cap_err;
    tqllm_hip_shim::ScopedRelaxedCapture relaxed;
    const hipError_t se = hipStreamSynchronize(s);
    if (se != hipSuccess) return se;
    return hipFree(ptr);
}
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, hipStreamCaptureMode mode = hipStreamCaptureModeGlobal) {
    s = tqllm_hip_shim::normalize_stream(s);
    const cudaError_t e = hipStreamBeginCapture(s, mode);
    if (e == hipSuccess) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        unsigned long long cid = 0ull;
        if (hipStreamGetCaptureInfo_v2(s, &cap, &cid, nullptr, nullptr, nullptr) == hipSuccess && cid != 0ull) {
            tqllm_hip_shim::capture_table().add(s, cid);
        }
    }
    return e;
}
inline cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus * status,
                                            unsigned long long * id = nullptr, cudaGraph_t * graph = nullptr,
                                            const cudaGraphNode_t ** deps = nullptr, size_t * ndeps = nullptr) {
    return hipStreamGetCaptureInfo_v2(stream, status, id, graph, deps, ndeps);
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t ev, unsigned int flags = 0) {
    s = tqllm_hip_shim::normalize_stream(s);
    const cudaError_t e = hipStreamWaitEvent(s, ev, flags);
    if (e == hipSuccess && !tqllm_hip_shim::capture_table().empty()) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        unsigned long long cid = 0ull;
        if (hipStreamGetCaptureInfo_v2(s, &cap, &cid, nullptr, nullptr, nullptr) == hipSuccess &&
            cap != hipStreamCaptureStatusNone && cid != 0ull) {
            auto & tbl = tqllm_hip_shim::capture_table();
            if (auto * entry = tbl.find_by_id(cid)) {
                tbl.record_child(*entry, s);
            }
        }
    }
    return e;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    auto & tbl = tqllm_hip_shim::capture_table();
    const cudaStream_t ns = tqllm_hip_shim::normalize_stream(s);
    unsigned long long inv_cid = 0ull;
    if (!tbl.empty()) {
        if (auto * entry = tbl.find_by_stream(ns);
            entry && entry->origin != ns && tqllm_hip_shim::is_group_invalidated(*entry)) {
            inv_cid = entry->id;
        }
    }
    const cudaError_t e = hipStreamDestroy(s);
    if (e == hipSuccess && !tbl.empty()) {
        if (inv_cid != 0ull) {
            if (auto * entry = tbl.find_by_id(inv_cid)) entry->invalidated = true;
        }
        tbl.erase_stream(ns);
    }
    return e;
}
// ROCm 7.1.1 hipStreamEndCapture has two bugs on failure:
//  1) It writes an uninitialized Graph* into *out on non-invalidated errors; always clear *out on failure so
//     callers like abort_stream_capture() never pass garbage to hipGraphDestroy.
//  2) On hipErrorStreamCaptureInvalidated it leaves stream `s` (and any forked child streams) stuck in
//     hipStreamCaptureStatusInvalidated so subsequent eager launches fail with 901; reset them via an empty
//     capture cycle while preserving `e` and the thread-local sticky error.
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t * out) {
    s = tqllm_hip_shim::normalize_stream(s);
    tqllm_hip_shim::CaptureTable::Entry tracked{};
    const bool had_entry = tqllm_hip_shim::capture_table().pop(s, tracked);
    if (had_entry && tqllm_hip_shim::is_group_invalidated(tracked)) {
        (void) tqllm_hip_shim::invalidate_if_active(s, tracked.id);
    }
    cudaGraph_t g = nullptr;
    const cudaError_t e = hipStreamEndCapture(s, out ? &g : nullptr);
    if (out) *out = (e == hipSuccess) ? g : nullptr;
    if (e == hipErrorStreamCaptureInvalidated) {
        bool touched_err = false;
        if (had_entry) {
            for (cudaStream_t child : tracked.children) {
                if (tqllm_hip_shim::invalidate_if_active(child, tracked.id)) touched_err = true;
            }
        }
        if (touched_err) {
            // Restore thread-local last error to hipErrorStreamCaptureInvalidated before resetting `s`.
            (void) hipMemcpyAsync(nullptr, nullptr, 0, hipMemcpyDeviceToDevice, s);
        }
        tqllm_hip_shim::reset_invalidated_stream(s);
        if (had_entry) {
            for (cudaStream_t child : tracked.children) {
                tqllm_hip_shim::reset_invalidated_stream(child);
            }
        }
    }
    return e;
}
// hipMemcpyPeerAsync is neither PTDS-remapped nor graph-captured in ROCm 7.1.1: route null stream explicitly, use
// capture-aware D2D hipMemcpyAsync on valid same-device copies, and invalidate capture + set last error on cross-device
// peer copies inside active capture.
inline cudaError_t cudaMemcpyPeerAsync(void * dst, int dst_dev, const void * src, int src_dev, size_t bytes,
                                       cudaStream_t s = nullptr) {
    s = tqllm_hip_shim::normalize_stream(s);
    if (dst_dev != src_dev) {
        hipError_t cap_err = hipSuccess;
        if (tqllm_hip_shim::reject_if_capturing(s, cap_err)) return cap_err;
        return hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, s);
    }
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    if (const cudaError_t qe = hipStreamIsCapturing(s, &st); qe != hipSuccess) return qe;
    int count = 0;
    if (const cudaError_t ce = hipGetDeviceCount(&count); ce != hipSuccess) return ce;
    if (dst_dev < 0 || dst_dev >= count) return hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, s);
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, s);
}

inline cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t s) {
    const cudaStream_t ns = tqllm_hip_shim::normalize_stream(s);
    if (!exec || ns != hipStreamPerThread) return hipGraphLaunch(exec, ns);

    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (const hipError_t e = hipStreamIsCapturing(ns, &cs); e != hipSuccess) return e;
    if (cs != hipStreamCaptureStatusNone) return hipGraphLaunch(exec, ns);

    int dev = -1;
    if (const hipError_t e = hipGetDevice(&dev); e != hipSuccess) return e;
    if (dev < 0) return hipErrorInvalidDevice;

    auto * reg = tqllm_hip_shim::graph_relay_registry();
    if (!reg) return hipErrorMemoryAllocation;
    hipError_t err = hipSuccess;
    auto * r = reg->get(dev, err);
    if (!r) return err;

    tqllm_hip_shim::DeviceGraphRelay::Fence f{};
    if (!r->acquire_fence(f, err)) return err;

    if (const hipError_t e = hipEventRecord(f.ev_in, ns); e != hipSuccess) {
        r->release_free(f);
        return e;
    }

    hipError_t wait_in_err = hipSuccess;
    hipError_t launch_err = hipSuccess;
    hipError_t rec_out_err = hipSuccess;
    {
        std::lock_guard<std::mutex> lk(r->submit_mu);
        wait_in_err = hipStreamWaitEvent(r->stream, f.ev_in, 0);
        if (wait_in_err == hipSuccess) {
            launch_err = hipGraphLaunch(exec, r->stream);
            if (launch_err == hipSuccess) rec_out_err = hipEventRecord(f.ev_out, r->stream);
        }
    }

    if (wait_in_err != hipSuccess) {
        // f.ev_in was recorded on ns without a relay wait; HIP permits destroying pending events.
        tqllm_hip_shim::DeviceGraphRelay::destroy_fence(f);
        return wait_in_err;
    }

    if (launch_err != hipSuccess) {
        // Drain the private relay stream before returning launch_err (avoid hipDeviceSynchronize here:
        // ROCm 7.1.1's CHECK_SUPPORTED_DURING_CAPTURE invalidates unrelated captures even in Relaxed mode;
        // callers with aux streams such as FullStepGraphRunner throw on launch failure and drain their own
        // aux streams, while single-stream DecodeGraphs has no aux streams).
        tqllm_hip_shim::ScopedRelaxedCapture relaxed;
        const hipError_t se = hipStreamSynchronize(r->stream);
        if (se == hipSuccess) {
            r->release_free(f);
            return launch_err;
        }
        tqllm_hip_shim::DeviceGraphRelay::destroy_fence(f);
        return se;
    }

    if (rec_out_err == hipSuccess) {
        const hipError_t wait_out_err = hipStreamWaitEvent(ns, f.ev_out, 0);
        r->release_in_flight(f);
        if (wait_out_err == hipSuccess) return hipSuccess;
    }

    // Outbound event record or wait failed after hipGraphLaunch already enqueued exec on r->stream:
    // drain r->stream synchronously so exec completes before returning (avoiding async races or duplicate
    // eager fallback execution). If sync succeeds, report success because exec completed in stream order.
    tqllm_hip_shim::ScopedRelaxedCapture relaxed;
    const hipError_t se = hipStreamSynchronize(r->stream);
    if (rec_out_err != hipSuccess) {
        if (se == hipSuccess) r->release_free(f);
        else tqllm_hip_shim::DeviceGraphRelay::destroy_fence(f);
    }
    if (se != hipSuccess) return se;
    (void) hipGetLastError();
    return hipSuccess;
}

// 1:1 runtime API aliases (hipMalloc / hipHostMalloc provide C++ T** overloads and default flags = 0)
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaHostAlloc hipHostMalloc
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
inline cudaError_t cudaMemcpyFromSymbol(void * dst, const void * symbol, size_t count, size_t offset = 0,
                                        cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
    return hipMemcpyFromSymbol(dst, symbol, count, offset, kind);
}
template <class T>
inline cudaError_t cudaMemcpyFromSymbol(void * dst, const T & symbol, size_t count, size_t offset = 0,
                                        cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
    return hipMemcpyFromSymbol(dst, static_cast<const void *>(&symbol), count, offset, kind);
}
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaFuncGetAttributes hipFuncGetAttributes
inline cudaError_t cudaFuncSetAttribute(const void * func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(func, attr, value);
}
template <class T>
inline cudaError_t cudaFuncSetAttribute(T * func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void *>(func), attr, value);
}
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceGetDefaultMemPool hipDeviceGetDefaultMemPool
#define cudaMemPoolGetAttribute hipMemPoolGetAttribute
#define cudaMemPoolSetAttribute hipMemPoolSetAttribute
#define cudaMemPoolTrimTo hipMemPoolTrimTo
#define cudaThreadExchangeStreamCaptureMode hipThreadExchangeStreamCaptureMode
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetErrorString hipGetErrorString
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventQuery hipEventQuery
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphGetNodes hipGraphGetNodes

inline uint64_t tqllm_dev_timer_ticks_for_seconds(unsigned seconds, cudaStream_t stream) {
    const uint64_t fallback = uint64_t(seconds) * 100000000ull;  // 100 MHz wall-clock default
    int dev = -1;
    const cudaStream_t ns = tqllm_hip_shim::normalize_stream(stream);
    if (ns && ns != hipStreamPerThread && ns != hipStreamLegacy) {
        hipDevice_t sdev = -1;
        const hipError_t de = hipStreamGetDevice(ns, &sdev);
        if (de != hipSuccess) {
            (void) hipGetLastError();
            return fallback;
        }
        dev = static_cast<int>(sdev);
    } else {
        const hipError_t de = hipGetDevice(&dev);
        if (de != hipSuccess) {
            (void) hipGetLastError();
            return fallback;
        }
    }
    int khz = 0;
    const hipError_t ae = hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev);
    if (ae == hipSuccess && khz > 0) return uint64_t(khz) * 1000ull * uint64_t(seconds);
    if (ae != hipSuccess) (void) hipGetLastError();
    return fallback;
}

#if defined(__HIPCC__)
#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__GFX11__) && !defined(__GFX12__)
#error "tqLLM HIP device code requires wave32 RDNA3/RDNA4 (gfx11xx / gfx12xx)"
#endif
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#endif
#if !defined(__AMDGCN_WAVEFRONT_SIZE__) || __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "tqLLM HIP device code requires wave32 compilation"
#endif
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
// Wave32 32-bit mask warp-sync primitives for shared CUDA kernels compiled as HIP on RDNA3/RDNA4.
// ROCm 7.x's __shfl*_sync / __ballot_sync / __any_sync / __match_any_sync invoke __hip_check_mask(mask),
// which emits an un-eliminated while(__any(!done)) loop before every shuffle even in Release (-DNDEBUG).
// On wave32 RDNA3/RDNA4 wavefronts, calling __shfl* / __ballot / __match_any directly (plus native DPP /
// ds_swizzle / permlanex16 / readlane fast paths for compile-time constants) eliminates all mask-check loops.
namespace tqllm_hip_shim {

struct I32Pair {
    int lo;
    int hi;
};

__device__ __forceinline__ int wave32_shfl_i32(int bits, int src_lane, int width) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (__builtin_constant_p(src_lane) && __builtin_constant_p(width) && width == 32) {
        return __builtin_amdgcn_readlane(bits, src_lane & 31);
    }
#endif
    return __shfl(bits, src_lane, width);
}

__device__ __forceinline__ int wave32_shfl_xor_i32(int bits, int lane_mask, int width) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (__builtin_constant_p(lane_mask) && __builtin_constant_p(width) &&
        width >= 2 && width <= 32 && (width & (width - 1)) == 0 && lane_mask > 0 && lane_mask < width) {
        if (lane_mask == 1 || lane_mask == 2) {
#if defined(__GFX12__)
            // LLVM 21 GCNDPPCombine can fold a wave-uniform SGPR into V_*3_e64_dpp src0 (requiring VGPR_32) on gfx12.
            asm("" : "+v"(bits));
#endif
            if (lane_mask == 1) return __builtin_amdgcn_mov_dpp(bits, 0xB1, 0xf, 0xf, true);
            return __builtin_amdgcn_mov_dpp(bits, 0x4E, 0xf, 0xf, true);
        }
        if (lane_mask == 4) return __builtin_amdgcn_ds_swizzle(bits, 0x101F);
        if (lane_mask == 8) return __builtin_amdgcn_ds_swizzle(bits, 0x201F);
        if (lane_mask == 16) {
            return __builtin_amdgcn_permlanex16(
                bits, bits, static_cast<int>(0x76543210u), static_cast<int>(0xfedcba98u), false, true);
        }
    }
#endif
    return __shfl_xor(bits, lane_mask, width);
}

template <class T>
struct ShflBits {
    static constexpr bool kSupported =
        std::is_trivially_copyable_v<T> && (sizeof(T) == 2 || sizeof(T) == 4);
    __device__ __forceinline__ static int to_i32(T val) {
        static_assert(kSupported, "ShflBits requires a 2- or 4-byte trivially-copyable type");
        using Bits = std::conditional_t<sizeof(T) == 4, int, uint16_t>;
        return static_cast<int>(__builtin_bit_cast(Bits, val));
    }
    __device__ __forceinline__ static T from_i32(int bits) {
        static_assert(kSupported, "ShflBits requires a 2- or 4-byte trivially-copyable type");
        using Bits = std::conditional_t<sizeof(T) == 4, int, uint16_t>;
        return __builtin_bit_cast(T, static_cast<Bits>(bits));
    }
};

}  // namespace tqllm_hip_shim

template <class T>
__device__ __forceinline__ T __shfl_sync(unsigned int mask, T val, int src_lane, int width = 32) {
    (void) mask;
    if constexpr (tqllm_hip_shim::ShflBits<T>::kSupported) {
        return tqllm_hip_shim::ShflBits<T>::from_i32(
            tqllm_hip_shim::wave32_shfl_i32(tqllm_hip_shim::ShflBits<T>::to_i32(val), src_lane, width));
    } else if constexpr (std::is_trivially_copyable_v<T> && sizeof(T) == 8) {
        const auto p = __builtin_bit_cast(tqllm_hip_shim::I32Pair, val);
        return __builtin_bit_cast(
            T, tqllm_hip_shim::I32Pair{tqllm_hip_shim::wave32_shfl_i32(p.lo, src_lane, width),
                                       tqllm_hip_shim::wave32_shfl_i32(p.hi, src_lane, width)});
    } else {
        return __shfl(val, src_lane, width);
    }
}
template <class T>
__device__ __forceinline__ T __shfl_sync(int mask, T val, int src_lane, int width = 32) {
    return ::__shfl_sync(static_cast<unsigned int>(mask), val, src_lane, width);
}
template <class T>
__device__ __forceinline__ T __shfl_up_sync(unsigned int mask, T val, unsigned int delta, int width = 32) {
    (void) mask;
    if constexpr (tqllm_hip_shim::ShflBits<T>::kSupported) {
        return tqllm_hip_shim::ShflBits<T>::from_i32(
            __shfl_up(tqllm_hip_shim::ShflBits<T>::to_i32(val), delta, width));
    } else {
        return __shfl_up(val, delta, width);
    }
}
template <class T>
__device__ __forceinline__ T __shfl_up_sync(int mask, T val, unsigned int delta, int width = 32) {
    return ::__shfl_up_sync(static_cast<unsigned int>(mask), val, delta, width);
}
template <class T>
__device__ __forceinline__ T __shfl_down_sync(unsigned int mask, T val, unsigned int delta, int width = 32) {
    (void) mask;
    if constexpr (tqllm_hip_shim::ShflBits<T>::kSupported) {
        return tqllm_hip_shim::ShflBits<T>::from_i32(
            __shfl_down(tqllm_hip_shim::ShflBits<T>::to_i32(val), delta, width));
    } else {
        return __shfl_down(val, delta, width);
    }
}
template <class T>
__device__ __forceinline__ T __shfl_down_sync(int mask, T val, unsigned int delta, int width = 32) {
    return ::__shfl_down_sync(static_cast<unsigned int>(mask), val, delta, width);
}
template <class T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned int mask, T val, int lane_mask, int width = 32) {
    (void) mask;
    if constexpr (tqllm_hip_shim::ShflBits<T>::kSupported) {
        return tqllm_hip_shim::ShflBits<T>::from_i32(
            tqllm_hip_shim::wave32_shfl_xor_i32(tqllm_hip_shim::ShflBits<T>::to_i32(val), lane_mask, width));
    } else if constexpr (std::is_trivially_copyable_v<T> && sizeof(T) == 8) {
        const auto p = __builtin_bit_cast(tqllm_hip_shim::I32Pair, val);
        return __builtin_bit_cast(
            T, tqllm_hip_shim::I32Pair{tqllm_hip_shim::wave32_shfl_xor_i32(p.lo, lane_mask, width),
                                       tqllm_hip_shim::wave32_shfl_xor_i32(p.hi, lane_mask, width)});
    } else {
        return __shfl_xor(val, lane_mask, width);
    }
}
template <class T>
__device__ __forceinline__ T __shfl_xor_sync(int mask, T val, int lane_mask, int width = 32) {
    return ::__shfl_xor_sync(static_cast<unsigned int>(mask), val, lane_mask, width);
}
__device__ __forceinline__ unsigned int __ballot_sync(unsigned int mask, int pred) {
    return static_cast<unsigned int>(__ballot(pred)) & mask;
}
__device__ __forceinline__ unsigned int __ballot_sync(int mask, int pred) {
    return ::__ballot_sync(static_cast<unsigned int>(mask), pred);
}
__device__ __forceinline__ int __any_sync(unsigned int mask, int pred) {
    return ::__ballot_sync(mask, pred) != 0u;
}
__device__ __forceinline__ int __any_sync(int mask, int pred) {
    return ::__any_sync(static_cast<unsigned int>(mask), pred);
}
template <class T>
__device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, T val) {
    return static_cast<unsigned int>(__match_any(val)) & mask;
}
template <class T>
__device__ __forceinline__ unsigned int __match_any_sync(int mask, T val) {
    return ::__match_any_sync(static_cast<unsigned int>(mask), val);
}
__device__ __forceinline__ void __trap() { __builtin_trap(); }

// System-scoped write-through store / cache-bypass load shims matching CUDA __stwt / __ldcv for shared .cu kernels.
namespace tqllm_hip_shim {
using u64_alias_t = uint64_t __attribute__((__may_alias__));
static_assert(alignof(uint2) >= alignof(uint64_t) && alignof(uint4) >= alignof(uint64_t),
              "uint2/uint4 must be at least 8-byte aligned for 64-bit system-scoped loads/stores");
}  // namespace tqllm_hip_shim

__device__ __forceinline__ void __stwt(uint16_t * p, uint16_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void __stwt(uint32_t * p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void __stwt(uint4 * p, uint4 v) {
    auto * q = reinterpret_cast<tqllm_hip_shim::u64_alias_t *>(p);
    __hip_atomic_store(q + 0, uint64_t(v.x) | (uint64_t(v.y) << 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 1, uint64_t(v.z) | (uint64_t(v.w) << 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint16_t __ldcv(const uint16_t * p) {
    return __hip_atomic_load(const_cast<uint16_t *>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t __ldcv(const uint32_t * p) {
    return __hip_atomic_load(const_cast<uint32_t *>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint2 __ldcv(const uint2 * p) {
    const uint64_t v = __hip_atomic_load(reinterpret_cast<tqllm_hip_shim::u64_alias_t *>(const_cast<uint2 *>(p)),
                                         __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint2(uint32_t(v), uint32_t(v >> 32));
}
__device__ __forceinline__ uint4 __ldcv(const uint4 * p) {
    auto * q = reinterpret_cast<tqllm_hip_shim::u64_alias_t *>(const_cast<uint4 *>(p));
    const uint64_t lo = __hip_atomic_load(q + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}
// Device-scope L2-coherent load/store shims matching CUDA __ldcg / __stcg for float*.
__device__ __forceinline__ float __ldcg(const float * p) {
    return __hip_atomic_load(const_cast<float *>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void __stcg(float * p, float v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// Wall-clock timer, short spin sleep, and system-scoped release/acquire helpers for shared .cu kernels.
__device__ __forceinline__ uint64_t tqllm_dev_global_timer_ticks() {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint64_t>(wall_clock64());
#else
    return 0ull;
#endif
}
__device__ __forceinline__ void tqllm_dev_spin_sleep() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(2);
#endif
}
__device__ __forceinline__ void tqllm_dev_store_sys_release_u32(uint32_t * p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t tqllm_dev_load_sys_acquire_u32(const volatile uint32_t * p) {
    return __hip_atomic_load(const_cast<uint32_t *>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
#endif
