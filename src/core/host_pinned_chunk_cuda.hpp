#pragma once
// CUDA-pinned host chunk allocation backed by Linux anonymous mmap + 2 MiB THP
// (cudaHostRegisterPortable + synchronous munmap on free, with cudaMallocHost fallback).
#include "host_pinned_chunk.hpp"

#include <cuda_runtime.h>
#include <vector>

namespace tqllm {

inline char * host_alloc_pinned_chunk(size_t bytes, size_t reserve_b, bool allow_thp, size_t & out_mapped_b,
                                      size_t avail_hint = 0, size_t total_hint = 0) noexcept {
    out_mapped_b = 0u;
    if (bytes == 0) return nullptr;
#if defined(__linux__)
    bool want_thp = false;
    const bool thp_avail = host_linux_thp_available();
    const HostThpDefrag defrag_mode = thp_avail ? host_linux_thp_defrag() : HostThpDefrag::Async;
#ifdef MADV_HUGEPAGE
    if (allow_thp && thp_avail && uint64_t(bytes) >= kHostThpPageBytes) {
        try {
            const uint64_t hpage_pmd_b = host_linux_hpage_pmd_bytes();
            const uint64_t total_b = total_hint ? uint64_t(total_hint) : uint64_t(host_ram_bytes());
            const uint64_t avail_b = avail_hint ? uint64_t(avail_hint) : uint64_t(host_available_ram_bytes());
            const bool sync_defrag = (defrag_mode != HostThpDefrag::Async);
            if (host_should_use_thp_chunk(bytes, reserve_b, avail_b, total_b,
                                          sync_defrag, std::nullopt, hpage_pmd_b)) {
                want_thp = true;
            } else if (sync_defrag &&
                       host_should_use_thp_chunk(bytes, reserve_b, avail_b, total_b,
                                                 /*sync_defrag=*/false, std::nullopt, hpage_pmd_b)) {
                const auto free_thp = host_linux_free_thp_bytes(hpage_pmd_b);
                want_thp = host_should_use_thp_chunk(bytes, reserve_b, avail_b, total_b,
                                                     /*sync_defrag=*/true, free_thp, hpage_pmd_b);
            }
        } catch (...) {
            want_thp = false;
        }
    }
#else
    (void) reserve_b;
    (void) allow_thp;
    (void) avail_hint;
    (void) total_hint;
#endif
    // Back Linux pinned chunks with anonymous mmap + cudaHostRegister (2 MiB THP when eligible,
    // plain base pages otherwise) so free returns physical RAM synchronously via munmap() instead
    // of retaining freed chunks inside glibc's heap under large mallopt thresholds.
    size_t mapped_b = 0;
    if (void * p = host_mmap_chunk(bytes, want_thp, mapped_b); p && mapped_b > 0) {
        if (want_thp) {
#ifdef MADV_HUGEPAGE
            (void) madvise(p, mapped_b, MADV_HUGEPAGE);
#endif
            // Fault 1 byte per 2 MiB stride so Linux backs the VMA with 2 MiB THP before CUDA pins it.
            auto * cp = static_cast<volatile char *>(p);
            for (size_t off = 0; off < mapped_b; off += size_t(kHostThpPageBytes)) cp[off] = 0;
        } else if (thp_avail && defrag_mode == HostThpDefrag::Always) {
#ifdef MADV_NOHUGEPAGE
            // Under defrag=[always], un-advised VMAs still trigger direct synchronous compaction on fault;
            // under [madvise]/[defer+madvise], leaving the VMA un-advised lets it take free 2 MiB pages without compacting.
            (void) madvise(p, mapped_b, MADV_NOHUGEPAGE);
#endif
        }
        const cudaError_t reg_err = cudaHostRegister(p, mapped_b, cudaHostRegisterPortable);
        if (reg_err == cudaSuccess) {
            out_mapped_b = mapped_b;
            return static_cast<char *>(p);
        }
        (void) cudaGetLastError();
        host_munmap_chunk(p, mapped_b);
        if (reg_err != cudaErrorMemoryAllocation && reg_err != cudaErrorNotSupported &&
            reg_err != cudaErrorOperatingSystem && reg_err != cudaErrorInvalidValue) {
            return nullptr;  // preserve sticky/fatal CUDA context faults without a doomed cudaMallocHost retry
        }
    }
#else
    (void) reserve_b;
    (void) allow_thp;
    (void) avail_hint;
    (void) total_hint;
#endif
    char * m = nullptr;
    if (cudaMallocHost(reinterpret_cast<void **>(&m), bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return m;
}

inline void host_free_pinned_chunk(char * ptr, size_t mapped_b) noexcept {
    if (!ptr) return;
#if defined(__linux__)
    if (mapped_b > 0) {
        if (cudaHostUnregister(ptr) != cudaSuccess) (void) cudaGetLastError();
        host_munmap_chunk(ptr, mapped_b);
        return;
    }
#else
    (void) mapped_b;
#endif
    if (cudaFreeHost(ptr) != cudaSuccess) (void) cudaGetLastError();
}

// Per-chunk mmap-size table paired with host_alloc_pinned_chunk / host_free_pinned_chunk.
struct HostPinnedChunkTable {
    std::vector<size_t> mapped_bytes;

    void assign(size_t count) { mapped_bytes.assign(count, 0u); }

    char * alloc(int chunk_idx, size_t bytes, size_t reserve_b, bool allow_thp,
                 size_t avail_hint = 0, size_t total_hint = 0) noexcept {
        if (chunk_idx < 0 || bytes == 0) return nullptr;
        if (size_t(chunk_idx) >= mapped_bytes.size()) {
            try { mapped_bytes.resize(size_t(chunk_idx) + 1u, 0u); } catch (...) { return nullptr; }
        }
        mapped_bytes[size_t(chunk_idx)] = 0u;
        size_t mapped_b = 0;
        char * ptr = host_alloc_pinned_chunk(bytes, reserve_b, allow_thp, mapped_b, avail_hint, total_hint);
        if (ptr && mapped_b > 0) mapped_bytes[size_t(chunk_idx)] = mapped_b;
        return ptr;
    }

    bool adopt(int chunk_idx, size_t mapped_b) noexcept {
        if (chunk_idx < 0) return false;
        if (size_t(chunk_idx) >= mapped_bytes.size()) {
            try { mapped_bytes.resize(size_t(chunk_idx) + 1u, 0u); } catch (...) { return false; }
        }
        mapped_bytes[size_t(chunk_idx)] = mapped_b;
        return true;
    }

    void free(int chunk_idx, char * ptr) noexcept {
        if (!ptr) return;
        const size_t mapped_b =
            (chunk_idx >= 0 && size_t(chunk_idx) < mapped_bytes.size()) ? mapped_bytes[size_t(chunk_idx)] : 0u;
        if (mapped_b > 0) mapped_bytes[size_t(chunk_idx)] = 0u;
        host_free_pinned_chunk(ptr, mapped_b);
    }
};

}  // namespace tqllm
