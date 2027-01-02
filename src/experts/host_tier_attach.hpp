#pragma once
// Shared CUDA HostExpertTier elastic chunk attachment loop (DeepSeek-V4.1, NemoChonk).
#include "device_free_cuda.hpp"
#include "host_expert_tier.hpp"
#include "host_pinned_chunk_cuda.hpp"

#include <algorithm>
#include <cstddef>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

namespace tqllm {

// Return freed glibc load-staging arenas to the OS before measuring MemAvailable or faulting THP chunks.
inline void host_tier_trim_heap() noexcept {
#if defined(__linux__) && defined(__GLIBC__)
    (void) malloc_trim(0);
#endif
}

struct HostTierAttachOutcome {
    int added = 0;
    bool ram_stopped = false;
    bool vram_stopped = false;
    bool alloc_failed = false;
    size_t stop_free_vram_b = 0;
};

// Allocates and attaches up to `max_add` detached HostExpertTier chunks (in indices 0..cap_chunks-1)
// while respecting host RAM (`ram_floor`) and free VRAM (`vram_floor`) floors. On throw from
// `tier.attach()`, frees the newly allocated chunk before propagating.
inline HostTierAttachOutcome host_tier_attach_chunks_loop(
    HostExpertTier & tier, HostPinnedChunkTable & chunks, int cap_chunks, int max_add,
    size_t ram_floor, size_t vram_floor, size_t reserve_b, bool allow_thp) {
    HostTierAttachOutcome out{};
    if (max_add <= 0 || cap_chunks <= 0) return out;
    const int limit = std::min(cap_chunks, tier.chunks());
    const size_t chunk_b = tier.chunk_bytes();
    const size_t total_b = host_ram_bytes();
    for (int k = 0; k < limit && out.added < max_add; ++k) {
        if (tier.attached(k)) continue;
        const size_t avail_b = host_available_ram_bytes();
        if (avail_b < chunk_b || avail_b - chunk_b < ram_floor) {
            out.ram_stopped = true;
            break;
        }
        if (vram_floor > 0) {
            const size_t cur_vram = device_free_bytes();
            if (cur_vram <= vram_floor) {
                out.vram_stopped = true;
                out.stop_free_vram_b = cur_vram;
                break;
            }
        }
        char * m = chunks.alloc(k, chunk_b, reserve_b, allow_thp, avail_b, total_b);
        if (!m) {
            out.alloc_failed = true;
            break;
        }
        try {
            tier.attach(k, m);
        } catch (...) {
            chunks.free(k, m);
            throw;
        }
        ++out.added;
    }
    return out;
}

// Detaches every currently attached chunk from `tier` and frees its backing pinned host buffer.
inline void host_tier_detach_all(HostExpertTier & tier, HostPinnedChunkTable & chunks) {
    for (int k = tier.chunks() - 1; k >= 0; --k) {
        if (tier.attached(k)) chunks.free(k, tier.detach(k));
    }
}

// Noexcept teardown helper for engine destructors after device synchronization.
inline void host_tier_release_all_noexcept(HostExpertTier & tier, HostPinnedChunkTable & chunks) noexcept {
    for (int k = tier.chunks() - 1; k >= 0; --k) {
        if (char * m = tier.release_chunk_noexcept(k)) chunks.free(k, m);
    }
}

}  // namespace tqllm
