#pragma once
// Memory rules of NemoChonk where the GPU and the CPU share one memory (GB10). Pure and CUDA-free.
#include <algorithm>
#include <cstddef>
#include <limits>

namespace tqllm {

// A large model leaves the system at least 8 GiB and keeps 8 GiB for the work buffers of long prompts: without that the
// default plan takes all memory and the machine stops answering.
inline constexpr size_t kNemoChonkUnifiedSystemFloor = size_t(8) << 30;
inline constexpr size_t kNemoChonkUnifiedReserve = kNemoChonkUnifiedSystemFloor + (size_t(8) << 30);

// These rules are for a model whose experts matter for the memory (over 1 GiB).
inline constexpr bool nemochonk_unified_plan(bool unified, size_t experts_bytes) noexcept {
    return unified && experts_bytes > (size_t(1) << 30);
}

// Memory kept outside the expert banks.
inline constexpr size_t nemochonk_effective_keep_free(size_t keep_free, bool unified, size_t experts_bytes) noexcept {
    return nemochonk_unified_plan(unified, experts_bytes) ? std::max(keep_free, kNemoChonkUnifiedReserve) : keep_free;
}

// The RAM tier may take half of the one pool and never cuts the banks below `min_bank` or the tier's own device buffers
// (`side_bytes`). The tier adds no memory there; it brings the direct disk reads and the CPU lane that a model larger than
// memory needs. `asked`: TQLLM_HOST_TIER in bytes, 0 for auto.
inline constexpr size_t nemochonk_unified_tier_cap(size_t pool_bytes, size_t min_bank, size_t asked = 0,
                                                   size_t side_bytes = 0) noexcept {
    const size_t rest = pool_bytes > min_bank && pool_bytes - min_bank > side_bytes ? pool_bytes - min_bank - side_bytes : 0;
    const size_t half = std::min(pool_bytes / 2u, rest);
    return asked ? std::min(asked, half) : half;
}

// What the planned overhead becomes when the tier shrinks after it was charged (it holds the tier's bytes there).
inline constexpr size_t nemochonk_unified_overhead(size_t overhead, size_t charged_tier, size_t tier_now) noexcept {
    const size_t gone = charged_tier > tier_now ? charged_tier - tier_now : 0;
    return overhead > gone ? overhead - gone : 0;
}

// Free memory that attaching a chunk must leave: the banks' reserve (or a larger explicit TQLLM_HOST_TIER_RESERVE)
// plus what banks and K/V still take later (`pending_bytes`). One chunk of slack: the plan counts the device's free
// bytes, this check the system's available ones.
inline constexpr size_t nemochonk_unified_attach_reserve(size_t attach_reserve, size_t keep_free, size_t pending_bytes,
                                                         size_t chunk_bytes, bool explicit_reserve = false) noexcept {
    const size_t max = std::numeric_limits<size_t>::max();
    const size_t base = explicit_reserve ? std::max(keep_free, attach_reserve) : keep_free;
    const size_t want = pending_bytes > max - base ? max : base + pending_bytes;
    return std::max(attach_reserve, want > chunk_bytes ? want - chunk_bytes : size_t(0));
}

// A buffer that is only an improvement: it may be taken when `need` leaves `floor` free. floor 0: no shared memory, always.
inline constexpr bool nemochonk_shared_room(size_t avail, size_t need, size_t floor) noexcept {
    return floor == 0 || (avail >= floor && avail - floor >= need);
}

}  // namespace tqllm
