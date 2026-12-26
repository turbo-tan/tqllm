#pragma once
// Linux 2 MiB transparent-hugepage (THP) buddyinfo policy and anonymous mmap chunk helpers.
// Pure host/OS header (no CUDA).
#include "device_free.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tqllm {

inline constexpr uint64_t kHostThpPageBytes = uint64_t(2) << 20;
inline constexpr uint64_t kHostThpMinRamBytes = uint64_t(32) << 30;
inline constexpr uint64_t kHostThpAvailMarginBytes = uint64_t(4) << 30;
inline constexpr uint64_t kHostThpBuddyMarginBytes = uint64_t(2) << 30;
inline constexpr size_t kHostPinnedPtBytes4kPerGib = size_t(4) << 20;
inline constexpr size_t kHostPinnedPtBytes2mPerGib = size_t(2) << 20;

// Linux /sys/kernel/mm/transparent_hugepage/defrag active mode:
// - Async: [defer] or [never] (no synchronous direct compaction on fault)
// - Madvise: [madvise] or [defer+madvise] (synchronous compaction only on MADV_HUGEPAGE VMAs)
// - Always: [always] or unreadable/unrecognized text (fail closed: direct compaction even on un-advised VMAs)
enum class HostThpDefrag : uint8_t {
    Async = 0,
    Madvise = 1,
    Always = 2,
};

// Parse Linux /sys/kernel/mm/transparent_hugepage/enabled text (fail-closed: requires [always] or [madvise]).
inline constexpr bool host_parse_thp_enabled(std::string_view text) noexcept {
    const size_t l = text.find('[');
    if (l == std::string_view::npos) return false;
    const size_t r = text.find(']', l + 1u);
    if (r == std::string_view::npos) return false;
    const std::string_view active = text.substr(l + 1u, r - (l + 1u));
    return active == "always" || active == "madvise";
}

inline constexpr HostThpDefrag host_parse_thp_defrag(std::string_view text) noexcept {
    const size_t l = text.find('[');
    if (l == std::string_view::npos) return HostThpDefrag::Always;
    const size_t r = text.find(']', l + 1u);
    if (r == std::string_view::npos) return HostThpDefrag::Always;
    const std::string_view active = text.substr(l + 1u, r - (l + 1u));
    if (active == "defer" || active == "never") return HostThpDefrag::Async;
    if (active == "madvise" || active == "defer+madvise") return HostThpDefrag::Madvise;
    return HostThpDefrag::Always;
}

inline constexpr bool host_parse_thp_sync_defrag(std::string_view text) noexcept {
    return host_parse_thp_defrag(text) != HostThpDefrag::Async;
}

// Parse Linux /proc/buddyinfo text and sum free bytes in order >= min_order contiguous blocks (>= thp_bytes)
// across pinnable zones (DMA32, Normal, HighMem; excludes DMA, Movable, and Device).
// Returns std::nullopt when parameters are invalid or no valid pinnable zone line with counts through min_order exists.
inline std::optional<uint64_t> host_parse_buddyinfo_thp_bytes(
    std::string_view text, uint64_t page_bytes = 4096u,
    uint64_t thp_bytes = kHostThpPageBytes) noexcept {
    if (page_bytes == 0u || (page_bytes & (page_bytes - 1u)) != 0u ||
        thp_bytes < page_bytes || (thp_bytes & (thp_bytes - 1u)) != 0u) {
        return std::nullopt;
    }
    uint32_t min_order = 0u;
    while (min_order < 32u && (page_bytes << min_order) < thp_bytes) ++min_order;
    if (min_order >= 32u || (page_bytes << min_order) != thp_bytes) return std::nullopt;

    auto is_ws = [](char c) noexcept { return c == ' ' || c == '\t'; };
    uint64_t total = 0u;
    bool any = false;
    size_t pos = 0u;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) nl = text.size();
        std::string_view line = text.substr(pos, nl - pos);
        pos = (nl < text.size()) ? (nl + 1u) : text.size();
        while (!line.empty() && (line.back() == '\r' || is_ws(line.back()))) line.remove_suffix(1u);

        size_t i = 0u;
        while (i < line.size() && is_ws(line[i])) ++i;
        if (line.size() - i < 4u || line.substr(i, 4u) != "Node") continue;
        i += 4u;
        if (i >= line.size() || !is_ws(line[i])) continue;
        while (i < line.size() && is_ws(line[i])) ++i;
        const size_t n0 = i;
        while (i < line.size() && line[i] >= '0' && line[i] <= '9') ++i;
        if (i == n0 || i >= line.size() || line[i] != ',') continue;
        ++i;
        while (i < line.size() && is_ws(line[i])) ++i;
        if (line.size() - i < 4u || line.substr(i, 4u) != "zone") continue;
        i += 4u;
        if (i >= line.size() || !is_ws(line[i])) continue;
        while (i < line.size() && is_ws(line[i])) ++i;
        const size_t z0 = i;
        while (i < line.size() && !is_ws(line[i])) ++i;
        const std::string_view zone = line.substr(z0, i - z0);
        if (zone != "DMA32" && zone != "Normal" && zone != "HighMem") continue;

        uint32_t order = 0u;
        uint64_t line_bytes = 0u;
        bool bad = false;
        while (i < line.size()) {
            while (i < line.size() && is_ws(line[i])) ++i;
            if (i >= line.size()) break;
            const size_t t0 = i;
            while (i < line.size() && !is_ws(line[i])) ++i;
            uint64_t cnt = 0u;
            const auto res = std::from_chars(line.data() + t0, line.data() + i, cnt);
            if (res.ptr != line.data() + i) { bad = true; break; }
            if (res.ec == std::errc::result_out_of_range) {
                cnt = std::numeric_limits<uint64_t>::max();
            } else if (res.ec != std::errc{}) {
                bad = true;
                break;
            }
            if (order >= min_order && cnt > 0u) {
                uint64_t add = std::numeric_limits<uint64_t>::max();
                if (order < 64u && page_bytes <= (std::numeric_limits<uint64_t>::max() >> order)) {
                    const uint64_t blk_b = page_bytes << order;
                    if (cnt <= std::numeric_limits<uint64_t>::max() / blk_b) add = cnt * blk_b;
                }
                line_bytes = (line_bytes <= std::numeric_limits<uint64_t>::max() - add)
                                 ? (line_bytes + add)
                                 : std::numeric_limits<uint64_t>::max();
            }
            ++order;
        }
        if (bad || order <= min_order) continue;
        any = true;
        total = (total <= std::numeric_limits<uint64_t>::max() - line_bytes)
                    ? (total + line_bytes)
                    : std::numeric_limits<uint64_t>::max();
    }
    if (!any) return std::nullopt;
    return total;
}

// Decide whether a Linux pinned chunk allocation should request 2 MiB THP (MADV_HUGEPAGE).
// Requires the kernel PMD THP size (`thp_bytes`) to match the 2 MiB mapping/fault stride.
// Under synchronous THP compaction (defrag=[madvise]/[always]/[defer+madvise]), allows THP whenever
// `avail >= host_ram / 2` (covering freshly copied models where RAM is mostly clean reclaimable page cache
// and /proc/buddyinfo shows few free order-9 blocks) OR /proc/buddyinfo shows >= chunk_bytes + 2 GiB of
// already-free pinnable 2 MiB buddy blocks.
inline constexpr bool host_should_use_thp_chunk(uint64_t chunk_bytes, uint64_t reserve_bytes,
                                                uint64_t host_avail_bytes, uint64_t host_total_bytes,
                                                bool sync_defrag,
                                                std::optional<uint64_t> free_thp_bytes = std::nullopt,
                                                uint64_t thp_bytes = kHostThpPageBytes) noexcept {
    if (thp_bytes != kHostThpPageBytes || chunk_bytes < kHostThpPageBytes ||
        host_total_bytes <= kHostThpMinRamBytes) {
        return false;
    }
    if (host_avail_bytes < kHostThpAvailMarginBytes ||
        host_avail_bytes - kHostThpAvailMarginBytes < reserve_bytes ||
        host_avail_bytes - kHostThpAvailMarginBytes - reserve_bytes < chunk_bytes) {
        return false;
    }
    if (!sync_defrag) return true;
    if (host_avail_bytes >= host_total_bytes / 2u) return true;
    return free_thp_bytes && *free_thp_bytes >= kHostThpBuddyMarginBytes &&
           *free_thp_bytes - kHostThpBuddyMarginBytes >= chunk_bytes;
}

// Expected GPU page-table VRAM overhead per GiB of pinned host RAM:
// 2 MiB THP + cudaHostRegister uses ~1.94 MiB/GiB vs ~3.88 MiB/GiB for 4 KiB pages.
// Stays conservative (4 MiB/GiB) when THP is disabled, PMD != 2 MiB, host RAM <= 32 GiB,
// or synchronous defrag starts below 50% available RAM (likely 4 KiB fallback).
inline constexpr size_t host_pinned_pt_bytes_per_gib_for(bool thp_avail, uint64_t hpage_pmd_bytes,
                                                         uint64_t host_total_bytes,
                                                         bool sync_defrag = false,
                                                         uint64_t host_avail_bytes = 0u) noexcept {
    if (!thp_avail || hpage_pmd_bytes != kHostThpPageBytes || host_total_bytes <= kHostThpMinRamBytes)
        return kHostPinnedPtBytes4kPerGib;
    if (sync_defrag && host_avail_bytes > 0u && host_avail_bytes < host_total_bytes / 2u)
        return kHostPinnedPtBytes4kPerGib;
    return kHostPinnedPtBytes2mPerGib;
}

#if defined(__linux__)
inline size_t host_linux_page_size() noexcept {
    static const size_t ps = []() noexcept -> size_t {
        const long raw = sysconf(_SC_PAGESIZE);
        if (raw > 0) {
            const size_t v = size_t(raw);
            if ((v & (v - 1u)) == 0u) return v;
        }
        return size_t(4096);
    }();
    return ps;
}
#endif

inline bool host_linux_thp_available() noexcept {
#if defined(__linux__)
    static const bool enabled = []() noexcept -> bool {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled");
            std::string s;
            if (!f || !std::getline(f, s)) return false;
            return host_parse_thp_enabled(s);
        } catch (...) {
            return false;
        }
    }();
    return enabled;
#else
    return false;
#endif
}

inline void * host_mmap_chunk(size_t bytes, bool align_2m, size_t & mapped_bytes) noexcept {
    mapped_bytes = 0;
#if defined(__linux__)
    const size_t page_sz = host_linux_page_size();
    const size_t align = align_2m ? std::max(size_t(kHostThpPageBytes), page_sz) : page_sz;
    if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() - (2u * align)) return nullptr;
    const size_t aligned_b = (bytes + align - 1u) & ~(align - 1u);
    void * raw = mmap(nullptr, aligned_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    if (!align_2m || (reinterpret_cast<uintptr_t>(raw) & (align - 1u)) == 0) {
        mapped_bytes = aligned_b;
        return raw;
    }
    (void) munmap(raw, aligned_b);
    const size_t total = aligned_b + align;
    raw = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned = (base + align - 1u) & ~(align - 1u);
    const size_t head = size_t(aligned - base);
    const size_t tail = align - head;
    if (head > 0) (void) munmap(raw, head);
    if (tail > 0) (void) munmap(reinterpret_cast<void *>(aligned + aligned_b), tail);
    mapped_bytes = aligned_b;
    return reinterpret_cast<void *>(aligned);
#else
    (void) bytes;
    (void) align_2m;
    return nullptr;
#endif
}

inline void host_munmap_chunk(void * ptr, size_t mapped_bytes) noexcept {
#if defined(__linux__)
    if (ptr && mapped_bytes > 0) (void) munmap(ptr, mapped_bytes);
#else
    (void) ptr;
    (void) mapped_bytes;
#endif
}

#if defined(__linux__)
inline HostThpDefrag host_linux_thp_defrag() noexcept {
    static const HostThpDefrag mode = []() noexcept -> HostThpDefrag {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/defrag");
            std::string s;
            if (!f || !std::getline(f, s)) return HostThpDefrag::Always;  // fail closed
            return host_parse_thp_defrag(s);
        } catch (...) {
            return HostThpDefrag::Always;
        }
    }();
    return mode;
}

inline uint64_t host_linux_hpage_pmd_bytes() noexcept {
    static const uint64_t pmd_b = []() noexcept -> uint64_t {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
            uint64_t v = 0u;
            if (f && (f >> v) && v > 0u) return v;
        } catch (...) {
        }
        return (host_linux_page_size() == 4096u) ? kHostThpPageBytes : 0u;
    }();
    return pmd_b;
}

inline std::optional<uint64_t> host_linux_free_thp_bytes(uint64_t thp_bytes) noexcept {
    const int fd = open("/proc/buddyinfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return std::nullopt;
    char buf[8192];
    size_t len = 0u;
    std::string overflow;
    for (;;) {
        const ssize_t r = read(fd, buf + len, sizeof(buf) - len);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return std::nullopt;
        }
        if (r == 0) break;
        len += size_t(r);
        if (len == sizeof(buf)) {
            try {
                overflow.append(buf, len);
                len = 0u;
            } catch (...) {
                close(fd);
                return std::nullopt;
            }
        }
    }
    close(fd);
    std::string_view text;
    if (overflow.empty()) {
        text = std::string_view(buf, len);
    } else {
        try {
            if (len > 0u) overflow.append(buf, len);
            text = overflow;
        } catch (...) {
            return std::nullopt;
        }
    }
    return host_parse_buddyinfo_thp_bytes(text, uint64_t(host_linux_page_size()), thp_bytes);
}
#endif

inline size_t host_pinned_pt_bytes_per_gib(uint64_t host_avail_hint = 0u) noexcept {
#if defined(__linux__)
    try {
        const bool thp_avail = host_linux_thp_available();
        const uint64_t pmd_b = thp_avail ? host_linux_hpage_pmd_bytes() : 0u;
        const bool sync_defrag = thp_avail && (host_linux_thp_defrag() != HostThpDefrag::Async);
        const uint64_t total_b = uint64_t(host_ram_bytes());
        return host_pinned_pt_bytes_per_gib_for(thp_avail, pmd_b, total_b, sync_defrag, host_avail_hint);
    } catch (...) {
        return kHostPinnedPtBytes4kPerGib;
    }
#else
    (void) host_avail_hint;
    return kHostPinnedPtBytes4kPerGib;
#endif
}

}  // namespace tqllm
