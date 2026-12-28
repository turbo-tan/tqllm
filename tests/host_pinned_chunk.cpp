// Unit tests for src/core/host_pinned_chunk.hpp (pure THP/buddyinfo/PT-rate rules + Linux mmap chunk helper).
#include "host_pinned_chunk.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

#if defined(__linux__) && defined(__GLIBC__)
#include <fstream>
#include <malloc.h>
#endif

namespace {

int g_fail = 0;
void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace tqllm;
    constexpr uint64_t MiB = uint64_t(1) << 20;
    constexpr uint64_t GiB = uint64_t(1) << 30;

    // 1. THP enabled parser (fail-closed on empty/unknown/never).
    check(host_parse_thp_enabled("[always] madvise never\n"), "thp_enabled: [always]");
    check(host_parse_thp_enabled("always [madvise] never\n"), "thp_enabled: [madvise]");
    check(!host_parse_thp_enabled("always madvise [never]\n"), "thp_enabled: [never]");
    check(!host_parse_thp_enabled(""), "thp_enabled: empty fails closed");
    check(!host_parse_thp_enabled("\n"), "thp_enabled: newline fails closed");
    check(!host_parse_thp_enabled("always madvise never\n"), "thp_enabled: missing brackets fails closed");
    check(!host_parse_thp_enabled("[unknown]"), "thp_enabled: unknown fails closed");

    // 2. THP defrag parser (fail-closed to Always on unknown/empty).
    check(host_parse_thp_defrag("[always] defer defer+madvise madvise never\n") == HostThpDefrag::Always, "defrag: always");
    check(host_parse_thp_defrag("always defer defer+madvise [madvise] never\n") == HostThpDefrag::Madvise, "defrag: madvise");
    check(host_parse_thp_defrag("always defer [defer+madvise] madvise never\n") == HostThpDefrag::Madvise, "defrag: defer+madvise");
    check(host_parse_thp_defrag("always [defer] defer+madvise madvise never\n") == HostThpDefrag::Async, "defrag: defer");
    check(host_parse_thp_defrag("always defer defer+madvise madvise [never]\n") == HostThpDefrag::Async, "defrag: never");
    check(host_parse_thp_defrag("") == HostThpDefrag::Always, "defrag: empty fails closed");
    check(host_parse_thp_sync_defrag("always [madvise] never"), "sync_defrag: madvise is sync");
    check(!host_parse_thp_sync_defrag("always [defer] never"), "sync_defrag: defer is async");

    // 3. /proc/buddyinfo parser (pinnable zones only, overflow saturation, malformed rejection).
    const std::string buddy =
        "Node 0, zone      DMA      1 0 0 0 0 0 0 0 0 100 0\n"
        "Node 0, zone    DMA32      5 4 3 2 1 0 0 0 0   2 1\n"
        "Node 0, zone   Normal     10 9 8 7 6 5 4 3 2   3 2\n"
        "Node 0, zone  Movable      0 0 0 0 0 0 0 0 0 999 0\n";
    const auto parsed = host_parse_buddyinfo_thp_bytes(buddy, 4096u, 2 * MiB);
    // DMA32: 2*2MiB + 1*4MiB = 8 MiB; Normal: 3*2MiB + 2*4MiB = 14 MiB => 22 MiB (DMA/Movable ignored).
    check(parsed && *parsed == 22 * MiB, "buddyinfo: sums pinnable zones >= order-9 only");
    check(!host_parse_buddyinfo_thp_bytes("Node 0, zone Movable 0 0 0 0 0 0 0 0 0 5 0\n"), "buddyinfo: movable-only nullopt");
    check(!host_parse_buddyinfo_thp_bytes(buddy, 3000u, 2 * MiB), "buddyinfo: non-pow2 page rejected");
    check(!host_parse_buddyinfo_thp_bytes(buddy, 4096u, 3 * MiB), "buddyinfo: non-pow2 thp rejected");

    // 4. THP chunk eligibility rule.
    check(host_should_use_thp_chunk(512 * MiB, 5 * GiB, 80 * GiB, 128 * GiB, true, std::nullopt, 2 * MiB),
          "should_use_thp: >=50% avail allows THP under sync defrag without buddyinfo");
    check(!host_should_use_thp_chunk(512 * MiB, 5 * GiB, 50 * GiB, 128 * GiB, true, 1 * GiB, 2 * MiB),
          "should_use_thp: <50% avail + low buddyinfo declines THP under sync defrag");
    check(host_should_use_thp_chunk(512 * MiB, 5 * GiB, 50 * GiB, 128 * GiB, true, 3 * GiB, 2 * MiB),
          "should_use_thp: <50% avail + sufficient buddyinfo allows THP");
    check(host_should_use_thp_chunk(512 * MiB, 5 * GiB, 50 * GiB, 128 * GiB, false, std::nullopt, 2 * MiB),
          "should_use_thp: async defrag allows THP above reserve + 4 GiB");
    check(!host_should_use_thp_chunk(512 * MiB, 5 * GiB, 80 * GiB, 32 * GiB, false, std::nullopt, 2 * MiB),
          "should_use_thp: <=32 GiB host declines THP");
    check(!host_should_use_thp_chunk(512 * MiB, 5 * GiB, 80 * GiB, 128 * GiB, false, std::nullopt, 512 * MiB),
          "should_use_thp: 64K-page 512 MiB PMD declines 2 MiB THP");

    // 5. GPU page-table overhead per GiB decision rule (including 64 KiB PMD and <50% avail sync defrag).
    check(host_pinned_pt_bytes_per_gib_for(true, 2 * MiB, 128 * GiB, true, 90 * GiB) == kHostPinnedPtBytes2mPerGib,
          "pt_per_gib: 2 MiB THP on >32 GiB host with >=50% avail -> 2 MiB/GiB");
    check(host_pinned_pt_bytes_per_gib_for(true, 2 * MiB, 128 * GiB, true, 50 * GiB) == kHostPinnedPtBytes4kPerGib,
          "pt_per_gib: sync defrag starting <50% avail -> conservative 4 MiB/GiB");
    check(host_pinned_pt_bytes_per_gib_for(true, 2 * MiB, 128 * GiB, false, 50 * GiB) == kHostPinnedPtBytes2mPerGib,
          "pt_per_gib: async defrag <50% avail still uses 2 MiB/GiB");
    check(host_pinned_pt_bytes_per_gib_for(true, 512 * MiB, 128 * GiB, false, 90 * GiB) == kHostPinnedPtBytes4kPerGib,
          "pt_per_gib: non-2 MiB PMD (64K ARM64) -> 4 MiB/GiB");
    check(host_pinned_pt_bytes_per_gib_for(true, 2 * MiB, 32 * GiB, false, 24 * GiB) == kHostPinnedPtBytes4kPerGib,
          "pt_per_gib: <=32 GiB host -> 4 MiB/GiB");
    check(host_pinned_pt_bytes_per_gib_for(false, 2 * MiB, 128 * GiB, false, 90 * GiB) == kHostPinnedPtBytes4kPerGib,
          "pt_per_gib: THP disabled -> 4 MiB/GiB");
    const size_t live_pt = host_pinned_pt_bytes_per_gib();
    check(live_pt == kHostPinnedPtBytes2mPerGib || live_pt == kHostPinnedPtBytes4kPerGib,
          "pt_per_gib: live wrapper returns valid rate");

    // 6. Anonymous mmap chunk alignment, edge guards, and synchronous RSS return on Linux.
    size_t mapped = 999u;
    check(host_mmap_chunk(0, true, mapped) == nullptr && mapped == 0, "mmap_chunk: zero bytes returns null");
    check(host_mmap_chunk(std::numeric_limits<size_t>::max() - 1024u, true, mapped) == nullptr && mapped == 0,
          "mmap_chunk: overflow bytes returns null");
#if defined(__linux__)
    {
        const size_t ps = host_linux_page_size();
        check(ps >= 4096u && (ps & (ps - 1u)) == 0u, "linux page size is power of 2 >= 4096");
        constexpr size_t kChunk = size_t(16) << 20;
        void * p2m = host_mmap_chunk(kChunk, /*align_2m=*/true, mapped);
        check(p2m != nullptr && mapped == kChunk, "mmap_chunk: 2 MiB aligned alloc succeeds");
        check((reinterpret_cast<uintptr_t>(p2m) & (size_t(kHostThpPageBytes) - 1u)) == 0u,
              "mmap_chunk: pointer is 2 MiB aligned");
        std::memset(p2m, 0x5A, mapped);
        host_munmap_chunk(p2m, mapped);

        const size_t odd = (size_t(3) << 20) + 123u;
        void * p4k = host_mmap_chunk(odd, /*align_2m=*/false, mapped);
        check(p4k != nullptr && mapped >= odd && (mapped % ps) == 0u, "mmap_chunk: page-aligned odd size");
        std::memset(p4k, 0xA5, odd);
        host_munmap_chunk(p4k, mapped);
    }
#if defined(__GLIBC__)
    {
        auto read_rss = []() -> size_t {
            std::ifstream f("/proc/self/status");
            std::string line;
            while (std::getline(f, line)) {
                if (line.rfind("VmRSS:", 0) == 0) {
                    const char * p = line.c_str() + 6;
                    while (*p == ' ' || *p == '\t') ++p;
                    return size_t(std::strtoull(p, nullptr, 10)) * 1024u;
                }
            }
            return 0u;
        };
        (void) mallopt(M_MMAP_THRESHOLD, 1 << 30);
        (void) mallopt(M_TRIM_THRESHOLD, 1 << 30);
        const size_t r0 = read_rss();
        void * big = host_mmap_chunk(size_t(64) << 20, /*align_2m=*/false, mapped);
        check(big != nullptr && mapped == (size_t(64) << 20), "mmap_chunk: 64 MiB alloc under 1 GiB mallopt");
        std::memset(big, 0x3C, mapped);
        const size_t r_peak = read_rss();
        host_munmap_chunk(big, mapped);
        const size_t r_after = read_rss();
        if (r0 > 0) {
            check(r_peak >= r0 + (size_t(48) << 20), "mmap_chunk: faulting grows RSS");
            check(r_after <= r0 + (size_t(16) << 20), "mmap_chunk: munmap returns RSS synchronously under mallopt");
        }
    }
#endif
#endif

    if (g_fail) return 1;
    std::printf("host_pinned_chunk: ok\n");
    return 0;
}
