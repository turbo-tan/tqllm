#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include "host_slab_pool.hpp"

namespace {

int g_fail = 0;
void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

struct MockAlloc {
    size_t limit_bytes;
    size_t used_bytes = 0;
    size_t alloc_calls = 0;
    size_t free_calls = 0;
    uintptr_t next_id = 0x1000;
    std::unordered_map<const float *, size_t> active;
    explicit MockAlloc(size_t lim) : limit_bytes(lim) {}

    float * alloc(size_t n) {
        ++alloc_calls;
        if (used_bytes + n > limit_bytes) throw std::runtime_error("mock OOM");
        used_bytes += n;
        auto * p = reinterpret_cast<float *>(next_id);
        next_id += 0x1000;
        active[p] = n;
        return p;
    }
    void free(float * p) {
        ++free_calls;
        auto it = active.find(p);
        if (it != active.end()) {
            used_bytes -= it->second;
            active.erase(it);
        }
    }
};

}  // namespace

int main() {
    constexpr size_t MB = size_t(1) << 20;

    // 1. Best-fit reuse within [need, max(2*need, need + slack)] and oversized rejection
    {
        MockAlloc m{512 * MB};
        tqllm::HostSlabPool<float> pool(
            [&](size_t n) { return m.alloc(n); },
            [&](float * p) { m.free(p); },
            {}, 256 * MB, 64 * MB);
        float * a = pool.alloc(100 * MB);
        float * b = pool.alloc(120 * MB);
        pool.put(b);
        pool.put(a);
        check(pool.cached_bytes() == 220 * MB && pool.live_count() == 0, "cached 220 MB, 0 live");
        // Need 95 MB -> best fit is 100 MB (a), not 120 MB (b)
        float * c = pool.alloc(95 * MB);
        check(c == a && m.alloc_calls == 2, "best-fit reuses 100 MB slab without new alloc");
        // Need 10 MB -> max_bytes = max(20, 74) = 74 MB; 120 MB slab is too big -> fresh alloc
        float * d = pool.alloc(10 * MB);
        check(d != b && m.alloc_calls == 3, "rejects oversized slab > max(2*need, need+slack)");
        pool.put(c);
        pool.put(d);
        pool.clear();
        check(m.used_bytes == 0 && pool.cached_bytes() == 0, "clear releases all cached slabs");
    }

    // 2. FIFO cap eviction + oversized put immediate free
    {
        MockAlloc m{1024 * MB};
        tqllm::HostSlabPool<float> pool(
            [&](size_t n) { return m.alloc(n); },
            [&](float * p) { m.free(p); },
            {}, 200 * MB, 32 * MB);
        float * a = pool.alloc(100 * MB);
        float * b = pool.alloc(100 * MB);
        float * c = pool.alloc(80 * MB);
        float * huge = pool.alloc(250 * MB);
        pool.put(a);
        pool.put(b);
        check(pool.cached_bytes() == 200 * MB && m.free_calls == 0, "at cap: 0 frees");
        pool.put(c);  // pushes total to 280 MB > 200 MB -> evicts FIFO oldest (a)
        check(pool.cached_bytes() == 180 * MB && m.free_calls == 1, "FIFO evicts oldest slab over cap");
        pool.put(huge);  // > cap_bytes -> freed immediately
        check(pool.cached_bytes() == 180 * MB && m.free_calls == 2, "oversized slab freed immediately");
        pool.clear();
        check(m.used_bytes == 0, "no leaked mock bytes");
    }

    // 3. Alloc failure while cached slabs exist -> automatic clear() + retry succeeds
    {
        MockAlloc m{200 * MB};
        tqllm::HostSlabPool<float> pool(
            [&](size_t n) { return m.alloc(n); },
            [&](float * p) { m.free(p); },
            {}, 200 * MB, 16 * MB);
        float * a = pool.alloc(120 * MB);
        pool.put(a);  // 120 MB cached, 80 MB free in mock
        // Request 150 MB: cached 120 MB too small -> first alloc throws -> pool clears 120 MB -> retry succeeds!
        float * b = pool.alloc(150 * MB);
        check(b != nullptr && pool.cached_bytes() == 0 && pool.live_count() == 1, "alloc clears cached slabs and retries on OOM");
        // Live slab is NOT touched by clear()
        check(pool.clear() == 0 && pool.live_count() == 1, "clear() leaves live slabs untouched");
        pool.put(b);
        pool.clear();
        check(m.used_bytes == 0, "clean shutdown");
    }

    if (g_fail) return 1;
    std::printf("host_slab_pool: PASS\n");
    return 0;
}
