// AMD ROCm/HIP implementation of KvMemory (make_kv_memory in src/kv/kv_store.hpp) with native HIP VMM.
// Supports device-backed VMM (lazy-growing KV such as NemoChonkKv and staged host-tail KvPool via
// phys_alloc/map_phys). Host-location VMM (KvTier::host) stays fail-closed on ROCm 7.x because
// hipMemLocationTypeHostNuma returns hipErrorInvalidValue and hipMemLocationTypeHost faults on GPU access.
#include "dev_alloc.cuh"
#include "kv_store.hpp"
#include "pinned_host_cuda.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <bit>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace tqllm {
namespace {

constexpr size_t kMinVmmGranuleBytes = size_t(2) << 20;  // Match CUDA 2 MiB VMM granule (ROCm 7.1 reports 4 KiB).
constexpr size_t kVmSyncPageBytes = 4096u;

inline void clear_if_clean(hipError_t prior) noexcept {
    if (prior == hipSuccess) (void) hipGetLastError();
}

size_t host_ram_bytes() noexcept {
#if !defined(_WIN32)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_sz = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_sz > 0) {
        const size_t p = size_t(pages);
        const size_t ps = size_t(page_sz);
        if (p <= std::numeric_limits<size_t>::max() / ps) return p * ps;
    }
#endif
    return 0;
}

// Restores the caller's active HIP device on exit without clobbering pre-existing sticky errors.
struct ScopedDevice {
    int prev = -1;
    bool switched = false;
    bool ok = true;

    explicit ScopedDevice(int target) noexcept {
        if (target < 0) {
            ok = false;
            return;
        }
        const hipError_t prior = hipPeekAtLastError();
        if (hipGetDevice(&prev) != hipSuccess) {
            clear_if_clean(prior);
            ok = false;
            return;
        }
        if (prev != target) {
            if (hipSetDevice(target) == hipSuccess) {
                switched = true;
            } else {
                clear_if_clean(prior);
                ok = false;
            }
        }
    }

    ~ScopedDevice() {
        if (switched) {
            const hipError_t prior = hipPeekAtLastError();
            if (hipSetDevice(prev) != hipSuccess) clear_if_clean(prior);
        }
    }

    ScopedDevice(const ScopedDevice &) = delete;
    ScopedDevice & operator=(const ScopedDevice &) = delete;
};

// Temporarily relaxes stream-capture mode while preserving pre-existing sticky errors so cleanup and the
// internal VM barrier never invalidate an unrelated sibling stream's active capture on the same thread.
struct ScopedRelaxedCapture {
    hipStreamCaptureMode prev = hipStreamCaptureModeRelaxed;
    bool active = false;

    ScopedRelaxedCapture() noexcept {
        const hipError_t prior = hipPeekAtLastError();
        hipStreamCaptureMode m = hipStreamCaptureModeRelaxed;
        if (hipThreadExchangeStreamCaptureMode(&m) == hipSuccess) {
            prev = m;
            active = (prev != hipStreamCaptureModeRelaxed);
        } else {
            clear_if_clean(prior);
        }
    }

    ~ScopedRelaxedCapture() {
        if (active) {
            const hipError_t prior = hipPeekAtLastError();
            hipStreamCaptureMode restore = prev;
            if (hipThreadExchangeStreamCaptureMode(&restore) != hipSuccess) clear_if_clean(prior);
        }
    }

    ScopedRelaxedCapture(const ScopedRelaxedCapture &) = delete;
    ScopedRelaxedCapture & operator=(const ScopedRelaxedCapture &) = delete;
};

struct HipKvMemory final : KvMemory {
    hipStream_t stream = nullptr;
    int dev = -1;
    bool integrated = false;
    size_t gran = 0;

    struct Mapping {
        uintptr_t at = 0;
        size_t bytes = 0;
        std::vector<hipMemGenericAllocationHandle_t> owned_handles;  // non-empty iff owned by map()
        bool pending = false;
        size_t mapped_chunks = 0;  // live mapped prefix [0, mapped_chunks) after partial unmap failures
    };
    struct Phys {
        std::vector<hipMemGenericAllocationHandle_t> handles;
        size_t bytes = 0;
    };
    struct Range {
        size_t size = 0;
        std::vector<Mapping> maps;
        size_t in_flight = 0;
        bool unreserving = false;
    };

    std::mutex mu;
    std::condition_variable cv;
    std::map<uintptr_t, Range> ranges;

    explicit HipKvMemory(hipStream_t s) : stream(s) {
        const hipError_t prior = hipPeekAtLastError();
        if (hipGetDevice(&dev) != hipSuccess) {
            clear_if_clean(prior);
            dev = -1;
            return;
        }
        int integ = 0;
        if (hipDeviceGetAttribute(&integ, hipDeviceAttributeIntegrated, dev) == hipSuccess) {
            integrated = (integ != 0);
        } else {
            clear_if_clean(prior);
        }
        int vmm = 0;
        if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess) {
            clear_if_clean(prior);
            return;
        }
        if (!vmm) return;

        const hipMemAllocationProp pd = device_prop();
        size_t gd_min = 0;
        if (hipMemGetAllocationGranularity(&gd_min, &pd, hipMemAllocationGranularityMinimum) != hipSuccess ||
            gd_min == 0) {
            clear_if_clean(prior);
            return;
        }
        size_t gd_rec = 0;
        if (hipMemGetAllocationGranularity(&gd_rec, &pd, hipMemAllocationGranularityRecommended) != hipSuccess) {
            clear_if_clean(prior);
            gd_rec = 0;
        }
        const size_t want = std::max({gd_min, gd_rec, kMinVmmGranuleBytes});
        constexpr size_t kMaxPow2 = size_t(1) << (sizeof(size_t) * 8u - 1u);
        if (want > kMaxPow2) return;
        size_t g = std::bit_ceil(want);
        if ((g % gd_min) != 0) {
            if (want > std::numeric_limits<size_t>::max() - (gd_min - 1u)) return;
            g = ((want + gd_min - 1u) / gd_min) * gd_min;
            if (!std::has_single_bit(g)) return;
        }
        gran = g;
    }

    ~HipKvMemory() override {
        std::map<uintptr_t, Range> leftover;
        {
            std::lock_guard<std::mutex> lock(mu);
            leftover = std::move(ranges);
        }
        if (leftover.empty()) return;
        bool any_mapped = false;
        for (const auto & kv : leftover) {
            if (!kv.second.maps.empty()) {
                any_mapped = true;
                break;
            }
        }
        const hipError_t prior = hipPeekAtLastError();
        const ScopedDevice dev_guard(dev);
        if (!dev_guard.ok) return;
        const bool drained = !any_mapped || drain_device_capture_safe(prior);
        for (auto & kv : leftover) {
            if (drained || kv.second.maps.empty()) {
                (void) teardown_range(kv.first, kv.second, /*already_drained=*/true, prior);
            }
        }
    }

    void * device_alloc(size_t n) override {
        const hipError_t prior = hipPeekAtLastError();
        const ScopedDevice dev_guard(dev);
        if (!dev_guard.ok) return nullptr;
        void * p = nullptr;
        if (tqllm_cuda::dev_malloc_v(&p, n) != hipSuccess) {
            clear_if_clean(prior);
            return nullptr;
        }
        return p;
    }

    void device_free(void * p) override { (void) tqllm_cuda::dev_free(p); }

    void * host_alloc(size_t n) override {
        void * p = nullptr;
        return tqllm::pin_host(&p, n, /*quiet=*/true, hipHostMallocPortable) == hipSuccess ? p : nullptr;
    }

    void host_free(void * p) override {
        if (p) (void) hipHostFree(p);
    }

    void copy(void * dst, const void * src, size_t n) override {
        if (needs_device_affinity()) {
            const ScopedDevice dev_guard(dev);
            if (!dev_guard.ok || hipMemcpyAsync(dst, src, n, hipMemcpyDefault, stream) != hipSuccess) {
                throw std::runtime_error("KV store: page copy failed");
            }
            return;
        }
        if (hipMemcpyAsync(dst, src, n, hipMemcpyDefault, stream) != hipSuccess) {
            throw std::runtime_error("KV store: page copy failed");
        }
    }

    size_t granule() const override { return gran; }

    void * reserve(size_t n) override {
        if (!valid_vmm_size(n)) return nullptr;
        const hipError_t prior = hipPeekAtLastError();
        const ScopedDevice dev_guard(dev);
        if (!dev_guard.ok) return nullptr;

        void * va = nullptr;
        if (hipMemAddressReserve(&va, n, gran, nullptr, 0) != hipSuccess || !va) {
            clear_if_clean(prior);
            return nullptr;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(va);
        // ROCm 7.1 Device::virtualAlloc does not forward requested alignment to HSA; validate returned VA.
        if ((addr % gran) != 0 || addr > std::numeric_limits<uintptr_t>::max() - n) {
            const ScopedRelaxedCapture relaxed;
            (void) hipMemAddressFree(va, n);
            clear_if_clean(prior);
            return nullptr;
        }
        try {
            std::lock_guard<std::mutex> lock(mu);
            auto [it, inserted] = ranges.try_emplace(addr);
            if (!inserted) return nullptr;
            it->second.size = n;
        } catch (...) {
            const ScopedRelaxedCapture relaxed;
            (void) hipMemAddressFree(va, n);
            clear_if_clean(prior);
            return nullptr;
        }
        return va;
    }

    bool map(void * at, size_t n, KvTier where) override {
        if (where != KvTier::device) return false;
        return map_impl(at, n, nullptr);
    }

    void * phys_alloc(size_t n) override {
        if (!valid_vmm_size(n)) return nullptr;
        const size_t chunks = n / gran;
        std::unique_ptr<Phys> phys(new (std::nothrow) Phys{});
        if (!phys) return nullptr;
        try {
            phys->handles.reserve(chunks);
        } catch (...) {
            return nullptr;
        }
        const hipError_t prior = hipPeekAtLastError();
        const ScopedDevice dev_guard(dev);
        if (!dev_guard.ok) return nullptr;
        if (chunks > 1u && exceeds_device_total(n, prior)) return nullptr;
        if (!alloc_chunks(chunks, phys->handles, prior)) return nullptr;
        phys->bytes = n;
        tqllm_cuda::dev_bytes_counter() += n;
        return phys.release();
    }

    void phys_free(void * ph) override {
        if (!ph) return;
        auto * P = static_cast<Phys *>(ph);
        const hipError_t prior = hipPeekAtLastError();
        const ScopedDevice dev_guard(dev);
        if (dev_guard.ok) {
            const size_t released = release_handles(P->handles, prior);
            tqllm_cuda::dev_bytes_counter() -= released * gran;
        }
        delete P;
    }

    bool map_phys(void * at, void * ph) override {
        if (!ph) return false;
        const auto * P = static_cast<const Phys *>(ph);
        return map_impl(at, P->bytes, &P->handles);
    }

    void unmap(void * at, size_t n) override {
        const uintptr_t a = reinterpret_cast<uintptr_t>(at);
        uintptr_t range_base = 0;
        std::vector<hipMemGenericAllocationHandle_t> hs;
        size_t mapped_chunks = 0;
        {
            std::lock_guard<std::mutex> lock(mu);
            Range * r = find_range_locked(a, n, &range_base);
            if (!r || r->unreserving) return;
            bool found = false;
            for (auto & m : r->maps) {
                if (m.at == a && m.bytes == n && !m.pending) {
                    m.pending = true;
                    hs = std::move(m.owned_handles);
                    mapped_chunks = m.mapped_chunks;
                    ++r->in_flight;
                    found = true;
                    break;
                }
            }
            if (!found) return;
        }

        const hipError_t prior = hipPeekAtLastError();
        const ScopedDevice dev_guard(dev);
        const bool unmapped_ok = dev_guard.ok && unmap_chunks(at, mapped_chunks, prior);
        size_t released = 0;
        if (unmapped_ok && !hs.empty()) {
            released = release_handles(hs, prior);
            hs.clear();
        }

        {
            std::lock_guard<std::mutex> lock(mu);
            const auto it = ranges.find(range_base);
            if (it != ranges.end()) {
                auto & v = it->second.maps;
                for (size_t i = 0; i < v.size(); ++i) {
                    if (v[i].at == a && v[i].bytes == n && v[i].pending) {
                        if (unmapped_ok) {
                            if (released) tqllm_cuda::dev_bytes_counter() -= released * gran;
                            v[i] = std::move(v.back());
                            v.pop_back();
                        } else {
                            // Unmap failed partway: keep the guard entry, handles, and the still-mapped prefix
                            // so a later unmap()/unreserve() retries only the chunks that remain mapped.
                            v[i].owned_handles = std::move(hs);
                            v[i].mapped_chunks = mapped_chunks;
                            v[i].pending = false;
                        }
                        break;
                    }
                }
                if (--it->second.in_flight == 0 && it->second.unreserving) cv.notify_all();
            }
        }
    }

    void sync() override {
        if (needs_device_affinity()) {
            const ScopedDevice dev_guard(dev);
            if (!dev_guard.ok) return;
            (void) hipStreamSynchronize(stream);
            return;
        }
        (void) hipStreamSynchronize(stream);
    }

    void unreserve(void * base, size_t) override {
        if (!base) return;
        std::map<uintptr_t, Range>::node_type node;
        {
            std::unique_lock<std::mutex> lock(mu);
            const auto it = ranges.find(reinterpret_cast<uintptr_t>(base));
            if (it == ranges.end() || it->second.unreserving) return;
            it->second.unreserving = true;
            cv.wait(lock, [&] { return it->second.in_flight == 0; });
            node = ranges.extract(it);
        }

        const hipError_t prior = hipPeekAtLastError();
        const ScopedDevice dev_guard(dev);
        const bool freed = dev_guard.ok && teardown_range(node.key(), node.mapped(), /*already_drained=*/false, prior);
        if (!freed) {
            std::lock_guard<std::mutex> lock(mu);
            node.mapped().unreserving = false;
            ranges.insert(std::move(node));  // zero-allocation reinsertion of the extracted node
        }
    }

private:
    enum class MapResult : uint8_t { Ok, RolledBack, Stuck };

    bool needs_device_affinity() const noexcept {
        return !stream || stream == hipStreamPerThread || stream == hipStreamLegacy;
    }

    bool valid_vmm_size(size_t n) const noexcept {
        return gran != 0 && n != 0 && n <= size_t(PTRDIFF_MAX) && (n % gran) == 0;
    }

    hipMemAllocationProp device_prop() const noexcept {
        hipMemAllocationProp p{};
        p.type = hipMemAllocationTypePinned;
        p.location.type = hipMemLocationTypeDevice;
        p.location.id = dev;
        return p;
    }

    hipMemAccessDesc device_access() const noexcept {
        hipMemAccessDesc d{};
        d.location.type = hipMemLocationTypeDevice;
        d.location.id = dev;
        d.flags = hipMemAccessFlagsProtReadWrite;
        return d;
    }

    Range * find_range_locked(uintptr_t a, size_t n, uintptr_t * out_base = nullptr) noexcept {
        if (!valid_vmm_size(n) || !a || (a % gran) != 0) return nullptr;
        auto it = ranges.upper_bound(a);
        if (it == ranges.begin()) return nullptr;
        --it;
        const uintptr_t base = it->first;
        const size_t sz = it->second.size;
        if (a < base || n > sz || (a - base) > sz - n) return nullptr;
        if (out_base) *out_base = base;
        return &it->second;
    }

    static bool overlaps_any(const std::vector<Mapping> & maps, uintptr_t a, size_t n) noexcept {
        for (const auto & m : maps) {
            if (m.at < a ? (a - m.at) < m.bytes : (m.at - a) < n) return true;
        }
        return false;
    }

    // Unmap from the highest chunk down and leave `mapped_chunks` equal to the still-mapped prefix on failure,
    // so a retry (unmap() or unreserve()) only touches chunks that remain mapped.
    bool unmap_chunks(void * at, size_t & mapped_chunks, hipError_t prior) const noexcept {
        const ScopedRelaxedCapture relaxed;
        auto * base = static_cast<char *>(at);
        while (mapped_chunks > 0u) {
            const size_t i = mapped_chunks - 1u;
            if (hipMemUnmap(base + i * gran, gran) != hipSuccess) {
                clear_if_clean(prior);
                return false;
            }
            --mapped_chunks;
        }
        return true;
    }

    size_t release_handles(const std::vector<hipMemGenericAllocationHandle_t> & hs, hipError_t prior,
                           size_t from = 0) const noexcept {
        const ScopedRelaxedCapture relaxed;
        size_t released = 0;
        for (size_t i = hs.size(); i-- > from;) {
            if (hipMemRelease(hs[i]) == hipSuccess) {
                ++released;
            } else {
                clear_if_clean(prior);
            }
        }
        return released;
    }

    bool alloc_chunks(size_t chunks, std::vector<hipMemGenericAllocationHandle_t> & out,
                      hipError_t prior) const noexcept {
        const hipMemAllocationProp p = device_prop();
        for (size_t i = 0; i < chunks; ++i) {
            hipMemGenericAllocationHandle_t h{};
            if (hipMemCreate(&h, gran, &p, 0) != hipSuccess) {
                (void) release_handles(out, prior);
                out.clear();
                clear_if_clean(prior);
                return false;
            }
            out.push_back(h);
        }
        return true;
    }

    // ROCm 7.1 hipMemSetAccess updates page tables asynchronously via DRM_IOCTL_AMDGPU_GEM_VA without
    // awaiting the GPUVM SDMA fence or flushing KFD VMID TLBs, causing intermittent GCVM_L2 protection
    // faults (PERMISSION_FAULTS=0x5) on immediate kernel/DMA access. A 4 KiB hipHostMalloc+hipHostFree
    // round-trip (0 bytes VRAM) executes AMDKFD_IOC_MAP_MEMORY_TO_GPU (amdgpu_amdkfd_gpuvm_sync_memory)
    // and AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU (VMID TLB flush), deterministically ordering the new PTEs.
    bool alloc_sync_host_page(void *& p, hipError_t prior) const noexcept {
        p = nullptr;
        hipError_t e = hipSuccess;
        const auto ask = [&] {
            if (hipSetDevice(dev) != hipSuccess) {
                e = hipErrorInvalidDevice;
                clear_if_clean(prior);
                return false;
            }
            e = hipHostMalloc(&p, kVmSyncPageBytes, hipHostMallocDefault);
            if (e != hipSuccess || !p) {
                p = nullptr;
                clear_if_clean(prior);
                return false;
            }
            return true;
        };
        return tqllm::pin_or_give_back(kVmSyncPageBytes, ask, [&] { return tqllm::pin_short(e); });
    }

    bool vm_sync_barrier(hipError_t prior) const noexcept {
        const ScopedRelaxedCapture relaxed;
        void * p = nullptr;
        if (!alloc_sync_host_page(p, prior)) return false;
        if (hipHostFree(p) == hipSuccess) return true;
        clear_if_clean(prior);
        return false;
    }

    // Drain all non-capturing streams on `dev` without touching `stream` (which may already be destroyed)
    // and without calling hipDeviceSynchronize() (which invalidates active sibling captures in ROCm 7.1).
    // Both hipHostFree and hipFree execute syncAllStreams(wait=true) on non-capturing streams while leaving
    // ThreadLocal and Global sibling captures intact under ScopedRelaxedCapture.
    bool drain_device_capture_safe(hipError_t prior) const noexcept {
        if (vm_sync_barrier(prior)) return true;
        const ScopedRelaxedCapture relaxed;
        if (hipSetDevice(dev) != hipSuccess) {
            clear_if_clean(prior);
            return false;
        }
        void * dp = nullptr;
        if (hipMalloc(&dp, kVmSyncPageBytes) == hipSuccess && dp) {
            if (hipFree(dp) == hipSuccess) return true;
        }
        clear_if_clean(prior);
        return false;
    }

    // ROCm 7.1 hipMemSetAccess validates `size` by summing parent->subBuffers() in pointer order;
    // mixing sub-buffer sizes inside one reservation causes intermittent hipErrorInvalidValue.
    // Backing and mapping in uniform `gran`-sized chunks guarantees iteration 1 matches.
    MapResult map_chunks(void * at, const std::vector<hipMemGenericAllocationHandle_t> & hs,
                         hipError_t prior, size_t & mapped_out) const noexcept {
        const hipMemAccessDesc d = device_access();
        auto * base = static_cast<char *>(at);
        size_t mapped = 0;
        bool ok = true;
        for (size_t i = 0; i < hs.size(); ++i) {
            char * ptr = base + i * gran;
            if (hipMemMap(ptr, gran, 0, hs[i], 0) != hipSuccess) {
                ok = false;
                break;
            }
            mapped = i + 1u;
            if (hipMemSetAccess(ptr, gran, &d, 1) != hipSuccess) {
                ok = false;
                break;
            }
        }
        if (ok && !vm_sync_barrier(prior)) ok = false;
        if (ok) {
            mapped_out = mapped;
            return MapResult::Ok;
        }
        clear_if_clean(prior);
        if (mapped == 0) {
            mapped_out = 0;
            return MapResult::RolledBack;
        }
        if (hipSetDevice(dev) != hipSuccess) {
            clear_if_clean(prior);
            mapped_out = mapped;
            return MapResult::Stuck;
        }
        if (unmap_chunks(at, mapped, prior)) {
            mapped_out = 0;
            return MapResult::RolledBack;
        }
        mapped_out = mapped;
        return MapResult::Stuck;
    }

    bool map_impl(void * at, size_t n, const std::vector<hipMemGenericAllocationHandle_t> * borrowed) {
        if (!valid_vmm_size(n)) return false;
        const size_t chunks = n / gran;
        if (borrowed && borrowed->size() != chunks) return false;

        std::vector<hipMemGenericAllocationHandle_t> owned_handles;
        if (!borrowed) {
            try {
                owned_handles.reserve(chunks);
            } catch (...) {
                return false;
            }
        }

        const uintptr_t a = reinterpret_cast<uintptr_t>(at);
        uintptr_t range_base = 0;
        {
            std::lock_guard<std::mutex> lock(mu);
            Range * r = find_range_locked(a, n, &range_base);
            if (!r || r->unreserving || overlaps_any(r->maps, a, n)) return false;
            try {
                r->maps.reserve(r->maps.size() + 1u);
            } catch (...) {
                return false;
            }
            r->maps.push_back(Mapping{a, n, {}, /*pending=*/true});
            ++r->in_flight;
        }

        const hipError_t prior = hipPeekAtLastError();
        const ScopedDevice dev_guard(dev);
        MapResult res = MapResult::RolledBack;
        size_t mapped = 0;
        if (dev_guard.ok) {
            if (borrowed) {
                res = map_chunks(at, *borrowed, prior, mapped);
            } else if (chunks == 1u || !exceeds_device_total(n, prior)) {
                if (alloc_chunks(chunks, owned_handles, prior)) {
                    res = map_chunks(at, owned_handles, prior, mapped);
                }
            }
        }

        size_t leaked_bytes = 0;
        if (!borrowed && !owned_handles.empty()) {
            if (res == MapResult::RolledBack) {
                const size_t released = release_handles(owned_handles, prior);
                leaked_bytes = (owned_handles.size() - released) * gran;
                owned_handles.clear();
            } else if (res == MapResult::Stuck && mapped < owned_handles.size()) {
                const size_t unmapped_cnt = owned_handles.size() - mapped;
                const size_t released = release_handles(owned_handles, prior, mapped);
                leaked_bytes = (unmapped_cnt - released) * gran;
                owned_handles.resize(mapped);  // shrinking resize is noexcept
            }
        }

        {
            std::lock_guard<std::mutex> lock(mu);
            const auto it = ranges.find(range_base);
            if (it != ranges.end()) {
                auto & v = it->second.maps;
                for (size_t i = 0; i < v.size(); ++i) {
                    if (v[i].at == a && v[i].bytes == n && v[i].pending) {
                        if (res == MapResult::Ok) {
                            v[i].owned_handles = std::move(owned_handles);
                            v[i].mapped_chunks = mapped;
                            v[i].pending = false;
                            if (!borrowed) tqllm_cuda::dev_bytes_counter() += n;
                        } else if (res == MapResult::Stuck) {
                            // Rollback unmap failed: retain the still-mapped prefix guard so overlaps_any()
                            // blocks remapping, and record its live chunk count for later retries.
                            v[i].bytes = mapped * gran;
                            v[i].owned_handles = std::move(owned_handles);
                            v[i].mapped_chunks = mapped;
                            v[i].pending = false;
                            if (!borrowed) tqllm_cuda::dev_bytes_counter() += mapped * gran + leaked_bytes;
                        } else {
                            v[i] = std::move(v.back());
                            v.pop_back();
                            if (leaked_bytes) tqllm_cuda::dev_bytes_counter() += leaked_bytes;
                        }
                        break;
                    }
                }
                if (--it->second.in_flight == 0 && it->second.unreserving) cv.notify_all();
            }
        }
        return res == MapResult::Ok;
    }

    bool exceeds_device_total(size_t n, hipError_t prior) const noexcept {
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
            clear_if_clean(prior);
            return true;  // fail closed when device memory bounds cannot be queried
        }
        const size_t limit = integrated ? std::max(total_b, host_ram_bytes()) : total_b;
        return limit == 0 || n > limit;
    }

    bool teardown_range(uintptr_t base, Range & range, bool already_drained, hipError_t prior) const noexcept {
        if (!range.maps.empty() && !already_drained) {
            if (!drain_device_capture_safe(prior)) return false;
            if (hipSetDevice(dev) != hipSuccess) {
                clear_if_clean(prior);
                return false;
            }
        }
        for (size_t i = range.maps.size(); i-- > 0;) {
            auto & m = range.maps[i];
            if (unmap_chunks(reinterpret_cast<void *>(m.at), m.mapped_chunks, prior)) {
                if (!m.owned_handles.empty()) {
                    const size_t released = release_handles(m.owned_handles, prior);
                    tqllm_cuda::dev_bytes_counter() -= released * gran;
                }
                m = std::move(range.maps.back());
                range.maps.pop_back();
            }
        }
        if (!range.maps.empty()) return false;
        const ScopedRelaxedCapture relaxed;
        if (hipMemAddressFree(reinterpret_cast<void *>(base), range.size) == hipSuccess) return true;
        clear_if_clean(prior);
        return false;
    }
};

}  // namespace

std::unique_ptr<KvMemory> make_kv_memory(void * stream) {
    return std::make_unique<HipKvMemory>(static_cast<hipStream_t>(stream));
}

}  // namespace tqllm
