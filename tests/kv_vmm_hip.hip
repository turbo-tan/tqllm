// Native AMD ROCm/HIP VMM unit, staged KvPool, HIP graph, sibling-capture, and concurrency tests
// covering HipKvMemory (src/backends/hip/kv_memory_hip.cpp) on wave32 RDNA3/RDNA4 (gfx11xx/gfx12xx).
#include "dev_alloc.cuh"
#include "hip_caps_rules.hpp"
#include "kv_store.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char * msg) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", msg);
    if (!cond) ++g_fails;
}

struct ScopedStream {
    hipStream_t s = nullptr;
    ~ScopedStream() {
        if (s) (void) hipStreamDestroy(s);
    }
};

__global__ void k_vmm_fill_u32(uint32_t * dst, size_t count, uint32_t seed) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = seed ^ uint32_t(i * 2654435761u);
}

__global__ void k_vmm_check_u32(const uint32_t * src, size_t count, uint32_t seed, int * errs) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count && src[i] != (seed ^ uint32_t(i * 2654435761u))) atomicAdd(errs, 1);
}

__global__ void k_vmm_add_u32(uint32_t * dst, size_t count, uint32_t delta) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] += delta;
}

__global__ void k_vmm_busy_write(uint32_t * dst, size_t count, int iters, uint32_t * done_flag) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t v = uint32_t(i);
    for (int k = 0; k < iters; ++k) {
        v = v * 1664525u + 1013904223u;
        if ((k & 1023) == 1023) dst[i] = v;
    }
    dst[i] = v;
    if (i == 0 && done_flag) *done_flag = 1u;
}

struct VmmProbe {
    hipStream_t stream = nullptr;
    int * d_err = nullptr;

    bool fill(void * ptr, size_t elems, uint32_t seed) const {
        const unsigned grid = unsigned((elems + 255u) / 256u);
        k_vmm_fill_u32<<<grid, 256, 0, stream>>>(static_cast<uint32_t *>(ptr), elems, seed);
        return hipGetLastError() == hipSuccess;
    }

    bool verify(const void * ptr, size_t elems, uint32_t seed) const {
        int zero = 0, got = -1;
        if (hipMemcpyAsync(d_err, &zero, sizeof(int), hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void) hipStreamSynchronize(stream);
            return false;
        }
        const unsigned grid = unsigned((elems + 255u) / 256u);
        k_vmm_check_u32<<<grid, 256, 0, stream>>>(static_cast<const uint32_t *>(ptr), elems, seed, d_err);
        if (hipGetLastError() != hipSuccess) {
            (void) hipStreamSynchronize(stream);
            return false;
        }
        if (hipMemcpyAsync(&got, d_err, sizeof(int), hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void) hipStreamSynchronize(stream);
            return false;
        }
        return hipStreamSynchronize(stream) == hipSuccess && got == 0;
    }

    bool fill_and_verify(void * ptr, size_t elems, uint32_t seed) const {
        return fill(ptr, elems, seed) && verify(ptr, elems, seed);
    }
};

void test_reserve_map_reclaim(tqllm::KvMemory & mem, const VmmProbe & probe, size_t gran, size_t base_bytes,
                              bool integrated) {
    const size_t u32_per_gran = gran / sizeof(uint32_t);
    const size_t over_ptrdiff = (size_t(PTRDIFF_MAX) / gran + 1u) * gran;

    // Boundary, negative, and idempotent checks.
    check(mem.reserve(0) == nullptr && mem.reserve(gran / 2) == nullptr && mem.reserve(over_ptrdiff) == nullptr &&
              mem.phys_alloc(0) == nullptr && mem.phys_alloc(gran / 2) == nullptr &&
              mem.phys_alloc(over_ptrdiff) == nullptr && hipGetLastError() == hipSuccess,
          "VMM reserve/phys_alloc reject zero, misaligned, and >PTRDIFF_MAX sizes cleanly");
    mem.phys_free(nullptr);
    mem.unreserve(nullptr, 0);
    mem.unreserve(reinterpret_cast<void *>(gran * 16u), gran);
    check(hipGetLastError() == hipSuccess && tqllm_cuda::dev_bytes() == base_bytes,
          "VMM null/unknown phys_free and unreserve are safe no-ops");

    void * va = mem.reserve(4u * gran);
    check(va != nullptr && (reinterpret_cast<uintptr_t>(va) % gran) == 0 && tqllm_cuda::dev_bytes() == base_bytes,
          "VMM reserve(4 granules) returns granule-aligned VA with 0 dev_bytes()");
    if (!va) return;

    auto * p = static_cast<char *>(va);
    check(!mem.map(p, gran, tqllm::KvTier::host) && !mem.map(p, gran, tqllm::KvTier::none) &&
              !mem.map(nullptr, gran, tqllm::KvTier::device) && !mem.map(p, 0, tqllm::KvTier::device) &&
              !mem.map(p, gran / 2, tqllm::KvTier::device) && !mem.map(p + gran / 2, gran, tqllm::KvTier::device) &&
              !mem.map(p + 4u * gran, gran, tqllm::KvTier::device) &&
              !mem.map(p + 3u * gran, 2u * gran, tqllm::KvTier::device) && !mem.map_phys(p, nullptr) &&
              hipGetLastError() == hipSuccess,
          "VMM map/map_phys reject host/none tiers, misaligned, out-of-range, and null inputs cleanly");

    const bool mapped0 = mem.map(p, gran, tqllm::KvTier::device);
    const bool mapped1 = mem.map(p + gran, 2u * gran, tqllm::KvTier::device);
    check(mapped0 && mapped1 && tqllm_cuda::dev_bytes() == base_bytes + 3u * gran,
          "VMM map tracks exact device granule bytes in dev_bytes()");
    check(!mem.map(p + gran, gran, tqllm::KvTier::device) && !mem.map(p + 2u * gran, gran, tqllm::KvTier::device),
          "VMM map rejects overlapping mappings");

    const bool straddle_ok = mapped0 && mapped1 && probe.fill_and_verify(p, 3u * u32_per_gran, 0x11223344u);
    check(straddle_ok, "VMM kernel write/read straddling multi-granule boundaries");

    // Regression for ROCm 7.1 hipMemSetAccess subBuffers pointer-order bug across 8 fresh reservations.
    bool mixed_ok = true;
    std::vector<void *> mix_vas;
    for (int t = 0; t < 8 && mixed_ok; ++t) {
        void * mv = mem.reserve(4u * gran);
        if (!mv) {
            mixed_ok = false;
            break;
        }
        mix_vas.push_back(mv);
        auto * mp = static_cast<char *>(mv);
        mixed_ok = mem.map(mp, gran, tqllm::KvTier::device) &&
                   mem.map(mp + gran, 2u * gran, tqllm::KvTier::device) &&
                   probe.fill_and_verify(mp, 3u * u32_per_gran, 0x3300u + uint32_t(t));
    }
    for (void * mv : mix_vas) mem.unreserve(mv, 4u * gran);
    check(mixed_ok && tqllm_cuda::dev_bytes() == base_bytes + 3u * gran,
          "VMM mixed-size (1G + 2G) mappings succeed deterministically across 8 reservations");

    // Exact-match unmap + double-unmap idempotency.
    mem.unmap(p + gran, gran);
    check(tqllm_cuda::dev_bytes() == base_bytes + 3u * gran, "VMM unmap with mismatched size is a safe no-op");
    mem.unmap(p + gran, 2u * gran);
    mem.unmap(p + gran, 2u * gran);  // double unmap no-op
    check(tqllm_cuda::dev_bytes() == base_bytes + gran, "VMM unmap releases exact dev_bytes() and is idempotent");

    // Grow -> verify -> shrink -> regrow cycles (gated on straddle_ok so unmapped VA is never touched).
    bool grow_ok = straddle_ok && probe.verify(p, u32_per_gran, 0x11223344u);
    for (int cyc = 0; cyc < 4 && grow_ok; ++cyc) {
        const uint32_t seed = 0x55000000u + uint32_t(cyc * 0x10101u);
        grow_ok = mem.map(p + gran, gran, tqllm::KvTier::device) && probe.fill_and_verify(p + gran, u32_per_gran, seed);
        mem.unmap(p + gran, gran);
    }
    check(grow_ok && tqllm_cuda::dev_bytes() == base_bytes + gran,
          "VMM grow/verify/shrink/regrow cycles pass cleanly");

    // Unreserve + double-unreserve idempotency, plus exclusive-GPU physical VRAM reclamation on unmap & unreserve.
    mem.unreserve(va, 4u * gran);
    mem.unreserve(va, 4u * gran);
    check(tqllm_cuda::dev_bytes() == base_bytes, "VMM unreserve frees remaining granules and is idempotent");

    if (!integrated) {
        size_t f0 = 0, f1 = 0, f2 = 0, f3 = 0, total_b = 0;
        const bool ok0 = hipMemGetInfo(&f0, &total_b) == hipSuccess;
        void * va_r = mem.reserve(32u * gran);
        auto * pr = static_cast<char *>(va_r);
        const bool ok_m = va_r && mem.map(pr, 16u * gran, tqllm::KvTier::device) &&
                          mem.map(pr + 16u * gran, 16u * gran, tqllm::KvTier::device);
        const bool ok1 = hipMemGetInfo(&f1, &total_b) == hipSuccess;
        mem.unmap(pr, 16u * gran);
        const bool ok2 = hipMemGetInfo(&f2, &total_b) == hipSuccess;
        mem.unreserve(va_r, 32u * gran);
        const bool ok3 = hipMemGetInfo(&f3, &total_b) == hipSuccess;
        const size_t min_half = 14u * gran;
        check(tqllm_cuda::dev_bytes() == base_bytes && ok0 && ok_m && ok1 && ok2 && ok3 &&
                  f0 >= f1 + 2u * min_half && f2 >= f1 + min_half && f3 >= f2 + min_half,
              "VMM physical VRAM reclaims on both unmap() and unreserve() (RUN_SERIAL)");
    }
}

void test_phys_alias_and_multigranule(tqllm::KvMemory & mem, const VmmProbe & probe, size_t gran, size_t base_bytes) {
    const size_t u32_per_gran = gran / sizeof(uint32_t);
    void * va_a = mem.reserve(2u * gran);
    void * va_b = mem.reserve(2u * gran);
    void * ph_a = mem.phys_alloc(gran);
    void * ph_b = mem.phys_alloc(gran);
    void * ph_2g = mem.phys_alloc(2u * gran);
    check(va_a && va_b && ph_a && ph_b && ph_2g && tqllm_cuda::dev_bytes() == base_bytes + 4u * gran,
          "VMM phys_alloc allocates and counts single- and multi-granule handles");
    if (va_a && va_b && ph_a && ph_b && ph_2g) {
        const bool alias_ok = mem.map_phys(va_a, ph_a) && mem.map_phys(va_b, ph_a) &&
                              probe.fill(va_a, u32_per_gran, 0xCAFEBABEu) &&
                              probe.verify(va_b, u32_per_gran, 0xCAFEBABEu);
        check(alias_ok, "VMM map_phys dual-VA aliasing observes writes immediately");
        mem.unmap(va_b, gran);

        // Multi-granule (2G) map_phys + boundary-straddling verify + unmap.
        const bool mg_ok = mem.map_phys(va_b, ph_2g) && probe.fill_and_verify(va_b, 2u * u32_per_gran, 0x87654321u);
        mem.unmap(va_b, 2u * gran);
        check(mg_ok, "VMM multi-granule (2G) phys_alloc + map_phys + unmap works cleanly");

        // 20x same-VA A<->B remap anti-stale-TLB check.
        auto * pa = static_cast<char *>(va_a);
        bool remap_ok = alias_ok && mem.map_phys(pa + gran, ph_b) &&
                        probe.fill_and_verify(pa + gran, u32_per_gran, 0xDEADBEEFu);
        mem.unmap(pa + gran, gran);
        for (int i = 0; i < 20 && remap_ok; ++i) {
            mem.unmap(pa, gran);
            void * target = (i & 1) ? ph_a : ph_b;
            const uint32_t expected = (i & 1) ? 0xCAFEBABEu : 0xDEADBEEFu;
            remap_ok = mem.map_phys(pa, target) && probe.verify(pa, u32_per_gran, expected);
        }
        check(remap_ok, "VMM 20x same-VA A<->B handle remap sees zero stale TLB reads");
    }
    mem.unreserve(va_b, 2u * gran);
    mem.unreserve(va_a, 2u * gran);
    mem.phys_free(ph_2g);
    mem.phys_free(ph_b);
    mem.phys_free(ph_a);
    check(tqllm_cuda::dev_bytes() == base_bytes, "VMM phys_free + unreserve returns dev_bytes() to baseline");
}

void test_kv_pool_staged_and_split(tqllm::KvMemory & mem, hipStream_t stream, size_t gran, size_t base_bytes) {
    // A) Real KvPool staged = true with 4 layers (exercises cross-layer parity aliasing l=0,2 and l=1,3),
    //    overwriting the relocated ring granule before stage_truncate(0) to prove genuine host restore.
    const size_t row_b = 1024u;
    const int64_t rows_per_g = int64_t(gran / row_b);
    const tqllm::KvGeometry geo{/*layers=*/4, /*key_row=*/row_b, /*value_row=*/row_b,
                                /*page=*/rows_per_g * 4, /*device_rows=*/rows_per_g, /*staged=*/true};
    {
        tqllm::KvPool pool(mem, geo, /*device_pages=*/1, /*host_pages=*/0);
        check(pool.staged() && tqllm_cuda::dev_bytes() == base_bytes + pool.bytes(tqllm::KvTier::device),
              "KvPool 4-layer staged mode initializes via HIP VMM and accounts dev_bytes()");

        std::vector<uint8_t> r0(row_b), r2(row_b), r3(row_b), poison(row_b, 0xEEu);
        std::vector<uint8_t> got0(row_b, 0), got2(row_b, 0), got3(row_b, 0);
        for (size_t i = 0; i < row_b; ++i) {
            r0[i] = uint8_t((i * 17u + 3u) & 0xffu);
            r2[i] = uint8_t((i * 23u + 5u) & 0xffu);
            r3[i] = uint8_t((i * 31u + 9u) & 0xffu);
        }
        auto * k0 = static_cast<char *>(pool.page_ptr(tqllm::KvTier::device, 0, true, 0));
        auto * k2 = static_cast<char *>(pool.page_ptr(tqllm::KvTier::device, 2, true, 0));
        auto * v3 = static_cast<char *>(pool.page_ptr(tqllm::KvTier::device, 3, false, 0));
        bool st_ok = k0 && k2 && v3 &&
                     hipMemcpyAsync(k0, r0.data(), row_b, hipMemcpyHostToDevice, stream) == hipSuccess &&
                     hipMemcpyAsync(k2, r2.data(), row_b, hipMemcpyHostToDevice, stream) == hipSuccess &&
                     hipMemcpyAsync(v3, r3.data(), row_b, hipMemcpyHostToDevice, stream) == hipSuccess &&
                     hipStreamSynchronize(stream) == hipSuccess;

        // Evict granule 0 to host (device ring granule moves to granule 2, granule 0 aliases shared parity staging).
        st_ok = st_ok && pool.stage_ensure(rows_per_g * 2, rows_per_g * 2 + 16) && pool.evictions() >= 2;
        const auto * h_k0 = static_cast<const char *>(pool.host_copy(0, true));
        const auto * h_k2 = static_cast<const char *>(pool.host_copy(2, true));
        const auto * h_v3 = static_cast<const char *>(pool.host_copy(3, false));
        st_ok = st_ok && h_k0 && h_k2 && h_v3 &&
                std::memcmp(h_k0, r0.data(), row_b) == 0 &&
                std::memcmp(h_k2, r2.data(), row_b) == 0 &&
                std::memcmp(h_v3, r3.data(), row_b) == 0;

        // Overwrite the relocated ring granules at granule 2 with 0xEE so stage_truncate(0) MUST restore from host.
        const size_t g2_off = size_t(rows_per_g * 2) * row_b;
        st_ok = st_ok &&
                hipMemcpyAsync(k0 + g2_off, poison.data(), row_b, hipMemcpyHostToDevice, stream) == hipSuccess &&
                hipMemcpyAsync(k2 + g2_off, poison.data(), row_b, hipMemcpyHostToDevice, stream) == hipSuccess &&
                hipMemcpyAsync(v3 + g2_off, poison.data(), row_b, hipMemcpyHostToDevice, stream) == hipSuccess &&
                hipStreamSynchronize(stream) == hipSuccess;

        // Verify cross-layer parity aliasing (layer 0 and layer 2 share staging[0][0] at granule 0).
        std::vector<uint8_t> alias_got(row_b, 0);
        st_ok = st_ok &&
                hipMemcpyAsync(k0, h_k0, row_b, hipMemcpyHostToDevice, stream) == hipSuccess &&
                hipMemcpyAsync(alias_got.data(), k2, row_b, hipMemcpyDeviceToHost, stream) == hipSuccess &&
                hipStreamSynchronize(stream) == hipSuccess && alias_got == r0;

        // Truncate back to pos 0: restores evicted granule 0 from host over the poisoned ring granules.
        pool.stage_truncate(0);
        st_ok = st_ok && pool.staged_bytes(true) == 0 &&
                hipMemcpyAsync(got0.data(), k0, row_b, hipMemcpyDeviceToHost, stream) == hipSuccess &&
                hipMemcpyAsync(got2.data(), k2, row_b, hipMemcpyDeviceToHost, stream) == hipSuccess &&
                hipMemcpyAsync(got3.data(), v3, row_b, hipMemcpyDeviceToHost, stream) == hipSuccess &&
                hipStreamSynchronize(stream) == hipSuccess &&
                got0 == r0 && got2 == r2 && got3 == r3;
        check(st_ok, "KvPool 4-layer staged eviction + parity aliasing + poisoned-ring truncate restore bit-exact");
    }
    check(tqllm_cuda::dev_bytes() == base_bytes, "KvPool staged teardown returns dev_bytes() to baseline");

    // B) Non-staged split KvPool (device_rows >= 0, staged = false) must fail closed on host tail and roll back
    //    partially mapped device head granules cleanly with exact dev_bytes().
    const tqllm::KvGeometry split_geo{/*layers=*/2, /*key_row=*/row_b, /*value_row=*/row_b,
                                      /*page=*/rows_per_g * 2, /*device_rows=*/rows_per_g, /*staged=*/false};
    bool split_threw = false;
    try {
        tqllm::KvPool pool(mem, split_geo, /*device_pages=*/1, /*host_pages=*/0);
    } catch (const std::runtime_error &) {
        split_threw = true;
    }
    check(split_threw && hipGetLastError() == hipSuccess && tqllm_cuda::dev_bytes() == base_bytes,
          "KvPool non-staged host-tail fails closed and rolls back partial device mappings");
}

void test_graph_and_sibling_capture(tqllm::KvMemory & mem, const VmmProbe & probe, hipStream_t stream,
                                    size_t gran, size_t base_bytes) {
    // A) HIP Graph capture & replay across upper-granule VMM grow and shrink.
    {
        void * va = mem.reserve(2u * gran);
        auto * p = static_cast<char *>(va);
        bool g_ok = va && mem.map(p, gran, tqllm::KvTier::device) && probe.fill(p, 1024u, 0x100u);
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        if (g_ok) {
            g_ok = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess;
            if (g_ok) {
                k_vmm_add_u32<<<4, 256, 0, stream>>>(reinterpret_cast<uint32_t *>(p), 1024u, 7u);
                g_ok = hipStreamEndCapture(stream, &graph) == hipSuccess && graph != nullptr;
            }
            if (g_ok) g_ok = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess && exec != nullptr;
            if (g_ok) {
                g_ok = mem.map(p + gran, gran, tqllm::KvTier::device) &&
                       hipGraphLaunch(exec, stream) == hipSuccess &&
                       probe.fill_and_verify(p + gran, 1024u, 0x777u);
                mem.unmap(p + gran, gran);
                g_ok = g_ok && hipGraphLaunch(exec, stream) == hipSuccess && hipStreamSynchronize(stream) == hipSuccess;
                uint32_t first = 0;
                g_ok = g_ok && hipMemcpy(&first, p, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
                       first == (0x100u + 14u);
            }
        }
        if (exec) (void) hipGraphExecDestroy(exec);
        if (graph) (void) hipGraphDestroy(graph);
        mem.unreserve(va, 2u * gran);
        check(g_ok && tqllm_cuda::dev_bytes() == base_bytes,
              "VMM HIP graph replay succeeds across upper-granule grow and shrink");
    }

    // B) Teardown (unmap, phys_free, unreserve) during an active sibling-stream capture (both ThreadLocal
    //    and Global) must preserve the sibling capture AND drain in-flight work on other streams.
    for (int mi = 0; mi < 2; ++mi) {
        const hipStreamCaptureMode mode = (mi == 0) ? hipStreamCaptureModeThreadLocal : hipStreamCaptureModeGlobal;
        bool ok = false;
        {
            ScopedStream cap_st, work_st;
            tqllm_cuda::DevBuf d_cap(4096u);
            uint32_t * h_flag = nullptr;
            ok = hipStreamCreateWithFlags(&cap_st.s, hipStreamNonBlocking) == hipSuccess &&
                 hipStreamCreateWithFlags(&work_st.s, hipStreamNonBlocking) == hipSuccess &&
                 hipHostMalloc(&h_flag, 4096u, hipHostMallocDefault) == hipSuccess && h_flag != nullptr;
            uint32_t init = 40u;
            ok = ok && hipMemcpy(d_cap.p, &init, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess;

            void * va_unmap = mem.reserve(gran);
            void * va_unres = mem.reserve(gran);
            void * ph = mem.phys_alloc(gran);
            ok = ok && va_unmap && va_unres && ph &&
                 mem.map_phys(va_unmap, ph) && mem.map(va_unres, gran, tqllm::KvTier::device);

            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            bool cap_started = false;
            if (ok) {
                *h_flag = 0u;
                k_vmm_busy_write<<<512, 256, 0, work_st.s>>>(
                    static_cast<uint32_t *>(va_unres), gran / sizeof(uint32_t), 40000, h_flag);
                cap_started = hipStreamBeginCapture(cap_st.s, mode) == hipSuccess;
                ok = cap_started;
            }
            if (ok) {
                k_vmm_add_u32<<<1, 32, 0, cap_st.s>>>(d_cap.as<uint32_t>(), 1u, 2u);
                mem.unmap(va_unmap, gran);
                mem.phys_free(ph);
                ph = nullptr;
                mem.unreserve(va_unres, gran);
                va_unres = nullptr;
                // Drain inside unreserve() must have completed work_st's busy kernel before unmapping va_unres!
                ok = (*static_cast<const volatile uint32_t *>(h_flag) == 1u);
                hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
                ok = ok && hipStreamIsCapturing(cap_st.s, &cst) == hipSuccess && cst == hipStreamCaptureStatusActive;
            }
            if (cap_started) {
                const hipError_t ee = hipStreamEndCapture(cap_st.s, &graph);
                ok = ok && ee == hipSuccess && graph != nullptr;
            }
            if (ok) {
                ok = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess && exec != nullptr &&
                     hipGraphLaunch(exec, cap_st.s) == hipSuccess && hipStreamSynchronize(cap_st.s) == hipSuccess;
                uint32_t out = 0;
                ok = ok && hipMemcpy(&out, d_cap.p, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess && out == 42u;
            }
            if (exec) (void) hipGraphExecDestroy(exec);
            if (graph) (void) hipGraphDestroy(graph);
            if (va_unres) mem.unreserve(va_unres, gran);
            if (va_unmap) mem.unreserve(va_unmap, gran);
            if (ph) mem.phys_free(ph);
            if (h_flag) (void) hipHostFree(h_flag);
        }
        check(ok && hipGetLastError() == hipSuccess && tqllm_cuda::dev_bytes() == base_bytes,
              mi == 0 ? "VMM unmap/phys_free/unreserve drains work & preserves sibling ThreadLocal capture"
                      : "VMM unmap/phys_free/unreserve drains work & preserves sibling Global capture");
    }
}

void test_oversized_interleave_destroyed_and_mt(tqllm::KvMemory & mem, const VmmProbe & probe,
                                                size_t gran, size_t base_bytes) {
    // A) Oversized allocation rejection + interleave with hipMalloc/hipFree.
    {
        const size_t huge = ((size_t(1) << 40) / gran) * gran;  // ~1 TiB aligned
        void * bad_ph = mem.phys_alloc(huge);
        check(bad_ph == nullptr && hipGetLastError() == hipSuccess && tqllm_cuda::dev_bytes() == base_bytes,
              "VMM oversized allocation rejection returns nullptr with clean HIP error and exact dev_bytes()");

        void * va = mem.reserve(2u * gran);
        auto * p = static_cast<char *>(va);
        bool inter_ok = va != nullptr;
        for (int i = 0; i < 4 && inter_ok; ++i) {
            void * tmp = nullptr;
            inter_ok = hipMalloc(&tmp, size_t(1) << 20) == hipSuccess &&
                       mem.map(p, gran, tqllm::KvTier::device) &&
                       probe.fill_and_verify(p, 2048u, 0xA000u + uint32_t(i));
            mem.unmap(p, gran);
            if (tmp && hipFree(tmp) != hipSuccess) inter_ok = false;
        }
        mem.unreserve(va, 2u * gran);
        check(inter_ok && tqllm_cuda::dev_bytes() == base_bytes,
              "VMM interleave with hipMalloc/hipFree stays healthy after oversized rejection");
    }

    // B) Teardown past a destroyed stream (with real queued kernel work + unconditional stream destroy + post-check).
    {
        hipStream_t temp_st = nullptr;
        const bool created = hipStreamCreateWithFlags(&temp_st, hipStreamNonBlocking) == hipSuccess;
        bool ds_ok = created;
        if (created) {
            auto temp_mem = tqllm::make_kv_memory(temp_st);
            void * va = temp_mem ? temp_mem->reserve(gran) : nullptr;
            ds_ok = va && temp_mem->map(va, gran, tqllm::KvTier::device) &&
                    tqllm_cuda::dev_bytes() == base_bytes + gran;
            if (ds_ok) {
                k_vmm_fill_u32<<<256, 256, 0, temp_st>>>(static_cast<uint32_t *>(va), 65536u, 0x4242u);
                ds_ok = hipGetLastError() == hipSuccess;
            }
            const bool destroyed = hipStreamDestroy(temp_st) == hipSuccess;
            ds_ok = ds_ok && destroyed;
            // temp_mem destructor unreserves via capture-safe device drain, never touching destroyed temp_st.
        }
        // Verify GPU remains healthy after destroyed-stream teardown.
        void * check_va = mem.reserve(gran);
        const bool post_ok = check_va && mem.map(check_va, gran, tqllm::KvTier::device) &&
                             probe.fill_and_verify(check_va, 1024u, 0x9999u);
        mem.unreserve(check_va, gran);
        check(ds_ok && post_ok && hipGetLastError() == hipSuccess && tqllm_cuda::dev_bytes() == base_bytes,
              "VMM destructor unreserves cleanly past a destroyed stream with queued work");
    }

    // C) Multi-threaded concurrent reserve/map/unmap/unreserve and phys_alloc/map_phys/phys_free stress.
    {
        constexpr int kThreads = 4;
        std::atomic<bool> mt_ok{true};
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int tid = 0; tid < kThreads; ++tid) {
            threads.emplace_back([&, tid]() {
                for (int it = 0; it < 4 && mt_ok.load(std::memory_order_relaxed); ++it) {
                    void * va = mem.reserve(2u * gran);
                    void * ph = mem.phys_alloc(gran);
                    if (!va || !ph) {
                        mt_ok.store(false, std::memory_order_relaxed);
                        if (va) mem.unreserve(va, 2u * gran);
                        if (ph) mem.phys_free(ph);
                        break;
                    }
                    auto * p = static_cast<char *>(va);
                    const bool ok = mem.map(p, gran, tqllm::KvTier::device) && mem.map_phys(p + gran, ph);
                    if (!ok) mt_ok.store(false, std::memory_order_relaxed);
                    mem.unmap(p + gran, gran);
                    mem.unmap(p, gran);
                    mem.unreserve(va, 2u * gran);
                    mem.phys_free(ph);
                }
            });
        }
        for (auto & th : threads) th.join();
        check(mt_ok.load() && hipGetLastError() == hipSuccess && tqllm_cuda::dev_bytes() == base_bytes,
              "VMM multi-threaded concurrent reserve/map/phys/unmap/unreserve stays race- and leak-free");
    }
}

}  // namespace

int main() {
    int count = 0;
    const hipError_t e = hipGetDeviceCount(&count);
    if (e == hipErrorNoDevice || (e == hipSuccess && count < 1)) {
        (void) hipGetLastError();
        std::puts("SKIP: no HIP device available");
        return 77;
    }
    if (e != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipGetDeviceCount: %s\n", hipGetErrorString(e));
        return 1;
    }

    int chosen = -1;
    for (int d = 0; d < count; ++d) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, d) != hipSuccess) return 1;
        if (prop.warpSize == 32 && tqllm::hip_is_wave32_rdna_arch(prop.gcnArchName)) {
            chosen = d;
            break;
        }
    }
    if (chosen < 0) {
        std::puts("SKIP: no wave32 RDNA3/RDNA4 HIP device available");
        return 77;
    }
    if (hipSetDevice(chosen) != hipSuccess) return 1;

    int integ = 0;
    (void) hipDeviceGetAttribute(&integ, hipDeviceAttributeIntegrated, chosen);
    const bool integrated = (integ != 0);

    try {
        ScopedStream stream;
        if (hipStreamCreateWithFlags(&stream.s, hipStreamNonBlocking) != hipSuccess) return 1;
        auto mem = tqllm::make_kv_memory(stream.s);
        if (!mem || mem->granule() == 0) {
            std::puts("SKIP: HIP device does not support VMM");
            return 77;
        }

        const size_t gran = mem->granule();
        tqllm_cuda::DevBuf d_err(sizeof(int));
        const VmmProbe probe{stream.s, d_err.as<int>()};
        const size_t base_bytes = tqllm_cuda::dev_bytes();

        test_reserve_map_reclaim(*mem, probe, gran, base_bytes, integrated);
        test_phys_alias_and_multigranule(*mem, probe, gran, base_bytes);
        test_kv_pool_staged_and_split(*mem, stream.s, gran, base_bytes);
        test_graph_and_sibling_capture(*mem, probe, stream.s, gran, base_bytes);
        test_oversized_interleave_destroyed_and_mt(*mem, probe, gran, base_bytes);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: unhandled exception: %s\n", ex.what());
        return 1;
    }

    if (g_fails) {
        std::fprintf(stderr, "kv_vmm_hip: %d failure(s)\n", g_fails);
        return 1;
    }
    std::puts("kv_vmm_hip: ok");
    return 0;
}
