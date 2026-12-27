// The KV cache's device memory must be counted where the memory fit reads it (dev_bytes(), WSL / WDDM): an uncounted
// all-on-GPU KV cache let a 262K context load on a 16 GB 5060 Ti and spill into shared memory during prefill.
#include "dev_alloc.cuh"
#include "kv_store.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

static_assert(!std::is_copy_constructible_v<tqllm_cuda::DevBuf>);
static_assert(!std::is_copy_assignable_v<tqllm_cuda::DevBuf>);
static_assert(std::is_nothrow_move_constructible_v<tqllm_cuda::DevBuf>);
static_assert(std::is_nothrow_move_assignable_v<tqllm_cuda::DevBuf>);
static_assert(std::is_nothrow_destructible_v<tqllm_cuda::DevBuf>);

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char * what) { std::printf("%-62s %s\n", what, ok ? "ok" : "FAIL"); failures += !ok; };
    auto mem = tqllm::make_cuda_kv_memory(nullptr);
    const size_t n = size_t(64) << 20, before = tqllm_cuda::dev_bytes();
    void * p = mem->device_alloc(n);
    check(p != nullptr, "device_alloc of 64 MiB");
    check(tqllm_cuda::dev_bytes() == before + n, "device_alloc is counted in dev_bytes()");
    mem->device_free(p);
    check(tqllm_cuda::dev_bytes() == before, "device_free gives it back");
    void * h = mem->host_alloc(n);
    check(h != nullptr && tqllm_cuda::dev_bytes() == before, "host_alloc is not device memory");
    mem->host_free(h);

    // tqllm_cuda::DevBuf RAII lifecycle and dev_bytes() accounting.
    {
        tqllm_cuda::DevBuf empty;
        tqllm_cuda::DevBuf zero(0);
        check(empty.p == nullptr && empty.bytes == 0, "DevBuf default ctor is empty");
        check(zero.p == nullptr && zero.bytes == 0 && tqllm_cuda::dev_bytes() == before,
              "DevBuf(0) allocates nothing");

        const size_t n1 = size_t(4) << 20;
        const size_t n2 = size_t(2) << 20;
        tqllm_cuda::DevBuf a(n1);
        void * const p1 = a.p;
        const tqllm_cuda::DevBuf & ca = a;
        check(p1 != nullptr && a.bytes == n1 && a.as<int>() == static_cast<int *>(p1) &&
                  ca.as<int>() == static_cast<int *>(p1) &&
                  ca.as<const int>() == static_cast<const int *>(p1),
              "DevBuf(4 MiB) allocates and casts (const and non-const)");
        check(tqllm_cuda::dev_bytes() == before + n1, "DevBuf(4 MiB) counted in dev_bytes()");

        tqllm_cuda::DevBuf b(std::move(a));
        check(b.p == p1 && b.bytes == n1 && a.p == nullptr && a.bytes == 0,
              "DevBuf move ctor transfers ownership");
        check(tqllm_cuda::dev_bytes() == before + n1, "DevBuf move ctor keeps dev_bytes() stable");

        tqllm_cuda::DevBuf c(n2);
        check(c.p != nullptr && tqllm_cuda::dev_bytes() == before + n1 + n2,
              "DevBuf second allocation adds to dev_bytes()");
        c = std::move(b);
        check(c.p == p1 && c.bytes == n1 && b.p == nullptr && b.bytes == 0,
              "DevBuf move assign transfers ownership");
        check(tqllm_cuda::dev_bytes() == before + n1, "DevBuf move assign frees prior allocation");

        tqllm_cuda::DevBuf & self = c;
        c = std::move(self);
        check(c.p == p1 && c.bytes == n1 && tqllm_cuda::dev_bytes() == before + n1,
              "DevBuf self-move assign is a safe no-op");

        c.reset();
        c.reset();
        check(c.p == nullptr && c.bytes == 0 && tqllm_cuda::dev_bytes() == before,
              "DevBuf reset() frees and is idempotent");

        tqllm_cuda::DevBuf scoped(n2);
        check(tqllm_cuda::dev_bytes() == before + n2, "DevBuf scoped allocation counted");
    }
    check(tqllm_cuda::dev_bytes() == before, "DevBuf destructor releases allocation");

    {
        check(cudaGetLastError() == cudaSuccess, "CUDA error state clean before intentional OOM");
        bool threw_oom = false;
        std::string oom_msg;
        try {
            tqllm_cuda::DevBuf huge(size_t(1) << 44);
            (void)huge;
        } catch (const std::runtime_error & e) {
            oom_msg = e.what();
            threw_oom = std::strstr(oom_msg.c_str(), "out of memory") != nullptr;
        }
        (void)cudaGetLastError();
        if (!threw_oom) std::printf("  unexpected OOM exception: '%s'\n", oom_msg.c_str());
        check(threw_oom && tqllm_cuda::dev_bytes() == before,
              "DevBuf failed allocation throws out of memory without leaking count");
        check(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess,
              "CUDA device healthy after failed DevBuf allocation");
        {
            tqllm_cuda::DevBuf recover(4096);
            check(recover.p != nullptr && recover.bytes == 4096 && tqllm_cuda::dev_bytes() == before + 4096,
                  "DevBuf allocation succeeds after OOM recovery");
        }
        check(tqllm_cuda::dev_bytes() == before, "DevBuf recovery allocation released cleanly");
    }

    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::puts("kv_mem_count: ok");
    return 0;
}
