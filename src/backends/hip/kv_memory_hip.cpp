// AMD ROCm/HIP implementation of KvMemory (make_kv_memory in src/kv/kv_store.hpp).
// Flat and paged tiers work out of the box (granule() == 0); staged host-tail VMM comes in a follow-up PR.
#include "pinned_host_cuda.hpp"
#include "dev_alloc.cuh"
#include "kv_store.hpp"

#include <hip/hip_runtime_api.h>

#include <stdexcept>

namespace tqllm {
namespace {

struct HipKvMemory final : KvMemory {
    hipStream_t stream;
    explicit HipKvMemory(hipStream_t s) : stream(s) {}

    void * device_alloc(size_t n) override {
        void * p = nullptr;
        if (tqllm_cuda::dev_malloc_v(&p, n) != hipSuccess) {
            (void) hipGetLastError();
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
        if (hipMemcpyAsync(dst, src, n, hipMemcpyDefault, stream) != hipSuccess)
            throw std::runtime_error("KV store: page copy failed");
    }
    void sync() override { (void) hipStreamSynchronize(stream); }
};

}  // namespace

std::unique_ptr<KvMemory> make_kv_memory(void * stream) {
    return std::make_unique<HipKvMemory>(static_cast<hipStream_t>(stream));
}

}  // namespace tqllm
