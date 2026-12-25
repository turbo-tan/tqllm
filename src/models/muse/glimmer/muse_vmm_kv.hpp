#pragma once
// Contiguous virtual-address KV plane backed by on-demand CUDA Driver VMM physical chunks (cuMemAddressReserve / cuMemMap).
// Preserves a fixed base pointer across 0 .. 1M+ tokens for zero-indirection FlashAttention-2 and CUDA Graph stability.
#include "dev_alloc.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
namespace muse_detail {

class MuseVmmBuffer {
public:
    // A chat maps its K/V in steps of this many positions, so a short one leaves the rest of the card free
    static constexpr size_t kChunkTokens = 8192;
    void * p = nullptr;
    // physical memory for one chunk; replaced by tests
    static inline CUresult (*map_memory)(CUmemGenericAllocationHandle *, size_t, const CUmemAllocationProp *) =
        [](CUmemGenericAllocationHandle * h, size_t bytes, const CUmemAllocationProp * prop) { return cuMemCreate(h, bytes, prop, 0); };

    MuseVmmBuffer() = default;
    ~MuseVmmBuffer() { release(); }

    MuseVmmBuffer(const MuseVmmBuffer &) = delete;
    MuseVmmBuffer & operator=(const MuseVmmBuffer &) = delete;

    MuseVmmBuffer(MuseVmmBuffer && o) noexcept { move_from(std::move(o)); }
    MuseVmmBuffer & operator=(MuseVmmBuffer && o) noexcept {
        if (this != &o) {
            release();
            move_from(std::move(o));
        }
        return *this;
    }

    template <class T> T * as() const { return static_cast<T *>(p); }

    static size_t align_up(size_t v, size_t a) {
        return a > 0 ? ((v + a - 1u) / a) * a : v;
    }

    static bool vmm_supported(int dev, size_t * out_gran = nullptr) {
        int vmm = 0;
        if (cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
            vmm == 0) {
            return false;
        }
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        size_t gran = 0;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            gran == 0) {
            return false;
        }
        if (out_gran) *out_gran = gran;
        return true;
    }

    void init(int dev, size_t pos_cap, size_t bytes_per_pos, size_t chunk_tokens = kChunkTokens, bool force_eager = false) {
        release();
        dev_ = dev;
        bytes_per_pos_ = bytes_per_pos;
        logical_bytes_ = pos_cap * bytes_per_pos;
        if (logical_bytes_ == 0) return;

        size_t gran = 0;
        if (!force_eager && vmm_supported(dev, &gran) && logical_bytes_ > gran) {
            gran_ = gran;
            reserved_bytes_ = align_up(logical_bytes_, gran_);
            const size_t raw_chunk = std::max<size_t>(chunk_tokens * bytes_per_pos, gran_);
            chunk_bytes_ = std::min(reserved_bytes_, align_up(raw_chunk, gran_));
            CUdeviceptr va = 0;
            if (cuMemAddressReserve(&va, reserved_bytes_, gran_, 0, 0) == CUDA_SUCCESS && va != 0) {
                p = reinterpret_cast<void *>(va);
                use_vmm_ = true;
                mapped_bytes_ = 0;
                return;
            }
        }

        if (tqllm_cuda::dev_malloc(&p, logical_bytes_) != cudaSuccess) {
            throw std::runtime_error("muse: failed to allocate KV plane (" + std::to_string(logical_bytes_) + " B)");
        }
        use_vmm_ = false;
        reserved_bytes_ = logical_bytes_;
        mapped_bytes_ = logical_bytes_;
        chunk_bytes_ = logical_bytes_;
    }

    bool is_vmm() const { return use_vmm_; }
    size_t logical_bytes() const { return logical_bytes_; }
    size_t reserved_bytes() const { return reserved_bytes_; }
    size_t mapped_bytes() const { return mapped_bytes_; }
    size_t chunk_bytes() const { return chunk_bytes_; }
    size_t granule_bytes() const { return gran_; }

    // What ensure_pos(end_pos) would map now
    size_t missing_bytes(size_t end_pos) const {
        if (!use_vmm_ || !p || end_pos == 0) return 0;
        const size_t want = std::min(reserved_bytes_, align_up(std::min(reserved_bytes_, (end_pos + 256u) * bytes_per_pos_), chunk_bytes_));
        return want > mapped_bytes_ ? want - mapped_bytes_ : 0;
    }

    // Ensures physical backing covers positions [0, end_pos) plus 256-token FA2 tile margin.
    // Returns newly mapped physical bytes added during this call.
    size_t ensure_pos(size_t end_pos) {
        const size_t want = mapped_bytes_ + missing_bytes(end_pos);
        if (want == mapped_bytes_) return 0;

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev_;

        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = dev_;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        size_t added = 0;
        while (mapped_bytes_ < want) {
            const size_t step = std::min(chunk_bytes_, reserved_bytes_ - mapped_bytes_);
            CUmemGenericAllocationHandle h{};
            if (map_memory(&h, step, &prop) != CUDA_SUCCESS) {
                throw std::runtime_error("muse: out of memory growing VMM KV cache to " +
                                         std::to_string(end_pos) + " tokens");
            }
            const CUdeviceptr at = reinterpret_cast<CUdeviceptr>(p) + mapped_bytes_;
            if (cuMemMap(at, step, 0, h, 0) != CUDA_SUCCESS) {
                (void) cuMemRelease(h);
                throw std::runtime_error("muse: cuMemMap failed growing VMM KV cache");
            }
            if (cuMemSetAccess(at, step, &access, 1) != CUDA_SUCCESS) {
                (void) cuMemUnmap(at, step);
                (void) cuMemRelease(h);
                throw std::runtime_error("muse: cuMemSetAccess failed growing VMM KV cache");
            }
            chunks_.push_back({at, step, h});
            mapped_bytes_ += step;
            added += step;
            tqllm_cuda::dev_bytes_counter() += step;
        }
        return added;
    }

    // Releases physical chunks beyond keep_pos while preserving the reserved virtual base pointer `p`.
    // Synchronizes `sync_stream` (or the device if null) before unmapping when chunks are actually freed.
    size_t shrink_to_pos(size_t keep_pos, cudaStream_t sync_stream = nullptr) {
        if (!use_vmm_ || !p) return 0;
        const size_t keep_bytes = (keep_pos == 0)
            ? 0u
            : std::min(reserved_bytes_, align_up(std::min(reserved_bytes_, (keep_pos + 256u) * bytes_per_pos_), chunk_bytes_));
        if (mapped_bytes_ <= keep_bytes) return 0;

        int prev_dev = -1;
        const bool switch_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev_);
        if (switch_dev) (void) cudaSetDevice(dev_);
        if (sync_stream) {
            (void) cudaStreamSynchronize(sync_stream);
        } else {
            (void) cudaDeviceSynchronize();
        }

        size_t freed = 0;
        while (!chunks_.empty() && (mapped_bytes_ - chunks_.back().bytes) >= keep_bytes) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            (void) cuMemUnmap(c.at, c.bytes);
            (void) cuMemRelease(c.h);
            mapped_bytes_ -= c.bytes;
            freed += c.bytes;
            tqllm_cuda::dev_bytes_counter() -= c.bytes;
        }
        if (switch_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
        return freed;
    }

    void release() noexcept {
        if (!p) return;
        int prev_dev = -1;
        const bool switch_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev_);
        if (switch_dev) (void) cudaSetDevice(dev_);
        if (use_vmm_) {
            (void) cudaDeviceSynchronize();
            for (auto it = chunks_.rbegin(); it != chunks_.rend(); ++it) {
                (void) cuMemUnmap(it->at, it->bytes);
                (void) cuMemRelease(it->h);
                tqllm_cuda::dev_bytes_counter() -= it->bytes;
            }
            chunks_.clear();
            (void) cuMemAddressFree(reinterpret_cast<CUdeviceptr>(p), reserved_bytes_);
        } else {
            tqllm_cuda::dev_free(p);
        }
        if (switch_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
        p = nullptr;
        logical_bytes_ = 0;
        reserved_bytes_ = 0;
        mapped_bytes_ = 0;
        bytes_per_pos_ = 0;
        chunk_bytes_ = 0;
        gran_ = 0;
        use_vmm_ = false;
    }

private:
    struct Chunk {
        CUdeviceptr at = 0;
        size_t bytes = 0;
        CUmemGenericAllocationHandle h{};
    };

    void move_from(MuseVmmBuffer && o) noexcept {
        p = std::exchange(o.p, nullptr);
        logical_bytes_ = std::exchange(o.logical_bytes_, 0);
        reserved_bytes_ = std::exchange(o.reserved_bytes_, 0);
        mapped_bytes_ = std::exchange(o.mapped_bytes_, 0);
        bytes_per_pos_ = std::exchange(o.bytes_per_pos_, 0);
        chunk_bytes_ = std::exchange(o.chunk_bytes_, 0);
        gran_ = std::exchange(o.gran_, 0);
        dev_ = o.dev_;
        use_vmm_ = std::exchange(o.use_vmm_, false);
        chunks_ = std::move(o.chunks_);
    }

    size_t logical_bytes_ = 0;
    size_t reserved_bytes_ = 0;
    size_t mapped_bytes_ = 0;
    size_t bytes_per_pos_ = 0;
    size_t chunk_bytes_ = 0;
    size_t gran_ = 0;
    int dev_ = 0;
    bool use_vmm_ = false;
    std::vector<Chunk> chunks_;
};

}  // namespace muse_detail
}  // namespace tqllm
