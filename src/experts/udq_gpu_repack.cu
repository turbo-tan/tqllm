#include "udq_gpu_repack.cuh"
#include "core/pinned_host_cuda.hpp"
#include <cstdint>
#include <limits>

namespace tqllm_cuda {
namespace {

__device__ __forceinline__ int64_t tiled_quad_idx4(int k, int half, int sbr, int quads_u4) {
    const int r = k / sbr;
    const int sb = k - r * sbr;
    const int64_t q = int64_t(2 * sb + half);
    return ((int64_t(r >> 4) * int64_t(2 * sbr) + q) * 16 + (r & 15)) * int64_t(quads_u4);
}

__device__ __forceinline__ void split_scalar(const char * raw_ptr, char * data_base, char * aux_ptr,
                                             int b0, int n, bool iq1s, bool tiled, int sbr, int tid) {
    const int data_b = iq1s ? 32 : 64;
    const int aux_b = iq1s ? 20 : 4;
    const int raw_b = iq1s ? 50 : 66;
    const int quad_b = data_b / 2;  // 16 B (IQ1_S) or 32 B (IQ2_XXS): one 4-block tile quad
    char * data_ptr = data_base + size_t(b0) * size_t(data_b);
    const bool aligned2 = (((reinterpret_cast<uintptr_t>(raw_ptr) |
                             reinterpret_cast<uintptr_t>(data_base) |
                             reinterpret_cast<uintptr_t>(aux_ptr)) & 1u) == 0u);
    if (aligned2) {
        const int codes16 = data_b / 2;
        const int quad16 = quad_b / 2;
        const int rec16 = aux_b / 2;
        const int raw16 = raw_b / 2;
        for (int k = tid; k < n; k += 256) {
            const auto * s = reinterpret_cast<const uint16_t *>(raw_ptr) + size_t(k) * size_t(raw16);
            auto * r = reinterpret_cast<uint16_t *>(aux_ptr) + size_t(k) * size_t(rec16);
            r[0] = s[0];
            if (tiled) {
                const int gk = b0 + k;
                const int64_t o0 = tiled_quad_idx4(gk, 0, sbr, quad_b / 16) * 8;  // in uint16_t units
                const int64_t o1 = tiled_quad_idx4(gk, 1, sbr, quad_b / 16) * 8;
                auto * w0 = reinterpret_cast<uint16_t *>(data_base) + o0;
                auto * w1 = reinterpret_cast<uint16_t *>(data_base) + o1;
                for (int j = 0; j < quad16; ++j) w0[j] = s[1 + j];
                for (int j = 0; j < quad16; ++j) w1[j] = s[1 + quad16 + j];
            } else {
                auto * w = reinterpret_cast<uint16_t *>(data_ptr) + size_t(k) * size_t(codes16);
                for (int j = 0; j < codes16; ++j) w[j] = s[1 + j];
            }
            if (iq1s) {
                for (int j = 0; j < 8; ++j) r[1 + j] = s[17 + j];
            }
            r[rec16 - 1] = 0;
        }
        return;
    }
    for (int k = tid; k < n; k += 256) {
        const auto * s = reinterpret_cast<const uint8_t *>(raw_ptr) + size_t(k) * size_t(raw_b);
        auto * r = reinterpret_cast<uint8_t *>(aux_ptr) + size_t(k) * size_t(aux_b);
        r[0] = s[0];
        r[1] = s[1];
        if (tiled) {
            const int gk = b0 + k;
            auto * w0 = reinterpret_cast<uint8_t *>(data_base) + tiled_quad_idx4(gk, 0, sbr, quad_b / 16) * 16;
            auto * w1 = reinterpret_cast<uint8_t *>(data_base) + tiled_quad_idx4(gk, 1, sbr, quad_b / 16) * 16;
            for (int j = 0; j < quad_b; ++j) w0[j] = s[2 + j];
            for (int j = 0; j < quad_b; ++j) w1[j] = s[2 + quad_b + j];
        } else {
            auto * w = reinterpret_cast<uint8_t *>(data_ptr) + size_t(k) * size_t(data_b);
            for (int j = 0; j < data_b; ++j) w[j] = s[2 + j];
        }
        if (iq1s) {
            for (int j = 0; j < 16; ++j) r[2 + j] = s[34 + j];
            r[18] = 0;
            r[19] = 0;
        } else {
            r[2] = 0;
            r[3] = 0;
        }
    }
}

__device__ __forceinline__ void split_iq1s_128(const char * raw_ptr, char * data_base, char * aux_ptr,
                                               int b0, bool tiled, int sbr,
                                               uint4 * sraw4, uint4 * sdata4, uint4 * saux4, int tid) {
    const auto * graw4 = reinterpret_cast<const uint4 *>(raw_ptr);
    auto * gdata4 = reinterpret_cast<uint4 *>(data_base + size_t(b0) * 32u);
    auto * gaux4 = reinterpret_cast<uint4 *>(aux_ptr);
    for (int i = tid; i < 400; i += 256) sraw4[i] = graw4[i];
    __syncthreads();
    if (tid < 128) {
        const auto * s = reinterpret_cast<const uint16_t *>(sraw4) + tid * 25;
        auto * w = reinterpret_cast<uint16_t *>(sdata4) + tid * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) w[j] = s[1 + j];
    } else {
        const int k = tid - 128;
        const auto * s = reinterpret_cast<const uint16_t *>(sraw4) + k * 25;
        auto * r = reinterpret_cast<uint16_t *>(saux4) + k * 10;
        r[0] = s[0];
        #pragma unroll
        for (int j = 0; j < 8; ++j) r[1 + j] = s[17 + j];
        r[9] = 0;
    }
    __syncthreads();
    if (tiled) {
        const int64_t idx4 = tiled_quad_idx4(b0 + (tid >> 1), tid & 1, sbr, 1);
        reinterpret_cast<uint4 *>(data_base)[idx4] = sdata4[tid];
    } else {
        gdata4[tid] = sdata4[tid];
    }
    if (tid < 160) gaux4[tid] = saux4[tid];
}

__global__ void __launch_bounds__(256) k_split_iq1s(UdqSplitJob job) {
    const UdqSplitPlane p = job.plane[blockIdx.y];
    const int b0 = blockIdx.x * 128;
    if (b0 >= p.blocks) return;
    const int n = min(128, p.blocks - b0);
    const int tid = threadIdx.x;
    const char * raw_ptr = p.raw + size_t(b0) * 50u;
    char * aux_ptr = p.aux + size_t(b0) * 20u;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(raw_ptr) |
                              reinterpret_cast<uintptr_t>(p.data) |
                              reinterpret_cast<uintptr_t>(aux_ptr)) & 15u) == 0u);
    __shared__ uint4 sraw4[400];
    __shared__ uint4 sdata4[256];
    __shared__ uint4 saux4[160];
    if (n == 128 && aligned16) {
        split_iq1s_128(raw_ptr, p.data, aux_ptr, b0, p.tiled, p.sbr, sraw4, sdata4, saux4, tid);
        return;
    }
    split_scalar(raw_ptr, p.data, aux_ptr, b0, n, true, p.tiled, p.sbr, tid);
}

__global__ void __launch_bounds__(256) k_split_mixed(UdqSplitJob job) {
    const UdqSplitPlane p = job.plane[blockIdx.y];
    const int b0 = blockIdx.x * 128;
    if (b0 >= p.blocks) return;
    const int n = min(128, p.blocks - b0);
    const int tid = threadIdx.x;
    const bool iq1s = (p.kind == kUdqGpuRepackIq1S);
    const size_t raw_b = iq1s ? 50u : 66u;
    const size_t aux_b = iq1s ? 20u : 4u;
    const char * raw_ptr = p.raw + size_t(b0) * raw_b;
    char * aux_ptr = p.aux + size_t(b0) * aux_b;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(raw_ptr) |
                              reinterpret_cast<uintptr_t>(p.data) |
                              reinterpret_cast<uintptr_t>(aux_ptr)) & 15u) == 0u);
    __shared__ uint4 sraw4[528];
    __shared__ union {
        struct { uint4 d[256]; uint4 a[160]; } iq1;
        struct { uint4 d[512]; uint4 a[32]; } iq2;
    } sout;

    if (n == 128 && aligned16) {
        if (iq1s) {
            split_iq1s_128(raw_ptr, p.data, aux_ptr, b0, p.tiled, p.sbr, sraw4, sout.iq1.d, sout.iq1.a, tid);
        } else {
            const auto * graw4 = reinterpret_cast<const uint4 *>(raw_ptr);
            auto * gdata4 = reinterpret_cast<uint4 *>(p.data + size_t(b0) * 64u);
            auto * gaux4 = reinterpret_cast<uint4 *>(aux_ptr);
            for (int i = tid; i < 528; i += 256) sraw4[i] = graw4[i];
            __syncthreads();
            const int k = tid >> 1;
            const int half = tid & 1;
            const auto * s = reinterpret_cast<const uint16_t *>(sraw4) + k * 33;
            auto * w = reinterpret_cast<uint16_t *>(sout.iq2.d) + k * 32 + half * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) w[j] = s[1 + half * 16 + j];
            if (!half) {
                auto * r = reinterpret_cast<uint16_t *>(sout.iq2.a) + k * 2;
                r[0] = s[0];
                r[1] = 0;
            }
            __syncthreads();
            if (p.tiled) {
                auto * base4 = reinterpret_cast<uint4 *>(p.data);
                const int64_t idx0 = tiled_quad_idx4(b0 + (tid >> 2), (tid >> 1) & 1, p.sbr, 2) + (tid & 1);
                const int u1 = tid + 256;
                const int64_t idx1 = tiled_quad_idx4(b0 + (u1 >> 2), (u1 >> 1) & 1, p.sbr, 2) + (u1 & 1);
                base4[idx0] = sout.iq2.d[tid];
                base4[idx1] = sout.iq2.d[u1];
            } else {
                gdata4[tid] = sout.iq2.d[tid];
                gdata4[tid + 256] = sout.iq2.d[tid + 256];
            }
            if (tid < 32) gaux4[tid] = sout.iq2.a[tid];
        }
        return;
    }
    split_scalar(raw_ptr, p.data, aux_ptr, b0, n, iq1s, p.tiled, p.sbr, tid);
}

}  // namespace

cudaError_t udq_gpu_split(UdqSplitJob job, cudaStream_t stream) {
    int max_blocks = 0;
    bool all_iq1s = true;
    for (int p = 0; p < 3; ++p) {
        const auto & pl = job.plane[p];
        if (pl.blocks < 0) return cudaErrorInvalidValue;
        if (pl.blocks == 0) continue;
        if ((pl.kind != kUdqGpuRepackIq1S && pl.kind != kUdqGpuRepackIq2Xxs) ||
            !pl.raw || !pl.data || !pl.aux ||
            (pl.tiled && (pl.sbr <= 0 || (pl.blocks % (16 * pl.sbr)) != 0))) {
            return cudaErrorInvalidValue;
        }
        if (pl.kind != kUdqGpuRepackIq1S) all_iq1s = false;
        if (pl.blocks > max_blocks) max_blocks = pl.blocks;
    }
    if (max_blocks == 0) return cudaSuccess;
    const dim3 grid(unsigned((max_blocks + 127) / 128), 3u);
    if (all_iq1s) k_split_iq1s<<<grid, 256, 0, stream>>>(job);
    else k_split_mixed<<<grid, 256, 0, stream>>>(job);
    return cudaGetLastError();
}

bool udq_gpu_repack_plane_sizes(int kind, int rows, int cols, size_t stride, size_t aux_stride,
                                int & blocks, size_t & raw_bytes) {
    const size_t rb = kind == kUdqGpuRepackIq1S ? 50u : kind == kUdqGpuRepackIq2Xxs ? 66u : 0u;
    const size_t db = kind == kUdqGpuRepackIq1S ? 32u : kind == kUdqGpuRepackIq2Xxs ? 64u : 0u;
    const size_t ab = kind == kUdqGpuRepackIq1S ? 20u : kind == kUdqGpuRepackIq2Xxs ? 4u : 0u;
    if (!rb || rows <= 0 || cols <= 0 || (cols % 256) != 0) return false;
    const int64_t nb = int64_t(rows) * int64_t(cols) / 256;
    if (nb <= 0 || nb > std::numeric_limits<int>::max()) return false;
    if (stride != size_t(nb) * db || aux_stride != size_t(nb) * ab) return false;
    blocks = int(nb);
    raw_bytes = size_t(nb) * rb;
    return true;
}

bool UdqGpuRepackBuffer::ensure(size_t need, cudaStream_t up, cudaError_t & sync_err) {
    sync_err = cudaSuccess;
    if (!need) return false;
    if (!split_stream) {
        if (cudaStreamCreateWithFlags(&split_stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    for (int h = 0; h < 2; ++h) {
        if (!copied[h] && cudaEventCreateWithFlags(&copied[h], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (!split_done[h] && cudaEventCreateWithFlags(&split_done[h], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (host_bytes < need || dev_bytes < need) {
        if (up) {
            sync_err = cudaStreamSynchronize(up);
            if (sync_err != cudaSuccess) return false;
        }
        sync_err = cudaStreamSynchronize(split_stream);
        if (sync_err != cudaSuccess) return false;
        slot_busy[0] = slot_busy[1] = false;
        if (host_bytes < need) {
            for (int h = 0; h < 2; ++h) {
                if (host[h]) { cudaFreeHost(host[h]); host[h] = nullptr; }
            }
            host_bytes = 0;
            for (int h = 0; h < 2; ++h) {
                if (tqllm::pin_host(reinterpret_cast<void **>(&host[h]), need, true) != cudaSuccess) {
                    for (int j = 0; j < h; ++j) { cudaFreeHost(host[j]); host[j] = nullptr; }
                    return false;
                }
            }
            host_bytes = need;
        }
        if (dev_bytes < need) {
            for (int h = 0; h < 2; ++h) {
                if (dev[h]) { cudaFree(dev[h]); dev[h] = nullptr; }
            }
            dev_bytes = 0;
            for (int h = 0; h < 2; ++h) {
                if (cudaMalloc(reinterpret_cast<void **>(&dev[h]), need) != cudaSuccess) {
                    cudaGetLastError();
                    for (int j = 0; j < h; ++j) { cudaFree(dev[j]); dev[j] = nullptr; }
                    return false;
                }
            }
            dev_bytes = need;
        }
    }
    return true;
}

cudaError_t UdqGpuRepackBuffer::wait_event(cudaEvent_t ev) {
    return (split_stream && ev) ? cudaStreamWaitEvent(split_stream, ev, 0) : cudaSuccess;
}

cudaError_t UdqGpuRepackBuffer::sync_split() noexcept {
    slot_busy[0] = slot_busy[1] = false;
    return split_stream ? cudaStreamSynchronize(split_stream) : cudaSuccess;
}

void UdqGpuRepackBuffer::drain_noexcept() noexcept {
    if (split_stream) cudaStreamSynchronize(split_stream);
    slot_busy[0] = slot_busy[1] = false;
}

void UdqGpuRepackBuffer::destroy() noexcept {
    for (int h = 0; h < 2; ++h) {
        if (copied[h]) { cudaEventDestroy(copied[h]); copied[h] = nullptr; }
        if (split_done[h]) { cudaEventDestroy(split_done[h]); split_done[h] = nullptr; }
        if (dev[h]) { cudaFree(dev[h]); dev[h] = nullptr; }
        if (host[h]) { cudaFreeHost(host[h]); host[h] = nullptr; }
        slot_busy[h] = false;
    }
    host_bytes = dev_bytes = 0;
    if (split_stream) { cudaStreamDestroy(split_stream); split_stream = nullptr; }
}

cudaError_t UdqGpuRepackBuffer::wait_host_slot(int slot_h) {
    return slot_busy[slot_h] ? cudaEventSynchronize(copied[slot_h]) : cudaSuccess;
}

cudaError_t UdqGpuRepackBuffer::submit_slot(int slot_h, size_t bytes, cudaStream_t up, UdqSplitJob job) {
    if (slot_busy[slot_h]) {
        const cudaError_t e = cudaStreamWaitEvent(up, split_done[slot_h], 0);
        if (e != cudaSuccess) return e;
    }
    cudaError_t e = cudaMemcpyAsync(dev[slot_h], host[slot_h], bytes, cudaMemcpyHostToDevice, up);
    if (e != cudaSuccess) return e;
    e = cudaEventRecord(copied[slot_h], up);
    if (e != cudaSuccess) return e;
    e = cudaStreamWaitEvent(split_stream, copied[slot_h], 0);
    if (e != cudaSuccess) return e;
    e = udq_gpu_split(job, split_stream);
    if (e != cudaSuccess) return e;
    e = cudaEventRecord(split_done[slot_h], split_stream);
    if (e != cudaSuccess) return e;
    slot_busy[slot_h] = true;
    return cudaSuccess;
}

cudaError_t UdqGpuRepackBuffer::join_last(size_t count, cudaStream_t up) {
    if (!count) return cudaSuccess;
    return cudaStreamWaitEvent(up, split_done[(count - 1) & 1u], 0);
}

}  // namespace tqllm_cuda
