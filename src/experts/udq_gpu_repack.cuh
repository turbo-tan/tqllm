#pragma once
// Device-side raw GGUF -> runtime plane split for UDQ expert formats (IQ1_S, IQ2_XXS).
// Splits raw 256-weight blocks already staged in device memory straight into the target
// expert bank slot's data and auxiliary planes.
#include <cuda_runtime.h>
#include <cstddef>

namespace tqllm_cuda {

enum UdqGpuRepackKind : int {
    kUdqGpuRepackNone = 0,
    kUdqGpuRepackIq1S = 1,    // GGUF type 19: 50 raw -> 32 data + 20 aux
    kUdqGpuRepackIq2Xxs = 2,  // GGUF type 16: 66 raw -> 64 data + 4 aux
};

struct UdqSplitPlane {
    const char * raw = nullptr;
    char * data = nullptr;
    char * aux = nullptr;
    int blocks = 0;
    int kind = kUdqGpuRepackNone;
    int sbr = 0;       // 256-weight superblocks per row (cols / 256), required when tiled == true
    bool tiled = false;  // write 16-row x 4-block lane-contiguous tiles (matches tile_expert_rows)
};

struct UdqSplitJob {
    UdqSplitPlane plane[3];
};

cudaError_t udq_gpu_split(UdqSplitJob job, cudaStream_t stream);

// Validates (kind, rows, cols) against destination bank strides and computes block count + raw bytes.
bool udq_gpu_repack_plane_sizes(int kind, int rows, int cols, size_t stride, size_t aux_stride,
                                int & blocks, size_t & raw_bytes);

// Double-buffered raw pinned host + device staging and dedicated split stream for MixedExpertCache.
struct UdqGpuRepackBuffer {
    char * host[2]{};
    size_t host_bytes = 0;
    char * dev[2]{};
    size_t dev_bytes = 0;
    cudaStream_t split_stream = nullptr;
    cudaEvent_t copied[2]{};
    cudaEvent_t split_done[2]{};
    bool slot_busy[2]{false, false};

    UdqGpuRepackBuffer() = default;
    ~UdqGpuRepackBuffer() { destroy(); }
    UdqGpuRepackBuffer(const UdqGpuRepackBuffer &) = delete;
    UdqGpuRepackBuffer & operator=(const UdqGpuRepackBuffer &) = delete;

    // Allocates or grows double buffers; returns false on graceful OOM. Sets sync_err if a drain fails.
    bool ensure(size_t need, cudaStream_t up, cudaError_t & sync_err);
    cudaError_t wait_event(cudaEvent_t ev);
    cudaError_t sync_split() noexcept;
    void drain_noexcept() noexcept;
    void destroy() noexcept;
    cudaError_t wait_host_slot(int slot_h);
    cudaError_t submit_slot(int slot_h, size_t bytes, cudaStream_t up, UdqSplitJob job);
    cudaError_t join_last(size_t count, cudaStream_t up);
};

}  // namespace tqllm_cuda
