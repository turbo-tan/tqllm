#pragma once

#include "fitq_mat.hpp"
#include "fitq_rules.hpp"
#include "weight_format.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace tqllm::fitq {

constexpr int block_in(uint32_t layout) { return 1 << (layout & 255); }
constexpr int block_out(uint32_t layout) { return 1 << (layout >> 8); }
inline float hadamard_scale(int block) { return float(1.0 / std::sqrt(double(block))); }

inline void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(std::string("FITQ: ") + cudaGetErrorString(result));
}

// Stream-ordered scratch outside CUDA graph capture (capture must pass a pre-sized workspace).
class Scratch {
    void * ptr_ = nullptr;
    cudaStream_t stream_;
public:
    Scratch(size_t bytes, cudaStream_t stream) : stream_(stream) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        check_cuda(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone)
            throw std::runtime_error("FITQ: pass a workspace (a8_workspace_bytes) inside CUDA graph capture");
        check_cuda(cudaMallocAsync(&ptr_, bytes, stream));
    }
    ~Scratch() { if (ptr_) cudaFreeAsync(ptr_, stream_); }
    Scratch(const Scratch &) = delete;
    Scratch & operator=(const Scratch &) = delete;
    template<class T> T * as() const { return static_cast<T *>(ptr_); }
    void release() {
        void * p = ptr_;
        ptr_ = nullptr;
        if (p) check_cuda(cudaFreeAsync(p, stream_));
    }
};

using Mma = void (*)(const Mat &, A8Act, int, int, int, int *, cudaStream_t);
#define TQLLM_FITQ_MMA(code) void mma_##code(const Mat &, A8Act, int tokens, int tile, int splits, int *, cudaStream_t)
TQLLM_FITQ_MMA(t2);
TQLLM_FITQ_MMA(t2p5);
TQLLM_FITQ_MMA(t3);
TQLLM_FITQ_MMA(t3p5);
TQLLM_FITQ_MMA(t4);
TQLLM_FITQ_MMA(t5);
TQLLM_FITQ_MMA(t6);
TQLLM_FITQ_MMA(p8);
#undef TQLLM_FITQ_MMA

constexpr size_t kLtWsBytes = size_t(4) << 20;

void p8_gemv(const Mat &, A8Act, int tokens, int * accum, void * out, A8OutMode mode, bool fused_epilogue, cudaStream_t);
void dequant_s8(const Mat &, int8_t * dst, cudaStream_t);
bool gemm_i8_cublas(const int8_t * w8, const int8_t * xq, int rows, int cols, int ldx, int tokens,
                    int * accum, void * ws, size_t ws_bytes, cudaStream_t);
size_t dense_workspace_bytes(const Mat &, int tokens, bool has_shared_act = false);
void project_a8_dense(const Mat &, const float * x, void * y, A8OutMode mode, int tokens, cudaStream_t,
                      void * workspace = nullptr, const A8Act * shared_act = nullptr);
void activate(const Mat &, const float *, int tokens, A8Act, cudaStream_t);
void epilogue_mode(const Mat &, A8Act, const int *, void *, A8OutMode mode, int tokens, int splits, cudaStream_t);
void dequantize(const Mat &, __half *, cudaStream_t);
void matmul_original(const Mat &, const void * input, void * output, bool half_input, A8OutMode mode,
                     int tokens, cudaStream_t, void * workspace = nullptr);

} // namespace tqllm::fitq
