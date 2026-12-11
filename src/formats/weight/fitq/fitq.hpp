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

constexpr size_t a8_out_elem_bytes(A8OutMode mode) {
    return (mode == A8OutMode::F32 || mode == A8OutMode::BF16AsF32) ? sizeof(float) : sizeof(__nv_bfloat16);
}

// Stream-ordered scratch outside CUDA graph capture (capture must pass a pre-sized workspace).
// When an external workspace (or zero bytes) is passed, Scratch borrows it with zero CUDA calls.
class Scratch {
    void * ptr_ = nullptr;
    cudaStream_t stream_;
    bool owned_ = false;
public:
    Scratch(size_t bytes, cudaStream_t stream) : Scratch(nullptr, bytes, stream) {}
    Scratch(void * external, size_t bytes, cudaStream_t stream) : ptr_(external), stream_(stream) {
        if (external || !bytes) return;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        check_cuda(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone)
            throw std::runtime_error("FITQ: pass a workspace (a8_workspace_bytes) inside CUDA graph capture");
        check_cuda(cudaMallocAsync(&ptr_, bytes, stream));
        owned_ = true;
    }
    ~Scratch() { if (owned_ && ptr_) cudaFreeAsync(ptr_, stream_); }
    Scratch(const Scratch &) = delete;
    Scratch & operator=(const Scratch &) = delete;
    template<class T> T * as() const { return static_cast<T *>(ptr_); }
    void release() {
        if (!owned_) return;
        void * p = ptr_;
        ptr_ = nullptr;
        owned_ = false;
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
void activate(const Mat &, const float *, int tokens, A8Act, cudaStream_t);
void epilogue_mode(const Mat &, A8Act, const int *, void *, A8OutMode mode, int tokens, int splits, cudaStream_t);
void dequantize(const Mat &, __half *, cudaStream_t);
void matmul_original(const Mat &, const void * input, void * output, bool half_input, A8OutMode mode,
                     int tokens, cudaStream_t, void * workspace = nullptr);

// Validates one already repacked slot, with the checkpoint's projection shape.
void validate_expert_slot(const char * slot, size_t bytes, int rows, int cols);

size_t expert_a8_bytes(int cols, int assignments, bool paired);
size_t expert_extra_bytes(int rows, int cols, const A8ExpertRoutes & routes, bool paired);
A8Act expert_a8_view(void * workspace, int cols, int rows);
void expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const A8ExpertRoutes & routes,
                      A8ExpertOutput eg, A8ExpertOutput eu, bool bf16, cudaStream_t s, void * workspace = nullptr,
                      A8Act shared = {}, void * extra_workspace = nullptr);
void expert_down_a8(const Mat & d, int rows, const __half * x, const A8ExpertRoutes & routes,
                    A8ExpertOutput ed, bool bf16, cudaStream_t s, void * workspace = nullptr,
                    void * extra_workspace = nullptr);
void expert_moe_a8_fused(const Mat & g, const Mat & u, const Mat & d, int ff, int hidden, const float * x,
                         const A8ExpertRoutes & routes, __nv_bfloat16 * ed, cudaStream_t s, void * gate_ws,
                         void * down_ws, A8Act shared, void * extra_ws);
void expert_project_h(const Mat & m, int rows, const __half * x, const A8ExpertRoutes & routes,
                      __nv_bfloat16 * y, bool per_assignment, cudaStream_t s);

} // namespace tqllm::fitq
