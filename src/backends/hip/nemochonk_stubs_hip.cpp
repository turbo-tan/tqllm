// Explicit-refusal / unavailable stubs for optional CUDA-only weight formats and prefill accelerators
// referenced by shared NemoChonk / WeightFormat / MixedExpertCache host code on AMD ROCm/HIP.
// Every unported format stays unregistered (refuses cleanly at load); every unported accelerator reports
// supported() == false and throws if invoked directly.
#include "fp8_gemm.cuh"
#include "int8_gemm.cuh"
#include "moe_kernels.cuh"
#include "nemochonk_kernels.cuh"
#include "nvfp4_mma_experts.cuh"
#include "quant_kernels.cuh"
#include "u4h_grouped_f32.hpp"
#include "udq_gpu_repack.cuh"
#include "weight_format.hpp"

#include <stdexcept>
#include <string>

namespace {
[[noreturn]] void hip_unsupported(const char * what) {
    throw std::runtime_error(std::string(what) + ": not supported on the HIP backend yet");
}
}  // namespace

namespace tqllm::formats {
// Unported CUDA weight formats remain unregistered on HIP so weight_format(type) returns nullptr and load refuses cleanly.
void register_tq3_4s() {}
void register_q4() {}
void register_tq4() {}
void register_tqv12() {}
void register_tqt() {}
void register_fnt() {}
void register_tq3() {}
void register_i8h() {}
void register_gsq_q2() {}
void register_x3() {}
void register_mxfp8() {}
void register_fp8t() {}
void register_fq4() {}
void register_fitq() {}
}  // namespace tqllm::formats

namespace tqllm {
bool tile_dense(Mat &, cudaStream_t) { return false; }
bool WeightFormat::expert_gemm_i8(const Mat &, const int8_t *, const float *, const int16_t *, __nv_bfloat16 *, int,
                                  const int *, const int *, int, int, int, bool, cudaStream_t, int) const {
    return false;
}
bool u4h_grouped_matvec_f32_supported(const Mat &, int, int, const __half *, const float *, const int *) { return false; }
bool u4h_grouped_matvec_f32(const Mat &, const __half *, float *, int, int, const int *, cudaStream_t) { return false; }
bool u4h_grouped_matvec_f32_dedup(const Mat &, const __half *, float *, int, int, const int *, cudaStream_t) { return false; }
}  // namespace tqllm

namespace tqllm::nemochonk_cuda {
// Gated on has_mma_m16n8() in nemochonk_attn.cu; unreachable on HIP.
void dsa_mqa_16x256_tc(bool, const float *, const __nv_bfloat16 *, const __nv_bfloat16 *,
                       const int *, float *, int, int, int, int, float, cudaStream_t, const int *) {
    hip_unsupported("dsa_mqa_16x256_tc");
}
void dsa_indexer_scores_tc128(const float *, const float *, const __nv_bfloat16 *, float *,
                              int, int, int, int, cudaStream_t) {
    hip_unsupported("dsa_indexer_scores_tc128");
}
}  // namespace tqllm::nemochonk_cuda

namespace tqllm_cuda {

// ---- Optional INT8 / FP8 cuBLASLt prefill accelerators (dense BF16/F16 uses hipBLAS GemmEx) ----
bool Int8Gemm::supported() { return false; }
bool Int8Gemm::default_on() { return false; }
Int8Gemm::~Int8Gemm() = default;
void Int8Gemm::init(size_t, size_t, int, int, int8_t *, void *, size_t) { hip_unsupported("Int8Gemm::init"); }
void Int8Gemm::quant_x(const __half *, int, int, int, cudaStream_t, const float *) { hip_unsupported("Int8Gemm::quant_x"); }
void Int8Gemm::quant_x_f32(const float *, int, int, int, cudaStream_t) { hip_unsupported("Int8Gemm::quant_x_f32"); }
void Int8Gemm::gemm_prequant_ext(const int8_t *, const int8_t *, int, int, int, int32_t *, int, cudaStream_t) {
    hip_unsupported("Int8Gemm::gemm_prequant_ext");
}
void Int8Gemm::gemm_prequant_batched(const int8_t *, int64_t, const int8_t *, int64_t,
                                     int, int, int, int32_t *, int, int64_t, int, cudaStream_t) {
    hip_unsupported("Int8Gemm::gemm_prequant_batched");
}
void int8_quant_rows(const __half *, int, int, int, int8_t *, float *, cudaStream_t) { hip_unsupported("int8_quant_rows"); }
void int8_quant_grouped_rows(const __half *, int, int, int, int8_t *, float *, cudaStream_t) {
    hip_unsupported("int8_quant_grouped_rows");
}
void int8_i32_to_f32_scaled(const int32_t *, float *, int, int, const float *, const float *, cudaStream_t) {
    hip_unsupported("int8_i32_to_f32_scaled");
}
void int8_i32_to_f32_scaled_split(const int32_t *, const Int8SplitDesc &, int, int, const float *, const float *,
                                  cudaStream_t) {
    hip_unsupported("int8_i32_to_f32_scaled_split");
}
void int8_i32_grouped_to_f32_scaled(const int32_t *, float *, int, int, int,
                                    const float *, const float *, cudaStream_t) {
    hip_unsupported("int8_i32_grouped_to_f32_scaled");
}
void int8_i32_grouped_to_i8_scaled(const int32_t *, int8_t *, float *, int, int, int,
                                   const float *, const float *, cudaStream_t) {
    hip_unsupported("int8_i32_grouped_to_i8_scaled");
}

bool Fp8Gemm::supported() { return false; }
bool Fp8Gemm::mxfp8_supported() { return false; }
Fp8Gemm::~Fp8Gemm() = default;
void Fp8Gemm::init(size_t, size_t, int, int, size_t, size_t) { hip_unsupported("Fp8Gemm::init"); }
void Fp8Gemm::quant_x(const __half *, int, int, int, cudaStream_t) { hip_unsupported("Fp8Gemm::quant_x"); }
void Fp8Gemm::gemm_mxfp8_packed_f32(const uint8_t *, int, int, int, float *, int, cudaStream_t) {
    hip_unsupported("Fp8Gemm::gemm_mxfp8_packed_f32");
}

// ---- Optional dense requant / NVFP4 / MMQ / U4H / UDQ CUDA-only paths ----
void dense_requant_from_fp(bool, int, const void *, uint8_t *, void *, int, int, cudaStream_t) {
    hip_unsupported("dense_requant_from_fp");
}
bool nvfp4_mma_available() { return false; }
void nvfp4_quantize_act_h(const __half *, int, int, uint8_t *, uint8_t *, float *, cudaStream_t) {
    hip_unsupported("nvfp4_quantize_act_h");
}
void nvfp4_dense_mma_f32(const uint8_t *, const void *, int, int, bool, const uint8_t *, const uint8_t *,
                         const float *, int, float *, cudaStream_t) {
    hip_unsupported("nvfp4_dense_mma_f32");
}

bool mmq_supports(int, int) { return false; }
size_t mmq_act_bytes(int, int) { return 0; }
size_t mmq_warm() { return 0; }
void mmq_quantize_act(const __half *, int, int, void *, cudaStream_t, int) { hip_unsupported("mmq_quantize_act"); }
bool mmq_expert_gemm(int, const uint8_t *, const void *, bool, int, int, const int *, const int *, const int *,
                     int, int, int, const void *, int, __nv_bfloat16 *, int2 *, int, cudaStream_t,
                     const __nv_bfloat16 *, __half *, int, float) {
    return false;
}
void mmq_build_resident_pass(const int *, int, const int *, int, int, int *, int *, cudaStream_t) {
    hip_unsupported("mmq_build_resident_pass");
}
void acquire_tiled_experts(bool) {}
void release_tiled_experts(bool) noexcept {}
void acquire_expert_mt(int, int) {}
void release_expert_mt(int, int) noexcept {}

int dense_tiled_block_bytes(int) { return 0; }
int tiled_block_bytes(int) { return 0; }
void tile_expert_rows(const char *, char *, int, int, int) { hip_unsupported("tile_expert_rows"); }
void tile_expert_rows_device(char *, int, int, int, int, cudaStream_t) { hip_unsupported("tile_expert_rows_device"); }
void u4h_family_tune(int, const uint8_t *, const void *, int, int, cudaStream_t) {}
bool u4h_pair_matvec_f32(int, bool, const uint8_t *, const void *, int, float *,
                         const uint8_t *, const void *, int, float *, const __half *, int, int, cudaStream_t) {
    return false;
}
bool u4h_family_gemm_f32(int, const uint8_t *, const void *, const __half *, float *, int, int, int, cudaStream_t, int) {
    return false;
}
bool u4h_family_gemm_i8_f32(int, const uint8_t *, const void *, const int8_t *, const float *, const int16_t *,
                            float *, int, int, int, cudaStream_t, int, int) {
    return false;
}
void k_expert_matvec2(int, const uint8_t *, const void *, const uint8_t *, const void *, const __half *,
                      __nv_bfloat16 *, __nv_bfloat16 *, int, int, const int *, int, int, cudaStream_t) {
    hip_unsupported("k_expert_matvec2");
}
bool k_has_expert_matvec2_swiglu(int) { return false; }
void k_expert_matvec2_swiglu(int, const uint8_t *, const void *, const uint8_t *, const void *, const __half *,
                             __half *, int, int, const int *, int, int, cudaStream_t) {
    hip_unsupported("k_expert_matvec2_swiglu");
}
void k_expert_matvec_dedup(int, const uint8_t *, const void *, const __half *, __nv_bfloat16 *, int, int,
                           const int *, int, cudaStream_t) {
    hip_unsupported("k_expert_matvec_dedup");
}
void k_expert_matvec_dedup2(int, const uint8_t *, const void *, const uint8_t *, const void *, const __half *,
                            __nv_bfloat16 *, __nv_bfloat16 *, int, int, const int *, int, cudaStream_t) {
    hip_unsupported("k_expert_matvec_dedup2");
}
void k_expert_matvec_dedup2_swiglu(int, const uint8_t *, const void *, const uint8_t *, const void *, const __half *,
                                   __half *, int, int, const int *, int, cudaStream_t) {
    hip_unsupported("k_expert_matvec_dedup2_swiglu");
}
void k_expert_gemm_gateup(int, const uint8_t *, const void *, const uint8_t *, const void *, const __half *,
                          __half *, int, int, const int *, const int *, int, int, int, cudaStream_t) {
    hip_unsupported("k_expert_gemm_gateup");
}

bool udq_gpu_repack_plane_sizes(int, int, int, size_t, size_t, int &, size_t &) { return false; }
bool UdqGpuRepackBuffer::ensure(size_t, cudaStream_t, cudaError_t & sync_err) {
    sync_err = cudaSuccess;
    return false;
}
cudaError_t UdqGpuRepackBuffer::wait_event(cudaEvent_t) { return cudaSuccess; }
cudaError_t UdqGpuRepackBuffer::sync_split() noexcept { return cudaSuccess; }
void UdqGpuRepackBuffer::drain_noexcept() noexcept {}
void UdqGpuRepackBuffer::destroy() noexcept {}
cudaError_t UdqGpuRepackBuffer::wait_host_slot(int) { return cudaSuccess; }
cudaError_t UdqGpuRepackBuffer::submit_slot(int, size_t, cudaStream_t, UdqSplitJob) { return cudaErrorNotSupported; }
cudaError_t UdqGpuRepackBuffer::join_last(size_t, cudaStream_t) { return cudaSuccess; }

}  // namespace tqllm_cuda
