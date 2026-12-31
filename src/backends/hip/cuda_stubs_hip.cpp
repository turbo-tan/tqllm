// Explicit-refusal / unavailable stubs for optional CUDA-only weight formats and prefill/attention accelerators
// referenced by shared host code on AMD ROCm/HIP.
// Every unported format stays unregistered (refuses cleanly at load); every unported accelerator reports
// supported() == false (or returns false for optional fast paths) and throws if invoked directly.
#include "ds41_kernels.cuh"
#include "formats/weight/fnt.cuh"
#include "formats/weight/volta_expert.hpp"
#include "formats/weight/volta_gemv.hpp"
#include "int8_gemm.cuh"
#include "nvfp4_mma_experts.cuh"
#include "quant_kernels.cuh"
#include "u4h_grouped_f32.hpp"
#include "udq_gpu_repack.cuh"
#include "weight_format.hpp"

#include <climits>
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
void register_tq4() {}
void register_tqv12() {}
void register_tqt() {}
void register_fnt() {}
void register_tq3() {}
void register_gsq_q2() {}
void register_x3() {}
void register_fp8t() {}
void register_fq4() {}
void register_fitq() {}

// Unported CUDA KV formats remain unregistered on HIP (bf16, qsa-q8, qsa-q8q4 are registered by kv_qsa_hip.hip).
void register_kv_turbo() {}
void register_kv_tq3() {}
void register_kv_tq3k_tq2v() {}
void register_kv_split() {}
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

namespace tqllm_cuda {

// ---- Optional INT8 cuBLASLt prefill accelerator (dense BF16/F16 uses hipBLASLt; MXFP8 uses fp8_gemm_hip.hip) ----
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

// ---- Optional NVFP4 MMA / MMQ / U4H / UDQ CUDA-only paths (Q8E/MXFP8/NVF4 dense live in *_hip.hip) ----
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

// ---- sm_80+ CUDA-only cp.async pack4 DeepSeek-V4.1 MQA accelerator (FP4 uses models/ds41/ds41_attn_mqa_hip.hip) ----
bool ds41_sparse_attn_mqa_pack4(const float *, const float *, const void *, const void *,
                                const int *, const int *, float *, int, int, int, int, int, int,
                                float, bool, int, cudaStream_t, bool, bool) {
    return false;
}

// ---- Optional CUDA-only FlashNext / DFlash2 accelerators & legacy formats ----
void nvfp4_build_slot_tiles(const int *, int, int, int *, int *, int *, cudaStream_t) {
    hip_unsupported("nvfp4_build_slot_tiles");
}
void nvfp4_grouped_gateup_q(const uint8_t *, const void *, const uint8_t *, const void *, int, int, bool,
                            const uint8_t *, const uint8_t *, const float *, int, const int *, const int *, int, int,
                            const int *, const int *, int, const int *, uint8_t *, uint8_t *, cudaStream_t, int) {
    hip_unsupported("nvfp4_grouped_gateup_q");
}
void nvfp4_grouped_down(const uint8_t *, const void *, int, int, bool, const uint8_t *, const uint8_t *, const float *,
                        const int *, const int *, int, int, const int *, const int *, int, const int *,
                        __nv_bfloat16 *, cudaStream_t, int) {
    hip_unsupported("nvfp4_grouped_down");
}
void nvfp4_fp16_grouped(const uint8_t *, const void *, int, int, bool, const __half *, __nv_bfloat16 *,
                        const int *, const int *, int, int, int, bool, cudaStream_t, int *, int *, int *) {
    hip_unsupported("nvfp4_fp16_grouped");
}

int mmq_max_tiles(int, int) { return 0; }
void mmq_quantize_act_rows(const __half *, int, int, const int *, const int *, int, int, void *, cudaStream_t, int) {
    hip_unsupported("mmq_quantize_act_rows");
}
void mmq_build_staged_passes(const int *, int, int, int, int, int, int *, int *, int *, cudaStream_t) {
    hip_unsupported("mmq_build_staged_passes");
}
bool mmq_expert_gemm_pair(int, const uint8_t *, const void *, const uint8_t *, const void *, bool, int, int,
                          const int *, const int *, const int *, int, int, int, const void *, int, __half *,
                          int2 *, int, cudaStream_t, int, float) {
    return false;
}
void k_quant_act_rows(const __half *, const int *, const int *, int, int, int, int,
                      int8_t *, float *, int16_t *, cudaStream_t, int) {
    hip_unsupported("k_quant_act_rows");
}
void set_tiled_experts(bool) {}
bool is_tiled_experts() { return false; }
int calibrate_dedup_pf(int, const uint8_t *, const void *, const uint8_t *, const void *, int, int, int, cudaStream_t) {
    return INT_MAX;
}
bool dedup_fast_enabled(int) { return false; }

bool u4h_dense_tiled_gemm_f32(int, const uint8_t *, const void *, const __half *, float *, int, int, int,
                              cudaStream_t, int) {
    return false;
}
void u4h_tune(const uint8_t *, const __half2 *, int, int, cudaStream_t) {}
size_t u4h_topk16_scratch_bytes(int) { return 0; }
void u4h_from_i8h(const int8_t *, const __half *, uint8_t *, __half2 *, int64_t, cudaStream_t) {
    hip_unsupported("u4h_from_i8h");
}
void u4h_matvec(const uint8_t *, const __half2 *, const __half *, float *, int, int, int, cudaStream_t) {
    hip_unsupported("u4h_matvec");
}
void u4h_topk16(const uint8_t *, const __half2 *, const __half *, int, int, int, float *, uint32_t *, void *,
                cudaStream_t, bool) {
    hip_unsupported("u4h_topk16");
}
int u4h_topk16_chunks(const uint8_t *, const __half2 *, const __half *, int, int, int, void *, cudaStream_t, bool) {
    hip_unsupported("u4h_topk16_chunks");
}
void k3_from_i8h(const int8_t *, const __half *, uint8_t *, uint8_t *, int64_t, cudaStream_t) {
    hip_unsupported("k3_from_i8h");
}
void k3_matvec(const uint8_t *, const uint8_t *, const __half *, float *, int, int, int, cudaStream_t) {
    hip_unsupported("k3_matvec");
}
void k3_topk16(const uint8_t *, const uint8_t *, const __half *, int, int, int, float *, uint32_t *, void *,
               cudaStream_t, bool) {
    hip_unsupported("k3_topk16");
}
int k3_topk16_chunks(const uint8_t *, const uint8_t *, const __half *, int, int, int, void *, cudaStream_t, bool) {
    hip_unsupported("k3_topk16_chunks");
}
void k6_rescore_argmax(const uint8_t *, const uint8_t *, bool, const __half *, const uint32_t *, int, int,
                       uint32_t *, cudaStream_t, int) {
    hip_unsupported("k6_rescore_argmax");
}
void k6_merge_rescore_argmax(const uint8_t *, const uint8_t *, bool, const __half *, const void *, int, int, int,
                             uint32_t *, cudaStream_t, int) {
    hip_unsupported("k6_merge_rescore_argmax");
}
void k6_mma_hc_up_mix(const uint8_t *, const uint8_t *, bool, const __half *, const float *, float *, __half *,
                      int, int, cudaStream_t) {
    hip_unsupported("k6_mma_hc_up_mix");
}
void k6_mma_hc_up_mix_rs(const uint8_t *, const uint8_t *, bool, const __half *, const float *, const float *,
                         const float *, float *, __half *, int, int, cudaStream_t) {
    hip_unsupported("k6_mma_hc_up_mix_rs");
}
void q5k_to_i8(const void *, int8_t *, __half *, int, int, cudaStream_t) { hip_unsupported("q5k_to_i8"); }
void q6k_to_i8(const void *, int8_t *, __half *, int, int, cudaStream_t) { hip_unsupported("q6k_to_i8"); }

void i8h_mma_pair(const int8_t *, const __half *, const int8_t *, const __half *, const __half *, float *, float *,
                  int, int, int, cudaStream_t) {
    hip_unsupported("i8h_mma_pair");
}
void i8h_mma_swiglu(const int8_t *, const __half *, const int8_t *, const __half *, const __half *, float *, __half *,
                    int, int, int, cudaStream_t) {
    hip_unsupported("i8h_mma_swiglu");
}
void i8h_mma_split_k4(const int8_t *, const __half *, const __half *, __half *, float *, int, int, int, int,
                      cudaStream_t) {
    hip_unsupported("i8h_mma_split_k4");
}
void i8h_mma_hc_up_mix(const int8_t *, const __half *, const __half *, const float *, const float *, const float *,
                       float *, __half *, int, int, cudaStream_t) {
    hip_unsupported("i8h_mma_hc_up_mix");
}
void i8h_fast_matvec_1col_f32(const int8_t *, const __half *, const __half *, float *, int, int, cudaStream_t) {
    hip_unsupported("i8h_fast_matvec_1col_f32");
}

void tq3_rotate_f32(const float *, float *, int, int, cudaStream_t) { hip_unsupported("tq3_rotate_f32"); }
void tq3_matvec_f32_raw(const void *, const float *, float *, int, int, int, cudaStream_t) {
    hip_unsupported("tq3_matvec_f32_raw");
}
bool fnt_volta_prefill_pass(void *, Trellis, const void *, const __half *, Trellis, const void *, const __half *,
                            Trellis, const void *, const __half *, const __half *, __nv_bfloat16 *,
                            int, int, int, const int *, const int *, int, int, cudaStream_t) {
    return false;
}

void fq4_ensure_scratch(int, int, cudaStream_t) {}
void fq4_matvec_bf16(const void *, const void *, const __nv_bfloat16 *, void *, bool, int, int, int, uint32_t,
                     cudaStream_t, int) {
    hip_unsupported("fq4_matvec_bf16");
}
void fq4_matvec_prequant(const void *, const void *, const void *, const Fq4ActGrp *, void *, bool, int, int, int,
                         cudaStream_t, int) {
    hip_unsupported("fq4_matvec_prequant");
}

namespace volta {

bool kq_supported(int) { return false; }
bool kq_k6_swiglu(const uint8_t *, const void *, const uint8_t *, const void *, const __half *, float *, __half *,
                  int, int, int, cudaStream_t) {
    return false;
}
bool kq_k6_pair(const uint8_t *, const void *, const uint8_t *, const void *, const __half *, float *, float *,
                int, int, int, int, cudaStream_t) {
    return false;
}
bool kq_k6_hc_up_mix_rs(const uint8_t *, const void *, const __half *, const float *, const float *, const float *,
                        float *, __half *, int, int, cudaStream_t) {
    return false;
}
bool kq_pair_f32(int, const uint8_t *, const void *, int, float *, const uint8_t *, const void *, int, float *,
                 const __half *, int, int, cudaStream_t) {
    return false;
}
bool ex_supported(int) { return false; }
bool ex_volta_prefill_pass(void *, int, const uint8_t *, const void *, int, const uint8_t *, const void *,
                           int, const uint8_t *, const void *, const __half *, __nv_bfloat16 *,
                           int, int, int, const int *, const int *, int, int, cudaStream_t) {
    return false;
}

}  // namespace volta

}  // namespace tqllm_cuda
