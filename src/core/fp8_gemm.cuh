#pragma once
// FP8 (E4M3) prefill GEMM on GPUs with FP8 tensor cores (sm_89+: RTX 40, RTX 50 / 5060 Ti, GB10).
// Y[m][r_off + n] = sum_k W[n][k] * X[m][k], W and X FP16 row-major (k contiguous), Y FP16 with row stride ldo.
// Each W row and each X row (token) is quantised to E4M3 with its own scale; cuBLASLt runs the FP8 GEMM with unit
// scales (GB10's cuBLASLt has no per-row / per-token FP8 scale mode), and the two scale vectors are applied after it
// (they factor out of every dot product): either by `run` (in place) or, with `gemm`, by the caller's next pass
// (fp8_h_to_bf16_scaled), which saves a full read and write of the output.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>

namespace tqllm_cuda {

// out[r][c] = E4M3(in[r][c] / scale[r]), scale[r] = max_c |in[r][c]| / 448 (1 for an all-zero row)
void fp8_quant_rows(const __half * in, int rows, int cols, int ld_in, uint8_t * out, float * scale, cudaStream_t s);
// y[m * ldo + n] *= sw[n] * sx[m] * mul   for n < nrows, m < ncols
void fp8_scale_out(__half * y, int ldo, int nrows, int ncols, const float * sw, const float * sx, float mul, cudaStream_t s);
// out[m * ldo + n] = bf16(c[m * ldo + n] * sw[n] * sx[m] * mul), n < ldo, m < ntok
void fp8_h_to_bf16_scaled(const __half * c, __nv_bfloat16 * out, int ntok, int ldo, const float * sw, const float * sx,
                          float mul, cudaStream_t s);

class Fp8Gemm {
public:
    static constexpr float kMul = 448.f * 448.f;  // the GEMM runs with alpha 1 / 448^2 (FP16 output cannot overflow)
    static constexpr size_t kDefaultWsBytes = size_t(64) << 20;
    static constexpr size_t kCompactWsBytes = size_t(32) << 20;
    static bool supported();        // compute capability >= 8.9
    static bool mxfp8_supported();  // compute capability >= 12.0 with CUDA 12.8+ (VEC32_UE8M0 scales)
    static bool default_on();  // off everywhere: costs KLD ~0.01 vs FP16 prefill (GB10, 2026-10-09); --prefill-fp8 on opts in
    static size_t mxfp8_scale_bytes(int rows, int k);
    // buffers sized for W up to max_w elements, X up to max_x elements, max_rows W rows, max_tok tokens;
    // resident_bytes > 0: keep up to that many bytes of quantised weights (keyed by the weight pointer)
    void init(size_t max_w, size_t max_x, int max_rows, int max_tok, size_t resident_bytes = 0,
              size_t ws_bytes = kDefaultWsBytes);
    size_t scratch_bytes() const {
        return (w8_ ? w8_cap_ : 0) + (x8_ ? x8_cap_ : 0) +
               (sw_ ? sw_bytes_ : 0) + (sx_ ? sx_bytes_ : 0) +
               (mx_sw_ ? mx_sw_cap_ : 0) + (mx_sx_ ? mx_sx_cap_ : 0) +
               (ws_ ? ws_bytes_ : 0);
    }
    size_t device_bytes() const { return scratch_bytes() + res_used_; }
    size_t w8_cap() const { return w8_cap_; }
    size_t x8_cap() const { return x8_cap_; }
    size_t mx_sw_cap() const { return mx_sw_cap_; }
    size_t mx_sx_cap() const { return mx_sx_cap_; }
    size_t res_budget() const { return res_budget_; }
    size_t evict_res_to(size_t budget);
    bool needs_shrink(size_t max_w, size_t max_x, int max_rows, int max_tok, size_t ws_bytes) const;
    size_t shrink_to(size_t max_w, size_t max_x, int max_rows, int max_tok, size_t resident_bytes, size_t ws_bytes);
    // the activation buffers a long prompt grew (prepare_prequant_x) back to their init size; returns the bytes freed.
    // Not inside graph capture; a graph captured with the grown buffers must be rebuilt (the caller's epoch).
    size_t shrink_x();
    ~Fp8Gemm();
    bool mxfp8() const { return mxfp8_; }
    // one call: W [rows][k] FP16, X [tok][k] FP16 (row stride ldx), Y [tok][ldo] FP16, scaled in place
    void run(const __half * w, int rows, int k, const __half * x, int ldx, int tok, __half * y, int ldo, cudaStream_t s);

    // split form: quantise X once for several weights; `cached(key)`: W needs no FP16 copy (resident);
    // legacy per-row path writes Y unscaled and row scales to sw_out [rows]; MXFP8 writes Y already scaled
    void quant_x(const __half * x, int ldx, int tok, int k, cudaStream_t s);
    bool prepare_prequant_x(int tok, int k, uint8_t ** out_x8, uint8_t ** out_sx);
    bool cached(const void * key) const { return res_.count(key) != 0; }
    void gemm(const void * key, const __half * w, int rows, int k, int tok, __half * y, int ldo, float * sw_out, cudaStream_t s);
    // MXFP8 direct BF16 / F32 output (requires mxfp8() == true, k % 32 == 0)
    void gemm_bf16(const void * key, const __half * w, int rows, int k, int tok, __nv_bfloat16 * y, int ldo, cudaStream_t s);
    void gemm_f32(const void * key, const __half * w, int rows, int k, int tok, float * y, int ldo, cudaStream_t s);
    // Native MXFP8 GEMM from pre-quantized row-major packed MXFP8 [rows, k + k/32] weights (zero FP16 dequant).
    void gemm_mxfp8_packed_f32(const uint8_t * packed_w, int rows, int k, int tok, float * y, int ldo, cudaStream_t s);
    const float * sx() const { return sx_; }
    size_t resident_used() const { return res_used_; }
    void set_res_budget(size_t b) { res_budget_ = b; }

private:
    cublasLtMatmulAlgo_t pick_algo(cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                                   cublasLtMatrixLayout_t lc, int rows, int k, int tok, int ldo, int out_type,
                                   const uint8_t * w8, void * y, float a0, const char * tag, cudaStream_t s);
    void matmul(const uint8_t * w8, int rows, int k, int tok, __half * y, int ldo, cudaStream_t s);
    void matmul_mxfp8(const uint8_t * w8, const uint8_t * mx_sw, int rows, int k, int tok, void * y, int ldo,
                      cudaDataType_t out_type, cudaStream_t s);
    void ensure_mxfp8_w(const void * key, const __half * w, int rows, int k, cudaStream_t s,
                        const uint8_t *& w8_out, const uint8_t *& mx_sw_out);
    struct Resident { uint8_t * w8; float * sw; uint8_t * mx_sw; size_t bytes; };
    cublasLtHandle_t lt_ = nullptr;
    bool mxfp8_ = false;
    uint8_t * w8_ = nullptr, * x8_ = nullptr;
    size_t w8_cap_ = 0, x8_cap_ = 0, x8_init_ = 0, mx_sx_init_ = 0;
    float * sw_ = nullptr, * sx_ = nullptr;
    uint8_t * mx_sw_ = nullptr, * mx_sx_ = nullptr;
    size_t mx_sw_cap_ = 0, mx_sx_cap_ = 0, sw_bytes_ = 0, sx_bytes_ = 0;
    void * ws_ = nullptr;
    size_t ws_bytes_ = kDefaultWsBytes;
    size_t res_budget_ = 0, res_used_ = 0;
    std::map<const void *, Resident> res_;
    std::map<std::tuple<int, int, int, int, int>, cublasLtMatmulAlgo_t> algos_;
};

}  // namespace tqllm_cuda
