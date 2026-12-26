#pragma once
// INT8 prefill GEMM for GPUs without FP8 tensor cores (Ampere, sm_80 / sm_86: RTX 30 series, A100): int8 tensor
// throughput is twice FP16 (RTX 3090 cuBLASLt IMMA 226-291 TOPS vs 135-138 TFLOPS FP16 at 27B shapes).
// Y[m][r_off + n] = sum_k W[n][k] * X[m][k]: W rows and X rows (tokens) quantised to int8 with their own scales
// (amax / 127), cuBLASLt IMMA int8 x int8 -> int32 (Ampere writes int32 only), scales applied when the int32 result
// is converted (int8_i32_to_bf16_scaled / int8_i32_to_h_scaled). Real TQ3 rows: int8 per-row error 1.06 % vs E4M3 2.65 %.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>

namespace tqllm_cuda {

// out[r][c] = round(in[r][c] / scale[r]), scale[r] = max_c |in[r][c]| / 127 (1 for an all-zero row)
void int8_quant_rows(const __half * in, int rows, int cols, int ld_in, int8_t * out, float * scale, cudaStream_t s);
// Grouped transpose-quantise: in[ntok, groups * width] FP16 -> out[groups, ntok, width] INT8, scale[groups, ntok] FP32.
void int8_quant_grouped_rows(const __half * in, int ntok, int groups, int width, int8_t * out, float * scale, cudaStream_t s);
// out[m * ldo + n] = bf16(c[m * ldo + n] * sw[n] * sx[m]) / fp16 (same), n < ldo, m < ntok.
// int8_i32_to_h_scaled requires disjoint c and out buffers (4B -> 2B); overlapping buffers throw std::invalid_argument.
// SmoothQuant-style column scales for one int8 GEMM (x / scale, w * scale: the product is unchanged, the activation
// outlier channels move into the weights, whose per-row int8 has room): scale[c] = ax[c]^alpha / aw[c]^(1 - alpha),
// ax / aw the column abs-max of x and of w (int8_colmax_h accumulates into a zeroed out[cols])
void int8_colmax_h(const __half * a, int rows, int cols, int ld, float * out, cudaStream_t s);
void int8_smooth_scales(const float * ax, const float * aw, float * scale, int cols, float alpha, cudaStream_t s);
void int8_i32_to_bf16_scaled(const int32_t * c, __nv_bfloat16 * out, int ntok, int ldo, const float * sw, const float * sx, cudaStream_t s);
void int8_i32_to_h_scaled(const int32_t * c, __half * out, int ntok, int ldo, const float * sw, const float * sx, cudaStream_t s);
struct Int8SplitDesc {
    static constexpr int kMax = 6;
    float * dst[kMax]{};
    int width[kMax]{};
    int count = 0;
};
// Safe both out-of-place and in-place when c == reinterpret_cast<const int32_t *>(out) (1:1 element mapping, 4 B each).
void int8_i32_to_f32_scaled(const int32_t * c, float * out, int ntok, int ldo, const float * sw, const float * sx, cudaStream_t s);
void int8_i32_to_f32_scaled_split(const int32_t * c, const Int8SplitDesc & splits, int ntok, int ldo,
                                  const float * sw, const float * sx, cudaStream_t s);
// Grouped dequant of strided-batched int32 output c[ntok, groups * rank] with sw[groups * rank] and sx[groups, sx_stride]
// (sx_stride == 0 defaults to ntok; negative or < ntok throws std::invalid_argument). Safe in-place when c == out.
void int8_i32_grouped_to_f32_scaled(const int32_t * c, float * out, int ntok, int groups, int rank,
                                    const float * sw, const float * sx, cudaStream_t s, int sx_stride = 0);
// Fused grouped dequant + per-token INT8 requantisation into out[ntok, groups * rank] and out_sx[ntok]
// (sx_stride == 0 defaults to ntok; negative or < ntok throws std::invalid_argument).
void int8_i32_grouped_to_i8_scaled(const int32_t * c, int8_t * out, float * out_sx, int ntok, int groups, int rank,
                                   const float * sw, const float * sx, cudaStream_t s, int sx_stride = 0);

class Int8Gemm {
public:
    static bool supported();   // int8 tensor cores: compute capability >= 8.0
    static bool default_on();  // Ampere and RTX 50 measured, RTX 40 by analogy; GB10 uses FP8
    // w8 / ws: caller-owned scratch to use instead of allocating (w8 >= max_w bytes; ws = ws_bytes of cuBLAS(Lt)
    // workspace); both only touched by work on the stream of the calls below
    void init(size_t max_w, size_t max_x, int max_rows, int max_tok, int8_t * w8 = nullptr, void * ws = nullptr, size_t ws_bytes = 0);
    ~Int8Gemm();
    // X quantised once per GEMM group; W [rows][k] FP16; Y int32 [tok][ldo] (unscaled), row scales to sw_out [rows]
    // col_div / col_mul (k floats, optional): x columns divided by / w columns multiplied by them before quantising
    void quant_x(const __half * x, int ldx, int tok, int k, cudaStream_t s, const float * col_div = nullptr);
    void quant_x_f32(const float * x, int ldx, int tok, int k, cudaStream_t s);
    void gemm(const __half * w, int rows, int k, int tok, int32_t * y, int ldo, float * sw_out, cudaStream_t s,
              const float * col_mul = nullptr);
    // Weights already quantised into w8_ (a format's straight-to-int8 reconstruct) with the row scales in place:
    // multiply only, no quantise pass.
    void gemm_prequant(int rows, int k, int tok, int32_t * y, int ldo, cudaStream_t s);
    // Multiply with caller-supplied pre-quantised weight and/or activation int8 buffers (nullptr falls back to w8_ / x8_).
    void gemm_prequant_ext(const int8_t * w8, const int8_t * x8, int rows, int k, int tok, int32_t * y, int ldo, cudaStream_t s);
    // Strided-batched int8 x int8 -> int32 multiply (batch >= 1) on caller-supplied pre-quantised buffers.
    void gemm_prequant_batched(const int8_t * w8, int64_t stride_w, const int8_t * x8, int64_t stride_x,
                               int rows, int k, int tok, int32_t * y, int ldo, int64_t stride_y, int batch, cudaStream_t s);
    int8_t * w8() const { return w8_; }
    int8_t * x8() const { return x8_; }
    const float * sx() const { return sx_; }
    size_t max_x() const { return max_x_; }
    int max_tok() const { return max_tok_; }

private:
    struct AlgoKey {
        int rows, k, tok, ldo, batch, aligned16;
        int64_t stride_w, stride_x, stride_y;
        bool operator<(const AlgoKey & o) const noexcept {
            return std::tie(rows, k, tok, ldo, batch, aligned16, stride_w, stride_x, stride_y) <
                   std::tie(o.rows, o.k, o.tok, o.ldo, o.batch, o.aligned16, o.stride_w, o.stride_x, o.stride_y);
        }
    };
    cublasLtHandle_t lt_ = nullptr;
    int8_t * w8_ = nullptr, * x8_ = nullptr;
    float * sw_ = nullptr, * sx_ = nullptr;
    void * ws_ = nullptr;
    bool own_w8_ = true, own_ws_ = true;
    void matmul(const int8_t * w8, const int8_t * x8, int rows, int k, int tok, int32_t * y, int ldo, cudaStream_t s,
                int batch = 1, int64_t stride_w = 0, int64_t stride_x = 0, int64_t stride_y = 0);
    size_t ws_bytes_ = size_t(32) << 20;
    size_t max_w_ = 0, max_x_ = 0;  // bytes, as given to init(); a larger shape throws instead of reading past the buffers
    int max_rows_ = 0, max_tok_ = 0;
    std::map<AlgoKey, cublasLtMatmulAlgo_t> algos_;
};

}  // namespace tqllm_cuda
