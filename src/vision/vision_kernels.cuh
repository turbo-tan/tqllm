#pragma once
// Vision encoder (Qwen3-VL, DeepSeek-V4.1, Muse, & NemoChonk/Pixtral ViT) kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tqllm_cuda {

// y = LayerNorm(x) * w + b per row of d
void vis_layer_norm(const float * x, const float * w, const float * b, float * y, int n, int d, float eps, cudaStream_t);
// y = RMSNorm(x) * (w ? w : 1) per row of d
void vis_rms_norm(const float * x, const float * w, float * y, int n, int d, float eps, cudaStream_t);
// dst[r] = src[idx[r]] for r in [0, n)
void vis_gather_rows(const float * src, const int * idx, float * dst, int n, int d, cudaStream_t);
// y[i][j] += (b ? b[j] : 0); with gelu: y = gelu_tanh(y + (b ? b : 0))
void vis_bias(float * y, const float * b, int n, int d, bool gelu, cudaStream_t);
// y[i][j] = gelu_erf(y[i][j] + (b ? b[j] : 0))
void vis_bias_gelu_erf(float * y, const float * b, int n, int d, cudaStream_t);
// out[i] = silu(gate[i]) * up[i] (safe in-place when out == gate)
void vis_swiglu(const float * gate, const float * up, float * out, int64_t n, cudaStream_t);
// y += x
void vis_add(float * y, const float * x, int64_t n, cudaStream_t);
void vis_f32_to_h(const float * x, __half * y, int64_t n, cudaStream_t);
void vis_f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t);
// rotary on q (columns [0, heads * hd)) and k (next heads * hd) of qkv rows (stride ld): pair (j, j + hd / 2), angle
// pos[r][0] * base^(-4j / hd) for j < hd / 4, else pos[r][1] * base^(-4(j - hd / 4) / hd) (ggml rope VISION mode)
void vis_rope(float * qkv, const int * pos, int n, int heads, int hd, int ld, float base, cudaStream_t);
// in-place softmax of each row (cols contiguous)
void vis_softmax_rows(float * s, int rows, int cols, cudaStream_t);
// DeepSeek-V4.1 3x3 (merge x merge) zero-padded spatial unfold: x[ph, pw, d] -> out[ny * nx, d * merge * merge]
// with channel-major layout col = (c * merge + dy) * merge + dx (matching torch.nn.functional.unfold / ggml_im2col).
void vis_unfold_merge(const float * x, float * out, int ph, int pw, int d, int merge, cudaStream_t);
// DeepSeek-V4.1 reading-order sentinel assembly:
// [img_start] + (row r: grid[r * nx .. +nx], image_newline)_{r=0..ny-1} + [img_end] -> out[ny * (nx + 1) + 2, proj].
void vis_assemble_ds41(const float * grid, const float * img_start, const float * image_newline, const float * img_end,
                       float * out, int nx, int ny, int proj, cudaStream_t);
// Mistral/Pixtral reading-order sentinel assembly:
// (row r: grid[r * nx .. +nx], img_break)_{r=0..ny-2} + (grid[(ny-1)*nx .. +nx], [img_end])
// -> out[ny * (nx + 1), proj] when img_end != nullptr, or out[ny * (nx + 1) - 1, proj] when img_end == nullptr.
void vis_assemble_pixtral(const float * grid, const float * img_break, const float * img_end,
                          float * out, int nx, int ny, int proj, cudaStream_t);

// y = RMSNorm(x) * (w ? w : 1) per row of d (writes BF16 when bf16=true, else FP16)
void vis_rms_norm_16(const float * x, const float * w, void * y16, int n, int d, float eps, bool bf16, cudaStream_t);
// out[i] = silu(gate[i]) * up[i] in-place on 16-bit BF16/FP16 buffers
void vis_swiglu_16(void * gate16, const void * up16, int64_t n, bool bf16, cudaStream_t);
// Mistral/Pixtral interleaved 2D rotary in-place on 16-bit BF16/FP16 QKV rows (stride ld)
void vis_rope_pixtral_16(void * qkv16, const int * pos, int n, int heads, int hd, int ld, float base, bool bf16,
                         cudaStream_t);
// merge x merge zero-padded spatial unfold from FP32 x[ph, pw, d] -> 16-bit out[ny * nx, d * merge * merge]
void vis_unfold_merge_16(const float * x, void * out16, int ph, int pw, int d, int merge, bool bf16, cudaStream_t);
// Optional backend-native BF16 hd == 128 bidirectional FlashAttention-2 fast path.
// Returns true when launched; returns false to fall back to the portable kernel.
bool vis_flash_attn_bf16_128_tc(const __nv_bfloat16 * qkv, __nv_bfloat16 * out, int n, int heads, float scale,
                                cudaStream_t);
// Full bidirectional tiled FlashAttention on 16-bit QKV [N, 3 * heads * hd] -> 16-bit O [N, heads * hd] (FP32 accum).
// Uses backend-native BF16 matrix cores when available for hd == 128, and portable warp-tiled online softmax otherwise.
void vis_flash_attn_16(const void * qkv16, void * out16, int n, int heads, int hd, float scale, bool bf16,
                       cudaStream_t);

// prompt embeddings: row j of x (width h) <- img[tab[4 j]] where tab[4 j] >= 0 (image tokens; tab layout as the
// M-RoPE positions: [n][4] = source row, t, h, w)
void mm_scatter(__nv_bfloat16 * x, const int * tab, int n, const __nv_bfloat16 * img, int h, cudaStream_t);

}  // namespace tqllm_cuda
