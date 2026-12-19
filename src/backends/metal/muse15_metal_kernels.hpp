#pragma once
// Fused Metal/MLX kernels for Muse-Glimmer-1.5-30B:
// - Scaleless RMSNorm (token embeddings) and centered/plain RMSNorm (with offset = 1.0 or 0.0)
// - Per-head QK RMSNorm + optional NeoX rotate_half RoPE (SWA layers) / NoPE (full-attention layers)
// - Sigmoid attention output gate before o_proj
// - SwiGLU activation
// - Final logit output_multiplier + tanh softcap
#include "contig_rc.hpp"
#include <mlx/mlx.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace tqllm::mlx_backend {

inline mlx::core::array muse15_bf16(const mlx::core::array& x) {
    return x.dtype() == mlx::core::bfloat16 ? x : mlx::core::astype(x, mlx::core::bfloat16);
}

inline mlx::core::array muse15_f32(const mlx::core::array& x) {
    return x.dtype() == mlx::core::float32 ? x : mlx::core::astype(x, mlx::core::float32);
}

// Scale-free RMSNorm on [rows, dim], returned as BF16.
inline mlx::core::array muse15_scaleless_rms_norm(const mlx::core::array& x, float eps) {
    namespace mx = mlx::core;
    if (x.ndim() != 2 || x.shape(1) <= 0) {
        throw std::invalid_argument("muse15 MLX: invalid scaleless RMSNorm shape");
    }
    const int rows = x.shape(0), dim = x.shape(1);
    auto src = contig_rc(muse15_bf16(x));
    static auto k = mx::fast::metal_kernel(
        "tqllm_muse15_scaleless_rms_norm",
        {"x", "eps_buf"},
        {"out"},
        R"METAL(
uint row = threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint tg = threads_per_threadgroup.x;
const device bfloat16_t* xr = x + size_t(row) * size_t(D);
device bfloat16_t* yr = out + size_t(row) * size_t(D);
float sum_sq = 0.0f;
for (uint i = tid; i < uint(D); i += tg) {
    float v = float(xr[i]);
    sum_sq += v * v;
}
sum_sq = simd_sum(sum_sq);
threadgroup float shared[32];
uint sg = tid / 32u;
uint lane = tid % 32u;
if (lane == 0u) shared[sg] = sum_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    float val = (lane < ((tg + 31u) / 32u)) ? shared[lane] : 0.0f;
    val = simd_sum(val);
    if (lane == 0u) shared[0] = rsqrt(val / float(D) + eps_buf[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = shared[0];
for (uint i = tid; i < uint(D); i += tg) {
    yr[i] = bfloat16_t(float(xr[i]) * inv);
}
)METAL");
    const int tg = dim >= 1024 ? 256 : 128;
    auto eps_arr = mx::array(&eps, {1}, mx::float32);
    return k({src, eps_arr}, {{rows, dim}}, {mx::bfloat16},
             {tg, rows, 1}, {tg, 1, 1},
             {{"D", dim}},
             std::nullopt, false, mx::Device::gpu)[0];
}

// Weighted RMSNorm on [rows, dim]: y = (w + offset) * rms_norm(x, eps), returned as BF16.
// For raw HF Muse-Glimmer-1.5, pass pre-folded w_plus_one = (w + 1.0f) for the 4 per-layer centered norms,
// and raw w for the unfolded final norm.weight (no extra add per token).
inline mlx::core::array muse15_rms_norm(const mlx::core::array& x, const mlx::core::array& w, float eps) {
    namespace mx = mlx::core;
    auto xf = muse15_f32(x);
    auto wf = muse15_f32(w);
    return muse15_bf16(mx::fast::rms_norm(xf, wf, eps));
}

// Residual add + RMSNorm fusion avoided only where needed; simple fused helper for BF16 residual stream.
inline mlx::core::array muse15_add_bf16(const mlx::core::array& a, const mlx::core::array& b) {
    return muse15_bf16(mlx::core::add(muse15_f32(a), muse15_f32(b)));
}

// Per-head QK RMSNorm + optional NeoX rotate_half RoPE (SWA layers only; NoPE when use_rope == false).
// Input x: [n, heads * head_dim] BF16 (or F32).
// norm_w: [head_dim] F32 (for Q, qk_scale_factor is ALREADY baked in when absent from HF; never double-applied!).
// Output: [1, heads, n, head_dim] BF16.
inline mlx::core::array muse15_qk_norm_rope(const mlx::core::array& x, const mlx::core::array& norm_w,
                                            int heads, int head_dim, int pos0,
                                            float eps, float rope_theta, bool use_rope) {
    namespace mx = mlx::core;
    const int n = x.shape(0);
    if (x.ndim() != 2 || x.shape(1) != heads * head_dim || norm_w.ndim() != 1 || norm_w.shape(0) != head_dim) {
        throw std::invalid_argument("muse15 MLX: invalid qk_norm_rope shape");
    }
    if (head_dim != 128 && (head_dim % 2 != 0)) {
        throw std::invalid_argument("muse15 MLX: head_dim must be even");
    }
    auto src = contig_rc(muse15_bf16(x));
    auto wf = contig_rc(muse15_f32(norm_w));
    static auto k = mx::fast::metal_kernel(
        "tqllm_muse15_qk_norm_rope",
        {"x", "w", "pos0_buf", "n_buf", "fparams"},
        {"out"},
        R"METAL(
uint h = threadgroup_position_in_grid.x;
uint t = threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
const int half_d = HD / 2;
const int n = n_buf[0];
const int pos0 = pos0_buf[0];
const float eps = fparams[0];
const float theta = fparams[1];
const device bfloat16_t* xr = x + (size_t(t) * size_t(H) + size_t(h)) * size_t(HD);
device bfloat16_t* yr = out + (size_t(h) * size_t(n) + size_t(t)) * size_t(HD);

// One threadgroup = 32 threads (1 simdgroup) handles one (head, token).
float sum_sq = 0.0f;
for (int i = int(tid); i < HD; i += 32) {
    float v = float(xr[i]);
    sum_sq += v * v;
}
sum_sq = simd_sum(sum_sq);
float inv = rsqrt(sum_sq / float(HD) + eps);

if (USE_ROPE != 0) {
    float pos = float(pos0 + int(t));
    for (int i = int(tid); i < half_d; i += 32) {
        float x0 = float(xr[i]) * inv * w[i];
        float x1 = float(xr[i + half_d]) * inv * w[i + half_d];
        float freq = pos * pow(theta, -float(2 * i) / float(HD));
        float c = cos(freq);
        float s = sin(freq);
        // NeoX rotate_half convention (matches arch_muse_glimmer.cpp: rope.interleaved = 0)
        yr[i] = bfloat16_t(x0 * c - x1 * s);
        yr[i + half_d] = bfloat16_t(x1 * c + x0 * s);
    }
} else {
    // Full-attention global layer: NoPE
    for (int i = int(tid); i < HD; i += 32) {
        yr[i] = bfloat16_t(float(xr[i]) * inv * w[i]);
    }
}
)METAL");
    auto pos0_arr = mx::array(&pos0, {1}, mx::int32);
    auto n_arr = mx::array(&n, {1}, mx::int32);
    const float fp[2] = {eps, rope_theta};
    auto fp_arr = mx::array(fp, {2}, mx::float32);
    return k({src, wf, pos0_arr, n_arr, fp_arr}, {{1, heads, n, head_dim}}, {mx::bfloat16},
             {32 * heads, n, 1}, {32, 1, 1},
             {{"H", heads}, {"HD", head_dim}, {"USE_ROPE", use_rope ? 1 : 0}},
             std::nullopt, false, mx::Device::gpu)[0];
}

// Fused sigmoid attention output gate: out = bf16(attn_out * sigmoid(gate)).
inline mlx::core::array muse15_sigmoid_gate(const mlx::core::array& attn_out, const mlx::core::array& gate) {
    namespace mx = mlx::core;
    if (attn_out.shape() != gate.shape()) {
        throw std::invalid_argument("muse15 MLX: sigmoid_gate shape mismatch");
    }
    const int n = int(attn_out.size());
    auto a = contig_rc(muse15_bf16(attn_out));
    auto g = contig_rc(muse15_bf16(gate));
    static auto k = mx::fast::metal_kernel(
        "tqllm_muse15_sigmoid_gate",
        {"a", "g", "total_buf"},
        {"out"},
        R"METAL(
uint idx = thread_position_in_grid.x;
if (idx < uint(total_buf[0])) {
    float av = float(a[idx]);
    float gv = float(g[idx]);
    float sg = 1.0f / (1.0f + exp(-gv));
    out[idx] = bfloat16_t(av * sg);
}
)METAL");
    const int tg = 256;
    const int grid = ((n + tg - 1) / tg) * tg;
    auto total_arr = mx::array(&n, {1}, mx::int32);
    return k({a, g, total_arr}, {a.shape()}, {mx::bfloat16},
             {grid, 1, 1}, {tg, 1, 1},
             {},
             std::nullopt, false, mx::Device::gpu)[0];
}

// Fused SwiGLU: out = bf16(silu(gate) * up) from separate [n, I] tensors.
inline mlx::core::array muse15_swiglu(const mlx::core::array& gate, const mlx::core::array& up) {
    namespace mx = mlx::core;
    if (gate.shape() != up.shape()) {
        throw std::invalid_argument("muse15 MLX: swiglu shape mismatch");
    }
    const int n = int(gate.size());
    auto g = contig_rc(muse15_bf16(gate));
    auto u = contig_rc(muse15_bf16(up));
    static auto k = mx::fast::metal_kernel(
        "tqllm_muse15_swiglu",
        {"g", "u", "total_buf"},
        {"out"},
        R"METAL(
uint idx = thread_position_in_grid.x;
if (idx < uint(total_buf[0])) {
    float gv = float(g[idx]);
    float uv = float(u[idx]);
    float silu = gv / (1.0f + exp(-gv));
    out[idx] = bfloat16_t(silu * uv);
}
)METAL");
    const int tg = 256;
    const int grid = ((n + tg - 1) / tg) * tg;
    auto total_arr = mx::array(&n, {1}, mx::int32);
    return k({g, u, total_arr}, {g.shape()}, {mx::bfloat16},
             {grid, 1, 1}, {tg, 1, 1},
             {},
             std::nullopt, false, mx::Device::gpu)[0];
}

// Final logit scaling and optional tanh softcap:
//   v = v * output_multiplier
//   if softcap > 0: v = softcap * tanh(v / softcap)
// Returns FP32 [rows, vocab].
inline mlx::core::array muse15_logit_scale_softcap(const mlx::core::array& logits,
                                                   float output_multiplier, float softcap) {
    namespace mx = mlx::core;
    auto xf = contig_rc(muse15_f32(logits));
    const int n = int(xf.size());
    static auto k = mx::fast::metal_kernel(
        "tqllm_muse15_logit_scale_softcap",
        {"x", "total_buf", "fparams"},
        {"out"},
        R"METAL(
uint idx = thread_position_in_grid.x;
if (idx < uint(total_buf[0])) {
    const float mult = fparams[0];
    const float cap = fparams[1];
    float v = x[idx] * mult;
    if (cap > 0.0f) {
        v = cap * tanh(v / cap);
    }
    out[idx] = v;
}
)METAL");
    const int tg = 256;
    const int grid = ((n + tg - 1) / tg) * tg;
    auto total_arr = mx::array(&n, {1}, mx::int32);
    const float fp[2] = {output_multiplier, softcap};
    auto fp_arr = mx::array(fp, {2}, mx::float32);
    return k({xf, total_arr, fp_arr}, {xf.shape()}, {mx::float32},
             {grid, 1, 1}, {tg, 1, 1},
             {},
             std::nullopt, false, mx::Device::gpu)[0];
}

}  // namespace tqllm::mlx_backend
