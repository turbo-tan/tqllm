#pragma once
// Metal/MLX primitives for Qwen4-35B-A3B: hyper-connections, PLE (gated + dilated conv1d),
// exact softmax top-k MoE routing, and GDN key-head -> tiled-head weight permutation.
#include "weights.hpp"
#include "dequant.hpp"
#include "nax_affine.hpp"
#include "matrix_unit.hpp"
#include "tq4.hpp"
#include "q6.hpp"
#include "safetensors.hpp"
#include "hf_folder.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <utility>
#include <vector>

namespace tqllm::mlx_backend {

inline const std::string& q4_metal_header() {
    static const std::string h = R"METAL(
constant half Q4_E2M1[16] = {0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
                             -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h};
inline float q4_e8m0(uint b) {
    return b != 0u ? as_type<float>(b << 23) : (0.5f * as_type<float>(1u << 23));
}
inline void q4_load_x16(const device float* p, thread float* xv) {
    const float4 a = *(const device float4*)p;
    const float4 b = *(const device float4*)(p + 4);
    const float4 c = *(const device float4*)(p + 8);
    const float4 d = *(const device float4*)(p + 12);
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
    xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
    xv[8] = c.x; xv[9] = c.y; xv[10] = c.z; xv[11] = c.w;
    xv[12] = d.x; xv[13] = d.y; xv[14] = d.z; xv[15] = d.w;
}
template <typename S, bool MXFP4, int GROUP>
inline float q4_dot16(const device uint* wrow, const device S* srow, const device S* brow,
                      uint k, thread const float* xv) {
    const uint2 cw = *(const device uint2*)(wrow + k / 8u);
    if (MXFP4) {
        const float sc = q4_e8m0(uint(srow[k / 32u]));
        float acc = 0.0f;
        for (int i = 0; i < 8; ++i) acc = fma(xv[i], float(Q4_E2M1[(cw.x >> (4 * i)) & 15u]), acc);
        for (int i = 0; i < 8; ++i) acc = fma(xv[8 + i], float(Q4_E2M1[(cw.y >> (4 * i)) & 15u]), acc);
        return acc * sc;
    } else {
        const float sc = float(srow[k / uint(GROUP)]);
        const float bi = float(brow[k / uint(GROUP)]);
        float acc = 0.0f, sx = 0.0f;
        for (int i = 0; i < 8; ++i) {
            sx += xv[i] + xv[8 + i];
            acc = fma(xv[i], float((cw.x >> (4 * i)) & 15u), acc);
            acc = fma(xv[8 + i], float((cw.y >> (4 * i)) & 15u), acc);
        }
        return fma(acc, sc, sx * bi);
    }
}
)METAL";
    return h;
}

struct Qwen4Matrix {
    mlx::core::array weight;
    std::optional<mlx::core::array> scales, biases;
    int group = 0, bits = 0;  // 0 = dense (weight is BF16/F16/F32) or gguf variant
    std::string mode;         // "mxfp4" or "affine"
    std::optional<Matrix> gguf;
    std::optional<NaxAffine> nax;
};

inline bool qwen4_maybe_nax(Qwen4Matrix& m, bool drop_source = true) {
    namespace mx = mlx::core;
    if (!m5_matrix_unit() || m.nax) return m.nax.has_value();
    if (m.gguf) {
        if (const auto* t = std::get_if<Tq4Weights>(&*m.gguf);
            t && t->integer_levels && t->codes.shape(0) % 128 == 0 && (t->codes.shape(1) * 2) % 128 == 0) {
            m.nax = nax_from_tq4(*t);
        } else if (const auto* q6 = std::get_if<Q6Weights>(&*m.gguf);
                   q6 && q6->blocks.shape(0) % 128 == 0 && (q6->blocks.shape(1) * 256) % 256 == 0) {
            m.nax = nax_from_q6(*q6);
        }
    } else if (m.bits == 4 && m.scales) {
        const int rows = m.weight.shape(0), cols = m.weight.shape(1) * 8;
        if (rows > 0 && rows % 128 == 0 && cols % 64 == 0) {
            if (m.mode == "mxfp4" && m.group == 32 && m.scales->dtype() == mx::uint8) {
                m.nax = nax_mxfp4_from_quantized(m.weight, *m.scales);
            } else if (m.mode == "affine" && (m.group == 64 || m.group == 128) && m.biases &&
                       m.scales->dtype() == mx::bfloat16 && m.biases->dtype() == mx::bfloat16) {
                m.nax = nax_affine_from_quantized(m.weight, *m.scales, *m.biases, m.group);
            }
        }
    }
    if (m.nax && drop_source && !m.nax->q6) {
        m.weight = mx::array(0.0f);
        m.scales.reset();
        m.biases.reset();
        m.gguf.reset();
    }
    return m.nax.has_value();
}

inline mlx::core::array qwen4_linear(const Qwen4Matrix& w, const mlx::core::array& x) {
    namespace mx = mlx::core;
    const int m = x.shape(0);
    if (!w.gguf && w.bits == 4 && w.scales && w.weight.size() > 1 && (!w.nax || m == 1 || m > 32)) {
        auto in = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
        auto y = mx::quantized_matmul(in, w.weight, *w.scales, w.biases, true, w.group, w.bits, w.mode);
        return y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32);
    }
    if (w.nax) {
        if (m <= 32) return nax_affine_matmul(*w.nax, x, false, m > 16);
        if (!w.nax->q6 && w.nax->group % 32 == 0 && w.nax->columns % 64 == 0)
            return mx::astype(nax_affine_prefill(*w.nax, x, 0, std::nullopt, 32, 64, 4, 0, 1, 1), mx::float32);
        return nax_affine_matmul(*w.nax, x, false, false);
    }
    if (w.gguf) return linear(*w.gguf, x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32));
    if (w.bits == 0) {
        auto y = mx::matmul(mx::astype(x, w.weight.dtype()), mx::transpose(w.weight));
        return y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32);
    }
    auto in = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    auto y = mx::quantized_matmul(in, w.weight, *w.scales, w.biases, true, w.group, w.bits, w.mode);
    return y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32);
}

inline mlx::core::array qwen4_linear_bf16(const Qwen4Matrix& w, const mlx::core::array& x) {
    namespace mx = mlx::core;
    const int m = x.shape(0);
    if (!w.gguf && w.bits == 4 && w.scales && w.weight.size() > 1 && (!w.nax || m == 1 || m > 32)) {
        auto in = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
        auto y = mx::quantized_matmul(in, w.weight, *w.scales, w.biases, true, w.group, w.bits, w.mode);
        return y.dtype() == mx::bfloat16 ? y : mx::astype(y, mx::bfloat16);
    }
    auto y = qwen4_linear(w, x);
    return y.dtype() == mx::bfloat16 ? y : mx::astype(y, mx::bfloat16);
}

// Fused SwiGLU on stacked [n, 2 * FF] -> [n, FF] BF16 for shared_gu_packed.
inline mlx::core::array qwen4_swiglu_bf16(const mlx::core::array& gu) {
    namespace mx = mlx::core;
    const int n = gu.shape(0), ff = gu.shape(1) / 2;
    const bool is_bf16 = gu.dtype() == mx::bfloat16;
    if (ff % 4 == 0 && (is_bf16 || gu.dtype() == mx::float32)) {
        static auto kernel4 = mx::fast::metal_kernel("tqllm_qwen4_swiglu4_bf16", {"GU"}, {"Y"}, R"METAL(
        const uint i = thread_position_in_grid.x;
        const uint ff4 = uint(FF4);
        if (i >= uint(N) * ff4) return;
        const uint t = i / ff4, j4 = i % ff4;
        const size_t base = size_t(t) * (2u * ff4) + j4;
        float4 g, u;
        if (IS_BF16) {
            const ushort4 gu_g = ((const device ushort4*)GU)[base];
            const ushort4 gu_u = ((const device ushort4*)GU)[base + ff4];
            g = float4(as_type<float>(uint(gu_g.x) << 16), as_type<float>(uint(gu_g.y) << 16),
                       as_type<float>(uint(gu_g.z) << 16), as_type<float>(uint(gu_g.w) << 16));
            u = float4(as_type<float>(uint(gu_u.x) << 16), as_type<float>(uint(gu_u.y) << 16),
                       as_type<float>(uint(gu_u.z) << 16), as_type<float>(uint(gu_u.w) << 16));
        } else {
            g = ((const device float4*)GU)[base];
            u = ((const device float4*)GU)[base + ff4];
        }
        const float4 act = (g / (float4(1.0f) + exp(-g))) * u;
        device bfloat16_t* dst = (device bfloat16_t*)Y + i * 4u;
        for (uint e = 0u; e < 4u; ++e) dst[e] = bfloat16_t(act[e]);
)METAL");
        const int total = n * (ff / 4);
        return kernel4({mx::contiguous(gu)}, {{n, ff}}, {mx::bfloat16},
                       {total, 1, 1}, {std::min(256, total), 1, 1},
                       {{"N", n}, {"FF4", ff / 4}, {"IS_BF16", int(is_bf16)}},
                       std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    auto g = mx::slice(gu, {0, 0}, {n, ff});
    auto u = mx::slice(gu, {0, ff}, {n, 2 * ff});
    return mx::astype(mx::multiply(mx::multiply(g, mx::sigmoid(g)), u), mx::bfloat16);
}

// Split packed_di projection [n, hc_low + hc] -> {low_bf16 [n, hc_low], inject [n, hc] F32} with silu(low/hc).
inline std::pair<mlx::core::array, mlx::core::array> qwen4_hc_down_silu_inject(
    const mlx::core::array& both, int hc, int hc_low) {
    namespace mx = mlx::core;
    const int n = both.shape(0), cols = hc_low + hc;
    const bool is_bf16 = both.dtype() == mx::bfloat16;
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_down_silu_inj", {"BOTH"}, {"LOW", "INJ"}, R"METAL(
    const uint t = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const size_t base = size_t(t) * uint(COLS);
    for (uint j = tid; j < uint(COLS); j += uint(TG)) {
        const float v = IS_BF16 ? float(((const device bfloat16_t*)BOTH)[base + j])
                                : ((const device float*)BOTH)[base + j];
        if (j < uint(HC_LOW)) {
            const float x = v / float(HC);
            ((device bfloat16_t*)LOW)[size_t(t) * uint(HC_LOW) + j] = bfloat16_t(x / (1.0f + exp(-x)));
        } else {
            INJ[size_t(t) * uint(HC) + (j - uint(HC_LOW))] = v;
        }
    }
)METAL");
    auto in = (is_bf16 || both.dtype() == mx::float32) ? mx::contiguous(both)
                                                       : mx::contiguous(mx::astype(both, mx::float32));
    const int tg = std::min(256, ((cols + 31) / 32) * 32);
    auto res = kernel({std::move(in)}, {{n, hc_low}, {n, hc}}, {mx::bfloat16, mx::float32},
                      {n * tg, 1, 1}, {tg, 1, 1},
                      {{"COLS", cols}, {"HC_LOW", hc_low}, {"HC", hc}, {"TG", tg}, {"IS_BF16", int(is_bf16)}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1]};
}

inline std::optional<Qwen4Matrix> qwen4_pack_matrices(const std::vector<const Qwen4Matrix*>& mats) {
    namespace mx = mlx::core;
    if (mats.size() < 2) return std::nullopt;
    const auto* a = mats[0];
    if (a->gguf || a->nax || a->bits == 0) return std::nullopt;
    const int k = a->weight.shape(1);
    for (size_t i = 1; i < mats.size(); ++i) {
        const auto* b = mats[i];
        if (b->gguf || b->nax || b->bits != a->bits || b->group != a->group || b->mode != a->mode ||
            b->weight.shape(1) != k || b->scales->dtype() != a->scales->dtype() ||
            b->biases.has_value() != a->biases.has_value())
            return std::nullopt;
    }
    std::vector<mx::array> ws, ss, bs;
    for (const auto* m : mats) {
        ws.push_back(m->weight);
        ss.push_back(*m->scales);
        if (m->biases) bs.push_back(*m->biases);
    }
    auto w = mx::concatenate(ws, 0);
    auto s = mx::concatenate(ss, 0);
    std::optional<mx::array> bi;
    if (!bs.empty()) { bi = mx::concatenate(bs, 0); mx::eval(*bi); }
    mx::eval(w, s);
    return Qwen4Matrix{std::move(w), std::move(s), std::move(bi), a->group, a->bits, a->mode, std::nullopt, std::nullopt};
}

// Per-stream RMSNorm: x [n, c, H] -> [n, c, H] F32 using gamma [c, H] F32.
inline mlx::core::array qwen4_hc_norm(const mlx::core::array& x, const mlx::core::array& gamma, float eps) {
    namespace mx = mlx::core;
    const int n = x.shape(0), c = x.shape(1), h = x.shape(2);
    if (h % 4 == 0) {
        static auto kernel4 = mx::fast::metal_kernel("tqllm_qwen4_hc_norm4", {"X", "G", "EPS"}, {"Y"}, R"METAL(
        const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
        const uint stream = row % uint(C), h4 = uint(H4);
        const device float4* xr = (const device float4*)(X + size_t(row) * uint(H));
        const device float4* gr = (const device float4*)(G + size_t(stream) * uint(H));
        device float4* yr = (device float4*)(Y + size_t(row) * uint(H));
        float ss = 0.0f;
        for (uint j = tid; j < h4; j += 256u) { const float4 v = xr[j]; ss += dot(v, v); }
        const float ssum = simd_sum(ss);
        threadgroup float part[8];
        if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += part[i];
        const float inv = rsqrt(total / float(H) + EPS[0]);
        for (uint j = tid; j < h4; j += 256u) yr[j] = (xr[j] * inv) * gr[j];
)METAL");
        return kernel4({mx::contiguous(mx::astype(x, mx::float32)), mx::contiguous(mx::astype(gamma, mx::float32)),
                        mx::array(&eps, {1}, mx::float32)},
                       {{n, c, h}}, {mx::float32}, {256 * n * c, 1, 1}, {256, 1, 1},
                       {{"C", c}, {"H", h}, {"H4", h / 4}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_norm", {"X", "G", "EPS"}, {"Y"}, R"METAL(
    const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const uint stream = row % uint(C);
    const device float* xr = X + size_t(row) * uint(H);
    const device float* gr = G + size_t(stream) * uint(H);
    device float* yr = Y + size_t(row) * uint(H);
    float ss = 0.0f;
    for (uint j = tid; j < uint(H); j += 256u) { const float v = xr[j]; ss += v * v; }
    const float ssum = simd_sum(ss);
    threadgroup float part[8];
    if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < 8u; ++i) total += part[i];
    const float inv = rsqrt(total / float(H) + EPS[0]);
    for (uint j = tid; j < uint(H); j += 256u) yr[j] = (xr[j] * inv) * gr[j];
)METAL");
    return kernel({mx::contiguous(mx::astype(x, mx::float32)), mx::contiguous(mx::astype(gamma, mx::float32)),
                   mx::array(&eps, {1}, mx::float32)},
                  {{n, c, h}}, {mx::float32}, {256 * n * c, 1, 1}, {256, 1, 1},
                  {{"C", c}, {"H", h}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Hyper-connection mix: mean_{s=0..c-1}(normed[:, s, :] * sigmoid(logits[:, s, :])) -> [n, H] (F32 or BF16).
inline mlx::core::array qwen4_hc_mix(const mlx::core::array& normed, const mlx::core::array& logits,
                                     bool out_bf16 = false) {
    namespace mx = mlx::core;
    const int n = normed.shape(0), c = normed.shape(1), h = normed.shape(2);
    const int l_mode = logits.dtype() == mx::float16 ? 1 : (logits.dtype() == mx::bfloat16 ? 2 : 0);
    auto l_in = l_mode != 0 || logits.dtype() == mx::float32 ? mx::contiguous(logits)
                                                             : mx::contiguous(mx::astype(logits, mx::float32));
    if (h % 4 == 0) {
        static auto kernel4 = mx::fast::metal_kernel("tqllm_qwen4_hc_mix4", {"X", "L"}, {"Y"}, R"METAL(
        const uint i = thread_position_in_grid.x;
        const uint h4 = uint(H4);
        if (i >= uint(N) * h4) return;
        const uint t = i / h4, j = i % h4;
        float4 sum = float4(0.0f);
        for (uint s = 0u; s < uint(C); ++s) {
            const size_t at = (size_t(t) * uint(C) + s) * h4 + j;
            const float4 xv = ((const device float4*)X)[at];
            float4 lv;
            if (LMODE == 1) {
                lv = float4(((const device half4*)L)[at]);
            } else if (LMODE == 2) {
                const ushort4 u = ((const device ushort4*)L)[at];
                lv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                            as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            } else {
                lv = ((const device float4*)L)[at];
            }
            sum += xv / (float4(1.0f) + exp(-lv));
        }
        const float4 outv = sum / float(C);
        if (OBF16) {
            device bfloat16_t* dst = (device bfloat16_t*)Y + i * 4u;
            for (uint e = 0u; e < 4u; ++e) dst[e] = bfloat16_t(outv[e]);
        } else {
            ((device float4*)Y)[i] = outv;
        }
)METAL");
        const int total = n * (h / 4);
        return kernel4({mx::contiguous(mx::astype(normed, mx::float32)), std::move(l_in)},
                       {{n, h}}, {out_bf16 ? mx::bfloat16 : mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                       {{"N", n}, {"C", c}, {"H4", h / 4}, {"LMODE", l_mode}, {"OBF16", int(out_bf16)}},
                       std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_mix", {"X", "L"}, {"Y"}, R"METAL(
    const uint i = thread_position_in_grid.x;
    if (i >= uint(N) * uint(H)) return;
    const uint t = i / uint(H), j = i % uint(H);
    float sum = 0.0f;
    for (uint s = 0u; s < uint(C); ++s) {
        const size_t at = (size_t(t) * uint(C) + s) * uint(H) + j;
        const float lv = float(L[at]);
        sum += X[at] * (1.0f / (1.0f + exp(-lv)));
    }
    const float v = sum / float(C);
    if (OBF16) ((device bfloat16_t*)Y)[i] = bfloat16_t(v);
    else ((device float*)Y)[i] = v;
)METAL");
    const int total = n * h;
    return kernel({mx::contiguous(mx::astype(normed, mx::float32)), std::move(l_in)},
                  {{n, h}}, {out_bf16 ? mx::bfloat16 : mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                  {{"N", n}, {"C", c}, {"H", h}, {"OBF16", int(out_bf16)}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Hyper-connection combine: residual + block_out[:, None, :] * (2 * sigmoid(inject / c))[:, :, None] -> [n, c, H] F32.
inline mlx::core::array qwen4_hc_combine(const mlx::core::array& residual, const mlx::core::array& block_out,
                                         const mlx::core::array& inject) {
    namespace mx = mlx::core;
    const int n = residual.shape(0), c = residual.shape(1), h = residual.shape(2);
    if (h % 4 == 0) {
        static auto kernel4 = mx::fast::metal_kernel("tqllm_qwen4_hc_combine4", {"R", "B", "INJ"}, {"Y"}, R"METAL(
        const uint i = thread_position_in_grid.x;
        const uint h4 = uint(H4);
        if (i >= uint(N) * uint(C) * h4) return;
        const uint t = i / (uint(C) * h4), s = (i / h4) % uint(C), j = i % h4;
        const float scatter = 2.0f / (1.0f + exp(-INJ[t * uint(C) + s] / float(C)));
        const float4 r4 = ((const device float4*)R)[i];
        const float4 b4 = ((const device float4*)B)[size_t(t) * h4 + j];
        ((device float4*)Y)[i] = fma(b4, float4(scatter), r4);
)METAL");
        const int total = n * c * (h / 4);
        return kernel4({mx::contiguous(mx::astype(residual, mx::float32)),
                        mx::contiguous(mx::astype(block_out, mx::float32)),
                        mx::contiguous(mx::astype(inject, mx::float32))},
                       {{n, c, h}}, {mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                       {{"N", n}, {"C", c}, {"H4", h / 4}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_combine", {"R", "B", "INJ"}, {"Y"}, R"METAL(
    const uint i = thread_position_in_grid.x;
    if (i >= uint(N) * uint(C) * uint(H)) return;
    const uint t = i / (uint(C) * uint(H)), s = (i / uint(H)) % uint(C), j = i % uint(H);
    const float scatter = 2.0f / (1.0f + exp(-INJ[t * uint(C) + s] / float(C)));
    Y[i] = R[i] + B[size_t(t) * uint(H) + j] * scatter;
)METAL");
    const int total = n * c * h;
    return kernel({mx::contiguous(mx::astype(residual, mx::float32)),
                   mx::contiguous(mx::astype(block_out, mx::float32)),
                   mx::contiguous(mx::astype(inject, mx::float32))},
                  {{n, c, h}}, {mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                  {{"N", n}, {"C", c}, {"H", h}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused hyper-connection combine + next block per-stream RMSNorm -> {residual_next, normed_next}.
inline std::pair<mlx::core::array, mlx::core::array> qwen4_hc_combine_norm(
    const mlx::core::array& residual, const mlx::core::array& block_out, const mlx::core::array& inject,
    const mlx::core::array& gamma, float eps) {
    namespace mx = mlx::core;
    const int n = residual.shape(0), c = residual.shape(1), h = residual.shape(2);
    if (h % 4 != 0) {
        auto r = qwen4_hc_combine(residual, block_out, inject);
        return {r, qwen4_hc_norm(r, gamma, eps)};
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_combine_norm", {"R", "B", "INJ", "G", "EPS"}, {"YR", "YN"}, R"METAL(
    const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const uint t = row / uint(C), stream = row % uint(C), h4 = uint(H4);
    const float scatter = 2.0f / (1.0f + exp(-INJ[row] / float(C)));
    const device float4* rr = (const device float4*)(R + size_t(row) * uint(H));
    const device float4* br = (const device float4*)(B + size_t(t) * uint(H));
    const device float4* gr = (const device float4*)(G + size_t(stream) * uint(H));
    device float4* yr = (device float4*)(YR + size_t(row) * uint(H));
    device float4* yn = (device float4*)(YN + size_t(row) * uint(H));
    float ss = 0.0f;
    if (h4 <= 512u) {
        float4 reg[2];
        for (uint it = 0u; it < 2u; ++it) {
            const uint j = tid + it * 256u;
            if (j < h4) {
                const float4 rn = fma(br[j], float4(scatter), rr[j]);
                reg[it] = rn;
                ss += dot(rn, rn);
            }
        }
        const float ssum = simd_sum(ss);
        threadgroup float part[8];
        if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += part[i];
        const float inv = rsqrt(total / float(H) + EPS[0]);
        for (uint it = 0u; it < 2u; ++it) {
            const uint j = tid + it * 256u;
            if (j < h4) {
                const float4 rn = reg[it];
                yr[j] = rn;
                yn[j] = (rn * inv) * gr[j];
            }
        }
    } else {
        for (uint j = tid; j < h4; j += 256u) {
            const float4 rn = fma(br[j], float4(scatter), rr[j]);
            yr[j] = rn;
            ss += dot(rn, rn);
        }
        const float ssum = simd_sum(ss);
        threadgroup float part[8];
        if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += part[i];
        const float inv = rsqrt(total / float(H) + EPS[0]);
        for (uint j = tid; j < h4; j += 256u) yn[j] = (yr[j] * inv) * gr[j];
    }
)METAL");
    auto res = kernel({mx::contiguous(mx::astype(residual, mx::float32)),
                       mx::contiguous(mx::astype(block_out, mx::float32)),
                       mx::contiguous(mx::astype(inject, mx::float32)),
                       mx::contiguous(mx::astype(gamma, mx::float32)),
                       mx::array(&eps, {1}, mx::float32)},
                      {{n, c, h}, {n, c, h}}, {mx::float32, mx::float32},
                      {256 * n * c, 1, 1}, {256, 1, 1},
                      {{"C", c}, {"H", h}, {"H4", h / 4}}, std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1]};
}

// PLE signed-root sigmoid gate + broadcast over value [n, H] -> gated [n, c, H] F32.
inline mlx::core::array qwen4_ple_gate_broadcast(const mlx::core::array& kn, const mlx::core::array& qn,
                                                 const mlx::core::array& value) {
    namespace mx = mlx::core;
    const int n = kn.shape(0), c = kn.shape(1), h = kn.shape(2);
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_ple_gate_bcast", {"K", "Q", "V"}, {"Y"}, R"METAL(
    const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const uint t = row / uint(C);
    const device float* kr = K + size_t(row) * uint(H);
    const device float* qr = Q + size_t(row) * uint(H);
    const device float* vr = V + size_t(t) * uint(H);
    device float* yr = Y + size_t(row) * uint(H);
    float sum = 0.0f;
    for (uint j = tid; j < uint(H); j += 256u) sum += kr[j] * qr[j];
    const float ssum = simd_sum(sum);
    threadgroup float part[8];
    if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float gate_sh;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += part[i];
        const float score = total * rsqrt(float(H));
        const float mag = sqrt(max(abs(score), 1e-6f));
        const float sr = score > 0.0f ? mag : (score < 0.0f ? -mag : 0.0f);
        gate_sh = 1.0f / (1.0f + exp(-sr));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = gate_sh;
    for (uint j = tid; j < uint(H); j += 256u) yr[j] = vr[j] * g;
)METAL");
    return kernel({mx::contiguous(mx::astype(kn, mx::float32)),
                   mx::contiguous(mx::astype(qn, mx::float32)),
                   mx::contiguous(mx::astype(value, mx::float32))},
                  {{n, c, h}}, {mx::float32}, {256 * n * c, 1, 1}, {256, 1, 1},
                  {{"C", c}, {"H", h}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// PLE dilated causal conv1d + silu: joined [hist + n, width], weight [width, taps] -> {out [n, width], next_hist [hist, width]}.
inline std::pair<mlx::core::array, mlx::core::array> qwen4_ple_conv(
    const mlx::core::array& pn, const mlx::core::array& history, const mlx::core::array& weight, int taps, int dilation) {
    namespace mx = mlx::core;
    const int n = pn.shape(0), width = pn.shape(1), hist = (taps - 1) * dilation;
    if (history.shape(0) != hist || history.shape(1) != width || weight.shape(0) != width || weight.shape(1) != taps)
        throw std::invalid_argument("qwen4_ple_conv: shape mismatch");
    auto joined = mx::concatenate({mx::astype(history, mx::float32), mx::astype(pn, mx::float32)}, 0);
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_ple_conv", {"J", "W"}, {"Y"}, R"METAL(
    const uint i = thread_position_in_grid.x;
    if (i >= uint(N) * uint(WIDTH)) return;
    const uint t = i / uint(WIDTH), col = i % uint(WIDTH);
    float sum = 0.0f;
    for (uint tap = 0u; tap < uint(TAPS); ++tap) {
        const uint pos = t + tap * uint(DIL);
        sum += J[size_t(pos) * uint(WIDTH) + col] * W[size_t(col) * uint(TAPS) + tap];
    }
    Y[i] = sum / (1.0f + exp(-sum));
)METAL");
    const int total = n * width;
    auto out = kernel({mx::contiguous(joined), mx::contiguous(mx::astype(weight, mx::float32))},
                      {{n, width}}, {mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                      {{"N", n}, {"WIDTH", width}, {"TAPS", taps}, {"DIL", dilation}},
                      std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    auto next_hist = mx::slice(joined, {n, 0}, {n + hist, width});
    return {out, next_hist};
}

// MoE softmax + top-k (ties -> lower index) + renormalize: logits [n, E] F32 -> {ids [n, K] uint32, weights [n, K] F32}.
inline std::pair<mlx::core::array, mlx::core::array> qwen4_moe_topk(const mlx::core::array& logits, int k) {
    namespace mx = mlx::core;
    const int n = logits.shape(0), e = logits.shape(1);
    if (e <= 0 || e > 512 || k <= 0 || k > e) throw std::invalid_argument("qwen4_moe_topk: invalid shape");
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_moe_topk", {"X"}, {"IDS", "WTS"}, R"METAL(
    const uint token = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
    const device float* x = X + size_t(token) * uint(E);
    constexpr uint R = (uint(E) + 31u) / 32u;
    float p[R];
    float m = -INFINITY;
    for (uint r = 0u; r < R; ++r) {
        const uint j = lane + 32u * r;
        const float v = j < uint(E) ? x[j] : -INFINITY;
        p[r] = v;
        m = max(m, v);
    }
    m = simd_max(m);
    float sum = 0.0f;
    for (uint r = 0u; r < R; ++r) {
        const uint j = lane + 32u * r;
        if (j < uint(E)) { p[r] = exp(p[r] - m); sum += p[r]; }
        else p[r] = 0.0f;
    }
    sum = simd_sum(sum);
    for (uint r = 0u; r < R; ++r) p[r] /= sum;
    float sel_sum = 0.0f;
    for (uint i = 0u; i < uint(K); ++i) {
        float best_v = -1.0f;
        uint best_j = uint(E);
        for (uint r = 0u; r < R; ++r) {
            const uint j = lane + 32u * r;
            if (j < uint(E) && (p[r] > best_v || (p[r] == best_v && j < best_j))) { best_v = p[r]; best_j = j; }
        }
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(best_v, d);
            const uint oj = simd_shuffle_xor(best_j, d);
            if (ov > best_v || (ov == best_v && oj < best_j)) { best_v = ov; best_j = oj; }
        }
        if (lane == 0u) {
            IDS[size_t(token) * uint(K) + i] = best_j;
            WTS[size_t(token) * uint(K) + i] = best_v;
        }
        sel_sum += best_v;
        for (uint r = 0u; r < R; ++r) if (lane + 32u * r == best_j) p[r] = -1.0f;
    }
    if (lane == 0u) {
        const float denom = max(sel_sum, 6.103515625e-5f);
        for (uint i = 0u; i < uint(K); ++i) WTS[size_t(token) * uint(K) + i] /= denom;
    }
)METAL");
    auto res = kernel({mx::contiguous(mx::astype(logits, mx::float32))},
                      {{n, k}, {n, k}}, {mx::uint32, mx::float32},
                      {32 * n, 1, 1}, {32, 1, 1}, {{"E", e}, {"K", k}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1]};
}

// Fused softmax top-k + sigmoid(sh_w) from already-computed [n, E + 1] router_sh_packed logits.
inline std::array<mlx::core::array, 3> qwen4_moe_topk_sh(const mlx::core::array& rsh, int experts, int topk) {
    namespace mx = mlx::core;
    const int n = rsh.shape(0), e = experts, k = topk;
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_topk_sh", {"RSH"}, {"IDS", "WTS", "SW"}, R"METAL(
    const uint t = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint R = (uint(E) + 31u) / 32u;
    const device float* row = RSH + size_t(t) * uint(E + 1);
    float v[16];
    float m = -1.0e30f;
    for (uint r = 0u; r < R; ++r) {
        const uint j = lane + 32u * r;
        v[r] = j < uint(E) ? row[j] : -1.0e30f;
        m = max(m, v[r]);
    }
    m = simd_max(m);
    float s = 0.0f;
    float p[16];
    for (uint r = 0u; r < R; ++r) {
        const uint j = lane + 32u * r;
        p[r] = j < uint(E) ? exp(clamp(v[r] - m, -80.0f, 0.0f)) : 0.0f;
        s += p[r];
    }
    s = max(simd_sum(s), 1.0e-30f);
    for (uint r = 0u; r < R; ++r) p[r] /= s;
    float sel_sum = 0.0f;
    for (uint i = 0u; i < uint(K); ++i) {
        float best_v = -1.0f;
        uint best_j = 0xffffffffu;
        for (uint r = 0u; r < R; ++r) {
            const uint j = lane + 32u * r;
            if (j < uint(E) && (p[r] > best_v || (p[r] == best_v && j < best_j))) { best_v = p[r]; best_j = j; }
        }
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(best_v, d);
            const uint oj = simd_shuffle_xor(best_j, d);
            if (ov > best_v || (ov == best_v && oj < best_j)) { best_v = ov; best_j = oj; }
        }
        if (lane == 0u) {
            IDS[size_t(t) * uint(K) + i] = best_j;
            WTS[size_t(t) * uint(K) + i] = best_v;
        }
        sel_sum += best_v;
        for (uint r = 0u; r < R; ++r) if (lane + 32u * r == best_j) p[r] = -1.0f;
    }
    if (lane == 0u) {
        const float denom = max(sel_sum, 6.103515625e-5f);
        for (uint i = 0u; i < uint(K); ++i) WTS[size_t(t) * uint(K) + i] /= denom;
        SW[t] = 1.0f / (1.0f + exp(-clamp(row[E], -80.0f, 80.0f)));
    }
)METAL");
    auto res = kernel({mx::contiguous(mx::astype(rsh, mx::float32))},
                      {{n, k}, {n, k}, {n, 1}}, {mx::uint32, mx::float32, mx::float32},
                      {32 * n, 1, 1}, {32, 1, 1}, {{"E", e}, {"K", k}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1], res[2]};
}

// Fused MoE router + shared_gate_inp + softmax top-k + sigmoid(sh_w) -> {ids [n, K] uint32, wts [n, K] F32, sh_w [n, 1] F32}.
inline std::array<mlx::core::array, 3> qwen4_router_topk_sh(const mlx::core::array& x, const Qwen4Matrix& rsh,
                                                            int experts, int topk) {
    namespace mx = mlx::core;
    const int n = x.shape(0), K = x.shape(1), O = experts + 1;
    if (rsh.bits != 4 || (rsh.mode != "mxfp4" && rsh.mode != "affine") || K % 512 != 0 || K > 4096 ||
        experts <= 0 || experts > 512 || topk <= 0 || topk > experts ||
        rsh.weight.shape(0) != O || rsh.weight.shape(1) * 8 != K || !rsh.scales)
        throw std::invalid_argument("qwen4_router_topk_sh: unsupported dimensions or quant");
    const bool mxfp4 = rsh.mode == "mxfp4";
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qwen4_router_topk_sh", {"X", "W", "S", "B"}, {"IDS", "WTS", "SW"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    threadgroup float x_sh[K];
    const device float4* x4 = (const device float4*)(X + size_t(t) * uint(K));
    threadgroup float4* xs4 = (threadgroup float4*)x_sh;
    for (uint i = tid; i < uint(K) / 4u; i += 256u) xs4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float logits[512];
    const uint wstride = uint(K) / 8u, sstride = uint(K) / uint(GROUP);
    for (uint row = sg; row < uint(E + 1); row += 8u) {
        const device uint* wrow = W + size_t(row) * wstride;
        const device ST* srow = S + size_t(row) * sstride;
        const device ST* brow = B + size_t(row) * sstride;
        float acc = 0.0f;
        for (uint k = lane * 16u; k < uint(K); k += 512u) {
            float xv[16];
            for (int j = 0; j < 16; ++j) xv[j] = x_sh[k + uint(j)];
            acc += q4_dot16<ST, MXFP4, GROUP>(wrow, srow, brow, k, xv);
        }
        const float sum = simd_sum(acc);
        if (lane == 0u) {
            if (row < uint(E)) logits[row] = sum;
            else SW[t] = 1.0f / (1.0f + exp(-sum));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) return;
    constexpr uint R = (uint(E) + 31u) / 32u;
    float p[R];
    float m = -INFINITY;
    for (uint r = 0u; r < R; ++r) {
        const uint j = lane + 32u * r;
        const float v = j < uint(E) ? logits[j] : -INFINITY;
        p[r] = v;
        m = max(m, v);
    }
    m = simd_max(m);
    float sum = 0.0f;
    for (uint r = 0u; r < R; ++r) {
        const uint j = lane + 32u * r;
        if (j < uint(E)) { p[r] = exp(p[r] - m); sum += p[r]; }
        else p[r] = 0.0f;
    }
    sum = simd_sum(sum);
    for (uint r = 0u; r < R; ++r) p[r] /= sum;
    float sel_sum = 0.0f;
    for (uint i = 0u; i < uint(TOPK); ++i) {
        float best_v = -1.0f;
        uint best_j = uint(E);
        for (uint r = 0u; r < R; ++r) {
            const uint j = lane + 32u * r;
            if (j < uint(E) && (p[r] > best_v || (p[r] == best_v && j < best_j))) { best_v = p[r]; best_j = j; }
        }
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(best_v, d);
            const uint oj = simd_shuffle_xor(best_j, d);
            if (ov > best_v || (ov == best_v && oj < best_j)) { best_v = ov; best_j = oj; }
        }
        if (lane == 0u) {
            IDS[size_t(t) * uint(TOPK) + i] = best_j;
            WTS[size_t(t) * uint(TOPK) + i] = best_v;
        }
        sel_sum += best_v;
        for (uint r = 0u; r < R; ++r) if (lane + 32u * r == best_j) p[r] = -1.0f;
    }
    if (lane == 0u) {
        const float denom = max(sel_sum, 6.103515625e-5f);
        for (uint i = 0u; i < uint(TOPK); ++i) WTS[size_t(t) * uint(TOPK) + i] /= denom;
    }
)METAL",
        q4_metal_header());
    const mx::Dtype stype = mxfp4 ? mx::uint8 : rsh.scales->dtype();
    auto b = mxfp4 ? *rsh.scales : *rsh.biases;
    auto res = kernel({mx::contiguous(mx::astype(x, mx::float32)), rsh.weight, *rsh.scales, b},
                      {{n, topk}, {n, topk}, {n, 1}}, {mx::uint32, mx::float32, mx::float32},
                      {256, n, 1}, {256, 1, 1},
                      {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", rsh.group},
                       {"K", K}, {"E", experts}, {"TOPK", topk}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1], res[2]};
}

// Fused HC down+inject projection + silu(low / hc): X [n, K] F32, di [hc_low + hc, K] 4-bit -> {low [n, hc_low], inj [n, hc]}.
inline std::pair<mlx::core::array, mlx::core::array> qwen4_hc_down_inject(
    const mlx::core::array& x, const Qwen4Matrix& di, int hc, int hc_low) {
    namespace mx = mlx::core;
    const int n = x.shape(0), K = x.shape(1), O = hc_low + hc;
    if (di.bits != 4 || (di.mode != "mxfp4" && di.mode != "affine") || K % 512 != 0 ||
        di.weight.shape(0) != O || di.weight.shape(1) * 8 != K || !di.scales)
        throw std::invalid_argument("qwen4_hc_down_inject: invalid dimensions or quant");
    const bool mxfp4 = di.mode == "mxfp4";
    constexpr int kSG = 8, kTO = 4;
    const int sgl = (K % 4096 == 0) ? 8 : ((K % 2048 == 0) ? 4 : ((K % 1024 == 0) ? 2 : 1));
    const int groups = (O + kTO - 1) / kTO;
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qwen4_hc_down_inject", {"X", "W", "S", "B"}, {"LOW", "INJ"}, R"METAL(
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint o0 = threadgroup_position_in_grid.x * uint(TO);
    if (o0 >= uint(O)) return;
    const uint wstride = uint(K) / 8u, sstride = uint(K) / uint(GROUP);
    const device float* xrow = X + size_t(t) * uint(K);
    const uint ks = uint(K) / uint(SGL);
    const uint k0 = (sg % uint(SGL)) * ks, k1 = k0 + ks;
    float acc[TO];
    for (int i = 0; i < TO; ++i) acc[i] = 0.0f;
    if (sg < uint(SGL)) {
        for (uint k = k0 + lane * 16u; k < k1; k += 512u) {
            float xv[16];
            q4_load_x16(xrow + k, xv);
            for (int i = 0; i < TO; ++i) {
                const uint row = o0 + uint(i);
                if (row >= uint(O)) continue;
                acc[i] += q4_dot16<ST, MXFP4, GROUP>(W + size_t(row) * wstride, S + size_t(row) * sstride,
                                                     B + size_t(row) * sstride, k, xv);
            }
        }
    }
    threadgroup float part[8 * TO];
    for (int i = 0; i < TO; ++i) {
        const float sum = simd_sum(acc[i]);
        if (lane == 0u && sg < uint(SGL)) part[sg * uint(TO) + uint(i)] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < uint(TO)) {
        const uint row = o0 + lane;
        if (row < uint(O)) {
            float sum = 0.0f;
            for (uint s = 0u; s < uint(SGL); ++s) sum += part[s * uint(TO) + lane];
            if (row < uint(HCL)) {
                const float v = sum / float(HC);
                LOW[size_t(t) * uint(HCL) + row] = v / (1.0f + exp(-v));
            } else {
                INJ[size_t(t) * uint(HC) + (row - uint(HCL))] = sum;
            }
        }
    }
)METAL",
        q4_metal_header());
    const mx::Dtype stype = mxfp4 ? mx::uint8 : di.scales->dtype();
    auto b = mxfp4 ? *di.scales : *di.biases;
    auto res = kernel({mx::contiguous(mx::astype(x, mx::float32)), di.weight, *di.scales, b},
                      {{n, hc_low}, {n, hc}}, {mx::float32, mx::float32},
                      {groups * 32 * kSG, n, 1}, {32 * kSG, 1, 1},
                      {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", di.group},
                       {"K", K}, {"O", O}, {"HC", hc}, {"HCL", hc_low}, {"SG", kSG}, {"SGL", sgl}, {"TO", kTO}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1]};
}

// Fused HC up projection + sigmoid mix over streams: X [n, hc, H] F32, LOW [n, hc_low] F32, up [hc * H, hc_low] 4-bit -> [n, H] F32.
inline mlx::core::array qwen4_hc_up_mix(const mlx::core::array& x, const mlx::core::array& low, const Qwen4Matrix& up) {
    namespace mx = mlx::core;
    const int n = x.shape(0), hc = x.shape(1), H = x.shape(2), hc_low = low.shape(1);
    if (up.bits != 4 || (up.mode != "mxfp4" && up.mode != "affine") || hc_low <= 0 || hc_low > 512 ||
        hc_low % 8 != 0 || up.weight.shape(0) != hc * H || up.weight.shape(1) * 8 != hc_low || !up.scales)
        throw std::invalid_argument("qwen4_hc_up_mix: invalid dimensions or quant");
    const bool mxfp4 = up.mode == "mxfp4";
    const int sstride = std::max(1, hc_low / up.group);
    const mx::Dtype stype = mxfp4 ? mx::uint8 : up.scales->dtype();
    auto b = mxfp4 ? *up.scales : *up.biases;
    if (hc_low % 32 == 0) {
        constexpr int kSG = 8;
        const int gx = (H + kSG * 4 - 1) / (kSG * 4);
        static auto kernel4 = mx::fast::metal_kernel(
            "tqllm_qwen4_hc_up_mix_u4", {"X", "LOW", "W", "S", "B"}, {"Y"}, R"METAL(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint gr = lane >> 3, sub = lane & 7u;
        const uint t = threadgroup_position_in_grid.y;
        const uint j = threadgroup_position_in_grid.x * (uint(SG) * 4u) + sg * 4u + gr;
        threadgroup float lsh[512];
        for (uint i = tid; i < uint(HCL); i += uint(SG) * 32u) lsh[i] = LOW[size_t(t) * uint(HCL) + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j >= uint(H)) return;
        const uint wstride = uint(HCL) >> 3, u4stride = uint(HCL) >> 5;
        float mix = 0.0f;
        for (uint s = 0u; s < uint(HC); ++s) {
            const uint row = s * uint(H) + j;
            const device uint4* wrow = (const device uint4*)(W + size_t(row) * wstride);
            const device ST* srow = S + size_t(row) * uint(SS);
            const device ST* brow = B + size_t(row) * uint(SS);
            float acc = 0.0f;
            for (uint g = sub; g < u4stride; g += 8u) {
                const uint4 cw4 = wrow[g];
                const uint k = g * 32u;
                const uint cw[4] = {cw4.x, cw4.y, cw4.z, cw4.w};
                if (MXFP4) {
                    const float sc = q4_e8m0(uint(srow[k >> 5]));
                    float p = 0.0f;
                    for (int q = 0; q < 4; ++q) {
                        const uint w = cw[q];
                        const threadgroup float* lp = lsh + k + uint(q) * 8u;
                        for (int e = 0; e < 8; ++e) p = fma(lp[e], float(Q4_E2M1[(w >> (4 * e)) & 15u]), p);
                    }
                    acc += p * sc;
                } else {
                    const float sc = float(srow[k / uint(GROUP)]);
                    const float bi = float(brow[k / uint(GROUP)]);
                    float p = 0.0f, sx = 0.0f;
                    for (int q = 0; q < 4; ++q) {
                        const uint w = cw[q];
                        const threadgroup float* lp = lsh + k + uint(q) * 8u;
                        for (int e = 0; e < 8; ++e) {
                            const float lv = lp[e];
                            sx += lv;
                            p = fma(lv, float((w >> (4 * e)) & 15u), p);
                        }
                    }
                    acc += fma(p, sc, sx * bi);
                }
            }
            acc += simd_shuffle_xor(acc, 1u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 4u);
            if (sub == 0u) {
                const float xv = X[(size_t(t) * uint(HC) + s) * uint(H) + j];
                mix += xv * (1.0f / (1.0f + exp(-acc)));
            }
        }
        if (sub == 0u) Y[size_t(t) * uint(H) + j] = mix / float(HC);
)METAL",
            q4_metal_header());
        return kernel4({mx::contiguous(mx::astype(x, mx::float32)), mx::contiguous(mx::astype(low, mx::float32)),
                        up.weight, *up.scales, b},
                       {{n, H}}, {mx::float32}, {gx * 32 * kSG, n, 1}, {32 * kSG, 1, 1},
                       {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", up.group},
                        {"SS", sstride}, {"H", H}, {"HC", hc}, {"HCL", hc_low}, {"SG", kSG}},
                       std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    constexpr int kSG = 8;
    const int gx = (H + kSG - 1) / kSG;
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qwen4_hc_up_mix", {"X", "LOW", "W", "S", "B"}, {"Y"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint j = threadgroup_position_in_grid.x * uint(SG) + sg;
    threadgroup float lsh[512];
    for (uint i = tid; i < uint(HCL); i += uint(SG) * 32u) lsh[i] = LOW[size_t(t) * uint(HCL) + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= uint(H)) return;
    const uint wstride = uint(HCL) / 8u;
    float mix = 0.0f;
    for (uint s = 0u; s < uint(HC); ++s) {
        const uint row = s * uint(H) + j;
        const device uint* wrow = W + size_t(row) * wstride;
        const device ST* srow = S + size_t(row) * uint(SS);
        const device ST* brow = B + size_t(row) * uint(SS);
        float acc = 0.0f;
        for (uint w = lane; w < wstride; w += 32u) {
            const uint cw = wrow[w], k = w * 8u;
            if (MXFP4) {
                const float sc = q4_e8m0(uint(srow[k / 32u]));
                float p = 0.0f;
                for (int e = 0; e < 8; ++e) p = fma(lsh[k + uint(e)], float(Q4_E2M1[(cw >> (4 * e)) & 15u]), p);
                acc += p * sc;
            } else {
                const float sc = float(srow[k / uint(GROUP)]);
                const float bi = float(brow[k / uint(GROUP)]);
                float p = 0.0f, sx = 0.0f;
                for (int e = 0; e < 8; ++e) {
                    const float lv = lsh[k + uint(e)];
                    sx += lv;
                    p = fma(lv, float((cw >> (4 * e)) & 15u), p);
                }
                acc += fma(p, sc, sx * bi);
            }
        }
        const float logit = simd_sum(acc);
        if (lane == 0u) {
            const float xv = X[(size_t(t) * uint(HC) + s) * uint(H) + j];
            mix += xv * (1.0f / (1.0f + exp(-logit)));
        }
    }
    if (lane == 0u) Y[size_t(t) * uint(H) + j] = mix / float(HC);
)METAL",
        q4_metal_header());
    return kernel({mx::contiguous(mx::astype(x, mx::float32)), mx::contiguous(mx::astype(low, mx::float32)),
                   up.weight, *up.scales, b},
                  {{n, H}}, {mx::float32}, {gx * 32 * kSG, n, 1}, {32 * kSG, 1, 1},
                  {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", up.group},
                   {"SS", sstride}, {"H", H}, {"HC", hc}, {"HCL", hc_low}, {"SG", kSG}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// HF GDN value-head order g * (vh / kh) + r -> gdn.cpp tiled order r * kh + g:
// tiled[j] comes from hf[ (j % kh) * (vh / kh) + j / kh ].
inline mlx::core::array qwen4_gdn_tiled_order(int kh, int vh) {
    namespace mx = mlx::core;
    std::vector<uint32_t> order(static_cast<size_t>(vh));
    const int ratio = vh / kh;
    for (int j = 0; j < vh; ++j) order[size_t(j)] = uint32_t((j % kh) * ratio + j / kh);
    return mx::array(order.data(), {vh}, mx::uint32);
}

inline mlx::core::array qwen4_permute_rows(const mlx::core::array& a, int kh, int vh, int block, int row_offset = 0) {
    namespace mx = mlx::core;
    const int ratio = vh / kh;
    std::vector<int32_t> idx(size_t(a.shape(0)));
    for (int i = 0; i < a.shape(0); ++i) idx[size_t(i)] = i;
    for (int j = 0; j < vh; ++j) {
        const int src_h = (j % kh) * ratio + j / kh;
        for (int b = 0; b < block; ++b) idx[size_t(row_offset + j * block + b)] = row_offset + src_h * block + b;
    }
    return mx::take(a, mx::array(idx.data(), {a.shape(0)}, mx::int32), 0);
}

inline Qwen4Matrix qwen4_permute_matrix_rows(const Qwen4Matrix& m, int kh, int vh, int block, int row_offset = 0) {
    Qwen4Matrix out = m;
    out.weight = qwen4_permute_rows(m.weight, kh, vh, block, row_offset);
    if (m.scales) out.scales = qwen4_permute_rows(*m.scales, kh, vh, block, row_offset);
    if (m.biases) out.biases = qwen4_permute_rows(*m.biases, kh, vh, block, row_offset);
    return out;
}

inline Qwen4Matrix qwen4_permute_matrix_cols(const Qwen4Matrix& m, int kh, int vh, int hd) {
    namespace mx = mlx::core;
    const int ratio = vh / kh;
    auto perm_axis1 = [&](const mx::array& a, int chunk) {
        std::vector<int32_t> idx;
        idx.reserve(size_t(vh * chunk));
        for (int j = 0; j < vh; ++j) {
            const int src_h = (j % kh) * ratio + j / kh;
            for (int c = 0; c < chunk; ++c) idx.push_back(src_h * chunk + c);
        }
        return mx::take(a, mx::array(idx.data(), {int(idx.size())}, mx::int32), 1);
    };
    Qwen4Matrix out = m;
    if (m.bits == 0) {
        out.weight = perm_axis1(m.weight, hd);
        return out;
    }
    const int words_per_head = (hd * m.bits) / 32;
    if (hd % m.group) throw std::invalid_argument("qwen4_permute_matrix_cols: head_dim not divisible by group");
    const int groups_per_head = hd / m.group;
    out.weight = perm_axis1(m.weight, words_per_head);
    if (m.scales) out.scales = perm_axis1(*m.scales, groups_per_head);
    if (m.biases) out.biases = perm_axis1(*m.biases, groups_per_head);
    return out;
}

struct HostMlxRowTable {
    struct MappedFile {
        void* base = nullptr;
        size_t len = 0;
        ~MappedFile() {
            if (base && base != MAP_FAILED) ::munmap(base, len);
        }
    };
    struct Shard {
        uint64_t row_end = 0;
        const uint8_t* w = nullptr;
        const uint8_t* s = nullptr;
        const uint8_t* b = nullptr;
    };
    std::vector<std::shared_ptr<MappedFile>> maps;
    std::vector<Shard> shards;
    uint64_t total_rows = 0;
    int cols = 0, group = 32, bits = 4;
    bool mxfp4 = true, s_bf16 = false;
    size_t w_row_bytes = 0, s_row_bytes = 0;

    static float bf16_f32(uint16_t u) {
        uint32_t v = uint32_t(u) << 16;
        float f;
        std::memcpy(&f, &v, 4);
        return f;
    }
    static float f16_f32(uint16_t h) {
        const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu, v = 0;
        if (exp == 0) {
            if (mant) {
                exp = 113;
                while (!(mant & 0x0400u)) { mant <<= 1; --exp; }
                v = sign | (exp << 23) | ((mant & 0x03FFu) << 13);
            } else v = sign;
        } else if (exp == 31) {
            v = sign | 0x7F800000u | (mant << 13);
        } else {
            v = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float f;
        std::memcpy(&f, &v, 4);
        return f;
    }
    static float e8m0_f32(uint8_t b) {
        uint32_t u = b ? (uint32_t(b) << 23) : (1u << 23);
        float f;
        std::memcpy(&f, &u, 4);
        return b ? f : 0.5f * f;
    }

    void decode_range(const std::vector<uint32_t>& ids, size_t lo, size_t hi, float* out) const {
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        const size_t groups = size_t(cols / group), words = size_t(group / 8);
        for (size_t i = lo; i < hi; ++i) {
            const uint64_t row = ids[i];
            if (row >= total_rows) throw std::runtime_error("qwen4 MLX: PLE row index out of range");
            const auto it = std::upper_bound(shards.begin(), shards.end(), row,
                                             [](uint64_t r, const Shard& s) { return r < s.row_end; });
            const size_t idx = size_t(it - shards.begin());
            const uint64_t prev_end = idx ? shards[idx - 1].row_end : 0;
            const uint64_t local = row - prev_end;
            const auto& sh = shards[idx];
            const uint8_t* wp = sh.w + local * w_row_bytes;
            const uint8_t* sp = sh.s + local * s_row_bytes;
            const uint8_t* bp = mxfp4 ? nullptr : (sh.b + local * s_row_bytes);
            float* dst = out + i * size_t(cols);
            for (size_t g = 0; g < groups; ++g) {
                float sc = 0.0f, bi = 0.0f;
                if (mxfp4) {
                    sc = e8m0_f32(sp[g]);
                } else {
                    uint16_t su = 0, bu = 0;
                    std::memcpy(&su, sp + 2 * g, 2);
                    std::memcpy(&bu, bp + 2 * g, 2);
                    sc = s_bf16 ? bf16_f32(su) : f16_f32(su);
                    bi = s_bf16 ? bf16_f32(bu) : f16_f32(bu);
                }
                for (size_t w = 0; w < words; ++w) {
                    uint32_t cw = 0;
                    std::memcpy(&cw, wp + (g * words + w) * 4, 4);
                    for (int e = 0; e < 8; ++e) {
                        const uint32_t nib = (cw >> (4 * e)) & 15u;
                        const size_t col = g * size_t(group) + w * 8 + size_t(e);
                        dst[col] = mxfp4 ? kE2M1[nib] * sc : float(nib) * sc + bi;
                    }
                }
            }
        }
    }

    mlx::core::array gather(const std::vector<uint32_t>& ids) const {
        namespace mx = mlx::core;
        const size_t n = ids.size();
        std::vector<float> out(n * size_t(cols));
        const size_t nt = n >= 16 ? std::min<size_t>(8, n / 8) : 1;
        if (nt <= 1) {
            decode_range(ids, 0, n, out.data());
        } else {
            std::vector<std::thread> workers;
            workers.reserve(nt - 1);
            const size_t chunk = (n + nt - 1) / nt;
            for (size_t t = 1; t < nt; ++t) {
                const size_t lo = t * chunk, hi = std::min(n, lo + chunk);
                if (lo < hi) {
                    workers.emplace_back([&, lo, hi]() { decode_range(ids, lo, hi, out.data()); });
                }
            }
            decode_range(ids, 0, std::min(n, chunk), out.data());
            for (auto& th : workers) th.join();
        }
        return mx::array(out.data(), {int(n), cols}, mx::float32);
    }
};

inline std::vector<uint32_t> qwen4_read_draft_vocab(const std::string& path, int vocab_size) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("qwen4 MLX: cannot open draft vocab " + path);
    std::string magic;
    size_t v = 0, k = 0;
    in >> magic >> v >> k;
    if (!in || magic != "llama-mtp-vocab-v1" || k == 0)
        throw std::runtime_error("qwen4 MLX: invalid draft vocab header in " + path);
    if (vocab_size > 0 && v > size_t(vocab_size))
        throw std::runtime_error("qwen4 MLX: draft vocab size exceeds model vocabulary");
    std::vector<uint32_t> ids(k);
    for (size_t i = 0; i < k; ++i) {
        uint64_t id = 0;
        in >> id;
        if (!in || (vocab_size > 0 && id >= uint64_t(vocab_size)))
            throw std::runtime_error("qwen4 MLX: draft vocab token id out of range in " + path);
        ids[i] = uint32_t(id);
    }
    return ids;
}

inline std::optional<Qwen4Matrix> qwen4_slice_rows(const Qwen4Matrix& src, const mlx::core::array& row_ids) {
    namespace mx = mlx::core;
    if (!src.gguf) {
        if (src.weight.size() <= 1) return std::nullopt;
        auto w = mx::take(src.weight, row_ids, 0);
        std::optional<mx::array> s, b;
        if (src.scales) s = mx::take(*src.scales, row_ids, 0);
        if (src.biases) b = mx::take(*src.biases, row_ids, 0);
        return Qwen4Matrix{std::move(w), std::move(s), std::move(b), src.group, src.bits, src.mode, std::nullopt, std::nullopt};
    }
    std::optional<Matrix> gm;
    std::visit([&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, mx::array>) {
            gm = Matrix(mx::take(v, row_ids, 0));
        } else if constexpr (std::is_same_v<T, Q6Weights>) {
            gm = Matrix(Q6Weights{mx::take(v.blocks, row_ids, 0)});
        } else if constexpr (std::is_same_v<T, Q8Weights>) {
            gm = Matrix(Q8Weights{mx::take(v.blocks, row_ids, 0)});
        } else if constexpr (std::is_same_v<T, KQuantWeights>) {
            gm = Matrix(KQuantWeights{mx::take(v.blocks, row_ids, 0), v.type});
        } else if constexpr (std::is_same_v<T, AffineWeights>) {
            gm = Matrix(AffineWeights{mx::take(v.blocks, row_ids, 0), mx::take(v.scales, row_ids, 0),
                                      mx::take(v.biases, row_ids, 0), v.group, v.bits, v.rotated});
        } else if constexpr (std::is_same_v<T, Tq4Weights>) {
            gm = Matrix(Tq4Weights{mx::take(v.codes, row_ids, 0), mx::take(v.scales, row_ids, 0), v.integer_levels});
        }
    }, *src.gguf);
    if (!gm) return std::nullopt;
    return Qwen4Matrix{mx::array(0.0f), std::nullopt, std::nullopt, 0, 0, "", std::move(gm), std::nullopt};
}

inline Qwen4Matrix qwen4_concat_cols(const Qwen4Matrix& a, const Qwen4Matrix& b) {
    namespace mx = mlx::core;
    if (a.gguf || b.gguf) throw std::runtime_error("qwen4 MLX: qwen4_concat_cols requires MLX/BF16 matrices");
    if (a.bits == b.bits && a.group == b.group && a.mode == b.mode) {
        auto w = mx::concatenate({a.weight, b.weight}, 1);
        std::optional<mx::array> s, bi;
        if (a.scales && b.scales) s = mx::concatenate({*a.scales, *b.scales}, 1);
        if (a.biases && b.biases) bi = mx::concatenate({*a.biases, *b.biases}, 1);
        return Qwen4Matrix{std::move(w), std::move(s), std::move(bi), a.group, a.bits, a.mode, std::nullopt, std::nullopt};
    }
    auto da = a.bits == 0 ? mx::astype(a.weight, mx::bfloat16)
                          : mx::astype(mx::dequantize(a.weight, *a.scales, a.biases, a.group, a.bits, a.mode), mx::bfloat16);
    auto db = b.bits == 0 ? mx::astype(b.weight, mx::bfloat16)
                          : mx::astype(mx::dequantize(b.weight, *b.scales, b.biases, b.group, b.bits, b.mode), mx::bfloat16);
    return Qwen4Matrix{mx::concatenate({da, db}, 1), std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt};
}

inline mlx::core::array read_st_tensor(const SafeTensor& t) {
    namespace mx = mlx::core;
    mx::Shape shape;
    for (auto d : t.shape) {
        if (!d || d > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("qwen4 MLX: oversized tensor shape");
        shape.push_back(int(d));
    }
    if (t.bytes > uint64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("qwen4 MLX: tensor exceeds 2 GB");
    auto bytes = safetensors_read(t);
    mx::array raw(reinterpret_cast<const uint8_t*>(bytes.data()), {int(bytes.size())}, mx::uint8);
    if (t.dtype == "U32") return mx::reshape(mx::view(raw, mx::uint32), shape);
    if (t.dtype == "U8" || t.dtype == "F8_E4M3" || t.dtype == "F8_E4M3FN") return mx::reshape(raw, shape);
    if (t.dtype == "BF16") return mx::reshape(mx::view(raw, mx::bfloat16), shape);
    if (t.dtype == "F16") return mx::reshape(mx::view(raw, mx::float16), shape);
    if (t.dtype == "F32") return mx::reshape(mx::view(raw, mx::float32), shape);
    if (t.dtype == "I64") return mx::reshape(mx::view(raw, mx::int64), shape);
    if (t.dtype == "I32") return mx::reshape(mx::view(raw, mx::int32), shape);
    throw std::runtime_error("qwen4 MLX: unsupported safetensors dtype " + t.dtype);
}

inline std::vector<uint64_t> read_i64_vec(const SafeTensor& t) {
    if (t.dtype != "I64") throw std::runtime_error("qwen4 MLX: expected I64 array");
    const auto bytes = safetensors_read(t);
    std::vector<uint64_t> out(bytes.size() / 8);
    for (size_t i = 0; i < out.size(); ++i) {
        int64_t v = 0;
        std::memcpy(&v, bytes.data() + 8 * i, 8);
        if (v < 0) throw std::runtime_error("qwen4 MLX: negative PLE metadata entry");
        out[i] = uint64_t(v);
    }
    return out;
}

inline std::vector<uint64_t> gguf_u64_arr(const GgufFile& f, const std::string& key) {
    const auto it = f.kv.find(key);
    if (it == f.kv.end()) throw std::runtime_error("qwen4 MLX: missing GGUF key " + key);
    std::vector<uint64_t> out;
    out.reserve(it->second.arr.size());
    for (double x : it->second.arr) out.push_back(uint64_t(x));
    return out;
}

struct QuantSpec {
    int bits = 4;
    int group = 32;
    std::string mode = "mxfp4";
};

inline QuantSpec quant_spec_for(const Json* qroot, const std::string& module, const SafeTensor& w) {
    QuantSpec s;
    if (w.dtype != "U32") {
        s.bits = 0;
        s.group = 0;
        s.mode.clear();
        return s;
    }
    auto apply = [&](const Json* obj) {
        if (!obj || obj->kind != Json::Object) return;
        if (const auto* b = obj->get("bits")) s.bits = int(b->num);
        if (const auto* g = obj->get("group_size")) s.group = int(g->num);
        if (const auto* m = obj->get("mode")) s.mode = m->str;
    };
    apply(qroot);
    if (qroot) apply(qroot->get(module.c_str()));
    return s;
}

inline mlx::core::array st_read(const std::map<std::string, SafeTensor>& index, const std::string& name) {
    auto it = index.find(name);
    if (it == index.end()) throw std::runtime_error("qwen4 MLX: missing tensor " + name);
    auto a = read_st_tensor(it->second);
    mlx::core::eval(a);
    return a;
}

inline Qwen4Matrix st_mat(const std::map<std::string, SafeTensor>& index, const Json* qroot, const std::string& module) {
    namespace mx = mlx::core;
    const auto it = index.find(module + ".weight");
    if (it == index.end()) throw std::runtime_error("qwen4 MLX: missing matrix " + module + ".weight");
    const QuantSpec qs = quant_spec_for(qroot, module, it->second);
    auto w = read_st_tensor(it->second);
    if (qs.bits == 0) {
        mx::eval(w);
        return Qwen4Matrix{std::move(w), std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt};
    }
    auto s = st_read(index, module + ".scales");
    std::optional<mx::array> b;
    if (index.count(module + ".biases")) b = st_read(index, module + ".biases");
    mx::eval(w, s);
    if (b) mx::eval(*b);
    return Qwen4Matrix{std::move(w), std::move(s), std::move(b), qs.group, qs.bits, qs.mode, std::nullopt, std::nullopt};
}

inline mlx::core::array st_vec(const std::map<std::string, SafeTensor>& index, const std::string& name) {
    auto a = mlx::core::astype(st_read(index, name), mlx::core::float32);
    mlx::core::eval(a);
    return a;
}

inline mlx::core::array st_norm(const std::map<std::string, SafeTensor>& index, const std::string& name) {
    auto a = mlx::core::add(st_vec(index, name), mlx::core::array(1.0f));
    mlx::core::eval(a);
    return a;
}

inline mlx::core::array st_conv(const std::map<std::string, SafeTensor>& index, const std::string& name, int width, int k) {
    namespace mx = mlx::core;
    auto a = st_vec(index, name);
    if (a.ndim() == 3) {
        if ((a.shape(1) == 1 || a.shape(2) == 1) && a.shape(0) == width) a = mx::reshape(a, {width, k});
        else if (a.shape(0) == 1) a = mx::transpose(mx::reshape(a, {k, width}));
    } else if (a.ndim() == 2 && a.shape(0) == k && a.shape(1) == width) {
        a = mx::transpose(a);
    }
    if (a.shape() != mx::Shape{width, k})
        throw std::runtime_error("qwen4 MLX: unexpected conv1d shape for " + name);
    mx::eval(a);
    return a;
}

struct HostRowTable {
    std::vector<uint8_t> raw;
    uint32_t type = 0;
    uint64_t rows = 0, cols = 0, row_bytes = 0;

    mlx::core::array gather(const std::vector<uint32_t>& ids) const {
        namespace mx = mlx::core;
        const size_t n = ids.size();
        std::vector<float> out(n * size_t(cols));
        for (size_t i = 0; i < n; ++i) {
            if (uint64_t(ids[i]) >= rows) throw std::runtime_error("qwen4 MLX: row table index out of range");
            dequantize_host(type, raw.data() + size_t(ids[i]) * size_t(row_bytes),
                            out.data() + i * size_t(cols), int64_t(cols));
        }
        return mx::array(out.data(), {int(n), int(cols)}, mx::float32);
    }
};

}  // namespace tqllm::mlx_backend
