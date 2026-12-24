#pragma once
// Metal/MLX primitives for Qwen4-35B-A3B: hyper-connections, PLE (gated + dilated conv1d),
// exact softmax top-k MoE routing, and GDN key-head -> tiled-head weight permutation.
#include "weights.hpp"
#include "contig_rc.hpp"
#include "kernel_rows.hpp"
#include "dequant.hpp"
#include "nax_affine.hpp"
#include "matrix_unit.hpp"
#include "qmv_rows.hpp"
#include "tq4.hpp"
#include "q6.hpp"
#include "safetensors.hpp"
#include "hf_folder.hpp"
#include "shape_constants.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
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
// The row math of every 4-bit decode / verify product, shared by the one-row and the n-row kernels so a verify row
// reduces in its decode step's order (#163). 16 weights cw (scale sc, bias bi; MXFP4: sc only) dot xv.
template <bool MXFP4>
inline float q4_dot16_w(uint2 cw, float sc, float bi, thread const float* xv) {
    if (MXFP4) {
        float acc = 0.0f;
        for (int i = 0; i < 8; ++i) acc = fma(xv[i], float(Q4_E2M1[(cw.x >> (4 * i)) & 15u]), acc);
        for (int i = 0; i < 8; ++i) acc = fma(xv[8 + i], float(Q4_E2M1[(cw.y >> (4 * i)) & 15u]), acc);
        return acc * sc;
    }
    float acc = 0.0f, sx = 0.0f;
    for (int i = 0; i < 8; ++i) {
        sx += xv[i] + xv[8 + i];
        acc = fma(xv[i], float((cw.x >> (4 * i)) & 15u), acc);
        acc = fma(xv[8 + i], float((cw.y >> (4 * i)) & 15u), acc);
    }
    return fma(acc, sc, sx * bi);
}
// 32 weights cw4 (one quant group of a 32-column block) dot lp, the same way for one row or n rows
template <bool MXFP4>
inline float q4_dot32_tg(uint4 cw4, float sc, float bi, const threadgroup float* lp) {
    const uint cw[4] = {cw4.x, cw4.y, cw4.z, cw4.w};
    float p = 0.0f, sx = 0.0f;
    for (int q = 0; q < 4; ++q) {
        const uint w = cw[q];
        for (int e = 0; e < 8; ++e) {
            const float lv = lp[q * 8 + e];
            if (MXFP4) {
                p = fma(lv, float(Q4_E2M1[(w >> (4 * e)) & 15u]), p);
            } else {
                sx += lv;
                p = fma(lv, float((w >> (4 * e)) & 15u), p);
            }
        }
    }
    return MXFP4 ? p * sc : fma(p, sc, sx * bi);
}
template <typename S, bool MXFP4, int GROUP>
inline float q4_dot16(const device uint* wrow, const device S* srow, const device S* brow,
                      uint k, thread const float* xv) {
    const uint2 cw = *(const device uint2*)(wrow + k / 8u);
    if (MXFP4) return q4_dot16_w<true>(cw, q4_e8m0(uint(srow[k / 32u])), 0.0f, xv);
    return q4_dot16_w<false>(cw, float(srow[k / uint(GROUP)]), float(brow[k / uint(GROUP)]), xv);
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

inline bool qwen4_maybe_nax_padded(Qwen4Matrix& m, bool drop_source = false) {
    namespace mx = mlx::core;
    if (!m5_matrix_unit() || m.nax) return m.nax.has_value();
    if (m.gguf || m.bits != 4 || !m.scales) return qwen4_maybe_nax(m, drop_source);
    const int rows = m.weight.shape(0), cols = m.weight.shape(1) * 8;
    const int pad = ((rows + 127) / 128) * 128 - rows;
    if (pad == 0) return qwen4_maybe_nax(m, drop_source);
    if (rows <= 0 || cols % 64 != 0) return false;
    auto w = mx::concatenate({m.weight, mx::zeros({pad, m.weight.shape(1)}, m.weight.dtype())}, 0);
    auto s = mx::concatenate({*m.scales, mx::zeros({pad, m.scales->shape(1)}, m.scales->dtype())}, 0);
    if (m.mode == "mxfp4" && m.group == 32 && m.scales->dtype() == mx::uint8) {
        m.nax = nax_mxfp4_from_quantized(w, s);
    } else if (m.mode == "affine" && (m.group == 64 || m.group == 128) && m.biases &&
               m.scales->dtype() == mx::bfloat16 && m.biases->dtype() == mx::bfloat16) {
        auto b = mx::concatenate({*m.biases, mx::zeros({pad, m.biases->shape(1)}, m.biases->dtype())}, 0);
        m.nax = nax_affine_from_quantized(w, s, b, m.group);
    }
    if (m.nax && drop_source && !m.nax->q6) {
        m.weight = mx::array(0.0f);
        m.scales.reset();
        m.biases.reset();
    }
    return m.nax.has_value();
}

inline mlx::core::array q4_rows_scalar(int rows) {
    if (rows >= 1 && rows <= 16) {
        static auto* cache = [] {
            std::vector<mlx::core::array> tmp;
            tmp.reserve(16);
            for (int32_t i = 1; i <= 16; ++i) {
                tmp.push_back(mlx::core::array(&i, {1}, mlx::core::int32));
                mlx::core::eval(tmp.back());
            }
            return new std::vector<mlx::core::array>(std::move(tmp));
        }();
        return (*cache)[size_t(rows - 1)];
    }
    return kernel_rows(rows);
}

inline mlx::core::array qwen4_linear(const Qwen4Matrix& w, const mlx::core::array& x) {
    namespace mx = mlx::core;
    const int m = x.shape(0);
    if (!w.gguf && w.bits == 4 && w.scales && w.weight.size() > 1 && (!w.nax || m > 32)) {
        auto in = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
        auto y = quantized_matmul_rows(in, w.weight, *w.scales, w.biases, w.group, w.bits, w.mode);
        return y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32);
    }
    if (w.nax) {
        if (m <= 32) return nax_affine_matmul(*w.nax, x, false, false, 0);
        if (!w.nax->q6 && w.nax->group % 32 == 0 && w.nax->columns % 64 == 0)
            return mx::astype(nax_affine_prefill(*w.nax, x, 0, std::nullopt, 32, 64, 4, 1, 1, 1), mx::float32);
        return nax_affine_matmul(*w.nax, x, false, false, 0);
    }
    if (w.gguf) return linear(*w.gguf, x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32));
    if (w.bits == 0) {
        auto y = mx::matmul(mx::astype(x, w.weight.dtype()), mx::transpose(w.weight));
        return y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32);
    }
    auto in = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    auto y = quantized_matmul_rows(in, w.weight, *w.scales, w.biases, w.group, w.bits, w.mode);
    return y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32);
}

inline mlx::core::array qwen4_linear_bf16(const Qwen4Matrix& w, const mlx::core::array& x) {
    namespace mx = mlx::core;
    const int m = x.shape(0);
    if (!w.gguf && w.bits == 4 && w.scales && w.weight.size() > 1 && (!w.nax || m > 32)) {
        auto in = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
        auto y = quantized_matmul_rows(in, w.weight, *w.scales, w.biases, w.group, w.bits, w.mode);
        return y.dtype() == mx::bfloat16 ? y : mx::astype(y, mx::bfloat16);
    }
    if (w.nax && m <= 32)
        return nax_affine_matmul(*w.nax, x, true, false, 2);
    auto y = qwen4_linear(w, x);
    return y.dtype() == mx::bfloat16 ? y : mx::astype(y, mx::bfloat16);
}

inline mlx::core::array qwen4_linear_f16(const Qwen4Matrix& w, const mlx::core::array& x) {
    const int m = x.shape(0);
    if (m > 32 && w.nax && !w.nax->q6 && w.nax->group % 32 == 0 && w.nax->columns % 64 == 0)
        return nax_affine_prefill(*w.nax, x, 0, std::nullopt, 32, 64, 4, 1, 1, 1);
    if (m <= 32 && w.nax)
        return nax_affine_matmul(*w.nax, x, false, false, 1);
    return qwen4_linear(w, x);
}

inline std::tuple<mlx::core::array, mlx::core::array, mlx::core::array> qwen4_gdn_proj_prefill(
    const Qwen4Matrix& qkvz, const std::optional<NaxAffine>& ab_nax, const Qwen4Matrix* ab_packed,
    const Qwen4Matrix* a_m, const Qwen4Matrix* b_m, const mlx::core::array& x, int m, int vh) {
    namespace mx = mlx::core;
    const bool ab_ok = m > 32 && m5_matrix_unit() && ab_nax && !ab_nax->q6 &&
                       ab_nax->group % 32 == 0 && ab_nax->columns % 64 == 0;
    auto full16 = qkvz.nax ? nax_affine_prefill(*qkvz.nax, x, 0, std::nullopt, 32, 64, 4, 1, 1, 1)
                           : qwen4_linear_bf16(qkvz, x);
    if (ab_ok) {
        auto ab_raw = nax_affine_prefill(*ab_nax, x, 0, std::nullopt, 32, 64, 4, 1, 1, 1);
        return {std::move(full16), mx::slice(ab_raw, {0, 0}, {m, vh}), mx::slice(ab_raw, {0, vh}, {m, 2 * vh})};
    }
    if (ab_packed) {
        auto ab = qwen4_linear(*ab_packed, x);
        return {std::move(full16), mx::slice(ab, {0, 0}, {m, vh}), mx::slice(ab, {0, vh}, {m, 2 * vh})};
    }
    return {std::move(full16), qwen4_linear(*a_m, x), qwen4_linear(*b_m, x)};
}

// Fused SwiGLU on stacked [n, 2 * FF] -> [n, FF] BF16 (or F16 when out_f16) for shared_gu_packed.
inline mlx::core::array qwen4_swiglu_bf16(const mlx::core::array& gu, bool out_f16 = false) {
    namespace mx = mlx::core;
    const int n = gu.shape(0), ff = gu.shape(1) / 2;
    const int in_mode = gu.dtype() == mx::float16 ? 1 : (gu.dtype() == mx::bfloat16 ? 2 : 0);
    if (ff % 4 == 0 && (in_mode != 0 || gu.dtype() == mx::float32)) {
        static auto kernel4 = mx::fast::metal_kernel("tqllm_qwen4_swiglu4_bf16", {"TQ_ROWS", "GU"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
        const uint i = thread_position_in_grid.x;
        const uint ff4 = uint(FF4);
        if (i >= uint(N) * ff4) return;
        const uint t = i / ff4, j4 = i % ff4;
        const size_t base = size_t(t) * (2u * ff4) + j4;
        float4 g, u;
        if (IN_MODE == 1) {
            g = float4(((const device half4*)GU)[base]);
            u = float4(((const device half4*)GU)[base + ff4]);
        } else if (IN_MODE == 2) {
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
        if (OUT_F16) {
            ((device half4*)Y)[i] = half4(act);
        } else {
            device bfloat16_t* dst = (device bfloat16_t*)Y + i * 4u;
            for (uint e = 0u; e < 4u; ++e) dst[e] = bfloat16_t(act[e]);
        }
)METAL");
        const int total = n * (ff / 4);
        auto gu_in = gu.flags().row_contiguous ? gu : tqllm::mlx_backend::contig_rc(gu);
        return kernel4({q4_rows_scalar(n), std::move(gu_in)}, {{n, ff}}, {out_f16 ? mx::float16 : mx::bfloat16},
                       {total, 1, 1}, {std::min(256, total), 1, 1},
                       {{"FF4", ff / 4}, {"IN_MODE", in_mode}, {"OUT_F16", int(out_f16)}},
                       std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    auto g = mx::slice(gu, {0, 0}, {n, ff});
    auto u = mx::slice(gu, {0, ff}, {n, 2 * ff});
    return mx::astype(mx::multiply(mx::multiply(g, mx::sigmoid(g)), u), out_f16 ? mx::float16 : mx::bfloat16);
}

// Split packed_di projection [n, hc_low + hc] -> {low_bf16 [n, hc_low], inject [n, hc] F32} with silu(low/hc).
inline std::pair<mlx::core::array, mlx::core::array> qwen4_hc_down_silu_inject(
    const mlx::core::array& both, int hc, int hc_low, bool out_fp16 = false) {
    namespace mx = mlx::core;
    const int n = both.shape(0), cols = hc_low + hc, ld = both.shape(1);
    const int mode = both.dtype() == mx::float16 ? 1 : (both.dtype() == mx::bfloat16 ? 2 : 0);
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_down_silu_inj", {"BOTH"}, {"LOW", "INJ"}, R"METAL(
    const uint t = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const size_t base = size_t(t) * uint(LD);
    for (uint j = tid; j < uint(COLS); j += uint(TG)) {
        const float v = MODE == 1 ? float(((const device half*)BOTH)[base + j])
                      : (MODE == 2 ? float(((const device bfloat16_t*)BOTH)[base + j])
                                   : ((const device float*)BOTH)[base + j]);
        if (j < uint(HC_LOW)) {
            const float x = v / float(HC);
            const float s = x / (1.0f + exp(-x));
            if (OFP16) ((device half*)LOW)[size_t(t) * uint(HC_LOW) + j] = half(s);
            else ((device bfloat16_t*)LOW)[size_t(t) * uint(HC_LOW) + j] = bfloat16_t(s);
        } else {
            INJ[size_t(t) * uint(HC) + (j - uint(HC_LOW))] = v;
        }
    }
)METAL");
    auto in = (mode != 0 || both.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(both)
                                                         : tqllm::mlx_backend::contig_rc(mx::astype(both, mx::float32));
    const int tg = std::min(256, ((cols + 31) / 32) * 32);
    auto res = kernel({std::move(in)}, {{n, hc_low}, {n, hc}},
                      {out_fp16 ? mx::float16 : mx::bfloat16, mx::float32},
                      {n * tg, 1, 1}, {tg, 1, 1},
                      {{"COLS", cols}, {"LD", ld}, {"HC_LOW", hc_low}, {"HC", hc}, {"TG", tg},
                       {"MODE", mode}, {"OFP16", int(out_fp16)}},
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

inline mlx::core::array q4_eps_scalar(float eps) {
    if (eps == 1e-6f) {
        static auto* s = [] {
            static constexpr float kEps = 1e-6f;
            auto* p = new mlx::core::array(&kEps, {1}, mlx::core::float32);
            mlx::core::eval(*p);
            return p;
        }();
        return *s;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &eps, sizeof(bits));
    return shape_constant("q4_hc_eps", {int(bits)}, [&] { return mlx::core::array(&eps, {1}, mlx::core::float32); });
}

// Per-stream RMSNorm: x [n, c, H] (F32 or BF16) -> [n, c, H] (F32 or F16) using gamma [c, H] F32.
inline mlx::core::array qwen4_hc_norm(const mlx::core::array& x, const mlx::core::array& gamma, float eps, bool out_fp16 = false) {
    namespace mx = mlx::core;
    const int n = x.shape(0), c = x.shape(1), h = x.shape(2);
    const int rmode = x.dtype() == mx::bfloat16 ? 2 : 0;
    auto x_in = (rmode != 0 || x.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(x) : tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32));
    if (h % 4 == 0) {
        static auto kernel4 = mx::fast::metal_kernel("tqllm_qwen4_hc_norm4", {"X", "G", "EPS"}, {"Y"}, R"METAL(
        const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
        const uint stream = row % uint(C), h4 = uint(H4);
        const device float4* gr = (const device float4*)(G + size_t(stream) * uint(H));
        float ss = 0.0f;
        if (RMODE == 2) {
            const device ushort4* xr = (const device ushort4*)(X + size_t(row) * uint(H));
            for (uint j = tid; j < h4; j += 256u) {
                const ushort4 u = xr[j];
                const float4 v(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                               as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
                ss += dot(v, v);
            }
        } else {
            const device float4* xr = (const device float4*)(X + size_t(row) * uint(H));
            for (uint j = tid; j < h4; j += 256u) { const float4 v = xr[j]; ss += dot(v, v); }
        }
        const float ssum = simd_sum(ss);
        threadgroup float part[8];
        if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += part[i];
        const float inv = rsqrt(total / float(H) + EPS[0]);
        for (uint j = tid; j < h4; j += 256u) {
            float4 v;
            if (RMODE == 2) {
                const ushort4 u = ((const device ushort4*)(X + size_t(row) * uint(H)))[j];
                v = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                           as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            } else {
                v = ((const device float4*)(X + size_t(row) * uint(H)))[j];
            }
            const float4 y4 = (v * inv) * gr[j];
            if (OFP16) ((device half4*)(Y + size_t(row) * uint(H)))[j] = half4(y4);
            else ((device float4*)(Y + size_t(row) * uint(H)))[j] = y4;
        }
)METAL");
        return kernel4({std::move(x_in), tqllm::mlx_backend::contig_rc(mx::astype(gamma, mx::float32)), q4_eps_scalar(eps)},
                       {{n, c, h}}, {out_fp16 ? mx::float16 : mx::float32}, {256 * n * c, 1, 1}, {256, 1, 1},
                       {{"C", c}, {"H", h}, {"H4", h / 4}, {"RMODE", rmode}, {"OFP16", int(out_fp16)}},
                       std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_norm", {"X", "G", "EPS"}, {"Y"}, R"METAL(
    const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const uint stream = row % uint(C);
    const device float* gr = G + size_t(stream) * uint(H);
    float ss = 0.0f;
    for (uint j = tid; j < uint(H); j += 256u) {
        const float v = RMODE == 2 ? float(((const device bfloat16_t*)X)[size_t(row) * uint(H) + j]) : ((const device float*)X)[size_t(row) * uint(H) + j];
        ss += v * v;
    }
    const float ssum = simd_sum(ss);
    threadgroup float part[8];
    if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < 8u; ++i) total += part[i];
    const float inv = rsqrt(total / float(H) + EPS[0]);
    for (uint j = tid; j < uint(H); j += 256u) {
        const float v = RMODE == 2 ? float(((const device bfloat16_t*)X)[size_t(row) * uint(H) + j]) : ((const device float*)X)[size_t(row) * uint(H) + j];
        const float y = (v * inv) * gr[j];
        if (OFP16) ((device half*)Y)[size_t(row) * uint(H) + j] = half(y);
        else ((device float*)Y)[size_t(row) * uint(H) + j] = y;
    }
)METAL");
    return kernel({std::move(x_in), tqllm::mlx_backend::contig_rc(mx::astype(gamma, mx::float32)), q4_eps_scalar(eps)},
                  {{n, c, h}}, {out_fp16 ? mx::float16 : mx::float32}, {256 * n * c, 1, 1}, {256, 1, 1},
                  {{"C", c}, {"H", h}, {"RMODE", rmode}, {"OFP16", int(out_fp16)}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Hyper-connection mix: mean_{s=0..c-1}(normed[:, s, :] * sigmoid(logits[:, s, :])) -> [n, H] (F32, F16, or BF16).
inline mlx::core::array qwen4_hc_mix(const mlx::core::array& normed, const mlx::core::array& logits,
                                     bool out_bf16 = false, bool out_fp16 = false) {
    namespace mx = mlx::core;
    const int n = normed.shape(0), c = normed.shape(1), h = normed.shape(2);
    const int x_mode = normed.dtype() == mx::float16 ? 1 : (normed.dtype() == mx::bfloat16 ? 2 : 0);
    const int l_mode = logits.dtype() == mx::float16 ? 1 : (logits.dtype() == mx::bfloat16 ? 2 : 0);
    const int o_mode = out_fp16 ? 1 : (out_bf16 ? 2 : 0);
    const mx::Dtype o_dt = out_fp16 ? mx::float16 : (out_bf16 ? mx::bfloat16 : mx::float32);
    auto x_in = (x_mode != 0 || normed.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(normed)
                                                               : tqllm::mlx_backend::contig_rc(mx::astype(normed, mx::float32));
    auto l_in = (l_mode != 0 || logits.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(logits)
                                                               : tqllm::mlx_backend::contig_rc(mx::astype(logits, mx::float32));
    if (h % 4 == 0) {
        static auto kernel4 = mx::fast::metal_kernel("tqllm_qwen4_hc_mix4", {"TQ_ROWS", "X", "L"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
        const uint i = thread_position_in_grid.x;
        const uint h4 = uint(H4);
        if (i >= uint(N) * h4) return;
        const uint t = i / h4, j = i % h4;
        float4 sum = float4(0.0f);
        for (uint s = 0u; s < uint(C); ++s) {
            const size_t at = (size_t(t) * uint(C) + s) * h4 + j;
            float4 xv;
            if (XMODE == 1) {
                xv = float4(((const device half4*)X)[at]);
            } else if (XMODE == 2) {
                const ushort4 ux = ((const device ushort4*)X)[at];
                xv = float4(as_type<float>(uint(ux.x) << 16), as_type<float>(uint(ux.y) << 16),
                            as_type<float>(uint(ux.z) << 16), as_type<float>(uint(ux.w) << 16));
            } else {
                xv = ((const device float4*)X)[at];
            }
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
        if (OMODE == 1) {
            ((device half4*)Y)[i] = half4(outv);
        } else if (OMODE == 2) {
            device bfloat16_t* dst = (device bfloat16_t*)Y + i * 4u;
            for (uint e = 0u; e < 4u; ++e) dst[e] = bfloat16_t(outv[e]);
        } else {
            ((device float4*)Y)[i] = outv;
        }
)METAL");
        const int total = n * (h / 4);
        return kernel4({kernel_rows(n), std::move(x_in), std::move(l_in)},
                       {{n, h}}, {o_dt}, {total, 1, 1}, {std::min(256, total), 1, 1},
                       {{"C", c}, {"H4", h / 4}, {"XMODE", x_mode}, {"LMODE", l_mode}, {"OMODE", o_mode}},
                       std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_mix", {"TQ_ROWS", "X", "L"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
    const uint i = thread_position_in_grid.x;
    if (i >= uint(N) * uint(H)) return;
    const uint t = i / uint(H), j = i % uint(H);
    float sum = 0.0f;
    for (uint s = 0u; s < uint(C); ++s) {
        const size_t at = (size_t(t) * uint(C) + s) * uint(H) + j;
        const float xv = XMODE == 1 ? float(((const device half*)X)[at])
                       : (XMODE == 2 ? float(((const device bfloat16_t*)X)[at]) : ((const device float*)X)[at]);
        const float lv = LMODE == 1 ? float(((const device half*)L)[at])
                       : (LMODE == 2 ? float(((const device bfloat16_t*)L)[at]) : ((const device float*)L)[at]);
        sum += xv * (1.0f / (1.0f + exp(-lv)));
    }
    const float v = sum / float(C);
    if (OMODE == 1) ((device half*)Y)[i] = half(v);
    else if (OMODE == 2) ((device bfloat16_t*)Y)[i] = bfloat16_t(v);
    else ((device float*)Y)[i] = v;
)METAL");
    const int total = n * h;
    return kernel({kernel_rows(n), std::move(x_in), std::move(l_in)},
                  {{n, h}}, {o_dt}, {total, 1, 1}, {std::min(256, total), 1, 1},
                  {{"C", c}, {"H", h}, {"XMODE", x_mode}, {"LMODE", l_mode}, {"OMODE", o_mode}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Hyper-connection combine: residual + block_out[:, None, :] * (2 * sigmoid(inject / c))[:, :, None] -> [n, c, H] (F32 or BF16).
inline mlx::core::array qwen4_hc_combine(const mlx::core::array& residual, const mlx::core::array& block_out,
                                         const mlx::core::array& inject, bool out_bf16 = false) {
    namespace mx = mlx::core;
    const int n = residual.shape(0), c = residual.shape(1), h = residual.shape(2);
    const int rmode = residual.dtype() == mx::bfloat16 ? 2 : 0;
    const int bmode = block_out.dtype() == mx::float16 ? 1 : (block_out.dtype() == mx::bfloat16 ? 2 : 0);
    auto r_in = (rmode != 0 || residual.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(residual) : tqllm::mlx_backend::contig_rc(mx::astype(residual, mx::float32));
    auto b_in = (bmode != 0 || block_out.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(block_out) : tqllm::mlx_backend::contig_rc(mx::astype(block_out, mx::float32));
    if (h % 4 == 0) {
        static auto kernel4 = mx::fast::metal_kernel("tqllm_qwen4_hc_combine4", {"TQ_ROWS", "R", "B", "INJ"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
        const uint i = thread_position_in_grid.x;
        const uint h4 = uint(H4);
        if (i >= uint(N) * uint(C) * h4) return;
        const uint t = i / (uint(C) * h4), s = (i / h4) % uint(C), j = i % h4;
        const float scatter = 2.0f / (1.0f + exp(-INJ[t * uint(C) + s] / float(C)));
        float4 r4;
        if (RMODE == 2) {
            const ushort4 ur = ((const device ushort4*)R)[i];
            r4 = float4(as_type<float>(uint(ur.x) << 16), as_type<float>(uint(ur.y) << 16),
                        as_type<float>(uint(ur.z) << 16), as_type<float>(uint(ur.w) << 16));
        } else r4 = ((const device float4*)R)[i];
        float4 b4;
        const size_t bi = size_t(t) * h4 + j;
        if (BMODE == 1) b4 = float4(((const device half4*)B)[bi]);
        else if (BMODE == 2) {
            const ushort4 ub = ((const device ushort4*)B)[bi];
            b4 = float4(as_type<float>(uint(ub.x) << 16), as_type<float>(uint(ub.y) << 16),
                        as_type<float>(uint(ub.z) << 16), as_type<float>(uint(ub.w) << 16));
        } else b4 = ((const device float4*)B)[bi];
        const float4 y4 = fma(b4, float4(scatter), r4);
        if (OBF16) {
            ((device ushort4*)Y)[i] = ushort4(as_type<ushort>(bfloat16_t(y4.x)), as_type<ushort>(bfloat16_t(y4.y)),
                                              as_type<ushort>(bfloat16_t(y4.z)), as_type<ushort>(bfloat16_t(y4.w)));
        } else ((device float4*)Y)[i] = y4;
)METAL");
        const int total = n * c * (h / 4);
        return kernel4({kernel_rows(n), std::move(r_in), std::move(b_in), tqllm::mlx_backend::contig_rc(mx::astype(inject, mx::float32))},
                       {{n, c, h}}, {out_bf16 ? mx::bfloat16 : mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                       {{"C", c}, {"H4", h / 4}, {"RMODE", rmode}, {"BMODE", bmode}, {"OBF16", int(out_bf16)}},
                       std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_combine", {"TQ_ROWS", "R", "B", "INJ"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
    const uint i = thread_position_in_grid.x;
    if (i >= uint(N) * uint(C) * uint(H)) return;
    const uint t = i / (uint(C) * uint(H)), s = (i / uint(H)) % uint(C), j = i % uint(H);
    const float scatter = 2.0f / (1.0f + exp(-INJ[t * uint(C) + s] / float(C)));
    const float rv = RMODE == 2 ? float(((const device bfloat16_t*)R)[i]) : ((const device float*)R)[i];
    const float bv = BMODE == 1 ? float(((const device half*)B)[size_t(t) * uint(H) + j])
                   : (BMODE == 2 ? float(((const device bfloat16_t*)B)[size_t(t) * uint(H) + j])
                                 : ((const device float*)B)[size_t(t) * uint(H) + j]);
    const float yv = rv + bv * scatter;
    if (OBF16) ((device bfloat16_t*)Y)[i] = bfloat16_t(yv);
    else ((device float*)Y)[i] = yv;
)METAL");
    const int total = n * c * h;
    return kernel({kernel_rows(n), std::move(r_in), std::move(b_in), tqllm::mlx_backend::contig_rc(mx::astype(inject, mx::float32))},
                  {{n, c, h}}, {out_bf16 ? mx::bfloat16 : mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                  {{"C", c}, {"H", h}, {"RMODE", rmode}, {"BMODE", bmode}, {"OBF16", int(out_bf16)}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// qwen4_hc_combine_norm is defined in qwen4_hc_ops.hpp (included below).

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
    return kernel({tqllm::mlx_backend::contig_rc(mx::astype(kn, mx::float32)),
                   tqllm::mlx_backend::contig_rc(mx::astype(qn, mx::float32)),
                   tqllm::mlx_backend::contig_rc(mx::astype(value, mx::float32))},
                  {{n, c, h}}, {mx::float32}, {256 * n * c, 1, 1}, {256, 1, 1},
                  {{"C", c}, {"H", h}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// PLE dilated causal conv1d + silu: joined [hist + n, width], weight [width, taps] -> {out [n, width], next_hist [hist, width]}.
inline std::pair<mlx::core::array, mlx::core::array> qwen4_ple_conv(
    const mlx::core::array& pn, const mlx::core::array& history, const mlx::core::array& weight, int taps, int dilation,
    const mlx::core::array* tree_parents = nullptr) {
    namespace mx = mlx::core;
    const int n = pn.shape(0), width = pn.shape(1), hist = (taps - 1) * dilation;
    if (history.shape(0) != hist || history.shape(1) != width || weight.shape(0) != width || weight.shape(1) != taps ||
        taps < 1 || taps > 8)
        throw std::invalid_argument("qwen4_ple_conv: shape mismatch");
    if (tree_parents && (tree_parents->ndim() != 1 || tree_parents->shape(0) != n || tree_parents->dtype() != mx::int32))
        throw std::invalid_argument("qwen4_ple_conv: invalid tree parents");
    auto joined = mx::concatenate({mx::astype(history, mx::float32), mx::astype(pn, mx::float32)}, 0);
    const int total = n * width;
    if (tree_parents) {
        static auto tree_kernel = mx::fast::metal_kernel("tqllm_qwen4_ple_conv_tree", {"TQ_ROWS", "J", "W", "PAR"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
    const uint i = thread_position_in_grid.x;
    if (i >= uint(N) * uint(WIDTH)) return;
    const uint t = i / uint(WIDTH), col = i % uint(WIDTH);
    uint taps[8];
    uint c = t + uint(HIST);
    taps[uint(TAPS) - 1u] = c;
    for (int tap = int(TAPS) - 2; tap >= 0; --tap) {
        for (uint step = 0u; step < uint(DIL); ++step) {
            if (c >= uint(HIST)) {
                const int p = PAR[c - uint(HIST)];
                c = p < 0 ? uint(HIST) - 1u : uint(p) + uint(HIST);
            } else if (c > 0u) {
                --c;
            }
        }
        taps[tap] = c;
    }
    float sum = 0.0f;
    for (uint tap = 0u; tap < uint(TAPS); ++tap) {
        sum += J[size_t(taps[tap]) * uint(WIDTH) + col] * W[size_t(col) * uint(TAPS) + tap];
    }
    Y[i] = sum / (1.0f + exp(-sum));
)METAL");
        auto out = tree_kernel({kernel_rows(n), tqllm::mlx_backend::contig_rc(joined), tqllm::mlx_backend::contig_rc(mx::astype(weight, mx::float32)), tqllm::mlx_backend::contig_rc(*tree_parents)},
                               {{n, width}}, {mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                               {{"WIDTH", width}, {"TAPS", taps}, {"DIL", dilation}, {"HIST", hist}},
                               std::nullopt, false, mx::Device(mx::Device::gpu))[0];
        auto next_hist = mx::slice(joined, {n, 0}, {n + hist, width});
        return {out, next_hist};
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_ple_conv", {"TQ_ROWS", "J", "W"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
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
    auto out = kernel({kernel_rows(n), tqllm::mlx_backend::contig_rc(joined), tqllm::mlx_backend::contig_rc(mx::astype(weight, mx::float32))},
                      {{n, width}}, {mx::float32}, {total, 1, 1}, {std::min(256, total), 1, 1},
                      {{"WIDTH", width}, {"TAPS", taps}, {"DIL", dilation}},
                      std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    auto next_hist = mx::slice(joined, {n, 0}, {n + hist, width});
    return {out, next_hist};
}

// qwen4_attn_prep and qwen4_attn_gate are defined in qwen4_hc_ops.hpp (included below).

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
    auto res = kernel({tqllm::mlx_backend::contig_rc(mx::astype(logits, mx::float32))},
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
    auto res = kernel({tqllm::mlx_backend::contig_rc(mx::astype(rsh, mx::float32))},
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
    const bool ok4 = rsh.bits == 4 && (rsh.mode == "mxfp4" || rsh.mode == "affine") &&
                     rsh.weight.shape(1) * 8 == K && rsh.scales;
    const bool ok8 = rsh.bits == 8 && rsh.mode == "affine" && rsh.weight.shape(1) * 4 == K &&
                     rsh.scales && rsh.biases;
    const bool ok0 = rsh.bits == 0 && rsh.weight.shape(1) == K &&
                     (rsh.weight.dtype() == mx::bfloat16 || rsh.weight.dtype() == mx::float16 || rsh.weight.dtype() == mx::float32);
    if ((!ok4 && !ok8 && !ok0) || K % 512 != 0 || K > 4096 || experts <= 0 || experts > 512 ||
        topk <= 0 || topk > experts || rsh.weight.shape(0) != O)
        throw std::invalid_argument("qwen4_router_topk_sh: unsupported dimensions or quant");
    const bool mxfp4 = ok4 && rsh.mode == "mxfp4";
    const int xmode = x.dtype() == mx::float16 ? 1 : (x.dtype() == mx::bfloat16 ? 2 : 0);
    const int wmode = ok0 ? (rsh.weight.dtype() == mx::float16 ? 1 : (rsh.weight.dtype() == mx::bfloat16 ? 2 : 0)) : 0;
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qwen4_router_topk_sh", {"X", "W", "S", "B"}, {"IDS", "WTS", "SW"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    threadgroup float x_sh[K];
    if (XMODE == 1) {
        const device half4* x4 = (const device half4*)X + size_t(t) * uint(K / 4);
        threadgroup float4* xs4 = (threadgroup float4*)x_sh;
        for (uint i = tid; i < uint(K) / 4u; i += 256u) xs4[i] = float4(x4[i]);
    } else if (XMODE == 2) {
        const device ushort4* x4 = (const device ushort4*)X + size_t(t) * uint(K / 4);
        threadgroup float4* xs4 = (threadgroup float4*)x_sh;
        for (uint i = tid; i < uint(K) / 4u; i += 256u) {
            const ushort4 u = x4[i];
            xs4[i] = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                            as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
        }
    } else {
        const device float4* x4 = (const device float4*)((const device float*)X + size_t(t) * uint(K));
        threadgroup float4* xs4 = (threadgroup float4*)x_sh;
        for (uint i = tid; i < uint(K) / 4u; i += 256u) xs4[i] = x4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float logits[512];
    const uint wstride = BITS == 4 ? (uint(K) / 8u) : (BITS == 8 ? (uint(K) / 4u) : uint(K));
    const uint sstride = uint(K) / uint(GROUP);
    for (uint row = sg; row < uint(E + 1); row += 8u) {
        float acc = 0.0f;
        if (BITS == 4) {
            const device uint* wrow = (const device uint*)W + size_t(row) * wstride;
            const device ST* srow = (const device ST*)S + size_t(row) * sstride;
            const device ST* brow = (const device ST*)B + size_t(row) * sstride;
            for (uint k = lane * 16u; k < uint(K); k += 512u) {
                float xv[16];
                for (int j = 0; j < 16; ++j) xv[j] = x_sh[k + uint(j)];
                acc += q4_dot16<ST, MXFP4, GROUP>(wrow, srow, brow, k, xv);
            }
        } else if (BITS == 8) {
            const device uint* wrow = (const device uint*)W + size_t(row) * wstride;
            const device ST* srow = (const device ST*)S + size_t(row) * sstride;
            const device ST* brow = (const device ST*)B + size_t(row) * sstride;
            for (uint k = lane * 16u; k < uint(K); k += 512u) {
                const uint g = k / uint(GROUP);
                const float sc = float(srow[g]), bi = float(brow[g]);
                const uint4 w4 = *(const device uint4*)(wrow + (k >> 2));
                float p = 0.0f, sx = 0.0f;
                for (int q = 0; q < 4; ++q) {
                    const uint w = w4[q];
                    const threadgroup float* xp = x_sh + k + uint(q) * 4u;
                    for (int e = 0; e < 4; ++e) {
                        const float xv = xp[e];
                        sx += xv;
                        p = fma(xv, float((w >> (8 * e)) & 255u), p);
                    }
                }
                acc += fma(p, sc, sx * bi);
            }
        } else {
            for (uint k = lane * 16u; k < uint(K); k += 512u) {
                if (WMODE == 1) {
                    const device half4* wr = (const device half4*)((const device half*)W + size_t(row) * uint(K) + k);
                    for (int q = 0; q < 4; ++q) {
                        const float4 wv = float4(wr[q]);
                        const float4 xv = *(const threadgroup float4*)(x_sh + k + uint(q) * 4u);
                        acc += dot(xv, wv);
                    }
                } else if (WMODE == 2) {
                    const device ushort4* wr = (const device ushort4*)((const device ushort*)W + size_t(row) * uint(K) + k);
                    for (int q = 0; q < 4; ++q) {
                        const ushort4 u = wr[q];
                        const float4 wv(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                        as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
                        const float4 xv = *(const threadgroup float4*)(x_sh + k + uint(q) * 4u);
                        acc += dot(xv, wv);
                    }
                } else {
                    const device float4* wr = (const device float4*)((const device float*)W + size_t(row) * uint(K) + k);
                    for (int q = 0; q < 4; ++q) {
                        const float4 xv = *(const threadgroup float4*)(x_sh + k + uint(q) * 4u);
                        acc += dot(xv, wr[q]);
                    }
                }
            }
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
    const mx::Dtype stype = ok0 ? mx::bfloat16 : (mxfp4 ? mx::uint8 : rsh.scales->dtype());
    auto xin = (xmode != 0 || x.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(x) : tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32));
    auto s = ok0 ? q4_eps_scalar(0.0f) : *rsh.scales;
    auto b = ok0 ? s : (mxfp4 ? *rsh.scales : *rsh.biases);
    // an 8-bit / dense router spreads its E + 1 rows over threadgroups (one would read them all alone), 8 rows of x per
    // call; a 4-bit router runs the fused kernel per row. Either way a verify row reduces as its decode step (#163)
    if (!ok4 && n > 8 && n <= kQmvExactRows) {
        std::vector<mx::array> ids, wts, sws;
        for (int r0 = 0; r0 < n; r0 += 8) {
            auto part = qwen4_router_topk_sh(mx::slice(x, {r0, 0}, {std::min(n, r0 + 8), K}), rsh, experts, topk);
            ids.push_back(part[0]); wts.push_back(part[1]); sws.push_back(part[2]);
        }
        return {mx::concatenate(ids, 0), mx::concatenate(wts, 0), mx::concatenate(sws, 0)};
    }
    if (!ok4 && n <= 8) {
        static auto proj_kernel = mx::fast::metal_kernel(
            "tqllm_qwen4_router_proj_n", {"X", "W", "S", "B"}, {"Y"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x * 8u + sg;
    threadgroup float x_sh[N * 512];
    float acc[8];
    for (int t = 0; t < N; ++t) acc[t] = 0.0f;
    const uint wstride = BITS == 4 ? (uint(K) / 8u) : (BITS == 8 ? (uint(K) / 4u) : uint(K));
    const uint sstride = uint(K) / uint(GROUP);
    const device uint* wrow = (const device uint*)W + size_t(row) * wstride;
    const device ST* srow = (const device ST*)S + size_t(row) * sstride;
    const device ST* brow = (const device ST*)B + size_t(row) * sstride;

    for (uint k0 = 0u; k0 < uint(K); k0 += 512u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(N) * 128u; i += 256u) {
            const uint t = i >> 7, c4 = i & 127u;
            const size_t xoff = size_t(t) * uint(K / 4) + (k0 >> 2) + c4;
            float4 xv;
            if (XMODE == 1) {
                xv = float4(((const device half4*)X)[xoff]);
            } else if (XMODE == 2) {
                const ushort4 u = ((const device ushort4*)X)[xoff];
                xv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                            as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            } else {
                xv = ((const device float4*)X)[xoff];
            }
            ((threadgroup float4*)x_sh)[i] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row >= uint(O)) continue;
        const uint k = k0 + lane * 16u;
        if (BITS == 4) {
            const uint2 cw = *(const device uint2*)(wrow + k / 8u);
            if (MXFP4) {
                const float sc = q4_e8m0(uint(srow[k / 32u]));
                for (int t = 0; t < N; ++t) {
                    const threadgroup float* xp = x_sh + uint(t) * 512u + lane * 16u;
                    float d = 0.0f;
                    for (int q = 0; q < 8; ++q) d = fma(xp[q], float(Q4_E2M1[(cw.x >> (4 * q)) & 15u]), d);
                    for (int q = 0; q < 8; ++q) d = fma(xp[8 + q], float(Q4_E2M1[(cw.y >> (4 * q)) & 15u]), d);
                    acc[t] += d * sc;
                }
            } else {
                const float sc = float(srow[k / uint(GROUP)]), bi = float(brow[k / uint(GROUP)]);
                for (int t = 0; t < N; ++t) {
                    const threadgroup float* xp = x_sh + uint(t) * 512u + lane * 16u;
                    float d = 0.0f, sx = 0.0f;
                    for (int q = 0; q < 8; ++q) { sx += xp[q]; d = fma(xp[q], float((cw.x >> (4 * q)) & 15u), d); }
                    for (int q = 0; q < 8; ++q) { sx += xp[8 + q]; d = fma(xp[8 + q], float((cw.y >> (4 * q)) & 15u), d); }
                    acc[t] += fma(d, sc, sx * bi);
                }
            }
        } else if (BITS == 8) {
            const uint g = k / uint(GROUP);
            const float sc = float(srow[g]), bi = float(brow[g]);
            const uint4 w4 = *(const device uint4*)(wrow + (k >> 2));
            for (int t = 0; t < N; ++t) {
                const threadgroup float* xp = x_sh + uint(t) * 512u + lane * 16u;
                float p = 0.0f, sx = 0.0f;
                for (int q = 0; q < 4; ++q) {
                    const uint w = w4[q];
                    for (int e = 0; e < 4; ++e) {
                        const float xv = xp[q * 4 + e];
                        sx += xv;
                        p = fma(xv, float((w >> (8 * e)) & 255u), p);
                    }
                }
                acc[t] += fma(p, sc, sx * bi);
            }
        } else {
            float4 wv[4];
            if (WMODE == 1) {
                const device half4* wr = (const device half4*)((const device half*)W + size_t(row) * uint(K) + k);
                for (int q = 0; q < 4; ++q) wv[q] = float4(wr[q]);
            } else if (WMODE == 2) {
                const device ushort4* wr = (const device ushort4*)((const device ushort*)W + size_t(row) * uint(K) + k);
                for (int q = 0; q < 4; ++q) {
                    const ushort4 u = wr[q];
                    wv[q] = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                   as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
                }
            } else {
                const device float4* wr = (const device float4*)((const device float*)W + size_t(row) * uint(K) + k);
                for (int q = 0; q < 4; ++q) wv[q] = wr[q];
            }
            for (int t = 0; t < N; ++t) {
                const threadgroup float4* xp4 = (const threadgroup float4*)(x_sh + uint(t) * 512u + lane * 16u);
                for (int q = 0; q < 4; ++q) acc[t] += dot(xp4[q], wv[q]);
            }
        }
    }
    if (row < uint(O)) {
        for (int t = 0; t < N; ++t) {
            const float sum = simd_sum(acc[t]);
            if (lane == 0u) Y[size_t(t) * uint(O) + row] = sum;
        }
    }
)METAL",
            q4_metal_header());
        const int r_groups = (O + 7) / 8;
        auto logits = proj_kernel({std::move(xin), rsh.weight, s, b},
                                  {{n, O}}, {mx::float32},
                                  {r_groups * 256, 1, 1}, {256, 1, 1},
                                  {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"BITS", rsh.bits},
                                   {"GROUP", std::max(1, rsh.group)}, {"XMODE", xmode}, {"WMODE", wmode},
                                   {"N", n}, {"K", K}, {"O", O}},
                                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
        return qwen4_moe_topk_sh(logits, experts, topk);
    }
    auto res = kernel({std::move(xin), rsh.weight, s, b},
                      {{n, topk}, {n, topk}, {n, 1}}, {mx::uint32, mx::float32, mx::float32},
                      {256, n, 1}, {256, 1, 1},
                      {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"BITS", rsh.bits},
                       {"GROUP", std::max(1, rsh.group)}, {"XMODE", xmode}, {"WMODE", wmode},
                       {"K", K}, {"E", experts}, {"TOPK", topk}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1], res[2]};
}

// Fused HC down+inject projection + silu(low / hc): X [n, K] F32, di [hc_low + hc, K] 4-bit -> {low [n, hc_low], inj [n, hc]}.
inline std::pair<mlx::core::array, mlx::core::array> qwen4_hc_down_inject(
    const mlx::core::array& x, const Qwen4Matrix& di, int hc, int hc_low, bool out_fp16 = false) {
    namespace mx = mlx::core;
    const int n = x.shape(0), K = x.shape(1), O = hc_low + hc;
    if (di.bits != 4 || (di.mode != "mxfp4" && di.mode != "affine") || K % 512 != 0 ||
        di.weight.shape(0) != O || di.weight.shape(1) * 8 != K || !di.scales)
        throw std::invalid_argument("qwen4_hc_down_inject: invalid dimensions or quant");
    const bool mxfp4 = di.mode == "mxfp4";
    const mx::Dtype stype = mxfp4 ? mx::uint8 : di.scales->dtype();
    const mx::Dtype low_dt = out_fp16 ? mx::float16 : mx::float32;
    auto b = mxfp4 ? *di.scales : *di.biases;
    auto x32 = x.dtype() == mx::float32 ? tqllm::mlx_backend::contig_rc(x) : tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32));
    if (n >= 2 && n <= 8) {
        constexpr int kSG = 8, kTO = 2;
        const int sgl = (K % 4096 == 0) ? 8 : ((K % 2048 == 0) ? 4 : ((K % 1024 == 0) ? 2 : 1));
        const int groups = (O + kTO - 1) / kTO;
        static auto kernel_n = mx::fast::metal_kernel(
            "tqllm_qwen4_hc_down_inject_n", {"X", "W", "S", "B"}, {"LOW", "INJ"}, R"METAL(
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint o0 = threadgroup_position_in_grid.x * uint(TO);
        if (o0 >= uint(O)) return;
        const uint wstride = uint(K) / 8u, sstride = uint(K) / uint(GROUP);
        const uint ks = uint(K) / uint(SGL);
        const uint k0 = (sg % uint(SGL)) * ks, k1 = k0 + ks;
        float acc[8][TO];
        for (int t = 0; t < N; ++t) for (int i = 0; i < TO; ++i) acc[t][i] = 0.0f;
        if (sg < uint(SGL)) {
            for (uint k = k0 + lane * 16u; k < k1; k += 512u) {
                uint2 cw[TO];
                float sc[TO], bi[TO];
                for (int i = 0; i < TO; ++i) {
                    const uint row = o0 + uint(i);
                    if (row >= uint(O)) continue;
                    const size_t wo = size_t(row) * wstride, so = size_t(row) * sstride;
                    cw[i] = *(const device uint2*)(W + wo + k / 8u);
                    if (MXFP4) {
                        sc[i] = q4_e8m0(uint(S[so + k / 32u]));
                    } else {
                        sc[i] = float(S[so + k / uint(GROUP)]);
                        bi[i] = float(B[so + k / uint(GROUP)]);
                    }
                }
                for (int t = 0; t < N; ++t) {
                    float xv[16];
                    q4_load_x16(X + size_t(t) * uint(K) + k, xv);
                    for (int i = 0; i < TO; ++i)
                        if (o0 + uint(i) < uint(O)) acc[t][i] += q4_dot16_w<MXFP4>(cw[i], sc[i], MXFP4 ? 0.0f : bi[i], xv);
                }
            }
        }
        threadgroup float part[8 * 8 * TO];
        for (int t = 0; t < N; ++t) {
            for (int i = 0; i < TO; ++i) {
                const float sum = simd_sum(acc[t][i]);
                if (lane == 0u && sg < uint(SGL)) part[(uint(t) * 8u + sg) * uint(TO) + uint(i)] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < uint(N) && lane < uint(TO)) {
            const uint row = o0 + lane;
            if (row < uint(O)) {
                float sum = 0.0f;
                for (uint s = 0u; s < uint(SGL); ++s) sum += part[(sg * 8u + s) * uint(TO) + lane];
                if (row < uint(HCL)) {
                    const float v = sum / float(HC);
                    const float s = v / (1.0f + exp(-v));
                    if (OFP16) ((device half*)LOW)[size_t(sg) * uint(HCL) + row] = half(s);
                    else ((device float*)LOW)[size_t(sg) * uint(HCL) + row] = s;
                } else {
                    INJ[size_t(sg) * uint(HC) + (row - uint(HCL))] = sum;
                }
            }
        }
)METAL",
            q4_metal_header());
        auto res = kernel_n({std::move(x32), di.weight, *di.scales, b},
                            {{n, hc_low}, {n, hc}}, {low_dt, mx::float32},
                            {groups * 32 * kSG, 1, 1}, {32 * kSG, 1, 1},
                            {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", di.group},
                             {"N", n}, {"K", K}, {"O", O}, {"HC", hc}, {"HCL", hc_low}, {"SGL", sgl}, {"TO", kTO},
                             {"OFP16", int(out_fp16)}},
                            std::nullopt, false, mx::Device(mx::Device::gpu));
        return {res[0], res[1]};
    }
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
                const float s = v / (1.0f + exp(-v));
                if (OFP16) ((device half*)LOW)[size_t(t) * uint(HCL) + row] = half(s);
                else ((device float*)LOW)[size_t(t) * uint(HCL) + row] = s;
            } else {
                INJ[size_t(t) * uint(HC) + (row - uint(HCL))] = sum;
            }
        }
    }
)METAL",
        q4_metal_header());
    auto res = kernel({std::move(x32), di.weight, *di.scales, b},
                      {{n, hc_low}, {n, hc}}, {low_dt, mx::float32},
                      {groups * 32 * kSG, n, 1}, {32 * kSG, 1, 1},
                      {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", di.group},
                       {"K", K}, {"O", O}, {"HC", hc}, {"HCL", hc_low}, {"SG", kSG}, {"SGL", sgl}, {"TO", kTO},
                       {"OFP16", int(out_fp16)}},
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
    if (n >= 2 && n <= 16 && n * hc_low <= 4096 && hc_low % 32 == 0) {
        constexpr int kSG = 8;
        const int gx = (H + kSG * 4 - 1) / (kSG * 4);
        static auto kernel4_n = mx::fast::metal_kernel(
            "tqllm_qwen4_hc_up_mix_u4_n", {"X", "LOW", "W", "S", "B"}, {"Y"}, R"METAL(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint gr = lane >> 3, sub = lane & 7u;
        const uint j = threadgroup_position_in_grid.x * (uint(SG) * 4u) + sg * 4u + gr;
        threadgroup float lsh[4096];
        const uint tot_low = uint(N) * uint(HCL);
        for (uint i = tid; i < tot_low; i += uint(SG) * 32u) lsh[i] = LOW[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j >= uint(H)) return;
        const uint wstride = uint(HCL) >> 3, u4stride = uint(HCL) >> 5;
        float mix[16];
        for (int t = 0; t < N; ++t) mix[t] = 0.0f;
        for (uint s = 0u; s < uint(HC); ++s) {
            const uint row = s * uint(H) + j;
            const device uint4* wrow = (const device uint4*)(W + size_t(row) * wstride);
            const device ST* srow = S + size_t(row) * uint(SS);
            const device ST* brow = B + size_t(row) * uint(SS);
            float acc[16];
            for (int t = 0; t < N; ++t) acc[t] = 0.0f;
            for (uint g = sub; g < u4stride; g += 8u) {
                const uint4 cw4 = wrow[g];
                const uint k = g * 32u;
                const float sc = MXFP4 ? q4_e8m0(uint(srow[k >> 5])) : float(srow[k / uint(GROUP)]);
                const float bi = MXFP4 ? 0.0f : float(brow[k / uint(GROUP)]);
                for (int t = 0; t < N; ++t) acc[t] += q4_dot32_tg<MXFP4>(cw4, sc, bi, lsh + uint(t) * uint(HCL) + k);
            }
            for (int t = 0; t < N; ++t) {
                float a = acc[t];
                a += simd_shuffle_xor(a, 1u);
                a += simd_shuffle_xor(a, 2u);
                a += simd_shuffle_xor(a, 4u);
                if (sub == 0u) {
                    const float xv = X[(size_t(t) * uint(HC) + s) * uint(H) + j];
                    mix[t] += xv * (1.0f / (1.0f + exp(-a)));
                }
            }
        }
        if (sub == 0u) {
            for (int t = 0; t < N; ++t) Y[size_t(t) * uint(H) + j] = mix[t] / float(HC);
        }
)METAL",
            q4_metal_header());
        return kernel4_n({tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32)), tqllm::mlx_backend::contig_rc(mx::astype(low, mx::float32)),
                          up.weight, *up.scales, b},
                         {{n, H}}, {mx::float32}, {gx * 32 * kSG, 1, 1}, {32 * kSG, 1, 1},
                         {{"ST", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", up.group},
                          {"SS", sstride}, {"N", n}, {"H", H}, {"HC", hc}, {"HCL", hc_low}, {"SG", kSG}},
                         std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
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
                const float sc = MXFP4 ? q4_e8m0(uint(srow[k >> 5])) : float(srow[k / uint(GROUP)]);
                const float bi = MXFP4 ? 0.0f : float(brow[k / uint(GROUP)]);
                acc += q4_dot32_tg<MXFP4>(cw4, sc, bi, lsh + k);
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
        return kernel4({tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32)), tqllm::mlx_backend::contig_rc(mx::astype(low, mx::float32)),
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
    return kernel({tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32)), tqllm::mlx_backend::contig_rc(mx::astype(low, mx::float32)),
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
    struct SharedFd {
        int fd = -1;
        const uint8_t* map = nullptr;
        size_t map_size = 0;
        ~SharedFd() {
            if (map && map_size > 0) ::munmap(const_cast<uint8_t*>(map), map_size);
            if (fd >= 0) ::close(fd);
        }
    };
    struct Shard {
        uint64_t row_end = 0;
        int w_fd = -1, s_fd = -1, b_fd = -1;
        uint64_t w_off = 0, s_off = 0, b_off = 0;
        const uint8_t* w_ptr = nullptr;
        const uint8_t* s_ptr = nullptr;
        const uint8_t* b_ptr = nullptr;
    };
    std::vector<std::shared_ptr<SharedFd>> fds;
    std::vector<Shard> shards;
    uint64_t total_rows = 0;
    int cols = 0, group = 32, bits = 4;
    bool mxfp4 = true, s_bf16 = false;
    size_t w_row_bytes = 0, s_row_bytes = 0;

    struct RowCache {
        static constexpr size_t kShards = 16;
        size_t mask = 0, stride = 0, w_bytes = 0, s_bytes = 0;
        bool mxfp4 = true;
        struct Shard {
            std::mutex mu;
            std::vector<uint64_t> tags;
            std::vector<uint8_t> raw;
        };
        std::array<Shard, kShards> shards;

        // Persistent 16-thread worker pool for concurrent SSD pread misses
        struct Pool {
            std::mutex mu;
            std::condition_variable cv_work, cv_done;
            std::vector<std::thread> workers;
            std::function<void(size_t)> task;
            size_t next_idx = 0, count = 0, active = 0;
            bool stop = false;

            explicit Pool(size_t n_threads = 32) {
                workers.reserve(n_threads);
                for (size_t i = 0; i < n_threads; ++i) {
                    workers.emplace_back([this]() {
                        while (true) {
                            std::function<void(size_t)> fn;
                            size_t idx = 0;
                            {
                                std::unique_lock<std::mutex> lk(mu);
                                cv_work.wait(lk, [this]() { return stop || next_idx < count; });
                                if (stop) return;
                                idx = next_idx++;
                                ++active;
                                fn = task;
                            }
                            fn(idx);
                            {
                                std::lock_guard<std::mutex> lk(mu);
                                --active;
                                if (next_idx >= count && active == 0) cv_done.notify_all();
                            }
                        }
                    });
                }
            }
            ~Pool() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    stop = true;
                }
                cv_work.notify_all();
                for (auto& t : workers) t.join();
            }
            void run(size_t n, const std::function<void(size_t)>& fn) {
                if (n == 0) return;
                if (n == 1) { fn(0); return; }
                std::unique_lock<std::mutex> lk(mu);
                task = fn;
                next_idx = 0;
                count = n;
                const size_t wake = std::min(n, workers.size());
                if (wake >= workers.size()) cv_work.notify_all();
                else for (size_t i = 0; i < wake; ++i) cv_work.notify_one();
                cv_done.wait(lk, [this]() { return next_idx >= count && active == 0; });
            }
        } pool;

        RowCache(size_t wb, size_t sb, bool mx)
            : stride((wb + sb * (mx ? 1u : 2u) + 7u) & ~size_t(7u)), w_bytes(wb), s_bytes(sb), mxfp4(mx) {
            const size_t slot_bytes = stride + sizeof(uint64_t);
            const size_t per_shard = std::max<size_t>(256, (192ULL << 20) / (kShards * slot_bytes));
            size_t cap = 256;
            while (cap * 2 <= per_shard) cap *= 2;
            mask = cap - 1;
            for (auto& sh : shards) {
                sh.tags.assign(cap, 0);
                sh.raw.resize(cap * stride);
            }
        }
        static uint64_t mix(uint64_t x) {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            return x ^ (x >> 27);
        }
        bool lookup(uint64_t row, uint8_t* dst) {
            const uint64_t h = mix(row);
            auto& sh = shards[h & (kShards - 1)];
            const size_t slot = (h >> 4) & mask;
            std::lock_guard<std::mutex> lk(sh.mu);
            if (sh.tags[slot] != row + 1) return false;
            std::memcpy(dst, sh.raw.data() + slot * stride, w_bytes + s_bytes * (mxfp4 ? 1u : 2u));
            return true;
        }
        void insert(uint64_t row, const uint8_t* src) {
            const uint64_t h = mix(row);
            auto& sh = shards[h & (kShards - 1)];
            const size_t slot = (h >> 4) & mask;
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.tags[slot] = row + 1;
            std::memcpy(sh.raw.data() + slot * stride, src, w_bytes + s_bytes * (mxfp4 ? 1u : 2u));
        }
    };
    mutable std::shared_ptr<RowCache> cache;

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

    static void pread_exact(int fd, void* dst, size_t bytes, uint64_t offset) {
        size_t done = 0;
        while (done < bytes) {
            const ssize_t r = ::pread(fd, static_cast<uint8_t*>(dst) + done, bytes - done, off_t(offset + done));
            if (r <= 0) throw std::runtime_error("qwen4 MLX: pread failed on PLE shard");
            done += size_t(r);
        }
    }

    void decode_raw(const uint8_t* raw, float* dst) const {
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        const size_t groups = size_t(cols / group), words = size_t(group / 8);
        const uint8_t* wp = raw;
        const uint8_t* sp = raw + w_row_bytes;
        const uint8_t* bp = mxfp4 ? nullptr : (sp + s_row_bytes);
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

    void init_maps() {
        for (auto& sp : fds) {
            if (!sp || sp->fd < 0 || sp->map) continue;
            struct stat st{};
            if (::fstat(sp->fd, &st) == 0 && st.st_size > 0) {
                void* mp = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, sp->fd, 0);
                if (mp != MAP_FAILED) {
                    ::madvise(mp, size_t(st.st_size), MADV_RANDOM);
                    sp->map = static_cast<const uint8_t*>(mp);
                    sp->map_size = size_t(st.st_size);
                }
            }
        }
        auto ptr_for = [&](int fd, uint64_t off) -> const uint8_t* {
            for (const auto& sp : fds) {
                if (sp && sp->fd == fd && sp->map && off <= sp->map_size) return sp->map + off;
            }
            return nullptr;
        };
        for (auto& sh : shards) {
            sh.w_ptr = ptr_for(sh.w_fd, sh.w_off);
            sh.s_ptr = ptr_for(sh.s_fd, sh.s_off);
            if (!mxfp4) sh.b_ptr = ptr_for(sh.b_fd, sh.b_off);
        }
    }

    void read_raw(uint64_t row, uint8_t* raw) const {
        if (row >= total_rows) throw std::runtime_error("qwen4 MLX: PLE row index out of range");
        const auto it = std::upper_bound(shards.begin(), shards.end(), row,
                                         [](uint64_t r, const Shard& s) { return r < s.row_end; });
        const size_t idx = size_t(it - shards.begin());
        const uint64_t prev_end = idx ? shards[idx - 1].row_end : 0;
        const uint64_t local = row - prev_end;
        const auto& sh = shards[idx];
        if (sh.w_ptr && sh.s_ptr && (mxfp4 || sh.b_ptr)) {
            std::memcpy(raw, sh.w_ptr + local * w_row_bytes, w_row_bytes);
            std::memcpy(raw + w_row_bytes, sh.s_ptr + local * s_row_bytes, s_row_bytes);
            if (!mxfp4) std::memcpy(raw + w_row_bytes + s_row_bytes, sh.b_ptr + local * s_row_bytes, s_row_bytes);
            return;
        }
        pread_exact(sh.w_fd, raw, w_row_bytes, sh.w_off + local * w_row_bytes);
        pread_exact(sh.s_fd, raw + w_row_bytes, s_row_bytes, sh.s_off + local * s_row_bytes);
        if (!mxfp4) pread_exact(sh.b_fd, raw + w_row_bytes + s_row_bytes, s_row_bytes, sh.b_off + local * s_row_bytes);
    }

    void read_raw_split(uint64_t row, uint8_t* raw, int part) const {
        if (row >= total_rows) throw std::runtime_error("qwen4 MLX: PLE row index out of range");
        const auto it = std::upper_bound(shards.begin(), shards.end(), row,
                                         [](uint64_t r, const Shard& s) { return r < s.row_end; });
        const size_t idx = size_t(it - shards.begin());
        const uint64_t prev_end = idx ? shards[idx - 1].row_end : 0;
        const uint64_t local = row - prev_end;
        const auto& sh = shards[idx];
        if (part == 0) {
            if (sh.w_ptr) std::memcpy(raw, sh.w_ptr + local * w_row_bytes, w_row_bytes);
            else pread_exact(sh.w_fd, raw, w_row_bytes, sh.w_off + local * w_row_bytes);
        } else {
            if (sh.s_ptr && (mxfp4 || sh.b_ptr)) {
                std::memcpy(raw + w_row_bytes, sh.s_ptr + local * s_row_bytes, s_row_bytes);
                if (!mxfp4) std::memcpy(raw + w_row_bytes + s_row_bytes, sh.b_ptr + local * s_row_bytes, s_row_bytes);
            } else {
                pread_exact(sh.s_fd, raw + w_row_bytes, s_row_bytes, sh.s_off + local * s_row_bytes);
                if (!mxfp4) pread_exact(sh.b_fd, raw + w_row_bytes + s_row_bytes, s_row_bytes, sh.b_off + local * s_row_bytes);
            }
        }
    }

    void ensure_cache() const {
        if (!cache) cache = std::make_shared<RowCache>(w_row_bytes, s_row_bytes, mxfp4);
    }
    // Prefetch uncached rows into the row cache using the persistent worker pool; caller joins before gather().
    // For small batches (<= 16), weights and scales fault on separate threads concurrently (1 SSD roundtrip, not 2).
    void prefetch(std::vector<int32_t> ids) const {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        const size_t row_bytes = w_row_bytes + s_row_bytes * (mxfp4 ? 1u : 2u);
        std::vector<uint8_t> probe(row_bytes);
        std::vector<uint64_t> todo;
        for (const int32_t id : ids)
            if (id >= 0 && !cache->lookup(uint64_t(id), probe.data())) todo.push_back(uint64_t(id));
        if (todo.empty()) return;
        if (todo.size() <= 16) {
            std::vector<uint8_t> bufs(todo.size() * row_bytes);
            cache->pool.run(todo.size() * 2, [&](size_t t) {
                read_raw_split(todo[t >> 1], bufs.data() + (t >> 1) * row_bytes, int(t & 1));
            });
            for (size_t i = 0; i < todo.size(); ++i) cache->insert(todo[i], bufs.data() + i * row_bytes);
            return;
        }
        cache->pool.run(todo.size(), [&](size_t i) {
            std::vector<uint8_t> buf(row_bytes);
            read_raw(todo[i], buf.data());
            cache->insert(todo[i], buf.data());
        });
    }

    mlx::core::array gather(const std::vector<uint32_t>& ids) const {
        namespace mx = mlx::core;
        ensure_cache();
        const size_t n = ids.size(), row_bytes = w_row_bytes + s_row_bytes * (mxfp4 ? 1u : 2u);
        std::vector<float> out(n * size_t(cols));
        if (n >= 256 && !shards.empty() && shards[0].w_ptr) {
            constexpr size_t kChunk = 256;
            const size_t n_chunks = (n + kChunk - 1) / kChunk;
            cache->pool.run(n_chunks, [&](size_t ch) {
                const size_t i0 = ch * kChunk, i1 = std::min(n, i0 + kChunk);
                std::vector<uint8_t> raw(row_bytes);
                for (size_t i = i0; i < i1; ++i) {
                    if (!cache->lookup(ids[i], raw.data())) {
                        read_raw(ids[i], raw.data());
                        cache->insert(ids[i], raw.data());
                    }
                    decode_raw(raw.data(), out.data() + i * size_t(cols));
                }
            });
            return mx::array(out.data(), {int(n), cols}, mx::float32);
        }
        std::vector<size_t> misses;
        std::vector<uint8_t> raw(row_bytes);
        for (size_t i = 0; i < n; ++i) {
            if (cache->lookup(ids[i], raw.data())) {
                decode_raw(raw.data(), out.data() + i * size_t(cols));
            } else {
                misses.push_back(i);
            }
        }
        const size_t m = misses.size();
        if (m > 0) {
            std::vector<uint32_t> unique_ids;
            unique_ids.reserve(m);
            std::vector<std::pair<uint32_t, size_t>> order(m);
            for (size_t k = 0; k < m; ++k) order[k] = {ids[misses[k]], misses[k]};
            std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<size_t> group_start;
            for (size_t k = 0; k < m; ++k) {
                if (k == 0 || order[k].first != order[k - 1].first) {
                    unique_ids.push_back(order[k].first);
                    group_start.push_back(k);
                }
            }
            group_start.push_back(m);
            if (unique_ids.size() <= 16) {
                std::vector<uint8_t> bufs(unique_ids.size() * row_bytes);
                cache->pool.run(unique_ids.size() * 2, [&](size_t t) {
                    read_raw_split(unique_ids[t >> 1], bufs.data() + (t >> 1) * row_bytes, int(t & 1));
                });
                for (size_t u = 0; u < unique_ids.size(); ++u) {
                    const uint8_t* bp = bufs.data() + u * row_bytes;
                    cache->insert(unique_ids[u], bp);
                    const size_t first_idx = order[group_start[u]].second;
                    float* first_dst = out.data() + first_idx * size_t(cols);
                    decode_raw(bp, first_dst);
                    for (size_t k = group_start[u] + 1; k < group_start[u + 1]; ++k)
                        std::memcpy(out.data() + order[k].second * size_t(cols), first_dst, size_t(cols) * sizeof(float));
                }
            } else {
                cache->pool.run(unique_ids.size(), [&](size_t u) {
                    std::vector<uint8_t> buf(row_bytes);
                    read_raw(unique_ids[u], buf.data());
                    cache->insert(unique_ids[u], buf.data());
                    const size_t first_idx = order[group_start[u]].second;
                    float* first_dst = out.data() + first_idx * size_t(cols);
                    decode_raw(buf.data(), first_dst);
                    for (size_t k = group_start[u] + 1; k < group_start[u + 1]; ++k)
                        std::memcpy(out.data() + order[k].second * size_t(cols), first_dst, size_t(cols) * sizeof(float));
                });
            }
        }
        return mx::array(out.data(), {int(n), cols}, mx::float32);
    }
};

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
#include "qwen4_hc_ops.hpp"
#include "qwen4_io_helpers.hpp"
