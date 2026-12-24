#pragma once
// Hyper-connection combine+norm and attention prep/gate kernels for Qwen4-35B-A3B.
// Included from qwen4_ops.hpp (uses q4_eps_scalar, qwen4_hc_combine, qwen4_hc_norm).
#include "debug.hpp"
#include "kernel_rows.hpp"
#include "contig_rc.hpp"
#include "shape_constants.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tqllm::mlx_backend {

// Lazy HC norm (TQLLM_DEBUG=hc_lazy): for the n >= 256 packed down|inject + fused up-mix prefill path, the combine
// writes only the residual and the per-row inverse RMS; the down GEMM (gamma folded into the staged weights, inverse RMS
// per K segment) and the up-mix epilogue normalise the BF16 residual rows on the fly (no [n, hc, H] normed copy).
inline bool qwen4_hc_lazy_ok(int n, int hc, int hidden, int hc_low, const std::optional<Qwen4Matrix>& di, const Qwen4Matrix& up) {
    static const bool on = tqllm::debug_on("hc_lazy");
    return on && n >= 256 && hc == 4 && hidden % 64 == 0 && hidden / 4 <= 512 && di && di->nax && up.nax && !di->nax->q6 &&
           !up.nax->q6 && di->nax->group % 32 == 0 && up.nax->group % 32 == 0 && di->nax->columns % 64 == 0 &&
           (di->nax->columns / 64) % hc == 0 && up.nax->columns % 64 == 0 && di->nax->rows >= hc_low + hc &&
           di->nax->rows % 32 == 0 && up.nax->rows == hc * hidden;
}

// HC prefill down | inject GEMM -> {low (FP16 silu(x / hc), [n, hc_low] or the whole GEMM output read in place), inject F32}.
// Default: silu in the GEMM epilogue and up-mix reads its low columns in place (bitwise equal, one launch less);
// TQLLM_DEBUG=hc_down_split restores the separate silu / inject split kernel.
inline std::pair<mlx::core::array, mlx::core::array> qwen4_hc_down_prefill(const NaxAffine& di, const mlx::core::array& flat, int hc,
                                                                         int hc_low, const mlx::core::array* lz, const mlx::core::array* lzg) {
    namespace mx = mlx::core;
    static const bool ep = !tqllm::debug_on("hc_down_split");
    const int tn = di.rows % 64 ? 32 : 64, n = flat.shape(0);
    if (!ep) {
        auto both = nax_affine_prefill(di, flat, 0, std::nullopt, 32, tn, 4, 1, 1, 1, false, lz, lzg);
        return qwen4_hc_down_silu_inject(both, hc, hc_low, true);
    }
    auto both = nax_affine_prefill(di, flat, 3, std::nullopt, 32, tn, 4, 1, 1, 1, false, lz, lzg, {hc_low, hc});
    auto inj = mx::astype(mx::slice(both, {0, hc_low}, {n, hc_low + hc}), mx::float32);
    return {both, inj};
}

// Fused hyper-connection combine + next block per-stream RMSNorm -> {residual_next (F32/BF16), normed_next (F32/F16/BF16)}.
inline std::pair<mlx::core::array, mlx::core::array> qwen4_hc_combine_norm(
    const mlx::core::array& residual, const mlx::core::array& block_out, const mlx::core::array& inject,
    const mlx::core::array& gamma, float eps, int yn_mode = 0, bool yr_bf16 = false) {
    namespace mx = mlx::core;
    const int n = residual.shape(0), c = residual.shape(1), h = residual.shape(2);
    const mx::Dtype yn_dt = yn_mode == 1 ? mx::float16 : (yn_mode == 2 ? mx::bfloat16 : mx::float32);
    // yn_mode 3 (lazy norm): the second output is the per-row inverse RMS [n, c] F32 instead of the normed rows
    if (yn_mode == 3 && !(c == 4 && h % 4 == 0 && h / 4 <= 512)) throw std::invalid_argument("qwen4_hc_combine_norm: lazy needs hc 4");
    if (h % 4 != 0) {
        auto r = qwen4_hc_combine(residual, block_out, inject, yr_bf16);
        auto yn = qwen4_hc_norm(r, gamma, eps, yn_mode == 1);
        if (yn_mode == 2 && yn.dtype() != mx::bfloat16) yn = mx::astype(yn, mx::bfloat16);
        return {r, yn};
    }
    const int rmode = residual.dtype() == mx::float16 ? 1 : (residual.dtype() == mx::bfloat16 ? 2 : 0);
    const int bmode = block_out.dtype() == mx::float16 ? 1 : (block_out.dtype() == mx::bfloat16 ? 2 : 0);
    auto r_in = (rmode != 0 || residual.dtype() == mx::float32)
                    ? (residual.flags().row_contiguous ? residual : tqllm::mlx_backend::contig_rc(residual))
                    : tqllm::mlx_backend::contig_rc(mx::astype(residual, mx::float32));
    auto b_in = (bmode != 0 || block_out.dtype() == mx::float32)
                    ? (block_out.flags().row_contiguous ? block_out : tqllm::mlx_backend::contig_rc(block_out))
                    : tqllm::mlx_backend::contig_rc(mx::astype(block_out, mx::float32));
    auto i32 = inject.dtype() == mx::float32 ? (inject.flags().row_contiguous ? inject : tqllm::mlx_backend::contig_rc(inject))
                                             : tqllm::mlx_backend::contig_rc(mx::astype(inject, mx::float32));
    auto g32 = gamma.dtype() == mx::float32 ? (gamma.flags().row_contiguous ? gamma : tqllm::mlx_backend::contig_rc(gamma))
                                            : tqllm::mlx_backend::contig_rc(mx::astype(gamma, mx::float32));
    if (c == 4 && h / 4 <= 512) {
        // One 256-thread (8-SG) TG per token: 2 simdgroups per stream (IT=8 for H=2048 -> 32 regs/thread), L1-shared block_out, 1 barrier.
        static auto kernel_tok = mx::fast::metal_kernel("tqllm_qwen4_hc_combine_norm_tok", {"R", "B", "INJ", "G", "EPS"}, {"YR", "YN"}, R"METAL(
    const uint t = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint stream = sg >> 1;
    const uint sg_sub = sg & 1u;
    const uint row = t * 4u + stream;
    const uint h4 = uint(H4);
    const float scatter = 2.0f / (1.0f + exp(-INJ[row] * 0.25f));
    const size_t rbase = size_t(row) * h4;
    const size_t bbase = size_t(t) * h4;
    const device float4* gr = (const device float4*)(G + size_t(stream) * uint(H));
    constexpr uint IT = (uint(H4) + 63u) / 64u;
    float4 reg[IT];
    float ss = 0.0f;
    const uint j0 = sg_sub * 32u + lane;
    for (uint it = 0u; it < IT; ++it) {
        const uint j = j0 + it * 64u;
        if (j < h4) {
            float4 rv;
            if (RMODE == 1) rv = float4(((const device half4*)R)[rbase + j]);
            else if (RMODE == 2) {
                const ushort4 ur = ((const device ushort4*)R)[rbase + j];
                rv = float4(as_type<float>(uint(ur.x) << 16), as_type<float>(uint(ur.y) << 16),
                            as_type<float>(uint(ur.z) << 16), as_type<float>(uint(ur.w) << 16));
            } else rv = ((const device float4*)R)[rbase + j];
            float4 bv;
            if (BMODE == 1) bv = float4(((const device half4*)B)[bbase + j]);
            else if (BMODE == 2) {
                const ushort4 u = ((const device ushort4*)B)[bbase + j];
                bv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                            as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            } else bv = ((const device float4*)B)[bbase + j];
            const float4 rn = fma(bv, float4(scatter), rv);
            reg[it] = rn;
            ss += dot(rn, rn);
        }
    }
    const float ssum = simd_sum(ss);
    threadgroup float part[4][2];
    if (lane == 0u) part[stream][sg_sub] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = part[stream][0] + part[stream][1];
    const float inv = rsqrt(total / float(H) + EPS[0]);
    if (YNMODE == 3 && sg_sub == 0u && lane == 0u) ((device float*)YN)[row] = inv;  // lazy norm: consumers scale the residual rows
    for (uint it = 0u; it < IT; ++it) {
        const uint j = j0 + it * 64u;
        if (j < h4) {
            const float4 rn = reg[it];
            if (YRBF16) {
                ((device ushort4*)YR)[rbase + j] = ushort4(as_type<ushort>(bfloat16_t(rn.x)), as_type<ushort>(bfloat16_t(rn.y)),
                                                            as_type<ushort>(bfloat16_t(rn.z)), as_type<ushort>(bfloat16_t(rn.w)));
            } else ((device float4*)YR)[rbase + j] = rn;
            const float4 n4 = (rn * inv) * gr[j];
            if (YNMODE == 1) {
                ((device half4*)YN)[rbase + j] = half4(n4);
            } else if (YNMODE == 2) {
                ((device ushort4*)YN)[rbase + j] = ushort4(as_type<ushort>(bfloat16_t(n4.x)), as_type<ushort>(bfloat16_t(n4.y)),
                                                            as_type<ushort>(bfloat16_t(n4.z)), as_type<ushort>(bfloat16_t(n4.w)));
            } else if (YNMODE == 0) {
                ((device float4*)YN)[rbase + j] = n4;
            }
        }
    }
)METAL");
        auto res = kernel_tok({std::move(r_in), std::move(b_in), std::move(i32), std::move(g32), q4_eps_scalar(eps)},
                              {{n, c, h}, yn_mode == 3 ? mx::Shape{n, c} : mx::Shape{n, c, h}}, {yr_bf16 ? mx::bfloat16 : mx::float32, yn_dt},
                              {256 * n, 1, 1}, {256, 1, 1},
                              {{"H", h}, {"H4", h / 4}, {"RMODE", rmode}, {"BMODE", bmode},
                               {"YRBF16", int(yr_bf16)}, {"YNMODE", yn_mode}},
                              std::nullopt, false, mx::Device(mx::Device::gpu));
        return {res[0], res[1]};
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qwen4_hc_combine_norm", {"R", "B", "INJ", "G", "EPS"}, {"YR", "YN"}, R"METAL(
    const uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    const uint t = row / uint(C), stream = row % uint(C), h4 = uint(H4);
    const float scatter = 2.0f / (1.0f + exp(-INJ[row] / float(C)));
    const size_t rbase = size_t(row) * h4;
    const size_t bbase = size_t(t) * h4;
    const device float4* gr = (const device float4*)(G + size_t(stream) * uint(H));
    float ss = 0.0f;
    if (h4 <= 512u) {
        float4 reg[4];
        for (uint it = 0u; it < 4u; ++it) {
            const uint j = tid + it * 128u;
            if (j < h4) {
                float4 rv;
                if (RMODE == 1) rv = float4(((const device half4*)R)[rbase + j]);
                else if (RMODE == 2) {
                    const ushort4 ur = ((const device ushort4*)R)[rbase + j];
                    rv = float4(as_type<float>(uint(ur.x) << 16), as_type<float>(uint(ur.y) << 16),
                                as_type<float>(uint(ur.z) << 16), as_type<float>(uint(ur.w) << 16));
                } else rv = ((const device float4*)R)[rbase + j];
                float4 bv;
                if (BMODE == 1) bv = float4(((const device half4*)B)[bbase + j]);
                else if (BMODE == 2) {
                    const ushort4 u = ((const device ushort4*)B)[bbase + j];
                    bv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
                } else bv = ((const device float4*)B)[bbase + j];
                const float4 rn = fma(bv, float4(scatter), rv);
                reg[it] = rn;
                ss += dot(rn, rn);
            }
        }
        const float ssum = simd_sum(ss);
        threadgroup float part[4];
        if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = (part[0] + part[1]) + (part[2] + part[3]);
        const float inv = rsqrt(total / float(H) + EPS[0]);
        for (uint it = 0u; it < 4u; ++it) {
            const uint j = tid + it * 128u;
            if (j < h4) {
                const float4 rn = reg[it];
                if (YRBF16) {
                    ((device ushort4*)YR)[rbase + j] = ushort4(as_type<ushort>(bfloat16_t(rn.x)), as_type<ushort>(bfloat16_t(rn.y)),
                                                                as_type<ushort>(bfloat16_t(rn.z)), as_type<ushort>(bfloat16_t(rn.w)));
                } else ((device float4*)YR)[rbase + j] = rn;
                const float4 n4 = (rn * inv) * gr[j];
                if (YNMODE == 1) {
                    ((device half4*)YN)[rbase + j] = half4(n4);
                } else if (YNMODE == 2) {
                    ((device ushort4*)YN)[rbase + j] = ushort4(as_type<ushort>(bfloat16_t(n4.x)), as_type<ushort>(bfloat16_t(n4.y)),
                                                                as_type<ushort>(bfloat16_t(n4.z)), as_type<ushort>(bfloat16_t(n4.w)));
                } else {
                    ((device float4*)YN)[rbase + j] = n4;
                }
            }
        }
    } else {
        for (uint j = tid; j < h4; j += 128u) {
            float4 rv;
            if (RMODE == 1) rv = float4(((const device half4*)R)[rbase + j]);
            else if (RMODE == 2) {
                const ushort4 ur = ((const device ushort4*)R)[rbase + j];
                rv = float4(as_type<float>(uint(ur.x) << 16), as_type<float>(uint(ur.y) << 16),
                            as_type<float>(uint(ur.z) << 16), as_type<float>(uint(ur.w) << 16));
            } else rv = ((const device float4*)R)[rbase + j];
            float4 bv;
            if (BMODE == 1) bv = float4(((const device half4*)B)[bbase + j]);
            else if (BMODE == 2) {
                const ushort4 u = ((const device ushort4*)B)[bbase + j];
                bv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                            as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            } else bv = ((const device float4*)B)[bbase + j];
            const float4 rn = fma(bv, float4(scatter), rv);
            if (YRBF16) {
                ((device ushort4*)YR)[rbase + j] = ushort4(as_type<ushort>(bfloat16_t(rn.x)), as_type<ushort>(bfloat16_t(rn.y)),
                                                            as_type<ushort>(bfloat16_t(rn.z)), as_type<ushort>(bfloat16_t(rn.w)));
            } else ((device float4*)YR)[rbase + j] = rn;
            ss += dot(rn, rn);
        }
        const float ssum = simd_sum(ss);
        threadgroup float part[4];
        if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = (part[0] + part[1]) + (part[2] + part[3]);
        const float inv = rsqrt(total / float(H) + EPS[0]);
        for (uint j = tid; j < h4; j += 128u) {
            float4 rn;
            if (YRBF16) {
                const ushort4 u = ((const device ushort4*)YR)[rbase + j];
                rn = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                            as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            } else rn = ((const device float4*)YR)[rbase + j];
            const float4 n4 = (rn * inv) * gr[j];
            if (YNMODE == 1) {
                ((device half4*)YN)[rbase + j] = half4(n4);
            } else if (YNMODE == 2) {
                ((device ushort4*)YN)[rbase + j] = ushort4(as_type<ushort>(bfloat16_t(n4.x)), as_type<ushort>(bfloat16_t(n4.y)),
                                                            as_type<ushort>(bfloat16_t(n4.z)), as_type<ushort>(bfloat16_t(n4.w)));
            } else {
                ((device float4*)YN)[rbase + j] = n4;
            }
        }
    }
)METAL");
    auto res = kernel({std::move(r_in), std::move(b_in), std::move(i32), std::move(g32), q4_eps_scalar(eps)},
                      {{n, c, h}, {n, c, h}}, {yr_bf16 ? mx::bfloat16 : mx::float32, yn_dt},
                      {128 * n * c, 1, 1}, {128, 1, 1},
                      {{"C", c}, {"H", h}, {"H4", h / 4}, {"RMODE", rmode}, {"BMODE", bmode},
                       {"YRBF16", int(yr_bf16)}, {"YNMODE", yn_mode}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1]};
}

// Fused Q/K RMSNorm + BF16 + NeoX RoPE + transpose + V cast from packed QKV+gate [m, heads*2*hd + 2*kvheads*hd].
// q_mode == 0: Q [1, heads, m, hd] F32 (BF16-rounded).
// q_mode == 1: Q [1, kvheads, mp8, gqa, hd] BF16 (for coop8, mp8 = ceil(m/8)*8).
// q_mode == 2: Q [1, heads, mp16, hd] F16 (for legacy16, mp16 = ceil(m/16)*16).
// kv_int8 == false: returns {Q, K16 [1, kvheads, m, hd] BF16, V16 [1, kvheads, m, hd] BF16}.
// kv_int8 == true:  returns {Q, K8  [1, kvheads, m, 272] uint8, V8 [1, kvheads, m, 272] uint8} (256 int8 + 8 half per-32 scales).
inline std::array<mlx::core::array, 3> qwen4_attn_prep(
    const mlx::core::array& all, const mlx::core::array& q_norm, const mlx::core::array& k_norm,
    const mlx::core::array& pos_arr, bool pos_per_row, int heads, int kvheads, int hd, int rot, float theta, float eps,
    int q_mode = 0, bool kv_int8 = false) {
    namespace mx = mlx::core;
    const int m = all.shape(0), qdim = heads * 2 * hd, kdim = kvheads * hd;
    if (hd != 256 || rot < 0 || rot > hd || (rot & 1) != 0 || all.shape(1) != qdim + 2 * kdim ||
        q_mode < 0 || q_mode > 2 || (q_mode == 1 && heads % kvheads != 0))
        throw std::invalid_argument("qwen4_attn_prep: invalid shape");
    const int all_mode = all.dtype() == mx::float16 ? 1 : (all.dtype() == mx::bfloat16 ? 2 : 0);
    const int gqa = q_mode == 1 ? (heads / kvheads) : 1;
    const int mp = q_mode == 1 ? ((m + 7) / 8 * 8) : (q_mode == 2 ? ((m + 15) / 16 * 16) : m);
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_q4_attn_prep", {"TQ_ROWS", "ALL", "QN", "KN", "POS", "TH", "EPS"}, {"Q", "K", "V"}, R"METAL(
    const int M = TQ_ROWS[0];
    const uint d = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint block = threadgroup_position_in_grid.x, t = threadgroup_position_in_grid.y;
    if (t >= uint(M)) {
        if (block < uint(H)) {
            if (Q_MODE == 1) {
                const uint kh = block / uint(GQA), hl = block % uint(GQA);
                const size_t q_dst = (((size_t(kh) * uint(MP) + t) * uint(GQA) + hl) * uint(HD) + d);
                ((device bfloat16_t*)Q)[q_dst] = bfloat16_t(0.0f);
            } else if (Q_MODE == 2) {
                ((device half*)Q)[(size_t(block) * uint(MP) + t) * uint(HD) + d] = half(0.0f);
            }
        }
        return;
    }
    if (block < uint(H)) {
        const size_t src = size_t(t) * uint(ALL_S) + block * (2u * uint(HD)) + d;
        const float xv = ALL_MODE == 1 ? float(((const device half*)ALL)[src])
                       : (ALL_MODE == 2 ? float(((const device bfloat16_t*)ALL)[src])
                                        : ((const device float*)ALL)[src]);
        const float ss = simd_sum(xv * xv);
        threadgroup float sh[8];
        if (lane == 0u) sh[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sh[i];
        const float inv = rsqrt(tot / float(HD) + EPS[0]);
        threadgroup float buf[256];
        buf[d] = float(bfloat16_t((xv * inv) * QN[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o = buf[d];
        if (d < uint(ROT)) {
            const uint hr = uint(ROT) >> 1;
            const uint i = d < hr ? d : (d - hr);
            const int pos = POS_ARR ? POS[t] : (POS[0] + int(t));
            const float ang = float(pos) * pow(TH[0], -float(2u * i) / float(ROT));
            const float c = cos(ang), s = sin(ang);
            o = d < hr ? (buf[d] * c - buf[d + hr] * s) : (buf[d] * c + buf[d - hr] * s);
            o = float(bfloat16_t(o));
        }
        if (Q_MODE == 1) {
            const uint kh = block / uint(GQA), hl = block % uint(GQA);
            const size_t q_dst = (((size_t(kh) * uint(MP) + t) * uint(GQA) + hl) * uint(HD) + d);
            ((device bfloat16_t*)Q)[q_dst] = bfloat16_t(o);
        } else if (Q_MODE == 2) {
            ((device half*)Q)[(size_t(block) * uint(MP) + t) * uint(HD) + d] = half(o);
        } else {
            ((device float*)Q)[(size_t(block) * uint(M) + t) * uint(HD) + d] = o;
        }
    } else if (block < uint(H + KVH)) {
        const uint kh = block - uint(H);
        const size_t src = size_t(t) * uint(ALL_S) + uint(QDIM) + kh * uint(HD) + d;
        const float xv = ALL_MODE == 1 ? float(((const device half*)ALL)[src])
                       : (ALL_MODE == 2 ? float(((const device bfloat16_t*)ALL)[src])
                                        : ((const device float*)ALL)[src]);
        const float ss = simd_sum(xv * xv);
        threadgroup float sh[8];
        if (lane == 0u) sh[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sh[i];
        const float inv = rsqrt(tot / float(HD) + EPS[0]);
        threadgroup float buf[256];
        buf[d] = float(bfloat16_t((xv * inv) * KN[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o = buf[d];
        if (d < uint(ROT)) {
            const uint hr = uint(ROT) >> 1;
            const uint i = d < hr ? d : (d - hr);
            const int pos = POS_ARR ? POS[t] : (POS[0] + int(t));
            const float ang = float(pos) * pow(TH[0], -float(2u * i) / float(ROT));
            const float c = cos(ang), s = sin(ang);
            o = d < hr ? (buf[d] * c - buf[d + hr] * s) : (buf[d] * c + buf[d - hr] * s);
        }
        if (KV_I8) {
            const float amax = simd_max(fabs(o));
            const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
            device uchar* dst = ((device uchar*)K) + (size_t(kh) * uint(M) + t) * 272u;
            ((device int8_t*)dst)[d] = int8_t(clamp(rint(o * inv_s), -127.0f, 127.0f));
            if (lane == 0u) ((device half*)(dst + 256u))[sg] = half(sc);
        } else {
            ((device bfloat16_t*)K)[(size_t(kh) * uint(M) + t) * uint(HD) + d] = bfloat16_t(o);
        }
    } else {
        const uint kh = block - uint(H + KVH);
        const size_t src = size_t(t) * uint(ALL_S) + uint(QDIM + KDIM) + kh * uint(HD) + d;
        const float xv = ALL_MODE == 1 ? float(((const device half*)ALL)[src])
                       : (ALL_MODE == 2 ? float(((const device bfloat16_t*)ALL)[src])
                                        : ((const device float*)ALL)[src]);
        if (KV_I8) {
            const float amax = simd_max(fabs(xv));
            const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
            device uchar* dst = ((device uchar*)V) + (size_t(kh) * uint(M) + t) * 272u;
            ((device int8_t*)dst)[d] = int8_t(clamp(rint(xv * inv_s), -127.0f, 127.0f));
            if (lane == 0u) ((device half*)(dst + 256u))[sg] = half(sc);
        } else {
            ((device bfloat16_t*)V)[(size_t(kh) * uint(M) + t) * uint(HD) + d] = bfloat16_t(xv);
        }
    }
)METAL");
    uint32_t th_bits = 0;
    std::memcpy(&th_bits, &theta, sizeof(th_bits));
    auto th_arr = shape_constant("q4_rope_th", {int(th_bits)}, [&] { return mx::array(&theta, {1}, mx::float32); });
    auto all_in = (all_mode != 0 || all.dtype() == mx::float32)
                      ? (all.flags().row_contiguous ? all : tqllm::mlx_backend::contig_rc(all))
                      : tqllm::mlx_backend::contig_rc(mx::astype(all, mx::float32));
    auto qn_in = q_norm.dtype() == mx::float32 ? (q_norm.flags().row_contiguous ? q_norm : tqllm::mlx_backend::contig_rc(q_norm))
                                               : tqllm::mlx_backend::contig_rc(mx::astype(q_norm, mx::float32));
    auto kn_in = k_norm.dtype() == mx::float32 ? (k_norm.flags().row_contiguous ? k_norm : tqllm::mlx_backend::contig_rc(k_norm))
                                               : tqllm::mlx_backend::contig_rc(mx::astype(k_norm, mx::float32));
    auto pos_in = pos_arr.dtype() == mx::int32 ? (pos_arr.flags().row_contiguous ? pos_arr : tqllm::mlx_backend::contig_rc(pos_arr))
                                               : tqllm::mlx_backend::contig_rc(mx::astype(pos_arr, mx::int32));
    const mx::Shape q_shape = q_mode == 1 ? mx::Shape{1, kvheads, mp, gqa, hd} : mx::Shape{1, heads, mp, hd};
    const mx::Dtype q_dt = q_mode == 1 ? mx::bfloat16 : (q_mode == 2 ? mx::float16 : mx::float32);
    const int kv_w = kv_int8 ? 272 : hd;
    const mx::Dtype kv_dt = kv_int8 ? mx::uint8 : mx::bfloat16;
    auto res = kernel({q4_rows_scalar(m), std::move(all_in), std::move(qn_in), std::move(kn_in), std::move(pos_in),
                       std::move(th_arr), q4_eps_scalar(eps)},
                      {q_shape, {1, kvheads, m, kv_w}, {1, kvheads, m, kv_w}},
                      {q_dt, kv_dt, kv_dt},
                      {(heads + 2 * kvheads) * hd, mp, 1}, {hd, 1, 1},
                      {{"H", heads}, {"KVH", kvheads}, {"HD", hd}, {"ROT", rot},
                       {"QDIM", qdim}, {"KDIM", kdim}, {"ALL_S", all.shape(1)}, {"POS_ARR", int(pos_per_row)},
                       {"ALL_MODE", all_mode}, {"Q_MODE", q_mode}, {"GQA", gqa}, {"MP", mp}, {"KV_I8", int(kv_int8)}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {res[0], res[1], res[2]};
}

// Pack [1, kvh, m, 256] BF16 -> [1, kvh, m, 272] uint8 (256 int8 + 8 half per-32-dim scales).
inline mlx::core::array qwen4_pack_kv_int8(const mlx::core::array& x) {
    namespace mx = mlx::core;
    const int kvh = x.shape(1), m = x.shape(2);
    static auto kernel = mx::fast::metal_kernel("tqllm_q4_pack_kv_i8", {"X", "P"}, {"Y"}, R"METAL(
    const uint d = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y, kh = threadgroup_position_in_grid.z, M = uint(P[0]);
    if (t >= M) return;
    const float v = float(X[(size_t(kh) * M + t) * 256u + d]);
    const float amax = simd_max(fabs(v));
    const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
    device uchar* dst = Y + (size_t(kh) * M + t) * 272u;
    ((device int8_t*)dst)[d] = int8_t(clamp(rint(v * inv_s), -127.0f, 127.0f));
    if (lane == 0u) ((device half*)(dst + 256u))[sg] = half(sc);
)METAL");
    auto xin = x.dtype() == mx::bfloat16 ? tqllm::mlx_backend::contig_rc(x) : tqllm::mlx_backend::contig_rc(mx::astype(x, mx::bfloat16));
    return kernel({std::move(xin), q4_rows_scalar(m)}, {{1, kvh, m, 272}}, {mx::uint8},
                  {256, m, kvh}, {256, 1, 1}, {}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Dequantize first `rows` of [1, kvh, cap, 272] uint8 -> [1, kvh, rows, 256] BF16.
inline mlx::core::array qwen4_dequant_kv_int8(const mlx::core::array& x, int rows) {
    namespace mx = mlx::core;
    const int kvh = x.shape(1), cap = x.shape(2);
    static auto kernel = mx::fast::metal_kernel("tqllm_q4_dequant_kv_i8", {"X", "P"}, {"Y"}, R"METAL(
    const uint d = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y, kh = threadgroup_position_in_grid.z;
    const uint R = uint(P[0]), CAP = uint(P[1]);
    if (t >= R) return;
    const device uchar* src = X + (size_t(kh) * CAP + t) * 272u;
    const float sc = float(((const device half*)(src + 256u))[sg]);
    Y[(size_t(kh) * R + t) * 256u + d] = bfloat16_t(float(((const device int8_t*)src)[d]) * sc);
)METAL");
    const int32_t pv[2] = {rows, cap};
    return kernel({tqllm::mlx_backend::contig_rc(x), mx::array(pv, {2}, mx::int32)}, {{1, kvh, rows, 256}}, {mx::bfloat16},
                  {256, rows, kvh}, {256, 1, 1}, {}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused attention output transpose + sigmoid(gate) multiply -> [m, heads * hd] (F32 or F16).
// Accepts out as [1, heads, m, hd] (4D) or [1, kvh, m, gqa, hd] (5D), in F32/F16/BF16, and all in F32/F16/BF16.
inline mlx::core::array qwen4_attn_gate(const mlx::core::array& out, const mlx::core::array& all,
                                        int heads, int hd, bool out_fp16 = false) {
    namespace mx = mlx::core;
    const int out_layout = out.ndim() == 5 ? 1 : 0;
    const int m = out.shape(2), out_cols = heads * hd;
    const int gqa = out_layout == 1 ? out.shape(3) : 1;
    if ((out_layout == 0 && (out.ndim() != 4 || out.shape(1) != heads || out.shape(3) != hd)) ||
        (out_layout == 1 && (out.shape(1) * gqa != heads || out.shape(4) != hd)))
        throw std::invalid_argument("qwen4_attn_gate: invalid output layout");
    const int out_mode = out.dtype() == mx::float16 ? 1 : (out.dtype() == mx::bfloat16 ? 2 : 0);
    const int all_mode = all.dtype() == mx::float16 ? 1 : (all.dtype() == mx::bfloat16 ? 2 : 0);
    auto out_in = (out_mode != 0 || out.dtype() == mx::float32)
                      ? (out.flags().row_contiguous ? out : tqllm::mlx_backend::contig_rc(out))
                      : tqllm::mlx_backend::contig_rc(mx::astype(out, mx::float32));
    auto all_in = (all_mode != 0 || all.dtype() == mx::float32)
                      ? (all.flags().row_contiguous ? all : tqllm::mlx_backend::contig_rc(all))
                      : tqllm::mlx_backend::contig_rc(mx::astype(all, mx::float32));
    if (hd % 4 == 0) {
        static auto kernel4 = mx::fast::metal_kernel(
            "tqllm_q4_attn_gate4", {"TQ_ROWS", "OUT", "ALL"}, {"Y"}, R"METAL(
    const int M = TQ_ROWS[0];
    const uint i = thread_position_in_grid.x;
    const uint h = uint(H), hd4 = uint(HD4);
    const uint total4 = uint(M) * h * hd4;
    if (i >= total4) return;
    const uint t = i / (h * hd4), rem = i % (h * hd4);
    const uint head = rem / hd4, d4 = rem % hd4;
    size_t o_idx;
    if (OUT_LAYOUT == 1) {
        const uint kh = head / uint(GQA), hl = head % uint(GQA);
        o_idx = (((size_t(kh) * uint(M) + t) * uint(GQA) + hl) * hd4) + d4;
    } else {
        o_idx = (size_t(head) * uint(M) + t) * hd4 + d4;
    }
    float4 o4;
    if (OUT_MODE == 1) o4 = float4(((const device half4*)OUT)[o_idx]);
    else if (OUT_MODE == 2) {
        const ushort4 u = ((const device ushort4*)OUT)[o_idx];
        o4 = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                    as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
    } else o4 = ((const device float4*)OUT)[o_idx];
    const size_t g_idx = size_t(t) * uint(ALL_S4) + (head * 2u + 1u) * hd4 + d4;
    float4 g4;
    if (ALL_MODE == 1) g4 = float4(((const device half4*)ALL)[g_idx]);
    else if (ALL_MODE == 2) {
        const ushort4 u = ((const device ushort4*)ALL)[g_idx];
        g4 = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                    as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
    } else g4 = ((const device float4*)ALL)[g_idx];
    const float4 raw = o4 * (float4(1.0f) / (float4(1.0f) + exp(-g4)));
    const float4 v4(float(bfloat16_t(raw.x)), float(bfloat16_t(raw.y)),
                    float(bfloat16_t(raw.z)), float(bfloat16_t(raw.w)));
    if (OUT_FP16) ((device half4*)Y)[i] = half4(v4);
    else ((device float4*)Y)[i] = v4;
)METAL");
        const int total4 = m * (out_cols / 4);
        return kernel4({kernel_rows(m), std::move(out_in), std::move(all_in)},
                       {{m, out_cols}}, {out_fp16 ? mx::float16 : mx::float32},
                       {total4, 1, 1}, {std::min(256, total4), 1, 1},
                       {{"H", heads}, {"HD4", hd / 4}, {"ALL_S4", all.shape(1) / 4}, {"OUT_FP16", int(out_fp16)},
                        {"OUT_MODE", out_mode}, {"ALL_MODE", all_mode}, {"OUT_LAYOUT", out_layout}, {"GQA", gqa}},
                       std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_q4_attn_gate", {"TQ_ROWS", "OUT", "ALL"}, {"Y"}, R"METAL(
    const int M = TQ_ROWS[0];
    const uint i = thread_position_in_grid.x;
    const uint total = uint(M) * uint(H) * uint(HD);
    if (i >= total) return;
    const uint t = i / (uint(H) * uint(HD)), rem = i % (uint(H) * uint(HD));
    const uint h = rem / uint(HD), d = rem % uint(HD);
    size_t o_idx;
    if (OUT_LAYOUT == 1) {
        const uint kh = h / uint(GQA), hl = h % uint(GQA);
        o_idx = (((size_t(kh) * uint(M) + t) * uint(GQA) + hl) * uint(HD)) + d;
    } else {
        o_idx = (size_t(h) * uint(M) + t) * uint(HD) + d;
    }
    const float o = OUT_MODE == 1 ? float(((const device half*)OUT)[o_idx])
                  : (OUT_MODE == 2 ? float(((const device bfloat16_t*)OUT)[o_idx]) : ((const device float*)OUT)[o_idx]);
    const size_t g_idx = size_t(t) * uint(ALL_S) + (h * 2u + 1u) * uint(HD) + d;
    const float g = ALL_MODE == 1 ? float(((const device half*)ALL)[g_idx])
                  : (ALL_MODE == 2 ? float(((const device bfloat16_t*)ALL)[g_idx]) : ((const device float*)ALL)[g_idx]);
    const float v = float(bfloat16_t(o * (1.0f / (1.0f + exp(-g)))));
    if (OUT_FP16) ((device half*)Y)[i] = half(v);
    else ((device float*)Y)[i] = v;
)METAL");
    const int total = m * out_cols;
    return kernel({kernel_rows(m), std::move(out_in), std::move(all_in)},
                  {{m, out_cols}}, {out_fp16 ? mx::float16 : mx::float32},
                  {total, 1, 1}, {std::min(256, total), 1, 1},
                  {{"H", heads}, {"HD", hd}, {"ALL_S", all.shape(1)}, {"OUT_FP16", int(out_fp16)},
                   {"OUT_MODE", out_mode}, {"ALL_MODE", all_mode}, {"OUT_LAYOUT", out_layout}, {"GQA", gqa}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

}  // namespace tqllm::mlx_backend
