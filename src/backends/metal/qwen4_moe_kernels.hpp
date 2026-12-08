#pragma once
// Fused Metal MoE kernels for Qwen4-35B-A3B (MLX mxfp4 / affine AND GGUF K-quant / IQ / Q8_0):
//   - qwen4_moe_gu: fused gate_proj + up_proj + silu(gate) * up
//   - qwen4_moe_down_combine: fused down_proj + weighted sum over top-k + shared_expert residual add
#include "kquant.hpp"
#include "kernel_rows.hpp"
#include "qwen4_ops.hpp"
#include "shape_constants.hpp"
#include "mlx_floatx.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

namespace tqllm::mlx_backend {

struct Qwen4ExpertBank {
    mlx::core::array weight;  // MLX: [E, O, K*bits/32] uint32; GGUF: [E, O, K/be, bb] uint8
    std::optional<mlx::core::array> scales, biases;
    int group = 0, bits = 0;
    std::string mode;         // "mxfp4", "affine", or "" (gguf)
    uint32_t gguf_type = 0;   // GGML_IQ4_XS, GGML_Q4_K, GGML_Q8_0, etc. (0 = MLX)
    int be = 0, bb = 0;       // block elements, block bytes (GGUF)
    int rows = 0, cols = 0;   // O, K
    std::optional<mlx::core::array> nax_words;   // [E, O/32, K/16, 32, 2] uint32
    std::optional<mlx::core::array> nax_scales;  // [E, O/32, K/group, 32] uint8 (mxfp4) or uint16 (affine)
    std::optional<mlx::core::array> nax_biases;  // [E, O/32, K/group, 32] uint16 (affine only)
};

namespace q4_moe_detail {

inline const std::string& header() { return q4_metal_header(); }

inline const std::string& nax_header() {
    static const std::string h = R"METAL(
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
constant half Q4N_MXFP4[16] = {0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
                                -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h};
inline float4 q4n_bf16x4(ushort4 v) {
    return float4(as_type<float>(uint(v.x) << 16), as_type<float>(uint(v.y) << 16),
                  as_type<float>(uint(v.z) << 16), as_type<float>(uint(v.w) << 16));
}
inline float4 q4n_e8m0x4(uchar4 v) {
    return float4(as_type<float>(uint(v.x) << 23), as_type<float>(uint(v.y) << 23),
                  as_type<float>(uint(v.z) << 23), as_type<float>(uint(v.w) << 23));
}
template <bool MXFP4>
inline void q4n_decode_cb(uint2 w, float4 s0, float4 s1, float4 b0, float4 b1, thread half* cb) {
    if (MXFP4) {
        for (short i = 0; i < 8; ++i) {
            cb[i] = half(float(Q4N_MXFP4[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
            cb[8 + i] = half(float(Q4N_MXFP4[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
        }
    } else {
        for (short p = 0; p < 4; ++p) {
            const uint l0 = (w.x >> (4 * p)) & 0x000F000Fu;
            const uint l1 = (w.y >> (4 * p)) & 0x000F000Fu;
            const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
            const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
            const half2 v0 = half2(fma(q0, float2(s0[p]), float2(b0[p])));
            const half2 v1 = half2(fma(q1, float2(s1[p]), float2(b1[p])));
            cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
        }
    }
}
)METAL";
    return h;
}

inline const std::string& kq_header() {
    static const std::string h = std::string(kquant_metal_header()) + R"METAL(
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
template <int TYPE>
inline float q4_kq_val(const device uchar* p, uint e, const device uint32_t* grid, const device int8_t* kv) {
    if (TYPE == 8) {
        return kq_half(p) * float(reinterpret_cast<const device char*>(p + 2)[e]);
    }
    return kq_value<TYPE>(p, e, grid, kv);
}
)METAL";
    return h;
}

}  // namespace q4_moe_detail

// Fused gate + up + silu(gate) * up for MLX mxfp4/affine 4-bit: x [n, K] F32, ids [n, topk] uint32 -> [n, topk, O] F32.
inline mlx::core::array qwen4_moe_gu(const mlx::core::array& x, const mlx::core::array& ids,
                                     const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up) {
    namespace mx = mlx::core;
    const int n = x.shape(0), topk = ids.shape(1), O = gate.rows, K = x.shape(1);
    if (gate.gguf_type || up.gguf_type || gate.bits != 4 || up.bits != 4 || gate.mode != up.mode ||
        gate.group != up.group || (gate.mode != "mxfp4" && gate.mode != "affine") || K % 512 != 0)
        throw std::invalid_argument("qwen4_moe_gu: unsupported MLX expert bank format");
    const bool mxfp4 = gate.mode == "mxfp4";
    constexpr int kSG = 8, kTO = 2;
    const int groups = (O + kSG * kTO - 1) / (kSG * kTO);
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qwen4_moe_gu", {"X", "IDS", "GW", "GS", "GB", "UW", "US", "UB"}, {"Y"}, R"METAL(
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint p = threadgroup_position_in_grid.y;
    const uint t = p / uint(TOPK), e = IDS[p];
    const uint o0 = (threadgroup_position_in_grid.x * uint(SG) + sg) * uint(TO);
    if (o0 >= uint(O)) return;
    const uint wstride = uint(K) / 8u, sstride = uint(K) / uint(GROUP);
    const size_t ebase_w = size_t(e) * uint(O) * wstride;
    const size_t ebase_s = size_t(e) * uint(O) * sstride;
    const device float* xrow = X + size_t(t) * uint(K);
    float ga[TO], ua[TO];
    for (int i = 0; i < TO; ++i) { ga[i] = 0.0f; ua[i] = 0.0f; }
    for (uint k = lane * 16u; k < uint(K); k += 512u) {
        float xv[16];
        q4_load_x16(xrow + k, xv);
        for (int i = 0; i < TO; ++i) {
            const uint row = o0 + uint(i);
            if (row >= uint(O)) continue;
            const size_t wo = ebase_w + size_t(row) * wstride;
            const size_t so = ebase_s + size_t(row) * sstride;
            ga[i] += q4_dot16<S, MXFP4, GROUP>(GW + wo, GS + so, GB + so, k, xv);
            ua[i] += q4_dot16<S, MXFP4, GROUP>(UW + wo, US + so, UB + so, k, xv);
        }
    }
    for (int i = 0; i < TO; ++i) {
        const float gv = simd_sum(ga[i]);
        const float uv = simd_sum(ua[i]);
        if (lane == 0u && o0 + uint(i) < uint(O))
            Y[size_t(p) * uint(O) + o0 + uint(i)] = (gv / (1.0f + exp(-gv))) * uv;
    }
)METAL",
        q4_moe_detail::header());

    const mx::Dtype stype = mxfp4 ? mx::uint8 : gate.scales->dtype();
    auto gb = mxfp4 ? *gate.scales : *gate.biases;
    auto ub = mxfp4 ? *up.scales : *up.biases;
    return kernel({mx::contiguous(mx::astype(x, mx::float32)), mx::contiguous(mx::astype(ids, mx::uint32)),
                   gate.weight, *gate.scales, gb, up.weight, *up.scales, ub},
                  {{n, topk, O}}, {mx::float32}, {groups * 32 * kSG, n * topk, 1}, {32 * kSG, 1, 1},
                  {{"S", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", gate.group},
                   {"K", K}, {"O", O}, {"TOPK", topk}, {"SG", kSG}, {"TO", kTO}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused down_proj + weighted sum over topk + shared_out (optionally scaled by shared_w) residual add (MLX mxfp4 / affine 4-bit).
inline mlx::core::array qwen4_moe_down_combine(const mlx::core::array& act, const mlx::core::array& ids,
                                               const mlx::core::array& wts, const Qwen4ExpertBank& down,
                                               const mlx::core::array& shared_out,
                                               const std::optional<mlx::core::array>& shared_w = std::nullopt) {
    namespace mx = mlx::core;
    const int n = act.shape(0), topk = act.shape(1), K = act.shape(2), O = down.rows;
    if (down.gguf_type || down.bits != 4 || (down.mode != "mxfp4" && down.mode != "affine") ||
        K != 512 || topk > 16)
        throw std::invalid_argument("qwen4_moe_down_combine: unsupported shape/quant");
    const bool mxfp4 = down.mode == "mxfp4";
    constexpr int kSG = 8, kTO = 8;
    const int groups = (O + kTO - 1) / kTO;
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qwen4_moe_down_combine", {"ACT", "IDS", "WTS", "DW", "DS", "DB", "SH", "SW"}, {"Y"}, R"METAL(
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint o0 = threadgroup_position_in_grid.x * uint(TO);
    if (o0 >= uint(O)) return;

    const uint wstride = 512u / 8u, sstride = 512u / uint(GROUP);
    const uint k = lane * 16u;
    float acc[TO];
    for (int i = 0; i < TO; ++i) acc[i] = 0.0f;
    for (uint slot = sg; slot < uint(TOPK); slot += uint(SG)) {
        const uint e = IDS[size_t(t) * uint(TOPK) + slot];
        const float wt = WTS[size_t(t) * uint(TOPK) + slot];
        const size_t ebase_w = size_t(e) * uint(O) * wstride;
        const size_t ebase_s = size_t(e) * uint(O) * sstride;
        float xv[16];
        q4_load_x16(ACT + (size_t(t) * uint(TOPK) + slot) * 512u + k, xv);
        for (int i = 0; i < TO; ++i) {
            const uint row = o0 + uint(i);
            if (row >= uint(O)) continue;
            const size_t wo = ebase_w + size_t(row) * wstride;
            const size_t so = ebase_s + size_t(row) * sstride;
            acc[i] = fma(q4_dot16<S, MXFP4, GROUP>(DW + wo, DS + so, DB + so, k, xv), wt, acc[i]);
        }
    }
    threadgroup float part[SG * TO];
    for (int i = 0; i < TO; ++i) {
        const float sum = simd_sum(acc[i]);
        if (lane == 0u) part[sg * uint(TO) + uint(i)] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < uint(TO) && o0 + lane < uint(O)) {
        float total = 0.0f;
        for (uint s = 0u; s < uint(SG); ++s) total += part[s * uint(TO) + lane];
        const float sw = HAS_SW ? SW[t] : 1.0f;
        const size_t idx = size_t(t) * uint(O) + o0 + lane;
        Y[idx] = total + SH[idx] * sw;
    }
)METAL",
        q4_moe_detail::header());

    const mx::Dtype stype = mxfp4 ? mx::uint8 : down.scales->dtype();
    auto db = mxfp4 ? *down.scales : *down.biases;
    auto sw_arr = shared_w ? mx::contiguous(mx::astype(mx::reshape(*shared_w, {n}), mx::float32))
                           : shape_constant("q4_moe_sw1", {1}, [] { return mx::ones({1}, mx::float32); });
    return kernel({mx::contiguous(mx::astype(act, mx::float32)), mx::contiguous(mx::astype(ids, mx::uint32)),
                   mx::contiguous(mx::astype(wts, mx::float32)), down.weight, *down.scales, db,
                   mx::contiguous(mx::astype(shared_out, mx::float32)), sw_arr},
                  {{n, O}}, {mx::float32}, {groups * 32 * kSG, n, 1}, {32 * kSG, 1, 1},
                  {{"S", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", down.group},
                   {"O", O}, {"TOPK", topk}, {"SG", kSG}, {"TO", kTO}, {"HAS_SW", int(shared_w.has_value())}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// GGUF K-quant / IQ / Q8_0 fused gate + up + silu(gate) * up (16 elems/lane -> all 32 lanes active for K >= 512).
inline mlx::core::array qwen4_moe_gu_kq(const mlx::core::array& x, const mlx::core::array& ids,
                                        const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up) {
    namespace mx = mlx::core;
    const int n = x.shape(0), topk = ids.shape(1), O = gate.rows, K = x.shape(1);
    if (!gate.gguf_type || !up.gguf_type || K != gate.cols || K != up.cols || O != up.rows ||
        K % 512 != 0 || gate.be % 16 != 0 || up.be % 16 != 0)
        throw std::invalid_argument("qwen4_moe_gu_kq: invalid expert dimensions");
    constexpr int kSG = 8, kTO = 4;
    const int groups = (O + kSG * kTO - 1) / (kSG * kTO);
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qwen4_moe_gu_kq", {"X", "IDS", "GW", "UW", "GRID", "KV"}, {"Y"}, R"METAL(
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint p = threadgroup_position_in_grid.y;
    const uint t = p / uint(TOPK), e = IDS[p];
    const uint o0 = (threadgroup_position_in_grid.x * uint(SG) + sg) * uint(TO);
    if (o0 >= uint(O)) return;
    const device float* xrow = X + size_t(t) * uint(K);
    const uint gnb = uint(K) / uint(GBE), unb = uint(K) / uint(UBE);
    float ga[TO], ua[TO];
    for (int i = 0; i < TO; ++i) { ga[i] = 0.0f; ua[i] = 0.0f; }
    for (uint k = lane * 16u; k < uint(K); k += 512u) {
        float xv[16];
        q4_load_x16(xrow + k, xv);
        const uint gb = k / uint(GBE), ge = k % uint(GBE);
        const uint ub = k / uint(UBE), ue = k % uint(UBE);
        for (int i = 0; i < TO; ++i) {
            const uint row = o0 + uint(i);
            if (row >= uint(O)) continue;
            const device uchar* pb = GW + ((size_t(e) * uint(O) + row) * gnb + gb) * uint(GBB);
            const device uchar* pu = UW + ((size_t(e) * uint(O) + row) * unb + ub) * uint(UBB);
            for (uint j = 0u; j < 16u; ++j) {
                ga[i] = fma(q4_kq_val<GTYPE>(pb, ge + j, GRID, KV), xv[j], ga[i]);
                ua[i] = fma(q4_kq_val<UTYPE>(pu, ue + j, GRID, KV), xv[j], ua[i]);
            }
        }
    }
    for (int i = 0; i < TO; ++i) {
        const float gv = simd_sum(ga[i]);
        const float uv = simd_sum(ua[i]);
        if (lane == 0u && o0 + uint(i) < uint(O))
            Y[size_t(p) * uint(O) + o0 + uint(i)] = (gv / (1.0f + exp(-gv))) * uv;
    }
)METAL",
        q4_moe_detail::kq_header());

    return kernel({mx::contiguous(mx::astype(x, mx::float32)), mx::contiguous(mx::astype(ids, mx::uint32)),
                   gate.weight, up.weight, kquant_grid_array(), kquant_levels_array()},
                  {{n, topk, O}}, {mx::float32}, {groups * 32 * kSG, n * topk, 1}, {32 * kSG, 1, 1},
                  {{"O", O}, {"K", K}, {"TOPK", topk}, {"SG", kSG}, {"TO", kTO},
                   {"GTYPE", int(gate.gguf_type)}, {"GBE", gate.be}, {"GBB", gate.bb},
                   {"UTYPE", int(up.gguf_type)}, {"UBE", up.be}, {"UBB", up.bb}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// GGUF K-quant / IQ / Q8_0 fused down_proj + weighted sum + shared_out add.
inline mlx::core::array qwen4_moe_down_combine_kq(const mlx::core::array& act, const mlx::core::array& ids,
                                                  const mlx::core::array& wts, const Qwen4ExpertBank& down,
                                                  const mlx::core::array& shared_out) {
    namespace mx = mlx::core;
    const int n = act.shape(0), topk = act.shape(1), K = act.shape(2), O = down.rows;
    if (!down.gguf_type || K != down.cols || K < 16 || K > 512 || K % 16 != 0 || topk > 16 ||
        (down.be < 16 ? 16 % down.be != 0 : down.be % 16 != 0))
        throw std::invalid_argument("qwen4_moe_down_combine_kq: invalid expert dimensions");
    constexpr int kSG = 4, kTO = 4;
    const int groups = (O + kSG * kTO - 1) / (kSG * kTO);
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qwen4_moe_down_combine_kq", {"ACT", "IDS", "WTS", "DW", "SH", "GRID", "KV"}, {"Y"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint o0 = (threadgroup_position_in_grid.x * uint(SG) + sg) * uint(TO);
    threadgroup float act_sh[TOPK * 512];
    const device float* act_t = ACT + size_t(t) * uint(TOPK) * uint(K);
    for (uint i = tid; i < uint(TOPK) * uint(K); i += uint(SG) * 32u) act_sh[i] = act_t[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (o0 >= uint(O)) return;

    const uint nb = uint(K) / uint(DBE);
    const uint k = lane * 16u;
    const bool active = k < uint(K);
    const uint db = k / uint(DBE), de = k % uint(DBE);
    float acc[TO];
    for (int i = 0; i < TO; ++i) acc[i] = 0.0f;
    for (uint slot = 0u; slot < uint(TOPK); ++slot) {
        const uint e = IDS[size_t(t) * uint(TOPK) + slot];
        const float wt = WTS[size_t(t) * uint(TOPK) + slot];
        float xv[16];
        if (active) {
            const threadgroup float* ap = act_sh + slot * uint(K) + k;
            for (int j = 0; j < 16; ++j) xv[j] = ap[j];
        }
        for (int i = 0; i < TO; ++i) {
            const uint row = o0 + uint(i);
            if (!active || row >= uint(O)) continue;
            const device uchar* pb = DW + ((size_t(e) * uint(O) + row) * nb + db) * uint(DBB);
            float part = 0.0f;
            for (uint j = 0u; j < 16u; ++j) part = fma(q4_kq_val<DTYPE>(pb, de + j, GRID, KV), xv[j], part);
            acc[i] = fma(part, wt, acc[i]);
        }
    }
    for (int i = 0; i < TO; ++i) {
        const float sum = simd_sum(acc[i]);
        if (lane == 0u && o0 + uint(i) < uint(O)) {
            const size_t idx = size_t(t) * uint(O) + o0 + uint(i);
            Y[idx] = sum + SH[idx];
        }
    }
)METAL",
        q4_moe_detail::kq_header());

    return kernel({mx::contiguous(mx::astype(act, mx::float32)), mx::contiguous(mx::astype(ids, mx::uint32)),
                   mx::contiguous(mx::astype(wts, mx::float32)), down.weight,
                   mx::contiguous(mx::astype(shared_out, mx::float32)),
                   kquant_grid_array(), kquant_levels_array()},
                  {{n, O}}, {mx::float32}, {groups * 32 * kSG, n, 1}, {32 * kSG, 1, 1},
                  {{"O", O}, {"K", K}, {"TOPK", topk}, {"SG", kSG}, {"TO", kTO},
                   {"DTYPE", int(down.gguf_type)}, {"DBE", down.be}, {"DBB", down.bb}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Repack MLX 4-bit expert bank into M5 NAX lane order with zero memory overhead (uint8 scales kept for mxfp4).
inline bool qwen4_pack_nax_experts(Qwen4ExpertBank& bank, bool drop_source = true) {
    namespace mx = mlx::core;
    if (!m5_matrix_unit() || bank.nax_words) return bank.nax_words.has_value();
    if (bank.gguf_type || bank.bits != 4 || !bank.scales || bank.rows % 32 != 0 || bank.cols % 64 != 0) return false;
    const bool mxfp4 = bank.mode == "mxfp4" && bank.group == 32 && bank.scales->dtype() == mx::uint8;
    const bool affine = bank.mode == "affine" && (bank.group == 64 || bank.group == 128) && bank.biases &&
                        bank.scales->dtype() == mx::bfloat16 && bank.biases->dtype() == mx::bfloat16;
    if (!mxfp4 && !affine) return false;

    const int E = bank.weight.shape(0), O = bank.rows, K = bank.cols;
    const int blocks = O / 32, steps = K / 16, gpr = K / bank.group;
    static auto kernel = mx::fast::metal_kernel("tqllm_q4_pack_nax_exp", {"W"}, {"OUT"}, R"METAL(
    const uint t = thread_position_in_grid.x;
    if (t >= uint(STEPS) * 32u) return;
    const uint lane = t & 31u, ks = t >> 5;
    const uint blk = thread_position_in_grid.y, e = thread_position_in_grid.z;
    const uint fn4 = ((lane >> 2) & 2u) | (lane & 1u);
    const uint fm = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
    const uint wstride = uint(K) / 8u;
    const size_t ebase = size_t(e) * uint(O) * wstride;
    uint2 out_w = uint2(0u, 0u);
    for (uint w = 0u; w < 2u; ++w) {
        uint acc = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = blk * 32u + w * 16u + fn4 * 4u + (i & 3u);
            const uint c = ks * 16u + fm + (i >> 2) * 8u;
            const uint word = W[ebase + size_t(r) * wstride + (c >> 3)];
            acc |= ((word >> (4u * (c & 7u))) & 15u) << (4u * i);
        }
        if (w == 0u) out_w.x = acc; else out_w.y = acc;
    }
    ((device uint2*)OUT)[((size_t(e) * uint(BLOCKS) + blk) * uint(STEPS) + ks) * 32u + lane] = out_w;
)METAL");
    auto words = kernel({mx::contiguous(bank.weight)}, {{E, blocks, steps, 32, 2}}, {mx::uint32},
                        {steps * 32, blocks, E}, {std::min(256, steps * 32), 1, 1},
                        {{"O", O}, {"K", K}, {"BLOCKS", blocks}, {"STEPS", steps}},
                        std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    auto lay = [&](const mx::array& a) {
        auto v = a.dtype() == mx::uint8 ? a : mx::view(a, mx::uint16);
        return mx::contiguous(mx::transpose(mx::reshape(v, {E, blocks, 32, gpr}), {0, 1, 3, 2}));
    };
    bank.nax_words = std::move(words);
    bank.nax_scales = lay(*bank.scales);
    if (affine) {
        bank.nax_biases = lay(*bank.biases);
        mx::eval(*bank.nax_words, *bank.nax_scales, *bank.nax_biases);
    } else {
        mx::eval(*bank.nax_words, *bank.nax_scales);
    }
    if (drop_source) {
        bank.weight = mx::array(0.0f);
        bank.scales.reset();
        bank.biases.reset();
    }
    return true;
}

// Decode/verify MoE fused gate + up + silu using M5 NAX weights (100% coalesced 256B loads): returns [n, topk, O] float16.
inline mlx::core::array qwen4_moe_nax_gu(const mlx::core::array& x, const mlx::core::array& ids,
                                         const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up) {
    namespace mx = mlx::core;
    const int n = x.shape(0), topk = ids.shape(1), O = gate.rows, K = x.shape(1);
    if (!gate.nax_words || !up.nax_words || gate.mode != up.mode || gate.group != up.group ||
        gate.rows != up.rows || gate.cols != K || up.cols != K)
        throw std::invalid_argument("qwen4_moe_nax_gu: missing NAX bank or shape mismatch");
    const bool mxfp4 = gate.mode == "mxfp4";
    const int gpr = K / gate.group;
    const int split = (gpr % 2 == 0 && O / 32 < 256) ? 2 : 1;
    const int blocks = O / 32;
    const mx::Dtype stype = mxfp4 ? mx::uint8 : mx::uint16;
    auto x16 = x.dtype() == mx::float16 ? mx::contiguous(x) : mx::contiguous(mx::astype(x, mx::float16));
    auto gb = mxfp4 ? *gate.nax_scales : *gate.nax_biases;
    auto ub = mxfp4 ? *up.nax_scales : *up.nax_biases;
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_gu", {"X", "IDS", "WG", "SG", "BG", "WU", "SU", "BU"}, {"Y"}, R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint p = threadgroup_position_in_grid.y;
    const uint t = p / uint(TOPK), e = IDS[p];
    const uint blk = threadgroup_position_in_grid.x;
    const int split = int(sg);
    constexpr int KS = K / SPLIT, GPR = K / GS;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cg = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cu = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ag = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cg)>, float>();
    auto au = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cu)>, float>();
    for (short i = 0; i < 16; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (short i = 4; i < 8; ++i) ca[i] = 0.0h;

    const size_t wofs = ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / 16u) + uint(split) * (uint(KS) / 16u)) * 32u + lane;
    const size_t sofs = ((size_t(e) * uint(BLOCKS) + blk) * uint(GPR) + uint(split) * (uint(KS) / uint(GS))) * 32u;
    const device uint2* wg = (const device uint2*)WG + wofs;
    const device uint2* wu = (const device uint2*)WU + wofs;
    const device half* xs = X + size_t(t) * uint(K) + uint(fn) + uint(split) * uint(KS);
    for (int g = 0; g < KS / GS; ++g) {
        float4 sg0, sg1, su0, su1, bg0 = 0.0f, bg1 = 0.0f, bu0 = 0.0f, bu1 = 0.0f;
        if (MXFP4) {
            sg0 = q4n_e8m0x4(*(const device uchar4*)(SG + sofs + g * 32 + fn));
            sg1 = q4n_e8m0x4(*(const device uchar4*)(SG + sofs + g * 32 + 16 + fn));
            su0 = q4n_e8m0x4(*(const device uchar4*)(SU + sofs + g * 32 + fn));
            su1 = q4n_e8m0x4(*(const device uchar4*)(SU + sofs + g * 32 + 16 + fn));
        } else {
            sg0 = q4n_bf16x4(*(const device ushort4*)(SG + sofs + g * 32 + fn));
            sg1 = q4n_bf16x4(*(const device ushort4*)(SG + sofs + g * 32 + 16 + fn));
            su0 = q4n_bf16x4(*(const device ushort4*)(SU + sofs + g * 32 + fn));
            su1 = q4n_bf16x4(*(const device ushort4*)(SU + sofs + g * 32 + 16 + fn));
            bg0 = q4n_bf16x4(*(const device ushort4*)(BG + sofs + g * 32 + fn));
            bg1 = q4n_bf16x4(*(const device ushort4*)(BG + sofs + g * 32 + 16 + fn));
            bu0 = q4n_bf16x4(*(const device ushort4*)(BU + sofs + g * 32 + fn));
            bu1 = q4n_bf16x4(*(const device ushort4*)(BU + sofs + g * 32 + 16 + fn));
        }
        for (short ts = 0; ts < GS / 16; ++ts) {
            const int ks = g * (GS / 16) + ts;
            if (fm == 0) {
                half4 a0 = *(const device half4*)(xs + ks * 16);
                for (short i = 0; i < 4; ++i) ca[i] = a0[i];
            } else {
                for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
            }
            q4n_decode_cb<MXFP4>(wg[ks * 32], sg0, sg1, bg0, bg1, &cg[0]);
            q4n_decode_cb<MXFP4>(wu[ks * 32], su0, su1, bu0, bu1, &cu[0]);
            op.run(ca, cg, ag);
            op.run(ca, cu, au);
        }
    }
    threadgroup float part[SPLIT > 1 ? SPLIT * 64 : 1];
    if (SPLIT > 1) {
        if (fm == 0) {
            for (short j = 0; j < 4; ++j) {
                const uint c_lo = uint(fn) + uint(j), c_hi = c_lo + 16u;
                part[uint(split) * 64u + c_lo] = ag[j];
                part[uint(split) * 64u + 32u + c_lo] = au[j];
                part[uint(split) * 64u + c_hi] = ag[8 + j];
                part[uint(split) * 64u + 32u + c_hi] = au[8 + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (split == 0) {
            float gv = part[lane], uv = part[32u + lane];
            for (int sp = 1; sp < SPLIT; ++sp) { gv += part[sp * 64u + lane]; uv += part[sp * 64u + 32u + lane]; }
            const float sil = gv / (1.0f + metal::exp(-gv));
            Y[size_t(p) * uint(N) + blk * 32u + lane] = half(sil * uv);
        }
    } else if (fm == 0) {
        for (short j = 0; j < 4; ++j) {
            const float gv0 = ag[j], uv0 = au[j], gv1 = ag[8 + j], uv1 = au[8 + j];
            const uint col0 = blk * 32u + uint(fn) + uint(j);
            Y[size_t(p) * uint(N) + col0] = half((gv0 / (1.0f + metal::exp(-gv0))) * uv0);
            Y[size_t(p) * uint(N) + col0 + 16u] = half((gv1 / (1.0f + metal::exp(-gv1))) * uv1);
        }
    }
)METAL",
        q4_moe_detail::nax_header());
    return kernel({std::move(x16), mx::contiguous(mx::astype(ids, mx::uint32)),
                   *gate.nax_words, *gate.nax_scales, gb,
                   *up.nax_words, *up.nax_scales, ub},
                  {{n, topk, O}}, {mx::float16},
                  {blocks * 32 * split, n * topk, 1}, {32 * split, 1, 1},
                  {{"K", K}, {"N", O}, {"BLOCKS", blocks}, {"GS", gate.group},
                   {"SPLIT", split}, {"TOPK", topk}, {"MXFP4", int(mxfp4)}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Decode/verify MoE down_proj + weighted top-k sum + shared combine using M5 NAX weights (8 experts parallel per TG).
inline mlx::core::array qwen4_moe_nax_down_combine(const mlx::core::array& act, const mlx::core::array& ids,
                                                   const mlx::core::array& wts, const Qwen4ExpertBank& down,
                                                   const mlx::core::array& shared_out,
                                                   const std::optional<mlx::core::array>& shared_w = std::nullopt) {
    namespace mx = mlx::core;
    const int n = act.shape(0), topk = act.shape(1), K = act.shape(2), O = down.rows;
    if (!down.nax_words || down.cols != K || O % 32 != 0 || K % 64 != 0)
        throw std::invalid_argument("qwen4_moe_nax_down_combine: missing NAX bank or shape mismatch");
    const bool mxfp4 = down.mode == "mxfp4";
    const int blocks = O / 32;
    auto act16 = act.dtype() == mx::float16 ? mx::contiguous(act) : mx::contiguous(mx::astype(act, mx::float16));
    auto db = mxfp4 ? *down.nax_scales : *down.nax_biases;
    auto sw_arr = shared_w ? mx::contiguous(mx::astype(mx::reshape(*shared_w, {n}), mx::float32))
                           : shape_constant("q4_moe_sw1", {1}, [] { return mx::ones({1}, mx::float32); });
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_down_combine", {"ACT", "IDS", "WTS", "DW", "DS", "DB", "SH", "SW"}, {"Y"}, R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint t = threadgroup_position_in_grid.y, blk = threadgroup_position_in_grid.x;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 4; i < 8; ++i) ca[i] = 0.0h;

    float out_acc[8];
    for (int i = 0; i < 8; ++i) out_acc[i] = 0.0f;
    for (uint slot = sg; slot < uint(TOPK); slot += 8u) {
        const uint e = IDS[size_t(t) * uint(TOPK) + slot];
        const float wt = WTS[size_t(t) * uint(TOPK) + slot];
        for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
        const size_t wofs = (size_t(e) * uint(BLOCKS) + blk) * (uint(K) / 16u) * 32u + lane;
        const size_t sofs = (size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS)) * 32u;
        const device uint2* dw = (const device uint2*)DW + wofs;
        const device half* xs = ACT + (size_t(t) * uint(TOPK) + slot) * uint(K) + uint(fn);
        for (int g = 0; g < K / GS; ++g) {
            float4 s0, s1, b0 = 0.0f, b1 = 0.0f;
            if (MXFP4) {
                s0 = q4n_e8m0x4(*(const device uchar4*)(DS + sofs + g * 32 + fn));
                s1 = q4n_e8m0x4(*(const device uchar4*)(DS + sofs + g * 32 + 16 + fn));
            } else {
                s0 = q4n_bf16x4(*(const device ushort4*)(DS + sofs + g * 32 + fn));
                s1 = q4n_bf16x4(*(const device ushort4*)(DS + sofs + g * 32 + 16 + fn));
                b0 = q4n_bf16x4(*(const device ushort4*)(DB + sofs + g * 32 + fn));
                b1 = q4n_bf16x4(*(const device ushort4*)(DB + sofs + g * 32 + 16 + fn));
            }
            for (short ts = 0; ts < GS / 16; ++ts) {
                const int ks = g * (GS / 16) + ts;
                if (fm == 0) {
                    half4 a0 = *(const device half4*)(xs + ks * 16);
                    for (short i = 0; i < 4; ++i) ca[i] = a0[i];
                } else {
                    for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
                }
                q4n_decode_cb<MXFP4>(dw[ks * 32], s0, s1, b0, b1, &cb[0]);
                op.run(ca, cb, cc);
            }
        }
        if (fm == 0) {
            if (TOPK <= 8) {
                for (short j = 0; j < 4; ++j) {
                    out_acc[j] = cc[j];
                    out_acc[4 + j] = cc[8 + j];
                }
            } else {
                for (short j = 0; j < 4; ++j) {
                    out_acc[j] = fma(cc[j], wt, out_acc[j]);
                    out_acc[4 + j] = fma(cc[8 + j], wt, out_acc[4 + j]);
                }
            }
        }
    }
    threadgroup float part[8 * 32];
    if (fm == 0) {
        for (short j = 0; j < 4; ++j) {
            part[sg * 32u + uint(fn) + uint(j)] = out_acc[j];
            part[sg * 32u + 16u + uint(fn) + uint(j)] = out_acc[4 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float total = 0.0f;
        if (TOPK <= 8) {
            for (uint s = 0u; s < uint(TOPK); ++s) {
                total = fma(part[s * 32u + lane], WTS[size_t(t) * uint(TOPK) + s], total);
            }
        } else {
            for (uint s = 0u; s < 8u; ++s) total += part[s * 32u + lane];
        }
        const float sw = HAS_SW ? SW[t] : 1.0f;
        const size_t idx = size_t(t) * uint(O) + blk * 32u + lane;
        Y[idx] = fma(SH[idx], sw, total);
    }
)METAL",
        q4_moe_detail::nax_header());
    return kernel({std::move(act16), mx::contiguous(mx::astype(ids, mx::uint32)),
                   mx::contiguous(mx::astype(wts, mx::float32)),
                   *down.nax_words, *down.nax_scales, db,
                   mx::contiguous(mx::astype(shared_out, mx::float32)), sw_arr},
                  {{n, O}}, {mx::float32},
                  {blocks * 256, n, 1}, {256, 1, 1},
                  {{"K", K}, {"O", O}, {"BLOCKS", blocks}, {"GS", down.group},
                   {"TOPK", topk}, {"MXFP4", int(mxfp4)}, {"HAS_SW", int(shared_w.has_value())}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Prefill grouped MoE using M5 NAX weights (zero [n*topk, K] gather copy, zero [n, topk, O] scatter copy).
inline mlx::core::array qwen4_moe_nax_prefill(const mlx::core::array& x, const mlx::core::array& ids,
                                              const mlx::core::array& wts,
                                              const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up,
                                              const Qwen4ExpertBank& down, const mlx::core::array& shared_out,
                                              const std::optional<mlx::core::array>& shared_w = std::nullopt) {
    namespace mx = mlx::core;
    const int n = x.shape(0), topk = ids.shape(1), K = x.shape(1), O_mid = gate.rows, O_out = down.rows;
    const int E = gate.nax_words->shape(0), P = n * topk;
    if (E > 256 || O_mid % 64 != 0 || O_out % 128 != 0 || K % 64 != 0 || O_mid % 64 != 0)
        throw std::invalid_argument("qwen4_moe_nax_prefill: unsupported MoE dimensions");
    ExpertGroups grp(ids);
    const int max_tiles = std::min(P, (P + 31) / 32 + E);
    static auto tiles_kernel = mx::fast::metal_kernel("tqllm_q4_moe_nax_tiles", {"TQ_ROWS", "SIDS"}, {"TILES", "NTILES"}, R"METAL(
    const int P = TQ_ROWS[0];
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup uint start_pos[256];
    threadgroup uint end_pos[256];
    if (tid < uint(E)) { start_pos[tid] = 0u; end_pos[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < uint(P); i += 256u) {
        const uint e = SIDS[i];
        if (i == 0u || SIDS[i - 1u] != e) start_pos[e] = i;
        if (i + 1u == uint(P) || SIDS[i + 1u] != e) end_pos[e] = i + 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_cnt = (tid < uint(E) && end_pos[tid] > start_pos[tid]) ? (end_pos[tid] - start_pos[tid]) : 0u;
    const uint my_nt = (my_cnt + 31u) >> 5;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint off = simd_prefix_exclusive_sum(my_nt);
    threadgroup uint sg_tot[8];
    if (lane == 31u) sg_tot[sg] = off + my_nt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint carry = 0u;
    for (uint s = 0u; s < sg; ++s) carry += sg_tot[s];
    off += carry;
    for (uint k = 0u; k < my_nt; ++k) {
        const uint idx = off + k;
        TILES[idx * 3u + 0u] = tid;
        TILES[idx * 3u + 1u] = start_pos[tid] + (k << 5);
        TILES[idx * 3u + 2u] = min(32u, my_cnt - (k << 5));
    }
    if (tid == 255u) NTILES[0] = off + my_nt;
)METAL");
    auto tr = tiles_kernel({kernel_rows(P), mx::contiguous(mx::astype(grp.ids, mx::uint32))},
                           {{max_tiles, 3}, {1}}, {mx::uint32, mx::uint32},
                           {256, 1, 1}, {256, 1, 1}, {{"E", E}, },
                           std::nullopt, false, mx::Device(mx::Device::gpu));
    auto tiles = tr[0], ntiles = tr[1];

    const bool mxfp4 = gate.mode == "mxfp4";
    const mx::Dtype stype = mxfp4 ? mx::uint8 : mx::uint16;
    auto x16 = x.dtype() == mx::float16 ? mx::contiguous(x) : mx::contiguous(mx::astype(x, mx::float16));
    auto gb = mxfp4 ? *gate.nax_scales : *gate.nax_biases;
    auto ub = mxfp4 ? *up.nax_scales : *up.nax_biases;
    auto db = mxfp4 ? *down.nax_scales : *down.nax_biases;

    static auto gu_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_prefill_gu32", {"X", "ORDER", "TILES", "NTILES", "WG", "SG", "BG", "WU", "SU", "BU"}, {"ACT"}, R"METAL(
    const uint ti = threadgroup_position_in_grid.x;
    if (ti >= NTILES[0]) return;
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint e = TILES[ti * 3u + 0u], s0 = TILES[ti * 3u + 1u], tm = TILES[ti * 3u + 2u];
    const uint blk0 = threadgroup_position_in_grid.y * 2u;
    const uint blk = blk0 + (sg & 1u), is_up = sg >> 1;

    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca0 = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ca1 = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca1)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) { cc0[i] = 0.0f; cc1[i] = 0.0f; }

    threadgroup half Xs[32 * 64];
    const device uint2* Wp = (const device uint2*)(is_up ? WU : WG) + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / 16u)) * 32u + lane;
    const device ST* Sp = (is_up ? SU : SG) + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS))) * 32u;
    const device ST* Bp = (is_up ? BU : BG) + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS))) * 32u;

    for (uint st = 0u; st < uint(K) / 64u; ++st) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 512u; idx += 128u) {
            const uint r = idx >> 4, c4 = idx & 15u;
            half4 xv = half4(0.0h);
            if (r < tm) {
                const uint tok = ORDER[s0 + r] / uint(TOPK);
                xv = *(const device half4*)(X + size_t(tok) * uint(K) + st * 64u + c4 * 4u);
            }
            *(threadgroup half4*)(Xs + r * 64u + c4 * 4u) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short k16 = 0; k16 < 4; ++k16) {
            const uint ks = st * 4u + uint(k16);
            const uint g = (ks * 16u) / uint(GS);
            float4 sc0, sc1, bi0 = 0.0f, bi1 = 0.0f;
            if (MXFP4) {
                sc0 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32u + fn));
                sc1 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32u + 16u + fn));
            } else {
                sc0 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32u + fn));
                sc1 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32u + 16u + fn));
                bi0 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32u + fn));
                bi1 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32u + 16u + fn));
            }
            q4n_decode_cb<MXFP4>(Wp[ks * 32u], sc0, sc1, bi0, bi1, &cb[0]);
            const half4 a0 = *(const threadgroup half4*)(Xs + uint(fm) * 64u + uint(k16) * 16u + uint(fn));
            const half4 a1 = *(const threadgroup half4*)(Xs + uint(fm + 8) * 64u + uint(k16) * 16u + uint(fn));
            for (short i = 0; i < 4; ++i) { ca0[i] = a0[i]; ca0[4 + i] = a1[i]; }
            op.run(ca0, cb, cc0);
            if (tm > 16u) {
                const half4 b0 = *(const threadgroup half4*)(Xs + uint(16 + fm) * 64u + uint(k16) * 16u + uint(fn));
                const half4 b1 = *(const threadgroup half4*)(Xs + uint(24 + fm) * 64u + uint(k16) * 16u + uint(fn));
                for (short i = 0; i < 4; ++i) { ca1[i] = b0[i]; ca1[4 + i] = b1[i]; }
                op.run(ca1, cb, cc1);
            }
        }
    }
    threadgroup float gate_sh[2][32][32];
    if (is_up == 0u) {
        for (short i = 0; i < 16; ++i) {
            const short r = fm + ((i & 7) >> 2) * 8;
            const uint c = (uint(i) >> 3) * 16u + uint(fn) + (uint(i) & 3u);
            gate_sh[sg][r][c] = cc0[i];
            if (tm > 16u) gate_sh[sg][16 + r][c] = cc1[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_up == 1u) {
        const uint b = sg & 1u;
        for (short i = 0; i < 16; ++i) {
            const short r = fm + ((i & 7) >> 2) * 8;
            const uint c = (uint(i) >> 3) * 16u + uint(fn) + (uint(i) & 3u);
            if (uint(r) < tm) {
                const float gv = gate_sh[b][r][c];
                const float sil = gv / (1.0f + metal::exp(-gv));
                ACT[size_t(s0 + uint(r)) * uint(N) + (blk0 + b) * 32u + c] = half(sil * cc0[i]);
            }
            if (uint(16 + r) < tm) {
                const float gv = gate_sh[b][16 + r][c];
                const float sil = gv / (1.0f + metal::exp(-gv));
                ACT[size_t(s0 + uint(16 + r)) * uint(N) + (blk0 + b) * 32u + c] = half(sil * cc1[i]);
            }
        }
    }
)METAL",
        q4_moe_detail::nax_header());
    auto act = gu_kernel({std::move(x16), grp.order, tiles, ntiles,
                          *gate.nax_words, *gate.nax_scales, gb,
                          *up.nax_words, *up.nax_scales, ub},
                         {{P, O_mid}}, {mx::float16},
                         {max_tiles * 128, O_mid / 64, 1}, {128, 1, 1},
                         {{"K", K}, {"N", O_mid}, {"BLOCKS", O_mid / 32}, {"GS", gate.group},
                          {"TOPK", topk}, {"ST", stype}, {"MXFP4", int(mxfp4)}},
                         std::nullopt, false, mx::Device(mx::Device::gpu))[0];

    static auto dn_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_prefill_dn32", {"ACT", "TILES", "NTILES", "DW", "DS", "DB"}, {"DN"}, R"METAL(
    const uint ti = threadgroup_position_in_grid.x;
    if (ti >= NTILES[0]) return;
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint e = TILES[ti * 3u + 0u], s0 = TILES[ti * 3u + 1u], tm = TILES[ti * 3u + 2u];
    const uint blk = threadgroup_position_in_grid.y * 4u + sg;

    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca0 = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ca1 = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca1)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) { cc0[i] = 0.0f; cc1[i] = 0.0f; }

    threadgroup half Xs[32 * 64];
    const device uint2* Wp = (const device uint2*)DW + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / 16u)) * 32u + lane;
    const device ST* Sp = DS + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS))) * 32u;
    const device ST* Bp = DB + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS))) * 32u;

    for (uint st = 0u; st < uint(K) / 64u; ++st) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 512u; idx += 128u) {
            const uint r = idx >> 4, c4 = idx & 15u;
            half4 xv = half4(0.0h);
            if (r < tm) xv = *(const device half4*)(ACT + size_t(s0 + r) * uint(K) + st * 64u + c4 * 4u);
            *(threadgroup half4*)(Xs + r * 64u + c4 * 4u) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short k16 = 0; k16 < 4; ++k16) {
            const uint ks = st * 4u + uint(k16);
            const uint g = (ks * 16u) / uint(GS);
            float4 sc0, sc1, bi0 = 0.0f, bi1 = 0.0f;
            if (MXFP4) {
                sc0 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32u + fn));
                sc1 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32u + 16u + fn));
            } else {
                sc0 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32u + fn));
                sc1 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32u + 16u + fn));
                bi0 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32u + fn));
                bi1 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32u + 16u + fn));
            }
            q4n_decode_cb<MXFP4>(Wp[ks * 32u], sc0, sc1, bi0, bi1, &cb[0]);
            const half4 a0 = *(const threadgroup half4*)(Xs + uint(fm) * 64u + uint(k16) * 16u + uint(fn));
            const half4 a1 = *(const threadgroup half4*)(Xs + uint(fm + 8) * 64u + uint(k16) * 16u + uint(fn));
            for (short i = 0; i < 4; ++i) { ca0[i] = a0[i]; ca0[4 + i] = a1[i]; }
            op.run(ca0, cb, cc0);
            if (tm > 16u) {
                const half4 b0 = *(const threadgroup half4*)(Xs + uint(16 + fm) * 64u + uint(k16) * 16u + uint(fn));
                const half4 b1 = *(const threadgroup half4*)(Xs + uint(24 + fm) * 64u + uint(k16) * 16u + uint(fn));
                for (short i = 0; i < 4; ++i) { ca1[i] = b0[i]; ca1[4 + i] = b1[i]; }
                op.run(ca1, cb, cc1);
            }
        }
    }
    for (short i = 0; i < 16; ++i) {
        const short r = fm + ((i & 7) >> 2) * 8;
        const uint c = blk * 32u + (uint(i) >> 3) * 16u + uint(fn) + (uint(i) & 3u);
        if (uint(r) < tm) DN[size_t(s0 + uint(r)) * uint(N) + c] = half(cc0[i]);
        if (uint(16 + r) < tm) DN[size_t(s0 + uint(16 + r)) * uint(N) + c] = half(cc1[i]);
    }
)METAL",
        q4_moe_detail::nax_header());
    auto dn = dn_kernel({act, tiles, ntiles, *down.nax_words, *down.nax_scales, db},
                        {{P, O_out}}, {mx::float16},
                        {max_tiles * 128, O_out / 128, 1}, {128, 1, 1},
                        {{"K", O_mid}, {"N", O_out}, {"BLOCKS", O_out / 32}, {"GS", down.group},
                         {"ST", stype}, {"MXFP4", int(mxfp4)}},
                        std::nullopt, false, mx::Device(mx::Device::gpu))[0];

    auto sw_arr = shared_w ? mx::contiguous(mx::astype(mx::reshape(*shared_w, {n}), mx::float32))
                           : shape_constant("q4_moe_sw1", {1}, [] { return mx::ones({1}, mx::float32); });
    static auto combine_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_scatter_combine", {"TQ_ROWS", "DN", "RESTORE", "WTS", "SH", "SW"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
    const uint i = thread_position_in_grid.x;
    const uint o4 = uint(O4);
    if (i >= uint(N) * o4) return;
    const uint t = i / o4, j4 = i % o4;
    float4 acc = float4(0.0f);
    for (uint slot = 0u; slot < uint(TOPK); ++slot) {
        const uint p = RESTORE[size_t(t) * uint(TOPK) + slot];
        const float wt = WTS[size_t(t) * uint(TOPK) + slot];
        const float4 dv = float4(((const device half4*)DN)[size_t(p) * o4 + j4]);
        acc = fma(dv, float4(wt), acc);
    }
    const float sw = HAS_SW ? SW[t] : 1.0f;
    const float4 shv = ((const device float4*)SH)[i];
    ((device float4*)Y)[i] = fma(shv, float4(sw), acc);
)METAL");
    const int total4 = n * (O_out / 4);
    return combine_kernel({kernel_rows(n), dn, grp.restore, mx::contiguous(mx::astype(wts, mx::float32)),
                           mx::contiguous(mx::astype(shared_out, mx::float32)), sw_arr},
                          {{n, O_out}}, {mx::float32},
                          {total4, 1, 1}, {std::min(256, total4), 1, 1},
                          {{"O4", O_out / 4}, {"TOPK", topk}, {"HAS_SW", int(shared_w.has_value())}},
                          std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Zero-argsort deduplicated NAX MoE for 2 <= n <= 16 verify/decode tokens (reads each unique expert weight once).
inline mlx::core::array qwen4_moe_nax_grouped(const mlx::core::array& x, const mlx::core::array& ids,
                                              const mlx::core::array& wts,
                                              const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up,
                                              const Qwen4ExpertBank& down, const mlx::core::array& shared_out,
                                              const std::optional<mlx::core::array>& shared_w = std::nullopt) {
    namespace mx = mlx::core;
    const int n = x.shape(0), topk = ids.shape(1), K = x.shape(1), O_mid = gate.rows, O_out = down.rows;
    const int E = gate.nax_words->shape(0), P = n * topk;
    if (n < 2 || n > 16 || topk > 16 || E > 256 || !gate.nax_words || !up.nax_words || !down.nax_words ||
        O_mid % 64 != 0 || O_out % 128 != 0 || K % 128 != 0 || (K / 2) % gate.group != 0)
        throw std::invalid_argument("qwen4_moe_nax_grouped: unsupported shape or missing NAX bank");

    auto ids_u32 = ids.dtype() == mx::uint32 ? mx::contiguous(ids) : mx::contiguous(mx::astype(ids, mx::uint32));
    static auto group_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_group16", {"TQ_ROWS", "IDS"}, {"UE", "UC", "UP", "NU"}, R"METAL(
    const int P = TQ_ROWS[0];
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup short exp_to_u[256];
    exp_to_u[tid] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    uint nu = 0u;
    for (uint p = 0u; p < uint(P); ++p) {
        const uint e = IDS[p];
        short u = exp_to_u[e];
        if (u < 0 || UC[uint(u)] >= 16u) {
            u = short(nu++);
            exp_to_u[e] = u;
            UE[uint(u)] = e;
            UC[uint(u)] = 0u;
        }
        const uint c = UC[uint(u)];
        UP[uint(u) * 16u + c] = p;
        UC[uint(u)] = c + 1u;
    }
    NU[0] = nu;
)METAL");
    auto gr = group_kernel({kernel_rows(P), ids_u32}, {{P}, {P}, {P, 16}, {1}},
                           {mx::uint32, mx::uint32, mx::uint32, mx::uint32},
                           {256, 1, 1}, {256, 1, 1}, {},
                           std::nullopt, false, mx::Device(mx::Device::gpu));
    auto ue = gr[0], uc = gr[1], up_idx = gr[2], nu = gr[3];

    const bool mxfp4 = gate.mode == "mxfp4";
    const mx::Dtype stype = mxfp4 ? mx::uint8 : mx::uint16;
    auto x16 = x.dtype() == mx::float16 ? mx::contiguous(x) : mx::contiguous(mx::astype(x, mx::float16));
    auto gb = mxfp4 ? *gate.nax_scales : *gate.nax_biases;
    auto ub = mxfp4 ? *up.nax_scales : *up.nax_biases;
    auto db = mxfp4 ? *down.nax_scales : *down.nax_biases;

    static auto gu_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_grouped_gu", {"X", "UE", "UC", "UP", "NU", "WG", "SG", "BG", "WU", "SU", "BU"}, {"ACT"}, R"METAL(
    threadgroup half Xs[2][16 * 64];
    threadgroup float res_sh[2][2][16][32];
    const uint u = threadgroup_position_in_grid.x;
    if (u >= NU[0]) return;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint e = UE[u], cnt = UC[u];
    const uint blk = threadgroup_position_in_grid.y;
    const uint sp = sg & 1u, is_up = sg >> 1;

    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;

    const uint ks_half = uint(K) / 32u;
    const uint g_half = uint(K) / (2u * uint(GS));
    const device uint2* Wp = (const device uint2*)(is_up ? WU : WG) + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / 16u) + sp * ks_half) * 32u + lane;
    const device ST* Sp = (is_up ? SU : SG) + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS)) + sp * g_half) * 32u;
    const device ST* Bp = (is_up ? BU : BG) + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS)) + sp * g_half) * 32u;

    if (cnt == 1u) {
        for (short i = 4; i < 8; ++i) ca[i] = 0.0h;
        const uint p0 = UP[u * 16u], tok0 = p0 / uint(TOPK);
        const device half* xs = X + size_t(tok0) * uint(K) + sp * (uint(K) / 2u) + uint(fn);
        for (int g = 0; g < int(g_half); ++g) {
            float4 sc0, sc1, bi0 = 0.0f, bi1 = 0.0f;
            if (MXFP4) {
                sc0 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32 + fn));
                sc1 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32 + 16 + fn));
            } else {
                sc0 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32 + fn));
                sc1 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32 + 16 + fn));
                bi0 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32 + fn));
                bi1 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32 + 16 + fn));
            }
            for (short ts = 0; ts < GS / 16; ++ts) {
                const int ks = g * (GS / 16) + ts;
                if (fm == 0) {
                    const half4 a0 = *(const device half4*)(xs + ks * 16);
                    for (short i = 0; i < 4; ++i) ca[i] = a0[i];
                } else {
                    for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
                }
                q4n_decode_cb<MXFP4>(Wp[ks * 32], sc0, sc1, bi0, bi1, &cb[0]);
                op.run(ca, cb, cc);
            }
        }
        if (fm == 0) {
            for (short j = 0; j < 4; ++j) {
                res_sh[is_up][sp][0][uint(fn) + uint(j)] = cc[j];
                res_sh[is_up][sp][0][16u + uint(fn) + uint(j)] = cc[8 + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && fm == 0) {
            for (short j = 0; j < 4; ++j) {
                const uint c0 = uint(fn) + uint(j), c1 = c0 + 16u;
                const float g0 = res_sh[0][0][0][c0] + res_sh[0][1][0][c0];
                const float g1 = res_sh[0][0][0][c1] + res_sh[0][1][0][c1];
                const float u0 = res_sh[1][0][0][c0] + res_sh[1][1][0][c0];
                const float u1 = res_sh[1][0][0][c1] + res_sh[1][1][0][c1];
                ACT[size_t(p0) * uint(N) + blk * 32u + c0] = half((g0 / (1.0f + metal::exp(-g0))) * u0);
                ACT[size_t(p0) * uint(N) + blk * 32u + c1] = half((g1 / (1.0f + metal::exp(-g1))) * u1);
            }
        }
        return;
    }

    const uint nload = cnt * 16u;
    const uint st_cnt = uint(K) / 128u;
    for (uint st_l = 0u; st_l < st_cnt; ++st_l) {
        const uint st = sp * st_cnt + st_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = is_up * 32u + lane; idx < nload; idx += 64u) {
            const uint r = idx >> 4, c4 = idx & 15u;
            const uint tok = UP[u * 16u + r] / uint(TOPK);
            *(threadgroup half4*)(Xs[sp] + r * 64u + c4 * 4u) = *(const device half4*)(X + size_t(tok) * uint(K) + st * 64u + c4 * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short k16 = 0; k16 < 4; ++k16) {
            const uint ks = st_l * 4u + uint(k16);
            const uint g = (ks * 16u) / uint(GS);
            float4 sc0, sc1, bi0 = 0.0f, bi1 = 0.0f;
            if (MXFP4) {
                sc0 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32u + fn));
                sc1 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32u + 16u + fn));
            } else {
                sc0 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32u + fn));
                sc1 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32u + 16u + fn));
                bi0 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32u + fn));
                bi1 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32u + 16u + fn));
            }
            const half4 a0 = *(const threadgroup half4*)(Xs[sp] + uint(fm) * 64u + uint(k16) * 16u + uint(fn));
            const half4 a1 = *(const threadgroup half4*)(Xs[sp] + uint(fm + 8) * 64u + uint(k16) * 16u + uint(fn));
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            q4n_decode_cb<MXFP4>(Wp[ks * 32u], sc0, sc1, bi0, bi1, &cb[0]);
            op.run(ca, cb, cc);
        }
    }
    for (short i = 0; i < 16; ++i) {
        const short r = fm + ((i & 7) >> 2) * 8;
        if (uint(r) < cnt) {
            const uint c = (uint(i) >> 3) * 16u + uint(fn) + (uint(i) & 3u);
            res_sh[is_up][sp][r][c] = cc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (short i = 0; i < 16; ++i) {
            const short r = fm + ((i & 7) >> 2) * 8;
            if (uint(r) >= cnt) continue;
            const uint c = (uint(i) >> 3) * 16u + uint(fn) + (uint(i) & 3u);
            const float gv = res_sh[0][0][r][c] + res_sh[0][1][r][c];
            const float uv = res_sh[1][0][r][c] + res_sh[1][1][r][c];
            const float sil = gv / (1.0f + metal::exp(-gv));
            const uint p = UP[u * 16u + uint(r)];
            ACT[size_t(p) * uint(N) + blk * 32u + c] = half(sil * uv);
        }
    }
)METAL",
        q4_moe_detail::nax_header());
    auto act = gu_kernel({x16, ue, uc, up_idx, nu,
                          *gate.nax_words, *gate.nax_scales, gb,
                          *up.nax_words, *up.nax_scales, ub},
                         {{P, O_mid}}, {mx::float16},
                         {P * 128, O_mid / 32, 1}, {128, 1, 1},
                         {{"K", K}, {"N", O_mid}, {"BLOCKS", O_mid / 32}, {"GS", gate.group},
                          {"TOPK", topk}, {"ST", stype}, {"MXFP4", int(mxfp4)}},
                         std::nullopt, false, mx::Device(mx::Device::gpu))[0];

    static auto dn_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_grouped_dn", {"ACT", "UE", "UC", "UP", "NU", "DW", "DS", "DB"}, {"DN"}, R"METAL(
    threadgroup half Xs[16 * 64];
    const uint u = threadgroup_position_in_grid.x;
    if (u >= NU[0]) return;
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint e = UE[u], cnt = UC[u];
    const uint blk = threadgroup_position_in_grid.y * 4u + sg;

    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;

    const device uint2* Wp = (const device uint2*)DW + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / 16u)) * 32u + lane;
    const device ST* Sp = DS + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS))) * 32u;
    const device ST* Bp = DB + ((size_t(e) * uint(BLOCKS) + blk) * (uint(K) / uint(GS))) * 32u;

    if (cnt == 1u) {
        for (short i = 4; i < 8; ++i) ca[i] = 0.0h;
        const uint p0 = UP[u * 16u];
        const device half* xs = ACT + size_t(p0) * uint(K) + uint(fn);
        for (int g = 0; g < K / GS; ++g) {
            float4 sc0, sc1, bi0 = 0.0f, bi1 = 0.0f;
            if (MXFP4) {
                sc0 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32 + fn));
                sc1 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32 + 16 + fn));
            } else {
                sc0 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32 + fn));
                sc1 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32 + 16 + fn));
                bi0 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32 + fn));
                bi1 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32 + 16 + fn));
            }
            for (short ts = 0; ts < GS / 16; ++ts) {
                const int ks = g * (GS / 16) + ts;
                if (fm == 0) {
                    const half4 a0 = *(const device half4*)(xs + ks * 16);
                    for (short i = 0; i < 4; ++i) ca[i] = a0[i];
                } else {
                    for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
                }
                q4n_decode_cb<MXFP4>(Wp[ks * 32], sc0, sc1, bi0, bi1, &cb[0]);
                op.run(ca, cb, cc);
            }
        }
        if (fm == 0) {
            const uint c0 = blk * 32u + uint(fn);
            *(device float4*)(DN + size_t(p0) * uint(N) + c0) = float4(cc[0], cc[1], cc[2], cc[3]);
            *(device float4*)(DN + size_t(p0) * uint(N) + c0 + 16u) = float4(cc[8], cc[9], cc[10], cc[11]);
        }
        return;
    }

    const uint nload = cnt * 16u;
    for (uint st = 0u; st < uint(K) / 64u; ++st) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < nload; idx += 128u) {
            const uint r = idx >> 4, c4 = idx & 15u;
            const uint p = UP[u * 16u + r];
            *(threadgroup half4*)(Xs + r * 64u + c4 * 4u) = *(const device half4*)(ACT + size_t(p) * uint(K) + st * 64u + c4 * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short k16 = 0; k16 < 4; ++k16) {
            const uint ks = st * 4u + uint(k16);
            const uint g = (ks * 16u) / uint(GS);
            float4 sc0, sc1, bi0 = 0.0f, bi1 = 0.0f;
            if (MXFP4) {
                sc0 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32u + fn));
                sc1 = q4n_e8m0x4(*(const device uchar4*)(Sp + g * 32u + 16u + fn));
            } else {
                sc0 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32u + fn));
                sc1 = q4n_bf16x4(*(const device ushort4*)(Sp + g * 32u + 16u + fn));
                bi0 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32u + fn));
                bi1 = q4n_bf16x4(*(const device ushort4*)(Bp + g * 32u + 16u + fn));
            }
            const half4 a0 = *(const threadgroup half4*)(Xs + uint(fm) * 64u + uint(k16) * 16u + uint(fn));
            const half4 a1 = *(const threadgroup half4*)(Xs + uint(fm + 8) * 64u + uint(k16) * 16u + uint(fn));
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            q4n_decode_cb<MXFP4>(Wp[ks * 32u], sc0, sc1, bi0, bi1, &cb[0]);
            op.run(ca, cb, cc);
        }
    }
    for (short i = 0; i < 16; ++i) {
        const short r = fm + ((i & 7) >> 2) * 8;
        if (uint(r) >= cnt) continue;
        const uint c = blk * 32u + (uint(i) >> 3) * 16u + uint(fn) + (uint(i) & 3u);
        const uint p = UP[u * 16u + uint(r)];
        DN[size_t(p) * uint(N) + c] = cc[i];
    }
)METAL",
        q4_moe_detail::nax_header());
    auto dn = dn_kernel({act, ue, uc, up_idx, nu, *down.nax_words, *down.nax_scales, db},
                        {{P, O_out}}, {mx::float32},
                        {P * 128, O_out / 128, 1}, {128, 1, 1},
                        {{"K", O_mid}, {"N", O_out}, {"BLOCKS", O_out / 32}, {"GS", down.group},
                         {"ST", stype}, {"MXFP4", int(mxfp4)}},
                        std::nullopt, false, mx::Device(mx::Device::gpu))[0];

    auto sw_arr = shared_w ? mx::contiguous(mx::astype(mx::reshape(*shared_w, {n}), mx::float32))
                           : shape_constant("q4_moe_sw1", {1}, [] { return mx::ones({1}, mx::float32); });
    static auto combine_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_grouped_combine", {"TQ_ROWS", "DN", "WTS", "SH", "SW"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
    const uint i = thread_position_in_grid.x;
    const uint o4 = uint(O4);
    if (i >= uint(N) * o4) return;
    const uint t = i / o4, j4 = i % o4;
    float4 acc = float4(0.0f);
    for (uint slot = 0u; slot < uint(TOPK); ++slot) {
        const uint p = t * uint(TOPK) + slot;
        const float wt = WTS[p];
        const float4 dv = ((const device float4*)DN)[size_t(p) * o4 + j4];
        acc = fma(dv, float4(wt), acc);
    }
    const float sw = HAS_SW ? SW[t] : 1.0f;
    const float4 shv = ((const device float4*)SH)[i];
    ((device float4*)Y)[i] = fma(shv, float4(sw), acc);
)METAL");
    const int total4 = n * (O_out / 4);
    auto wts_f32 = wts.dtype() == mx::float32 ? mx::contiguous(wts) : mx::contiguous(mx::astype(wts, mx::float32));
    return combine_kernel({kernel_rows(n), dn, std::move(wts_f32),
                           mx::contiguous(mx::astype(shared_out, mx::float32)), sw_arr},
                          {{n, O_out}}, {mx::float32},
                          {total4, 1, 1}, {std::min(256, total4), 1, 1},
                          {{"O4", O_out / 4}, {"TOPK", topk}, {"HAS_SW", int(shared_w.has_value())}},
                          std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// MT=32 grouped prefill directly from plain MLX [E, O, K/8] 4-bit weights (zero NAX expert repacking), in stages:
// plan (sort routes by expert, 32-row tiles), gate/up + SwiGLU, down, combine.
struct Qwen4MoePrefillPlan {
    ExpertGroups grp;
    mlx::core::array tiles, ntiles;
    int n, topk, max_tiles;
};

inline Qwen4MoePrefillPlan qwen4_moe_mlx_prefill_plan(const mlx::core::array& ids, int E) {
    namespace mx = mlx::core;
    const int n = ids.shape(0), topk = ids.shape(1), P = n * topk;
    ExpertGroups grp(ids);
    const int max_tiles = std::min(P, (P + 31) / 32 + E);
    static auto tiles_kernel = mx::fast::metal_kernel("tqllm_q4_moe_mlx_tiles", {"TQ_ROWS", "SIDS"}, {"TILES", "NTILES"}, R"METAL(
    const int P = TQ_ROWS[0];
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup uint start_pos[256];
    threadgroup uint end_pos[256];
    if (tid < uint(E)) { start_pos[tid] = 0u; end_pos[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < uint(P); i += 256u) {
        const uint e = SIDS[i];
        if (i == 0u || SIDS[i - 1u] != e) start_pos[e] = i;
        if (i + 1u == uint(P) || SIDS[i + 1u] != e) end_pos[e] = i + 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_cnt = (tid < uint(E) && end_pos[tid] > start_pos[tid]) ? (end_pos[tid] - start_pos[tid]) : 0u;
    const uint my_nt = (my_cnt + 31u) >> 5;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint off = simd_prefix_exclusive_sum(my_nt);
    threadgroup uint sg_tot[8];
    if (lane == 31u) sg_tot[sg] = off + my_nt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint carry = 0u;
    for (uint s = 0u; s < sg; ++s) carry += sg_tot[s];
    off += carry;
    for (uint k = 0u; k < my_nt; ++k) {
        const uint idx = off + k;
        TILES[idx * 3u + 0u] = tid;
        TILES[idx * 3u + 1u] = start_pos[tid] + (k << 5);
        TILES[idx * 3u + 2u] = min(32u, my_cnt - (k << 5));
    }
    if (tid == 255u) NTILES[0] = off + my_nt;
)METAL");
    auto tr = tiles_kernel({kernel_rows(P), mx::contiguous(mx::astype(grp.ids, mx::uint32))},
                           {{max_tiles, 3}, {1}}, {mx::uint32, mx::uint32},
                           {256, 1, 1}, {256, 1, 1}, {{"E", E}, },
                           std::nullopt, false, mx::Device(mx::Device::gpu));
    return {std::move(grp), tr[0], tr[1], n, topk, max_tiles};
}

inline mlx::core::array qwen4_moe_mlx_prefill_gu(const mlx::core::array& x, const Qwen4MoePrefillPlan& pl,
                                                 const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up, int probe = 0) {
    namespace mx = mlx::core;
    const int K = x.shape(1), O_mid = gate.rows, P = pl.n * pl.topk, topk = pl.topk, max_tiles = pl.max_tiles;
    const auto& grp = pl.grp;
    const auto& tiles = pl.tiles;
    const auto& ntiles = pl.ntiles;
    const bool mxfp4 = gate.mode == "mxfp4";
    const mx::Dtype stype = mxfp4 ? mx::uint8 : mx::uint16;
    auto x16 = x.dtype() == mx::float16 ? mx::contiguous(x) : mx::contiguous(mx::astype(x, mx::float16));
    auto gb = mxfp4 ? *gate.scales : *gate.biases;
    auto ub = mxfp4 ? *up.scales : *up.biases;

    static auto gu_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_mlx_prefill_gu", {"X", "ORDER", "TILES", "NTILES", "WG", "SG", "BG", "WU", "SU", "BU"}, {"ACT"}, R"METAL(
    const uint ti = threadgroup_position_in_grid.x;
    if (ti >= NTILES[0]) return;
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
    const uint e = TILES[ti * 3u + 0u], s0 = TILES[ti * 3u + 1u], tm = TILES[ti * 3u + 2u];
    const uint blk0 = threadgroup_position_in_grid.y;
    const uint K8 = uint(K) >> 3, SSTR = uint(K) / uint(GS);

    threadgroup half Xs[32 * 64];
    threadgroup half Wg[64 * 64];
    threadgroup half Wu[64 * 64];
    threadgroup half lvl[MXFP4 ? 16 : 1];
    if (MXFP4 && tid < 16u) lvl[tid] = Q4N_MXFP4[tid];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<1>> op;
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> xt(
        Xs, metal::dextents<int, 2>{64, 32}, metal::array<int, 2>{1, 64});
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> wt(
        (sg >= 2u ? Wu : Wg) + (sg & 1u) * (32u * 64u), metal::dextents<int, 2>{64, 32}, metal::array<int, 2>{1, 64});
    auto at = xt.template slice<64, 32>(0, 0);
    auto bt = wt.template slice<64, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(at)>, metal::remove_addrspace_t<decltype(bt)>, float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint wk = tid & 7u, steps = uint(K) / 64u;
    uint wg_r[4], wu_r[4];
    float sg_r[4], su_r[4], bg_r[4], bu_r[4];
    half4 xv_r[4];
#define Q4M_GU_PREFETCH(STEP) {                                                                 \
    const uint k_off = (STEP) * 8u + wk, g_off = ((STEP) * 64u + wk * 8u) / uint(GS);          \
    for (uint it = 0u; it < 4u; ++it) {                                                         \
        const uint r = it * 16u + (tid >> 3);                                                   \
        const size_t wo = (size_t(e) * uint(N) + blk0 * 64u + r) * K8 + k_off;                  \
        const size_t so = (size_t(e) * uint(N) + blk0 * 64u + r) * SSTR + g_off;                \
        wg_r[it] = ((const device uint*)WG)[wo];                                                \
        wu_r[it] = ((const device uint*)WU)[wo];                                                \
        if (MXFP4) {                                                                            \
            sg_r[it] = as_type<float>(uint(((const device uchar*)SG)[so]) << 23);               \
            su_r[it] = as_type<float>(uint(((const device uchar*)SU)[so]) << 23);               \
        } else {                                                                                \
            sg_r[it] = as_type<float>(uint(((const device ushort*)SG)[so]) << 16);              \
            bg_r[it] = as_type<float>(uint(((const device ushort*)BG)[so]) << 16);              \
            su_r[it] = as_type<float>(uint(((const device ushort*)SU)[so]) << 16);              \
            bu_r[it] = as_type<float>(uint(((const device ushort*)BU)[so]) << 16);              \
        }                                                                                       \
    }                                                                                           \
    for (uint q = 0u; q < 4u; ++q) {                                                            \
        const uint idx = tid + q * 128u, r = idx >> 4, c4 = idx & 15u;                          \
        half4 xv = half4(0.0h);                                                                 \
        if (r < tm) {                                                                           \
            const uint tok = ORDER[s0 + r] / uint(TOPK);                                        \
            xv = *(const device half4*)(X + size_t(tok) * uint(K) + (STEP) * 64u + c4 * 4u);    \
        }                                                                                       \
        xv_r[q] = xv;                                                                           \
    }                                                                                           \
}
    Q4M_GU_PREFETCH(0u);
    for (uint st = 0u; st < steps; ++st) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0u; q < 4u; ++q) {
            const uint idx = tid + q * 128u, r = idx >> 4, c4 = idx & 15u;
            *(threadgroup half4*)(Xs + r * 64u + c4 * 4u) = xv_r[q];
        }
        for (uint it = 0u; it < ((PROBE == 2 || (PROBE == 3 && st > 0u)) ? 0u : 4u); ++it) {
            const uint r = it * 16u + (tid >> 3), wg = wg_r[it], wu = wu_r[it];
            half4 vg0, vg1, vu0, vu1;
            if (MXFP4) {
                const float sg_v = sg_r[it], su_v = su_r[it];
                for (short j = 0; j < 4; ++j) {
                    vg0[j] = half(float(lvl[(wg >> (4 * j)) & 15u]) * sg_v);
                    vg1[j] = half(float(lvl[(wg >> (4 * (j + 4))) & 15u]) * sg_v);
                    vu0[j] = half(float(lvl[(wu >> (4 * j)) & 15u]) * su_v);
                    vu1[j] = half(float(lvl[(wu >> (4 * (j + 4))) & 15u]) * su_v);
                }
            } else {
                const float sg_v = sg_r[it], bg_v = bg_r[it], su_v = su_r[it], bu_v = bu_r[it];
                for (short j = 0; j < 4; ++j) {
                    vg0[j] = half(fma(float((wg >> (4 * j)) & 15u), sg_v, bg_v));
                    vg1[j] = half(fma(float((wg >> (4 * (j + 4))) & 15u), sg_v, bg_v));
                    vu0[j] = half(fma(float((wu >> (4 * j)) & 15u), su_v, bu_v));
                    vu1[j] = half(fma(float((wu >> (4 * (j + 4))) & 15u), su_v, bu_v));
                }
            }
            *(threadgroup half4*)(Wg + r * 64u + wk * 8u) = vg0;
            *(threadgroup half4*)(Wg + r * 64u + wk * 8u + 4u) = vg1;
            *(threadgroup half4*)(Wu + r * 64u + wk * 8u) = vu0;
            *(threadgroup half4*)(Wu + r * 64u + wk * 8u + 4u) = vu1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (st + 1u < steps) { Q4M_GU_PREFETCH(st + 1u); }
        if (PROBE != 1) op.run(at, bt, acc);
    }
#undef Q4M_GU_PREFETCH
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* gate_sh = (threadgroup float*)Wg;
    if (sg < 2u) {
        const uint col0 = (sg & 1u) * 32u;
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            gate_sh[uint(idx[1]) * 64u + col0 + uint(idx[0])] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2u) {
        const uint col0 = (sg & 1u) * 32u;
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            if (uint(idx[1]) >= tm) continue;
            const float gv = gate_sh[uint(idx[1]) * 64u + col0 + uint(idx[0])];
            const float sil = gv / (1.0f + metal::exp(-gv));
            ACT[size_t(s0 + uint(idx[1])) * uint(N) + blk0 * 64u + col0 + uint(idx[0])] = half(sil * acc[i]);
        }
    }
)METAL",
        q4_moe_detail::nax_header());
    return gu_kernel({std::move(x16), grp.order, tiles, ntiles,
                          gate.weight, *gate.scales, gb,
                          up.weight, *up.scales, ub},
                         {{P, O_mid}}, {mx::float16},
                         {max_tiles * 128, O_mid / 64, 1}, {128, 1, 1},
                         {{"K", K}, {"N", O_mid}, {"GS", gate.group},
                          {"TOPK", topk}, {"ST", stype}, {"MXFP4", int(mxfp4)}, {"PROBE", probe}},
                         std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

inline mlx::core::array qwen4_moe_mlx_prefill_dn(const mlx::core::array& act, const Qwen4MoePrefillPlan& pl,
                                                 const Qwen4ExpertBank& down, int probe = 0) {
    namespace mx = mlx::core;
    const int O_mid = act.shape(1), O_out = down.rows, P = pl.n * pl.topk, max_tiles = pl.max_tiles;
    const auto& tiles = pl.tiles;
    const auto& ntiles = pl.ntiles;
    const bool mxfp4 = down.mode == "mxfp4";
    const mx::Dtype stype = mxfp4 ? mx::uint8 : mx::uint16;
    auto db = mxfp4 ? *down.scales : *down.biases;

    static auto dn_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_mlx_prefill_dn", {"ACT", "TILES", "NTILES", "DW", "DS", "DB"}, {"DN"}, R"METAL(
    const uint ti = threadgroup_position_in_grid.x;
    if (ti >= NTILES[0]) return;
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
    const uint e = TILES[ti * 3u + 0u], s0 = TILES[ti * 3u + 1u], tm = TILES[ti * 3u + 2u];
    const uint col0 = threadgroup_position_in_grid.y * 128u;
    const uint K8 = uint(K) >> 3, SSTR = uint(K) / uint(GS);

    threadgroup half Xs[32 * 64];
    threadgroup half Wd[128 * 64];
    threadgroup half lvl[MXFP4 ? 16 : 1];
    if (MXFP4 && tid < 16u) lvl[tid] = Q4N_MXFP4[tid];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<1>> op;
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> xt(
        Xs, metal::dextents<int, 2>{64, 32}, metal::array<int, 2>{1, 64});
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> wt(
        Wd + sg * (32u * 64u), metal::dextents<int, 2>{64, 32}, metal::array<int, 2>{1, 64});
    auto at = xt.template slice<64, 32>(0, 0);
    auto bt = wt.template slice<64, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(at)>, metal::remove_addrspace_t<decltype(bt)>, float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint wk = tid & 7u, steps = uint(K) / 64u;
    uint wd_r[8];
    float sd_r[8], bd_r[8];
    half4 xv_r[4];
#define Q4M_DN_PREFETCH(STEP) {                                                                 \
    const uint k_off = (STEP) * 8u + wk, g_off = ((STEP) * 64u + wk * 8u) / uint(GS);          \
    for (uint it = 0u; it < 8u; ++it) {                                                         \
        const uint r = it * 16u + (tid >> 3);                                                   \
        const size_t wo = (size_t(e) * uint(N) + col0 + r) * K8 + k_off;                        \
        const size_t so = (size_t(e) * uint(N) + col0 + r) * SSTR + g_off;                      \
        wd_r[it] = ((const device uint*)DW)[wo];                                                \
        if (MXFP4) {                                                                            \
            sd_r[it] = as_type<float>(uint(((const device uchar*)DS)[so]) << 23);               \
        } else {                                                                                \
            sd_r[it] = as_type<float>(uint(((const device ushort*)DS)[so]) << 16);              \
            bd_r[it] = as_type<float>(uint(((const device ushort*)DB)[so]) << 16);              \
        }                                                                                       \
    }                                                                                           \
    for (uint q = 0u; q < 4u; ++q) {                                                            \
        const uint idx = tid + q * 128u, r = idx >> 4, c4 = idx & 15u;                          \
        xv_r[q] = r < tm ? *(const device half4*)(ACT + size_t(s0 + r) * uint(K) + (STEP) * 64u + c4 * 4u) : half4(0.0h); \
    }                                                                                           \
}
    Q4M_DN_PREFETCH(0u);
    for (uint st = 0u; st < steps; ++st) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0u; q < 4u; ++q) {
            const uint idx = tid + q * 128u, r = idx >> 4, c4 = idx & 15u;
            *(threadgroup half4*)(Xs + r * 64u + c4 * 4u) = xv_r[q];
        }
        for (uint it = 0u; it < ((PROBE == 2 || (PROBE == 3 && st > 0u)) ? 0u : 8u); ++it) {
            const uint r = it * 16u + (tid >> 3), wd = wd_r[it];
            half4 vd0, vd1;
            if (MXFP4) {
                const float sd_v = sd_r[it];
                for (short j = 0; j < 4; ++j) {
                    vd0[j] = half(float(lvl[(wd >> (4 * j)) & 15u]) * sd_v);
                    vd1[j] = half(float(lvl[(wd >> (4 * (j + 4))) & 15u]) * sd_v);
                }
            } else {
                const float sd_v = sd_r[it], bd_v = bd_r[it];
                for (short j = 0; j < 4; ++j) {
                    vd0[j] = half(fma(float((wd >> (4 * j)) & 15u), sd_v, bd_v));
                    vd1[j] = half(fma(float((wd >> (4 * (j + 4))) & 15u), sd_v, bd_v));
                }
            }
            *(threadgroup half4*)(Wd + r * 64u + wk * 8u) = vd0;
            *(threadgroup half4*)(Wd + r * 64u + wk * 8u + 4u) = vd1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (st + 1u < steps) { Q4M_DN_PREFETCH(st + 1u); }
        if (PROBE != 1) op.run(at, bt, acc);
    }
#undef Q4M_DN_PREFETCH
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        if (uint(idx[1]) >= tm) continue;
        DN[size_t(s0 + uint(idx[1])) * uint(N) + col0 + sg * 32u + uint(idx[0])] = half(acc[i]);
    }
)METAL",
        q4_moe_detail::nax_header());
    return dn_kernel({act, tiles, ntiles, down.weight, *down.scales, db},
                        {{P, O_out}}, {mx::float16},
                        {max_tiles * 128, O_out / 128, 1}, {128, 1, 1},
                        {{"K", O_mid}, {"N", O_out}, {"GS", down.group},
                         {"ST", stype}, {"MXFP4", int(mxfp4)}, {"PROBE", probe}},
                        std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

inline mlx::core::array qwen4_moe_mlx_prefill_combine(const mlx::core::array& dn, const Qwen4MoePrefillPlan& pl,
                                                      const mlx::core::array& wts, const mlx::core::array& shared_out,
                                                      const std::optional<mlx::core::array>& shared_w = std::nullopt) {
    namespace mx = mlx::core;
    const int n = pl.n, topk = pl.topk, O_out = dn.shape(1);
    const auto& grp = pl.grp;
    auto sw_arr = shared_w ? mx::contiguous(mx::astype(mx::reshape(*shared_w, {n}), mx::float32))
                           : shape_constant("q4_moe_sw1", {1}, [] { return mx::ones({1}, mx::float32); });
    static auto combine_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_mlx_scatter_combine", {"TQ_ROWS", "DN", "RESTORE", "WTS", "SH", "SW"}, {"Y"}, R"METAL(
    const int N = TQ_ROWS[0];
    const uint i = thread_position_in_grid.x;
    const uint o4 = uint(O4);
    if (i >= uint(N) * o4) return;
    const uint t = i / o4, j4 = i % o4;
    float4 acc = float4(0.0f);
    for (uint slot = 0u; slot < uint(TOPK); ++slot) {
        const uint p = RESTORE[size_t(t) * uint(TOPK) + slot];
        const float wt = WTS[size_t(t) * uint(TOPK) + slot];
        const float4 dv = float4(((const device half4*)DN)[size_t(p) * o4 + j4]);
        acc = fma(dv, float4(wt), acc);
    }
    const float sw = HAS_SW ? SW[t] : 1.0f;
    const float4 shv = ((const device float4*)SH)[i];
    ((device float4*)Y)[i] = fma(shv, float4(sw), acc);
)METAL");
    const int total4 = n * (O_out / 4);
    return combine_kernel({kernel_rows(n), dn, grp.restore, mx::contiguous(mx::astype(wts, mx::float32)),
                           mx::contiguous(mx::astype(shared_out, mx::float32)), sw_arr},
                          {{n, O_out}}, {mx::float32},
                          {total4, 1, 1}, {std::min(256, total4), 1, 1},
                          {{"O4", O_out / 4}, {"TOPK", topk}, {"HAS_SW", int(shared_w.has_value())}},
                          std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

inline mlx::core::array qwen4_moe_mlx_prefill(const mlx::core::array& x, const mlx::core::array& ids,
                                              const mlx::core::array& wts,
                                              const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up,
                                              const Qwen4ExpertBank& down, const mlx::core::array& shared_out,
                                              const std::optional<mlx::core::array>& shared_w = std::nullopt) {
    const int K = x.shape(1), O_mid = gate.rows, O_out = down.rows, E = gate.weight.shape(0);
    if (E > 256 || O_mid % 64 != 0 || O_out % 128 != 0 || K % 64 != 0)
        throw std::invalid_argument("qwen4_moe_mlx_prefill: unsupported MoE dimensions");
    const auto pl = qwen4_moe_mlx_prefill_plan(ids, E);
    return qwen4_moe_mlx_prefill_combine(qwen4_moe_mlx_prefill_dn(qwen4_moe_mlx_prefill_gu(x, pl, gate, up), pl, down),
                                         pl, wts, shared_out, shared_w);
}

// Deduplicated-expert mxfp4 / affine 4-bit MoE for 2 <= n <= 8 tokens: loads each unique expert once without threadgroup spills.
inline mlx::core::array qwen4_moe_grouped_u8(const mlx::core::array& x, const mlx::core::array& ids,
                                             const mlx::core::array& wts,
                                             const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up,
                                             const Qwen4ExpertBank& down, const mlx::core::array& shared_out,
                                             const std::optional<mlx::core::array>& shared_w = std::nullopt) {
    namespace mx = mlx::core;
    const int n = x.shape(0), topk = ids.shape(1), K = x.shape(1), O_mid = gate.rows, O_out = down.rows;
    const int E = gate.weight.shape(0), P = n * topk;
    if (n < 2 || n > 8 || topk > 16 || E > 256 || gate.gguf_type || up.gguf_type || down.gguf_type ||
        gate.bits != 4 || up.bits != 4 || down.bits != 4 || gate.mode != up.mode || gate.mode != down.mode ||
        (gate.mode != "mxfp4" && gate.mode != "affine") || K % 512 != 0 || down.cols != 512 || O_out % 4 != 0)
        throw std::invalid_argument("qwen4_moe_grouped_u8: unsupported shape/quant");

    const bool mxfp4 = gate.mode == "mxfp4";
    const mx::Dtype stype = mxfp4 ? mx::uint8 : gate.scales->dtype();
    auto x32 = mx::contiguous(mx::astype(x, mx::float32));
    auto ids_u32 = ids.dtype() == mx::uint32 ? mx::contiguous(ids) : mx::contiguous(mx::astype(ids, mx::uint32));
    auto wts_f32 = mx::contiguous(mx::astype(wts, mx::float32));

    static auto group_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_group_u8", {"TQ_ROWS", "IDS"}, {"UE", "UC", "UP", "NU"}, R"METAL(
    const int P = TQ_ROWS[0], U_STRIDE = P;
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup short exp_to_u[256];
    exp_to_u[tid] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    uint nu = 0u;
    for (uint p = 0u; p < uint(P); ++p) {
        const uint e = IDS[p];
        short u = exp_to_u[e];
        if (u < 0) {
            u = short(nu++);
            exp_to_u[e] = u;
            UE[uint(u)] = e;
            UC[uint(u)] = 0u;
        }
        const uint c = UC[uint(u)];
        UP[uint(u) * uint(U_STRIDE) + c] = p;
        UC[uint(u)] = c + 1u;
    }
    NU[0] = nu;
)METAL");
    auto gr = group_kernel({kernel_rows(P), ids_u32}, {{P}, {P}, {P, P}, {1}},
                           {mx::uint32, mx::uint32, mx::uint32, mx::uint32},
                           {256, 1, 1}, {256, 1, 1}, {},
                           std::nullopt, false, mx::Device(mx::Device::gpu));
    auto ue = gr[0], uc = gr[1], up_idx = gr[2], nu = gr[3];

    constexpr int kSG = 8, kTO = 2;
    const int groups_gu = (O_mid + kSG * kTO - 1) / (kSG * kTO);
    static auto gu_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_gu_u8", {"TQ_ROWS", "X", "UE", "UC", "UP", "NU", "GW", "GS", "GB", "UW", "US", "UB"}, {"ACT"}, R"METAL(
    const int U_STRIDE = TQ_ROWS[0];
    const uint u = threadgroup_position_in_grid.y;
    if (u >= NU[0]) return;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint o0 = (threadgroup_position_in_grid.x * uint(SG) + sg) * uint(TO);
    if (o0 >= uint(O)) return;

    const uint e = UE[u], cnt = UC[u];
    const uint wstride = uint(K) / 8u, sstride = uint(K) / uint(GROUP);
    const size_t ebase_w = size_t(e) * uint(O) * wstride;
    const size_t ebase_s = size_t(e) * uint(O) * sstride;

    if (cnt == 1u) {
        const uint p = UP[u * uint(U_STRIDE)], t = p / uint(TOPK);
        const device float* xrow = X + size_t(t) * uint(K);
        float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
        for (uint k = lane * 16u; k < uint(K); k += 512u) {
            float xv[16];
            q4_load_x16(xrow + k, xv);
            const size_t wo0 = ebase_w + size_t(o0) * wstride;
            const size_t so0 = ebase_s + size_t(o0) * sstride;
            ga0 += q4_dot16<S, MXFP4, GROUP>(GW + wo0, GS + so0, GB + so0, k, xv);
            ua0 += q4_dot16<S, MXFP4, GROUP>(UW + wo0, US + so0, UB + so0, k, xv);
            if (o0 + 1u < uint(O)) {
                const size_t wo1 = wo0 + wstride, so1 = so0 + sstride;
                ga1 += q4_dot16<S, MXFP4, GROUP>(GW + wo1, GS + so1, GB + so1, k, xv);
                ua1 += q4_dot16<S, MXFP4, GROUP>(UW + wo1, US + so1, UB + so1, k, xv);
            }
        }
        const float gv0 = simd_sum(ga0), uv0 = simd_sum(ua0);
        const float gv1 = simd_sum(ga1), uv1 = simd_sum(ua1);
        if (lane == 0u) {
            ACT[size_t(p) * uint(O) + o0] = (gv0 / (1.0f + exp(-gv0))) * uv0;
            if (o0 + 1u < uint(O)) ACT[size_t(p) * uint(O) + o0 + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1;
        }
        return;
    }

    for (uint r0 = 0u; r0 < cnt; r0 += 4u) {
        const uint c = min(4u, cnt - r0);
        uint ps[4], ts[4];
        float ga[4][TO], ua[4][TO];
        for (uint r = 0u; r < c; ++r) {
            ps[r] = UP[u * uint(U_STRIDE) + r0 + r];
            ts[r] = ps[r] / uint(TOPK);
            for (int i = 0; i < TO; ++i) { ga[r][i] = 0.0f; ua[r][i] = 0.0f; }
        }
        for (uint k = lane * 16u; k < uint(K); k += 512u) {
            for (int i = 0; i < TO; ++i) {
                const uint row = o0 + uint(i);
                if (row >= uint(O)) continue;
                const size_t wo = ebase_w + size_t(row) * wstride;
                const size_t so = ebase_s + size_t(row) * sstride;
                const uint2 cwg = *(const device uint2*)(GW + wo + k / 8u);
                const uint2 cwu = *(const device uint2*)(UW + wo + k / 8u);
                if (MXFP4) {
                    const float scg = q4_e8m0(uint(GS[so + k / 32u]));
                    const float scu = q4_e8m0(uint(US[so + k / 32u]));
                    float wg[16], wu[16];
                    for (int q = 0; q < 8; ++q) {
                        wg[q] = float(Q4_E2M1[(cwg.x >> (4 * q)) & 15u]);
                        wg[8 + q] = float(Q4_E2M1[(cwg.y >> (4 * q)) & 15u]);
                        wu[q] = float(Q4_E2M1[(cwu.x >> (4 * q)) & 15u]);
                        wu[8 + q] = float(Q4_E2M1[(cwu.y >> (4 * q)) & 15u]);
                    }
                    for (uint r = 0u; r < c; ++r) {
                        float xv[16];
                        q4_load_x16(X + size_t(ts[r]) * uint(K) + k, xv);
                        float dg = 0.0f, du = 0.0f;
                        for (int q = 0; q < 16; ++q) { dg = fma(xv[q], wg[q], dg); du = fma(xv[q], wu[q], du); }
                        ga[r][i] += dg * scg;
                        ua[r][i] += du * scu;
                    }
                } else {
                    const float scg = float(GS[so + k / uint(GROUP)]);
                    const float big = float(GB[so + k / uint(GROUP)]);
                    const float scu = float(US[so + k / uint(GROUP)]);
                    const float biu = float(UB[so + k / uint(GROUP)]);
                    float wg[16], wu[16];
                    for (int q = 0; q < 8; ++q) {
                        wg[q] = float((cwg.x >> (4 * q)) & 15u);
                        wg[8 + q] = float((cwg.y >> (4 * q)) & 15u);
                        wu[q] = float((cwu.x >> (4 * q)) & 15u);
                        wu[8 + q] = float((cwu.y >> (4 * q)) & 15u);
                    }
                    for (uint r = 0u; r < c; ++r) {
                        float xv[16];
                        q4_load_x16(X + size_t(ts[r]) * uint(K) + k, xv);
                        float dg = 0.0f, du = 0.0f, sx = 0.0f;
                        for (int q = 0; q < 16; ++q) { sx += xv[q]; dg = fma(xv[q], wg[q], dg); du = fma(xv[q], wu[q], du); }
                        ga[r][i] += fma(dg, scg, sx * big);
                        ua[r][i] += fma(du, scu, sx * biu);
                    }
                }
            }
        }
        for (uint r = 0u; r < c; ++r) {
            for (int i = 0; i < TO; ++i) {
                const float gv = simd_sum(ga[r][i]);
                const float uv = simd_sum(ua[r][i]);
                if (lane == 0u && o0 + uint(i) < uint(O))
                    ACT[size_t(ps[r]) * uint(O) + o0 + uint(i)] = (gv / (1.0f + exp(-gv))) * uv;
            }
        }
    }
)METAL",
        q4_moe_detail::header());

    auto gb = mxfp4 ? *gate.scales : *gate.biases;
    auto ub = mxfp4 ? *up.scales : *up.biases;
    auto act = gu_kernel({kernel_rows(P), x32, ue, uc, up_idx, nu, gate.weight, *gate.scales, gb, up.weight, *up.scales, ub},
                         {{P, O_mid}}, {mx::float32},
                         {groups_gu * 32 * kSG, P, 1}, {32 * kSG, 1, 1},
                         {{"S", stype}, {"MXFP4", int(mxfp4)}, {"GROUP", gate.group},
                          {"K", K}, {"O", O_mid}, {"TOPK", topk}, {"SG", kSG}, {"TO", kTO}},
                         std::nullopt, false, mx::Device(mx::Device::gpu))[0];

    return qwen4_moe_down_combine(mx::reshape(act, {n, topk, O_mid}), ids, wts, down, shared_out, shared_w);
}

inline void warm_qwen4_moe_prefill(const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up,
                                   const Qwen4ExpertBank& down, int hidden, int topk, int experts) {
    namespace mx = mlx::core;
    if (!m5_matrix_unit() || gate.gguf_type || gate.bits != 4 || up.bits != 4 || down.bits != 4 ||
        gate.rows % 64 != 0 || down.cols % 64 != 0 || down.rows % 128 != 0 || hidden % 128 != 0 || experts > 256)
        return;
    const int n = std::max(8, (64 + topk - 1) / topk);
    auto x = mx::zeros({n, hidden}, mx::bfloat16);
    auto ids = mx::zeros({n, topk}, mx::uint32);
    auto wts = mx::zeros({n, topk}, mx::float32);
    auto sh = mx::zeros({n, hidden}, mx::float32);
    if (gate.nax_words && up.nax_words && down.nax_words) {
        mx::eval(qwen4_moe_nax_prefill(x, ids, wts, gate, up, down, sh));
        return;
    }
    mx::eval(qwen4_moe_mlx_prefill(x, ids, wts, gate, up, down, sh));
}

}  // namespace tqllm::mlx_backend
