#pragma once

// Second half of the Q4MetalDecode Metal library (MoE, output mix, copies); appended to kQ4DecodeMetalBody, whose
// declarations (Q4DArgs, Q4G_ function constants, helpers) it uses.
inline constexpr const char* kQ4DecodeMetalBody2 = R"METAL(
// MoE gate+up+SiLU and down+combine: ports of qwen4_moe_nax_gu / qwen4_moe_nax_down_combine (qwen4_moe_kernels.hpp):
// weights decoded to half and multiplied on the matrix unit (matmul2d 16x32x16), so the products match bit for bit
template <bool MX>
inline void q4d_moe_decode_cb(uint2 w, float4 s0, float4 s1, float4 b0, float4 b1, thread half* cb) {
    if (MX) {
        for (short i = 0; i < 8; ++i) {
            cb[i] = half(float(Q4D_MXFP4[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
            cb[8 + i] = half(float(Q4D_MXFP4[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
        }
    } else {
        for (short pi = 0; pi < 4; ++pi) {
            const uint l0 = (w.x >> (4 * pi)) & 0x000F000Fu;
            const uint l1 = (w.y >> (4 * pi)) & 0x000F000Fu;
            const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
            const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
            const half2 v0 = half2(fma(q0, float2(s0[pi]), float2(b0[pi])));
            const half2 v1 = half2(fma(q1, float2(s1[pi]), float2(b1[pi])));
            cb[pi] = v0.x; cb[pi + 4] = v0.y; cb[8 + pi] = v1.x; cb[12 + pi] = v1.y;
        }
    }
}
template <bool MX>
inline void q4d_moe_gu_body(device const half* X, device const uint* IDS, device const uchar* SG, device const uchar* BG,
                            device const uint2* WG, device const uint2* WU, device const uchar* SU, device const uchar* BU,
                            device half* Y, constant Q4DArgs& p, uint2 tg, ushort lane, ushort sgi, threadgroup float* part) {
    const uint pp = tg.y;
    const uint t = pp / uint(Q4G_TOPK), e = IDS[pp];
    const uint blk = tg.x;
    const int split = int(sgi);
    const int K = Q4G_K, GS = Q4G_GS, SPLIT = Q4G_SPLIT, KS = K / SPLIT, GPR = K / GS;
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
    const size_t wofs = ((size_t(e) * uint(Q4G_BLOCKS) + blk) * (uint(K) / 16u) + uint(split) * (uint(KS) / 16u)) * 32u + lane;
    const size_t sofs = ((size_t(e) * uint(Q4G_BLOCKS) + blk) * uint(GPR) + uint(split) * (uint(KS) / uint(GS))) * 32u;
    device const uint2* wg = WG + wofs;
    device const uint2* wu = WU + wofs;
    device const half* xs = X + size_t(t) * uint(K) + uint(fn) + uint(split) * uint(KS);
    for (int g = 0; g < KS / GS; ++g) {
        float4 sg0, sg1, su0, su1, bg0 = 0.0f, bg1 = 0.0f, bu0 = 0.0f, bu1 = 0.0f;
        if (MX) {
            sg0 = q4d_e8m0x4(*(device const uchar4*)(SG + sofs + g * 32 + fn));
            sg1 = q4d_e8m0x4(*(device const uchar4*)(SG + sofs + g * 32 + 16 + fn));
            su0 = q4d_e8m0x4(*(device const uchar4*)(SU + sofs + g * 32 + fn));
            su1 = q4d_e8m0x4(*(device const uchar4*)(SU + sofs + g * 32 + 16 + fn));
        } else {
            sg0 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)SG + sofs + g * 32 + fn)));
            sg1 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)SG + sofs + g * 32 + 16 + fn)));
            su0 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)SU + sofs + g * 32 + fn)));
            su1 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)SU + sofs + g * 32 + 16 + fn)));
            bg0 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)BG + sofs + g * 32 + fn)));
            bg1 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)BG + sofs + g * 32 + 16 + fn)));
            bu0 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)BU + sofs + g * 32 + fn)));
            bu1 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)BU + sofs + g * 32 + 16 + fn)));
        }
        for (short ts = 0; ts < GS / 16; ++ts) {
            const int ks = g * (GS / 16) + ts;
            if (fm == 0) {
                half4 a0 = *(device const half4*)(xs + ks * 16);
                for (short i = 0; i < 4; ++i) ca[i] = a0[i];
            } else {
                for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
            }
            q4d_moe_decode_cb<MX>(wg[ks * 32], sg0, sg1, bg0, bg1, &cg[0]);
            q4d_moe_decode_cb<MX>(wu[ks * 32], su0, su1, bu0, bu1, &cu[0]);
            op.run(ca, cg, ag);
            op.run(ca, cu, au);
        }
    }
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
            Y[size_t(pp) * uint(Q4G_N) + blk * 32u + lane] = half(sil * uv);
        }
    } else if (fm == 0) {
        for (short j = 0; j < 4; ++j) {
            const float gv0 = ag[j], uv0 = au[j], gv1 = ag[8 + j], uv1 = au[8 + j];
            const uint col0 = blk * 32u + uint(fn) + uint(j);
            Y[size_t(pp) * uint(Q4G_N) + col0] = half((gv0 / (1.0f + metal::exp(-gv0))) * uv0);
            Y[size_t(pp) * uint(Q4G_N) + col0 + 16u] = half((gv1 / (1.0f + metal::exp(-gv1))) * uv1);
        }
    }
}
[[kernel]] void k_q4d_moe_nax_gu(
    device const half* X [[buffer(0)]],
    device const uint* IDS [[buffer(1)]],
    device const uint2* WG [[buffer(2)]],
    device const uchar* SG [[buffer(3)]],
    device const uchar* BG [[buffer(4)]],
    device const uint2* WU [[buffer(5)]],
    device const uchar* SU [[buffer(6)]],
    device const uchar* BU [[buffer(7)]],
    device half* Y [[buffer(8)]],
    constant Q4DArgs& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8 * 64];
    if (Q4G_MXFP4) q4d_moe_gu_body<true>(X, IDS, SG, BG, WG, WU, SU, BU, Y, p, tgid.xy, lane, sg, part);
    else q4d_moe_gu_body<false>(X, IDS, SG, BG, WG, WU, SU, BU, Y, p, tgid.xy, lane, sg, part);
}

// MoE gate+up with gate and up in separate simdgroups (2 * SPLIT per threadgroup): each output's matrix-unit chain
// and the split-order sum are as k_q4d_moe_nax_gu, twice the simdgroups in flight
template <bool MX>
inline void q4d_moe_gu2_body(device const half* X, uint e, device const uchar* SG, device const uchar* BG,
                             device const uint2* WG, device const uint2* WU, device const uchar* SU, device const uchar* BU,
                             device half* Y, constant Q4DArgs& p, uint2 tg, ushort lane, ushort sgi, threadgroup float* part) {
    const uint pp = tg.y;
    const uint t = pp / uint(Q4G_TOPK);
    const uint blk = tg.x;
    const int K = Q4G_K, GS = Q4G_GS, SPLIT = Q4G_SPLIT, KS = K / SPLIT, GPR = K / GS;
    const int split = int(sgi) % SPLIT;
    const bool up = int(sgi) >= SPLIT;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cg = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ag = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cg)>, float>();
    for (short i = 0; i < 16; ++i) ag[i] = 0.0f;
    for (short i = 4; i < 8; ++i) ca[i] = 0.0h;
    const size_t wofs = ((size_t(e) * uint(Q4G_BLOCKS) + blk) * (uint(K) / 16u) + uint(split) * (uint(KS) / 16u)) * 32u + lane;
    const size_t sofs = ((size_t(e) * uint(Q4G_BLOCKS) + blk) * uint(GPR) + uint(split) * (uint(KS) / uint(GS))) * 32u;
    device const uint2* wg = (up ? WU : WG) + wofs;
    device const uchar* SS = up ? SU : SG;
    device const uchar* BB = up ? BU : BG;
    device const half* xs = X + size_t(t) * uint(K) + uint(fn) + uint(split) * uint(KS);
    for (int g = 0; g < KS / GS; ++g) {
        float4 sg0, sg1, bg0 = 0.0f, bg1 = 0.0f;
        if (MX) {
            sg0 = q4d_e8m0x4(*(device const uchar4*)(SS + sofs + g * 32 + fn));
            sg1 = q4d_e8m0x4(*(device const uchar4*)(SS + sofs + g * 32 + 16 + fn));
        } else {
            sg0 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)SS + sofs + g * 32 + fn)));
            sg1 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)SS + sofs + g * 32 + 16 + fn)));
            bg0 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)BB + sofs + g * 32 + fn)));
            bg1 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)BB + sofs + g * 32 + 16 + fn)));
        }
        for (short ts = 0; ts < GS / 16; ++ts) {
            const int ks = g * (GS / 16) + ts;
            if (fm == 0) {
                half4 a0 = *(device const half4*)(xs + ks * 16);
                for (short i = 0; i < 4; ++i) ca[i] = a0[i];
            } else {
                for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
            }
            q4d_moe_decode_cb<MX>(wg[ks * 32], sg0, sg1, bg0, bg1, &cg[0]);
            op.run(ca, cg, ag);
        }
    }
    if (fm == 0) {
        for (short j = 0; j < 4; ++j) {
            const uint c_lo = uint(fn) + uint(j), c_hi = c_lo + 16u;
            part[uint(split) * 64u + (up ? 32u : 0u) + c_lo] = ag[j];
            part[uint(split) * 64u + (up ? 32u : 0u) + c_hi] = ag[8 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float gv = part[lane], uv = part[32u + lane];
        for (int sp = 1; sp < SPLIT; ++sp) { gv += part[sp * 64u + lane]; uv += part[sp * 64u + 32u + lane]; }
        const float sil = gv / (1.0f + metal::exp(-gv));
        Y[size_t(pp) * uint(Q4G_N) + blk * 32u + lane] = half(sil * uv);
    }
}
[[kernel]] void k_q4d_moe_nax_gu2(
    device const half* X [[buffer(0)]],
    device const uint* IDS [[buffer(1)]],
    device const uint2* WG [[buffer(2)]],
    device const uchar* SG [[buffer(3)]],
    device const uchar* BG [[buffer(4)]],
    device const uint2* WU [[buffer(5)]],
    device const uchar* SU [[buffer(6)]],
    device const uchar* BU [[buffer(7)]],
    device half* Y [[buffer(8)]],
    constant Q4DArgs& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8 * 64];
    const uint e = IDS[tgid.y];
    if (Q4G_MXFP4) q4d_moe_gu2_body<true>(X, e, SG, BG, WG, WU, SU, BU, Y, p, tgid.xy, lane, sg, part);
    else q4d_moe_gu2_body<false>(X, e, SG, BG, WG, WU, SU, BU, Y, p, tgid.xy, lane, sg, part);
}

// MoE gate+up with the router top-k fused in: every threadgroup re-runs k_q4d_moe_topk_sh's code for its token on
// simdgroup 0 (same values), threadgroup (0, t * TOPK) writes IDS / WTS / SW for the down kernel
[[kernel]] void k_q4d_moe_nax_gu3(
    device const half* X [[buffer(0)]],
    device const float* RSH [[buffer(1)]],
    device const uint2* WG [[buffer(2)]],
    device const uchar* SG [[buffer(3)]],
    device const uchar* BG [[buffer(4)]],
    device const uint2* WU [[buffer(5)]],
    device const uchar* SU [[buffer(6)]],
    device const uchar* BU [[buffer(7)]],
    device half* Y [[buffer(8)]],
    constant Q4DArgs& p [[buffer(9)]],
    device uint* IDS [[buffer(10)]],
    device float* WTS [[buffer(11)]],
    device float* SWO [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8 * 64];
    threadgroup uint tids[16];
    const uint t = tgid.y / uint(Q4G_TOPK), slot = tgid.y % uint(Q4G_TOPK);
    if (sg == 0) q4d_topk_body(RSH, IDS, WTS, SWO, p, t, lane, tids, tgid.x == 0u && slot == 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tids[slot];
    if (Q4G_MXFP4) q4d_moe_gu2_body<true>(X, e, SG, BG, WG, WU, SU, BU, Y, p, tgid.xy, lane, sg, part);
    else q4d_moe_gu2_body<false>(X, e, SG, BG, WG, WU, SU, BU, Y, p, tgid.xy, lane, sg, part);
}

template <bool MX>
inline void q4d_moe_dn_body(device const half* ACT, device const uint* IDS, device const float* WTS, device const uint2* DW,
                            device const uchar* DS, device const uchar* DB, device const float* SH, device const float* SW,
                            device float* Y, constant Q4DArgs& p, uint2 tg, ushort lane, ushort sgi, threadgroup float* part) {
    const uint sg = sgi;
    const uint t = tg.y, blk = tg.x;
    const int K = Q4G_K, GS = Q4G_GS, TOPK = Q4G_TOPK;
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
        const size_t wofs = (size_t(e) * uint(Q4G_BLOCKS) + blk) * (uint(K) / 16u) * 32u + lane;
        const size_t sofs = (size_t(e) * uint(Q4G_BLOCKS) + blk) * (uint(K) / uint(GS)) * 32u;
        device const uint2* dw = DW + wofs;
        device const half* xs = ACT + (size_t(t) * uint(TOPK) + slot) * uint(K) + uint(fn);
        for (int g = 0; g < K / GS; ++g) {
            float4 s0, s1, b0 = 0.0f, b1 = 0.0f;
            if (MX) {
                s0 = q4d_e8m0x4(*(device const uchar4*)(DS + sofs + g * 32 + fn));
                s1 = q4d_e8m0x4(*(device const uchar4*)(DS + sofs + g * 32 + 16 + fn));
            } else {
                s0 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)DS + sofs + g * 32 + fn)));
                s1 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)DS + sofs + g * 32 + 16 + fn)));
                b0 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)DB + sofs + g * 32 + fn)));
                b1 = q4d_bf16x4(*((device const ushort4*)((device const ushort*)DB + sofs + g * 32 + 16 + fn)));
            }
            for (short ts = 0; ts < GS / 16; ++ts) {
                const int ks = g * (GS / 16) + ts;
                if (fm == 0) {
                    half4 a0 = *(device const half4*)(xs + ks * 16);
                    for (short i = 0; i < 4; ++i) ca[i] = a0[i];
                } else {
                    for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
                }
                q4d_moe_decode_cb<MX>(dw[ks * 32], s0, s1, b0, b1, &cb[0]);
                op.run(ca, cb, cc);
            }
        }
        if (fm == 0) {
            if (TOPK <= 8) {
                for (short j = 0; j < 4; ++j) { out_acc[j] = cc[j]; out_acc[4 + j] = cc[8 + j]; }
            } else {
                for (short j = 0; j < 4; ++j) {
                    out_acc[j] = fma(cc[j], wt, out_acc[j]);
                    out_acc[4 + j] = fma(cc[8 + j], wt, out_acc[4 + j]);
                }
            }
        }
    }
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
            for (uint s = 0u; s < uint(TOPK); ++s) total = fma(part[s * 32u + lane], WTS[size_t(t) * uint(TOPK) + s], total);
        } else {
            for (uint s = 0u; s < 8u; ++s) total += part[s * 32u + lane];
        }
        const float sw = Q4G_HAS_SW ? SW[t] : 1.0f;
        const size_t idx = size_t(t) * uint(Q4G_N) + blk * 32u + lane;
        Y[idx] = fma(SH[idx], sw, total);
    }
}
[[kernel]] void k_q4d_moe_nax_down_combine(
    device const half* ACT [[buffer(0)]],
    device const uint* IDS [[buffer(1)]],
    device const float* WTS [[buffer(2)]],
    device const uint2* DW [[buffer(3)]],
    device const uchar* DS [[buffer(4)]],
    device const uchar* DB [[buffer(5)]],
    device const float* SH [[buffer(6)]],
    device const float* SW [[buffer(7)]],
    device float* Y [[buffer(8)]],
    constant Q4DArgs& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8 * 32];
    if (Q4G_MXFP4) q4d_moe_dn_body<true>(ACT, IDS, WTS, DW, DS, DB, SH, SW, Y, p, tgid.xy, lane, sg, part);
    else q4d_moe_dn_body<false>(ACT, IDS, WTS, DW, DS, DB, SH, SW, Y, p, tgid.xy, lane, sg, part);
}

// Output HC mix as the MLX path: LOW16 = half(silu(LOWRAW / HC)) with MLX's sigmoid (unary_ops.h), then a port of
// nax_affine_hc_up_mix (tqllm_nax_hc_up_mix16, HC_DUAL 0): up(low) on the matrix unit, Y = mean_s(x_s * sigmoid)
[[kernel]] void k_q4d_out_low(
    device const float* LR [[buffer(0)]],
    device half* L16 [[buffer(1)]],
    constant Q4DArgs& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= uint(Q4G_M * Q4G_HC_LOW)) return;
    const float v = LR[i] / float(Q4G_HC);
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(v)));
    const float sg = (v < 0.0f) ? y : 1.0f - y;
    L16[i] = half(v * sg);
}
[[kernel]] void k_q4d_out_up_mix(
    device const ushort* W [[buffer(0)]],
    device const ushort* S [[buffer(1)]],
    device const ushort* Bz [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device const half* L [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    constant Q4DArgs& p [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]])
{
    const int N = Q4G_M, HC = Q4G_HC, H = Q4G_H, K = Q4G_HC_LOW, GS = Q4G_GS;
    const uint sg = sgi, tid = tid3.x;
    const uint j_blk = tgp.x;
    const uint blk = sg * (uint(H) / 32u) + j_blk;
    threadgroup half Lsh[16 * 512];
    threadgroup float sum_sh[8 * 16 * 32];
    const uint nload = uint(N) * (uint(K) / 4u);
    for (uint idx = tid; idx < nload; idx += uint(HC) * 32u)
        ((threadgroup half4*)Lsh)[idx] = ((device const half4*)L)[idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    device const uint2* wp = (device const uint2*)W + (size_t(blk) * (uint(K) / 16u)) * 32u + lane;
    device const ushort* sp = S + (size_t(blk) * (uint(K) / uint(GS))) * 32u;
    device const ushort* bp = Bz + (size_t(blk) * (uint(K) / uint(GS))) * 32u;
    for (int g = 0; g < K / GS; ++g) {
        const float4 s0 = Q4G_TQ4 ? float4(as_type<half4>(*(device const ushort4*)(sp + g * 32 + fn)))
                                : q4d_bf16x4(*(device const ushort4*)(sp + g * 32 + fn));
        const float4 s1 = Q4G_TQ4 ? float4(as_type<half4>(*(device const ushort4*)(sp + g * 32 + 16 + fn)))
                                : q4d_bf16x4(*(device const ushort4*)(sp + g * 32 + 16 + fn));
        const float4 b0 = (Q4G_TQ4 || Q4G_MXFP4) ? float4(0.0f) : q4d_bf16x4(*(device const ushort4*)(bp + g * 32 + fn));
        const float4 b1 = (Q4G_TQ4 || Q4G_MXFP4) ? float4(0.0f) : q4d_bf16x4(*(device const ushort4*)(bp + g * 32 + 16 + fn));
        for (short t = 0; t < GS / 16; ++t) {
            const int ks = g * (GS / 16) + t;
            const half4 a0 = fm < N ? *(threadgroup const half4*)(Lsh + fm * K + ks * 16 + fn) : half4(0.0h);
            const half4 a1 = (fm + 8) < N ? *(threadgroup const half4*)(Lsh + (fm + 8) * K + ks * 16 + fn) : half4(0.0h);
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            const uint2 w = wp[ks * 32];
            if (Q4G_MXFP4) {
                for (short i = 0; i < 8; ++i) {
                    cb[i] = half(float(Q4D_MXFP4[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
                    cb[8 + i] = half(float(Q4D_MXFP4[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
                }
            } else if (Q4G_TQ4) {
                for (short i = 0; i < 8; ++i) {
                    cb[i] = half(float(Q4D_TQ4N[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
                    cb[8 + i] = half(float(Q4D_TQ4N[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
                }
            } else {
                for (short pi = 0; pi < 4; ++pi) {
                    const uint l0 = (w.x >> (4 * pi)) & 0x000F000Fu, l1 = (w.y >> (4 * pi)) & 0x000F000Fu;
                    const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
                    const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
                    const half2 v0 = half2(fma(q0, float2(s0[pi]), float2(b0[pi])));
                    const half2 v1 = half2(fma(q1, float2(s1[pi]), float2(b1[pi])));
                    cb[pi] = v0.x; cb[pi + 4] = v0.y; cb[8 + pi] = v1.x; cb[12 + pi] = v1.y;
                }
            }
            op.run(ca, cb, cc);
        }
    }
    for (short i = 0; i < 16; ++i) {
        const short r = fm + ((i & 7) >> 2) * 8;
        if (r < N) {
            const uint col_l = uint(fn) + (uint(i) >> 3) * 16u + (uint(i) & 3u);
            const float xv = X[(size_t(r) * uint(HC) + sg) * uint(H) + j_blk * 32u + col_l];
            sum_sh[(sg * 16u + uint(r)) * 32u + col_l] = xv * (1.0f / (1.0f + metal::exp(-float(cc[i]))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < N; r += HC) {
        float tot = 0.0f;
        for (uint s2 = 0u; s2 < uint(HC); ++s2) tot += sum_sh[(s2 * 16u + uint(r)) * 32u + lane];
        const float outv = tot / float(HC);
        if (Q4G_OMODE == 1) ((device half*)Y)[size_t(r) * uint(H) + j_blk * 32u + lane] = half(outv);
        else ((device float*)Y)[size_t(r) * uint(H) + j_blk * 32u + lane] = outv;
    }
}

// 15. Fast BF16 buffer copy (for carrying DFlash features across PLE slice boundary)
[[kernel]] void k_q4d_copy_bf16(
    device const ushort4* SRC [[buffer(0)]],
    device ushort4* DST [[buffer(1)]],
    constant Q4DArgs& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    const uint n4 = (uint(Q4G_M) * uint(Q4G_DF_COLS)) >> 2;
    if (tid < n4) DST[tid] = SRC[tid];
}

// MoE on the FMA path (TQLLM_DEBUG=q4d_moe_fma; not bitwise vs the matrix-unit kernels): nax_colf's per-lane math
// on the expert's NAX-layout block (lane owns outputs fn..fn+3, fn+16..fn+19 at k = fm, fm + 8 of every 16), half
// inputs. q4d_moe_fma_blk returns the lane's 8 sums over [k0, k0 + KS) for one 32-output block, reduced over the
// lanes that share fn. W: block base + lane; SOFS: scale/bias element offset of the block's first group.
template <bool MX>
inline void q4d_moe_fma_blk(device const uint2* W, device const uchar* S, device const uchar* Bz, size_t SOFS,
                            device const half* xs, int KS, int GS, short fm, short fn, thread float* tot) {
    for (short j = 0; j < 8; ++j) tot[j] = 0.0f;
    for (int g = 0; g < KS / GS; ++g) {
        float4 s0, s1, b0 = 0.0f, b1 = 0.0f;
        if (MX) {
            s0 = q4d_e8m0x4(*(device const uchar4*)(S + SOFS + g * 32 + fn));
            s1 = q4d_e8m0x4(*(device const uchar4*)(S + SOFS + g * 32 + 16 + fn));
        } else {
            s0 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)S + SOFS + g * 32 + fn));
            s1 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)S + SOFS + g * 32 + 16 + fn));
            b0 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)Bz + SOFS + g * 32 + fn));
            b1 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)Bz + SOFS + g * 32 + 16 + fn));
        }
        float grp[8], xsum = 0.0f;
        for (short j = 0; j < 8; ++j) grp[j] = 0.0f;
        for (short t = 0; t < GS / 16; ++t) {
            const int ks = g * (GS / 16) + t;
            const uint2 w = W[ks * 32];
            const float x0 = float(xs[ks * 16 + fm]), x1 = float(xs[ks * 16 + fm + 8]);
            if (!MX) xsum += x0 + x1;
            for (short pi = 0; pi < 4; ++pi) {
                const uint q0 = (w.x >> (4 * pi)) & 15u, q1 = (w.x >> (16 + 4 * pi)) & 15u;
                const uint q2 = (w.y >> (4 * pi)) & 15u, q3 = (w.y >> (16 + 4 * pi)) & 15u;
                const float l0 = MX ? float(Q4D_MXFP4[q0]) : float(q0), l1 = MX ? float(Q4D_MXFP4[q1]) : float(q1);
                const float l2 = MX ? float(Q4D_MXFP4[q2]) : float(q2), l3 = MX ? float(Q4D_MXFP4[q3]) : float(q3);
                grp[pi] = metal::fma(l0, x0, metal::fma(l1, x1, grp[pi]));
                grp[4 + pi] = metal::fma(l2, x0, metal::fma(l3, x1, grp[4 + pi]));
            }
        }
        for (short pi = 0; pi < 4; ++pi) {
            tot[pi] = metal::fma(grp[pi], s0[pi], MX ? tot[pi] : metal::fma(xsum, b0[pi], tot[pi]));
            tot[4 + pi] = metal::fma(grp[4 + pi], s1[pi], MX ? tot[4 + pi] : metal::fma(xsum, b1[pi], tot[4 + pi]));
        }
    }
    float4 a = float4(tot[0], tot[1], tot[2], tot[3]), b = float4(tot[4], tot[5], tot[6], tot[7]);
    a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 16u);
    b += simd_shuffle_xor(b, 2u); b += simd_shuffle_xor(b, 4u); b += simd_shuffle_xor(b, 16u);
    for (short j = 0; j < 4; ++j) { tot[j] = a[j]; tot[4 + j] = b[j]; }
}
// gate+up with the top-k fused (as k_q4d_moe_nax_gu3): 2 * SPLIT simdgroups (gate slices, then up slices)
template <bool MX>
inline void q4d_moe_fgu_body(device const half* X, uint e, device const uchar* SG, device const uchar* BG,
                             device const uint2* WG, device const uint2* WU, device const uchar* SU, device const uchar* BU,
                             device half* Y, constant Q4DArgs& p, uint2 tg, ushort lane, ushort sgi, threadgroup float* part) {
    const uint pp = tg.y, t = pp / uint(Q4G_TOPK), blk = tg.x;
    const int K = Q4G_K, GS = Q4G_GS, SPLIT = Q4G_SPLIT, KS = K / SPLIT;
    const int split = int(sgi) % SPLIT;
    const bool up = int(sgi) >= SPLIT;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const size_t eb = size_t(e) * uint(Q4G_BLOCKS) + blk;
    device const uint2* w = (up ? WU : WG) + (eb * (uint(K) / 16u) + uint(split) * (uint(KS) / 16u)) * 32u + lane;
    const size_t sofs = (eb * uint(K / GS) + uint(split) * uint(KS / GS)) * 32u;
    float tot[8];
    q4d_moe_fma_blk<MX>(w, up ? SU : SG, up ? BU : BG, sofs, X + size_t(t) * uint(K) + uint(split) * uint(KS), KS, GS, fm, fn, tot);
    if (fm == 0) {
        threadgroup float* mp = part + (uint(split) * 2u + (up ? 1u : 0u)) * 32u + uint(fn);
        for (short j = 0; j < 4; ++j) { mp[j] = tot[j]; mp[16 + j] = tot[4 + j]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float gv = part[lane], uv = part[32u + lane];
        for (int sp = 1; sp < SPLIT; ++sp) { gv += part[sp * 64u + lane]; uv += part[sp * 64u + 32u + lane]; }
        Y[size_t(pp) * uint(Q4G_N) + blk * 32u + lane] = half((gv / (1.0f + metal::exp(-gv))) * uv);
    }
}
[[kernel]] void k_q4d_moe_fgu(
    device const half* X [[buffer(0)]],
    device const float* RSH [[buffer(1)]],
    device const uint2* WG [[buffer(2)]],
    device const uchar* SG [[buffer(3)]],
    device const uchar* BG [[buffer(4)]],
    device const uint2* WU [[buffer(5)]],
    device const uchar* SU [[buffer(6)]],
    device const uchar* BU [[buffer(7)]],
    device half* Y [[buffer(8)]],
    constant Q4DArgs& p [[buffer(9)]],
    device uint* IDS [[buffer(10)]],
    device float* WTS [[buffer(11)]],
    device float* SWO [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8 * 64];
    threadgroup uint tids[16];
    const uint t = tgid.y / uint(Q4G_TOPK), slot = tgid.y % uint(Q4G_TOPK);
    if (sg == 0) q4d_topk_body(RSH, IDS, WTS, SWO, p, t, lane, tids, tgid.x == 0u && slot == 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tids[slot];
    if (Q4G_MXFP4) q4d_moe_fgu_body<true>(X, e, SG, BG, WG, WU, SU, BU, Y, p, tgid.xy, lane, sg, part);
    else q4d_moe_fgu_body<false>(X, e, SG, BG, WG, WU, SU, BU, Y, p, tgid.xy, lane, sg, part);
}
// down + combine with the shared expert (as k_q4d_moe_nax_down_combine): one simdgroup per top-k slot (TOPK <= 8),
// slot sums weighted in slot order, then + shared * sw
template <bool MX>
inline void q4d_moe_fdn_body(device const half* ACT, device const uint* IDS, device const float* WTS, device const uint2* DW,
                             device const uchar* DS, device const uchar* DB, device const float* SH, device const float* SW,
                             device float* Y, constant Q4DArgs& p, uint2 tg, ushort lane, ushort sgi, threadgroup float* part) {
    const uint t = tg.y, blk = tg.x, slot = sgi;
    const int K = Q4G_K, GS = Q4G_GS, TOPK = Q4G_TOPK;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    if (int(slot) < TOPK) {
        const uint e = IDS[size_t(t) * uint(TOPK) + slot];
        const size_t eb = size_t(e) * uint(Q4G_BLOCKS) + blk;
        float tot[8];
        q4d_moe_fma_blk<MX>(DW + eb * (uint(K) / 16u) * 32u + lane, DS, DB, eb * uint(K / GS) * 32u,
                            ACT + (size_t(t) * uint(TOPK) + slot) * uint(K), K, GS, fm, fn, tot);
        if (fm == 0) {
            for (short j = 0; j < 4; ++j) { part[slot * 32u + uint(fn) + uint(j)] = tot[j]; part[slot * 32u + 16u + uint(fn) + uint(j)] = tot[4 + j]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < uint(TOPK); ++s) total = fma(part[s * 32u + lane], WTS[size_t(t) * uint(TOPK) + s], total);
        const float sw = Q4G_HAS_SW ? SW[t] : 1.0f;
        const size_t idx = size_t(t) * uint(Q4G_N) + blk * 32u + lane;
        Y[idx] = fma(SH[idx], sw, total);
    }
}
[[kernel]] void k_q4d_moe_fdn(
    device const half* ACT [[buffer(0)]],
    device const uint* IDS [[buffer(1)]],
    device const float* WTS [[buffer(2)]],
    device const uint2* DW [[buffer(3)]],
    device const uchar* DS [[buffer(4)]],
    device const uchar* DB [[buffer(5)]],
    device const float* SH [[buffer(6)]],
    device const float* SW [[buffer(7)]],
    device float* Y [[buffer(8)]],
    constant Q4DArgs& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8 * 32];
    if (Q4G_MXFP4) q4d_moe_fdn_body<true>(ACT, IDS, WTS, DW, DS, DB, SH, SW, Y, p, tgid.xy, lane, sg, part);
    else q4d_moe_fdn_body<false>(ACT, IDS, WTS, DW, DS, DB, SH, SW, Y, p, tgid.xy, lane, sg, part);
}
)METAL";
