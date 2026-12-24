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
inline void q4d_moe_decode_cb_h4(uint2 w, half4 s0, half4 s1, thread half* cb) {
    for (short i = 0; i < 8; ++i) {
        cb[i] = Q4D_MXFP4[(w.x >> (4 * i)) & 15u] * s0[i & 3];
        cb[8 + i] = Q4D_MXFP4[(w.y >> (4 * i)) & 15u] * s1[i & 3];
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

// Fused router top-k + unique-expert grouping for M2a grouped NAX MoE (2 <= M <= 16, E <= 256, TOPK <= 16).
// Single 256-thread TG: simdgroups compute per-token top-k (writing IDS/WTS/SW and TG ids_sh), then each thread e
// scans ids_sh[0..M*TOPK) and compacts unique active experts into UE/UC/UP/NU with zero argsort.
[[kernel]] void k_q4d_moe_topk_group(
    device const float* RSH [[buffer(0)]],
    device uint* IDS [[buffer(1)]],
    device float* WTS [[buffer(2)]],
    device float* SW [[buffer(3)]],
    device uint* UE [[buffer(4)]],
    device uint* UC [[buffer(5)]],
    device uint* UP [[buffer(6)]],
    device uint* NU [[buffer(7)]],
    constant Q4DArgs& p [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint ids_sh[16 * 16];
    threadgroup uint sg_sum[8];
    const uint M = uint(p.M), E = uint(Q4G_E), TOPK = uint(Q4G_TOPK);
    for (uint t = uint(sg); t < M; t += 8u) {
        q4d_topk_body(RSH, IDS, WTS, SW, p, t, lane, ids_sh + t * TOPK, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint P = M * TOPK;
    uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    if (tid < E) {
        for (uint idx = 0u; idx < P; ++idx) {
            if (ids_sh[idx] == tid) {
                if (idx < 32u) m0 |= 1u << idx;
                else if (idx < 64u) m1 |= 1u << (idx - 32u);
                else if (idx < 96u) m2 |= 1u << (idx - 64u);
                else m3 |= 1u << (idx - 96u);
            }
        }
    }
    const uint cnt = popcount(m0) + popcount(m1) + popcount(m2) + popcount(m3);
    const uint has = cnt > 0u ? 1u : 0u;
    const uint excl = simd_prefix_exclusive_sum(has);
    if (lane == 31u) sg_sum[sg] = excl + has;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint s = 0u; s < uint(sg); ++s) base += sg_sum[s];
    if (has) {
        const uint u = base + excl;
        UE[u] = tid;
        UC[u] = cnt;
        uint j = 0u;
        while (m0 && j < 16u) { UP[u * 16u + j++] = ctz(m0); m0 &= m0 - 1u; }
        while (m1 && j < 16u) { UP[u * 16u + j++] = 32u + ctz(m1); m1 &= m1 - 1u; }
        while (m2 && j < 16u) { UP[u * 16u + j++] = 64u + ctz(m2); m2 &= m2 - 1u; }
        while (m3 && j < 16u) { UP[u * 16u + j++] = 96u + ctz(m3); m3 &= m3 - 1u; }
    }
    if (tid == 255u) NU[0] = base + excl + has;
}

// Deduplicated NAX MoE gate+up+SiLU for 2 <= M <= 16: reads each unique expert weight once, zero staging barriers
// for ALL cnt = 1..16 (DIRECT16: each lane loads row0=fm and row1=fm+8 directly from L1/L2 cache).
template <bool MX, bool H4 = false>
inline void q4d_moe_grouped_gu_body(device const half* X, device const uint* UE, device const uint* UC,
                                    device const uint* UP, device const uint* NU,
                                    device const uint2* WG, device const uchar* SG, device const uchar* BG,
                                    device const uint2* WU, device const uchar* SU, device const uchar* BU,
                                    device half* ACT, constant Q4DArgs& p, uint2 tg, ushort lane, ushort sgi,
                                    threadgroup float (&res_sh)[3][16][32]) {
    const uint u = tg.x;
    if (u >= NU[0]) return;
    const uint e = UE[u], cnt = UC[u], blk = tg.y;
    const uint sp = uint(sgi) & 1u, is_up = uint(sgi) >> 1;
    const int K = Q4G_K, GS = Q4G_GS;
    const uint TOPK = uint(Q4G_TOPK);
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
    const size_t eb = size_t(e) * uint(Q4G_BLOCKS) + blk;
    device const uint2* Wp = (is_up ? WU : WG) + (eb * (uint(K) / 16u) + sp * ks_half) * 32u + lane;
    const size_t sofs = (eb * uint(K / GS) + sp * g_half) * 32u;
    device const uchar* Sp = (is_up ? SU : SG);
    device const uchar* Bp = (is_up ? BU : BG);

    const uint row0 = uint(fm), row1 = uint(fm) + 8u;
    const bool live0 = row0 < cnt, live1 = row1 < cnt;
    const uint p0 = live0 ? UP[u * 16u + row0] : 0u;
    const uint p1 = live1 ? UP[u * 16u + row1] : 0u;
    device const half* xs0 = X + size_t(p0 / TOPK) * uint(K) + sp * (uint(K) / 2u) + uint(fn);
    device const half* xs1 = X + size_t(p1 / TOPK) * uint(K) + sp * (uint(K) / 2u) + uint(fn);
    if (cnt <= 8u) {
        for (short i = 4; i < 8; ++i) ca[i] = 0.0h;
    }
    for (uint g = 0u; g < g_half; ++g) {
        float4 sc0, sc1, bi0 = 0.0f, bi1 = 0.0f;
        half4 hsc0 = half4(0.0h), hsc1 = half4(0.0h);
        if (MX) {
            sc0 = q4d_e8m0x4(*(device const uchar4*)(Sp + sofs + g * 32u + uint(fn)));
            sc1 = q4d_e8m0x4(*(device const uchar4*)(Sp + sofs + g * 32u + 16u + uint(fn)));
            if (H4) { hsc0 = half4(sc0); hsc1 = half4(sc1); }
        } else {
            sc0 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)Sp + sofs + g * 32u + uint(fn)));
            sc1 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)Sp + sofs + g * 32u + 16u + uint(fn)));
            bi0 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)Bp + sofs + g * 32u + uint(fn)));
            bi1 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)Bp + sofs + g * 32u + 16u + uint(fn)));
        }
        for (short ts = 0; ts < GS / 16; ++ts) {
            const int ks = int(g) * (GS / 16) + ts;
            if (live0) {
                const half4 a0 = *(device const half4*)(xs0 + ks * 16);
                for (short i = 0; i < 4; ++i) ca[i] = a0[i];
            } else {
                for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
            }
            if (cnt > 8u) {
                if (live1) {
                    const half4 a1 = *(device const half4*)(xs1 + ks * 16);
                    for (short i = 0; i < 4; ++i) ca[4 + i] = a1[i];
                } else {
                    for (short i = 0; i < 4; ++i) ca[4 + i] = 0.0h;
                }
            }
            if (MX && H4) q4d_moe_decode_cb_h4(Wp[ks * 32], hsc0, hsc1, &cb[0]);
            else q4d_moe_decode_cb<MX>(Wp[ks * 32], sc0, sc1, bi0, bi1, &cb[0]);
            op.run(ca, cb, cc);
        }
    }
    if (sgi != 0u) {
        const uint slot = uint(sgi) - 1u;
        if (live0) {
            *(threadgroup float4*)(&res_sh[slot][row0][uint(fn)]) = float4(cc[0], cc[1], cc[2], cc[3]);
            *(threadgroup float4*)(&res_sh[slot][row0][16u + uint(fn)]) = float4(cc[8], cc[9], cc[10], cc[11]);
        }
        if (live1) {
            *(threadgroup float4*)(&res_sh[slot][row1][uint(fn)]) = float4(cc[4], cc[5], cc[6], cc[7]);
            *(threadgroup float4*)(&res_sh[slot][row1][16u + uint(fn)]) = float4(cc[12], cc[13], cc[14], cc[15]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        if (live0) {
            const float4 g0 = float4(cc[0], cc[1], cc[2], cc[3]) + *(threadgroup const float4*)(&res_sh[0][row0][uint(fn)]);
            const float4 g1 = float4(cc[8], cc[9], cc[10], cc[11]) + *(threadgroup const float4*)(&res_sh[0][row0][16u + uint(fn)]);
            const float4 u0 = *(threadgroup const float4*)(&res_sh[1][row0][uint(fn)]) + *(threadgroup const float4*)(&res_sh[2][row0][uint(fn)]);
            const float4 u1 = *(threadgroup const float4*)(&res_sh[1][row0][16u + uint(fn)]) + *(threadgroup const float4*)(&res_sh[2][row0][16u + uint(fn)]);
            const size_t a0 = size_t(p0) * uint(Q4G_N) + blk * 32u + uint(fn);
            *(device half4*)(ACT + a0) = half4((g0 / (1.0f + metal::exp(-g0))) * u0);
            *(device half4*)(ACT + a0 + 16u) = half4((g1 / (1.0f + metal::exp(-g1))) * u1);
        }
        if (live1) {
            const float4 g0 = float4(cc[4], cc[5], cc[6], cc[7]) + *(threadgroup const float4*)(&res_sh[0][row1][uint(fn)]);
            const float4 g1 = float4(cc[12], cc[13], cc[14], cc[15]) + *(threadgroup const float4*)(&res_sh[0][row1][16u + uint(fn)]);
            const float4 u0 = *(threadgroup const float4*)(&res_sh[1][row1][uint(fn)]) + *(threadgroup const float4*)(&res_sh[2][row1][uint(fn)]);
            const float4 u1 = *(threadgroup const float4*)(&res_sh[1][row1][16u + uint(fn)]) + *(threadgroup const float4*)(&res_sh[2][row1][16u + uint(fn)]);
            const size_t a1 = size_t(p1) * uint(Q4G_N) + blk * 32u + uint(fn);
            *(device half4*)(ACT + a1) = half4((g0 / (1.0f + metal::exp(-g0))) * u0);
            *(device half4*)(ACT + a1 + 16u) = half4((g1 / (1.0f + metal::exp(-g1))) * u1);
        }
    }
}

[[kernel]] void k_q4d_moe_grouped_gu(
    device const half* X [[buffer(0)]],
    device const uint* UE [[buffer(1)]],
    device const uint* UC [[buffer(2)]],
    device const uint* UP [[buffer(3)]],
    device const uint* NU [[buffer(4)]],
    device const uint2* WG [[buffer(5)]],
    device const uchar* SG [[buffer(6)]],
    device const uchar* BG [[buffer(7)]],
    device const uint2* WU [[buffer(8)]],
    device const uchar* SU [[buffer(9)]],
    device const uchar* BU [[buffer(10)]],
    device half* ACT [[buffer(11)]],
    constant Q4DArgs& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float res_sh[3][16][32];
    if (Q4G_MXFP4 == 2) q4d_moe_grouped_gu_body<true, true>(X, UE, UC, UP, NU, WG, SG, BG, WU, SU, BU, ACT, p, tgid.xy, lane, sg, res_sh);
    else if (Q4G_MXFP4) q4d_moe_grouped_gu_body<true, false>(X, UE, UC, UP, NU, WG, SG, BG, WU, SU, BU, ACT, p, tgid.xy, lane, sg, res_sh);
    else q4d_moe_grouped_gu_body<false, false>(X, UE, UC, UP, NU, WG, SG, BG, WU, SU, BU, ACT, p, tgid.xy, lane, sg, res_sh);
}

// Deduplicated NAX MoE down for 2 <= M <= 16: zero staging barriers for ALL cnt = 1..16 (DIRECT16).
template <bool MX, bool H4 = false>
inline void q4d_moe_grouped_dn_body(device const half* ACT, device const uint* UE, device const uint* UC,
                                    device const uint* UP, device const uint* NU,
                                    device const uint2* DW, device const uchar* DS, device const uchar* DB,
                                    device float* DN, constant Q4DArgs& p, uint2 tg, ushort lane, ushort sgi) {
    const uint u = tg.x;
    if (u >= NU[0]) return;
    const uint e = UE[u], cnt = UC[u];
    const uint blk = tg.y * 4u + uint(sgi);
    const int K = Q4G_K, GS = Q4G_GS;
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

    const size_t eb = size_t(e) * uint(Q4G_BLOCKS) + blk;
    device const uint2* Wp = DW + (eb * (uint(K) / 16u)) * 32u + lane;
    const size_t sofs = (eb * uint(K / GS)) * 32u;

    const uint row0 = uint(fm), row1 = uint(fm) + 8u;
    const bool live0 = row0 < cnt, live1 = row1 < cnt;
    const uint p0 = live0 ? UP[u * 16u + row0] : 0u;
    const uint p1 = live1 ? UP[u * 16u + row1] : 0u;
    device const half* xs0 = ACT + size_t(p0) * uint(K) + uint(fn);
    device const half* xs1 = ACT + size_t(p1) * uint(K) + uint(fn);
    if (cnt <= 8u) {
        for (short i = 4; i < 8; ++i) ca[i] = 0.0h;
    }
    for (int g = 0; g < K / GS; ++g) {
        float4 sc0, sc1, bi0 = 0.0f, bi1 = 0.0f;
        half4 hsc0 = half4(0.0h), hsc1 = half4(0.0h);
        if (MX) {
            sc0 = q4d_e8m0x4(*(device const uchar4*)(DS + sofs + uint(g) * 32u + uint(fn)));
            sc1 = q4d_e8m0x4(*(device const uchar4*)(DS + sofs + uint(g) * 32u + 16u + uint(fn)));
            if (H4) { hsc0 = half4(sc0); hsc1 = half4(sc1); }
        } else {
            sc0 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)DS + sofs + uint(g) * 32u + uint(fn)));
            sc1 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)DS + sofs + uint(g) * 32u + 16u + uint(fn)));
            bi0 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)DB + sofs + uint(g) * 32u + uint(fn)));
            bi1 = q4d_bf16x4(*(device const ushort4*)((device const ushort*)DB + sofs + uint(g) * 32u + 16u + uint(fn)));
        }
        for (short ts = 0; ts < GS / 16; ++ts) {
            const int ks = g * (GS / 16) + ts;
            if (live0) {
                const half4 a0 = *(device const half4*)(xs0 + ks * 16);
                for (short i = 0; i < 4; ++i) ca[i] = a0[i];
            } else {
                for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
            }
            if (cnt > 8u) {
                if (live1) {
                    const half4 a1 = *(device const half4*)(xs1 + ks * 16);
                    for (short i = 0; i < 4; ++i) ca[4 + i] = a1[i];
                } else {
                    for (short i = 0; i < 4; ++i) ca[4 + i] = 0.0h;
                }
            }
            if (MX && H4) q4d_moe_decode_cb_h4(Wp[ks * 32], hsc0, hsc1, &cb[0]);
            else q4d_moe_decode_cb<MX>(Wp[ks * 32], sc0, sc1, bi0, bi1, &cb[0]);
            op.run(ca, cb, cc);
        }
    }
    const uint c0 = blk * 32u + uint(fn);
    if (live0) {
        *(device float4*)(DN + size_t(p0) * uint(Q4G_N) + c0) = float4(cc[0], cc[1], cc[2], cc[3]);
        *(device float4*)(DN + size_t(p0) * uint(Q4G_N) + c0 + 16u) = float4(cc[8], cc[9], cc[10], cc[11]);
    }
    if (live1) {
        *(device float4*)(DN + size_t(p1) * uint(Q4G_N) + c0) = float4(cc[4], cc[5], cc[6], cc[7]);
        *(device float4*)(DN + size_t(p1) * uint(Q4G_N) + c0 + 16u) = float4(cc[12], cc[13], cc[14], cc[15]);
    }
}

[[kernel]] void k_q4d_moe_grouped_dn(
    device const half* ACT [[buffer(0)]],
    device const uint* UE [[buffer(1)]],
    device const uint* UC [[buffer(2)]],
    device const uint* UP [[buffer(3)]],
    device const uint* NU [[buffer(4)]],
    device const uint2* DW [[buffer(5)]],
    device const uchar* DS [[buffer(6)]],
    device const uchar* DB [[buffer(7)]],
    device float* DN [[buffer(8)]],
    constant Q4DArgs& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (Q4G_MXFP4 == 2) q4d_moe_grouped_dn_body<true, true>(ACT, UE, UC, UP, NU, DW, DS, DB, DN, p, tgid.xy, lane, sg);
    else if (Q4G_MXFP4) q4d_moe_grouped_dn_body<true, false>(ACT, UE, UC, UP, NU, DW, DS, DB, DN, p, tgid.xy, lane, sg);
    else q4d_moe_grouped_dn_body<false, false>(ACT, UE, UC, UP, NU, DW, DS, DB, DN, p, tgid.xy, lane, sg);
}

[[kernel]] void k_q4d_moe_grouped_combine(
    device const float* DN [[buffer(0)]],
    device const float* WTS [[buffer(1)]],
    device const float* SH [[buffer(2)]],
    device const float* SW [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant Q4DArgs& p [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    const uint o4 = uint(Q4G_N) / 4u;
    if (i >= uint(p.M) * o4) return;
    const uint t = i / o4, j4 = i % o4;
    float4 acc = float4(0.0f);
    for (uint slot = 0u; slot < uint(Q4G_TOPK); ++slot) {
        const uint pp = t * uint(Q4G_TOPK) + slot;
        acc = fma(((device const float4*)DN)[size_t(pp) * o4 + j4], float4(WTS[pp]), acc);
    }
    const float sw = Q4G_HAS_SW ? SW[t] : 1.0f;
    ((device float4*)Y)[i] = fma(((device const float4*)SH)[i], float4(sw), acc);
}

// NAX matmul2d(16, 32, 16) dense projection for 2 <= M <= 16 (uses Q4F_K..Q4F_RM function constants,
// Q4F_RM = 8 for M <= 8 or 16 for M <= 16). Reads each weight matrix ONCE for all M rows (vs k_q4d_nax_colf
// FMA reading weights ceil(M/4) times). Supports XMODE 0(F32), 1(F16), 2(BF16), 3(fused SwiGLU from [M, 2K] F16).
inline half4 q4d_nax_m16_x4(device const uchar* X, uint row, uint col, uint K, int XMODE) {
    if (XMODE == 1) return *(device const half4*)((device const half*)X + size_t(row) * K + col);
    if (XMODE == 2) {
        const ushort4 u = *(device const ushort4*)((device const ushort*)X + size_t(row) * K + col);
        return half4(float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                            as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16)));
    }
    if (XMODE == 3) {
        const size_t base = size_t(row) * (2u * K) + col;
        const float4 g = float4(*(device const half4*)((device const half*)X + base));
        const float4 u = float4(*(device const half4*)((device const half*)X + base + K));
        return half4((g / (1.0f + metal::exp(-g))) * u);
    }
    return half4(*(device const float4*)((device const float*)X + size_t(row) * K + col));
}

[[kernel]] void k_q4d_nax_m16(
    device const uint2* W [[buffer(0)]],
    device const ushort* S [[buffer(1)]],
    device const ushort* Bz [[buffer(2)]],
    device const uchar* X [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant Q4DArgs& p [[buffer(5)]],
    threadgroup float* part [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const int K = Q4F_K, N = Q4F_N, GS = Q4F_GS, SPLIT = Q4F_SPLIT, XMODE = Q4F_XMODE, OMODE = Q4F_OMODE;
    const int MR = Q4F_RM;
    const bool TQ4 = Q4F_TQ4 != 0, MXFP4 = Q4F_MXFP4 != 0, H4 = (Q4F_MXFP4 == 2 || Q4F_MXFP4 == 4), U8S = Q4F_MXFP4 >= 3;
    const int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = uint(sg) / uint(SPLIT);
    const int split = int(uint(sg) % uint(SPLIT));
    const uint blk = tgid.x * uint(BPT) + local;
    const bool valid_blk = blk < uint(N / 32);
    const int rows = min(int(p.M), MR);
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
    if (MR == 8) {
        for (short i = 4; i < 8; ++i) ca[i] = 0.0h;
    }

    const device uint2* wp = W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const device ushort* sp = S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device uchar* sp8 = (const device uchar*)S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device ushort* bp = Bz + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const uint col_base = uint(split * KS) + uint(fn);
    if (valid_blk) {
        for (int g = 0; g < KS / GS; ++g) {
            const float4 s0 = U8S ? as_type<float4>(uint4(*(const device uchar4*)(sp8 + g * 32 + fn)) << 23)
                                  : (TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn)))
                                         : q4d_bf16x4(*(const device ushort4*)(sp + g * 32 + fn)));
            const float4 s1 = U8S ? as_type<float4>(uint4(*(const device uchar4*)(sp8 + g * 32 + 16 + fn)) << 23)
                                  : (TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn)))
                                         : q4d_bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn)));
            const float4 b0 = (TQ4 || MXFP4) ? float4(0.0f) : q4d_bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
            const float4 b1 = (TQ4 || MXFP4) ? float4(0.0f) : q4d_bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
            const half4 hs0 = H4 ? half4(s0) : half4(0.0h), hs1 = H4 ? half4(s1) : half4(0.0h);
            for (short t = 0; t < GS / 16; ++t) {
                const int ks = g * (GS / 16) + t;
                const uint xc = col_base + uint(ks * 16);
                const half4 a0 = fm < rows ? q4d_nax_m16_x4(X, uint(fm), xc, uint(K), XMODE) : half4(0.0h);
                for (short i = 0; i < 4; ++i) ca[i] = a0[i];
                if (MR > 8) {
                    const half4 a1 = (fm + 8) < rows ? q4d_nax_m16_x4(X, uint(fm + 8), xc, uint(K), XMODE) : half4(0.0h);
                    for (short i = 0; i < 4; ++i) ca[4 + i] = a1[i];
                }
                const uint2 w = wp[ks * 32];
                if (H4) {
                    q4d_moe_decode_cb_h4(w, hs0, hs1, &cb[0]);
                } else if (MXFP4) {
                    for (short i = 0; i < 8; ++i) {
                        cb[i] = half(float(Q4D_MXFP4[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
                        cb[8 + i] = half(float(Q4D_MXFP4[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
                    }
                } else if (TQ4) {
                    for (short i = 0; i < 8; ++i) {
                        cb[i] = half(float(Q4D_TQ4N[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
                        cb[8 + i] = half(float(Q4D_TQ4N[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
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
                op.run(ca, cb, cc);
            }
        }
    }
    if (SPLIT > 1) {
        if (valid_blk && split != 0) {
            threadgroup float* mine = part + ((local * uint(SPLIT - 1) + uint(split - 1)) * 32u + lane) * uint(MR);
            for (short i = 0; i < (MR == 8 ? 8 : 16); ++i)
                mine[i] = cc[MR == 8 && i >= 4 ? i + 4 : i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (split != 0 || !valid_blk) return;
        for (int sp_i = 1; sp_i < SPLIT; ++sp_i) {
            const threadgroup float* other = part + ((local * uint(SPLIT - 1) + uint(sp_i - 1)) * 32u + lane) * uint(MR);
            for (short i = 0; i < (MR == 8 ? 8 : 16); ++i) {
                const short j = MR == 8 && i >= 4 ? i + 4 : i;
                cc[j] = cc[j] + other[i];
            }
        }
    } else if (!valid_blk) {
        return;
    }
    const uint col0 = blk * 32u + uint(fn);
    if (fm < rows) {
        const size_t oi0 = size_t(fm) * uint(N) + col0;
        if (OMODE == 1) {
            *(device half4*)((device half*)Y + oi0) = half4(cc[0], cc[1], cc[2], cc[3]);
            *(device half4*)((device half*)Y + oi0 + 16u) = half4(cc[8], cc[9], cc[10], cc[11]);
        } else if (OMODE == 2) {
            *(device ushort4*)((device ushort*)Y + oi0) = ushort4(
                as_type<ushort>(bfloat16_t(cc[0])), as_type<ushort>(bfloat16_t(cc[1])),
                as_type<ushort>(bfloat16_t(cc[2])), as_type<ushort>(bfloat16_t(cc[3])));
            *(device ushort4*)((device ushort*)Y + oi0 + 16u) = ushort4(
                as_type<ushort>(bfloat16_t(cc[8])), as_type<ushort>(bfloat16_t(cc[9])),
                as_type<ushort>(bfloat16_t(cc[10])), as_type<ushort>(bfloat16_t(cc[11])));
        } else {
            *(device float4*)((device float*)Y + oi0) = float4(cc[0], cc[1], cc[2], cc[3]);
            *(device float4*)((device float*)Y + oi0 + 16u) = float4(cc[8], cc[9], cc[10], cc[11]);
        }
    }
    if (MR > 8 && (fm + 8) < rows) {
        const size_t oi1 = size_t(fm + 8) * uint(N) + col0;
        if (OMODE == 1) {
            *(device half4*)((device half*)Y + oi1) = half4(cc[4], cc[5], cc[6], cc[7]);
            *(device half4*)((device half*)Y + oi1 + 16u) = half4(cc[12], cc[13], cc[14], cc[15]);
        } else if (OMODE == 2) {
            *(device ushort4*)((device ushort*)Y + oi1) = ushort4(
                as_type<ushort>(bfloat16_t(cc[4])), as_type<ushort>(bfloat16_t(cc[5])),
                as_type<ushort>(bfloat16_t(cc[6])), as_type<ushort>(bfloat16_t(cc[7])));
            *(device ushort4*)((device ushort*)Y + oi1 + 16u) = ushort4(
                as_type<ushort>(bfloat16_t(cc[12])), as_type<ushort>(bfloat16_t(cc[13])),
                as_type<ushort>(bfloat16_t(cc[14])), as_type<ushort>(bfloat16_t(cc[15])));
        } else {
            *(device float4*)((device float*)Y + oi1) = float4(cc[4], cc[5], cc[6], cc[7]);
            *(device float4*)((device float*)Y + oi1 + 16u) = float4(cc[12], cc[13], cc[14], cc[15]);
        }
    }
}

// Grid split-K NAX HC down+inject for 2 <= M <= 16 (Q4G_OMODE = GSPLIT, Q4G_SPLIT = TSPLIT, Q4G_WMODE = MR 8|16).
// Stage 1: grid = {blocks, GSPLIT, 1}, tg = {32 * TSPLIT, 1, 1} -> 72 TGs across 20 cores for Qwen4 [288, 8192].
[[kernel]] void k_q4d_hc_di_part(
    device const uint2* W [[buffer(0)]],
    device const ushort* S [[buffer(1)]],
    device const ushort* Bz [[buffer(2)]],
    device const half* X [[buffer(3)]],
    device float* PART [[buffer(4)]],
    constant Q4DArgs& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const int K = Q4G_K, N = Q4G_N, GS = Q4G_GS, SPLIT = Q4G_SPLIT, GSPLIT = Q4G_OMODE, MR = Q4G_WMODE;
    const bool TQ4 = Q4G_TQ4 != 0, MXFP4 = Q4G_MXFP4 != 0, H4 = (Q4G_MXFP4 == 2 || Q4G_MXFP4 == 4), U8S = Q4G_MXFP4 >= 3;
    const int KS = K / (GSPLIT * SPLIT);
    const uint blk = tgid.x, gs = tgid.y;
    const int split = int(gs * uint(SPLIT) + uint(sg));
    const int rows = min(int(p.M), MR);
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    threadgroup float part[3 * 32 * 16];  // SPLIT <= 4, MR <= 16 -> 6 KB max

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    if (MR == 8) {
        for (short i = 4; i < 8; ++i) ca[i] = 0.0h;
    }

    const device uint2* wp = W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const device ushort* sp = S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device uchar* sp8 = (const device uchar*)S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device ushort* bp = Bz + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const size_t xbase = (size_t)fm * uint(K) + uint(fn) + uint(split * KS);
    for (int g = 0; g < KS / GS; ++g) {
        const float4 s0 = U8S ? as_type<float4>(uint4(*(const device uchar4*)(sp8 + g * 32 + fn)) << 23)
                              : (TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn)))
                                     : q4d_bf16x4(*(const device ushort4*)(sp + g * 32 + fn)));
        const float4 s1 = U8S ? as_type<float4>(uint4(*(const device uchar4*)(sp8 + g * 32 + 16 + fn)) << 23)
                              : (TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn)))
                                     : q4d_bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn)));
        const float4 b0 = (TQ4 || MXFP4) ? float4(0.0f) : q4d_bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
        const float4 b1 = (TQ4 || MXFP4) ? float4(0.0f) : q4d_bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
        const half4 hs0 = H4 ? half4(s0) : half4(0.0h), hs1 = H4 ? half4(s1) : half4(0.0h);
        for (short t = 0; t < GS / 16; ++t) {
            const int ks = g * (GS / 16) + t;
            const half4 a0 = fm < rows ? *(const device half4*)(X + xbase + ks * 16) : half4(0.0h);
            for (short i = 0; i < 4; ++i) ca[i] = a0[i];
            if (MR > 8) {
                const half4 a1 = (fm + 8) < rows ? *(const device half4*)(X + xbase + 8 * K + ks * 16) : half4(0.0h);
                for (short i = 0; i < 4; ++i) ca[4 + i] = a1[i];
            }
            const uint2 w = wp[ks * 32];
            if (MXFP4 && H4) {
                q4d_moe_decode_cb_h4(w, hs0, hs1, &cb[0]);
            } else if (MXFP4) {
                for (short i = 0; i < 8; ++i) {
                    cb[i] = half(float(Q4D_MXFP4[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
                    cb[8 + i] = half(float(Q4D_MXFP4[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
                }
            } else if (TQ4) {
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
    if (SPLIT > 1) {
        if (sg != 0u) {
            threadgroup float* mine = part + ((uint(sg - 1u) * 32u + lane) * uint(MR));
            for (short i = 0; i < (MR == 8 ? 8 : 16); ++i) mine[i] = cc[MR == 8 && i >= 4 ? i + 4 : i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        for (int sp_i = 1; sp_i < SPLIT; ++sp_i) {
            const threadgroup float* other = part + ((uint(sp_i - 1) * 32u + lane) * uint(MR));
            for (short i = 0; i < (MR == 8 ? 8 : 16); ++i) {
                const short j = MR == 8 && i >= 4 ? i + 4 : i;
                cc[j] = cc[j] + other[i];
            }
        }
    }
    const uint col0 = blk * 32u + uint(fn);
    const size_t gs_base = size_t(gs) * size_t(rows) * uint(N);
    for (short i = 0; i < (MR == 8 ? 8 : 16); ++i) {
        const short j = MR == 8 && i >= 4 ? i + 4 : i;
        const short r = fm + ((j & 7) >> 2) * 8;
        const uint c = col0 + (uint(j) >> 3) * 16u + (uint(j) & 3u);
        if (r < rows) PART[gs_base + size_t(r) * uint(N) + c] = float(cc[j]);
    }
}

// Fast parallel PART -> low16 [M, HC_LOW] + INJ [M, HC] reduction (grid = {blocks, M, 1}, tg = 32).
[[kernel]] void k_q4d_hc_di_red16(
    device const float* PART [[buffer(0)]],
    device half* LOW16 [[buffer(1)]],
    device float* INJ [[buffer(2)]],
    constant Q4DArgs& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint c = gid.x, r = gid.y;
    const uint N = uint(Q4G_N), K = uint(Q4G_HC_LOW), HC = uint(Q4G_HC), GSPLIT = uint(Q4G_OMODE);
    const uint rows = uint(p.M);
    if (r >= rows || c >= K + HC) return;
    float v = 0.0f;
    for (uint gs = 0u; gs < GSPLIT; ++gs) v += PART[(size_t(gs) * size_t(rows) + size_t(r)) * N + c];
    if (c < K) {
        const float u = v / float(HC);
        LOW16[size_t(r) * K + c] = half(u / (1.0f + metal::exp(-u)));
    } else {
        INJ[size_t(r) * HC + (c - K)] = v;
    }
}

// NAX HC up_mix reading L1-resident low16 [M, HC_LOW] (0 redundant PART reads, 0 redundant exp(-u) ops).
[[kernel]] void k_q4d_hc_up_mix_nax(
    device const ushort* W [[buffer(0)]],
    device const ushort* S [[buffer(1)]],
    device const ushort* Bz [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device const half* LOW16 [[buffer(4)]],
    device float* Y32 [[buffer(5)]],
    device half* Y16 [[buffer(6)]],
    device bfloat16_t* DF [[buffer(7)]],
    constant Q4DArgs& p [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]])
{
    const int N = int(p.M), HC = Q4G_HC, H = Q4G_H, K = Q4G_HC_LOW, GS = Q4G_GS, MR = Q4G_WMODE;
    const uint sg = sgi, tid = tid3.x, j_blk = tgp.x;
    const uint blk = sg * (uint(H) / 32u) + j_blk;
    threadgroup union {
        half Lsh[16 * 256];
        float sum_sh[4 * 16 * 32];
    } sh;
    const uint n4 = (uint(N) * uint(K)) >> 2;
    for (uint i4 = tid; i4 < n4; i4 += uint(HC) * 32u)
        ((threadgroup half4*)sh.Lsh)[i4] = ((device const half4*)LOW16)[i4];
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
    if (MR == 8) { for (short i = 4; i < 8; ++i) ca[i] = 0.0h; }
    const bool H4 = (Q4G_MXFP4 == 2 || Q4G_MXFP4 == 4), U8S = Q4G_MXFP4 >= 3;
    device const uint2* wp = (device const uint2*)W + (size_t(blk) * (uint(K) / 16u)) * 32u + lane;
    device const ushort* sp = S + (size_t(blk) * (uint(K) / uint(GS))) * 32u;
    device const uchar* sp8 = (device const uchar*)S + (size_t(blk) * (uint(K) / uint(GS))) * 32u;
    device const ushort* bp = Bz + (size_t(blk) * (uint(K) / uint(GS))) * 32u;
    for (int g = 0; g < K / GS; ++g) {
        const float4 s0 = U8S ? as_type<float4>(uint4(*(device const uchar4*)(sp8 + g * 32 + fn)) << 23)
                              : (Q4G_TQ4 ? float4(as_type<half4>(*(device const ushort4*)(sp + g * 32 + fn)))
                                         : q4d_bf16x4(*(device const ushort4*)(sp + g * 32 + fn)));
        const float4 s1 = U8S ? as_type<float4>(uint4(*(device const uchar4*)(sp8 + g * 32 + 16 + fn)) << 23)
                              : (Q4G_TQ4 ? float4(as_type<half4>(*(device const ushort4*)(sp + g * 32 + 16 + fn)))
                                         : q4d_bf16x4(*(device const ushort4*)(sp + g * 32 + 16 + fn)));
        const float4 b0 = (Q4G_TQ4 || Q4G_MXFP4) ? float4(0.0f) : q4d_bf16x4(*(device const ushort4*)(bp + g * 32 + fn));
        const float4 b1 = (Q4G_TQ4 || Q4G_MXFP4) ? float4(0.0f) : q4d_bf16x4(*(device const ushort4*)(bp + g * 32 + 16 + fn));
        const half4 hs0 = H4 ? half4(s0) : half4(0.0h), hs1 = H4 ? half4(s1) : half4(0.0h);
        for (short t = 0; t < GS / 16; ++t) {
            const int ks = g * (GS / 16) + t;
            const half4 a0 = fm < N ? *(threadgroup const half4*)(sh.Lsh + fm * K + ks * 16 + fn) : half4(0.0h);
            for (short i = 0; i < 4; ++i) ca[i] = a0[i];
            if (MR > 8) {
                const half4 a1 = (fm + 8) < N ? *(threadgroup const half4*)(sh.Lsh + (fm + 8) * K + ks * 16 + fn) : half4(0.0h);
                for (short i = 0; i < 4; ++i) ca[4 + i] = a1[i];
            }
            const uint2 w = wp[ks * 32];
            if (Q4G_MXFP4 && H4) {
                q4d_moe_decode_cb_h4(w, hs0, hs1, &cb[0]);
            } else if (Q4G_MXFP4) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (fm < N) {
        const size_t xrow = (size_t(fm) * uint(HC) + sg) * uint(H) + j_blk * 32u;
        const float4 x0 = *(device const float4*)(X + xrow + uint(fn));
        const float4 x1 = *(device const float4*)(X + xrow + uint(fn) + 16u);
        threadgroup float* dst = sh.sum_sh + (sg * uint(N) + uint(fm)) * 32u + uint(fn);
        for (short k = 0; k < 4; ++k) {
            dst[k] = x0[k] * (1.0f / (1.0f + metal::exp(-float(cc[k]))));
            dst[16 + k] = x1[k] * (1.0f / (1.0f + metal::exp(-float(cc[8 + k]))));
        }
    }
    if (MR > 8 && (fm + 8) < N) {
        const size_t xrow = (size_t(fm + 8) * uint(HC) + sg) * uint(H) + j_blk * 32u;
        const float4 x0 = *(device const float4*)(X + xrow + uint(fn));
        const float4 x1 = *(device const float4*)(X + xrow + uint(fn) + 16u);
        threadgroup float* dst = sh.sum_sh + (sg * uint(N) + uint(fm + 8)) * 32u + uint(fn);
        for (short k = 0; k < 4; ++k) {
            dst[k] = x0[k] * (1.0f / (1.0f + metal::exp(-float(cc[4 + k]))));
            dst[16 + k] = x1[k] * (1.0f / (1.0f + metal::exp(-float(cc[12 + k]))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = j_blk * 32u + lane;
    for (int r = int(sg); r < N; r += HC) {
        float tot = 0.0f;
        for (uint s = 0u; s < uint(HC); ++s) tot += sh.sum_sh[(s * uint(N) + uint(r)) * 32u + lane];
        const float outv = tot / float(HC);
        Y32[size_t(r) * uint(H) + col] = outv;
        Y16[size_t(r) * uint(H) + col] = half(outv);
        if (p.DF_SLOT >= 0) DF[size_t(r) * uint(Q4G_DF_COLS) + uint(p.DF_SLOT) * uint(H) + col] = bfloat16_t(outv);
    }
}

// 8b. Exact decode attention (exact mode, as decode_attention_exact in attention_exact.hpp): per-row plan, matrix-unit
// chunks below the row bound T, the 16..79 tail keys in key order, then the merge in key order with the fused gate.
// Ported kernel for kernel (tqllm_exact_rows_plan, tqllm_attn_exact, _scores, _merge) so a row matches bit for bit.
[[kernel]] void k_q4d_attn_exact_plan(
    device const int32_t* PAR [[buffer(0)]],
    device const int32_t* DEP [[buffer(1)]],
    device int32_t* PLAN [[buffer(2)]],
    constant Q4DArgs& p [[buffer(3)]],
    uint3 j3 [[thread_position_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint j = j3.x;
    const int t = int(tg.y), PW = 82, prefix = p.PRE, n = Q4G_M;
    if (t >= n) { PLAN[t * PW + int(j)] = 0; return; }
    const int d = Q4G_TREE ? DEP[t] : t;
    const int low = prefix + d - 15;
    const int tv = low > 0 ? (low / 64) * 64 : 0;
    const int pre = prefix - tv, cnt = pre + d + 1;
    if (j == 0u) { PLAN[t * PW] = tv; return; }
    if (j == 1u) { PLAN[t * PW + 1] = cnt; return; }
    const int k = int(j) - 2;
    int key = 0;
    if (k < pre) key = tv + k;
    else if (k < cnt) {
        const int want = k - pre;  // the row on t's path at depth want
        int node = t, nd = d;
        while (nd > want) { node = Q4G_TREE ? PAR[node] : node - 1; --nd; }
        key = prefix + node;
    }
    PLAN[t * PW + int(j)] = key;
}
[[kernel]] void k_q4d_attn_exact(
    device const bfloat* QB [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device const int32_t* PLAN [[buffer(3)]],
    device float* PO [[buffer(4)]],
    device float* PM [[buffer(5)]],
    device float* PL [[buffer(6)]],
    constant Q4DArgs& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const int GQA = Q4G_GQA, RKH = 16 * GQA, PW = 82, CH0 = 1024;
    const int c = int(tgp.y), kh = int(tgp.z) / GQA, head = int(tgp.z) % GQA;
    const int BOUND = p.BOUND, CH = p.CH, NCH = p.NCH, CAP = p.CAP, QMIN = INT_MAX;
    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = ((((lane >> 2) & 2) | (lane & 1)) * 4);
    const int r0 = PLAN[fm * PW], r1 = PLAN[(fm + 8) * PW];
    int c0 = CH0, c1 = CH0;
    while (c0 * 32 < r0) c0 *= 2;
    while (c1 * 32 < r1) c1 *= 2;
    const int t0 = c0 == CH && r0 < QMIN ? r0 : 0, t1 = c1 == CH && r1 < QMIN ? r1 : 0;
    const float sc = p.attn_scale;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)QB + (size_t(kh) * RKH + head * 16) * 256,
                                                                 dextents<int32_t, 2>(256, 16));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)K + size_t(kh) * CAP * 256, dextents<int32_t, 2>(256, CAP));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV((device bfloat*)V + size_t(kh) * CAP * 256, dextents<int32_t, 2>(256, CAP));
    constexpr auto dS = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    const int kbeg = c * CH, kend = min(kbeg + CH, BOUND);
    const size_t base = (size_t(kh) * NCH + p.C_OFF + c) * RKH + head * 16;
    auto v0 = tV.slice(sg ? 128 : 0, 0);
    threadgroup half pbuf[2][16 * 64];
    threadgroup float fbuf[2][16];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP0(pbuf[0], dextents<int32_t, 2>(64, 16));
    auto O = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tP0)>, metal::remove_addrspace_t<decltype(v0)>, float>();
    for (int i = 0; i < 64; i++) O[i] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    int bi = 0;
    for (int kt = kbeg; kt < kend; kt += 64, bi ^= 1) {
        if (sg == 0) {
            auto kslice = tK.slice(0, kt);
            auto S = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tQ)>, metal::remove_addrspace_t<decltype(kslice)>, float>();
            opS.run(tQ, kslice, S);
            float x0 = -INFINITY, x1 = -INFINITY;
            for (int i = 0; i < 32; i++) {
                const int key = kt + (i >> 3) * 16 + fn + (i & 3);
                const float sv = key < ((i & 4) ? t1 : t0) ? S[i] * sc : -INFINITY;
                if (i & 4) x1 = max(x1, sv); else x0 = max(x0, sv);
            }
            x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
            x1 = max(x1, simd_shuffle_xor(x1, 1)); x1 = max(x1, simd_shuffle_xor(x1, 8));
            const float n0 = max(m0, x0), n1 = max(m1, x1);
            const float f0 = x0 == -INFINITY ? 1.0f : fast::exp(m0 - n0), f1 = x1 == -INFINITY ? 1.0f : fast::exp(m1 - n1);
            float y0 = 0.0f, y1 = 0.0f;
            for (int i = 0; i < 32; i += 4) {
                const bool hi = (i & 4) != 0;
                const int r = fm + (hi ? 8 : 0), col = (i >> 3) * 16 + fn, thr = hi ? t1 : t0;
                const float nr = hi ? n1 : n0;
                float pv[4];
                for (int j = 0; j < 4; ++j) {
                    const float sv = (kt + col + j) < thr ? S[i + j] * sc : -INFINITY;
                    pv[j] = sv == -INFINITY ? 0.0f : fast::exp(sv - nr);
                    if (hi) y1 += pv[j]; else y0 += pv[j];
                }
                *(threadgroup half4*)(pbuf[bi] + r * 64 + col) = half4(half(pv[0]), half(pv[1]), half(pv[2]), half(pv[3]));
            }
            y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
            y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 8);
            if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = n0; }
            if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = n1; }
            if ((lane & 9) == 0) { fbuf[bi][fm] = f0; fbuf[bi][fm + 8] = f1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float f0 = fbuf[bi][fm], f1 = fbuf[bi][fm + 8];
        for (int i = 0; i < 64; i++) O[i] *= ((i & 4) ? f1 : f0);
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tPb(pbuf[bi], dextents<int32_t, 2>(64, 16));
        auto vh = tV.slice(sg ? 128 : 0, kt);
        opO.run(tPb, vh, O);
    }
    const int d_off = sg ? 128 : 0;
    for (int g = 0; g < 16; g++) {
        const int r = fm + (g & 1) * 8, col = (g >> 1) * 16 + fn;
        *(device float4*)(PO + (base + r) * 256 + d_off + col) = float4(O[4 * g], O[4 * g + 1], O[4 * g + 2], O[4 * g + 3]);
    }
    if (sg == 0 && (lane & 9) == 0) { PM[base + fm] = m0; PL[base + fm] = l0; PM[base + fm + 8] = m1; PL[base + fm + 8] = l1; }
}
[[kernel]] void k_q4d_attn_exact_i8(
    device const bfloat* QB [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device const int32_t* PLAN [[buffer(3)]],
    device float* PO [[buffer(4)]],
    device float* PM [[buffer(5)]],
    device float* PL [[buffer(6)]],
    constant Q4DArgs& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const int GQA = Q4G_GQA, RKH = 16 * GQA, PW = 82, CH0 = 1024;
    const int c = int(tgp.y), kh = int(tgp.z) / GQA, head = int(tgp.z) % GQA;
    const int BOUND = p.BOUND, CH = p.CH, NCH = p.NCH, CAP = p.CAP, QMIN = INT_MAX;
    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = ((((lane >> 2) & 2) | (lane & 1)) * 4);
    const uint tid = uint(sg) * 32u + uint(lane);
    const int r0 = PLAN[fm * PW], r1 = PLAN[(fm + 8) * PW];
    int c0 = CH0, c1 = CH0;
    while (c0 * 32 < r0) c0 *= 2;
    while (c1 * 32 < r1) c1 *= 2;
    const int t0 = c0 == CH && r0 < QMIN ? r0 : 0, t1 = c1 == CH && r1 < QMIN ? r1 : 0;
    const float sc = p.attn_scale;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)QB + (size_t(kh) * RKH + head * 16) * 256,
                                                                 dextents<int32_t, 2>(256, 16));
    alignas(16) threadgroup bfloat kvsh[32 * 256];
    alignas(16) threadgroup half pbuf[16 * 32];
    threadgroup float fbuf[16];
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKV(kvsh, dextents<int32_t, 2>(256, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(pbuf, dextents<int32_t, 2>(32, 16));
    constexpr auto dS = matmul2d_descriptor(16, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    const int kbeg = c * CH, kend = min(kbeg + CH, BOUND);
    const size_t base = (size_t(kh) * NCH + p.C_OFF + c) * RKH + head * 16;
    auto v0 = tKV.slice(sg ? 128 : 0, 0);
    auto O = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tP)>, metal::remove_addrspace_t<decltype(v0)>, float>();
    for (int i = 0; i < 64; i++) O[i] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    for (int kt = kbeg; kt < kend; kt += 32) {
        for (uint it = 0u; it < 16u; ++it) {
            const uint idx = tid + it * 64u;
            const uint row = idx >> 5, ch = idx & 31u;
            const int key = kt + int(row);
            if (key < BOUND) {
                const device uchar* kr = K + (size_t(kh) * uint(CAP) + uint(key)) * 272u;
                const uint2 q8 = *(const device uint2*)(kr + ch * 8u);
                const float ks = float(((const device half*)(kr + 256u))[ch >> 2]);
                const bfloat4 lo = bfloat4(float4(as_type<char4>(q8.x)) * ks);
                const bfloat4 hi = bfloat4(float4(as_type<char4>(q8.y)) * ks);
                *(threadgroup uint4*)(kvsh + row * 256u + ch * 8u) = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
            } else {
                *(threadgroup uint4*)(kvsh + row * 256u + ch * 8u) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            auto S = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tQ)>, metal::remove_addrspace_t<decltype(tKV)>, float>();
            opS.run(tQ, tKV, S);
            float x0 = -INFINITY, x1 = -INFINITY;
            for (int i = 0; i < 16; i++) {
                const int key = kt + (i >> 3) * 16 + fn + (i & 3);
                const float sv = key < ((i & 4) ? t1 : t0) ? S[i] * sc : -INFINITY;
                if (i & 4) x1 = max(x1, sv); else x0 = max(x0, sv);
            }
            x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
            x1 = max(x1, simd_shuffle_xor(x1, 1)); x1 = max(x1, simd_shuffle_xor(x1, 8));
            const float n0 = max(m0, x0), n1 = max(m1, x1);
            const float f0 = x0 == -INFINITY ? 1.0f : fast::exp(m0 - n0), f1 = x1 == -INFINITY ? 1.0f : fast::exp(m1 - n1);
            float y0 = 0.0f, y1 = 0.0f;
            for (int i = 0; i < 16; i += 4) {
                const bool hi = (i & 4) != 0;
                const int r = fm + (hi ? 8 : 0), col = (i >> 3) * 16 + fn, thr = hi ? t1 : t0;
                const float nr = hi ? n1 : n0;
                float pv[4];
                for (int j = 0; j < 4; ++j) {
                    const float sv = (kt + col + j) < thr ? S[i + j] * sc : -INFINITY;
                    pv[j] = sv == -INFINITY ? 0.0f : fast::exp(sv - nr);
                    if (hi) y1 += pv[j]; else y0 += pv[j];
                }
                *(threadgroup half4*)(pbuf + r * 32 + col) = half4(half(pv[0]), half(pv[1]), half(pv[2]), half(pv[3]));
            }
            y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
            y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 8);
            if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = n0; }
            if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = n1; }
            if ((lane & 9) == 0) { fbuf[fm] = f0; fbuf[fm + 8] = f1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it = 0u; it < 16u; ++it) {
            const uint idx = tid + it * 64u;
            const uint row = idx >> 5, ch = idx & 31u;
            const int key = kt + int(row);
            if (key < BOUND) {
                const device uchar* vr = V + (size_t(kh) * uint(CAP) + uint(key)) * 272u;
                const uint2 q8 = *(const device uint2*)(vr + ch * 8u);
                const float vs = float(((const device half*)(vr + 256u))[ch >> 2]);
                const bfloat4 lo = bfloat4(float4(as_type<char4>(q8.x)) * vs);
                const bfloat4 hi = bfloat4(float4(as_type<char4>(q8.y)) * vs);
                *(threadgroup uint4*)(kvsh + row * 256u + ch * 8u) = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
            } else {
                *(threadgroup uint4*)(kvsh + row * 256u + ch * 8u) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float f0 = fbuf[fm], f1 = fbuf[fm + 8];
        for (int i = 0; i < 64; i++) O[i] *= ((i & 4) ? f1 : f0);
        opO.run(tP, v0, O);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int d_off = sg ? 128 : 0;
    for (int g = 0; g < 16; g++) {
        const int r = fm + (g & 1) * 8, col = (g >> 1) * 16 + fn;
        *(device float4*)(PO + (base + r) * 256 + d_off + col) = float4(O[4 * g], O[4 * g + 1], O[4 * g + 2], O[4 * g + 3]);
    }
    if (sg == 0 && (lane & 9) == 0) { PM[base + fm] = m0; PL[base + fm] = l0; PM[base + fm + 8] = m1; PL[base + fm + 8] = l1; }
}
[[kernel]] void k_q4d_attn_exact_scores(
    device const bfloat16_t* QB [[buffer(0)]],
    device const bfloat16_t* K [[buffer(1)]],
    device const int32_t* PLAN [[buffer(2)]],
    device float* TS [[buffer(3)]],
    constant Q4DArgs& p [[buffer(4)]],
    uint3 j3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]])
{
    const uint j = j3.x, kh = tgp.z;
    const int RKH = 16 * Q4G_GQA, PW = 82, TAIL = 80, CAP = p.CAP;
    const int t = int(tgp.y) % Q4G_M, h = int(tgp.y) / Q4G_M;
    const uint r = uint(h * 16 + t);
    const size_t o = (size_t(kh) * RKH + r) * TAIL + j;
    device const bfloat16_t* qr = QB + (size_t(kh) * RKH + r) * 256;
    threadgroup float qsh[256];
    for (uint d = j; d < 256u; d += 80u) qsh[d] = float(qr[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(j) >= PLAN[t * PW + 1]) { TS[o] = -INFINITY; return; }
    float sc = 0.0f;
    if (Q4G_BITS == 8) {
        const device uchar* kr = ((const device uchar*)K) + (size_t(kh) * uint(CAP) + size_t(PLAN[t * PW + 2 + j])) * 272u;
        const device half* ks = (const device half*)(kr + 256u);
        for (int g = 0; g < 8; ++g) {
            const float s_g = float(ks[g]);
            float sg_acc = 0.0f;
            for (int k = 0; k < 32; k += 4) {
                const int d = g * 32 + k;
                const float4 kv = float4(*(const device char4*)(kr + d));
                sg_acc = fma(qsh[d + 0], kv.x, sg_acc); sg_acc = fma(qsh[d + 1], kv.y, sg_acc);
                sg_acc = fma(qsh[d + 2], kv.z, sg_acc); sg_acc = fma(qsh[d + 3], kv.w, sg_acc);
            }
            sc = fma(sg_acc, s_g, sc);
        }
    } else {
        device const ushort* kr = (device const ushort*)(K + (size_t(kh) * CAP + size_t(PLAN[t * PW + 2 + j])) * 256);
        for (int d = 0; d < 256; d += 4) {
            const float4 kv = q4d_bf16x4(*(device const ushort4*)(kr + d));
            sc = fma(qsh[d + 0], kv.x, sc); sc = fma(qsh[d + 1], kv.y, sc);
            sc = fma(qsh[d + 2], kv.z, sc); sc = fma(qsh[d + 3], kv.w, sc);
        }
    }
    TS[o] = sc * p.attn_scale;
}
[[kernel]] void k_q4d_attn_exact_merge(  // + qwen4_attn_gate: half(bf16(o * sigmoid(g)))
    device const float* PO [[buffer(0)]],
    device const float* PM [[buffer(1)]],
    device const float* PL [[buffer(2)]],
    device const float* TS [[buffer(3)]],
    device const bfloat16_t* V [[buffer(4)]],
    device const int32_t* PLAN [[buffer(5)]],
    device const half* ALL [[buffer(6)]],
    device half* Y [[buffer(7)]],
    constant Q4DArgs& p [[buffer(8)]],
    uint3 e3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]])
{
    const uint e = e3.x, kh = tgp.z;
    const int RKH = 16 * Q4G_GQA, PW = 82, TAIL = 80;
    const int NCH = p.NCH, CAP = p.CAP, N = Q4G_M;
    const int t = (Q4G_OMODE == 1) ? (int(tgp.y) % N) : (int(tgp.y) & 15);
    const int h = (Q4G_OMODE == 1) ? (int(tgp.y) / N) : (int(tgp.y) >> 4);
    const uint r = uint(h * 16 + t);
    if (t >= N) return;
    if (Q4G_OMODE == 1 && NCH <= 64) {
        threadgroup float ca_sh[64], cb_sh[64], ta_sh[80], tp_sh[80], den_sh;
        threadgroup int key_sh[80];
        const int count = PLAN[t * PW + 1];
        device const float* ts = TS + (size_t(kh) * RKH + r) * TAIL;
        if (e == 0u) {
            float m = -INFINITY, den = 0.0f;
            for (int c = 0; c < NCH; ++c) {
                const size_t i = (size_t(kh) * NCH + c) * RKH + r;
                const float mc = PM[i];
                if (!(mc > -INFINITY)) { ca_sh[c] = 1.0f; cb_sh[c] = 0.0f; continue; }
                const float nm = max(m, mc), a = m == nm ? 1.0f : exp(m - nm), b = mc == nm ? 1.0f : exp(mc - nm);
                den = den * a + PL[i] * b;
                ca_sh[c] = a; cb_sh[c] = b; m = nm;
            }
            for (int j = 0; j < count; ++j) {
                const float s = ts[j], nm = max(m, s), a = m == nm ? 1.0f : exp(m - nm), pe = s == nm ? 1.0f : exp(s - nm);
                den = den * a + pe;
                ta_sh[j] = a; tp_sh[j] = pe; key_sh[j] = PLAN[t * PW + 2 + j]; m = nm;
            }
            den_sh = den;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint e4 = e * 4u;
        float4 acc = 0.0f;
        for (int c = 0; c < NCH; ++c) {
            if (cb_sh[c] == 0.0f) continue;
            const size_t i = (size_t(kh) * NCH + c) * RKH + r;
            const float4 pv = *(device const float4*)(PO + i * 256u + e4);
            acc = acc * ca_sh[c] + pv * cb_sh[c];
        }
        if (Q4G_BITS == 8) {
            const device uchar* V8 = (const device uchar*)V;
            const uint grp = e >> 3;
            for (int j = 0; j < count; ++j) {
                const device uchar* vr = V8 + (size_t(kh) * uint(CAP) + size_t(key_sh[j])) * 272u;
                const float vs = float(((const device half*)(vr + 256u))[grp]);
                const float4 vv = float4(*(const device char4*)(vr + e4)) * vs;
                acc = acc * ta_sh[j] + vv * tp_sh[j];
            }
        } else {
            device const ushort* V16 = (device const ushort*)V;
            for (int j = 0; j < count; ++j) {
                const float4 vv = q4d_bf16x4(*(device const ushort4*)(V16 + (size_t(kh) * CAP + size_t(key_sh[j])) * 256u + e4));
                acc = acc * ta_sh[j] + vv * tp_sh[j];
            }
        }
        const float den = den_sh;
        const uint gh = kh * uint(Q4G_GQA) + uint(h);
        const uint ALL_S = uint(Q4G_HEADS) * 512u + uint(Q4G_KVH) * 512u;
        const float4 gv = float4(*(device const half4*)(ALL + size_t(t) * ALL_S + gh * 512u + 256u + e4));
        half4 out4;
        for (int k = 0; k < 4; ++k) {
            const float val = den > 0.0f ? float(bfloat16_t(acc[k] / den)) : 0.0f;
            out4[k] = half(float(bfloat16_t(val * (1.0f / (1.0f + exp(-gv[k]))))));
        }
        *(device half4*)(Y + size_t(t) * (uint(Q4G_HEADS) * 256u) + gh * 256u + e4) = out4;
        return;
    }
    float m = -INFINITY, den = 0.0f, acc = 0.0f;
    for (int c = 0; c < NCH; ++c) {
        const size_t i = (size_t(kh) * NCH + c) * RKH + r;
        const float mc = PM[i];
        if (!(mc > -INFINITY)) continue;
        const float nm = max(m, mc), a = m == nm ? 1.0f : exp(m - nm), b = mc == nm ? 1.0f : exp(mc - nm);
        den = den * a + PL[i] * b;
        acc = acc * a + PO[i * 256 + e] * b;
        m = nm;
    }
    const int count = PLAN[t * PW + 1];
    device const float* ts = TS + (size_t(kh) * RKH + r) * TAIL;
    for (int j = 0; j < count; ++j) {
        const float s = ts[j], nm = max(m, s), a = m == nm ? 1.0f : exp(m - nm), pe = s == nm ? 1.0f : exp(s - nm);
        float vv;
        if (Q4G_BITS == 8) {
            const device uchar* vr = ((const device uchar*)V) + (size_t(kh) * uint(CAP) + size_t(PLAN[t * PW + 2 + j])) * 272u;
            vv = float(((const device int8_t*)vr)[e]) * float(((const device half*)(vr + 256u))[e >> 5]);
        } else {
            vv = float(V[(size_t(kh) * CAP + size_t(PLAN[t * PW + 2 + j])) * 256 + e]);
        }
        den = den * a + pe;
        acc = acc * a + pe * vv;
        m = nm;
    }
    const float val = den > 0.0f ? float(bfloat16_t(acc / den)) : 0.0f;
    const uint gh = kh * uint(Q4G_GQA) + uint(h);
    const uint ALL_S = uint(Q4G_HEADS) * 512u + uint(Q4G_KVH) * 512u;
    const float gv = float(ALL[size_t(t) * ALL_S + gh * 512u + 256u + e]);
    const float gated = val * (1.0f / (1.0f + exp(-gv)));
    Y[size_t(t) * (uint(Q4G_HEADS) * 256u) + gh * 256u + e] = half(float(bfloat16_t(gated)));
}

)METAL";
