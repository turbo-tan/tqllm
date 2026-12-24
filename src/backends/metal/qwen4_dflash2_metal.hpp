#pragma once

// Single-encoder M5 Metal kernels for Qwen4 DFlash2 (inject_device + 5-layer backbone).
// Eliminates ~180 MLX dispatches/cycle and ~168 MB/cycle of put_along_axis / slice_update KV ring copies.
// Included from qwen4_dflash2.cpp inside namespace tqllm::mlx_backend.

namespace {

inline mx::array q4df_deep_copy_ring(const mx::array& a) {
    // MLX mx::copy / mx::contiguous share the underlying buffer; slice + concatenate allocates a fresh buffer
    // so in-place Metal inject / qkv_store cannot mutate kept snapshots or shared restored rings.
    const int cap = a.shape(2), mid = cap / 2;
    return mx::concatenate({mx::slice(a, {0, 0, 0, 0}, {a.shape(0), a.shape(1), mid, a.shape(3)}),
                            mx::slice(a, {0, 0, mid, 0}, {a.shape(0), a.shape(1), cap, a.shape(3)})}, 2);
}

struct Q4DfArgs {
    int32_t M;
    int32_t K;
    int32_t N;
    int32_t GS;
    int32_t SPLIT;
    int32_t D;
    int32_t H;
    int32_t G;
    int32_t HD;
    int32_t I;
    int32_t BLOCK;
    int32_t WINDOW;
    int32_t CAP;
    int32_t GROUP;
    int32_t SIDE;
    int32_t HAS_RES;
    int32_t CAUSAL;
    int32_t BOUND;
    int32_t NCH;
    int32_t MR;
    float eps;
    float theta;
    float attn_scale;
    int32_t pad;
};

static_assert(sizeof(Q4DfArgs) % 16 == 0, "Q4DfArgs must be 16-byte aligned");

static constexpr const char* kQ4DfMetalSrc = R"METAL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct Q4DfArgs {
    int32_t M;
    int32_t K;
    int32_t N;
    int32_t GS;
    int32_t SPLIT;
    int32_t D;
    int32_t H;
    int32_t G;
    int32_t HD;
    int32_t I;
    int32_t BLOCK;
    int32_t WINDOW;
    int32_t CAP;
    int32_t GROUP;
    int32_t SIDE;
    int32_t HAS_RES;
    int32_t CAUSAL;
    int32_t BOUND;
    int32_t NCH;
    int32_t MR;
    float eps;
    float theta;
    float attn_scale;
    int32_t pad;
};

constant int DF_K     [[function_constant(0)]];
constant int DF_N     [[function_constant(1)]];
constant int DF_GS    [[function_constant(2)]];
constant int DF_SPLIT [[function_constant(3)]];
constant int DF_MR    [[function_constant(4)]];

static inline float4 df_bf16x4(ushort4 u) {
    return float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                  as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
}

constant half DF_MXFP4[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

static inline ushort df_f32_to_bf16(float x) {
    return as_type<ushort>(bfloat(x));
}

// 4-bit affine NAX matmul2d(16, 32, 16), BF16 input -> BF16 output (matches nax_affine_matmul round_bf16=true).
[[kernel]] void k_q4df_nax_m16(
    device const uint2* W     [[buffer(0)]],
    device const ushort* S    [[buffer(1)]],
    device const ushort* Bz   [[buffer(2)]],
    device const ushort* X    [[buffer(3)]],
    device ushort* Y          [[buffer(4)]],
    constant Q4DfArgs& p      [[buffer(5)]],
    threadgroup float* part   [[threadgroup(0)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    ushort lane               [[thread_index_in_simdgroup]],
    ushort sg                 [[simdgroup_index_in_threadgroup]])
{
    const int K = DF_K, N = DF_N, GS = DF_GS, SPLIT = DF_SPLIT, MR = DF_MR;
    const int BPT = SPLIT >= 4 ? 1 : (4 / SPLIT);
    const int KS = K / SPLIT;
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
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    if (MR == 8) {
        for (short i = 4; i < 8; ++i) ca[i] = 0.0h;
    }

    const device uint2* wp = W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const device ushort* sp = S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device ushort* bp = Bz + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const uint col_base = uint(split * KS) + uint(fn);

    if (valid_blk) {
        for (int g = 0; g < KS / GS; ++g) {
            const float4 s0 = df_bf16x4(*(const device ushort4*)(sp + g * 32 + fn));
            const float4 s1 = df_bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn));
            const float4 b0 = df_bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
            const float4 b1 = df_bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
            for (short t = 0; t < GS / 16; ++t) {
                const int ks = g * (GS / 16) + t;
                const uint xc = col_base + uint(ks * 16);
                const half4 a0 = fm < rows ? half4(df_bf16x4(*(const device ushort4*)(X + size_t(fm) * uint(K) + xc))) : half4(0.0h);
                for (short i = 0; i < 4; ++i) ca[i] = a0[i];
                if (MR > 8) {
                    const half4 a1 = (fm + 8) < rows ? half4(df_bf16x4(*(const device ushort4*)(X + size_t(fm + 8) * uint(K) + xc))) : half4(0.0h);
                    for (short i = 0; i < 4; ++i) ca[4 + i] = a1[i];
                }
                const uint2 w = wp[ks * 32];
                for (short pi = 0; pi < 4; ++pi) {
                    const uint l0 = (w.x >> (4 * pi)) & 0x000F000Fu;
                    const uint l1 = (w.y >> (4 * pi)) & 0x000F000Fu;
                    const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
                    const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
                    const half2 v0 = half2(fma(q0, float2(s0[pi]), float2(b0[pi])));
                    const half2 v1 = half2(fma(q1, float2(s1[pi]), float2(b1[pi])));
                    cb[pi] = v0.x; cb[pi + 4] = v0.y; cb[8 + pi] = v1.x; cb[12 + pi] = v1.y;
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

    const uint obase = blk * 32u + uint(fn);
    if (fm < rows) {
        device ushort* y0 = Y + size_t(fm) * uint(N) + obase;
        y0[0] = df_f32_to_bf16(cc[0]); y0[1] = df_f32_to_bf16(cc[1]);
        y0[2] = df_f32_to_bf16(cc[2]); y0[3] = df_f32_to_bf16(cc[3]);
        y0[16] = df_f32_to_bf16(cc[8]); y0[17] = df_f32_to_bf16(cc[9]);
        y0[18] = df_f32_to_bf16(cc[10]); y0[19] = df_f32_to_bf16(cc[11]);
    }
    if (MR > 8 && (fm + 8) < rows) {
        device ushort* y1 = Y + size_t(fm + 8) * uint(N) + obase;
        y1[0] = df_f32_to_bf16(cc[4]); y1[1] = df_f32_to_bf16(cc[5]);
        y1[2] = df_f32_to_bf16(cc[6]); y1[3] = df_f32_to_bf16(cc[7]);
        y1[16] = df_f32_to_bf16(cc[12]); y1[17] = df_f32_to_bf16(cc[13]);
        y1[18] = df_f32_to_bf16(cc[14]); y1[19] = df_f32_to_bf16(cc[15]);
    }
}

// RMS norm [M, D] BF16 -> BF16 (F32 weight). Grid: (M, 1, 1), TG: (256, 1, 1).
[[kernel]] void k_q4df_rms(
    device const ushort* X   [[buffer(0)]],
    device const float* W    [[buffer(1)]],
    device ushort* Y         [[buffer(2)]],
    constant Q4DfArgs& p     [[buffer(3)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    uint3 tid3               [[thread_position_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]],
    ushort sg                [[simdgroup_index_in_threadgroup]])
{
    const uint tid = tid3.x;
    const uint r = tgid.x;
    const uint D = uint(p.D);
    const device ushort* xr = X + size_t(r) * D;
    device ushort* yr = Y + size_t(r) * D;
    float ss = 0.0f;
    for (uint c = tid * 4u; c < D; c += 256u * 4u) {
        const float4 v = df_bf16x4(*(const device ushort4*)(xr + c));
        ss += dot(v, v);
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = rsqrt(tot / float(D) + p.eps);
    for (uint c = tid * 4u; c < D; c += 256u * 4u) {
        const float4 v = df_bf16x4(*(const device ushort4*)(xr + c));
        const float4 w = *(const device float4*)(W + c);
        const float4 o = v * inv * w;
        *(device ushort4*)(yr + c) = ushort4(df_f32_to_bf16(o.x), df_f32_to_bf16(o.y),
                                             df_f32_to_bf16(o.z), df_f32_to_bf16(o.w));
    }
}

// Fused dflash_kv_heads + direct ring scatter into K_ring / V_ring.
// Grid: (1, 2 * G * M, 1), TG: (128, 1, 1).
[[kernel]] void k_q4df_kv_ring_store(
    device const ushort* kv   [[buffer(0)]],
    device const float* kn    [[buffer(1)]],
    device const int32_t* cnt [[buffer(2)]],
    device const int32_t* pos [[buffer(3)]],
    device const int32_t* hd  [[buffer(4)]],
    device ushort* K_ring     [[buffer(5)]],
    device ushort* V_ring     [[buffer(6)]],
    constant Q4DfArgs& p      [[buffer(7)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint3 d3                  [[thread_position_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]],
    ushort sg                 [[simdgroup_index_in_threadgroup]])
{
    const uint d = d3.x;
    const int hr = int(tgid.y);
    const int h = hr / p.M, r = hr % p.M;
    const int live = clamp(cnt[0], 0, p.M);
    if (r >= live) return;
    const int slot = p.BLOCK + ((hd[0] + r) % p.WINDOW);
    const float xv = as_type<float>(uint(kv[size_t(r) * uint(2 * p.G * 128) + uint(h) * 128u + d]) << 16);
    if (h >= p.G) {
        V_ring[(size_t(h - p.G) * uint(p.CAP) + uint(slot)) * 128u + d] = df_f32_to_bf16(xv);
        return;
    }
    threadgroup float red[4], vals[128];
    const float s = simd_sum(xv * xv);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
    vals[d] = float(bfloat(xv * inv * kn[d]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_d = d & 63u;
    const float freq = pow(p.theta, -float(2u * half_d) / 128.0f);
    const float ang = float(pos[0] + r) * freq;
    const float cs = cos(ang), sn = sin(ang);
    const float a = vals[half_d], b = vals[half_d + 64u];
    K_ring[(size_t(h) * uint(p.CAP) + uint(slot)) * 128u + d] = df_f32_to_bf16(d < 64u ? (a * cs - b * sn) : (a * sn + b * cs));
}

// Advance head and filled ring scalars on device. Grid: (1, 1, 1), TG: (1, 1, 1).
[[kernel]] void k_q4df_ring_advance(
    device const int32_t* cnt    [[buffer(0)]],
    device const int32_t* hd_in  [[buffer(1)]],
    device const int32_t* fl_in  [[buffer(2)]],
    device int32_t* hd_out       [[buffer(3)]],
    device int32_t* fl_out       [[buffer(4)]],
    constant Q4DfArgs& p         [[buffer(5)]])
{
    const int live = clamp(cnt[0], 0, p.M);
    hd_out[0] = (hd_in[0] + live) % p.WINDOW;
    fl_out[0] = min(p.WINDOW, fl_in[0] + live);
}

// Build [BLOCK, D] initial x from x0 [1, D] and mask_row [1, D]. Grid: ((BLOCK*D+255)/256, 1, 1), TG: (256, 1, 1).
[[kernel]] void k_q4df_init_x(
    device const ushort* x0   [[buffer(0)]],
    device const ushort* mask [[buffer(1)]],
    device ushort* out        [[buffer(2)]],
    constant Q4DfArgs& p      [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]])
{
    const uint total = uint(p.BLOCK) * uint(p.D);
    if (gid >= total) return;
    const uint r = gid / uint(p.D), c = gid - r * uint(p.D);
    out[gid] = (r == 0u) ? x0[c] : mask[c];
}

// BF16 dense NAX GEMM [8, K] x [N, K]^T -> [8, N] BF16 for attn_kernel / mlp_kernel (N=512, K=2048).
// Grid: (N / 32, 1, 1), TG: (128, 1, 1) -> 4 simdgroups split K (KS = K/4), M5 NAX matmul2d(16, 32, 16).
[[kernel]] void k_q4df_bf16_gemv_m8(
    device const ushort* X   [[buffer(0)]],
    device const ushort* W   [[buffer(1)]],
    device ushort* Y         [[buffer(2)]],
    constant Q4DfArgs& p     [[buffer(3)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]],
    ushort sg                [[simdgroup_index_in_threadgroup]])
{
    const uint blk = tgid.x;
    const uint K = uint(p.K), N = uint(p.N);
    const uint KS = K >> 2u;
    const uint k_beg = uint(sg) * KS;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    for (short i = 4; i < 8; ++i) ca[i] = bfloat(0.0f);

    const uint n0 = blk * 32u;
    const device ushort* xr = X + size_t(fm) * K + k_beg + uint(fn);
    const device ushort* w0 = W + size_t(n0 + uint(fm)) * K + k_beg + uint(fn);
    for (uint k = 0u; k < KS; k += 16u) {
        const bfloat4 a0 = as_type<bfloat4>(*(const device ushort4*)(xr + k));
        for (short i = 0; i < 4; ++i) ca[i] = a0[i];
        for (short j = 0; j < 4; ++j) {
            const bfloat4 b0 = as_type<bfloat4>(*(const device ushort4*)(w0 + size_t(j * 8) * K + k));
            for (short i = 0; i < 4; ++i) cb[j * 4 + i] = b0[i];
        }
        op.run(ca, cb, cc);
    }

    threadgroup float part[3 * 32 * 8];  // 3 KB
    if (sg != 0u) {
        threadgroup float* mine = part + (uint(sg - 1u) * 32u + lane) * 8u;
        for (short i = 0; i < 4; ++i) { mine[i] = cc[i]; mine[4 + i] = cc[8 + i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    for (uint s = 1u; s < 4u; ++s) {
        const threadgroup float* other = part + ((s - 1u) * 32u + lane) * 8u;
        for (short i = 0; i < 4; ++i) { cc[i] += other[i]; cc[8 + i] += other[4 + i]; }
    }
    device ushort* y0 = Y + size_t(fm) * N + n0 + uint(fn);
    y0[0] = df_f32_to_bf16(cc[0]); y0[1] = df_f32_to_bf16(cc[1]);
    y0[2] = df_f32_to_bf16(cc[2]); y0[3] = df_f32_to_bf16(cc[3]);
    y0[16] = df_f32_to_bf16(cc[8]); y0[17] = df_f32_to_bf16(cc[9]);
    y0[18] = df_f32_to_bf16(cc[10]); y0[19] = df_f32_to_bf16(cc[11]);
}

// Exact DFlash dynamic depthwise conv (matches dflash_conv). Grid: ((M*D+255)/256, 1, 1), TG: (256, 1, 1).
[[kernel]] void k_q4df_conv(
    device const ushort* x        [[buffer(0)]],
    device const ushort* dynamic  [[buffer(1)]],
    device const float* base      [[buffer(2)]],
    device const ushort* residual [[buffer(3)]],
    device ushort* y              [[buffer(4)]],
    constant Q4DfArgs& p          [[buffer(5)]],
    uint i                        [[thread_position_in_grid]])
{
    #pragma clang fp contract(off)
    const uint D = uint(p.D), total = uint(p.M) * D;
    if (i >= total) return;
    const uint G = D / uint(p.GROUP);
    const uint r = i / D, col = i - r * D;
    const uint c0 = 2u * uint(p.SIDE), c1 = c0 + 1u, gi = col / uint(p.GROUP);
    const float w0 = as_type<float>(uint(dynamic[r * 4u * G + c0 * G + gi]) << 16) + base[c0 * D + col];
    const float w1 = as_type<float>(uint(dynamic[r * 4u * G + c1 * G + gi]) << 16) + base[c1 * D + col];
    const float x0 = as_type<float>(uint(x[i]) << 16);
    const float x1 = r > 0u ? as_type<float>(uint(x[i - D]) << 16) : 0.0f;
    float acc = 0.0f + w0 * x0;
    acc = acc + w1 * x1;
    float out = float(bfloat(acc));
    if (p.HAS_RES != 0) out = float(bfloat(as_type<float>(uint(residual[i]) << 16) + out));
    y[i] = df_f32_to_bf16(out);
}

// Fused dflash_qkv_heads + in-place store of k/v into ring scratch slots [0, BLOCK).
// Grid: (1, (H + 2*G) * BLOCK, 1), TG: (128, 1, 1).
[[kernel]] void k_q4df_qkv_store(
    device const ushort* qkv  [[buffer(0)]],
    device const float* qn    [[buffer(1)]],
    device const float* kn    [[buffer(2)]],
    device const int32_t* pos [[buffer(3)]],
    device ushort* Q_buf      [[buffer(4)]],
    device ushort* K_ring     [[buffer(5)]],
    device ushort* V_ring     [[buffer(6)]],
    constant Q4DfArgs& p      [[buffer(7)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint3 d3                  [[thread_position_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]],
    ushort sg                 [[simdgroup_index_in_threadgroup]])
{
    const uint d = d3.x;
    const int hr = int(tgid.y);
    const int h = hr / p.BLOCK, r = hr % p.BLOCK;
    const int total_c = (p.H + 2 * p.G) * 128;
    const float xv = as_type<float>(uint(qkv[size_t(r) * uint(total_c) + uint(h) * 128u + d]) << 16);
    if (h >= p.H + p.G) {
        const int vh = h - p.H - p.G;
        V_ring[(size_t(vh) * uint(p.CAP) + uint(r)) * 128u + d] = df_f32_to_bf16(xv);
        return;
    }
    threadgroup float red[4], vals[128];
    const float s = simd_sum(xv * xv);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
    const float nw = h < p.H ? qn[d] : kn[d];
    vals[d] = float(bfloat(xv * inv * nw));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_d = d & 63u;
    const float freq = pow(p.theta, -float(2u * half_d) / 128.0f);
    const float ang = float(pos[0] + r) * freq;
    const float cs = cos(ang), sn = sin(ang);
    const float a = vals[half_d], b = vals[half_d + 64u];
    const ushort rot = df_f32_to_bf16(d < 64u ? (a * cs - b * sn) : (a * sn + b * cs));
    if (h < p.H) Q_buf[(size_t(h) * uint(p.BLOCK) + uint(r)) * 128u + d] = rot;
    else K_ring[(size_t(h - p.H) * uint(p.CAP) + uint(r)) * 128u + d] = rot;
}

// Split-KV M5 NAX flash attention over slots [0, BLOCK) (causal if CAUSAL) + ring [BLOCK, BLOCK + filled).
// When H > G (GQA >= 2, even): 2 heads share 1 KV head -> 16 rows = 2 heads x 8 block rows, grid (NCH, H/2, 1).
// When H == G (GQA == 1): 1 head per TG -> 8 active rows, grid (NCH, H, 1).
[[kernel]] void k_q4df_attn_flash(
    device const ushort* Q_buf    [[buffer(0)]],
    device const ushort* K_ring   [[buffer(1)]],
    device const ushort* V_ring   [[buffer(2)]],
    device const int32_t* fl_arr  [[buffer(3)]],
    device float* PO              [[buffer(4)]],
    device float* PM              [[buffer(5)]],
    device float* PL              [[buffer(6)]],
    device ushort* ATT            [[buffer(7)]],
    constant Q4DfArgs& p          [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    using namespace mpp::tensor_ops;
    const int c = int(tgid.x);
    const int gqa = p.H / p.G;
    const bool pair = (gqa >= 2) && ((gqa & 1) == 0);
    const int h0 = pair ? (int(tgid.y) * 2) : int(tgid.y);
    const int h1 = pair ? (h0 + 1) : h0;
    const int g = h0 / gqa;
    const int filled = fl_arr[0];
    const int limit = p.BLOCK + filled;
    const int span = p.BLOCK + p.BOUND;
    const int chunk = (((span + p.NCH - 1) / p.NCH) + 31) & ~31;
    const int k_beg = c * chunk;
    const int k_end = min(k_beg + chunk, limit);
    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const short fn = (((lane >> 2) & 2) | (lane & 1)) * 4;

    constexpr auto descS = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descV = matmul2d_descriptor(16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroup> opS;
    matmul2d<descV, execution_simdgroup> opV;
    auto ca = opS.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb = opS.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cs = opS.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    auto pa_t = opV.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto vb_t = opV.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto co = opV.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_t)>, metal::remove_addrspace_t<decltype(vb_t)>, float>();

    bfloat4 qa[8], qb[8];
    const device ushort* q0p = Q_buf + (size_t(h0) * uint(p.BLOCK) + uint(fm)) * 128u + uint(fn);
    const device ushort* q1p = Q_buf + (size_t(h1) * uint(p.BLOCK) + uint(fm)) * 128u + uint(fn);
    _Pragma("clang loop unroll(full)") for (int d = 0; d < 8; ++d) {
        qa[d] = as_type<bfloat4>(*(const device ushort4*)(q0p + d * 16));
        qb[d] = as_type<bfloat4>(*(const device ushort4*)(q1p + d * 16));
    }

    float o[4][16];
    _Pragma("clang loop unroll(full)") for (int vc = 0; vc < 4; ++vc)
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) o[vc][i] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const device ushort* kb = K_ring + size_t(g) * uint(p.CAP) * 128u + uint(fn);
    const device ushort* vb = V_ring + size_t(g) * uint(p.CAP) * 128u + uint(fn);
    const float sc = p.attn_scale;

    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) cs[i] = 0.0f;
        _Pragma("clang loop unroll(full)") for (int d = 0; d < 8; ++d) {
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) { ca[i] = qa[d][i]; ca[4 + i] = qb[d][i]; }
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
                const int kk = k0 + int(fm) + j * 8;
                const bfloat4 kv = kk < k_end ? as_type<bfloat4>(*(const device ushort4*)(kb + size_t(kk) * 128u + d * 16))
                                              : bfloat4(bfloat(0.0f));
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) cb[j * 4 + i] = kv[i];
            }
            opS.run(ca, cb, cs);
        }
        float s[16];
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) {
            const int key = k0 + ((i >> 3) * 16) + int(fn) + (i & 3);
            const bool vis = key < k_end && (p.CAUSAL == 0 || key >= p.BLOCK || key <= int(fm));
            s[i] = vis ? (cs[i] * sc) : -INFINITY;
        }
        float x0 = -INFINITY, x1 = -INFINITY;
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) { if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]); }
        x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
        x1 = max(x1, simd_shuffle_xor(x1, 1)); x1 = max(x1, simd_shuffle_xor(x1, 8));
        const float n0 = max(m0, x0), n1 = max(m1, x1);
        const float f0 = x0 == -INFINITY ? 1.0f : fast::exp(m0 - n0);
        const float f1 = x1 == -INFINITY ? 1.0f : fast::exp(m1 - n1);
        float y0 = 0.0f, y1 = 0.0f;
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) {
            const float pr = s[i] == -INFINITY ? 0.0f : fast::exp(s[i] - ((i & 4) ? n1 : n0));
            pa_t[i] = bfloat(pr);
            if (i & 4) y1 += pr; else y0 += pr;
        }
        y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
        y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 8);
        if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = n0; }
        if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = n1; }

        _Pragma("clang loop unroll(full)") for (int vc = 0; vc < 4; ++vc) {
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) co[i] = o[vc][i] * ((i & 4) ? f1 : f0);
            _Pragma("clang loop unroll(full)") for (int hk = 0; hk < 2; ++hk) {
                _Pragma("clang loop unroll(full)") for (int jj = 0; jj < 2; ++jj) {
                    const int kk = k0 + int(fm) + (hk * 2 + jj) * 8;
                    const bool ok = kk < k_end;
                    const device ushort* vp = vb + size_t(ok ? kk : 0) * 128u + vc * 32;
                    const bfloat4 v0 = ok ? as_type<bfloat4>(*(const device ushort4*)(vp)) : bfloat4(bfloat(0.0f));
                    const bfloat4 v1 = ok ? as_type<bfloat4>(*(const device ushort4*)(vp + 16)) : bfloat4(bfloat(0.0f));
                    _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {
                        vb_t[hk * 16 + jj * 4 + i] = v0[i];
                        vb_t[hk * 16 + 8 + jj * 4 + i] = v1[i];
                    }
                }
            }
            opV.run(pa_t, vb_t, co);
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) o[vc][i] = co[i];
        }
    }

    if (p.NCH == 1) {
        const float i0 = l0 > 0.0f ? (1.0f / l0) : 0.0f, i1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
        device ushort* a0 = ATT + (size_t(fm) * uint(p.H) + uint(h0)) * 128u + uint(fn);
        device ushort* a1 = ATT + (size_t(fm) * uint(p.H) + uint(h1)) * 128u + uint(fn);
        _Pragma("clang loop unroll(full)") for (int vc = 0; vc < 4; ++vc) {
            const float4 r0a = float4(o[vc][0], o[vc][1], o[vc][2], o[vc][3]) * i0;
            const float4 r0b = float4(o[vc][8], o[vc][9], o[vc][10], o[vc][11]) * i0;
            *(device ushort4*)(a0 + vc * 32) = ushort4(df_f32_to_bf16(r0a.x), df_f32_to_bf16(r0a.y), df_f32_to_bf16(r0a.z), df_f32_to_bf16(r0a.w));
            *(device ushort4*)(a0 + vc * 32 + 16) = ushort4(df_f32_to_bf16(r0b.x), df_f32_to_bf16(r0b.y), df_f32_to_bf16(r0b.z), df_f32_to_bf16(r0b.w));
            if (pair) {
                const float4 r1a = float4(o[vc][4], o[vc][5], o[vc][6], o[vc][7]) * i1;
                const float4 r1b = float4(o[vc][12], o[vc][13], o[vc][14], o[vc][15]) * i1;
                *(device ushort4*)(a1 + vc * 32) = ushort4(df_f32_to_bf16(r1a.x), df_f32_to_bf16(r1a.y), df_f32_to_bf16(r1a.z), df_f32_to_bf16(r1a.w));
                *(device ushort4*)(a1 + vc * 32 + 16) = ushort4(df_f32_to_bf16(r1b.x), df_f32_to_bf16(r1b.y), df_f32_to_bf16(r1b.z), df_f32_to_bf16(r1b.w));
            }
        }
    } else {
        const size_t idx0 = (size_t(h0) * uint(p.BLOCK) + uint(fm)) * uint(p.NCH) + uint(c);
        const size_t idx1 = (size_t(h1) * uint(p.BLOCK) + uint(fm)) * uint(p.NCH) + uint(c);
        device float* p0 = PO + idx0 * 128u + uint(fn);
        device float* p1 = PO + idx1 * 128u + uint(fn);
        _Pragma("clang loop unroll(full)") for (int vc = 0; vc < 4; ++vc) {
            *(device float4*)(p0 + vc * 32) = float4(o[vc][0], o[vc][1], o[vc][2], o[vc][3]);
            *(device float4*)(p0 + vc * 32 + 16) = float4(o[vc][8], o[vc][9], o[vc][10], o[vc][11]);
            if (pair) {
                *(device float4*)(p1 + vc * 32) = float4(o[vc][4], o[vc][5], o[vc][6], o[vc][7]);
                *(device float4*)(p1 + vc * 32 + 16) = float4(o[vc][12], o[vc][13], o[vc][14], o[vc][15]);
            }
        }
        if ((lane & 9u) == 0u) {
            PM[idx0] = m0; PL[idx0] = l0;
            if (pair) { PM[idx1] = m1; PL[idx1] = l1; }
        }
    }
}

// Merge NCH > 1 partials -> ATT [BLOCK, H * 128] BF16. Grid: (H, BLOCK, 1), TG: (32, 1, 1).
[[kernel]] void k_q4df_attn_merge(
    device const float* PO   [[buffer(0)]],
    device const float* PM   [[buffer(1)]],
    device const float* PL   [[buffer(2)]],
    device ushort* ATT       [[buffer(3)]],
    constant Q4DfArgs& p     [[buffer(4)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x), r = int(tgid.y);
    const size_t base = (size_t(h) * uint(p.BLOCK) + uint(r)) * uint(p.NCH);
    float m = -INFINITY;
    for (int c = 0; c < p.NCH; ++c) m = max(m, PM[base + uint(c)]);
    float4 acc = float4(0.0f);
    float l = 0.0f;
    for (int c = 0; c < p.NCH; ++c) {
        const float lc = PL[base + uint(c)];
        if (lc <= 0.0f) continue;
        const float w = fast::exp(PM[base + uint(c)] - m);
        l += lc * w;
        acc += (*(const device float4*)(PO + (base + uint(c)) * 128u + uint(lane) * 4u)) * w;
    }
    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
    const float4 o = acc * inv;
    *(device ushort4*)(ATT + (size_t(r) * uint(p.H) + uint(h)) * 128u + uint(lane) * 4u) =
        ushort4(df_f32_to_bf16(o.x), df_f32_to_bf16(o.y), df_f32_to_bf16(o.z), df_f32_to_bf16(o.w));
}

// SwiGLU [BLOCK, 2*I] BF16 -> [BLOCK, I] BF16. Grid: ((BLOCK*I+255)/256, 1, 1), TG: (256, 1, 1).
[[kernel]] void k_q4df_swiglu(
    device const ushort* gu  [[buffer(0)]],
    device ushort* out       [[buffer(1)]],
    constant Q4DfArgs& p     [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    const uint I = uint(p.I), total = uint(p.BLOCK) * I;
    if (gid >= total) return;
    const uint r = gid / I, col = gid - r * I;
    const float g = as_type<float>(uint(gu[size_t(r) * (2u * I) + col]) << 16);
    const float u = as_type<float>(uint(gu[size_t(r) * (2u * I) + I + col]) << 16);
    const float s = float(bfloat(g / (1.0f + metal::precise::exp(-g))));
    out[gid] = df_f32_to_bf16(s * u);
}

// Fused NAX 4-bit draft_lm_head + top-16 over [0, V) for rows 1..MR of hid [BLOCK, K] BF16 (MR <= 7).
// DF_K=K, DF_N=V, DF_GS=GS, DF_SPLIT=MXFP4(0|1), DF_MR=d_max(1..7). Grid: (groups, 1, 1), TG: (128, 1, 1).
// Eliminates writing/reading [d_max, V] logits (5.4 MB/cycle at V=95,744) and separate dflash_top16 launch.
[[kernel]] void k_q4df_head_top16(
    device const uint2* W    [[buffer(0)]],
    device const ushort* S   [[buffer(1)]],
    device const ushort* Bz  [[buffer(2)]],
    device const ushort* X   [[buffer(3)]],
    device float* pval       [[buffer(4)]],
    device uint* pid         [[buffer(5)]],
    constant Q4DfArgs& p     [[buffer(6)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]],
    ushort sg                [[simdgroup_index_in_threadgroup]])
{
    const int K = DF_K, V = DF_N, GS = DF_GS, MR = DF_MR;
    const bool MXFP4 = DF_SPLIT != 0;
    const uint tg = tgid.x;
    const uint groups = uint(p.NCH);
    const uint blk = tg * 4u + uint(sg);
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    threadgroup float scores[7][128];

    if (blk * 32u < uint(V)) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
        auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto cc = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
        for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
        for (short i = 4; i < 8; ++i) ca[i] = 0.0h;

        const device uint2* wp = W + (size_t(blk) * uint(K / 16)) * 32u + lane;
        const size_t sbase = (size_t(blk) * uint(K / GS)) * 32u;
        const bool has0 = fm < MR;
        const device ushort* x0 = X + size_t(has0 ? (1 + fm) : 0) * uint(K) + uint(fn);

        for (int g = 0; g < K / GS; ++g) {
            const device ushort* sp = S + sbase + uint(g) * 32u;
            const float4 s0 = df_bf16x4(*(const device ushort4*)(sp + uint(fn)));
            const float4 s1 = df_bf16x4(*(const device ushort4*)(sp + 16u + uint(fn)));
            float4 b0 = float4(0.0f), b1 = float4(0.0f);
            if (!MXFP4) {
                const device ushort* bp = Bz + sbase + uint(g) * 32u;
                b0 = df_bf16x4(*(const device ushort4*)(bp + uint(fn)));
                b1 = df_bf16x4(*(const device ushort4*)(bp + 16u + uint(fn)));
            }
            for (short t = 0; t < GS / 16; ++t) {
                const int ks = g * (GS / 16) + t;
                const half4 a0 = has0 ? half4(df_bf16x4(*(const device ushort4*)(x0 + ks * 16))) : half4(0.0h);
                for (short i = 0; i < 4; ++i) ca[i] = a0[i];
                const uint2 w = wp[ks * 32];
                if (MXFP4) {
                    for (short i = 0; i < 8; ++i) {
                        cb[i] = half(float(DF_MXFP4[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
                        cb[8 + i] = half(float(DF_MXFP4[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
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
        if (has0) {
            for (short j = 0; j < 4; ++j) {
                const uint c0 = uint(fn) + uint(j), c1 = c0 + 16u;
                scores[fm][uint(sg) * 32u + c0] = (blk * 32u + c0 < uint(V)) ? float(bfloat(cc[j])) : -INFINITY;
                scores[fm][uint(sg) * 32u + c1] = (blk * 32u + c1 < uint(V)) ? float(bfloat(cc[8 + j])) : -INFINITY;
            }
        }
    } else {
        for (int r = 0; r < MR; ++r) scores[r][uint(sg) * 32u + lane] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < MR; r += 4) {
        float lv[4]; uint li[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) * 4u + j;
            lv[j] = scores[r][c];
            li[j] = tg * 128u + c;
        }
        for (uint k = 0u; k < 16u; ++k) {
            float bv = lv[0]; uint bi = li[0];
            for (uint j = 1u; j < 4u; ++j)
                if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; }
            const float top = simd_max(bv);
            const uint top_id = simd_min(bv == top ? bi : 0xffffffffu);
            if (lane == 0u) {
                pval[(size_t(r) * groups + tg) * 16u + k] = top;
                pid[(size_t(r) * groups + tg) * 16u + k] = top_id;
            }
            for (uint j = 0u; j < 4u; ++j)
                if (li[j] == top_id && lv[j] == top) { lv[j] = -INFINITY; li[j] = 0xffffffffu; }
        }
    }
}

// Merge partial top-16 candidates: p.N = total candidates per row, p.K = span per part, p.NCH = parts.
// Grid: (parts, MR, 1), TG: (32, 1, 1).
[[kernel]] void k_q4df_top16_merge(
    device const float* in_val [[buffer(0)]],
    device const uint* in_id   [[buffer(1)]],
    device float* out_val      [[buffer(2)]],
    device uint* out_id        [[buffer(3)]],
    constant Q4DfArgs& p       [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    const uint part = tgid.x, row = tgid.y;
    const uint N = uint(p.N), SPAN = uint(p.K), PARTS = uint(p.NCH);
    const uint begin = part * SPAN, end = min(begin + SPAN, N);
    float v[16]; uint id[16];
    for (uint j = 0u; j < 16u; ++j) { v[j] = -INFINITY; id[j] = 0xffffffffu; }
    float lo = -INFINITY; uint lo_id = 0xffffffffu, lo_at = 0u;
    for (uint c = begin + uint(lane); c < end; c += 32u) {
        const float x = in_val[size_t(row) * N + c];
        const uint xi = in_id[size_t(row) * N + c];
        if (x > lo || (x == lo && xi < lo_id)) {
            for (uint j = 0u; j < 16u; ++j) if (j == lo_at) { v[j] = x; id[j] = xi; }
            lo = v[0]; lo_id = id[0]; lo_at = 0u;
            for (uint j = 1u; j < 16u; ++j)
                if (v[j] < lo || (v[j] == lo && id[j] > lo_id)) { lo = v[j]; lo_id = id[j]; lo_at = j; }
        }
    }
    for (uint k = 0u; k < 16u; ++k) {
        float best = v[0]; uint best_id = id[0];
        for (uint j = 1u; j < 16u; ++j)
            if (v[j] > best || (v[j] == best && id[j] < best_id)) { best = v[j]; best_id = id[j]; }
        const float top = simd_max(best);
        const uint top_id = simd_min(best == top ? best_id : 0xffffffffu);
        if (lane == 0u) {
            out_val[(size_t(row) * PARTS + part) * 16u + k] = top;
            out_id[(size_t(row) * PARTS + part) * 16u + k] = top_id;
        }
        for (uint j = 0u; j < 16u; ++j)
            if (id[j] == top_id && v[j] == top) { v[j] = -INFINITY; id[j] = 0xffffffffu; }
    }
}
)METAL";

struct Q4DfMetalState {
    MTL::Library* lib = nullptr;
    MTL::ComputePipelineState* p_rms = nullptr;
    MTL::ComputePipelineState* p_kv_ring = nullptr;
    MTL::ComputePipelineState* p_ring_adv = nullptr;
    MTL::ComputePipelineState* p_init_x = nullptr;
    MTL::ComputePipelineState* p_bf16_gemv = nullptr;
    MTL::ComputePipelineState* p_conv = nullptr;
    MTL::ComputePipelineState* p_qkv_store = nullptr;
    MTL::ComputePipelineState* p_attn_flash = nullptr;
    MTL::ComputePipelineState* p_attn_merge = nullptr;
    MTL::ComputePipelineState* p_swiglu = nullptr;
    MTL::ComputePipelineState* p_top16_merge = nullptr;
    std::unordered_map<uint64_t, MTL::ComputePipelineState*> nax_cache;
    std::unordered_map<uint64_t, MTL::ComputePipelineState*> head_cache;

    // Reusable scratch buffers (allocated once, evaluated once)
    mx::array enc_buf{0.0f};      // [16, D] BF16 (inject fc + rms output)
    mx::array kv_buf{0.0f};       // [16, 2*G*128] BF16 (inject kv output)
    mx::array x_buf{0.0f};        // [BLOCK, D] BF16
    mx::array norm_buf{0.0f};     // [BLOCK, D] BF16
    mx::array kern_buf{0.0f};     // [BLOCK, 4*D/GROUP] BF16
    mx::array inp_buf{0.0f};      // [BLOCK, D] BF16
    mx::array qkv_buf{0.0f};      // [BLOCK, (H+2*G)*128] BF16
    mx::array q_buf{0.0f};        // [H, BLOCK, 128] BF16
    mx::array att_buf{0.0f};      // [BLOCK, H*128] BF16
    mx::array proj_buf{0.0f};     // [BLOCK, D] BF16
    mx::array gu_buf{0.0f};       // [BLOCK, 2*I] BF16
    mx::array act_buf{0.0f};      // [BLOCK, I] BF16
    mx::array attn_po{0.0f};      // [H, BLOCK, 8, 128] F32
    mx::array attn_pm{0.0f};      // [H, BLOCK, 8] F32
    mx::array attn_pl{0.0f};      // [H, BLOCK, 8] F32
    mx::array dummy_u16{0.0f};    // [4] uint16
    mx::array t16_val{0.0f}, t16_id{0.0f}, t16_val2{0.0f}, t16_id2{0.0f};
    int t16_cap_groups = 0;

    void init(int D, int H, int G, int I, int block, int group) {
        if (lib) return;
        auto& d = mx::metal::device(mx::Device::gpu);
        lib = d.get_library("tqllm_q4df_v2", []() -> std::string { return std::string(kQ4DfMetalSrc); });
        p_rms = d.get_kernel("k_q4df_rms", lib, "k_q4df_rms", {});
        p_kv_ring = d.get_kernel("k_q4df_kv_ring_store", lib, "k_q4df_kv_ring_store", {});
        p_ring_adv = d.get_kernel("k_q4df_ring_advance", lib, "k_q4df_ring_advance", {});
        p_init_x = d.get_kernel("k_q4df_init_x", lib, "k_q4df_init_x", {});
        p_bf16_gemv = d.get_kernel("k_q4df_bf16_gemv_m8", lib, "k_q4df_bf16_gemv_m8", {});
        p_conv = d.get_kernel("k_q4df_conv", lib, "k_q4df_conv", {});
        p_qkv_store = d.get_kernel("k_q4df_qkv_store", lib, "k_q4df_qkv_store", {});
        p_attn_flash = d.get_kernel("k_q4df_attn_flash", lib, "k_q4df_attn_flash", {});
        p_attn_merge = d.get_kernel("k_q4df_attn_merge", lib, "k_q4df_attn_merge", {});
        p_swiglu = d.get_kernel("k_q4df_swiglu", lib, "k_q4df_swiglu", {});
        p_top16_merge = d.get_kernel("k_q4df_top16_merge", lib, "k_q4df_top16_merge", {});

        enc_buf = mx::zeros({16, D}, mx::bfloat16);
        kv_buf = mx::zeros({16, std::max(D, 2 * G * 128)}, mx::bfloat16);
        x_buf = mx::zeros({block, D}, mx::bfloat16);
        norm_buf = mx::zeros({block, D}, mx::bfloat16);
        kern_buf = mx::zeros({block, 4 * D / group}, mx::bfloat16);
        inp_buf = mx::zeros({block, D}, mx::bfloat16);
        qkv_buf = mx::zeros({block, (H + 2 * G) * 128}, mx::bfloat16);
        q_buf = mx::zeros({H, block, 128}, mx::bfloat16);
        att_buf = mx::zeros({block, H * 128}, mx::bfloat16);
        proj_buf = mx::zeros({block, D}, mx::bfloat16);
        gu_buf = mx::zeros({block, 2 * I}, mx::bfloat16);
        act_buf = mx::zeros({block, I}, mx::bfloat16);
        attn_po = mx::zeros({H, block, 8, 128}, mx::float32);
        attn_pm = mx::zeros({H, block, 8}, mx::float32);
        attn_pl = mx::zeros({H, block, 8}, mx::float32);
        dummy_u16 = mx::zeros({4}, mx::uint16);
        t16_val2 = mx::zeros({7, 32 * 16}, mx::float32);
        t16_id2 = mx::zeros({7, 32 * 16}, mx::uint32);
        mx::eval({enc_buf, kv_buf, x_buf, norm_buf, kern_buf, inp_buf, qkv_buf, q_buf,
                  att_buf, proj_buf, gu_buf, act_buf, attn_po, attn_pm, attn_pl, dummy_u16, t16_val2, t16_id2});
    }

    void ensure_head_scratch(int groups) {
        if (groups <= t16_cap_groups) return;
        t16_cap_groups = groups;
        t16_val = mx::zeros({7, groups * 16}, mx::float32);
        t16_id = mx::zeros({7, groups * 16}, mx::uint32);
        mx::eval({t16_val, t16_id});
    }

    MTL::ComputePipelineState* head_pso(int K, int V, int GS, int mxfp4, int mr) {
        int fc[5] = {K, V, GS, mxfp4, mr};
        uint64_t key = 1469598103934665603ull;
        for (int v : fc) key = (key ^ uint64_t(uint32_t(v))) * 1099511628211ull;
        auto it = head_cache.find(key);
        if (it != head_cache.end()) return it->second;
        std::string hash = "k_q4df_head_top16";
        mx::metal::MTLFCList fcl;
        for (int i = 0; i < 5; ++i) {
            hash += "_" + std::to_string(fc[i]);
            fcl.emplace_back(&fc[i], MTL::DataTypeInt, i);
        }
        auto* ps = mx::metal::device(mx::Device::gpu).get_kernel("k_q4df_head_top16", lib, hash, fcl);
        head_cache.emplace(key, ps);
        return ps;
    }

    MTL::ComputePipelineState* nax_pso(int K, int N, int GS, int split, int mr) {
        int fc[5] = {K, N, GS, split, mr};
        uint64_t key = 1469598103934665603ull;
        for (int v : fc) key = (key ^ uint64_t(uint32_t(v))) * 1099511628211ull;
        auto it = nax_cache.find(key);
        if (it != nax_cache.end()) return it->second;
        std::string hash = "k_q4df_nax_m16";
        mx::metal::MTLFCList fcl;
        for (int i = 0; i < 5; ++i) {
            hash += "_" + std::to_string(fc[i]);
            fcl.emplace_back(&fc[i], MTL::DataTypeInt, i);
        }
        auto* ps = mx::metal::device(mx::Device::gpu).get_kernel("k_q4df_nax_m16", lib, hash, fcl);
        nax_cache.emplace(key, ps);
        return ps;
    }

    void enc_nax(mx::metal::CommandEncoder& enc, const NaxAffine& w, const mx::array& x, mx::array& y,
                 const Q4DfArgs& base, int m, int mr) {
        const int K = w.columns, N = w.rows, GS = w.group;
        const int split = nax_affine_splits(w);
        const int bpt = split >= 4 ? 1 : (4 / split);
        const int nblks = N / 32;
        const int tgs = (nblks + bpt - 1) / bpt;
        Q4DfArgs a = base;
        a.M = m; a.K = K; a.N = N; a.GS = GS; a.SPLIT = split; a.MR = mr;
        enc.set_compute_pipeline_state(nax_pso(K, N, GS, split, mr));
        enc.set_input_array(w.words, 0);
        enc.set_input_array(w.scales, 1);
        enc.set_input_array(w.biases, 2);
        enc.set_input_array(x, 3);
        enc.set_output_array(y, 4);
        enc.set_bytes(a, 5);
        const size_t tgm = split > 1 ? size_t(bpt) * size_t(split - 1) * 32u * size_t(mr) * sizeof(float) : 16u;
        enc.set_threadgroup_memory_length(tgm, 0);
        enc.dispatch_threadgroups(MTL::Size(tgs, 1, 1), MTL::Size(32 * bpt * split, 1, 1));
    }
};

struct Q4DfLayerRefs {
    const NaxAffine *kv, *qkv, *o, *gate_up, *down;
    const mx::array *in_norm, *post_norm, *q_norm, *k_norm, *attn_base, *mlp_base, *attn_kern, *mlp_kern;
};

class Q4DfInjectPrimitive final : public mx::Primitive {
public:
    Q4DfInjectPrimitive(
        mx::Stream stream,
        std::shared_ptr<Q4DfMetalState> st,
        Q4DfArgs base,
        const NaxAffine* fc,
        const mx::array* fc_norm,
        std::vector<Q4DfLayerRefs> layers)
        : mx::Primitive(stream), st_(std::move(st)), base_(base), fc_(fc), fc_norm_(fc_norm), layers_(std::move(layers)) {}

    const char* name() const override { return "Q4DfMetalInject"; }
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("Q4DfMetalInject: GPU only");
    }
    bool is_equivalent(const mx::Primitive&) const override { return false; }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        for (auto& o : outputs) o.set_data(mx::allocator::malloc(o.nbytes()));
        auto& enc = mx::metal::get_command_encoder(stream());
        auto& st = *st_;
        const mx::array& feats = inputs[0];
        const mx::array& cnt = inputs[1];
        const mx::array& pos = inputs[2];
        const mx::array& hd = inputs[3];
        const mx::array& fl = inputs[4];
        const int mr = base_.M <= 8 ? 8 : 16;

        // 1. fc + fc_norm -> enc_buf [M, D] BF16
        st.enc_nax(enc, *fc_, feats, st.kv_buf, base_, base_.M, mr);  // reuse kv_buf ([16, 2048]) for pre-norm fc
        enc.set_compute_pipeline_state(st.p_rms);
        enc.set_input_array(st.kv_buf, 0);
        enc.set_input_array(*fc_norm_, 1);
        enc.set_output_array(st.enc_buf, 2);
        enc.set_bytes(base_, 3);
        enc.dispatch_threadgroups(MTL::Size(base_.M, 1, 1), MTL::Size(256, 1, 1));

        // 2. Per-layer kv + fused ring store
        const int L = int(layers_.size());
        for (int l = 0; l < L; ++l) {
            st.enc_nax(enc, *layers_[size_t(l)].kv, st.enc_buf, st.kv_buf, base_, base_.M, mr);
            enc.set_compute_pipeline_state(st.p_kv_ring);
            enc.set_input_array(st.kv_buf, 0);
            enc.set_input_array(*layers_[size_t(l)].k_norm, 1);
            enc.set_input_array(cnt, 2);
            enc.set_input_array(pos, 3);
            enc.set_input_array(hd, 4);
            mx::array k_mut = inputs[5 + size_t(2 * l)];
            mx::array v_mut = inputs[5 + size_t(2 * l + 1)];
            enc.set_output_array(k_mut, 5);  // Y.k (in-place)
            enc.set_output_array(v_mut, 6);  // Y.v (in-place)
            enc.set_bytes(base_, 7);
            enc.dispatch_threadgroups(MTL::Size(1, 2 * base_.G * base_.M, 1), MTL::Size(128, 1, 1));
        }

        // 3. Advance ring head & filled scalars
        enc.set_compute_pipeline_state(st.p_ring_adv);
        enc.set_input_array(cnt, 0);
        enc.set_input_array(hd, 1);
        enc.set_input_array(fl, 2);
        enc.set_output_array(outputs[0], 3);
        enc.set_output_array(outputs[1], 4);
        enc.set_bytes(base_, 5);
        enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
    }

private:
    std::shared_ptr<Q4DfMetalState> st_;
    Q4DfArgs base_;
    const NaxAffine* fc_;
    const mx::array* fc_norm_;
    std::vector<Q4DfLayerRefs> layers_;
};

class Q4DfBackbonePrimitive final : public mx::Primitive {
public:
    Q4DfBackbonePrimitive(
        mx::Stream stream,
        std::shared_ptr<Q4DfMetalState> st,
        Q4DfArgs base,
        const mx::array* mask_row,
        const mx::array* out_norm,
        std::vector<Q4DfLayerRefs> layers,
        const NaxAffine* head_nax = nullptr,
        int head_v = 0,
        int d_max = 0)
        : mx::Primitive(stream), st_(std::move(st)), base_(base), mask_row_(mask_row), out_norm_(out_norm),
          layers_(std::move(layers)), head_nax_(head_nax), head_v_(head_v), d_max_(d_max) {}

    const char* name() const override { return "Q4DfMetalBackbone"; }
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("Q4DfMetalBackbone: GPU only");
    }
    bool is_equivalent(const mx::Primitive&) const override { return false; }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        for (auto& o : outputs) o.set_data(mx::allocator::malloc(o.nbytes()));
        auto& enc = mx::metal::get_command_encoder(stream());
        auto& st = *st_;
        const mx::array& x0 = inputs[0];
        const mx::array& pos = inputs[1];
        const mx::array& fl = inputs[2];

        // 1. Init x_buf = [x0; mask_row x (BLOCK-1)]
        {
            const int tot = base_.BLOCK * base_.D;
            enc.set_compute_pipeline_state(st.p_init_x);
            enc.set_input_array(x0, 0);
            enc.set_input_array(*mask_row_, 1);
            enc.set_output_array(st.x_buf, 2);
            enc.set_bytes(base_, 3);
            enc.dispatch_threadgroups(MTL::Size((tot + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
        }

        const int span = base_.BLOCK + base_.BOUND;
        const int nch = span <= 32 ? 1 : (span <= 256 ? 4 : 8);
        const int conv_tot = base_.BLOCK * base_.D;
        const int swiglu_tot = base_.BLOCK * base_.I;
        const int kern_n = 4 * base_.D / base_.GROUP;

        const int L = int(layers_.size());
        for (int l = 0; l < L; ++l) {
            const auto& Y = layers_[size_t(l)];
            const mx::array& K_ring = inputs[3 + size_t(2 * l)];
            const mx::array& V_ring = inputs[3 + size_t(2 * l + 1)];

            // a. in_norm -> norm_buf
            enc.set_compute_pipeline_state(st.p_rms);
            enc.set_input_array(st.x_buf, 0);
            enc.set_input_array(*Y.in_norm, 1);
            enc.set_output_array(st.norm_buf, 2);
            enc.set_bytes(base_, 3);
            enc.dispatch_threadgroups(MTL::Size(base_.BLOCK, 1, 1), MTL::Size(256, 1, 1));

            // b. attn_kernel -> kern_buf
            {
                Q4DfArgs ak = base_;
                ak.K = base_.D; ak.N = kern_n;
                enc.set_compute_pipeline_state(st.p_bf16_gemv);
                enc.set_input_array(st.norm_buf, 0);
                enc.set_input_array(*Y.attn_kern, 1);
                enc.set_output_array(st.kern_buf, 2);
                enc.set_bytes(ak, 3);
                enc.dispatch_threadgroups(MTL::Size((kern_n + 31) / 32, 1, 1), MTL::Size(128, 1, 1));
            }

            // c. conv(side=0) -> inp_buf
            {
                Q4DfArgs ac = base_;
                ac.SIDE = 0; ac.HAS_RES = 0;
                enc.set_compute_pipeline_state(st.p_conv);
                enc.set_input_array(st.norm_buf, 0);
                enc.set_input_array(st.kern_buf, 1);
                enc.set_input_array(*Y.attn_base, 2);
                enc.set_input_array(st.dummy_u16, 3);
                enc.set_output_array(st.inp_buf, 4);
                enc.set_bytes(ac, 5);
                enc.dispatch_threadgroups(MTL::Size((conv_tot + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
            }

            // d. qkv NAX -> qkv_buf
            st.enc_nax(enc, *Y.qkv, st.inp_buf, st.qkv_buf, base_, base_.BLOCK, 8);

            // e. qkv_store -> q_buf + K_ring/V_ring slots [0, BLOCK)
            enc.set_compute_pipeline_state(st.p_qkv_store);
            enc.set_input_array(st.qkv_buf, 0);
            enc.set_input_array(*Y.q_norm, 1);
            enc.set_input_array(*Y.k_norm, 2);
            enc.set_input_array(pos, 3);
            enc.set_output_array(st.q_buf, 4);
            mx::array k_mut = K_ring, v_mut = V_ring;
            enc.set_output_array(k_mut, 5);
            enc.set_output_array(v_mut, 6);
            enc.set_bytes(base_, 7);
            enc.dispatch_threadgroups(MTL::Size(1, (base_.H + 2 * base_.G) * base_.BLOCK, 1), MTL::Size(128, 1, 1));

            // f. split-KV flash attention -> att_buf [BLOCK, H*128]
            {
                Q4DfArgs aa = base_;
                aa.NCH = nch;
                enc.set_compute_pipeline_state(st.p_attn_flash);
                enc.set_input_array(st.q_buf, 0);
                enc.set_input_array(K_ring, 1);
                enc.set_input_array(V_ring, 2);
                enc.set_input_array(fl, 3);
                enc.set_output_array(st.attn_po, 4);
                enc.set_output_array(st.attn_pm, 5);
                enc.set_output_array(st.attn_pl, 6);
                enc.set_output_array(st.att_buf, 7);
                enc.set_bytes(aa, 8);
                const int gqa = base_.H / base_.G;
                const int ny = (gqa >= 2 && (gqa & 1) == 0) ? (base_.H / 2) : base_.H;
                enc.dispatch_threadgroups(MTL::Size(nch, ny, 1), MTL::Size(32, 1, 1));
                if (nch > 1) {
                    enc.set_compute_pipeline_state(st.p_attn_merge);
                    enc.set_input_array(st.attn_po, 0);
                    enc.set_input_array(st.attn_pm, 1);
                    enc.set_input_array(st.attn_pl, 2);
                    enc.set_output_array(st.att_buf, 3);
                    enc.set_bytes(aa, 4);
                    enc.dispatch_threadgroups(MTL::Size(base_.H, base_.BLOCK, 1), MTL::Size(32, 1, 1));
                }
            }

            // g. o NAX -> proj_buf, then conv(side=1, res=x_buf) -> x_buf (via inp_buf swap or direct: write to norm_buf then? Wait: conv reads x[i-D], so output != input; residual==output is safe!)
            st.enc_nax(enc, *Y.o, st.att_buf, st.proj_buf, base_, base_.BLOCK, 8);
            {
                Q4DfArgs ac = base_;
                ac.SIDE = 1; ac.HAS_RES = 1;
                enc.set_compute_pipeline_state(st.p_conv);
                enc.set_input_array(st.proj_buf, 0);
                enc.set_input_array(st.kern_buf, 1);
                enc.set_input_array(*Y.attn_base, 2);
                enc.set_input_array(st.x_buf, 3);
                enc.set_output_array(st.x_buf, 4);
                enc.set_bytes(ac, 5);
                enc.dispatch_threadgroups(MTL::Size((conv_tot + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
            }

            // h. post_norm -> norm_buf
            enc.set_compute_pipeline_state(st.p_rms);
            enc.set_input_array(st.x_buf, 0);
            enc.set_input_array(*Y.post_norm, 1);
            enc.set_output_array(st.norm_buf, 2);
            enc.set_bytes(base_, 3);
            enc.dispatch_threadgroups(MTL::Size(base_.BLOCK, 1, 1), MTL::Size(256, 1, 1));

            // i. mlp_kernel -> kern_buf
            {
                Q4DfArgs ak = base_;
                ak.K = base_.D; ak.N = kern_n;
                enc.set_compute_pipeline_state(st.p_bf16_gemv);
                enc.set_input_array(st.norm_buf, 0);
                enc.set_input_array(*Y.mlp_kern, 1);
                enc.set_output_array(st.kern_buf, 2);
                enc.set_bytes(ak, 3);
                enc.dispatch_threadgroups(MTL::Size((kern_n + 31) / 32, 1, 1), MTL::Size(128, 1, 1));
            }

            // j. conv(side=0) -> inp_buf
            {
                Q4DfArgs ac = base_;
                ac.SIDE = 0; ac.HAS_RES = 0;
                enc.set_compute_pipeline_state(st.p_conv);
                enc.set_input_array(st.norm_buf, 0);
                enc.set_input_array(st.kern_buf, 1);
                enc.set_input_array(*Y.mlp_base, 2);
                enc.set_input_array(st.dummy_u16, 3);
                enc.set_output_array(st.inp_buf, 4);
                enc.set_bytes(ac, 5);
                enc.dispatch_threadgroups(MTL::Size((conv_tot + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
            }

            // k. gate_up NAX -> gu_buf, swiglu -> act_buf, down NAX -> proj_buf, conv(side=1, res=x_buf) -> x_buf
            st.enc_nax(enc, *Y.gate_up, st.inp_buf, st.gu_buf, base_, base_.BLOCK, 8);
            enc.set_compute_pipeline_state(st.p_swiglu);
            enc.set_input_array(st.gu_buf, 0);
            enc.set_output_array(st.act_buf, 1);
            enc.set_bytes(base_, 2);
            enc.dispatch_threadgroups(MTL::Size((swiglu_tot + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
            st.enc_nax(enc, *Y.down, st.act_buf, st.proj_buf, base_, base_.BLOCK, 8);
            {
                Q4DfArgs ac = base_;
                ac.SIDE = 1; ac.HAS_RES = 1;
                enc.set_compute_pipeline_state(st.p_conv);
                enc.set_input_array(st.proj_buf, 0);
                enc.set_input_array(st.kern_buf, 1);
                enc.set_input_array(*Y.mlp_base, 2);
                enc.set_input_array(st.x_buf, 3);
                enc.set_output_array(st.x_buf, 4);
                enc.set_bytes(ac, 5);
                enc.dispatch_threadgroups(MTL::Size((conv_tot + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
            }
        }

        // 2. Final norm -> outputs[0] [BLOCK, D] BF16
        enc.set_compute_pipeline_state(st.p_rms);
        enc.set_input_array(st.x_buf, 0);
        enc.set_input_array(*out_norm_, 1);
        enc.set_output_array(outputs[0], 2);
        enc.set_bytes(base_, 3);
        enc.dispatch_threadgroups(MTL::Size(base_.BLOCK, 1, 1), MTL::Size(256, 1, 1));

        // 3. Optional fused draft_lm_head + top-16 in the SAME encoder -> outputs[1] ids [d_max, 16], outputs[2] vals [d_max, 16]
        if (head_nax_ && head_v_ >= 16 && d_max_ >= 1 && d_max_ <= 7) {
            const int nb = (head_v_ + 31) / 32;
            const int groups = (nb + 3) / 4;
            Q4DfArgs ah = base_;
            ah.K = head_nax_->columns;
            ah.N = head_v_;
            ah.GS = head_nax_->group;
            ah.NCH = groups;
            ah.MR = d_max_;
            enc.set_compute_pipeline_state(st.head_pso(ah.K, ah.N, ah.GS, int(head_nax_->mxfp4), d_max_));
            enc.set_input_array(head_nax_->words, 0);
            enc.set_input_array(head_nax_->scales, 1);
            enc.set_input_array(head_nax_->biases, 2);
            enc.set_input_array(outputs[0], 3);
            enc.set_output_array(st.t16_val, 4);
            enc.set_output_array(st.t16_id, 5);
            enc.set_bytes(ah, 6);
            enc.dispatch_threadgroups(MTL::Size(groups, 1, 1), MTL::Size(128, 1, 1));

            const int total = groups * 16;
            const int parts1 = std::min(32, std::max(1, (total + 15) / 16));
            if (parts1 > 1) {
                Q4DfArgs m1 = base_;
                m1.N = total;
                m1.K = (total + parts1 - 1) / parts1;
                m1.NCH = parts1;
                enc.set_compute_pipeline_state(st.p_top16_merge);
                enc.set_input_array(st.t16_val, 0);
                enc.set_input_array(st.t16_id, 1);
                enc.set_output_array(st.t16_val2, 2);
                enc.set_output_array(st.t16_id2, 3);
                enc.set_bytes(m1, 4);
                enc.dispatch_threadgroups(MTL::Size(parts1, d_max_, 1), MTL::Size(32, 1, 1));

                Q4DfArgs m2 = base_;
                m2.N = parts1 * 16;
                m2.K = parts1 * 16;
                m2.NCH = 1;
                enc.set_compute_pipeline_state(st.p_top16_merge);
                enc.set_input_array(st.t16_val2, 0);
                enc.set_input_array(st.t16_id2, 1);
                enc.set_output_array(outputs[2], 2);  // unary_tail [d_max, 16] F32
                enc.set_output_array(outputs[1], 3);  // ids_tail [d_max, 16] uint32
                enc.set_bytes(m2, 4);
                enc.dispatch_threadgroups(MTL::Size(1, d_max_, 1), MTL::Size(32, 1, 1));
            } else {
                Q4DfArgs m2 = base_;
                m2.N = total;
                m2.K = total;
                m2.NCH = 1;
                enc.set_compute_pipeline_state(st.p_top16_merge);
                enc.set_input_array(st.t16_val, 0);
                enc.set_input_array(st.t16_id, 1);
                enc.set_output_array(outputs[2], 2);
                enc.set_output_array(outputs[1], 3);
                enc.set_bytes(m2, 4);
                enc.dispatch_threadgroups(MTL::Size(1, d_max_, 1), MTL::Size(32, 1, 1));
            }
        }
    }

private:
    std::shared_ptr<Q4DfMetalState> st_;
    Q4DfArgs base_;
    const mx::array* mask_row_;
    const mx::array* out_norm_;
    std::vector<Q4DfLayerRefs> layers_;
    const NaxAffine* head_nax_ = nullptr;
    int head_v_ = 0;
    int d_max_ = 0;
};

struct Q4TreeWalkArgs {
    uint32_t ids[16];
    int32_t parents[16];
    int32_t nodes;
    int32_t R;
    int32_t feat_w;
    int32_t pad;
};
static_assert(sizeof(Q4TreeWalkArgs) % 16 == 0, "Q4TreeWalkArgs must be 16-byte aligned");

static constexpr const char* kQ4TwMetalSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Q4TreeWalkArgs {
    uint32_t ids[16];
    int32_t parents[16];
    int32_t nodes;
    int32_t R;
    int32_t feat_w;
    int32_t pad;
};

[[kernel]] void k_q4tw_walk(
    device const uint* ch       [[buffer(0)]],
    device const int* pos       [[buffer(1)]],
    device int* out_acc         [[buffer(2)]],
    device int* out_rows        [[buffer(3)]],
    device uint* out_anchor     [[buffer(4)]],
    device int* out_pos         [[buffer(5)]],
    device int* out_kept        [[buffer(6)]],
    constant Q4TreeWalkArgs& p  [[buffer(7)]],
    uint tid                    [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int kept[16];
    for (int i = 0; i < 16; ++i) kept[i] = 0;
    int cur = 0;
    int acc = 0;
    for (int r = 1; r < p.nodes; ++r) {
        if (p.parents[r] == cur && p.ids[r] == ch[cur]) {
            cur = r;
            ++acc;
            if (acc < 16) kept[acc] = r;
        }
    }
    out_acc[0] = acc;
    out_rows[0] = acc + 1;
    out_anchor[0] = ch[cur];
    out_pos[0] = pos[0] + acc + 1;
    for (int i = 0; i < p.R; ++i) out_kept[i] = kept[i];
}

[[kernel]] void k_q4tw_gather_bf16(
    device const ushort* feats  [[buffer(0)]],
    device const int* kept      [[buffer(1)]],
    device ushort* out_feats    [[buffer(2)]],
    constant Q4TreeWalkArgs& p  [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    const int col4 = int(gid.x);
    const int row = int(gid.y);
    if (col4 * 4 >= p.feat_w || row >= p.R) return;
    const int src = kept[row];
    const device ushort4* s = (const device ushort4*)(feats + size_t(src) * size_t(p.feat_w));
    device ushort4* d = (device ushort4*)(out_feats + size_t(row) * size_t(p.feat_w));
    d[col4] = s[col4];
}
)METAL";

struct Q4TwState {
    MTL::ComputePipelineState* p_walk = nullptr;
    MTL::ComputePipelineState* p_gather = nullptr;
    static Q4TwState& get() {
        static Q4TwState s;
        return s;
    }
private:
    Q4TwState() {
        auto& dev = mx::metal::device(mx::Device::gpu);
        auto* lib = dev.get_library("tq_q4_tree_walk", []() -> std::string { return std::string(kQ4TwMetalSrc); });
        if (!lib) throw std::runtime_error("tq_q4_tree_walk: Metal library compile failed");
        p_walk = dev.get_kernel("k_q4tw_walk", lib);
        p_gather = dev.get_kernel("k_q4tw_gather_bf16", lib);
    }
};

class Q4TreeWalkPrimitive final : public mx::Primitive {
public:
    Q4TreeWalkPrimitive(mx::Stream stream, Q4TreeWalkArgs args)
        : mx::Primitive(stream), args_(args) {}
    const char* name() const override { return "Q4TreeWalkGather"; }
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("Q4TreeWalkGather: GPU only");
    }
    bool is_equivalent(const mx::Primitive&) const override { return false; }
    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        for (auto& o : outputs) o.set_data(mx::allocator::malloc(o.nbytes()));
        auto& enc = mx::metal::get_command_encoder(stream());
        auto& st = Q4TwState::get();
        enc.set_compute_pipeline_state(st.p_walk);
        enc.set_input_array(inputs[0], 0);
        enc.set_input_array(inputs[2], 1);
        enc.set_output_array(outputs[0], 2);
        enc.set_output_array(outputs[1], 3);
        enc.set_output_array(outputs[2], 4);
        enc.set_output_array(outputs[3], 5);
        enc.set_output_array(outputs[5], 6);
        enc.set_bytes(args_, 7);
        enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(32, 1, 1));

        enc.set_compute_pipeline_state(st.p_gather);
        enc.set_input_array(inputs[1], 0);
        enc.set_input_array(outputs[5], 1);
        enc.set_output_array(outputs[4], 2);
        enc.set_bytes(args_, 3);
        const int n4 = args_.feat_w / 4;
        enc.dispatch_threadgroups(MTL::Size((n4 + 255) / 256, args_.R, 1), MTL::Size(256, 1, 1));
    }
private:
    Q4TreeWalkArgs args_;
};

inline Q4TreeWalkOut q4_tree_walk_gather_impl(const mx::array& choices,
                                              const mx::array& features,
                                              const mx::array& position,
                                              const std::vector<uint32_t>& ids,
                                              const std::vector<int32_t>& parents,
                                              int out_rows) {
    const int nodes = int(ids.size());
    if (nodes < 1 || nodes > 16 || int(parents.size()) != nodes || out_rows < 1 || out_rows > 16 ||
        choices.ndim() != 1 || choices.shape(0) != nodes || features.ndim() != 2 || features.shape(0) != nodes ||
        (features.shape(1) & 3) != 0)
        throw std::invalid_argument("q4_tree_walk_gather: invalid shapes");
    Q4TreeWalkArgs a{};
    a.nodes = nodes;
    a.R = out_rows;
    a.feat_w = features.shape(1);
    for (int i = 0; i < nodes; ++i) { a.ids[i] = ids[size_t(i)]; a.parents[i] = parents[size_t(i)]; }
    auto ch = contig_rc(choices.dtype() == mx::uint32 ? choices : mx::astype(choices, mx::uint32));
    auto ft = contig_rc(features.dtype() == mx::bfloat16 ? features : mx::astype(features, mx::bfloat16));
    auto ps = contig_rc(position.dtype() == mx::int32 ? position : mx::astype(position, mx::int32));
    auto stream = mx::default_stream(mx::Device::gpu);
    auto prim = std::make_shared<Q4TreeWalkPrimitive>(stream, a);
    auto outs = mx::array::make_arrays(
        {{}, {}, {}, {}, {out_rows, a.feat_w}, {out_rows}},
        {mx::int32, mx::int32, mx::uint32, mx::int32, mx::bfloat16, mx::int32},
        prim, {ch, ft, ps});
    return Q4TreeWalkOut{std::move(outs[0]), std::move(outs[1]), std::move(outs[2]),
                         std::move(outs[3]), std::move(outs[4])};
}

}  // namespace
