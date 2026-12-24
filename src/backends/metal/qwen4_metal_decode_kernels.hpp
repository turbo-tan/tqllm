#pragma once

inline constexpr const char* kQ4DecodeMetalBody = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
typedef bfloat bfloat16_t;

struct Q4DArgs {
    int32_t M;
    int32_t K;
    int32_t N;
    int32_t H;
    int32_t HC;
    int32_t HC_LOW;
    int32_t GS;
    int32_t BLOCKS;
    int32_t SPLIT;
    int32_t MXFP4;
    int32_t TQ4;
    int32_t BITS;
    int32_t WMODE;
    int32_t OMODE;
    int32_t HAS_INJ;
    int32_t DF_SLOT;
    int32_t DF_COLS;
    int32_t HEADS;
    int32_t KVH;
    int32_t GQA;
    int32_t HD;
    int32_t ROT;
    int32_t KH;
    int32_t VH;
    int32_t DK;
    int32_t WIDTH;
    int32_t ZWIDTH;
    int32_t ZOFF;
    int32_t ABF;
    int32_t CAPTURE;
    int32_t TREE;
    int32_t PRE;
    int32_t L;
    int32_t CAP;
    int32_t CH;
    int32_t NCH;
    int32_t E;
    int32_t TOPK;
    int32_t HAS_SW;
    int32_t WRITE_NORM;
    float eps;
    float theta;
    float qscale;
    float attn_scale;
    int32_t XMODE;
    int32_t BOUND;
    int32_t C_OFF;
    int32_t pad[1];
};

struct Q4GdnReplayArgs {
    uint32_t count;
    uint32_t pad[3];
    int32_t rows[32];
};

// Per-dispatch specialisation: the host compiles every kernel with these function constants set to the dispatch's
// Q4DArgs values (Impl::pso), as MLX compiles its kernels with template constants: constant loop bounds and folded
// branches, same operations in the same order. An undefined constant (M when not specialised) reads Q4DArgs.
constant int q4g_K [[function_constant(20)]];
#define Q4G_K (is_function_constant_defined(q4g_K) ? q4g_K : p.K)
constant int q4g_N [[function_constant(21)]];
#define Q4G_N (is_function_constant_defined(q4g_N) ? q4g_N : p.N)
constant int q4g_H [[function_constant(22)]];
#define Q4G_H (is_function_constant_defined(q4g_H) ? q4g_H : p.H)
constant int q4g_HC [[function_constant(23)]];
#define Q4G_HC (is_function_constant_defined(q4g_HC) ? q4g_HC : p.HC)
constant int q4g_HC_LOW [[function_constant(24)]];
#define Q4G_HC_LOW (is_function_constant_defined(q4g_HC_LOW) ? q4g_HC_LOW : p.HC_LOW)
constant int q4g_GS [[function_constant(25)]];
#define Q4G_GS (is_function_constant_defined(q4g_GS) ? q4g_GS : p.GS)
constant int q4g_BLOCKS [[function_constant(26)]];
#define Q4G_BLOCKS (is_function_constant_defined(q4g_BLOCKS) ? q4g_BLOCKS : p.BLOCKS)
constant int q4g_SPLIT [[function_constant(27)]];
#define Q4G_SPLIT (is_function_constant_defined(q4g_SPLIT) ? q4g_SPLIT : p.SPLIT)
constant int q4g_MXFP4 [[function_constant(28)]];
#define Q4G_MXFP4 (is_function_constant_defined(q4g_MXFP4) ? q4g_MXFP4 : p.MXFP4)
constant int q4g_TQ4 [[function_constant(29)]];
#define Q4G_TQ4 (is_function_constant_defined(q4g_TQ4) ? q4g_TQ4 : p.TQ4)
constant int q4g_BITS [[function_constant(30)]];
#define Q4G_BITS (is_function_constant_defined(q4g_BITS) ? q4g_BITS : p.BITS)
constant int q4g_WMODE [[function_constant(31)]];
#define Q4G_WMODE (is_function_constant_defined(q4g_WMODE) ? q4g_WMODE : p.WMODE)
constant int q4g_OMODE [[function_constant(32)]];
#define Q4G_OMODE (is_function_constant_defined(q4g_OMODE) ? q4g_OMODE : p.OMODE)
constant int q4g_HAS_INJ [[function_constant(33)]];
#define Q4G_HAS_INJ (is_function_constant_defined(q4g_HAS_INJ) ? q4g_HAS_INJ : p.HAS_INJ)
constant int q4g_DF_COLS [[function_constant(34)]];
#define Q4G_DF_COLS (is_function_constant_defined(q4g_DF_COLS) ? q4g_DF_COLS : p.DF_COLS)
constant int q4g_HEADS [[function_constant(35)]];
#define Q4G_HEADS (is_function_constant_defined(q4g_HEADS) ? q4g_HEADS : p.HEADS)
constant int q4g_KVH [[function_constant(36)]];
#define Q4G_KVH (is_function_constant_defined(q4g_KVH) ? q4g_KVH : p.KVH)
constant int q4g_GQA [[function_constant(37)]];
#define Q4G_GQA (is_function_constant_defined(q4g_GQA) ? q4g_GQA : p.GQA)
constant int q4g_HD [[function_constant(38)]];
#define Q4G_HD (is_function_constant_defined(q4g_HD) ? q4g_HD : p.HD)
constant int q4g_ROT [[function_constant(39)]];
#define Q4G_ROT (is_function_constant_defined(q4g_ROT) ? q4g_ROT : p.ROT)
constant int q4g_KH [[function_constant(40)]];
#define Q4G_KH (is_function_constant_defined(q4g_KH) ? q4g_KH : p.KH)
constant int q4g_VH [[function_constant(41)]];
#define Q4G_VH (is_function_constant_defined(q4g_VH) ? q4g_VH : p.VH)
constant int q4g_DK [[function_constant(42)]];
#define Q4G_DK (is_function_constant_defined(q4g_DK) ? q4g_DK : p.DK)
constant int q4g_WIDTH [[function_constant(43)]];
#define Q4G_WIDTH (is_function_constant_defined(q4g_WIDTH) ? q4g_WIDTH : p.WIDTH)
constant int q4g_ZWIDTH [[function_constant(44)]];
#define Q4G_ZWIDTH (is_function_constant_defined(q4g_ZWIDTH) ? q4g_ZWIDTH : p.ZWIDTH)
constant int q4g_ZOFF [[function_constant(45)]];
#define Q4G_ZOFF (is_function_constant_defined(q4g_ZOFF) ? q4g_ZOFF : p.ZOFF)
constant int q4g_ABF [[function_constant(46)]];
#define Q4G_ABF (is_function_constant_defined(q4g_ABF) ? q4g_ABF : p.ABF)
constant int q4g_CAPTURE [[function_constant(47)]];
#define Q4G_CAPTURE (is_function_constant_defined(q4g_CAPTURE) ? q4g_CAPTURE : p.CAPTURE)
constant int q4g_TREE [[function_constant(48)]];
#define Q4G_TREE (is_function_constant_defined(q4g_TREE) ? q4g_TREE : p.TREE)
constant int q4g_E [[function_constant(49)]];
#define Q4G_E (is_function_constant_defined(q4g_E) ? q4g_E : p.E)
constant int q4g_TOPK [[function_constant(50)]];
#define Q4G_TOPK (is_function_constant_defined(q4g_TOPK) ? q4g_TOPK : p.TOPK)
constant int q4g_HAS_SW [[function_constant(51)]];
#define Q4G_HAS_SW (is_function_constant_defined(q4g_HAS_SW) ? q4g_HAS_SW : p.HAS_SW)
constant int q4g_WRITE_NORM [[function_constant(52)]];
#define Q4G_WRITE_NORM (is_function_constant_defined(q4g_WRITE_NORM) ? q4g_WRITE_NORM : p.WRITE_NORM)
constant int q4g_XMODE [[function_constant(53)]];
#define Q4G_XMODE (is_function_constant_defined(q4g_XMODE) ? q4g_XMODE : p.XMODE)
constant int q4g_M [[function_constant(54)]];
#define Q4G_M (is_function_constant_defined(q4g_M) ? q4g_M : p.M)

constant half Q4D_MXFP4[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};
constant half Q4D_TQ4[16] = {
    -8.0h, -7.0h, -6.0h, -5.0h, -4.0h, -3.0h, -2.0h, -1.0h,
    0.0h, 1.0h, 2.0h, 3.0h, 4.0h, 5.0h, 6.0h, 7.0h
};

constant half Q4D_TQ4N[16] = {6.0h, 18.0h, 31.0h, 44.0h, 58.0h, 75.0h, 96.0h, 127.0h,
                              -6.0h, -18.0h, -31.0h, -44.0h, -58.0h, -75.0h, -96.0h, -127.0h};
inline float q4d_e8m0(uint u) {
    return as_type<float>(u << 23);
}
inline float4 q4d_e8m0x4(uchar4 u) {
    return float4(as_type<float>(uint(u.x) << 23), as_type<float>(uint(u.y) << 23),
                  as_type<float>(uint(u.z) << 23), as_type<float>(uint(u.w) << 23));
}
// MLX's log1p (kernels/utils.h), which gdn_step_fused's softplus uses
inline float q4d_log1p(float x) {
    const float xp1 = 1.0f + x;
    if (xp1 == FLT_MAX) return FLT_MAX;
    if (xp1 == 1.0f) return x;
    return x * (metal::log(xp1) / (xp1 - 1.0f));
}
inline float q4d_bf16(ushort u) {
    return as_type<float>(uint(u) << 16);
}
inline float4 q4d_bf16x4(ushort4 u) {
    return float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                  as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
}

template <bool MX>
inline void q4d_decode_cb(uint2 w, float4 s0, float4 s1, float4 b0, float4 b1, thread half* dst) {
    if (MX) {
        for (short i = 0; i < 8; ++i) {
            dst[i] = half(float(Q4D_MXFP4[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
            dst[8 + i] = half(float(Q4D_MXFP4[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
        }
    } else {
        for (short i = 0; i < 8; ++i) {
            dst[i] = half(fma(float((w.x >> (4 * i)) & 15u), s0[i & 3], b0[i & 3]));
            dst[8 + i] = half(fma(float((w.y >> (4 * i)) & 15u), s1[i & 3], b1[i & 3]));
        }
    }
}

// 1. HC RMSNorm: res [M, HC, H] F32, gamma [HC, H] F32 -> norm [M, HC, H] F32
[[kernel]] void k_q4d_hc_norm(  // a port of qwen4_hc_norm (tqllm_qwen4_hc_norm4): 256 threads, 8 partials in order
    device const float4* R [[buffer(0)]],
    device const float4* G [[buffer(1)]],
    device float4* Y [[buffer(2)]],
    constant Q4DArgs& p [[buffer(3)]],
    device half4* Y16 [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint h4 = uint(Q4G_H) >> 2;
    const uint s = row % uint(Q4G_HC);
    const size_t rbase = size_t(row) * h4;
    const size_t gbase = size_t(s) * h4;
    float ss = 0.0f;
    for (uint j = tid; j < h4; j += 256u) {
        const float4 v = R[rbase + j];
        ss += dot(v, v);
    }
    const float ssum = simd_sum(ss);
    threadgroup float part[8];
    if (lane == 0u) part[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < 8u; ++i) total += part[i];
    const float inv = rsqrt(total / float(Q4G_H) + p.eps);
    for (uint j = tid; j < h4; j += 256u) {
        const float4 yn = (R[rbase + j] * inv) * G[gbase + j];
        Y[rbase + j] = yn;
        Y16[rbase + j] = half4(yn);
    }
}

// 2. HC Combine + Next Norm: res_in [M, HC, H] F32 + blk [M, H] * 2*sig(inj/HC) -> res_out, norm_out, norm_half.
// One 64-thread (2-simdgroup) threadgroup per (token, stream): M*4 TGs (32 TGs for M=8) across all 20 cores, bit-exact.
[[kernel]] void k_q4d_hc_combine_norm(
    device const float4* R [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* INJ [[buffer(2)]],
    device const float4* G [[buffer(3)]],
    device float4* YR [[buffer(4)]],
    device float4* YN [[buffer(5)]],
    constant Q4DArgs& p [[buffer(6)]],
    device half4* YN16 [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg_sub [[simdgroup_index_in_threadgroup]])
{
    const uint t = row >> 2, stream = row & 3u;
    const uint h4 = uint(Q4G_H) >> 2;
    const float scatter = 2.0f / (1.0f + exp(-INJ[row] * 0.25f));
    const size_t rbase = size_t(row) * h4;
    const size_t bbase = size_t(t) * h4;
    device const float4* gr = G + size_t(stream) * h4;
    float4 reg[8];
    float ss = 0.0f;
    const uint j0 = uint(sg_sub) * 32u + uint(lane);
    const uint IT = (h4 + 63u) / 64u;
    for (uint it = 0u; it < IT; ++it) {
        const uint j = j0 + it * 64u;
        if (j < h4) {
            const float4 rv = R[rbase + j];
            const float4 bv = Q4G_WMODE == 1 ? float4(((device const half4*)B)[bbase + j]) : ((device const float4*)B)[bbase + j];
            const float4 rn = fma(bv, float4(scatter), rv);
            reg[it] = rn;
            ss += dot(rn, rn);
        }
    }
    if (!Q4G_WRITE_NORM) {
        for (uint it = 0u; it < IT; ++it) {
            const uint j = j0 + it * 64u;
            if (j < h4) YR[rbase + j] = reg[it];
        }
        return;
    }
    const float ssum = simd_sum(ss);
    threadgroup float part[2];
    if (lane == 0u) part[sg_sub] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = part[0] + part[1];
    const float inv = rsqrt(total / float(Q4G_H) + p.eps);
    for (uint it = 0u; it < IT; ++it) {
        const uint j = j0 + it * 64u;
        if (j < h4) {
            const float4 rn = reg[it];
            const float4 yn = (rn * inv) * gr[j];
            YR[rbase + j] = rn;
            YN[rbase + j] = yn;
            YN16[rbase + j] = half4(yn);
        }
    }
}

// 3. HC Down + Inject (+ silu(low / HC)) for 1 <= M <= 16: X [M, K] F32, W [(HC_LOW+HC) or HC_LOW, K] 4-bit or dense
[[kernel]] void k_q4d_hc_down_inject(
    device const float4* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]],
    device const ushort* B [[buffer(3)]],
    device float* LOW [[buffer(4)]],
    device float* INJ [[buffer(5)]],
    constant Q4DArgs& p [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint TO = 2u, SGL = 8u;
    const uint O = uint(Q4G_HC_LOW + (Q4G_HAS_INJ ? Q4G_HC : 0));
    const uint o0 = tgid_x * TO;
    if (o0 >= O) return;
    const uint K = uint(Q4G_K), ks = K / SGL;
    const uint c0 = uint(sg) * ks, c1 = c0 + ks;
    const uint k4 = K >> 2;
    const uint M = uint(Q4G_M);

    float acc[2][16];
    for (uint r = 0u; r < TO; ++r) {
        for (uint t = 0u; t < M; ++t) acc[r][t] = 0.0f;
    }

    if (Q4G_BITS == 4) {
        const uint wstride = K >> 3, sstride = K / uint(Q4G_GS);
        for (uint r = 0u; r < TO; ++r) {
            const uint o = o0 + r;
            if (o >= O) break;
            device const uint* wrow = (device const uint*)W + size_t(o) * wstride;
            for (uint c = c0 + lane * 16u; c < c1; c += 512u) {
                const uint2 cw = *(device const uint2*)(wrow + (c >> 3));
                const uint g = c / uint(Q4G_GS);
                float sc, bi = 0.0f;
                if (Q4G_MXFP4) {
                    sc = q4d_e8m0(uint(S[size_t(o) * sstride + g]));
                } else {
                    sc = q4d_bf16(((device const ushort*)S)[size_t(o) * sstride + g]);
                    bi = q4d_bf16(B[size_t(o) * sstride + g]);
                }
                const uint x4_off = c >> 2;
                for (uint t = 0u; t < M; ++t) {
                    device const float4* xr = X + size_t(t) * k4 + x4_off;
                    float4 d4 = 0.0f, sx4 = 0.0f;
                    if (Q4G_MXFP4) {
                        for (uint w = 0u; w < 4u; ++w) {
                            const float4 xv = xr[w];
                            const uint word = w < 2u ? cw.x : cw.y;
                            const uint sh = (w & 1u) * 16u;
                            d4.x = fma(xv.x, float(Q4D_MXFP4[(word >> (sh + 0u)) & 15u]), d4.x);
                            d4.y = fma(xv.y, float(Q4D_MXFP4[(word >> (sh + 4u)) & 15u]), d4.y);
                            d4.z = fma(xv.z, float(Q4D_MXFP4[(word >> (sh + 8u)) & 15u]), d4.z);
                            d4.w = fma(xv.w, float(Q4D_MXFP4[(word >> (sh + 12u)) & 15u]), d4.w);
                        }
                        acc[r][t] += ((d4.x + d4.y) + (d4.z + d4.w)) * sc;
                    } else {
                        for (uint w = 0u; w < 4u; ++w) {
                            const float4 xv = xr[w];
                            sx4 += xv;
                            const uint word = w < 2u ? cw.x : cw.y;
                            const uint sh = (w & 1u) * 16u;
                            d4.x = fma(xv.x, float((word >> (sh + 0u)) & 15u), d4.x);
                            d4.y = fma(xv.y, float((word >> (sh + 4u)) & 15u), d4.y);
                            d4.z = fma(xv.z, float((word >> (sh + 8u)) & 15u), d4.z);
                            d4.w = fma(xv.w, float((word >> (sh + 12u)) & 15u), d4.w);
                        }
                        acc[r][t] += fma((d4.x + d4.y) + (d4.z + d4.w), sc, ((sx4.x + sx4.y) + (sx4.z + sx4.w)) * bi);
                    }
                }
            }
        }
    } else {
        for (uint r = 0u; r < TO; ++r) {
            const uint o = o0 + r;
            if (o >= O) break;
            for (uint c = c0 + lane * 16u; c < c1; c += 512u) {
                float4 wv[4];
                if (Q4G_WMODE == 1) {
                    device const half4* wr = (device const half4*)W + size_t(o) * k4 + (c >> 2);
                    for (uint w = 0u; w < 4u; ++w) wv[w] = float4(wr[w]);
                } else if (Q4G_WMODE == 2) {
                    device const ushort4* wr = (device const ushort4*)W + size_t(o) * k4 + (c >> 2);
                    for (uint w = 0u; w < 4u; ++w) wv[w] = q4d_bf16x4(wr[w]);
                } else {
                    device const float4* wr = (device const float4*)W + size_t(o) * k4 + (c >> 2);
                    for (uint w = 0u; w < 4u; ++w) wv[w] = wr[w];
                }
                const uint x4_off = c >> 2;
                for (uint t = 0u; t < M; ++t) {
                    device const float4* xr = X + size_t(t) * k4 + x4_off;
                    float4 d4 = 0.0f;
                    for (uint w = 0u; w < 4u; ++w) d4 += xr[w] * wv[w];
                    acc[r][t] += (d4.x + d4.y) + (d4.z + d4.w);
                }
            }
        }
    }

    threadgroup float red[16 * 2 * 8];
    for (uint r = 0u; r < TO; ++r) {
        if (o0 + r >= O) break;
        for (uint t = 0u; t < M; ++t) {
            const float ssum = simd_sum(acc[r][t]);
            if (lane == 0u) red[(t * TO + r) * SGL + sg] = ssum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint idx = uint(sg) * 32u + lane;
    if (idx < M * TO) {
        const uint t = idx / TO, r = idx % TO;
        const uint o = o0 + r;
        if (o < O) {
            float tot = red[(t * TO + r) * SGL];
            for (uint sp = 1u; sp < SGL; ++sp) tot += red[(t * TO + r) * SGL + sp];
            if (o < uint(Q4G_HC_LOW)) {
                const float v = tot / float(Q4G_HC);
                LOW[size_t(t) * uint(Q4G_HC_LOW) + o] = v / (1.0f + exp(-v));
            } else {
                INJ[size_t(t) * uint(Q4G_HC) + (o - uint(Q4G_HC_LOW))] = tot;
            }
        }
    }
}

// 4. HC Up + Mix (optional DFlash tap save): X [M, HC, H] F32, LOW [M, HC_LOW] F32 -> Y [M, H] (half if OMODE==1)
[[kernel]] void k_q4d_hc_up_mix(
    device const float4* X [[buffer(0)]],
    device const float4* LOW [[buffer(1)]],
    device const uchar* W [[buffer(2)]],
    device const uchar* S [[buffer(3)]],
    device const ushort* B [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    device ushort* DF [[buffer(6)]],
    constant Q4DArgs& p [[buffer(7)]],
    device half4* Y16 [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint t0 = tgid.y * 8u;
    const uint n_loc = min(8u, uint(Q4G_M) - t0);
    const uint tid = tid3.x;
    const uint col4 = tgid.x * 64u + tid;
    const uint h4 = uint(Q4G_H) >> 2;
    const uint k4 = uint(Q4G_HC_LOW) >> 2;
    const uint w8 = uint(Q4G_HC_LOW) >> 3;
    const uint gs_s = uint(Q4G_HC_LOW) / uint(Q4G_GS);

    threadgroup float l_sh[8 * 128 * 4];
    for (uint i = tid; i < n_loc * k4; i += 64u) {
        const uint tl = i / k4, j4 = i % k4;
        ((threadgroup float4*)l_sh)[i] = LOW[size_t(t0 + tl) * k4 + j4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col4 >= h4) return;

    float4 sum[8];
    for (uint tl = 0u; tl < n_loc; ++tl) sum[tl] = float4(0.0f);

    for (uint c = 0u; c < uint(Q4G_HC); ++c) {
        float4 lg[8];
        for (uint tl = 0u; tl < n_loc; ++tl) lg[tl] = float4(0.0f);
        for (uint lane_r = 0u; lane_r < 4u; ++lane_r) {
            const uint row = c * uint(Q4G_H) + col4 * 4u + lane_r;
            if (Q4G_BITS == 4) {
                device const uint* wrow = (device const uint*)W + size_t(row) * w8;
                for (uint g = 0u; g < gs_s; ++g) {
                    float sc, bi = 0.0f;
                    if (Q4G_MXFP4) {
                        sc = q4d_e8m0(uint(S[size_t(row) * gs_s + g]));
                    } else {
                        sc = q4d_bf16(((device const ushort*)S)[size_t(row) * gs_s + g]);
                        bi = q4d_bf16(B[size_t(row) * gs_s + g]);
                    }
                    const uint kbeg = g * uint(Q4G_GS) >> 3, kend = kbeg + (uint(Q4G_GS) >> 3);
                    for (uint kw = kbeg; kw < kend; ++kw) {
                        const uint cw = wrow[kw];
                        for (uint tl = 0u; tl < n_loc; ++tl) {
                            threadgroup const float4* lp = (threadgroup const float4*)(l_sh + tl * uint(Q4G_HC_LOW) + (kw << 3));
                            const float4 x0 = lp[0], x1 = lp[1];
                            if (Q4G_MXFP4) {
                                float d = 0.0f;
                                d = fma(x0.x, float(Q4D_MXFP4[(cw >> 0u) & 15u]), d);
                                d = fma(x0.y, float(Q4D_MXFP4[(cw >> 4u) & 15u]), d);
                                d = fma(x0.z, float(Q4D_MXFP4[(cw >> 8u) & 15u]), d);
                                d = fma(x0.w, float(Q4D_MXFP4[(cw >> 12u) & 15u]), d);
                                d = fma(x1.x, float(Q4D_MXFP4[(cw >> 16u) & 15u]), d);
                                d = fma(x1.y, float(Q4D_MXFP4[(cw >> 20u) & 15u]), d);
                                d = fma(x1.z, float(Q4D_MXFP4[(cw >> 24u) & 15u]), d);
                                d = fma(x1.w, float(Q4D_MXFP4[(cw >> 28u) & 15u]), d);
                                lg[tl][lane_r] += d * sc;
                            } else {
                                float d = 0.0f;
                                const float4 s4 = x0 + x1;
                                const float sx = (s4.x + s4.y) + (s4.z + s4.w);
                                d = fma(x0.x, float((cw >> 0u) & 15u), d);
                                d = fma(x0.y, float((cw >> 4u) & 15u), d);
                                d = fma(x0.z, float((cw >> 8u) & 15u), d);
                                d = fma(x0.w, float((cw >> 12u) & 15u), d);
                                d = fma(x1.x, float((cw >> 16u) & 15u), d);
                                d = fma(x1.y, float((cw >> 20u) & 15u), d);
                                d = fma(x1.z, float((cw >> 24u) & 15u), d);
                                d = fma(x1.w, float((cw >> 28u) & 15u), d);
                                lg[tl][lane_r] += fma(d, sc, sx * bi);
                            }
                        }
                    }
                }
            } else {
                for (uint j = 0u; j < k4; ++j) {
                    float4 wv;
                    if (Q4G_WMODE == 1) wv = float4(((device const half4*)W)[size_t(row) * k4 + j]);
                    else if (Q4G_WMODE == 2) wv = q4d_bf16x4(((device const ushort4*)W)[size_t(row) * k4 + j]);
                    else wv = ((device const float4*)W)[size_t(row) * k4 + j];
                    for (uint tl = 0u; tl < n_loc; ++tl) {
                        const float4 xv = ((threadgroup const float4*)(l_sh + tl * uint(Q4G_HC_LOW)))[j];
                        lg[tl][lane_r] += dot(xv, wv);
                    }
                }
            }
        }
        for (uint tl = 0u; tl < n_loc; ++tl) {
            const float4 xv = X[(size_t(t0 + tl) * uint(Q4G_HC) + c) * h4 + col4];
            sum[tl] += xv / (float4(1.0f) + exp(-lg[tl]));
        }
    }

    for (uint tl = 0u; tl < n_loc; ++tl) {
        const float4 outv = sum[tl] / float(Q4G_HC);
        const size_t oidx = size_t(t0 + tl) * h4 + col4;
        if (Q4G_OMODE == 3) { ((device float4*)Y)[oidx] = outv; Y16[oidx] = half4(outv); }  // F32 + F16 copy
        else if (Q4G_OMODE == 1) ((device half4*)Y)[oidx] = half4(outv);
        else if (Q4G_OMODE == 2) ((device ushort4*)Y)[oidx] = ushort4(as_type<ushort>(bfloat16_t(outv.x)), as_type<ushort>(bfloat16_t(outv.y)), as_type<ushort>(bfloat16_t(outv.z)), as_type<ushort>(bfloat16_t(outv.w)));
        else ((device float4*)Y)[oidx] = outv;
        if (p.DF_SLOT >= 0) {
            const uint df_h4 = uint(Q4G_DF_COLS) >> 2;
            const size_t df_idx = size_t(t0 + tl) * df_h4 + size_t(p.DF_SLOT) * h4 + col4;
            ((device ushort4*)DF)[df_idx] = ushort4(as_type<ushort>(bfloat16_t(outv.x)), as_type<ushort>(bfloat16_t(outv.y)), as_type<ushort>(bfloat16_t(outv.z)), as_type<ushort>(bfloat16_t(outv.w)));
        }
    }
}

// 4b. HC Up + Mix for 4-bit up weights, same arithmetic and reduction order as the MLX decode path's
// tqllm_qwen4_hc_up_mix_u4[_n] (qwen4_ops.hpp): 8 lanes per output column, one 32-column quant group per lane step.
// Grid: (ceil(H / 32), 1, 1) threadgroups of 256 threads; needs HC_LOW % 32 == 0 and M * HC_LOW <= 4096.
inline float q4d_e8m0_z(uint b) {
    return b != 0u ? as_type<float>(b << 23) : (0.5f * as_type<float>(1u << 23));
}
template <bool MX>
inline float q4d_dot32_tg(uint4 cw4, float sc, float bi, const threadgroup float* lp) {
    const uint cw[4] = {cw4.x, cw4.y, cw4.z, cw4.w};
    float pr = 0.0f, sx = 0.0f;
    for (int q = 0; q < 4; ++q) {
        const uint w = cw[q];
        for (int e = 0; e < 8; ++e) {
            const float lv = lp[q * 8 + e];
            if (MX) {
                pr = fma(lv, float(Q4D_MXFP4[(w >> (4 * e)) & 15u]), pr);
            } else {
                sx += lv;
                pr = fma(lv, float((w >> (4 * e)) & 15u), pr);
            }
        }
    }
    return MX ? pr * sc : fma(pr, sc, sx * bi);
}
// HC down + inject, 4-bit: a port of qwen4_hc_down_inject's one-row kernel (tqllm_qwen4_hc_down_inject, q4_dot16 row
// math, TO = 4 outputs per 256-thread threadgroup, SGL k-slices summed in order); grid (ceil(O / 4), M)
template <bool MX>
inline float q4d_dot16_w(uint2 cw, float sc, float bi, thread const float* xv) {
    if (MX) {
        float acc = 0.0f;
        for (int i = 0; i < 8; ++i) acc = fma(xv[i], float(Q4D_MXFP4[(cw.x >> (4 * i)) & 15u]), acc);
        for (int i = 0; i < 8; ++i) acc = fma(xv[8 + i], float(Q4D_MXFP4[(cw.y >> (4 * i)) & 15u]), acc);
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
template <bool MX, bool FUSE = false>
inline void q4d_hc_down_inject4_body(device const float* X, device const uint* W, device const uchar* S,
                                     device const ushort* B, device float* LOW, device float* INJ, constant Q4DArgs& p,
                                     uint2 tg, uint lane, uint sg, threadgroup float* part,
                                     device const float4* CR = nullptr, device const uchar* CB = nullptr,
                                     device const float4* CG = nullptr, threadgroup const float* cf = nullptr) {
    constexpr uint TO = 4u;
    const uint t = tg.y, K = uint(Q4G_K), HC = uint(Q4G_HC), HCL = uint(Q4G_HC_LOW);
    const uint O = HCL + (Q4G_HAS_INJ ? HC : 0u);
    const uint SGL = (K % 4096u == 0u) ? 8u : ((K % 2048u == 0u) ? 4u : ((K % 1024u == 0u) ? 2u : 1u));
    const uint o0 = tg.x * TO;
    if (o0 >= O) return;
    const uint wstride = K / 8u, sstride = K / uint(Q4G_GS);
    device const float* xrow = X + size_t(t) * K;
    const uint ks = K / SGL;
    const uint k0 = (sg % SGL) * ks, k1 = k0 + ks;
    float acc[TO];
    for (uint i = 0u; i < TO; ++i) acc[i] = 0.0f;
    if (sg < SGL) {
        for (uint k = k0 + lane * 16u; k < k1; k += 512u) {
            float xv[16];
            for (uint q = 0u; q < 4u; ++q) {
                float4 v;
                if (FUSE) {  // k_q4d_hc_combine_norm's YN value for element k + 4q, from the combined residual
                    const uint h4 = uint(Q4G_H) >> 2, kk = (k >> 2) + q, st = kk / h4, j = kk % h4;
                    const float4 rv = CR[size_t(t * 4u + st) * h4 + j];
                    const float4 bv = Q4G_WMODE == 1 ? float4(((device const half4*)CB)[size_t(t) * h4 + j])
                                                     : ((device const float4*)CB)[size_t(t) * h4 + j];
                    const float4 rn = fma(bv, float4(cf[st]), rv);
                    v = (rn * cf[4 + st]) * CG[size_t(st) * h4 + j];
                } else {
                    v = *(device const float4*)(xrow + k + 4u * q);
                }
                xv[4 * q] = v.x; xv[4 * q + 1] = v.y; xv[4 * q + 2] = v.z; xv[4 * q + 3] = v.w;
            }
            for (uint i = 0u; i < TO; ++i) {
                const uint row = o0 + i;
                if (row >= O) continue;
                const uint2 cw = *(device const uint2*)(W + size_t(row) * wstride + k / 8u);
                if (MX) acc[i] += q4d_dot16_w<true>(cw, q4d_e8m0_z(uint(S[size_t(row) * sstride + k / 32u])), 0.0f, xv);
                else acc[i] += q4d_dot16_w<false>(cw, q4d_bf16(((device const ushort*)S)[size_t(row) * sstride + k / uint(Q4G_GS)]),
                                                  q4d_bf16(B[size_t(row) * sstride + k / uint(Q4G_GS)]), xv);
            }
        }
    }
    for (uint i = 0u; i < TO; ++i) {
        const float sum = simd_sum(acc[i]);
        if (lane == 0u && sg < SGL) part[sg * TO + i] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < TO) {
        const uint row = o0 + lane;
        if (row < O) {
            float sum = 0.0f;
            for (uint s2 = 0u; s2 < SGL; ++s2) sum += part[s2 * TO + lane];
            if (row < HCL) {
                const float v = sum / float(HC);
                LOW[size_t(t) * HCL + row] = v / (1.0f + exp(-v));
            } else {
                INJ[size_t(t) * HC + (row - HCL)] = sum;
            }
        }
    }
}
[[kernel]] void k_q4d_hc_down_inject4(
    device const float* X [[buffer(0)]],
    device const uint* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]],
    device const ushort* B [[buffer(3)]],
    device float* LOW [[buffer(4)]],
    device float* INJ [[buffer(5)]],
    constant Q4DArgs& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8 * 4];
    if (Q4G_MXFP4) q4d_hc_down_inject4_body<true>(X, W, S, B, LOW, INJ, p, tgid.xy, lane, sg, part);
    else q4d_hc_down_inject4_body<false>(X, W, S, B, LOW, INJ, p, tgid.xy, lane, sg, part);
}
// HC combine + norm fused into the next HC down + inject (HC = 4, 8 simdgroups): every threadgroup re-runs
// k_q4d_hc_combine_norm's per-stream sums for its token (same mapping, same values) and recomputes the normed row on
// load; threadgroup 0 of each token writes YR / YN as the combine kernel did. INJP (read) and INJ (written) must differ.
[[kernel]] void k_q4d_hc_comb_down4(
    device const float4* R [[buffer(0)]],
    device const uchar* BLK [[buffer(1)]],
    device const float* INJP [[buffer(2)]],
    device const float4* G [[buffer(3)]],
    device const uint* W [[buffer(4)]],
    device const uchar* S [[buffer(5)]],
    device const ushort* B [[buffer(6)]],
    device float* LOW [[buffer(7)]],
    device float* INJ [[buffer(8)]],
    device float4* YR [[buffer(9)]],
    device float4* YN [[buffer(10)]],
    constant Q4DArgs& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8 * 4];
    threadgroup float cpart[4][2];
    threadgroup float cf[8];  // scatter[4], inv[4]
    const uint t = tgid.y;
    {
        const uint stream = sg >> 1, sg_sub = sg & 1u;
        const uint row = t * 4u + stream;
        const uint h4 = uint(Q4G_H) >> 2;
        const float scatter = 2.0f / (1.0f + exp(-INJP[row] * 0.25f));
        const size_t rbase = size_t(row) * h4;
        const size_t bbase = size_t(t) * h4;
        device const float4* gr = G + size_t(stream) * h4;
        float4 reg[8];
        float ss = 0.0f;
        const uint j0 = sg_sub * 32u + lane;
        const uint IT = (h4 + 63u) / 64u;
        for (uint it = 0u; it < IT; ++it) {
            const uint j = j0 + it * 64u;
            if (j < h4) {
                const float4 rv = R[rbase + j];
                const float4 bv = Q4G_WMODE == 1 ? float4(((device const half4*)BLK)[bbase + j]) : ((device const float4*)BLK)[bbase + j];
                const float4 rn = fma(bv, float4(scatter), rv);
                reg[it] = rn;
                ss += dot(rn, rn);
            }
        }
        const float ssum = simd_sum(ss);
        if (lane == 0u) cpart[stream][sg_sub] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = cpart[stream][0] + cpart[stream][1];
        const float inv = rsqrt(total / float(Q4G_H) + p.eps);
        if (tgid.x == 0u) {
            for (uint it = 0u; it < IT; ++it) {
                const uint j = j0 + it * 64u;
                if (j < h4) {
                    const float4 rn = reg[it];
                    YR[rbase + j] = rn;
                    YN[rbase + j] = (rn * inv) * gr[j];
                }
            }
        }
        if (lane == 0u && sg_sub == 0u) { cf[stream] = scatter; cf[4 + stream] = inv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (Q4G_MXFP4) q4d_hc_down_inject4_body<true, true>(nullptr, W, S, B, LOW, INJ, p, tgid.xy, lane, sg, part, R, BLK, G, cf);
    else q4d_hc_down_inject4_body<false, true>(nullptr, W, S, B, LOW, INJ, p, tgid.xy, lane, sg, part, R, BLK, G, cf);
}
template <bool MX>
inline void q4d_hc_up_mix_u4_body(device const float* X, device const float* LOW, device const uchar* W,
                                  device const uchar* S, device const ushort* B, device uchar* Y, device ushort* DF,
                                  device half* Y16, constant Q4DArgs& p, uint tid, uint lane, uint sg, uint tgx,
                                  threadgroup float* lsh) {
    const uint M = uint(Q4G_M), H = uint(Q4G_H), HC = uint(Q4G_HC), HCL = uint(Q4G_HC_LOW);
    const uint gr = lane >> 3, sub = lane & 7u;
    const uint j = tgx * 32u + sg * 4u + gr;
    for (uint i = tid; i < M * HCL; i += 256u) lsh[i] = LOW[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= H) return;
    const uint wstride = HCL >> 3, u4stride = HCL >> 5;
    const uint ss = max(1u, HCL / uint(Q4G_GS));
    float mix[16];
    for (uint t = 0u; t < M; ++t) mix[t] = 0.0f;
    for (uint s = 0u; s < HC; ++s) {
        const uint row = s * H + j;
        device const uint4* wrow = (device const uint4*)((device const uint*)W + size_t(row) * wstride);
        float acc[16];
        for (uint t = 0u; t < M; ++t) acc[t] = 0.0f;
        for (uint g = sub; g < u4stride; g += 8u) {
            const uint4 cw4 = wrow[g];
            const uint k = g * 32u;
            float sc, bi = 0.0f;
            if (MX) {
                sc = q4d_e8m0_z(uint(S[size_t(row) * ss + (k >> 5)]));
            } else {
                sc = q4d_bf16(((device const ushort*)S)[size_t(row) * ss + k / uint(Q4G_GS)]);
                bi = q4d_bf16(B[size_t(row) * ss + k / uint(Q4G_GS)]);
            }
            for (uint t = 0u; t < M; ++t) acc[t] += q4d_dot32_tg<MX>(cw4, sc, bi, lsh + t * HCL + k);
        }
        for (uint t = 0u; t < M; ++t) {
            float a = acc[t];
            a += simd_shuffle_xor(a, 1u);
            a += simd_shuffle_xor(a, 2u);
            a += simd_shuffle_xor(a, 4u);
            if (sub == 0u) {
                const float xv = X[(size_t(t) * HC + s) * H + j];
                mix[t] += xv * (1.0f / (1.0f + exp(-a)));
            }
        }
    }
    if (sub != 0u) return;
    for (uint t = 0u; t < M; ++t) {
        const float outv = mix[t] / float(HC);
        const size_t oidx = size_t(t) * H + j;
        if (Q4G_OMODE == 3) { ((device float*)Y)[oidx] = outv; Y16[oidx] = half(outv); }  // F32 + F16 copy
        else if (Q4G_OMODE == 1) ((device half*)Y)[oidx] = half(outv);
        else if (Q4G_OMODE == 2) ((device ushort*)Y)[oidx] = as_type<ushort>(bfloat16_t(outv));
        else ((device float*)Y)[oidx] = outv;
        if (p.DF_SLOT >= 0)
            DF[size_t(t) * uint(Q4G_DF_COLS) + size_t(p.DF_SLOT) * H + j] = as_type<ushort>(bfloat16_t(outv));
    }
}
[[kernel]] void k_q4d_hc_up_mix_u4(
    device const float* X [[buffer(0)]],
    device const float* LOW [[buffer(1)]],
    device const uchar* W [[buffer(2)]],
    device const uchar* S [[buffer(3)]],
    device const ushort* B [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    device ushort* DF [[buffer(6)]],
    constant Q4DArgs& p [[buffer(7)]],
    device half* Y16 [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float lsh[4096];
    if (Q4G_MXFP4) q4d_hc_up_mix_u4_body<true>(X, LOW, W, S, B, Y, DF, Y16, p, tid, lane, sg, tgid.x, lsh);
    else q4d_hc_up_mix_u4_body<false>(X, LOW, W, S, B, Y, DF, Y16, p, tid, lane, sg, tgid.x, lsh);
}

// 5. NAX GEMV/small-batch col-dot (1 <= M <= 16): a port of nax_affine_col (nax_affine.cpp tqllm_nax_affine_col),
// same per-row accumulation order, so its outputs are bit-equal. X is F32 (XMODE 0), half (1) or bf16 (2); RM rows per
// threadgroup (1 for M = 1, else 4), BPT blocks of 32 outputs per threadgroup.
template <int RM>
inline void q4d_nax_col_body(device const uint2* W, device const ushort* S, device const ushort* Bz,
                             device const uchar* X, device uchar* Y, constant Q4DArgs& p, uint2 tg, ushort lane,
                             ushort sg, threadgroup float* part) {
    const int SPLIT = Q4G_SPLIT, K = Q4G_K, N = Q4G_N, GS = Q4G_GS, XMODE = Q4G_XMODE;
    const int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = uint(sg) / uint(SPLIT);
    const int split = int(uint(sg) % uint(SPLIT));
    const uint blk = tg.x * uint(BPT) + local;
    const bool valid_blk = blk < uint(N / 32);
    const int total_rows = Q4G_M, row0 = int(tg.y) * RM;
    const int rows = clamp(total_rows - row0, 0, RM);
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const device uint2* wp = W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const device ushort* sp = S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device ushort* bp = Bz + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    float tot[RM][8];
    size_t xbase[RM];
    for (short r = 0; r < RM; ++r) {
        xbase[r] = size_t(min(row0 + int(r), total_rows - 1)) * uint(K) + uint(split * KS);
        for (short j = 0; j < 8; ++j) tot[r][j] = 0.0f;
    }
    if (valid_blk) {
        for (int g = 0; g < KS / GS; ++g) {
            const float4 s0 = Q4G_TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn)))
                                    : q4d_bf16x4(*(const device ushort4*)(sp + g * 32 + fn));
            const float4 s1 = Q4G_TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn)))
                                    : q4d_bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn));
            const float4 b0 = (Q4G_TQ4 || Q4G_MXFP4) ? float4(0.0f) : q4d_bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
            const float4 b1 = (Q4G_TQ4 || Q4G_MXFP4) ? float4(0.0f) : q4d_bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
            float grp[RM][8], xsum[RM];
            for (short r = 0; r < RM; ++r) {
                xsum[r] = 0.0f;
                for (short j = 0; j < 8; ++j) grp[r][j] = 0.0f;
            }
            for (short t = 0; t < GS / 16; ++t) {
                const int ks = g * (GS / 16) + t;
                const uint2 w = wp[ks * 32];
                for (short r = 0; r < RM; ++r) {
                    const size_t o0 = xbase[r] + uint(ks * 16 + fm);
                    const size_t o1 = o0 + 8u;
                    const float x0 = XMODE == 1 ? float(((const device half*)X)[o0])
                                   : (XMODE == 2 ? as_type<float>(uint(((const device ushort*)X)[o0]) << 16)
                                                 : ((const device float*)X)[o0]);
                    const float x1 = XMODE == 1 ? float(((const device half*)X)[o1])
                                   : (XMODE == 2 ? as_type<float>(uint(((const device ushort*)X)[o1]) << 16)
                                                 : ((const device float*)X)[o1]);
                    if (!Q4G_TQ4 && !Q4G_MXFP4) xsum[r] += x0 + x1;
                    for (short pi = 0; pi < 4; ++pi) {
                        const uint q0 = (w.x >> (4 * pi)) & 15u, q1 = (w.x >> (16 + 4 * pi)) & 15u;
                        const uint q2 = (w.y >> (4 * pi)) & 15u, q3 = (w.y >> (16 + 4 * pi)) & 15u;
                        const float l0 = Q4G_MXFP4 ? float(Q4D_MXFP4[q0]) : (Q4G_TQ4 ? float(Q4D_TQ4N[q0]) : float(q0));
                        const float l1 = Q4G_MXFP4 ? float(Q4D_MXFP4[q1]) : (Q4G_TQ4 ? float(Q4D_TQ4N[q1]) : float(q1));
                        const float l2 = Q4G_MXFP4 ? float(Q4D_MXFP4[q2]) : (Q4G_TQ4 ? float(Q4D_TQ4N[q2]) : float(q2));
                        const float l3 = Q4G_MXFP4 ? float(Q4D_MXFP4[q3]) : (Q4G_TQ4 ? float(Q4D_TQ4N[q3]) : float(q3));
                        grp[r][pi] = metal::fma(l0, x0, metal::fma(l1, x1, grp[r][pi]));
                        grp[r][4 + pi] = metal::fma(l2, x0, metal::fma(l3, x1, grp[r][4 + pi]));
                    }
                }
            }
            for (short r = 0; r < RM; ++r) {
                for (short pi = 0; pi < 4; ++pi) {
                    if (Q4G_TQ4 || Q4G_MXFP4) {
                        tot[r][pi] = metal::fma(grp[r][pi], s0[pi], tot[r][pi]);
                        tot[r][4 + pi] = metal::fma(grp[r][4 + pi], s1[pi], tot[r][4 + pi]);
                    } else {
                        tot[r][pi] = metal::fma(grp[r][pi], s0[pi], metal::fma(xsum[r], b0[pi], tot[r][pi]));
                        tot[r][4 + pi] = metal::fma(grp[r][4 + pi], s1[pi], metal::fma(xsum[r], b1[pi], tot[r][4 + pi]));
                    }
                }
            }
        }
    }
    for (short r = 0; r < RM; ++r) {
        float4 a = float4(tot[r][0], tot[r][1], tot[r][2], tot[r][3]);
        float4 b = float4(tot[r][4], tot[r][5], tot[r][6], tot[r][7]);
        a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 16u);
        b += simd_shuffle_xor(b, 2u); b += simd_shuffle_xor(b, 4u); b += simd_shuffle_xor(b, 16u);
        tot[r][0] = a.x; tot[r][1] = a.y; tot[r][2] = a.z; tot[r][3] = a.w;
        tot[r][4] = b.x; tot[r][5] = b.y; tot[r][6] = b.z; tot[r][7] = b.w;
    }
    if (SPLIT > 1) {
        if (valid_blk && fm == 0) {
            for (short r = 0; r < RM; ++r) {
                threadgroup float* mp = part + ((local * uint(SPLIT) + uint(split)) * uint(RM) + uint(r)) * 32u + uint(fn);
                for (short j = 0; j < 4; ++j) { mp[j] = tot[r][j]; mp[16 + j] = tot[r][4 + j]; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid_blk || split != 0) return;
        for (int r = 0; r < rows; ++r) {
            float v = 0.0f;
            for (int s2 = 0; s2 < SPLIT; ++s2)
                v += part[((local * uint(SPLIT) + uint(s2)) * uint(RM) + uint(r)) * 32u + lane];
            const size_t oi = size_t(row0 + r) * uint(N) + blk * 32u + lane;
            if (Q4G_OMODE == 1) ((device half*)Y)[oi] = half(v);
            else if (Q4G_OMODE == 2) ((device bfloat16_t*)Y)[oi] = bfloat16_t(v);
            else ((device float*)Y)[oi] = v;
        }
    } else if (valid_blk && fm == 0) {
        const uint col0 = blk * 32u + uint(fn);
        for (int r = 0; r < rows; ++r) {
            const size_t row_off = size_t(row0 + r) * uint(N) + col0;
            for (short j = 0; j < 4; ++j) {
                const float v0 = tot[r][j], v1 = tot[r][4 + j];
                if (Q4G_OMODE == 1) { ((device half*)Y)[row_off + uint(j)] = half(v0); ((device half*)Y)[row_off + 16u + uint(j)] = half(v1); }
                else if (Q4G_OMODE == 2) { ((device bfloat16_t*)Y)[row_off + uint(j)] = bfloat16_t(v0); ((device bfloat16_t*)Y)[row_off + 16u + uint(j)] = bfloat16_t(v1); }
                else { ((device float*)Y)[row_off + uint(j)] = v0; ((device float*)Y)[row_off + 16u + uint(j)] = v1; }
            }
        }
    }
}
[[kernel]] void k_q4d_nax_col(
    device const uint2* W [[buffer(0)]],
    device const ushort* S [[buffer(1)]],
    device const ushort* Bz [[buffer(2)]],
    device const uchar* X [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant Q4DArgs& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[2048];
    if (Q4G_M == 1) q4d_nax_col_body<1>(W, S, Bz, X, Y, p, tgid.xy, lane, sg, part);
    else q4d_nax_col_body<4>(W, S, Bz, X, Y, p, tgid.xy, lane, sg, part);
}

// 5b. nax_col specialised by function constants (K, N, GS, SPLIT, format, XMODE, OMODE, RM): the same source as
// tqllm_nax_affine_col with its template constants, so the compiler sees the same constant loop bounds and the
// per-output order is unchanged; split partials live in dynamic threadgroup memory sized to the split (the generic
// kernel's 8 KB static array capped the threadgroups per core).
constant int Q4F_K [[function_constant(0)]];
constant int Q4F_N [[function_constant(1)]];
constant int Q4F_GS [[function_constant(2)]];
constant int Q4F_SPLIT [[function_constant(3)]];
constant int Q4F_MXFP4 [[function_constant(4)]];
constant int Q4F_TQ4 [[function_constant(5)]];
constant int Q4F_XMODE [[function_constant(6)]];
constant int Q4F_OMODE [[function_constant(7)]];
constant int Q4F_RM [[function_constant(8)]];
[[kernel]] void k_q4d_nax_colf(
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
    constexpr int RM = 4;  // register arrays at the largest RM; only Q4F_RM rows are touched
    const int K = Q4F_K, N = Q4F_N, GS = Q4F_GS, SPLIT = Q4F_SPLIT, XMODE = Q4F_XMODE, OMODE = Q4F_OMODE;
    const bool TQ4 = Q4F_TQ4 != 0, MXFP4 = Q4F_MXFP4 != 0;
    const int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = uint(sg) / uint(SPLIT);
    const int split = int(uint(sg) % uint(SPLIT));
    const uint blk = tgid.x * uint(BPT) + local;
    const bool valid_blk = blk < uint(N / 32);
    const int total_rows = Q4G_M, row0 = int(tgid.y) * Q4F_RM;
    const int rows = clamp(total_rows - row0, 0, Q4F_RM);
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const device uint2* wp = W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const device ushort* sp = S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device ushort* bp = Bz + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    float tot[RM][8];
    size_t xbase[RM];
    for (short r = 0; r < Q4F_RM; ++r) {
        xbase[r] = size_t(min(row0 + int(r), total_rows - 1)) * uint(XMODE == 3 ? 2 * K : K) + uint(split * KS);
        for (short j = 0; j < 8; ++j) tot[r][j] = 0.0f;
    }
    if (valid_blk) {
        for (int g = 0; g < KS / GS; ++g) {
            const float4 s0 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn)))
                                  : q4d_bf16x4(*(const device ushort4*)(sp + g * 32 + fn));
            const float4 s1 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn)))
                                  : q4d_bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn));
            const float4 b0 = (TQ4 || MXFP4) ? float4(0.0f) : q4d_bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
            const float4 b1 = (TQ4 || MXFP4) ? float4(0.0f) : q4d_bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
            float grp[RM][8], xsum[RM];
            for (short r = 0; r < Q4F_RM; ++r) {
                xsum[r] = 0.0f;
                for (short j = 0; j < 8; ++j) grp[r][j] = 0.0f;
            }
            for (short t = 0; t < GS / 16; ++t) {
                const int ks = g * (GS / 16) + t;
                const uint2 w = wp[ks * 32];
                for (short r = 0; r < Q4F_RM; ++r) {
                    const size_t o0 = xbase[r] + uint(ks * 16 + fm);
                    const size_t o1 = o0 + 8u;
                    float x0, x1;
                    if (XMODE == 3) {  // k_q4d_swiglu's value: half(silu(g) * u)
                        const device half* G = (const device half*)X;
                        const float g0 = float(G[o0]), u0 = float(G[o0 + uint(K)]);
                        const float g1 = float(G[o1]), u1 = float(G[o1 + uint(K)]);
                        x0 = float(half((g0 / (1.0f + exp(-g0))) * u0));
                        x1 = float(half((g1 / (1.0f + exp(-g1))) * u1));
                    } else {
                        x0 = XMODE == 1 ? float(((const device half*)X)[o0])
                           : (XMODE == 2 ? as_type<float>(uint(((const device ushort*)X)[o0]) << 16)
                                         : ((const device float*)X)[o0]);
                        x1 = XMODE == 1 ? float(((const device half*)X)[o1])
                           : (XMODE == 2 ? as_type<float>(uint(((const device ushort*)X)[o1]) << 16)
                                         : ((const device float*)X)[o1]);
                    }
                    if (!TQ4 && !MXFP4) xsum[r] += x0 + x1;
                    for (short pi = 0; pi < 4; ++pi) {
                        const uint q0 = (w.x >> (4 * pi)) & 15u, q1 = (w.x >> (16 + 4 * pi)) & 15u;
                        const uint q2 = (w.y >> (4 * pi)) & 15u, q3 = (w.y >> (16 + 4 * pi)) & 15u;
                        const float l0 = MXFP4 ? float(Q4D_MXFP4[q0]) : (TQ4 ? float(Q4D_TQ4N[q0]) : float(q0));
                        const float l1 = MXFP4 ? float(Q4D_MXFP4[q1]) : (TQ4 ? float(Q4D_TQ4N[q1]) : float(q1));
                        const float l2 = MXFP4 ? float(Q4D_MXFP4[q2]) : (TQ4 ? float(Q4D_TQ4N[q2]) : float(q2));
                        const float l3 = MXFP4 ? float(Q4D_MXFP4[q3]) : (TQ4 ? float(Q4D_TQ4N[q3]) : float(q3));
                        grp[r][pi] = metal::fma(l0, x0, metal::fma(l1, x1, grp[r][pi]));
                        grp[r][4 + pi] = metal::fma(l2, x0, metal::fma(l3, x1, grp[r][4 + pi]));
                    }
                }
            }
            for (short r = 0; r < Q4F_RM; ++r) {
                for (short pi = 0; pi < 4; ++pi) {
                    if (TQ4 || MXFP4) {
                        tot[r][pi] = metal::fma(grp[r][pi], s0[pi], tot[r][pi]);
                        tot[r][4 + pi] = metal::fma(grp[r][4 + pi], s1[pi], tot[r][4 + pi]);
                    } else {
                        tot[r][pi] = metal::fma(grp[r][pi], s0[pi], metal::fma(xsum[r], b0[pi], tot[r][pi]));
                        tot[r][4 + pi] = metal::fma(grp[r][4 + pi], s1[pi], metal::fma(xsum[r], b1[pi], tot[r][4 + pi]));
                    }
                }
            }
        }
    }
    for (short r = 0; r < Q4F_RM; ++r) {
        float4 a = float4(tot[r][0], tot[r][1], tot[r][2], tot[r][3]);
        float4 b = float4(tot[r][4], tot[r][5], tot[r][6], tot[r][7]);
        a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 16u);
        b += simd_shuffle_xor(b, 2u); b += simd_shuffle_xor(b, 4u); b += simd_shuffle_xor(b, 16u);
        tot[r][0] = a.x; tot[r][1] = a.y; tot[r][2] = a.z; tot[r][3] = a.w;
        tot[r][4] = b.x; tot[r][5] = b.y; tot[r][6] = b.z; tot[r][7] = b.w;
    }
    if (SPLIT > 1) {
        if (valid_blk && fm == 0) {
            for (short r = 0; r < Q4F_RM; ++r) {
                threadgroup float* mp = part + ((local * uint(SPLIT) + uint(split)) * uint(Q4F_RM) + uint(r)) * 32u + uint(fn);
                for (short j = 0; j < 4; ++j) { mp[j] = tot[r][j]; mp[16 + j] = tot[r][4 + j]; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid_blk || split != 0) return;
        for (int r = 0; r < rows; ++r) {
            float v = 0.0f;
            for (int s2 = 0; s2 < SPLIT; ++s2)
                v += part[((local * uint(SPLIT) + uint(s2)) * uint(Q4F_RM) + uint(r)) * 32u + lane];
            const size_t oi = size_t(row0 + r) * uint(N) + blk * 32u + lane;
            if (OMODE == 1) ((device half*)Y)[oi] = half(v);
            else if (OMODE == 2) ((device bfloat16_t*)Y)[oi] = bfloat16_t(v);
            else ((device float*)Y)[oi] = v;
        }
    } else if (valid_blk && fm == 0) {
        const uint col0 = blk * 32u + uint(fn);
        for (int r = 0; r < rows; ++r) {
            const size_t row_off = size_t(row0 + r) * uint(N) + col0;
            for (short j = 0; j < 4; ++j) {
                const float v0 = tot[r][j], v1 = tot[r][4 + j];
                if (OMODE == 1) { ((device half*)Y)[row_off + uint(j)] = half(v0); ((device half*)Y)[row_off + 16u + uint(j)] = half(v1); }
                else if (OMODE == 2) { ((device bfloat16_t*)Y)[row_off + uint(j)] = bfloat16_t(v0); ((device bfloat16_t*)Y)[row_off + 16u + uint(j)] = bfloat16_t(v1); }
                else { ((device float*)Y)[row_off + uint(j)] = v0; ((device float*)Y)[row_off + 16u + uint(j)] = v1; }
            }
        }
    }
}

// 6. GDN Fused Step (1 <= M <= 16, INP_FP16=1, ABF=1, SIG_GATE=1, STATE_MODE=0 F32).
// When Q4G_OMODE != 0: replays rp.count accepted rows from prev/p_conv_rows + initial/p_keys/p_decay/p_deltas in
// registers before running the M new rows (eliminates q4d_accept_step GDN read + encoder, bit-exact).
[[kernel]] void k_q4d_gdn_step_fused(
    device const float* prev [[buffer(0)]],
    device const float* rows [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const uchar* A [[buffer(3)]],
    device const float* B [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    device const float* rate [[buffer(6)]],
    device const float* w [[buffer(7)]],
    device const float* initial [[buffer(8)]],
    device const int32_t* par [[buffer(9)]],
    device half* out [[buffer(10)]],
    device float* state [[buffer(11)]],
    device float* history [[buffer(12)]],
    device float* deltas [[buffer(13)]],
    device float* keys [[buffer(14)]],
    device float* decay [[buffer(15)]],
    device float* conv_rows [[buffer(16)]],
    constant Q4DArgs& p [[buffer(17)]],
    device const float* p_conv_rows [[buffer(18)]],
    device const float* p_keys [[buffer(19)]],
    device const float* p_decay [[buffer(20)]],
    device const float* p_deltas [[buffer(21)]],
    constant Q4GdnReplayArgs& rp [[buffer(22)]],
    threadgroup float* tgm [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint head [[threadgroup_position_in_grid]],
    uint TG [[threads_per_threadgroup]])
{
    const uint khead = head % uint(Q4G_KH), sub = tid & 7u;
    const uint NSG = TG >> 5;
    const uint qoff = khead * 128u, koff = uint(Q4G_KH) * 128u + khead * 128u, voff = 2u * uint(Q4G_KH) * 128u + head * 128u;
    const uint WIDTH = uint(Q4G_WIDTH), RS = uint(Q4G_WIDTH + Q4G_ZWIDTH);
    const uint M = uint(Q4G_M);

    // threadgroup memory sized by M (host: 3 * M * 128 + M * 64 + 192 floats), so small M fits several heads per core
    threadgroup float* qs = tgm;
    threadgroup float* ks = qs + M * 128u;
    threadgroup float* os = ks + M * 128u;
    threadgroup bfloat16_t* vs = (threadgroup bfloat16_t*)(os + M * 128u);
    threadgroup float* dec = os + M * 128u + M * 64u;
    threadgroup float* bet = dec + 16;

    {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
        for (uint i = tid; i < M * 384u; i += TG) {
            const uint t = i / 384u, ch = i % 384u;
            const uint col = ch < 128u ? qoff + ch : (ch < 256u ? koff + (ch - 128u) : voff + (ch - 256u));
            float sum = 0.0f;
            uint taps[4];
            taps[3] = t + 3u;
            for (int u = 2; u >= 0; --u) {
                const uint c = taps[u + 1];
                taps[u] = c >= 3u ? (par[c - 3u] < 0 ? 2u : uint(par[c - 3u]) + 3u) : c - 1u;
            }
            for (uint tap = 0u; tap < 4u; ++tap) {
                const uint r = taps[tap];
                float rv;
                if (r < 3u) {
                    if (Q4G_OMODE) {
                        const uint ppos = rp.count + r;
                        rv = ppos < 3u ? prev[ppos * WIDTH + col] : p_conv_rows[uint(rp.rows[ppos - 3u]) * WIDTH + col];
                    } else {
                        rv = prev[r * WIDTH + col];
                    }
                } else {
                    rv = rows[(r - 3u) * RS + col];
                }
                sum = sum + rv * weights[col * 4u + tap];
            }
            const float rounded = float(bfloat16_t(sum));
            const float gate = 1.0f / (1.0f + exp(-rounded));
            const float y = float(bfloat16_t(rounded * gate));
            if (ch < 128u) qs[t * 128u + ch] = y;
            else if (ch < 256u) ks[t * 128u + (ch - 128u)] = y;
            else vs[t * 128u + (ch - 256u)] = bfloat16_t(y);
        }
    }

    threadgroup float* abv = bet + 16;
    threadgroup float* ab_part = abv + 32;
    if (Q4G_ABF) {
        const uint g = tid >> 5, lane = tid & 31u;
        const uint NS = (uint(Q4G_H) % 512u == 0u) ? 4u : 1u, KSPLIT = uint(Q4G_H) / NS;
        for (uint gg = g; gg < 2u * M * NS; gg += NSG) {
            const uint p2 = gg / NS, sp = gg % NS, t = p2 >> 1, which = p2 & 1u, c0 = sp * KSPLIT, c1 = c0 + KSPLIT;
            device const float* wr = B + (which * uint(Q4G_VH) + head) * uint(Q4G_H) + lane * 4u;
            float acc = 0.0f;
            if (Q4G_XMODE == 1) {  // half input (as gdn_step_fused INP_FP16), else F32 (the MLX path's F32 attn_in)
                device const half* xr = (device const half*)A + t * uint(Q4G_H) + lane * 4u;
                for (uint c = c0; c < c1; c += 128u) {
                    const float4 xv = float4(*((device const half4*)(xr + c))), wv = *((device const float4*)(wr + c));
                    acc += xv.x * wv.x; acc += xv.y * wv.y; acc += xv.z * wv.z; acc += xv.w * wv.w;
                }
            } else {
                device const float* xr = (device const float*)A + t * uint(Q4G_H) + lane * 4u;
                for (uint c = c0; c < c1; c += 128u) {
                    const float4 xv = *((device const float4*)(xr + c)), wv = *((device const float4*)(wr + c));
                    acc += xv.x * wv.x; acc += xv.y * wv.y; acc += xv.z * wv.z; acc += xv.w * wv.w;
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) { if (NS == 1u) abv[p2] = float(bfloat16_t(acc)); else ab_part[gg] = acc; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (NS > 1u) {
            for (uint p2 = tid; p2 < 2u * M; p2 += TG) {
                float tot = ab_part[p2 * NS];
                for (uint sp = 1u; sp < NS; ++sp) tot += ab_part[p2 * NS + sp];
                abv[p2] = float(bfloat16_t(tot));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid < M) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
        const float dt = abv[tid * 2u] + bias[head];
        const float softplus = max(dt, 0.0f) + q4d_log1p(exp(-abs(dt)));
        dec[tid] = exp(softplus * rate[head]);
        bet[tid] = 1.0f / (1.0f + exp(-abv[tid * 2u + 1u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint lane = tid & 31u;
        for (uint g = tid >> 5; g < 2u * M; g += NSG) {
            threadgroup float* vec = (g & 1u) ? (ks + (g >> 1) * 128u) : (qs + (g >> 1) * 128u);
            float ss = 0.0f;
            for (uint e = 0u; e < 4u; ++e) { const float x = vec[lane * 4u + e]; ss += x * x; }
            ss = simd_sum(ss);
            const float factor = rsqrt(ss + 1e-6f) * ((g & 1u) ? 1.0f : p.qscale);
            for (uint e = 0u; e < 4u; ++e) vec[lane * 4u + e] = vec[lane * 4u + e] * factor;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 1024u / TG; ++pass) {
        const uint row = (tid >> 3) + pass * (TG >> 3);
        float s[16];
        {
            device const float4* src = (device const float4*)(initial + (head * 128u + row) * 128u + sub * 16u);
            for (uint j = 0u; j < 4u; ++j) {
                const float4 v = src[j];
                s[j * 4u + 0u] = v.x; s[j * 4u + 1u] = v.y; s[j * 4u + 2u] = v.z; s[j * 4u + 3u] = v.w;
            }
        }
        if (Q4G_OMODE) {
            for (uint rt = 0u; rt < rp.count; ++rt) {
                const uint rsrc = uint(rp.rows[rt]);
                const float rd = p_decay[rsrc * uint(Q4G_VH) + head];
                const float rdelta = p_deltas[(rsrc * uint(Q4G_VH) + head) * 128u + row];
                device const float4* rk4 = (device const float4*)(p_keys + (rsrc * uint(Q4G_KH) + khead) * 128u + sub * 16u);
                for (uint j = 0u; j < 4u; ++j) {
                    const float4 kv = rk4[j];
                    const float4 cur_s = float4(s[j * 4u + 0u], s[j * 4u + 1u], s[j * 4u + 2u], s[j * 4u + 3u]) * rd;
                    s[j * 4u + 0u] = cur_s.x + kv.x * rdelta;
                    s[j * 4u + 1u] = cur_s.y + kv.y * rdelta;
                    s[j * 4u + 2u] = cur_s.z + kv.z * rdelta;
                    s[j * 4u + 3u] = cur_s.w + kv.w * rdelta;
                }
            }
            if (Q4G_CAPTURE) {
                device float4* dst = (device float4*)(state + (head * 128u + row) * 128u + sub * 16u);
                for (uint j = 0u; j < 4u; ++j) dst[j] = float4(s[j * 4u + 0u], s[j * 4u + 1u], s[j * 4u + 2u], s[j * 4u + 3u]);
            }
        }
        int cur = -1, n1 = -1;
        float s0[16], s1[16];
        for (uint t = 0u; t < M; ++t) {
            if (Q4G_TREE && par[t] != cur) {
                uint path[16]; uint depth = 0u;
                for (int a = par[t]; a >= 0; a = par[a]) path[depth++] = uint(a);
                uint first = depth;
                if (depth > 1u && int(path[depth - 2u]) == n1) {
                    for (uint j = 0u; j < 16u; ++j) s[j] = s1[j];
                    first = depth - 2u;
                } else if (depth > 0u) {
                    for (uint j = 0u; j < 16u; ++j) s[j] = s0[j];
                    first = depth - 1u;
                } else {
                    device const float* rbase = (Q4G_OMODE && Q4G_CAPTURE) ? state : initial;
                    device const float4* src = (device const float4*)(rbase + (head * 128u + row) * 128u + sub * 16u);
                    for (uint j = 0u; j < 4u; ++j) {
                        const float4 v = src[j];
                        s[j * 4u + 0u] = v.x; s[j * 4u + 1u] = v.y; s[j * 4u + 2u] = v.z; s[j * 4u + 3u] = v.w;
                    }
                }
                for (uint c = first; c > 0u; --c) {
                    const uint u = path[c - 1u];
                    const float d = dec[u], b = bet[u];
                    threadgroup const float* ku = ks + u * 128u + sub * 16u;
                    float memory = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) { s[j] *= d; memory += s[j] * ku[j]; }
                    memory += simd_shuffle_xor(memory, 1u); memory += simd_shuffle_xor(memory, 2u); memory += simd_shuffle_xor(memory, 4u);
                    const float delta = (float(vs[u * 128u + row]) - memory) * b;
                    for (uint j = 0u; j < 16u; ++j) s[j] = s[j] + ku[j] * delta;
                    if (par[u] == 0) { for (uint j = 0u; j < 16u; ++j) s1[j] = s[j]; n1 = int(u); }
                }
            }
            const float d = dec[t], b = bet[t];
            threadgroup const float* kt = ks + t * 128u + sub * 16u;
            threadgroup const float* qt = qs + t * 128u + sub * 16u;
            float memory = 0.0f;
            for (uint j = 0u; j < 16u; ++j) { s[j] *= d; memory += s[j] * kt[j]; }
            memory += simd_shuffle_xor(memory, 1u); memory += simd_shuffle_xor(memory, 2u); memory += simd_shuffle_xor(memory, 4u);
            const float delta = (float(vs[t * 128u + row]) - memory) * b;
            float value = 0.0f;
            for (uint j = 0u; j < 16u; ++j) { s[j] = s[j] + kt[j] * delta; value += s[j] * qt[j]; }
            value += simd_shuffle_xor(value, 1u); value += simd_shuffle_xor(value, 2u); value += simd_shuffle_xor(value, 4u);
            if (sub == 0u) {
                os[t * 128u + row] = value;
                if (Q4G_CAPTURE) deltas[(t * uint(Q4G_VH) + head) * 128u + row] = delta;
            }
            if (Q4G_TREE && t == 0u) for (uint j = 0u; j < 16u; ++j) s0[j] = s[j];
            if (Q4G_TREE && par[t] == 0) { for (uint j = 0u; j < 16u; ++j) s1[j] = s[j]; n1 = int(t); }
            cur = int(t);
        }
        if (!Q4G_CAPTURE) {
            bool chain = true;
            if (Q4G_TREE) for (uint t = 0u; t < M; ++t) chain = chain && (par[t] == int(t) - 1);
            if (chain) {
                device float4* dst = (device float4*)(state + (head * 128u + row) * 128u + sub * 16u);
                for (uint j = 0u; j < 4u; ++j) dst[j] = float4(s[j * 4u + 0u], s[j * 4u + 1u], s[j * 4u + 2u], s[j * 4u + 3u]);
            }
        }
    }

    if (Q4G_CAPTURE) {
        if (head < uint(Q4G_KH)) {
            for (uint i = tid; i < M * 128u; i += TG) keys[((i >> 7) * uint(Q4G_KH) + head) * 128u + (i & 127u)] = ks[i];
        }
        if (tid < M) decay[tid * uint(Q4G_VH) + head] = dec[tid];
        for (uint t = 0u; t < M; ++t) {
            for (uint c = tid; c < 128u; c += TG) {
                conv_rows[t * WIDTH + voff + c] = rows[t * RS + voff + c];
                if (head < uint(Q4G_KH)) {
                    conv_rows[t * WIDTH + qoff + c] = rows[t * RS + qoff + c];
                    conv_rows[t * WIDTH + koff + c] = rows[t * RS + koff + c];
                }
            }
        }
    }
    for (uint i = tid; i < 384u; i += TG) {
        const uint r = i >> 7, c = i & 127u, dst = r * WIDTH;
        device const float* src;
        if (Q4G_OMODE && Q4G_CAPTURE) {
            const uint ppos = rp.count + r;
            src = ppos < 3u ? prev + ppos * WIDTH : p_conv_rows + uint(rp.rows[ppos - 3u]) * WIDTH;
        } else if (Q4G_OMODE) {
            const uint j = M + r;
            if (j < 3u) {
                const uint ppos = rp.count + j;
                src = ppos < 3u ? prev + ppos * WIDTH : p_conv_rows + uint(rp.rows[ppos - 3u]) * WIDTH;
            } else {
                src = rows + (j - 3u) * RS;
            }
        } else {
            const uint j = M + r;
            src = j < 3u ? prev + j * WIDTH : rows + (j - 3u) * RS;
        }
        history[dst + voff + c] = src[voff + c];
        if (head < uint(Q4G_KH)) {
            history[dst + qoff + c] = src[qoff + c];
            history[dst + koff + c] = src[koff + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint lane = tid & 31u;
        for (uint g = tid >> 5; g < M; g += NSG) {
            float a[4]; float ss = 0.0f;
            for (uint e = 0u; e < 4u; ++e) { a[e] = float(bfloat16_t(os[g * 128u + lane * 4u + e])); ss += a[e] * a[e]; }
            ss = simd_sum(ss);
            const float inv = rsqrt(ss / 128.0f + p.eps);
            for (uint e = 0u; e < 4u; ++e) {
                const uint r = lane * 4u + e, i = (g * uint(Q4G_VH) + head) * 128u + r;
                const float zz = rows[g * RS + uint(Q4G_ZOFF) + head * 128u + r];
                const float gate = 1.0f / (1.0f + exp(-zz));
                out[i] = half(float(bfloat16_t((a[e] * inv * w[r]) * gate)));
            }
        }
    }
}

// 7. Attn Prep + direct in-place KV Cache Store: ALL [M, ALL_S] half -> Q [KVH, GQA, 16, 256] bfloat, K/V written at PRE + t
[[kernel]] void k_q4d_attn_prep_store(
    device const half* ALL [[buffer(0)]],
    device const float* QN [[buffer(1)]],
    device const float* KN [[buffer(2)]],
    device const int32_t* POS [[buffer(3)]],
    device bfloat16_t* Q [[buffer(4)]],
    device bfloat16_t* KC [[buffer(5)]],
    device bfloat16_t* VC [[buffer(6)]],
    constant Q4DArgs& p [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint d = tid3.x;
    const uint block = tgid.x, t = tgid.y;
    const uint H = uint(Q4G_HEADS), KVH = uint(Q4G_KVH), HD = uint(Q4G_HD);
    const uint QDIM = H * 2u * HD, KDIM = KVH * HD, ALL_S = QDIM + 2u * KDIM;
    if (t >= uint(Q4G_M)) {
        if (block < H) {
            Q[(size_t(block) * 16u + t) * HD + d] = bfloat16_t(0.0f);
        }
        return;
    }
    if (block < H) {
        const float xv = float(ALL[size_t(t) * ALL_S + block * (2u * HD) + d]);
        const float ss = simd_sum(xv * xv);
        threadgroup float sh[8];
        if (lane == 0u) sh[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sh[i];
        const float inv = rsqrt(tot / float(HD) + p.eps);
        threadgroup float buf[256];
        buf[d] = float(bfloat16_t((xv * inv) * QN[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o = buf[d];
        if (d < uint(Q4G_ROT)) {
            const uint hr = uint(Q4G_ROT) >> 1;
            const uint i = d < hr ? d : (d - hr);
            const int pos = p.PRE + (Q4G_TREE ? POS[t] : int(t));
            const float ang = float(pos) * pow(p.theta, -float(2u * i) / float(Q4G_ROT));
            const float c = cos(ang), s = sin(ang);
            o = d < hr ? (buf[d] * c - buf[d + hr] * s) : (buf[d] * c + buf[d - hr] * s);
            o = float(bfloat16_t(o));
        }
        Q[(size_t(block) * 16u + t) * HD + d] = bfloat16_t(o);
    } else if (block < H + KVH) {
        const uint kh = block - H;
        const float xv = float(ALL[size_t(t) * ALL_S + QDIM + kh * HD + d]);
        const float ss = simd_sum(xv * xv);
        threadgroup float sh[8];
        if (lane == 0u) sh[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sh[i];
        const float inv = rsqrt(tot / float(HD) + p.eps);
        threadgroup float buf[256];
        buf[d] = float(bfloat16_t((xv * inv) * KN[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o = buf[d];
        if (d < uint(Q4G_ROT)) {
            const uint hr = uint(Q4G_ROT) >> 1;
            const uint i = d < hr ? d : (d - hr);
            const int pos = p.PRE + (Q4G_TREE ? POS[t] : int(t));
            const float ang = float(pos) * pow(p.theta, -float(2u * i) / float(Q4G_ROT));
            const float c = cos(ang), s = sin(ang);
            o = d < hr ? (buf[d] * c - buf[d + hr] * s) : (buf[d] * c + buf[d - hr] * s);
        }
        KC[(size_t(kh) * uint(p.CAP) + uint(p.PRE) + t) * HD + d] = bfloat16_t(o);
    } else {
        const uint kh = block - (H + KVH);
        const float xv = float(ALL[size_t(t) * ALL_S + QDIM + KDIM + kh * HD + d]);
        VC[(size_t(kh) * uint(p.CAP) + uint(p.PRE) + t) * HD + d] = bfloat16_t(xv);
    }
}

inline int q4d_chunk_beg(int c) {
    if (c <= 8) return c * 64;
    if (c <= 14) return 512 + (c - 8) * 256;
    if (c <= 38) return 2048 + (c - 14) * 512;
    return 14336 + (c - 38) * 1024;
}

inline int q4d_num_chunks(int L) {
    int c = 1;
    while (q4d_chunk_beg(c) < L) ++c;
    return c;
}

// 8. Chunked Split Flash Decode Attention (M5 MPP matmul2d 16x64x256): matches decode_attention_split bit for bit.
// Q4G_OMODE > 0 sets HPT (heads/TG, e.g. 1 at low NCH for 16 TGs across 20 cores); Q4G_WMODE == 1 fuses NCH==1 gate -> Y.
[[kernel]] void k_q4d_attn_flash(
    device const bfloat* QB [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device const uint32_t* BITS [[buffer(3)]],
    device float* PO [[buffer(4)]],
    device float* PM [[buffer(5)]],
    device float* PL [[buffer(6)]],
    constant Q4DArgs& p [[buffer(7)]],
    device const half* ALL [[buffer(8)]],
    device half* Y [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    using namespace mpp::tensor_ops;
    const int HPT = Q4G_OMODE > 0 ? Q4G_OMODE : (Q4G_GQA >= 4 ? (Q4G_GQA % 4 == 0 ? 4 : Q4G_GQA) : Q4G_GQA);
    const int n_grp = Q4G_GQA / HPT;
    const int c = int(tgid.y);
    const int kh = int(tgid.z) / n_grp;
    const int head = (int(tgid.z) % n_grp) * HPT + int(sg);
    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const short fn = ((((lane >> 2) & 2) | (lane & 1)) * 4);
    const uint b0 = Q4G_TREE ? BITS[fm] : (fm < Q4G_M ? ((2u << uint(fm)) - 1u) : 0u);
    const uint b1 = Q4G_TREE ? BITS[fm + 8] : ((fm + 8) < Q4G_M ? ((2u << uint(fm + 8)) - 1u) : 0u);
    const float sc = p.attn_scale;
    const int RKH = Q4G_GQA * 16;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)QB + (size_t(kh) * RKH + head * 16) * 256,
                                                                 dextents<int32_t, 2>(256, 16));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)K + size_t(kh) * p.CAP * 256, dextents<int32_t, 2>(256, p.CAP));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV((device bfloat*)V + size_t(kh) * p.CAP * 256, dextents<int32_t, 2>(256, p.CAP));
    threadgroup half pbuf[16 * 64];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(pbuf, dextents<int32_t, 2>(64, 16));
    constexpr auto dS = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    auto v0 = tV.slice(0, 0);
    auto Oa = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tP)>, metal::remove_addrspace_t<decltype(v0)>, float>();
    auto Ob = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tP)>, metal::remove_addrspace_t<decltype(v0)>, float>();
    for (int i = 0; i < 64; i++) { Oa[i] = 0.0f; Ob[i] = 0.0f; }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int kbeg = q4d_chunk_beg(c), kend = min(q4d_chunk_beg(c + 1), p.L);
    for (int kt = kbeg; kt < kend; kt += 64) {
        auto kslice = tK.slice(0, kt);
        auto S = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tQ)>, metal::remove_addrspace_t<decltype(kslice)>, float>();
        opS.run(tQ, kslice, S);
        float s[32];
        for (int i = 0; i < 32; i++) {
            const int key = kt + (i >> 3) * 16 + fn + (i & 3);
            const uint b = (i & 4) ? b1 : b0;
            const bool see = b != 0u && key < p.L && (key < p.PRE || ((b >> uint(key - p.PRE)) & 1u) != 0u);
            s[i] = see ? S[i] * sc : -INFINITY;
        }
        float x0 = -INFINITY, x1 = -INFINITY;
        for (int i = 0; i < 32; i++) { if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]); }
        x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
        x1 = max(x1, simd_shuffle_xor(x1, 1)); x1 = max(x1, simd_shuffle_xor(x1, 8));
        const float n0 = max(m0, x0), n1 = max(m1, x1);
        const float f0 = x0 == -INFINITY ? 1.0f : fast::exp(m0 - n0), f1 = x1 == -INFINITY ? 1.0f : fast::exp(m1 - n1);
        auto Pc = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tQ)>, metal::remove_addrspace_t<decltype(kslice)>, half>();
        float y0 = 0.0f, y1 = 0.0f;
        for (int i = 0; i < 32; i++) {
            const float pv = s[i] == -INFINITY ? 0.0f : fast::exp(s[i] - ((i & 4) ? n1 : n0));
            Pc[i] = half(pv);
            if (i & 4) y1 += pv; else y0 += pv;
        }
        y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
        y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 8);
        if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = n0; }
        if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = n1; }
        for (int i = 0; i < 64; i++) { const float f = (i & 4) ? f1 : f0; Oa[i] *= f; Ob[i] *= f; }
        auto Pin = opO.template get_left_input_cooperative_tensor<half, bfloat, float>(Pc);
        auto va = tV.slice(0, kt), vb = tV.slice(128, kt);
        opO.run(Pin, va, Oa);
        opO.run(Pin, vb, Ob);
    }
    if (Q4G_WMODE == 1) {
        const uint gh = uint(kh) * uint(Q4G_GQA) + uint(head);
        const uint ALL_S = uint(Q4G_HEADS) * 512u + uint(Q4G_KVH) * 512u;
        for (int g = 0; g < 16; g++) {
            const int r = fm + (g & 1) * 8;
            if (r >= Q4G_M) continue;
            const int col = (g >> 1) * 16 + fn;
            const float den = (g & 1) ? l1 : l0;
            const size_t gbase = size_t(r) * ALL_S + gh * 512u + 256u;
            const size_t ybase = size_t(r) * (uint(Q4G_HEADS) * 256u) + gh * 256u;
            for (int k = 0; k < 4; ++k) {
                const uint e0 = uint(col + k), e1 = e0 + 128u;
                const float v0 = den > 0.0f ? float(bfloat16_t(Oa[4 * g + k] / den)) : 0.0f;
                const float g0 = float(ALL[gbase + e0]);
                Y[ybase + e0] = half(float(bfloat16_t(v0 * (1.0f / (1.0f + exp(-g0))))));
                const float v1 = den > 0.0f ? float(bfloat16_t(Ob[4 * g + k] / den)) : 0.0f;
                const float g1 = float(ALL[gbase + e1]);
                Y[ybase + e1] = half(float(bfloat16_t(v1 * (1.0f / (1.0f + exp(-g1))))));
            }
        }
        return;
    }
    const size_t base = (size_t(kh) * p.NCH + c) * RKH + head * 16;
    for (int g = 0; g < 16; g++) {
        const int r = fm + (g & 1) * 8, col = (g >> 1) * 16 + fn;
        *(device float4*)(PO + (base + r) * 256 + col) = float4(Oa[4 * g], Oa[4 * g + 1], Oa[4 * g + 2], Oa[4 * g + 3]);
        *(device float4*)(PO + (base + r) * 256 + 128 + col) = float4(Ob[4 * g], Ob[4 * g + 1], Ob[4 * g + 2], Ob[4 * g + 3]);
    }
    if ((lane & 9) == 0) { PM[base + fm] = m0; PL[base + fm] = l0; PM[base + fm + 8] = m1; PL[base + fm + 8] = l1; }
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
    const int GQA = Q4G_GQA, RKH = 16 * GQA, HPT = (GQA % 2 == 0) ? 2 : 1, PW = 82, CH0 = 1024;
    const int c = int(tgp.y), kh = int(tgp.z) / (GQA / HPT);
    const int BOUND = p.BOUND, CH = p.CH, NCH = p.NCH, CAP = p.CAP, QMIN = INT_MAX;
    const int head = int(tgp.z) % (GQA / HPT) * HPT + sg;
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
    threadgroup half pbuf[2][16 * 64];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(pbuf[sg], dextents<int32_t, 2>(64, 16));
    constexpr auto dS = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    auto v0 = tV.slice(0, 0);
    auto Oa = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tP)>, metal::remove_addrspace_t<decltype(v0)>, float>();
    auto Ob = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tP)>, metal::remove_addrspace_t<decltype(v0)>, float>();
    for (int i = 0; i < 64; i++) {Oa[i] = 0.0f; Ob[i] = 0.0f;}
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int kbeg = c * CH, kend = min(kbeg + CH, BOUND);
    for (int kt = kbeg; kt < kend; kt += 64) {
        auto kslice = tK.slice(0, kt);
        auto S = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tQ)>, metal::remove_addrspace_t<decltype(kslice)>, float>();
        opS.run(tQ, kslice, S);
        float s[32];
        for (int i = 0; i < 32; i++) {
            const int key = kt + (i >> 3) * 16 + fn + (i & 3);
            s[i] = key < ((i & 4) ? t1 : t0) ? S[i] * sc : -INFINITY;
        }
        float x0 = -INFINITY, x1 = -INFINITY;
        for (int i = 0; i < 32; i++) {if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]);}
        x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
        x1 = max(x1, simd_shuffle_xor(x1, 1)); x1 = max(x1, simd_shuffle_xor(x1, 8));
        const float n0 = max(m0, x0), n1 = max(m1, x1);
        const float f0 = x0 == -INFINITY ? 1.0f : fast::exp(m0 - n0), f1 = x1 == -INFINITY ? 1.0f : fast::exp(m1 - n1);
        auto Pc = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tQ)>, metal::remove_addrspace_t<decltype(kslice)>, half>();
        float y0 = 0.0f, y1 = 0.0f;
        for (int i = 0; i < 32; i++) {
            const float pv = s[i] == -INFINITY ? 0.0f : fast::exp(s[i] - ((i & 4) ? n1 : n0));
            Pc[i] = half(pv);
            if (i & 4) y1 += pv; else y0 += pv;
        }
        y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
        y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 8);
        if (x0 != -INFINITY) {l0 = l0 * f0 + y0; m0 = n0;}
        if (x1 != -INFINITY) {l1 = l1 * f1 + y1; m1 = n1;}
        for (int i = 0; i < 64; i++) {const float f = (i & 4) ? f1 : f0; Oa[i] *= f; Ob[i] *= f;}
        auto Pin = opO.template get_left_input_cooperative_tensor<half, bfloat, float>(Pc);
        auto va = tV.slice(0, kt), vb = tV.slice(128, kt);
        opO.run(Pin, va, Oa);
        opO.run(Pin, vb, Ob);
    }
    const size_t base = (size_t(kh) * NCH + p.C_OFF + c) * RKH + head * 16;
    for (int g = 0; g < 16; g++) {
        const int r = fm + (g & 1) * 8, col = (g >> 1) * 16 + fn;
        *(device float4*)(PO + (base + r) * 256 + col) = float4(Oa[4 * g], Oa[4 * g + 1], Oa[4 * g + 2], Oa[4 * g + 3]);
        *(device float4*)(PO + (base + r) * 256 + 128 + col) = float4(Ob[4 * g], Ob[4 * g + 1], Ob[4 * g + 2], Ob[4 * g + 3]);
    }
    if ((lane & 9) == 0) {PM[base + fm] = m0; PL[base + fm] = l0; PM[base + fm + 8] = m1; PL[base + fm + 8] = l1;}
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
    const uint j = j3.x;
    const uint r = tgp.y, kh = tgp.z;
    const int RKH = 16 * Q4G_GQA, PW = 82, TAIL = 80;
    const int t = int(r) & 15, CAP = p.CAP;
    const size_t o = (size_t(kh) * RKH + r) * TAIL + j;
    if (int(j) >= PLAN[t * PW + 1]) {TS[o] = -INFINITY; return;}
    device const bfloat16_t* qr = QB + (size_t(kh) * RKH + r) * 256;
    device const bfloat16_t* kr = K + (size_t(kh) * CAP + size_t(PLAN[t * PW + 2 + j])) * 256;
    float sc = 0.0f;
    for (int d = 0; d < 256; ++d) sc = fma(float(qr[d]), float(kr[d]), sc);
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
    const uint e = e3.x;
    const uint r = tgp.y, kh = tgp.z;
    const int RKH = 16 * Q4G_GQA, PW = 82, TAIL = 80;
    const int NCH = p.NCH, CAP = p.CAP, N = Q4G_M, t = int(r) & 15, h = int(r) >> 4;
    if (t >= N) return;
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
        const float vv = float(V[(size_t(kh) * CAP + size_t(PLAN[t * PW + 2 + j])) * 256 + e]);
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

// 9. Flash Attention Merge + Fused Q-Gate -> half [M, HEADS * 256]
[[kernel]] void k_q4d_attn_flash_merge(
    device const float* PO [[buffer(0)]],
    device const float* PM [[buffer(1)]],
    device const float* PL [[buffer(2)]],
    device const half* ALL [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant Q4DArgs& p [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint e = tgid.x * 64u + tid3.x;
    const uint t = tgid.y / uint(Q4G_GQA);
    const uint h = tgid.y % uint(Q4G_GQA);
    const uint kh = tgid.z;
    if (e >= 256u || t >= uint(Q4G_M)) return;
    const uint RKH = uint(Q4G_GQA) * 16u;
    const uint r = h * 16u + t;

    float m = -INFINITY, den = 0.0f, acc = 0.0f;
    for (int c = 0; c < p.NCH; ++c) {
        const size_t i = (size_t(kh) * uint(p.NCH) + uint(c)) * RKH + r;
        const float mc = PM[i];
        if (!(mc > -INFINITY)) continue;
        const float nm = max(m, mc), a = m == nm ? 1.0f : exp(m - nm), b = mc == nm ? 1.0f : exp(mc - nm);
        den = den * a + PL[i] * b;
        acc = acc * a + PO[i * 256u + e] * b;
        m = nm;
    }
    const float val = den > 0.0f ? float(bfloat16_t(acc / den)) : 0.0f;
    const uint gh = kh * uint(Q4G_GQA) + h;
    const uint ALL_S = uint(Q4G_HEADS) * 512u + uint(Q4G_KVH) * 512u;
    const float gv = float(ALL[size_t(t) * ALL_S + gh * 512u + 256u + e]);
    const float gated = val * (1.0f / (1.0f + exp(-gv)));  // as qwen4_attn_gate
    Y[size_t(t) * (uint(Q4G_HEADS) * 256u) + gh * 256u + e] = half(float(bfloat16_t(gated)));
}

// 10. Router projection [M, E + 1] F32 (1 <= M <= 16, X is F32/F16 [M, K], W can be bits=0/4/8).
// Direct L1/L2 loads of X (64 KB fits in L2 and broadcasts across 4 simdgroups/TG): 0 TG mem, 0 barriers, 65 TGs, bit-exact FMA order.
[[kernel]] void k_q4d_router_proj(
    device const uchar* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]],
    device const ushort* B [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant Q4DArgs& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    const uint O = uint(Q4G_E + 1);
    if (row >= O) return;
    const uint t0 = tgid.y * 8u;
    const uint n_loc = min(8u, uint(Q4G_M) - t0);
    const uint K = uint(Q4G_K);
    float acc[8];
    for (uint tl = 0u; tl < 8u; ++tl) acc[tl] = 0.0f;
    const uint wstride = Q4G_BITS == 4 ? (K >> 3) : (Q4G_BITS == 8 ? (K >> 2) : K);
    const uint sstride = K / uint(max(1, Q4G_GS));
    const uint k4 = K >> 2;

    for (uint k0 = 0u; k0 < K; k0 += 512u) {
        const uint k = k0 + lane * 16u;
        const uint xk4 = k >> 2;
        if (Q4G_BITS == 4) {
            const uint2 cw = *(device const uint2*)((device const uint*)W + size_t(row) * wstride + (k >> 3));
            const uint g = k / uint(Q4G_GS);
            if (Q4G_MXFP4) {
                const float sc = q4d_e8m0(uint(S[size_t(row) * sstride + g]));
                float4 wv[4];
                wv[0] = float4(Q4D_MXFP4[cw.x & 15u], Q4D_MXFP4[(cw.x >> 4) & 15u], Q4D_MXFP4[(cw.x >> 8) & 15u], Q4D_MXFP4[(cw.x >> 12) & 15u]);
                wv[1] = float4(Q4D_MXFP4[(cw.x >> 16) & 15u], Q4D_MXFP4[(cw.x >> 20) & 15u], Q4D_MXFP4[(cw.x >> 24) & 15u], Q4D_MXFP4[(cw.x >> 28) & 15u]);
                wv[2] = float4(Q4D_MXFP4[cw.y & 15u], Q4D_MXFP4[(cw.y >> 4) & 15u], Q4D_MXFP4[(cw.y >> 8) & 15u], Q4D_MXFP4[(cw.y >> 12) & 15u]);
                wv[3] = float4(Q4D_MXFP4[(cw.y >> 16) & 15u], Q4D_MXFP4[(cw.y >> 20) & 15u], Q4D_MXFP4[(cw.y >> 24) & 15u], Q4D_MXFP4[(cw.y >> 28) & 15u]);
                for (uint tl = 0u; tl < n_loc; ++tl) {
                    const size_t xoff = size_t(t0 + tl) * k4 + xk4;
                    float d = 0.0f;
                    for (int q = 0; q < 4; ++q) {
                        const float4 xv = Q4G_XMODE == 1 ? float4(((device const half4*)X)[xoff + q]) : ((device const float4*)X)[xoff + q];
                        const float4 wf = wv[q];
                        d = fma(xv.x, wf.x, d); d = fma(xv.y, wf.y, d); d = fma(xv.z, wf.z, d); d = fma(xv.w, wf.w, d);
                    }
                    acc[tl] += d * sc;
                }
            } else {
                const float sc = q4d_bf16(((device const ushort*)S)[size_t(row) * sstride + g]);
                const float bi = q4d_bf16(B[size_t(row) * sstride + g]);
                float4 wv[4];
                wv[0] = float4(cw.x & 15u, (cw.x >> 4) & 15u, (cw.x >> 8) & 15u, (cw.x >> 12) & 15u);
                wv[1] = float4((cw.x >> 16) & 15u, (cw.x >> 20) & 15u, (cw.x >> 24) & 15u, (cw.x >> 28) & 15u);
                wv[2] = float4(cw.y & 15u, (cw.y >> 4) & 15u, (cw.y >> 8) & 15u, (cw.y >> 12) & 15u);
                wv[3] = float4((cw.y >> 16) & 15u, (cw.y >> 20) & 15u, (cw.y >> 24) & 15u, (cw.y >> 28) & 15u);
                for (uint tl = 0u; tl < n_loc; ++tl) {
                    const size_t xoff = size_t(t0 + tl) * k4 + xk4;
                    float d = 0.0f, sx = 0.0f;
                    for (int q = 0; q < 4; ++q) {
                        const float4 xv = Q4G_XMODE == 1 ? float4(((device const half4*)X)[xoff + q]) : ((device const float4*)X)[xoff + q];
                        const float4 wf = wv[q];
                        sx += xv.x; d = fma(xv.x, wf.x, d); sx += xv.y; d = fma(xv.y, wf.y, d);
                        sx += xv.z; d = fma(xv.z, wf.z, d); sx += xv.w; d = fma(xv.w, wf.w, d);
                    }
                    acc[tl] += fma(d, sc, sx * bi);
                }
            }
        } else if (Q4G_BITS == 8) {
            const uint g = k / uint(Q4G_GS);
            const float sc = q4d_bf16(((device const ushort*)S)[size_t(row) * sstride + g]);
            const float bi = q4d_bf16(B[size_t(row) * sstride + g]);
            const uint4 w4 = *(device const uint4*)((device const uint*)W + size_t(row) * wstride + (k >> 2));
            const float4 wv[4] = {
                float4(as_type<uchar4>(w4.x)), float4(as_type<uchar4>(w4.y)),
                float4(as_type<uchar4>(w4.z)), float4(as_type<uchar4>(w4.w))
            };
            for (uint tl = 0u; tl < n_loc; ++tl) {
                const size_t xoff = size_t(t0 + tl) * k4 + xk4;
                float pr = 0.0f, sx = 0.0f;
                for (int q = 0; q < 4; ++q) {
                    const float4 xv = Q4G_XMODE == 1 ? float4(((device const half4*)X)[xoff + q]) : ((device const float4*)X)[xoff + q];
                    const float4 wf = wv[q];
                    sx += xv.x; pr = fma(xv.x, wf.x, pr);
                    sx += xv.y; pr = fma(xv.y, wf.y, pr);
                    sx += xv.z; pr = fma(xv.z, wf.z, pr);
                    sx += xv.w; pr = fma(xv.w, wf.w, pr);
                }
                acc[tl] += fma(pr, sc, sx * bi);
            }
        } else {
            float4 wv[4];
            if (Q4G_WMODE == 1) {
                device const half4* wr = (device const half4*)((device const half*)W + size_t(row) * K + k);
                for (int q = 0; q < 4; ++q) wv[q] = float4(wr[q]);
            } else if (Q4G_WMODE == 2) {
                device const ushort4* wr = (device const ushort4*)((device const ushort*)W + size_t(row) * K + k);
                for (int q = 0; q < 4; ++q) wv[q] = q4d_bf16x4(wr[q]);
            } else {
                device const float4* wr = (device const float4*)((device const float*)W + size_t(row) * K + k);
                for (int q = 0; q < 4; ++q) wv[q] = wr[q];
            }
            for (uint tl = 0u; tl < n_loc; ++tl) {
                const size_t xoff = size_t(t0 + tl) * k4 + xk4;
                for (int q = 0; q < 4; ++q) {
                    const float4 xv = Q4G_XMODE == 1 ? float4(((device const half4*)X)[xoff + q]) : ((device const float4*)X)[xoff + q];
                    acc[tl] += dot(xv, wv[q]);
                }
            }
        }
    }
    for (uint tl = 0u; tl < n_loc; ++tl) {
        const float sum = simd_sum(acc[tl]);
        if (lane == 0u) Y[size_t(t0 + tl) * O + row] = sum;
    }
}

// 11. Router Top-K + Shared Sigmoid
// router softmax + top-k + shared-expert sigmoid for token t on one simdgroup; TIDS (threadgroup, optional) gets the
// ids, the device outputs are written when WRITE
inline void q4d_topk_body(device const float* RSH, device uint* IDS, device float* WTS, device float* SW,
                          constant Q4DArgs& p, uint t, ushort lane, threadgroup uint* TIDS, bool WRITE) {
    const uint E = uint(Q4G_E), K = uint(Q4G_TOPK);
    const uint R = (E + 31u) / 32u;
    device const float* row = RSH + size_t(t) * (E + 1u);
    float v[16], pr[16];
    float m = -1.0e30f;
    for (uint r = 0u; r < R; ++r) {
        const uint j = lane + 32u * r;
        v[r] = j < E ? row[j] : -1.0e30f;
        m = max(m, v[r]);
    }
    m = simd_max(m);
    float s = 0.0f;
    for (uint r = 0u; r < R; ++r) {
        const uint j = lane + 32u * r;
        pr[r] = j < E ? exp(clamp(v[r] - m, -80.0f, 0.0f)) : 0.0f;
        s += pr[r];
    }
    s = max(simd_sum(s), 1.0e-30f);
    for (uint r = 0u; r < R; ++r) pr[r] /= s;
    float sel_sum = 0.0f;
    for (uint i = 0u; i < K; ++i) {
        float best_v = -1.0f;
        uint best_j = 0xffffffffu;
        for (uint r = 0u; r < R; ++r) {
            const uint j = lane + 32u * r;
            if (j < E && (pr[r] > best_v || (pr[r] == best_v && j < best_j))) { best_v = pr[r]; best_j = j; }
        }
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(best_v, d);
            const uint oj = simd_shuffle_xor(best_j, d);
            if (ov > best_v || (ov == best_v && oj < best_j)) { best_v = ov; best_j = oj; }
        }
        if (lane == 0u && WRITE) { IDS[size_t(t) * K + i] = best_j; WTS[size_t(t) * K + i] = best_v; }
        if (lane == 0u && TIDS) TIDS[i] = best_j;
        sel_sum += best_v;
        for (uint r = 0u; r < R; ++r) if (lane + 32u * r == best_j) pr[r] = -1.0f;
    }
    if (lane == 0u && WRITE) {
        const float denom = max(sel_sum, 6.103515625e-5f);
        for (uint i = 0u; i < K; ++i) WTS[size_t(t) * K + i] /= denom;
        SW[t] = 1.0f / (1.0f + exp(-clamp(row[E], -80.0f, 80.0f)));
    }
}
[[kernel]] void k_q4d_moe_topk_sh(
    device const float* RSH [[buffer(0)]],
    device uint* IDS [[buffer(1)]],
    device float* WTS [[buffer(2)]],
    device float* SW [[buffer(3)]],
    constant Q4DArgs& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    q4d_topk_body(RSH, IDS, WTS, SW, p, t, lane, nullptr, true);
}

// 12. SwiGLU for shared expert: [M, 2*FF] half -> [M, FF] half
[[kernel]] void k_q4d_swiglu(
    device const half4* GU [[buffer(0)]],
    device half4* Y [[buffer(1)]],
    constant Q4DArgs& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]])
{
    const uint ff4 = uint(Q4G_N) >> 2;
    device const half4* row = GU + size_t(t) * (ff4 * 2u);
    device half4* dst = Y + size_t(t) * ff4;
    for (uint j = tid; j < ff4; j += 128u) {
        const float4 g = float4(row[j]), u = float4(row[ff4 + j]);
        dst[j] = half4((g / (float4(1.0f) + exp(-g))) * u);
    }
}

)METAL";
