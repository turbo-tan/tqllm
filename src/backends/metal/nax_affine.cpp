#include "nax_affine.hpp"
#include "contig_rc.hpp"
#include "debug.hpp"
#include "shape_constants.hpp"
#include "tq4.hpp"
#include "q6.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>

namespace mx = mlx::core;
namespace tqllm::mlx_backend {
namespace {
void check_shape(uint64_t rows, uint64_t columns, int bits, int group) {
    if ((bits != 4 && bits != 6) || (group != 16 && group != 32 && group != 64 && group != 128) || rows == 0 || rows % 32 || columns % group)
        throw std::invalid_argument("nax affine needs 4/6 bits, group 16/32/64/128, rows % 32 == 0, columns % group == 0");
}
// Lane layout of one 16x16 fragment (MLX steel NAX): element i of lane l sits at row fm + (i/4)*8, column fn + i%4.
inline int lane_fm(int lane) {return ((lane >> 2) & 4) | ((lane >> 1) & 3);}
inline int lane_fn(int lane) {return ((((lane >> 2) & 2) | (lane & 1)) * 4);}

const char* kHeader = R"METAL(
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
constant half TQ4_LEVEL[16] = {6.0h, 18.0h, 31.0h, 44.0h, 58.0h, 75.0h, 96.0h, 127.0h,
                                -6.0h, -18.0h, -31.0h, -44.0h, -58.0h, -75.0h, -96.0h, -127.0h};
constant half MXFP4_LEVEL[16] = {0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
                                  -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h};
constant int8_t MXFP4_I8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constant int8_t TQ4_I8[16] = {6, 18, 31, 44, 58, 75, 96, 127, -6, -18, -31, -44, -58, -75, -96, -127};
inline float4 bf16x4(ushort4 v) {return float4(as_type<float>(uint(v.x) << 16), as_type<float>(uint(v.y) << 16),
                                               as_type<float>(uint(v.z) << 16), as_type<float>(uint(v.w) << 16));}
inline half4 nax_x4(const device void* X, size_t off, int xm) {
    if (xm == 1) return *(const device half4*)((const device half*)X + off);
    if (xm == 2) return half4(bf16x4(*(const device ushort4*)((const device ushort*)X + off)));
    return half4(*(const device float4*)((const device float*)X + off));
}
inline float nax_xf(const device void* X, size_t off, int xm) {
    if (xm == 1) return float(((const device half*)X)[off]);
    if (xm == 2) return as_type<float>(uint(((const device ushort*)X)[off]) << 16);
    return ((const device float*)X)[off];
}
inline void nax_store_y(device void* Y, size_t oi, float v, int om) {
    if (om == 1) ((device half*)Y)[oi] = half(v);
    else if (om == 2) ((device bfloat16_t*)Y)[oi] = bfloat16_t(v);
    else ((device float*)Y)[oi] = v;
}
inline void nax_decode4(uint2 w, float4 s0, float4 s1, float4 b0, float4 b1, thread half* cb, bool mxfp4, bool tq4) {
    if (mxfp4) {
        for (short i = 0; i < 8; ++i) {
            cb[i] = half(float(MXFP4_LEVEL[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
            cb[8 + i] = half(float(MXFP4_LEVEL[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
        }
    } else if (tq4) {
        for (short i = 0; i < 8; ++i) {
            cb[i] = half(float(TQ4_LEVEL[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
            cb[8 + i] = half(float(TQ4_LEVEL[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
        }
    } else {
        for (short p = 0; p < 4; ++p) {
            const uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
            const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
            const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
            const half2 v0 = half2(fma(q0, float2(s0[p]), float2(b0[p])));
            const half2 v1 = half2(fma(q1, float2(s1[p]), float2(b1[p])));
            cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
        }
    }
}
// c += a x b on the matrix unit, 16 x 32 x 16, with the operands and the accumulator in plain registers (the MLX
// steel NAX pattern): a = 16 rows x 16 k (rows fm, fm + 8; k fn .. fn + 3), b = the lane's decoded weight fragment
inline void nax_mma(thread float* c, thread const half* a, thread const half* b) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 8; i++) ca[i] = a[i];
    for (short i = 0; i < 16; i++) {cb[i] = b[i]; cc[i] = c[i];}
    op.run(ca, cb, cc);
    for (short i = 0; i < 16; i++) c[i] = cc[i];
}
)METAL";

const char* kSource = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    // BPT 32-column blocks per threadgroup, SPLIT simdgroups per block, each over K / SPLIT
    constexpr int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT;
    const int split = int(sg % SPLIT);
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    const bool valid_blk = blk < uint(N / 32);
    constexpr int E = MR > 32 ? 64 : (MR > 16 ? 32 : 16);
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * E : 1];
    const int row0 = int(threadgroup_position_in_grid.y) * MR;
    const int rows = min(int(R[0]) - row0, MR);
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; i++) cc[i] = 0.0f;
#if NAX_WIDE
    auto ca2 = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; i++) cc2[i] = 0.0f;
#endif
#if NAX_WIDE > 1
    // 64-row prefill tile: four row tiles share every decoded weight fragment
    auto ca3 = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    auto ca4 = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cc4 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; i++) {cc3[i] = 0.0f; cc4[i] = 0.0f;}
#endif
    const device uint2* wp = (const device uint2*)W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const device uint* hp = (const device uint*)H + (BITS == 6 ? ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane : 0);
    const device ushort* sp = S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    // Q6: int8 sub-block scales [blocks, groups, 32] in S, the FP16 super-block scale d [blocks, K / 256, 32] in Bz
    const device char* sq = (const device char*)S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device ushort* dq = Bz + (size_t)blk * (K / 256) * 32;
    const int g0 = split * (KS / GS);  // this split's first group: d is indexed by the absolute group (a split may be < 256 wide)
    const device ushort* bp = Bz + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const size_t xbase = (size_t)(row0 + fm) * K + fn + split * KS;
    if (valid_blk) for (int g = 0; g < KS / GS; g++) {
        // Q6: FP32 scales (Q6_K d * sub-block scale, exact), codes 0..63 with the implied bias -32 * scale
        // Q6 scale = d x sub-scale, exact in FP32 (11-bit x 8-bit): the same value the packer used to store
        const float4 s0 = Q6 ? float4(as_type<half4>(*(const device ushort4*)(dq + ((g0 + g) / 16) * 32 + fn))) * float4(*(const device char4*)(sq + g * 32 + fn))
                        : TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn)))
                              : bf16x4(*(const device ushort4*)(sp + g * 32 + fn));
        const float4 s1 = Q6 ? float4(as_type<half4>(*(const device ushort4*)(dq + ((g0 + g) / 16) * 32 + 16 + fn))) * float4(*(const device char4*)(sq + g * 32 + 16 + fn))
                        : TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn)))
                              : bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn));
        const float4 b0 = Q6 ? -32.0f * s0 : (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
        const float4 b1 = Q6 ? -32.0f * s1 : (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
        for (short t = 0; t < GS / 16; t++) {
            const int ks = g * (GS / 16) + t;
            half4 a0 = fm < rows ? nax_x4((const device void*)X, xbase + ks * 16, XMODE) : half4(0.0h);
            half4 a1 = fm + 8 < rows ? nax_x4((const device void*)X, xbase + 8 * K + ks * 16, XMODE) : half4(0.0h);
            for (short i = 0; i < 4; i++) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            uint2 w = wp[ks * 32];
            uint h = BITS == 6 ? hp[ks * 32] : 0u;
            if (MXFP4) {
                for (short i = 0; i < 8; i++) {
                    cb[i] = half(float(MXFP4_LEVEL[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
                    cb[8 + i] = half(float(MXFP4_LEVEL[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
                }
            } else if (TQ4 && !NAX_WIDE) {
                // 16-row kernel (decode, verify): the constant table is cheaper here (j582: ALU decode 97.9 vs 70.1 ms)
                for (short i = 0; i < 8; i++) {
                    const float sa = s0[i & 3], sb = s1[i & 3];
                    cb[i] = half(float(TQ4_LEVEL[(w.x >> (4 * i)) & 15u]) * sa);
                    cb[8 + i] = half(float(TQ4_LEVEL[(w.y >> (4 * i)) & 15u]) * sb);
                }
            } else if (TQ4) {
                // 32-row kernel (prefill, compute-bound): levels as bytes of two words, select + shift, same values
                // (j582: 8K prefill 255 vs 100 tok/s)
                for (short i = 0; i < 8; i++) {
                    const uint ca = (w.x >> (4 * i)) & 15u, cbits = (w.y >> (4 * i)) & 15u;
                    const float la = float(((ca & 4u ? 0x7F604B3Au : 0x2C1F1206u) >> (8u * (ca & 3u))) & 0xFFu);
                    const float lb = float(((cbits & 4u ? 0x7F604B3Au : 0x2C1F1206u) >> (8u * (cbits & 3u))) & 0xFFu);
                    cb[i] = half((ca & 8u ? -la : la) * s0[i & 3]);
                    cb[8 + i] = half((cbits & 8u ? -lb : lb) * s1[i & 3]);
                }
            } else
            for (short p = 0; p < 4; p++) {
                uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                if (BITS == 6) {
                    l0 |= ((h >> (2 * p)) & 0x00030003u) << 4;
                    l1 |= ((h >> (8 + 2 * p)) & 0x00030003u) << 4;
                }
                const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
                const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
                const half2 v0 = half2(fma(q0, float2(s0[p]), float2(b0[p])));
                const half2 v1 = half2(fma(q1, float2(s1[p]), float2(b1[p])));
                cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
            }
            op.run(ca, cb, cc);
#if NAX_WIDE
            {
                half4 a2 = fm + 16 < rows ? nax_x4((const device void*)X, xbase + 16 * K + ks * 16, XMODE) : half4(0.0h);
                half4 a3 = fm + 24 < rows ? nax_x4((const device void*)X, xbase + 24 * K + ks * 16, XMODE) : half4(0.0h);
                for (short i = 0; i < 4; i++) { ca2[i] = a2[i]; ca2[4 + i] = a3[i]; }
                op.run(ca2, cb, cc2);
            }
#endif
#if NAX_WIDE > 1
            {
                half4 a4 = fm + 32 < rows ? nax_x4((const device void*)X, xbase + 32 * K + ks * 16, XMODE) : half4(0.0h);
                half4 a5 = fm + 40 < rows ? nax_x4((const device void*)X, xbase + 40 * K + ks * 16, XMODE) : half4(0.0h);
                for (short i = 0; i < 4; i++) { ca3[i] = a4[i]; ca3[4 + i] = a5[i]; }
                op.run(ca3, cb, cc3);
                half4 a6 = fm + 48 < rows ? nax_x4((const device void*)X, xbase + 48 * K + ks * 16, XMODE) : half4(0.0h);
                half4 a7 = fm + 56 < rows ? nax_x4((const device void*)X, xbase + 56 * K + ks * 16, XMODE) : half4(0.0h);
                for (short i = 0; i < 4; i++) { ca4[i] = a6[i]; ca4[4 + i] = a7[i]; }
                op.run(ca4, cb, cc4);
            }
#endif
        }
    }
    if (SPLIT > 1) {
        // partials meet in threadgroup memory; split 0 adds them in split order, so the sum order is fixed per element
        if (valid_blk) {
            threadgroup float* mine = part + ((local * SPLIT + split) * 32 + lane) * E;
            for (short i = 0; i < 16; i++) mine[i] = cc[i];
#if NAX_WIDE
            for (short i = 0; i < 16; i++) mine[16 + i] = cc2[i];
#endif
#if NAX_WIDE > 1
            for (short i = 0; i < 16; i++) {mine[32 + i] = cc3[i]; mine[48 + i] = cc4[i];}
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (split != 0 || !valid_blk) return;
        for (int p = 1; p < SPLIT; p++) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * E;
            for (short i = 0; i < 16; i++) cc[i] = cc[i] + other[i];
#if NAX_WIDE
            for (short i = 0; i < 16; i++) cc2[i] = cc2[i] + other[16 + i];
#endif
#if NAX_WIDE > 1
            for (short i = 0; i < 16; i++) {cc3[i] = cc3[i] + other[32 + i]; cc4[i] = cc4[i] + other[48 + i];}
#endif
        }
    } else if (!valid_blk) {
        return;
    }
    const uint col0 = blk * 32 + fn;
    for (short i = 0; i < 16; i++) {
        const short r = fm + ((i & 7) >> 2) * 8;
        const uint c = col0 + (i >> 3) * 16 + (i & 3);
        if (r < rows) nax_store_y((device void*)Y, (size_t)(row0 + r) * N + c, BF ? float(bfloat16_t(float(cc[i]))) : float(cc[i]), OMODE);
#if NAX_WIDE
        if (r + 16 < rows) nax_store_y((device void*)Y, (size_t)(row0 + r + 16) * N + c, BF ? float(bfloat16_t(float(cc2[i]))) : float(cc2[i]), OMODE);
#endif
#if NAX_WIDE > 1
        if (r + 32 < rows) nax_store_y((device void*)Y, (size_t)(row0 + r + 32) * N + c, BF ? float(bfloat16_t(float(cc3[i]))) : float(cc3[i]), OMODE);
        if (r + 48 < rows) nax_store_y((device void*)Y, (size_t)(row0 + r + 48) * N + c, BF ? float(bfloat16_t(float(cc4[i]))) : float(cc4[i]), OMODE);
#endif
    }
)METAL";


// 17-32-row products (short prompts) with one 32 x 32 x 16 matrix op per weight fragment instead of two 16-row ops
// (the 16-row kernel is issue-bound). A and C are placed through the cooperative tensors' own index maps; the weight
// fragment (B, same N x K as the 16-row op) is decoded exactly as in kSource. 4-bit affine and TQ4. Not row-invariant
// with the 16-row kernel (like the prompt kernel); used for prompt rows only.
const char* kRows32 = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT;
    const int split = int(sg % SPLIT);
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    const bool valid_blk = blk < uint(N / 32);
    const int row0 = int(threadgroup_position_in_grid.y) * 32;
    const int rows = min(int(R[0]) - row0, 32);
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (ushort i = 0; i < cc.get_capacity(); i++) cc[i] = 0.0f;
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * 32 : 1];
    const device uint2* wp = (const device uint2*)W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const device ushort* sp = S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device ushort* bp = Bz + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device half* xs = X + (size_t)(row0 + fm) * K + fn + split * KS;
    if (valid_blk) for (int g = 0; g < KS / GS; g++) {
        const float4 s0 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn))) : bf16x4(*(const device ushort4*)(sp + g * 32 + fn));
        const float4 s1 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn))) : bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn));
        const float4 b0 = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
        const float4 b1 = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
        for (short t = 0; t < GS / 16; t++) {
            const int ks = g * (GS / 16) + t;
            // rows fm, fm + 8, fm + 16, fm + 24 x inputs fn .. fn + 3 (the 16-row op's layout, two more row groups)
            for (short q = 0; q < 4; q++) {
                const half4 v = fm + 8 * q < rows ? *(const device half4*)(xs + (size_t)(8 * q) * K + ks * 16) : half4(0.0h);
                for (short i = 0; i < 4; i++) ca[4 * q + i] = v[i];
            }
            const uint2 w = wp[ks * 32];
            if (MXFP4) {
                for (short i = 0; i < 8; i++) {
                    cb[i] = half(float(MXFP4_LEVEL[(w.x >> (4 * i)) & 15u]) * s0[i & 3]);
                    cb[8 + i] = half(float(MXFP4_LEVEL[(w.y >> (4 * i)) & 15u]) * s1[i & 3]);
                }
            } else if (TQ4) {
                for (short i = 0; i < 8; i++) {
                    const uint qa = (w.x >> (4 * i)) & 15u, qb = (w.y >> (4 * i)) & 15u;
                    const float la = float(((qa & 4u ? 0x7F604B3Au : 0x2C1F1206u) >> (8u * (qa & 3u))) & 0xFFu);
                    const float lb = float(((qb & 4u ? 0x7F604B3Au : 0x2C1F1206u) >> (8u * (qb & 3u))) & 0xFFu);
                    cb[i] = half((qa & 8u ? -la : la) * s0[i & 3]);
                    cb[8 + i] = half((qb & 8u ? -lb : lb) * s1[i & 3]);
                }
            } else
            for (short p = 0; p < 4; p++) {
                const uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
                const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
                const half2 v0 = half2(fma(q0, float2(s0[p]), float2(b0[p])));
                const half2 v1 = half2(fma(q1, float2(s1[p]), float2(b1[p])));
                cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
            }
            op.run(ca, cb, cc);
        }
    }
    if (SPLIT > 1) {
        if (valid_blk) {
            threadgroup float* mine = part + ((local * SPLIT + split) * 32 + lane) * 32;
            for (ushort i = 0; i < cc.get_capacity(); i++) mine[i] = cc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (split != 0 || !valid_blk) return;
        for (int p = 1; p < SPLIT; p++) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * 32;
            for (ushort i = 0; i < cc.get_capacity(); i++) cc[i] = cc[i] + other[i];
        }
    } else if (!valid_blk) {
        return;
    }
    for (ushort i = 0; i < cc.get_capacity(); i++) {
        if (!cc.is_valid_element(i)) continue;
        const auto idx = cc.get_multidimensional_index(i);   // (column, row)
        const int r = int(idx[1]);
        if (r >= rows) continue;
        const float v = BF ? float(bfloat16_t(float(cc[i]))) : float(cc[i]);
        Y[(size_t)(row0 + r) * N + blk * 32 + uint(idx[0])] = v;
    }
)METAL";

// Verify / decode FFN gate and up in one launch with SwiGLU in the epilogue (16-row kernel, 4-bit affine or TQ4): each
// simdgroup decodes the same 32-row block of the gate and of the up matrix, both matmuls share the input fragment, and
// since both accumulators have the same lane layout every thread holds gate and up of the same (row, column), so it
// writes h = bf16(bf16(silu(bf16(gate))) * bf16(up)) directly: one launch instead of two matmuls and the elementwise ops.
// Split-K partials meet in threadgroup memory in split order (as the matmul kernel), so a row's result does not depend
// on the other rows: one row and a verify batch agree bit for bit.
const char* kSwiglu = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT;
    const int split = int(sg % SPLIT);
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    const bool valid_blk = blk < uint(N / 32);
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * 32 : 1];
    const int rows = min(int(R[0]), 16);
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
    for (short i = 0; i < 16; i++) {ag[i] = 0.0f; au[i] = 0.0f;}
    const size_t wofs = ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const size_t sofs = ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device uint2* wg = (const device uint2*)WG + wofs;
    const device uint2* wu = (const device uint2*)WU + wofs;
    const device half* xs = X + (size_t)fm * K + fn + split * KS;
    if (valid_blk) for (int g = 0; g < KS / GS; g++) {
        float4 sg0, sg1, su0, su1, bg0 = 0.0f, bg1 = 0.0f, bu0 = 0.0f, bu1 = 0.0f;
        if (TQ4) {
            sg0 = float4(as_type<half4>(*(const device ushort4*)(SG + sofs + g * 32 + fn)));
            sg1 = float4(as_type<half4>(*(const device ushort4*)(SG + sofs + g * 32 + 16 + fn)));
            su0 = float4(as_type<half4>(*(const device ushort4*)(SU + sofs + g * 32 + fn)));
            su1 = float4(as_type<half4>(*(const device ushort4*)(SU + sofs + g * 32 + 16 + fn)));
        } else {
            sg0 = bf16x4(*(const device ushort4*)(SG + sofs + g * 32 + fn));
            sg1 = bf16x4(*(const device ushort4*)(SG + sofs + g * 32 + 16 + fn));
            su0 = bf16x4(*(const device ushort4*)(SU + sofs + g * 32 + fn));
            su1 = bf16x4(*(const device ushort4*)(SU + sofs + g * 32 + 16 + fn));
            if (!MXFP4) {
                bg0 = bf16x4(*(const device ushort4*)(BG + sofs + g * 32 + fn));
                bg1 = bf16x4(*(const device ushort4*)(BG + sofs + g * 32 + 16 + fn));
                bu0 = bf16x4(*(const device ushort4*)(BU + sofs + g * 32 + fn));
                bu1 = bf16x4(*(const device ushort4*)(BU + sofs + g * 32 + 16 + fn));
            }
        }
        for (short t = 0; t < GS / 16; t++) {
            const int ks = g * (GS / 16) + t;
            half4 a0 = fm < rows ? *(const device half4*)(xs + ks * 16) : half4(0.0h);
            half4 a1 = fm + 8 < rows ? *(const device half4*)(xs + 8 * K + ks * 16) : half4(0.0h);
            for (short i = 0; i < 4; i++) {ca[i] = a0[i]; ca[4 + i] = a1[i];}
            const uint2 w0 = wg[ks * 32], w1 = wu[ks * 32];
            if (MXFP4) {
                for (short i = 0; i < 8; i++) {
                    cg[i] = half(float(MXFP4_LEVEL[(w0.x >> (4 * i)) & 15u]) * sg0[i & 3]);
                    cg[8 + i] = half(float(MXFP4_LEVEL[(w0.y >> (4 * i)) & 15u]) * sg1[i & 3]);
                    cu[i] = half(float(MXFP4_LEVEL[(w1.x >> (4 * i)) & 15u]) * su0[i & 3]);
                    cu[8 + i] = half(float(MXFP4_LEVEL[(w1.y >> (4 * i)) & 15u]) * su1[i & 3]);
                }
            } else if (TQ4) {
                for (short i = 0; i < 8; i++) {
                    cg[i] = half(float(TQ4_LEVEL[(w0.x >> (4 * i)) & 15u]) * sg0[i & 3]);
                    cg[8 + i] = half(float(TQ4_LEVEL[(w0.y >> (4 * i)) & 15u]) * sg1[i & 3]);
                    cu[i] = half(float(TQ4_LEVEL[(w1.x >> (4 * i)) & 15u]) * su0[i & 3]);
                    cu[8 + i] = half(float(TQ4_LEVEL[(w1.y >> (4 * i)) & 15u]) * su1[i & 3]);
                }
            } else {
                for (short p = 0; p < 4; p++) {
                    const uint l0 = (w0.x >> (4 * p)) & 0x000F000Fu, l1 = (w0.y >> (4 * p)) & 0x000F000Fu;
                    const uint m0 = (w1.x >> (4 * p)) & 0x000F000Fu, m1 = (w1.y >> (4 * p)) & 0x000F000Fu;
                    const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
                    const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
                    const float2 r0 = float2(as_type<half2>(m0 | 0x64006400u)) - 1024.0f;
                    const float2 r1 = float2(as_type<half2>(m1 | 0x64006400u)) - 1024.0f;
                    const half2 v0 = half2(fma(q0, float2(sg0[p]), float2(bg0[p])));
                    const half2 v1 = half2(fma(q1, float2(sg1[p]), float2(bg1[p])));
                    const half2 u0 = half2(fma(r0, float2(su0[p]), float2(bu0[p])));
                    const half2 u1 = half2(fma(r1, float2(su1[p]), float2(bu1[p])));
                    cg[p] = v0.x; cg[p + 4] = v0.y; cg[8 + p] = v1.x; cg[12 + p] = v1.y;
                    cu[p] = u0.x; cu[p + 4] = u0.y; cu[8 + p] = u1.x; cu[12 + p] = u1.y;
                }
            }
            op.run(ca, cg, ag);
            op.run(ca, cu, au);
        }
    }
    if (SPLIT > 1) {
        if (valid_blk) {
            threadgroup float* mine = part + ((local * SPLIT + split) * 32 + lane) * 32;
            for (short i = 0; i < 16; i++) {mine[i] = ag[i]; mine[16 + i] = au[i];}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (split != 0 || !valid_blk) return;
        for (int p = 1; p < SPLIT; p++) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * 32;
            for (short i = 0; i < 16; i++) {ag[i] = ag[i] + other[i]; au[i] = au[i] + other[16 + i];}
        }
    } else if (!valid_blk) {
        return;
    }
    const uint col0 = blk * 32 + fn;
    for (short i = 0; i < 16; i++) {
        const short r = fm + ((i & 7) >> 2) * 8;
        if (r >= rows) continue;
        const uint c = col0 + (i >> 3) * 16 + (i & 3);
        const float gate = float(bfloat16_t(float(ag[i]))), up = float(bfloat16_t(float(au[i])));
        const float act = float(bfloat16_t(gate / (1.0f + metal::exp(-gate))));
        Y[(size_t)r * N + c] = half(float(bfloat16_t(act * up)));  // BF16 value as the FP16 matmul input of ffn_down
    }
)METAL";

// One thread per (32-row block, 16-column step, lane): the 16 codes of its matmul fragment, written as FP16 values
// exactly as the matmul kernel decodes them (half(fma(code, scale, bias)) or half(level * scale)).
const char* kDequant = R"METAL(
    const uint t = thread_position_in_grid.x;
    const uint lane = t % 32u;
    const uint ks = (t / 32u) % uint(STEPS);
    const uint blk = t / 32u / uint(STEPS);
    if (blk >= uint(BLOCKS)) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const uint2 w = ((const device uint2*)W)[((size_t)blk * STEPS + ks) * 32 + lane];
    const uint h = BITS == 6 ? H[((size_t)blk * STEPS + ks) * 32 + lane] : 0u;
    const int g = int(ks * 16u) / GS;
    const device ushort* sp = S + ((size_t)blk * GPR + g) * 32;
    const device ushort* bp = Bz + ((size_t)blk * GPR + g) * 32;
    device half* out = Y + (size_t)(blk * 32 + fn) * K + ks * 16u + fm;
    for (short p = 0; p < 4; p++) {
        float sa, sb, ba = 0.0f, bb = 0.0f;
        if (TQ4) {
            sa = float(as_type<half>(sp[fn + p])); sb = float(as_type<half>(sp[16 + fn + p]));
        } else {
            sa = as_type<float>(uint(sp[fn + p]) << 16); sb = as_type<float>(uint(sp[16 + fn + p]) << 16);
            if (!MXFP4) {
                ba = as_type<float>(uint(bp[fn + p]) << 16); bb = as_type<float>(uint(bp[16 + fn + p]) << 16);
            }
        }
        for (short j = 0; j < 2; j++) {
            const short i = p + 4 * j;
            uint qa = (w.x >> (4 * i)) & 15u, qb = (w.y >> (4 * i)) & 15u;
            half va, vb;
            if (MXFP4) {
                va = half(float(MXFP4_LEVEL[qa]) * sa); vb = half(float(MXFP4_LEVEL[qb]) * sb);
            } else if (TQ4) {
                va = half(float(TQ4_LEVEL[qa]) * sa); vb = half(float(TQ4_LEVEL[qb]) * sb);
            } else {
                if (BITS == 6) {qa |= ((h >> (2 * p + 16 * j)) & 3u) << 4; qb |= ((h >> (8 + 2 * p + 16 * j)) & 3u) << 4;}
                va = half(fma(float(qa), sa, ba)); vb = half(fma(float(qb), sb, bb));
            }
            out[(size_t)p * K + 8 * j] = va;
            out[(size_t)(16 + p) * K + 8 * j] = vb;
        }
    }
)METAL";

// Prefill GEMM on the stored codes (no FP16 weight copy), staged: per 64-input step all SGS x 32 threads dequantize the
// threadgroup's TN columns once into a double-buffered threadgroup stage [k][column], one barrier, then each simdgroup
// runs one RS x TN x 64 matmul2d of its RS input rows (read from device) on the stage while the threads load the next
// step's codes and scales. The tile design follows Splash's gguf_prefill_tile (Apache-2.0, see NOTICE). Epilogue EP:
// 0 plain, 1 silu(Aux) x acc (Aux = the gate output: the up projection fuses SwiGLU), 2 Aux + acc (residual).
// FP16 [m, N] output.
const char* kPrefill = R"METAL(
    // TB 0: stage [k][column], item = one lane's uint2 (8 rows x 2 inputs). TB 1: stage [column][k] (the right operand
    // transposed, K contiguous per column), item = 8 lanes' words of one row quad and input half (4 rows x 8 inputs).
    // PF 1: the next step's codes and scales load while the step's matmul runs.
    constexpr int KS = 64, KQ = KS / 16, THREADS = SGS * 32, STEPS = K / KS;
    constexpr int ITEMS = TB ? (TN / 32) * KQ * 16 : (TN / 32) * KQ * 32, IPT = (ITEMS + THREADS - 1) / THREADS;
    constexpr int E0 = TB ? KS : TN, E1 = TB ? TN : KS;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = sg * 32 + thread_index_in_simdgroup;
    // RF 1: row tiles fastest in the grid (consecutive threadgroups share one column tile's weights, read from DRAM
    // about once and reused from cache; Splash's order), RF 0: column tiles fastest (weights re-read per row tile)
    const uint tile_r = RF ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
    const uint tile_c = RF ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
    const int orig_row0 = int(tile_r) * (SGS * RS) + int(sg) * RS;
    // NOPAD: for the last partial tile, overlap-shift the partial simdgroup (row0 -> m-RS) or skip entirely-out-of-range
    // simdgroups; FULL stays 1 so the A tensor takes RS as a static extent. R[0] = true m (not padded).
    const bool np_skip = NOPAD && (orig_row0 >= int(R[0]));
    const int row0 = (NOPAD && !np_skip && orig_row0 + RS > int(R[0])) ? int(R[0]) - RS : orig_row0;
    // FULL: m is a multiple of SGS * RS, so every tile holds RS rows; the A tensor takes RS as a static extent and the
    // matmul and the store drop the per-row bounds check (the right operand's TN always divides N).
    const int rows = (FULL && !NOPAD) ? RS : (np_skip ? 0 : clamp(int(R[0]) - orig_row0, 0, RS));
    const int H_OUT = HC > 0 ? N / (HC > 0 ? HC : 1) : N;
    const uint col0 = tile_c * uint(TN);
    threadgroup half stage[2 * KS * TN];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(RS, TN, KS, false, TB != 0, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<1>> op;
    typedef typename metal::conditional<X_BF16 != 0, bfloat, half>::type XT;
    // LDX: the input row stride (>= K; the HC up-mix reads the low columns of the fused down | inject output in place)
    auto a = metal::tensor((device XT*)X + (size_t)(rows > 0 ? row0 : 0) * LDX, metal::dextents<int, 2>{K, FULL ? RS : max(rows, 1)},
                           metal::array<int, 2>{1, LDX});
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> bt0(stage, metal::dextents<int, 2>{E0, E1},
                                                                                   metal::array<int, 2>{1, E0});
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> bt1(stage + KS * TN, metal::dextents<int, 2>{E0, E1},
                                                                                   metal::array<int, 2>{1, E0});
    auto b0 = bt0.template slice<E0, E1>(0, 0), b1 = bt1.template slice<E0, E1>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a.template slice<KS, RS>(0, 0))>, metal::remove_addrspace_t<decltype(b0)>, float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    threadgroup half lvl[(TQ4 || MXFP4) ? 16 : 1];
    if ((TQ4 || MXFP4) && tid < 16) lvl[tid] = MXFP4 ? MXFP4_LEVEL[tid] : TQ4_LEVEL[tid];
    if (TQ4 || MXFP4) threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint* W32 = (const device uint*)W;
    uint wq[IPT][TB ? 8 : 2];
    ushort4 sq0[IPT], sq1[IPT], bq0[IPT], bq1[IPT];
    float mix[HC > 0 ? 32 : 1];
#if defined(TQ_LAZY)
    // lazy norm (LZK K segments): A holds the raw residual rows; gamma LG [K] scales the staged weights and the
    // per-row inverse RMS LI [m, LZK] scales each segment's partial product into tot
    constexpr int SEG_STEPS = LZK > 0 ? STEPS / LZK : 1;
    float tot[LZK > 0 ? RS * TN / 32 : 1];
    if (LZK > 0) for (ushort i = 0; i < RS * TN / 32; ++i) tot[i] = 0.0f;
#endif
    if (HC > 0) for (ushort i = 0; i < acc.get_capacity(); ++i) mix[i] = 0.0f;
#define TQ_STAGE_LOAD(STEP)                                                                                       \
    for (short it = 0; it < IPT; it++) {                                                                          \
        const uint u = tid + it * THREADS;                                                                        \
        if (u >= uint(ITEMS)) break;                                                                              \
        if (TB) {                                                                                                 \
            const uint wsel = (u >> 1) & 1u, fn4 = (u >> 2) & 3u, bl = (u >> 4) / KQ;                             \
            const uint kstep = uint(STEP) * KQ + (u >> 4) % KQ;                                                   \
            const device uint* wp = W32 + ((size_t)(blk0_s + bl) * (K / 16) + kstep) * 64 + wsel;                 \
            for (uint fm = 0; fm < 8u; fm++)                                                                      \
                wq[it][fm] = wp[(((fm & 4u) << 2) | ((fn4 & 2u) << 2) | ((fm & 3u) << 1) | (fn4 & 1u)) * 2];      \
            const size_t sb = ((size_t)(blk0_s + bl) * (K / GS) + kstep * 16 / GS) * 32 + wsel * 16 + fn4 * 4;   \
            sq0[it] = *(const device ushort4*)(S + sb);                                                           \
            if (!TQ4 && !MXFP4) bq0[it] = *(const device ushort4*)(Bz + sb);                                      \
        } else {                                                                                                  \
            const uint l = u & 31u, bl = (u >> 5) / KQ, kstep = uint(STEP) * KQ + (u >> 5) % KQ;                  \
            const uint fn4 = ((l >> 2) & 2u) | (l & 1u);                                                          \
            const device uint* wp = W32 + (((size_t)(blk0_s + bl) * (K / 16) + kstep) * 32 + l) * 2;              \
            wq[it][0] = wp[0]; wq[it][1] = wp[1];                                                                 \
            const size_t sb = ((size_t)(blk0_s + bl) * (K / GS) + kstep * 16 / GS) * 32 + fn4 * 4;               \
            sq0[it] = *(const device ushort4*)(S + sb); sq1[it] = *(const device ushort4*)(S + sb + 16);          \
            if (!TQ4 && !MXFP4) {bq0[it] = *(const device ushort4*)(Bz + sb); bq1[it] = *(const device ushort4*)(Bz + sb + 16);} \
        }                                                                                                         \
    }
    for (int s = 0; s < (HC > 0 ? HC : 1); ++s) {
    const uint blk0_s = (uint(s) * uint(H_OUT) + col0) / 32u;
    if (s > 0) for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    if (PF) {TQ_STAGE_LOAD(0)}
    for (int st = 0; st < STEPS; st++) {
        const int buf = st & 1;
        if (!PF) {TQ_STAGE_LOAD(st)}
        for (short it = 0; it < IPT; it++) {
            const uint u = tid + it * THREADS;
            if (u >= uint(ITEMS)) break;
            if (TB) {
                const uint kh = u & 1u, wsel = (u >> 1) & 1u, fn4 = (u >> 2) & 3u, kq = (u >> 4) % KQ, bl = (u >> 4) / KQ;
                const float4 s = TQ4 ? float4(as_type<half4>(sq0[it])) : bf16x4(sq0[it]);
                const float4 c = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(bq0[it]);
                threadgroup half* dst = stage + buf * (KS * TN) + (bl * 32 + wsel * 16 + fn4 * 4) * KS + kq * 16 + kh * 8;
#if defined(TQ_LAZY)
                float gk[8];
                for (short fm = 0; fm < 8; fm++) gk[fm] = LZK > 0 ? LG[st * KS + kq * 16 + kh * 8 + fm] : 1.0f;
#endif
                for (short p = 0; p < 4; p++) {
                    half v[8];
                    for (short fm = 0; fm < 8; fm++) {
                        const uint q = (wq[it][fm] >> (4u * (p + 4u * kh))) & 15u;
#if defined(TQ_LAZY)
                        if (TQ4 || MXFP4) {
                            v[fm] = half(float(lvl[q]) * s[p] * gk[fm]);
                        } else {
                            v[fm] = half(fma(float(q), s[p], c[p]) * gk[fm]);
                        }
#else
                        if (TQ4 || MXFP4) {
                            v[fm] = half(float(lvl[q]) * s[p]);
                        } else {
                            v[fm] = half(fma(float(q), s[p], c[p]));
                        }
#endif
                    }
                    *(threadgroup half4*)(dst + p * KS) = half4(v[0], v[1], v[2], v[3]);
                    *(threadgroup half4*)(dst + p * KS + 4) = half4(v[4], v[5], v[6], v[7]);
                }
                continue;
            }
            const uint l = u & 31u, bl = (u >> 5) / KQ, kq = (u >> 5) % KQ;
            const uint fm = ((l >> 2) & 4u) | ((l >> 1) & 3u), fn4 = ((l >> 2) & 2u) | (l & 1u);
            const uint2 w = uint2(wq[it][0], wq[it][1]);
            half4 xl, xh, yl, yh;   // rows fn4 * 4 + p (x) and + 16 (y), inputs fm (l) and fm + 8 (h)
            if (TQ4 || MXFP4) {
                const float4 s0 = TQ4 ? float4(as_type<half4>(sq0[it])) : bf16x4(sq0[it]);
                const float4 s1 = TQ4 ? float4(as_type<half4>(sq1[it])) : bf16x4(sq1[it]);
                for (short p = 0; p < 4; p++) {
                    const uint q[4] = {(w.x >> (4 * p)) & 15u, (w.x >> (4 * p + 16)) & 15u, (w.y >> (4 * p)) & 15u, (w.y >> (4 * p + 16)) & 15u};
                    xl[p] = half(float(lvl[q[0]]) * s0[p]); xh[p] = half(float(lvl[q[1]]) * s0[p]);
                    yl[p] = half(float(lvl[q[2]]) * s1[p]); yh[p] = half(float(lvl[q[3]]) * s1[p]);
                }
            } else {
                const float4 s0 = bf16x4(sq0[it]), s1 = bf16x4(sq1[it]), c0 = bf16x4(bq0[it]), c1 = bf16x4(bq1[it]);
                for (short p = 0; p < 4; p++) {
                    const uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                    const float2 q0 = float2(as_type<half2>(l0 | 0x64006400u)) - 1024.0f;
                    const float2 q1 = float2(as_type<half2>(l1 | 0x64006400u)) - 1024.0f;
                    const half2 v0 = half2(fma(q0, float2(s0[p]), float2(c0[p])));
                    const half2 v1 = half2(fma(q1, float2(s1[p]), float2(c1[p])));
                    xl[p] = v0.x; xh[p] = v0.y; yl[p] = v1.x; yh[p] = v1.y;
                }
            }
            threadgroup half* dst = stage + buf * (KS * TN) + (kq * 16 + fm) * TN + bl * 32 + fn4 * 4;
            *(threadgroup half4*)dst = xl; *(threadgroup half4*)(dst + 16) = yl;
            *(threadgroup half4*)(dst + 8 * TN) = xh; *(threadgroup half4*)(dst + 8 * TN + 16) = yh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PF && st + 1 < STEPS) {TQ_STAGE_LOAD(st + 1)}
        if (!np_skip && (FULL || rows > 0)) {
            auto as = a.template slice<KS, RS>(st * KS, 0);
            if (buf) op.run(as, b1, acc); else op.run(as, b0, acc);
#if defined(TQ_LAZY)
            if (LZK > 0 && (st + 1) % SEG_STEPS == 0) {
                const int seg = st / SEG_STEPS;
                for (ushort i = 0; i < acc.get_capacity(); ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    const auto idx = acc.get_multidimensional_index(i);
                    const int r = min(row0 + int(idx[1]), int(R[0]) - 1);
                    tot[i] = fma(acc[i], LI[size_t(r) * uint(LZK) + uint(seg)], tot[i]);
                    acc[i] = 0.0f;
                }
            }
#endif
        }
    }
    if (HC > 0) {
        if (!np_skip && (FULL || rows > 0)) {
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                const auto idx = acc.get_multidimensional_index(i);
                if (!FULL && int(idx[1]) >= rows) continue;
                const size_t ax = (size_t(row0 + int(idx[1])) * uint(HC) + uint(s)) * uint(H_OUT) + col0 + uint(idx[0]);
#if defined(TQ_LAZY)
                const float xv = LZA ? float(Aux[ax]) * LI[size_t(row0 + int(idx[1])) * uint(HC) + uint(s)] * LG[uint(s) * uint(H_OUT) + col0 + uint(idx[0])]
                                     : float(Aux[ax]);
#else
                const float xv = float(Aux[ax]);
#endif
                mix[i] += xv / (1.0f + metal::exp(-acc[i]));
            }
        }
        if (s + 1 < HC) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    }
#undef TQ_STAGE_LOAD
    if ((!FULL && rows <= 0) || np_skip) return;
    if (HC > 0) {
        const float inv_hc = 1.0f / float(HC);
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            if (!FULL && int(idx[1]) >= rows) continue;
            const size_t o = size_t(row0 + int(idx[1])) * uint(H_OUT) + col0 + uint(idx[0]);
            const float outv = mix[i] * inv_hc;
            if (OMODE == 1) ((device half*)Y)[o] = half(outv);
            else if (OMODE == 2) ((device bfloat16_t*)Y)[o] = bfloat16_t(outv);
            else ((device float*)Y)[o] = outv;
        }
        return;
    }
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        if (!FULL && int(idx[1]) >= rows) continue;
        const size_t o = (size_t)(row0 + int(idx[1])) * N + col0 + uint(idx[0]);
#if defined(TQ_LAZY)
        float v = LZK > 0 ? tot[i] : acc[i];
#else
        float v = acc[i];
#endif
        if (EP == 3) {  // HC down | inject: silu(x / HCD) of the FP16-rounded product for the first HCL columns
            const half h = half(v);
            const float xs = float(h) / float(HCD);
            ((device half*)Y)[o] = (int(col0 + uint(idx[0])) < HCL) ? half(xs / (1.0f + metal::exp(-xs))) : h;
            continue;
        }
        if (EP != 0) {
            const float av = float(Aux[o]);
            if (EP == 1) v *= av / (1.0f + metal::exp(-av));
            else if (EP == 2) v += av;
        }
        ((device half*)Y)[o] = half(v);
    }
)METAL";
mx::array pack_nax_4bit_words(const mx::array& codes, int rows, int columns) {
    const int steps = columns / 16;
    std::vector<uint32_t> perm(32);
    for (int lane = 0; lane < 32; ++lane) perm[lane] = uint32_t((lane_fn(lane) / 4) * 8 + lane_fm(lane));
    const auto lanes = mx::array(perm.data(), {32}, mx::uint32);
    const auto shifts8 = mx::array({0u, 4u, 8u, 12u, 16u, 20u, 24u, 28u}, {8}, mx::uint32);
    const auto shifts = mx::reshape(mx::array({0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u}, {8}, mx::uint32), {4, 1, 2, 1});
    std::vector<mx::array> parts;
    for (int r0 = 0; r0 < rows; r0 += 16384) {
        const int n = std::min(16384, rows - r0), g = n / 32;
        auto q = mx::slice(codes, {r0, 0}, {r0 + n, columns / 8});
        auto c = mx::reshape(mx::bitwise_and(mx::right_shift(mx::expand_dims(q, -1), shifts8), mx::array(15u)), {n, columns});
        auto t = mx::reshape(c, {g, 2, 4, 4, steps, 2, 8});
        t = mx::sum(mx::left_shift(t, shifts), {3, 5});
        t = mx::reshape(mx::transpose(t, {0, 3, 2, 4, 1}), {g, steps, 32, 2});
        parts.push_back(mx::take(t, lanes, 2));
        mx::eval(parts.back());
    }
    return tqllm::mlx_backend::contig_rc(mx::concatenate(parts, 0));
}
}

uint64_t nax_affine_bytes(uint64_t rows, uint64_t columns, int bits, int group) {
    check_shape(rows, columns, bits, group);
    return rows * columns * bits / 8 + rows * (columns / group) * 4;
}

std::vector<uint8_t> nax_affine_pack(std::span<const uint8_t> codes, std::span<const uint16_t> scales,
                                     std::span<const uint16_t> biases, int rows, int columns, int bits, int group) {
    check_shape(rows, columns, bits, group);
    const size_t n = size_t(rows) * columns, groups = size_t(rows) * (columns / group);
    if (codes.size() != n || scales.size() != groups || biases.size() != groups)
        throw std::invalid_argument("nax affine pack: wrong input sizes");
    const int blocks = rows / 32, steps = columns / 16, gpr = columns / group;
    std::vector<uint32_t> words(size_t(blocks) * steps * 32 * 2, 0), high(bits == 6 ? size_t(blocks) * steps * 32 : 0, 0);
    std::vector<uint16_t> s(groups), b(groups);
    for (int blk = 0; blk < blocks; ++blk)
        for (int ks = 0; ks < steps; ++ks)
            for (int lane = 0; lane < 32; ++lane)
                for (int w = 0; w < 2; ++w)
                    for (int i = 0; i < 8; ++i) {
                        const int r = blk * 32 + w * 16 + lane_fn(lane) + (i & 3);
                        const int c = ks * 16 + lane_fm(lane) + (i >> 2) * 8;
                        const uint32_t q = codes[size_t(r) * columns + c];
                        if (q >> bits) throw std::invalid_argument("nax affine pack: code out of range");
                        const size_t at = (size_t(blk) * steps + ks) * 32 + lane;
                        words[at * 2 + w] |= (q & 15u) << (4 * i);
                        if (bits == 6) high[at] |= (q >> 4) << (w * 8 + 2 * (i & 3) + 16 * (i >> 2));
                    }
    for (int blk = 0; blk < blocks; ++blk)
        for (int g = 0; g < gpr; ++g)
            for (int j = 0; j < 32; ++j) {
                const size_t from = size_t(blk * 32 + j) * gpr + g, to = (size_t(blk) * gpr + g) * 32 + j;
                s[to] = scales[from];
                b[to] = biases[from];
            }
    std::vector<uint8_t> out(nax_affine_bytes(rows, columns, bits, group));
    uint8_t* at = out.data();
    auto put = [&](const void* p, size_t bytes) {std::memcpy(at, p, bytes); at += bytes;};
    put(words.data(), words.size() * 4);
    if (bits == 6) put(high.data(), high.size() * 4);
    put(s.data(), s.size() * 2);
    put(b.data(), b.size() * 2);
    return out;
}

NaxAffine nax_affine_from_quantized(const mx::array& codes, const mx::array& scales, const mx::array& biases, int group) {
    const int rows = codes.ndim() == 2 ? codes.shape(0) : 0, columns = codes.ndim() == 2 ? codes.shape(1) * 8 : 0;
    if (codes.dtype() != mx::uint32 || scales.dtype() != mx::bfloat16 || biases.dtype() != mx::bfloat16 ||
        scales.shape() != mx::Shape{rows, columns / std::max(group, 1)} || biases.shape() != scales.shape())
        throw std::invalid_argument("nax affine from quantized: needs 4-bit codes and BF16 scales / biases");
    check_shape(rows, columns, 4, group);
    const int gpr = columns / group;
    auto words = pack_nax_4bit_words(codes, rows, columns);
    auto lay = [&](const mx::array& a) {
        return tqllm::mlx_backend::contig_rc(mx::transpose(mx::reshape(mx::view(a, mx::uint16), {rows / 32, 32, gpr}), {0, 2, 1}));
    };
    NaxAffine out{words, mx::zeros({64}, mx::uint32), lay(scales), lay(biases), rows, columns, 4, group};
    mx::eval(out.words, out.high, out.scales, out.biases);
    return out;
}

NaxAffine nax_mxfp4_from_quantized(const mx::array& codes, const mx::array& scales) {
    const int rows = codes.ndim() == 2 ? codes.shape(0) : 0, columns = codes.ndim() == 2 ? codes.shape(1) * 8 : 0;
    constexpr int group = 32;
    if (codes.dtype() != mx::uint32 || scales.dtype() != mx::uint8 ||
        scales.shape() != mx::Shape{rows, columns / group})
        throw std::invalid_argument("nax mxfp4 from quantized: needs uint32 4-bit codes and uint8 E8M0 scales");
    check_shape(rows, columns, 4, group);
    const int gpr = columns / group;
    auto words = pack_nax_4bit_words(codes, rows, columns);
    auto s_bf16_bits = mx::left_shift(mx::astype(scales, mx::uint16), mx::array(uint16_t(7), mx::uint16));
    auto laid_s = tqllm::mlx_backend::contig_rc(mx::transpose(mx::reshape(s_bf16_bits, {rows / 32, 32, gpr}), {0, 2, 1}));
    NaxAffine out{words, mx::zeros({64}, mx::uint32), laid_s, mx::zeros({64}, mx::uint16), rows, columns, 4, group};
    out.mxfp4 = true;
    mx::eval(out.words, out.high, out.scales, out.biases);
    return out;
}

NaxAffine nax_affine_from_quantized_padded(const mx::array& codes, const mx::array& scales, const mx::array& biases,
                                           int group, int align) {
    const int rows = codes.ndim() == 2 ? codes.shape(0) : 0, columns = codes.ndim() == 2 ? codes.shape(1) * 8 : 0;
    if (align <= 0 || align % 32 != 0 || rows <= 0 || columns <= 0 ||
        codes.dtype() != mx::uint32 || scales.dtype() != mx::bfloat16 || biases.dtype() != mx::bfloat16 ||
        scales.shape() != mx::Shape{rows, columns / std::max(group, 1)} || biases.shape() != scales.shape())
        throw std::invalid_argument("nax affine from quantized padded: invalid shapes or align");
    const int pad = ((rows + align - 1) / align) * align - rows;
    if (pad == 0) return nax_affine_from_quantized(codes, scales, biases, group);
    auto w = mx::concatenate({codes, mx::zeros({pad, codes.shape(1)}, codes.dtype())}, 0);
    auto s = mx::concatenate({scales, mx::zeros({pad, scales.shape(1)}, scales.dtype())}, 0);
    auto b = mx::concatenate({biases, mx::zeros({pad, biases.shape(1)}, biases.dtype())}, 0);
    return nax_affine_from_quantized(w, s, b, group);
}

NaxAffine nax_mxfp4_from_quantized_padded(const mx::array& codes, const mx::array& scales, int align) {
    const int rows = codes.ndim() == 2 ? codes.shape(0) : 0, columns = codes.ndim() == 2 ? codes.shape(1) * 8 : 0;
    constexpr int group = 32;
    if (align <= 0 || align % 32 != 0 || rows <= 0 || columns <= 0 ||
        codes.dtype() != mx::uint32 || scales.dtype() != mx::uint8 ||
        scales.shape() != mx::Shape{rows, columns / group})
        throw std::invalid_argument("nax mxfp4 from quantized padded: invalid shapes or align");
    const int pad = ((rows + align - 1) / align) * align - rows;
    if (pad == 0) return nax_mxfp4_from_quantized(codes, scales);
    auto w = mx::concatenate({codes, mx::zeros({pad, codes.shape(1)}, codes.dtype())}, 0);
    auto s = mx::concatenate({scales, mx::zeros({pad, scales.shape(1)}, scales.dtype())}, 0);
    return nax_mxfp4_from_quantized(w, s);
}

NaxAffine nax_affine_load(std::span<const uint8_t> payload, int rows, int columns, int bits, int group) {
    if (payload.size() != nax_affine_bytes(rows, columns, bits, group))
        throw std::invalid_argument("nax affine payload has the wrong size");
    const int blocks = rows / 32, steps = columns / 16, gpr = columns / group;
    const uint8_t* at = payload.data();
    auto take = [&](size_t bytes) {const uint8_t* p = at; at += bytes; return p;};
    auto words = mx::array(reinterpret_cast<const uint32_t*>(take(size_t(blocks) * steps * 32 * 8)),
                           {blocks, steps, 32, 2}, mx::uint32);
    auto high = bits == 6 ? mx::array(reinterpret_cast<const uint32_t*>(take(size_t(blocks) * steps * 32 * 4)),
                                      {blocks, steps, 32}, mx::uint32)
                          : mx::zeros({64}, mx::uint32);
    const size_t sb = size_t(blocks) * gpr * 32 * 2;
    auto scales = mx::array(reinterpret_cast<const uint16_t*>(take(sb)), {blocks, gpr, 32}, mx::uint16);
    auto biases = mx::array(reinterpret_cast<const uint16_t*>(take(sb)), {blocks, gpr, 32}, mx::uint16);
    mx::eval(words, high, scales, biases);
    return {words, high, scales, biases, rows, columns, bits, group};
}

// K splits for one matrix: enough simdgroups to keep the memory system busy when each matmul waits for the previous
// one (N/32 simdgroups per split), each split a whole number of groups. Depends only on the shape, never on the row
// count, so a single row and a verify batch sum the same partial products in the same order.
int nax_affine_splits(const NaxAffine& w) {
    if (w.split > 0) return w.split;
    constexpr int cap = 8, target = 512;  // at most 8-way split-K, aiming for 512 simdgroups per matrix
    int split = 1;
    while (split < cap && (w.rows / 32) * split < target && (w.columns / w.group) % (split * 2) == 0) split *= 2;
    // TQ4 (one scale per 128 columns, no bias): a 4-way split keeps more weight bytes in flight (j1938: 64-layer FFN chain
    // at 16 rows 34.4 ms with gate|up 4 / down 4 vs 35.2 ms by shape; 2-way and 8-way are slower)
    if (w.tq4 && split < 4 && (w.columns / w.group) % 4 == 0) split = 4;
    if (w.mxfp4 && (w.rows / 32) < 2048 && split < 4 && (w.columns / w.group) % 4 == 0) split = 4;
    return split;
}

namespace {
inline mlx::core::array nax_m_count(int m) {
    if (m >= 1 && m <= 32) {
        static auto* tbl = [] {
            auto* v = new std::vector<mx::array>();
            v->reserve(33);
            uint32_t z = 0;
            v->emplace_back(&z, mx::Shape{1}, mx::uint32);
            for (int i = 1; i <= 32; ++i) {
                uint32_t u = uint32_t(i);
                v->emplace_back(&u, mx::Shape{1}, mx::uint32);
                mx::eval(v->back());
            }
            return v;
        }();
        return (*tbl)[size_t(m)];
    }
    const uint32_t m32 = uint32_t(m);
    return mx::array(&m32, {1}, mx::uint32);
}
// Verify rows (2..16) of an MXFP4 (group 32) matrix with the 1-row nax_affine_col sum order per row: per lane two
// 16-column steps of fma(l0, x0, fma(l1, x1, grp)) per group, then fma(grp, scale, tot), the same lane shuffles and
// the same split-K reduction, so every row is bitwise the 1-row result (tools/bench_nax_col.cpp checks this). A
// threadgroup holds BPT column blocks x RT row tiles x 2 column halves x SPLIT simdgroups; the simdgroups of a block
// read each weight word together (one DRAM pass for all rows) and each decodes its half word once for its RM rows.
// Tuning on M5 Pro (nax/v5-v8 logs): RM 4 with 4 columns per lane is fastest; RM 8 or 8 columns per lane lose
// occupancy, staging X in threadgroup memory was 1.5x slower than reading it through the cache.
mx::array nax_col_rows(const NaxAffine& w, const mx::array& x, int m, int split, bool round_bf16, int x_mode, int out_mode) {
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_col_rows", {"W", "S", "X", "R"}, {"Y"}, R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int KS = K / SPLIT, TR = RT * RM, SPB = SPLIT * 2 * RT;  // SPB: simdgroups per block
    const int split = int(sg % uint(SPLIT)), ch = int((sg / uint(SPLIT)) % 2u);
    const int rt = int((sg / uint(SPLIT * 2)) % uint(RT));
    const uint lb = sg / uint(SPB);
    const uint blk = threadgroup_position_in_grid.x * uint(BPT) + lb;
    const bool valid_blk = blk < uint(N / 32);
    const uint cblk = min(blk, uint(N / 32 - 1));
    const int total_rows = int(R[0]), tile0 = int(threadgroup_position_in_grid.y) * TR, row0 = tile0 + rt * RM;
    const int rows = clamp(total_rows - row0, 0, RM);
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    // this lane: output columns ch * 16 + fn + j (j < 4), k offsets fm and fm + 8 of every 16-column step
    const device uint* wp = (const device uint*)W + (((size_t)cblk * (K / 16) + split * (KS / 16)) * 32 + lane) * 2 + ch;
    const device ushort* sp = S + ((size_t)cblk * (K / 32) + split * (KS / 32)) * 32 + ch * 16 + fn;
    uint xo[RM];
    float tot[RM][4];
    for (short r = 0; r < RM; ++r) {
        xo[r] = uint(min(row0 + int(r), total_rows - 1)) * uint(K) + uint(split * KS + fm);
        for (short j = 0; j < 4; ++j) tot[r][j] = 0.0f;
    }
    if (valid_blk && rows > 0) {
        for (int g = 0; g < KS / 32; ++g) {
            // E2M1 nibble -> half bits (sign << 15 | exp:mant << 9) = level * 2^-14 exactly; the 2^14 moves into the
            // power-of-two scale, so every product and partial sum is the 1-row one scaled by 2^-14 (same roundings).
            const float4 sc = bf16x4(*(const device ushort4*)(sp + g * 32)) * 16384.0f;
            half2 lv[2][4];  // (x0 level, x1 level) of column j in step t
            for (short t = 0; t < 2; ++t) {
                const uint wv = wp[(g * 2 + t) * 64];
                for (short p = 0; p < 4; ++p) {
                    const uint a = wv >> (4 * p);
                    lv[t][p] = as_type<half2>(((a << 12) & 0x80008000u) | ((a << 9) & 0x0E000E00u));
                }
            }
            for (short r = 0; r < RM; ++r) {
                float grp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (short t = 0; t < 2; ++t) {
                    const uint o0 = xo[r] + uint((g * 2 + t) * 16), o1 = o0 + 8u;
                    const float x0 = XMODE == 1 ? float(((const device half*)X)[o0])
                                   : (XMODE == 2 ? as_type<float>(uint(((const device ushort*)X)[o0]) << 16) : ((const device float*)X)[o0]);
                    const float x1 = XMODE == 1 ? float(((const device half*)X)[o1])
                                   : (XMODE == 2 ? as_type<float>(uint(((const device ushort*)X)[o1]) << 16) : ((const device float*)X)[o1]);
                    for (short j = 0; j < 4; ++j)
                        grp[j] = metal::fma(float(lv[t][j].x), x0, metal::fma(float(lv[t][j].y), x1, grp[j]));
                }
                for (short j = 0; j < 4; ++j) tot[r][j] = metal::fma(grp[j], sc[j], tot[r][j]);
            }
        }
    }
    for (short r = 0; r < RM; ++r) {
        float4 a = float4(tot[r][0], tot[r][1], tot[r][2], tot[r][3]);
        a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 16u);
        for (short j = 0; j < 4; ++j) tot[r][j] = a[j];
    }
    const uint cbase = uint(ch) * 16u + uint(fn);
    if (SPLIT > 1) {
        // part[block][tile row][split][32]; split sums in split order from 0, as in the 1-row kernel
        threadgroup float part[BPT * TR * SPLIT * 32];
        if (valid_blk && fm == 0) {
            for (short r = 0; r < RM; ++r) {
                threadgroup float* mp = part + ((lb * uint(TR) + uint(rt * RM + r)) * uint(SPLIT) + uint(split)) * 32u + cbase;
                for (short j = 0; j < 4; ++j) mp[j] = tot[r][j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid_blk) return;
        for (int r = int(sg % uint(SPB)); r < TR; r += SPB) {
            if (tile0 + r >= total_rows) break;
            float v = 0.0f;
            for (int q = 0; q < SPLIT; ++q) v += part[((lb * uint(TR) + uint(r)) * uint(SPLIT) + uint(q)) * 32u + lane];
            if (BF) v = float(bfloat16_t(v));
            const size_t oi = size_t(tile0 + r) * uint(N) + blk * 32u + lane;
            if (OMODE == 1) ((device half*)Y)[oi] = half(v);
            else if (OMODE == 2) ((device bfloat16_t*)Y)[oi] = bfloat16_t(v);
            else ((device float*)Y)[oi] = v;
        }
    } else if (valid_blk && fm == 0) {
        for (short r = 0; r < RM; ++r) {  // constant trip count keeps tot in registers
            if (r >= rows) break;
            const size_t row_off = size_t(row0 + r) * uint(N) + blk * 32u + cbase;
            for (short j = 0; j < 4; ++j) {
                float v = tot[r][j];
                if (BF) v = float(bfloat16_t(v));
                if (OMODE == 1) ((device half*)Y)[row_off + j] = half(v);
                else if (OMODE == 2) ((device bfloat16_t*)Y)[row_off + j] = bfloat16_t(v);
                else ((device float*)Y)[row_off + j] = v;
            }
        }
    }
)METAL", kHeader);
    // RM rows per simdgroup, RT row tiles cover m (up to 16 simdgroups per block), BPT blocks bring a threadgroup to
    // >= 128 threads
    const int rm = std::min(4, m);
    int rt = std::min((m + rm - 1) / rm, std::max(1, 8 / split));
    int bpt = std::max(1, (4 + split * 2 * rt - 1) / (split * 2 * rt));
    while (bpt > 1 && 64 * bpt * rt * split > 1024) --bpt;
    while (rt > 1 && split > 1 && 4 * bpt * rt * rm * split * 32 > 32768) --rt;
    const int tg_y = (m + rt * rm - 1) / (rt * rm), threads = 64 * bpt * rt * split;
    const int tg_x = (w.rows / 32 + bpt - 1) / bpt;
    const mx::Dtype out_dt = out_mode == 1 ? mx::float16 : (out_mode == 2 ? mx::bfloat16 : mx::float32);
    return kernel({w.words, w.scales, x, nax_m_count(m)}, {{m, w.rows}}, {out_dt},
                  {tg_x * threads, tg_y, 1}, {threads, 1, 1},
                  {{"K", w.columns}, {"N", w.rows}, {"SPLIT", split}, {"BF", int(round_bf16)}, {"XMODE", x_mode},
                   {"OMODE", out_mode}, {"RM", rm}, {"RT", rt}, {"BPT", bpt}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}
}  // namespace

mx::array nax_affine_matmul(const NaxAffine& w, const mx::array& input, bool round_bf16, bool prompt, int out_mode) {
    if (input.ndim() != 2 || input.shape(1) != w.columns || input.shape(0) < 1)
        throw std::invalid_argument("nax affine matmul: input must be [m, columns]");
    if (out_mode < 0 || out_mode > 2)
        throw std::invalid_argument("nax affine matmul: out_mode must be 0 (f32), 1 (f16), or 2 (bf16)");
    // the 16-row kernel does not declare the second row tile, so it holds fewer registers per simdgroup
    static auto kernel16 = mx::fast::metal_kernel("tqllm_nax_affine16", {"W", "H", "S", "Bz", "X", "R"}, {"Y"},
                                                  std::string("#define NAX_WIDE 0\n") + kSource, kHeader);
    static auto kernel32 = mx::fast::metal_kernel("tqllm_nax_affine32", {"W", "H", "S", "Bz", "X", "R"}, {"Y"},
                                                  std::string("#define NAX_WIDE 1\n") + kSource, kHeader);
    const int m = input.shape(0), mr = m <= 16 ? 16 : 32;
    const int split = nax_affine_splits(w);
    // 17-32 rows of 4-bit affine / TQ4 (prompts): one 32-row matrix op per fragment (kRows32)
    if (prompt && mr == 32 && w.bits == 4 && !w.q6) {
        static auto kernel = mx::fast::metal_kernel("tqllm_nax_rows32", {"W", "S", "Bz", "X", "R"}, {"Y"}, kRows32, kHeader);
        auto x = tqllm::mlx_backend::contig_rc(mx::astype(input, mx::float16));
        const uint32_t m32 = uint32_t(m);
        auto count = mx::array(&m32, {1}, mx::uint32);
        const int bpt = split >= 4 ? 1 : 4 / split, threads = 32 * bpt * split;
        const int tg_x = (w.rows / 32 + bpt - 1) / bpt;
        auto y = kernel({w.words, w.scales, w.biases, x, count}, {{m, w.rows}}, {mx::float32},
                        {tg_x * threads, 1, 1}, {threads, 1, 1},
                        {{"K", w.columns}, {"N", w.rows}, {"GS", w.group}, {"SPLIT", split}, {"BF", round_bf16}, {"TQ4", w.tq4}, {"MXFP4", w.mxfp4}},
                        std::nullopt, false, mx::Device(mx::Device::gpu))[0];
        if (out_mode == 1) return mx::astype(y, mx::float16);
        if (out_mode == 2) return mx::astype(y, mx::bfloat16);
        return y;
    }
    auto& kernel = mr == 16 ? kernel16 : kernel32;
    const int x_mode = input.dtype() == mx::float16 ? 1 : (input.dtype() == mx::bfloat16 ? 2 : 0);
    auto x = (x_mode != 0 || input.dtype() == mx::float32)
                 ? tqllm::mlx_backend::contig_rc(input)
                 : tqllm::mlx_backend::contig_rc(mx::astype(input, mx::float32));
    const mx::Dtype out_dt = out_mode == 1 ? mx::float16 : (out_mode == 2 ? mx::bfloat16 : mx::float32);
    auto count = nax_m_count(m);
    const int bpt = split >= 4 ? 1 : 4 / split, threads = 32 * bpt * split;
    const int tg_x = (w.rows / 32 + bpt - 1) / bpt;
    return kernel({w.words, w.high, w.scales, w.biases, x, count}, {{m, w.rows}}, {out_dt},
                    {tg_x * threads, (m + mr - 1) / mr, 1}, {threads, 1, 1},
                    {{"K", w.columns}, {"N", w.rows}, {"MR", mr}, {"BITS", w.bits}, {"GS", w.group}, {"SPLIT", split},
                     {"BF", round_bf16}, {"TQ4", w.tq4}, {"MXFP4", w.mxfp4}, {"Q6", w.q6},
                     {"XMODE", x_mode}, {"OMODE", out_mode}},
                    std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

mx::array nax_affine_col(const NaxAffine& w, const mx::array& input, bool round_bf16, int out_mode) {
    if (input.ndim() != 2 || input.shape(1) != w.columns || input.shape(0) < 1)
        throw std::invalid_argument("nax affine col: input must be [m, columns]");
    if (out_mode < 0 || out_mode > 2)
        throw std::invalid_argument("nax affine col: out_mode must be 0 (f32), 1 (f16), or 2 (bf16)");
    const int m = input.shape(0);
    if (w.bits != 4 || w.q6 || m > 16) {
        return nax_affine_matmul(w, input, round_bf16, false, out_mode);
    }
    const int x_mode = input.dtype() == mx::float16 ? 1 : (input.dtype() == mx::bfloat16 ? 2 : 0);
    auto x = (x_mode != 0 || input.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(input) : tqllm::mlx_backend::contig_rc(mx::astype(input, mx::float32));
    int split = nax_affine_splits(w);
    const int blocks = w.rows / 32, gpr = w.columns / w.group;
    if (w.split <= 0) {
        if (blocks <= 64) {
            while (split < 16 && blocks * split < 256 && gpr % (split * 2) == 0) split *= 2;
        } else {
            while (split < 8 && blocks * split < 1024 && gpr % (split * 2) == 0) split *= 2;
        }
    }
    // 2-16 MXFP4 rows: nax_col_rows (one weight pass for all rows). Otherwise, or with TQLLM_DEBUG=nax_col_rm:R
    // (2, 4 or 8), RM rows per threadgroup and each y-tile streams the whole weight matrix again; per-row sums are the
    // same for every path and RM.
    static const int rm_cap = tqllm::debug_int("nax_col_rm");
    if (m > 1 && rm_cap <= 0 && w.mxfp4 && w.group == 32) return nax_col_rows(w, x, m, split, round_bf16, x_mode, out_mode);
    const int rm = m == 1 ? 1 : (rm_cap <= 0 ? 4 : std::min(rm_cap, m <= 2 ? 2 : (m <= 4 ? 4 : 8)));
    const int bpt = split >= 4 ? 1 : 4 / split, threads = 32 * bpt * split;
    const int tg_x = (blocks + bpt - 1) / bpt, tg_y = (m + rm - 1) / rm;
    const mx::Dtype out_dt = out_mode == 1 ? mx::float16 : (out_mode == 2 ? mx::bfloat16 : mx::float32);
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_affine_col", {"W", "S", "Bz", "X", "R"}, {"Y"}, R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = sg / uint(SPLIT);
    const int split = int(sg % uint(SPLIT));
    const uint blk = threadgroup_position_in_grid.x * uint(BPT) + local;
    const bool valid_blk = blk < uint(N / 32);
    const int total_rows = int(R[0]), row0 = int(threadgroup_position_in_grid.y) * RM;
    const int rows = clamp(total_rows - row0, 0, RM);
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const device uint2* wp = (const device uint2*)W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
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
            const float4 s0 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn)))
                                  : bf16x4(*(const device ushort4*)(sp + g * 32 + fn));
            const float4 s1 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn)))
                                  : bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn));
            const float4 b0 = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
            const float4 b1 = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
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
                    if (!TQ4 && !MXFP4) xsum[r] += x0 + x1;
                    for (short p = 0; p < 4; ++p) {
                        const uint q0 = (w.x >> (4 * p)) & 15u, q1 = (w.x >> (16 + 4 * p)) & 15u;
                        const uint q2 = (w.y >> (4 * p)) & 15u, q3 = (w.y >> (16 + 4 * p)) & 15u;
                        const float l0 = MXFP4 ? float(MXFP4_LEVEL[q0]) : (TQ4 ? float(TQ4_LEVEL[q0]) : float(q0));
                        const float l1 = MXFP4 ? float(MXFP4_LEVEL[q1]) : (TQ4 ? float(TQ4_LEVEL[q1]) : float(q1));
                        const float l2 = MXFP4 ? float(MXFP4_LEVEL[q2]) : (TQ4 ? float(TQ4_LEVEL[q2]) : float(q2));
                        const float l3 = MXFP4 ? float(MXFP4_LEVEL[q3]) : (TQ4 ? float(TQ4_LEVEL[q3]) : float(q3));
                        grp[r][p] = metal::fma(l0, x0, metal::fma(l1, x1, grp[r][p]));
                        grp[r][4 + p] = metal::fma(l2, x0, metal::fma(l3, x1, grp[r][4 + p]));
                    }
                }
            }
            for (short r = 0; r < RM; ++r) {
                for (short p = 0; p < 4; ++p) {
                    if (TQ4 || MXFP4) {
                        tot[r][p] = metal::fma(grp[r][p], s0[p], tot[r][p]);
                        tot[r][4 + p] = metal::fma(grp[r][4 + p], s1[p], tot[r][4 + p]);
                    } else {
                        tot[r][p] = metal::fma(grp[r][p], s0[p], metal::fma(xsum[r], b0[p], tot[r][p]));
                        tot[r][4 + p] = metal::fma(grp[r][4 + p], s1[p], metal::fma(xsum[r], b1[p], tot[r][4 + p]));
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
        threadgroup float part[BPT * SPLIT * RM * 32];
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
            for (int sp = 0; sp < SPLIT; ++sp)
                v += part[((local * uint(SPLIT) + uint(sp)) * uint(RM) + uint(r)) * 32u + lane];
            if (BF) v = float(bfloat16_t(v));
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
                float v0 = tot[r][j], v1 = tot[r][4 + j];
                if (BF) { v0 = float(bfloat16_t(v0)); v1 = float(bfloat16_t(v1)); }
                if (OMODE == 1) { ((device half*)Y)[row_off + uint(j)] = half(v0); ((device half*)Y)[row_off + 16u + uint(j)] = half(v1); }
                else if (OMODE == 2) { ((device bfloat16_t*)Y)[row_off + uint(j)] = bfloat16_t(v0); ((device bfloat16_t*)Y)[row_off + 16u + uint(j)] = bfloat16_t(v1); }
                else { ((device float*)Y)[row_off + uint(j)] = v0; ((device float*)Y)[row_off + 16u + uint(j)] = v1; }
            }
        }
    }
)METAL", kHeader);
    return kernel({w.words, w.scales, w.biases, std::move(x), nax_m_count(m)}, {{m, w.rows}}, {out_dt},
                  {tg_x * threads, tg_y, 1}, {threads, 1, 1},
                  {{"K", w.columns}, {"N", w.rows}, {"GS", w.group}, {"SPLIT", split},
                   {"BF", int(round_bf16)}, {"TQ4", int(w.tq4)}, {"MXFP4", int(w.mxfp4)},
                   {"XMODE", x_mode}, {"OMODE", out_mode}, {"RM", rm}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

mx::array nax_affine_swiglu(const NaxAffine& gate, const NaxAffine& up, const mlx::core::array& input) {
    if (input.ndim() != 2 || input.shape(1) != gate.columns || input.shape(0) < 1 || input.shape(0) > 16)
        throw std::invalid_argument("nax affine swiglu: input must be [m <= 16, columns]");
    if (gate.bits != 4 || up.bits != 4 || gate.q6 || up.q6 || gate.tq4 != up.tq4 || gate.mxfp4 != up.mxfp4 ||
        gate.rows != up.rows || gate.columns != up.columns || gate.group != up.group)
        throw std::invalid_argument("nax affine swiglu: gate and up must be matching 4-bit matrices");
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_swiglu16", {"WG", "SG", "BG", "WU", "SU", "BU", "X", "R"}, {"Y"},
                                                kSwiglu, kHeader);
    const int m = input.shape(0), split = nax_affine_splits(gate);
    auto x = input.dtype() == mx::float16 ? tqllm::mlx_backend::contig_rc(input) : tqllm::mlx_backend::contig_rc(mx::astype(input, mx::float16));
    auto count = nax_m_count(m);
    const int bpt = split >= 4 ? 1 : 4 / split, threads = 32 * bpt * split;
    const int tg_x = (gate.rows / 32 + bpt - 1) / bpt;
    return kernel({gate.words, gate.scales, gate.biases, up.words, up.scales, up.biases, x, count}, {{m, gate.rows}},
                  {mx::float16}, {tg_x * threads, 1, 1}, {threads, 1, 1},
                  {{"K", gate.columns}, {"N", gate.rows}, {"GS", gate.group}, {"SPLIT", split}, {"TQ4", gate.tq4}, {"MXFP4", gate.mxfp4}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

namespace {
const char* kHcDownInjectSrc = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = sg / uint(SPLIT);
    const int split = int(sg % uint(SPLIT));
    const uint blk = threadgroup_position_in_grid.x * uint(BPT) + local;
    const bool valid_blk = blk < uint(N / 32);
    // Each lane owns columns 0..3 and 16..19 relative to fn. For MR=8,
    // cc[4..7] and cc[12..15] belong to absent rows. Keep split zero in registers.
    constexpr int E = MR;
    threadgroup float part[SPLIT > 1 ? BPT * (SPLIT - 1) * 32 * E : 1];
    const int rows = min(int(R[0]), MR);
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
#if NAX_WIDE
    auto ca2 = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc2[i] = 0.0f;
#endif
    const device uint2* wp = (const device uint2*)W + ((size_t)blk * (K / 16) + split * (KS / 16)) * 32 + lane;
    const device ushort* sp = S + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const device ushort* bp = Bz + ((size_t)blk * (K / GS) + split * (KS / GS)) * 32;
    const size_t xbase = (size_t)fm * uint(K) + uint(fn) + uint(split * KS);
    if (valid_blk) for (int g = 0; g < KS / GS; ++g) {
        const float4 s0 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn)))
                              : bf16x4(*(const device ushort4*)(sp + g * 32 + fn));
        const float4 s1 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn)))
                              : bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn));
        const float4 b0 = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
        const float4 b1 = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
        for (short t = 0; t < GS / 16; ++t) {
            const int ks = g * (GS / 16) + t;
            const half4 a0 = fm < rows ? nax_x4((const device void*)X, xbase + ks * 16, XMODE) : half4(0.0h);
            const half4 a1 = (fm + 8) < rows ? nax_x4((const device void*)X, xbase + 8 * K + ks * 16, XMODE) : half4(0.0h);
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            nax_decode4(wp[ks * 32], s0, s1, b0, b1, &cb[0], MXFP4 != 0, TQ4 != 0);
            op.run(ca, cb, cc);
#if NAX_WIDE
            {
                const half4 a2 = (fm + 16) < rows ? nax_x4((const device void*)X, xbase + 16 * K + ks * 16, XMODE) : half4(0.0h);
                const half4 a3 = (fm + 24) < rows ? nax_x4((const device void*)X, xbase + 24 * K + ks * 16, XMODE) : half4(0.0h);
                for (short i = 0; i < 4; ++i) { ca2[i] = a2[i]; ca2[4 + i] = a3[i]; }
                op.run(ca2, cb, cc2);
            }
#endif
        }
    }
    if (SPLIT > 1) {
        if (valid_blk && split != 0) {
            threadgroup float* mine = part + ((local * uint(SPLIT - 1) + uint(split - 1)) * 32u + lane) * uint(E);
            for (short i = 0; i < (MR == 8 ? 8 : 16); ++i)
                mine[i] = cc[MR == 8 && i >= 4 ? i + 4 : i];
#if NAX_WIDE
            for (short i = 0; i < 16; ++i) mine[16 + i] = cc2[i];
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (split != 0 || !valid_blk) return;
        for (int p = 1; p < SPLIT; ++p) {
            const threadgroup float* other = part + ((local * uint(SPLIT - 1) + uint(p - 1)) * 32u + lane) * uint(E);
            for (short i = 0; i < (MR == 8 ? 8 : 16); ++i) {
                const short j = MR == 8 && i >= 4 ? i + 4 : i;
                cc[j] = cc[j] + other[i];
            }
#if NAX_WIDE
            for (short i = 0; i < 16; ++i) cc2[i] = cc2[i] + other[16 + i];
#endif
        }
    } else if (!valid_blk) {
        return;
    }
    const uint col0 = blk * 32u + uint(fn);
    for (short i = 0; i < 16; ++i) {
        const short r = fm + ((i & 7) >> 2) * 8;
        const uint c = col0 + (uint(i) >> 3) * 16u + (uint(i) & 3u);
        if (r < rows) {
            const float v = float(cc[i]);
            if (c < uint(HCL)) {
                const float u = v / float(HC);
                const float s = u / (1.0f + metal::exp(-u));
                if (OFP16) ((device half*)LOW)[size_t(r) * uint(HCL) + c] = half(s);
                else ((device float*)LOW)[size_t(r) * uint(HCL) + c] = s;
            } else if (HAS_INJ && c < uint(HCL + HC)) {
                ((device float*)INJ)[size_t(r) * uint(HC) + (c - uint(HCL))] = v;
            }
        }
#if NAX_WIDE
        if (r + 16 < rows) {
            const float v2 = float(cc2[i]);
            if (c < uint(HCL)) {
                const float u2 = v2 / float(HC);
                const float s2 = u2 / (1.0f + metal::exp(-u2));
                if (OFP16) ((device half*)LOW)[size_t(r + 16) * uint(HCL) + c] = half(s2);
                else ((device float*)LOW)[size_t(r + 16) * uint(HCL) + c] = s2;
            } else if (HAS_INJ && c < uint(HCL + HC)) {
                ((device float*)INJ)[size_t(r + 16) * uint(HC) + (c - uint(HCL))] = v2;
            }
        }
#endif
    }
)METAL";

const char* kHcUpMixSrc = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const uint j_blk = threadgroup_position_in_grid.x;
    const uint blk = sg * (uint(H) / 32u) + j_blk;
    threadgroup half Lsh[N * K];
    threadgroup float sum_sh[HC * N * 32];
    const uint nload = uint(N) * (uint(K) / 4u);
    for (uint idx = tid; idx < nload; idx += uint(HC) * 32u)
        ((threadgroup half4*)Lsh)[idx] = nax_x4((const device void*)L, size_t(idx) * 4u, LMODE);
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

    const device uint2* wp = (const device uint2*)W + (size_t(blk) * (uint(K) / 16u)) * 32u + lane;
    const device ushort* sp = S + (size_t(blk) * (uint(K) / uint(GS))) * 32u;
    const device ushort* bp = Bz + (size_t(blk) * (uint(K) / uint(GS))) * 32u;
    for (int g = 0; g < K / GS; ++g) {
        const float4 s0 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + fn)))
                              : bf16x4(*(const device ushort4*)(sp + g * 32 + fn));
        const float4 s1 = TQ4 ? float4(as_type<half4>(*(const device ushort4*)(sp + g * 32 + 16 + fn)))
                              : bf16x4(*(const device ushort4*)(sp + g * 32 + 16 + fn));
        const float4 b0 = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + fn));
        const float4 b1 = (TQ4 || MXFP4) ? float4(0.0f) : bf16x4(*(const device ushort4*)(bp + g * 32 + 16 + fn));
        for (short t = 0; t < GS / 16; ++t) {
            const int ks = g * (GS / 16) + t;
            const half4 a0 = fm < N ? *(const threadgroup half4*)(Lsh + fm * K + ks * 16 + fn) : half4(0.0h);
            const half4 a1 = (fm + 8) < N ? *(const threadgroup half4*)(Lsh + (fm + 8) * K + ks * 16 + fn) : half4(0.0h);
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            nax_decode4(wp[ks * 32], s0, s1, b0, b1, &cb[0], MXFP4 != 0, TQ4 != 0);
            op.run(ca, cb, cc);
        }
    }
    for (short i = 0; i < 16; ++i) {
        const short r = fm + ((i & 7) >> 2) * 8;
        if (r < N) {
            const uint col_l = uint(fn) + (uint(i) >> 3) * 16u + (uint(i) & 3u);
            const float xv = nax_xf((const device void*)X, (size_t(r) * uint(HC) + sg) * uint(H) + j_blk * 32u + col_l, XMODE);
            sum_sh[(sg * uint(N) + uint(r)) * 32u + col_l] = xv * (1.0f / (1.0f + metal::exp(-float(cc[i]))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < N; r += HC) {
        float tot = 0.0f;
        for (uint s = 0u; s < uint(HC); ++s) tot += sum_sh[(s * uint(N) + uint(r)) * 32u + lane];
        const float outv = tot / float(HC);
#if HC_DUAL
        ((device float*)Y)[size_t(r) * uint(H) + j_blk * 32u + lane] = outv;
        ((device half*)Y16)[size_t(r) * uint(H) + j_blk * 32u + lane] = half(outv);
#else
        if (OFP16) ((device half*)Y)[size_t(r) * uint(H) + j_blk * 32u + lane] = half(outv);
        else ((device float*)Y)[size_t(r) * uint(H) + j_blk * 32u + lane] = outv;
#endif
    }
)METAL";
}  // namespace

std::pair<mx::array, mx::array> nax_affine_hc_down_inject(
    const NaxAffine& di, const mx::array& flat, int hc, int hc_low, bool out_fp16, bool has_inject) {
    if (flat.ndim() != 2 || flat.shape(1) != di.columns || flat.shape(0) < 1 || flat.shape(0) > 32 ||
        hc < 1 || hc_low < 1 || di.rows < hc_low + (has_inject ? hc : 0) || di.bits != 4 || di.q6)
        throw std::invalid_argument("nax affine hc_down_inject: invalid dimensions or quant");
    static auto kernel16 = mx::fast::metal_kernel(
        "tqllm_nax_hc_di16", {"W", "S", "Bz", "X", "R"}, {"LOW", "INJ"},
        std::string("#define NAX_WIDE 0\n") + kHcDownInjectSrc, kHeader);
    static auto kernel32 = mx::fast::metal_kernel(
        "tqllm_nax_hc_di32", {"W", "S", "Bz", "X", "R"}, {"LOW", "INJ"},
        std::string("#define NAX_WIDE 1\n") + kHcDownInjectSrc, kHeader);
    const int m = flat.shape(0), mr = m <= 8 ? 8 : (m <= 16 ? 16 : 32);
    const int split = nax_affine_splits(di);
    const int x_mode = flat.dtype() == mx::float16 ? 1 : (flat.dtype() == mx::bfloat16 ? 2 : 0);
    auto x = (x_mode != 0 || flat.dtype() == mx::float32)
                 ? tqllm::mlx_backend::contig_rc(flat)
                 : tqllm::mlx_backend::contig_rc(mx::astype(flat, mx::float32));
    const int bpt = split >= 4 ? 1 : 4 / split, threads = 32 * bpt * split;
    const int tg_x = (di.rows / 32 + bpt - 1) / bpt;
    auto& kernel = mr <= 16 ? kernel16 : kernel32;
    auto res = kernel({di.words, di.scales, di.biases, std::move(x), nax_m_count(m)},
                      {{m, hc_low}, {m, has_inject ? hc : 1}},
                      {out_fp16 ? mx::float16 : mx::float32, mx::float32},
                      {tg_x * threads, 1, 1}, {threads, 1, 1},
                      {{"K", di.columns}, {"N", di.rows}, {"MR", mr}, {"GS", di.group}, {"SPLIT", split},
                       {"TQ4", di.tq4}, {"MXFP4", di.mxfp4}, {"XMODE", x_mode}, {"HC", hc}, {"HCL", hc_low},
                       {"OFP16", int(out_fp16)}, {"HAS_INJ", int(has_inject)}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {std::move(res[0]), has_inject ? std::move(res[1]) : mx::array(0.0f)};
}

mx::array nax_affine_hc_up_mix(const NaxAffine& up, const mx::array& x, const mx::array& low, bool out_fp16) {
    if (x.ndim() != 3 || low.ndim() != 2 || x.shape(0) != low.shape(0) || x.shape(0) < 1 || x.shape(0) > 16 ||
        x.shape(1) < 1 || x.shape(1) > 8 || x.shape(2) % 32 != 0 || low.shape(1) != up.columns ||
        up.rows != x.shape(1) * x.shape(2) || up.bits != 4 || up.q6 || up.columns > 512 || up.columns % 32 != 0)
        throw std::invalid_argument("nax affine hc_up_mix: unsupported shape or matrix");
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_nax_hc_up_mix16", {"W", "S", "Bz", "X", "L"}, {"Y"},
        std::string("#define HC_DUAL 0\n") + kHcUpMixSrc, kHeader);
    const int n = x.shape(0), hc = x.shape(1), H = x.shape(2), K = up.columns;
    const int x_mode = x.dtype() == mx::float16 ? 1 : (x.dtype() == mx::bfloat16 ? 2 : 0);
    const int l_mode = low.dtype() == mx::float16 ? 1 : (low.dtype() == mx::bfloat16 ? 2 : 0);
    auto xin = (x_mode != 0 || x.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(x) : tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32));
    auto lin = (l_mode != 0 || low.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(low) : tqllm::mlx_backend::contig_rc(mx::astype(low, mx::float32));
    return kernel({up.words, up.scales, up.biases, std::move(xin), std::move(lin)},
                  {{n, H}}, {out_fp16 ? mx::float16 : mx::float32}, {(H / 32) * 32 * hc, 1, 1}, {32 * hc, 1, 1},
                  {{"N", n}, {"HC", hc}, {"H", H}, {"K", K}, {"GS", up.group},
                   {"TQ4", up.tq4}, {"MXFP4", up.mxfp4}, {"XMODE", x_mode}, {"LMODE", l_mode}, {"OFP16", int(out_fp16)}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

std::pair<mx::array, mx::array> nax_affine_hc_up_mix_dual(
    const NaxAffine& up, const mx::array& x, const mx::array& low) {
    if (x.ndim() != 3 || low.ndim() != 2 || x.shape(0) != low.shape(0) || x.shape(0) < 1 || x.shape(0) > 16 ||
        x.shape(1) < 1 || x.shape(1) > 8 || x.shape(2) % 32 != 0 || low.shape(1) != up.columns ||
        up.rows != x.shape(1) * x.shape(2) || up.bits != 4 || up.q6 || up.columns > 512 || up.columns % 32 != 0)
        throw std::invalid_argument("nax affine hc_up_mix_dual: unsupported shape or matrix");
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_nax_hc_up_mix16_dual", {"W", "S", "Bz", "X", "L"}, {"Y", "Y16"},
        std::string("#define HC_DUAL 1\n") + kHcUpMixSrc, kHeader);
    const int n = x.shape(0), hc = x.shape(1), H = x.shape(2), K = up.columns;
    const int x_mode = x.dtype() == mx::float16 ? 1 : (x.dtype() == mx::bfloat16 ? 2 : 0);
    const int l_mode = low.dtype() == mx::float16 ? 1 : (low.dtype() == mx::bfloat16 ? 2 : 0);
    auto xin = (x_mode != 0 || x.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(x) : tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32));
    auto lin = (l_mode != 0 || low.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(low) : tqllm::mlx_backend::contig_rc(mx::astype(low, mx::float32));
    auto res = kernel({up.words, up.scales, up.biases, std::move(xin), std::move(lin)},
                      {{n, H}, {n, H}}, {mx::float32, mx::float16}, {(H / 32) * 32 * hc, 1, 1}, {32 * hc, 1, 1},
                      {{"N", n}, {"HC", hc}, {"H", H}, {"K", K}, {"GS", up.group},
                       {"TQ4", up.tq4}, {"MXFP4", up.mxfp4}, {"XMODE", x_mode}, {"LMODE", l_mode}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {std::move(res[0]), std::move(res[1])};
}

mx::array nax_affine_dequant(const NaxAffine& w) {
    if (w.q6) throw std::invalid_argument("nax affine dequant: Q6 mode not supported");
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_affine_dequant", {"W", "H", "S", "Bz"}, {"Y"}, kDequant, kHeader);
    const int blocks = w.rows / 32, steps = w.columns / 16, gpr = w.columns / w.group;
    return kernel({w.words, w.high, w.scales, w.biases}, {{w.rows, w.columns}}, {mx::float16}, {blocks * steps * 32, 1, 1},
                  {256, 1, 1}, {{"K", w.columns}, {"STEPS", steps}, {"BLOCKS", blocks}, {"GPR", gpr}, {"BITS", w.bits},
                  {"GS", w.group}, {"TQ4", w.tq4}, {"MXFP4", w.mxfp4}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// lazy-norm kernel objects: the same source with TQ_LAZY defined and the LI (inverse RMS) / LG (gamma) inputs
static mx::fast::CustomKernelFunction& nax_prefill_lazy_kernel() {
    static auto k = mx::fast::metal_kernel("tqllm_nax_affine_prefill_lazy", {"W", "S", "Bz", "X", "Aux", "R", "LI", "LG"}, {"Y"},
                                           kPrefill, std::string(kHeader) + "\n#define TQ_LAZY 1\n");
    return k;
}
static mx::array lazy_pad_rows(const mx::array& inv, int mp) {
    const int m = inv.shape(0);
    return tqllm::mlx_backend::contig_rc(mp == m ? inv : mx::pad(inv, {{0, mp - m}, {0, 0}}));
}

mx::array nax_affine_prefill(const NaxAffine& w, const mx::array& input, int ep, const std::optional<mx::array>& aux, int rs,
                             int tn, int sgs, int tb, int pf, int rf, bool force_nopad, const mx::array* lazy_inv,
                             const mx::array* lazy_g, std::array<int, 2> hc_split) {
    if (input.ndim() != 2 || input.shape(1) != w.columns || input.shape(0) < 1)
        throw std::invalid_argument("nax affine prefill: input must be [m, columns]");
    if (w.bits != 4 || w.q6 || w.group % 32 != 0 || w.columns % 64 != 0)
        throw std::invalid_argument("nax affine prefill: 4-bit affine, MXFP4, or TQ4, group multiple of 32 and columns multiple of 64");
    if ((rs != 16 && rs != 32 && rs != 64) || (tn != 32 && tn != 64 && tn != 128) || (sgs != 2 && sgs != 4 && sgs != 8) ||
        w.rows % tn != 0)
        throw std::invalid_argument("nax affine prefill: tile RS 16/32/64, TN 32/64/128 dividing rows, SGS 2/4/8");
    if ((tb != 0 && tb != 1) || (pf != 0 && pf != 1)) throw std::invalid_argument("nax affine prefill: tb and pf are 0 or 1");
    if (ep < 0 || ep > 3 || (ep == 1 || ep == 2) != aux.has_value() || (ep == 3 && (hc_split[0] < 1 || hc_split[1] < 1)))
        throw std::invalid_argument("nax affine prefill: epilogue 0 plain, 1 SwiGLU, 2 residual (1 and 2 take aux), 3 HC silu split");
    const int m = input.shape(0);
    // rows are independent: a partial last row tile is padded with zero rows so every tile takes the unchecked path
    // (j911: 1023 rows 8.7 ms vs 1536 rows 9.8 ms with the bounds-checked tiles)
    // nax_noPad: instead, overlap-shift the last partial simdgroup to m-RS and skip out-of-range simdgroups (no copy).
    const int tile = sgs * rs, mp_aligned = (m + tile - 1) / tile * tile;
    static const bool s_noPad = !tqllm::debug_on("nax_pad");  // default on (8K 2663 -> 2851 tok/s)
    const bool use_nopad = (force_nopad || s_noPad) && (m % tile != 0) && (m >= rs);
    const int mp = use_nopad ? m : mp_aligned;
    const bool x_bf16 = input.dtype() == mx::bfloat16;
    auto pad_in = [&](const mx::array& v, bool keep_bf16) {
        auto h = (keep_bf16 && v.dtype() == mx::bfloat16) ? v
               : (v.dtype() == mx::float16 ? v : mx::astype(v, mx::float16));
        return tqllm::mlx_backend::contig_rc(mp == m ? h : mx::pad(h, {{0, mp - m}, {0, 0}}));
    };
    auto x = pad_in(input, x_bf16);
    auto a = x;
    bool aux_bf16 = false;
    if (aux) {
        if (aux->ndim() != 2 || aux->shape(0) != m || aux->shape(1) != w.rows)
            throw std::invalid_argument("nax affine prefill: aux must be [m, rows]");
        aux_bf16 = aux->dtype() == mx::bfloat16;
        a = pad_in(*aux, aux_bf16);
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_affine_prefill", {"W", "S", "Bz", "X", "Aux", "R"}, {"Y"}, kPrefill, kHeader);
    const uint32_t m32 = uint32_t(mp);
    auto count = mx::array(&m32, {1}, mx::uint32);
    const int threads = 32 * sgs, tx = w.rows / tn, ty = mp_aligned / tile;
    const auto grid = rf ? std::tuple<int, int, int>{ty * threads, tx, 1} : std::tuple<int, int, int>{tx * threads, ty, 1};
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> targs{{"K", w.columns}, {"N", w.rows}, {"GS", w.group}, {"TQ4", w.tq4}, {"MXFP4", w.mxfp4}, {"RS", rs}, {"TN", tn}, {"SGS", sgs}, {"EP", ep}, {"TB", tb}, {"PF", pf}, {"FULL", 1}, {"RF", rf}, {"HC", 0}, {"OMODE", 1}, {"X_BF16", int(x_bf16)}, {"AUX_BF16", int(aux_bf16)}, {"NOPAD", use_nopad ? 1 : 0}, {"LDX", w.columns}, {"HCL", ep == 3 ? hc_split[0] : 0}, {"HCD", ep == 3 ? hc_split[1] : 1}};
    if (lazy_inv) {  // input = raw residual rows [m, K]; inv [m, lzk] F32; gamma [K] F32
        const int lzk = lazy_inv->shape(1);
        if (!lazy_g || tb != 1 || (ep != 0 && ep != 3) || lzk < 1 || (w.columns / 64) % lzk != 0 || lazy_inv->shape(0) != m ||
            lazy_g->size() != size_t(w.columns))
            throw std::invalid_argument("nax affine prefill lazy: tb 1, ep 0 or 3, inv [m, segments], gamma [columns]");
        targs.push_back({"LZK", lzk});
        targs.push_back({"LZA", 0});
        return mp == m ? nax_prefill_lazy_kernel()({w.words, w.scales, w.biases, x, a, count, lazy_pad_rows(*lazy_inv, mp),
                                                    tqllm::mlx_backend::contig_rc(mx::reshape(*lazy_g, {-1}))},
                                                   {{mp, w.rows}}, {mx::float16}, grid, {threads, 1, 1}, targs, std::nullopt, false,
                                                   mx::Device(mx::Device::gpu))[0]
                       : mx::slice(nax_prefill_lazy_kernel()({w.words, w.scales, w.biases, x, a, count, lazy_pad_rows(*lazy_inv, mp),
                                                              tqllm::mlx_backend::contig_rc(mx::reshape(*lazy_g, {-1}))},
                                                             {{mp, w.rows}}, {mx::float16}, grid, {threads, 1, 1}, targs,
                                                             std::nullopt, false, mx::Device(mx::Device::gpu))[0],
                                   {0, 0}, {m, w.rows});
    }
    auto y = kernel({w.words, w.scales, w.biases, x, a, count}, {{mp, w.rows}}, {mx::float16}, grid, {threads, 1, 1}, targs,
                    std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    return mp == m ? y : mx::slice(y, {0, 0}, {m, w.rows});
}

mx::array nax_affine_hc_up_mix_prefill(const NaxAffine& up, const mx::array& normed,
                                       const mx::array& low, int hc, int out_mode, bool force_nopad,
                                       const mx::array* lazy_inv, const mx::array* lazy_g) {
    if (normed.ndim() != 3 || low.ndim() != 2 || normed.shape(0) != low.shape(0) || normed.shape(0) < 1 ||
        hc < 1 || normed.shape(1) != hc || low.shape(1) < up.columns || up.rows != hc * normed.shape(2) ||
        normed.shape(2) % 64 != 0 || up.bits != 4 || up.q6 || up.group % 32 != 0 || up.columns % 64 != 0)
        throw std::invalid_argument("nax affine hc_up_mix_prefill: invalid shape or quant");
    constexpr int rs = 16, tn = 64, sgs = 4, tile = sgs * rs;
    const int m = low.shape(0), H = normed.shape(2), mp_aligned = (m + tile - 1) / tile * tile;
    static const bool s_noPad2 = !tqllm::debug_on("nax_pad");
    const bool use_nopad = (force_nopad || s_noPad2) && (m % tile != 0) && (m >= rs);
    const int mp = use_nopad ? m : mp_aligned;
    const bool x_bf16 = low.dtype() == mx::bfloat16;
    auto xh = x_bf16 ? low : (low.dtype() == mx::float16 ? low : mx::astype(low, mx::float16));
    auto x = tqllm::mlx_backend::contig_rc(mp == m ? xh : mx::pad(xh, {{0, mp - m}, {0, 0}}));
    const bool aux_bf16 = normed.dtype() == mx::bfloat16;
    auto aux = aux_bf16 ? normed : (normed.dtype() == mx::float16 ? normed : mx::astype(normed, mx::float16));
    aux = tqllm::mlx_backend::contig_rc(mp == m ? aux : mx::pad(aux, {{0, mp - m}, {0, 0}, {0, 0}}));
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_affine_prefill", {"W", "S", "Bz", "X", "Aux", "R"}, {"Y"}, kPrefill, kHeader);
    const uint32_t m32 = uint32_t(mp);
    const mx::Dtype out_dt = out_mode == 1 ? mx::float16 : (out_mode == 2 ? mx::bfloat16 : mx::float32);
    const int threads = 32 * sgs, tx = H / tn, ty = mp_aligned / tile;
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> targs{{"K", up.columns}, {"N", up.rows}, {"GS", up.group}, {"TQ4", up.tq4}, {"MXFP4", up.mxfp4},
                     {"RS", rs}, {"TN", tn}, {"SGS", sgs}, {"EP", 0}, {"TB", 1}, {"PF", 1}, {"FULL", 1}, {"RF", 1},
                     {"HC", hc}, {"OMODE", out_mode}, {"X_BF16", int(x_bf16)}, {"AUX_BF16", int(aux_bf16)}, {"NOPAD", use_nopad ? 1 : 0},
                     {"LDX", int(low.shape(1))}, {"HCL", 0}, {"HCD", 1}};
    if (lazy_inv) {  // normed = raw residual [m, hc, H]; inv [m, hc] F32; gamma [hc, H] F32
        if (!lazy_g || lazy_inv->shape(0) != m || lazy_inv->shape(1) != hc || lazy_g->size() != size_t(hc) * H)
            throw std::invalid_argument("nax affine hc_up_mix_prefill lazy: inv [m, hc], gamma [hc, H]");
        targs.push_back({"LZK", 0});
        targs.push_back({"LZA", 1});
        auto y = nax_prefill_lazy_kernel()({up.words, up.scales, up.biases, std::move(x), std::move(aux), mx::array(&m32, {1}, mx::uint32),
                                            lazy_pad_rows(*lazy_inv, mp), tqllm::mlx_backend::contig_rc(mx::reshape(*lazy_g, {-1}))},
                                           {{mp, H}}, {out_dt}, {ty * threads, tx, 1}, {threads, 1, 1}, targs,
                                           std::nullopt, false, mx::Device(mx::Device::gpu))[0];
        return mp == m ? y : mx::slice(y, {0, 0}, {m, H});
    }
    auto y = kernel({up.words, up.scales, up.biases, std::move(x), std::move(aux), mx::array(&m32, {1}, mx::uint32)},
                    {{mp, H}}, {out_dt}, {ty * threads, tx, 1}, {threads, 1, 1}, targs,
                    std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    return mp == m ? y : mx::slice(y, {0, 0}, {m, H});
}

Int8Quantized nax_affine_quantize_int8(const mx::array& input, int align_rows, float level_scale) {
    if (input.ndim() != 2 || input.shape(0) < 1 || input.shape(1) < 32 || input.shape(1) % 32 != 0 ||
        align_rows < 32 || align_rows % 32 != 0)
        throw std::invalid_argument("nax affine quantize int8: invalid input or alignment");
    const int m = input.shape(0), K = input.shape(1), mp = (m + align_rows - 1) / align_rows * align_rows;
    const int x_mode = input.dtype() == mx::float16 ? 1 : (input.dtype() == mx::bfloat16 ? 2 : 0);
    auto x = (x_mode != 0 || input.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(input) : tqllm::mlx_backend::contig_rc(mx::astype(input, mx::float32));
    const int ng = K / 32, tg_x = (ng + 3) / 4;
    const uint32_t m32 = uint32_t(m);
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_quantize_i8", {"X", "R", "LSCALE"}, {"Q", "SA"}, R"METAL(
    const uint g = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    if (g >= uint(NG)) return;
    if (int(row) >= R[0]) {
        Q[size_t(row) * uint(K) + g * 32u + lane] = int8_t(0);
        if (lane == 0u) SA[size_t(g) * uint(MP) + row] = 0.0f;
        return;
    }
    const size_t idx = size_t(row) * uint(K) + g * 32u + lane;
    const float xv = XMODE == 1 ? float(((const device half*)X)[idx])
                   : (XMODE == 2 ? as_type<float>(uint(((const device ushort*)X)[idx]) << 16)
                                 : ((const device float*)X)[idx]);
    const float mxv = simd_max(metal::abs(xv));
    const bool coded = mxv > 0x1p-100f;
    const float inv = coded ? metal::precise::divide(127.0f, mxv) : 0.0f;
    Q[idx] = int8_t(int(metal::clamp(metal::rint(xv * inv), -127.0f, 127.0f)));
    if (lane == 0u) SA[size_t(g) * uint(MP) + row] = coded ? (metal::precise::divide(mxv, 127.0f) * LSCALE[0]) : 0.0f;
)METAL");
    auto out = kernel({std::move(x), mx::array(&m32, {1}, mx::uint32), mx::array(&level_scale, {1}, mx::float32)},
                      {{mp, K}, {ng, mp}}, {mx::int8, mx::float32}, {tg_x * 128, mp, 1}, {128, 1, 1},
                      {{"K", K}, {"NG", ng}, {"MP", mp}, {"XMODE", x_mode}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {std::move(out[0]), std::move(out[1]), m, K, mp, level_scale};
}

mx::array nax_affine_prefill_int8_q(const NaxAffine& w, const Int8Quantized& qx, int ep,
                                    const std::optional<mx::array>& aux, int out_mode, int rs, int tn, int sgs, int rf) {
    if (w.bits != 4 || w.q6 || (!w.mxfp4 && !w.tq4) || w.group % 32 != 0 || w.columns % 64 != 0)
        throw std::invalid_argument("nax affine prefill int8: requires MXFP4 or TQ4, group % 32 == 0, columns % 64 == 0");
    if ((w.mxfp4 && std::abs(qx.level_scale - 0.5f) > 1e-6f) ||
        (w.tq4 && std::abs(qx.level_scale - 1.0f) > 1e-6f))
        throw std::invalid_argument("nax affine prefill int8: Int8Quantized level_scale mismatch");
    if ((rs != 16 && rs != 32 && rs != 64) || (tn != 32 && tn != 64) || (sgs != 2 && sgs != 4 && sgs != 8) ||
        w.rows % tn != 0 || qx.columns != w.columns || qx.mp % (sgs * rs) != 0)
        throw std::invalid_argument("nax affine prefill int8: unsupported tile or shape");
    if (ep < 0 || ep > 2 || (ep != 0) != aux.has_value())
        throw std::invalid_argument("nax affine prefill int8: epilogue 0 plain, 1 SwiGLU, 2 residual (1 and 2 take aux)");
    if (out_mode < 0 || out_mode > 2)
        throw std::invalid_argument("nax affine prefill int8: out_mode must be 0, 1, or 2");
    const int m = qx.rows, mp = qx.mp;
    const int bn_tg = (w.rows % 64 == 0 && tn >= 64) ? 64 : 32;
    const int hf = (bn_tg == 64) ? 2 : 1, threads = 64, tx = w.rows / bn_tg, ty = mp / 32;
    bool aux_bf16 = false;
    mx::array a = mx::zeros({64}, mx::float16);
    if (aux) {
        if (aux->ndim() != 2 || aux->shape(0) != m || aux->shape(1) != w.rows)
            throw std::invalid_argument("nax affine prefill int8: aux must be [m, rows]");
        aux_bf16 = aux->dtype() == mx::bfloat16;
        auto ah = (aux_bf16 || aux->dtype() == mx::float16) ? *aux : mx::astype(*aux, mx::float16);
        a = tqllm::mlx_backend::contig_rc(mp == m ? ah : mx::pad(ah, {{0, mp - m}, {0, 0}}));
    }
    const mx::Dtype out_dt = out_mode == 1 ? mx::float16 : (out_mode == 2 ? mx::bfloat16 : mx::float32);
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_affine_prefill_i8_reg", {"W", "S", "Q", "SA", "Aux"}, {"Y"}, R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = sg * 32u + lane;
    const uint tile_r = RF ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
    const uint tile_c = RF ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
    const int row0 = int(tile_r) * 32 + ((HF == 1) ? int(sg) * 16 : 0);
    const uint col0 = tile_c * uint(BN_TG) + ((HF == 2) ? sg * 32u : 0u), blk = col0 / 32u;
    const uint qid = lane >> 2;
    const int fm = int((qid & 4u) | ((lane >> 1) & 3u)), fn = int(((qid & 2u) | (lane & 1u)) * 4u);

    threadgroup int8_t lvl[16];
    if (tid < 16u) lvl[tid] = TQ4 ? TQ4_I8[tid] : MXFP4_I8[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;
    auto ca = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, int32_t>();
    float cf0[16], cf1[16];
    for (short i = 0; i < 16; ++i) { cf0[i] = 0.0f; cf1[i] = 0.0f; }

    const int G32 = K / 32;
    const device uint2* wp = (const device uint2*)W + (size_t(blk) * uint(K / 16)) * 32u + lane;
    const device ushort* sp_p = S + (size_t(blk) * uint(K / GS)) * 32u;
    const device int8_t* qp0 = (const device int8_t*)Q + size_t(row0 + fm) * uint(K) + uint(fn);
    const device int8_t* qp1 = qp0 + 8u * uint(K);
    const device int8_t* qp2 = qp0 + 16u * uint(K);
    const device int8_t* qp3 = qp0 + 24u * uint(K);

    for (int g = 0; g < G32; ++g) {
        const float sa0_0 = SA[size_t(g) * uint(MP) + uint(row0 + fm)];
        const float sa0_1 = SA[size_t(g) * uint(MP) + uint(row0 + fm + 8)];
        const float sa1_0 = (HF == 2) ? SA[size_t(g) * uint(MP) + uint(row0 + fm + 16)] : 0.0f;
        const float sa1_1 = (HF == 2) ? SA[size_t(g) * uint(MP) + uint(row0 + fm + 24)] : 0.0f;
        for (short t = 0; t < 2; ++t) {
            const uint ks = uint(g) * 2u + uint(t);
            const uint2 w = wp[size_t(ks) * 32u];
            for (short i = 0; i < 8; ++i) {
                cb[i] = lvl[(w.x >> (4 * i)) & 15u];
                cb[8 + i] = lvl[(w.y >> (4 * i)) & 15u];
            }
            const vec<int8_t, 4> a0 = as_type<vec<int8_t, 4>>(*(const device uint*)(qp0 + ks * 16u));
            const vec<int8_t, 4> a1 = as_type<vec<int8_t, 4>>(*(const device uint*)(qp1 + ks * 16u));
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            if (t == 0) op_set.run(ca, cb, acc0); else op.run(ca, cb, acc0);
            if (HF == 2) {
                const vec<int8_t, 4> b0 = as_type<vec<int8_t, 4>>(*(const device uint*)(qp2 + ks * 16u));
                const vec<int8_t, 4> b1 = as_type<vec<int8_t, 4>>(*(const device uint*)(qp3 + ks * 16u));
                for (short i = 0; i < 4; ++i) { ca[i] = b0[i]; ca[4 + i] = b1[i]; }
                if (t == 0) op_set.run(ca, cb, acc1); else op.run(ca, cb, acc1);
            }
        }
        const uint gw = uint(g) / uint(GS / 32);
        const ushort4 r0 = *(const device ushort4*)(sp_p + gw * 32u + uint(fn));
        const ushort4 r1 = *(const device ushort4*)(sp_p + gw * 32u + 16u + uint(fn));
        const float4 sw0 = TQ4 ? float4(as_type<half4>(r0)) : bf16x4(r0);
        const float4 sw1 = TQ4 ? float4(as_type<half4>(r1)) : bf16x4(r1);
        for (short e = 0; e < 16; ++e) {
            const float d = (e >> 3) ? sw1[e & 3] : sw0[e & 3];
            const float s_a0 = ((e & 7) >> 2) ? sa0_1 : sa0_0;
            cf0[e] = metal::fma(s_a0 * d, float(acc0[e]), cf0[e]);
            if (HF == 2) {
                const float s_a1 = ((e & 7) >> 2) ? sa1_1 : sa1_0;
                cf1[e] = metal::fma(s_a1 * d, float(acc1[e]), cf1[e]);
            }
        }
    }
    auto store_v = [&](int r, int c, float v) {
        const size_t o = size_t(r) * uint(N) + uint(c);
        if (EP != 0) {
            const float av = float(Aux[o]);
            if (EP == 1) v *= av / (1.0f + metal::exp(-av));
            else if (EP == 2) v += av;
        }
        if (OMODE == 1) ((device half*)Y)[o] = half(v);
        else if (OMODE == 2) ((device bfloat16_t*)Y)[o] = bfloat16_t(v);
        else ((device float*)Y)[o] = v;
    };
    for (short e = 0; e < 16; ++e) {
        const int r = row0 + fm + ((e & 7) >> 2) * 8, c = int(col0) + fn + (e >> 3) * 16 + (e & 3);
        store_v(r, c, cf0[e]);
        if (HF == 2) store_v(r + 16, c, cf1[e]);
    }
)METAL", kHeader);
    auto y = kernel({w.words, w.scales, qx.codes, qx.scales, std::move(a)}, {{mp, w.rows}}, {out_dt},
                    rf ? std::tuple<int, int, int>{ty * threads, tx, 1} : std::tuple<int, int, int>{tx * threads, ty, 1},
                    {threads, 1, 1},
                    {{"K", w.columns}, {"N", w.rows}, {"GS", w.group}, {"MP", mp}, {"TQ4", int(w.tq4)},
                     {"BN_TG", bn_tg}, {"HF", hf}, {"EP", ep}, {"RF", rf}, {"OMODE", out_mode},
                     {"AUX_BF16", int(aux_bf16)}},
                    std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    return mp == m ? y : mx::slice(y, {0, 0}, {m, w.rows});
}

mx::array nax_affine_prefill_int8(const NaxAffine& w, const mx::array& input, int ep,
                                  const std::optional<mx::array>& aux, int out_mode, int rs, int tn, int sgs, int rf) {
    if (!w.mxfp4 && !w.tq4)
        throw std::invalid_argument("nax affine prefill int8: requires MXFP4 or TQ4 weights");
    auto qx = nax_affine_quantize_int8(input, sgs * rs, w.mxfp4 ? 0.5f : 1.0f);
    return nax_affine_prefill_int8_q(w, qx, ep, aux, out_mode, rs, tn, sgs, rf);
}

MlxQuantized nax_affine_to_mlx(const NaxAffine& w) {
    if (w.bits != 4 || w.tq4 || w.mxfp4 || w.q6 || (w.group != 32 && w.group != 64 && w.group != 128))
        throw std::invalid_argument("nax affine to mlx: 4-bit affine, group 32 / 64 / 128 only");
    // one thread per MLX word (row r, columns 8j .. 8j + 7); column c of row r sits in NAX lane (fm = c % 8, fn4 = (r % 16) / 4)
    // of word w = (r % 32) / 16, nibble (r % 4) + 4 ((c % 16) / 8): the inverse of nax_affine_pack's order
    static auto kernel = mx::fast::metal_kernel("tqllm_nax_affine_to_mlx", {"W", "S", "Bz"}, {"Q", "S16", "B16"}, R"METAL(
    const uint t = thread_position_in_grid.x;
    const uint words = uint(K) / 8u;
    if (t >= uint(N) * words) return;
    const uint r = t / words, j = t % words;
    const uint blk = r / 32u, rr = r % 32u, wsel = rr / 16u, fn4 = (rr % 16u) / 4u, ilo = rr % 4u;
    const uint ks = j / 2u, ihi = j % 2u;
    const device uint* base = W + ((size_t)blk * uint(STEPS) + ks) * 64u + wsel;
    uint q = 0;
    for (uint fm = 0; fm < 8u; ++fm) {
        const uint lane = ((fm & 4u) << 2) | ((fn4 & 2u) << 2) | ((fm & 3u) << 1) | (fn4 & 1u);
        q |= ((base[lane * 2u] >> (4u * (ilo + 4u * ihi))) & 15u) << (4u * fm);
    }
    Q[t] = q;
    const uint per = uint(GS) / 8u;
    if (j % per == 0u) {
        const uint g = j / per;
        const size_t from = ((size_t)blk * uint(GPR) + g) * 32u + rr, to = (size_t)r * uint(GPR) + g;
        S16[to] = half(as_type<float>(uint(S[from]) << 16));
        B16[to] = half(as_type<float>(uint(Bz[from]) << 16));
    }
)METAL");
    const int gpr = w.columns / w.group, total = w.rows * (w.columns / 8);
    auto out = kernel({w.words, w.scales, w.biases}, {{w.rows, w.columns / 8}, {w.rows, gpr}, {w.rows, gpr}},
                      {mx::uint32, mx::float16, mx::float16}, {total, 1, 1}, {256, 1, 1},
                      {{"K", w.columns}, {"N", w.rows}, {"STEPS", w.columns / 16}, {"GPR", gpr}, {"GS", w.group}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {out[0], out[1], out[2], w.group};
}

mx::array nax_affine_qmm(const MlxQuantized& q, const mx::array& input) {
    auto x = input.dtype() == mx::float16 ? input : mx::astype(input, mx::float16);
    return mx::quantized_matmul(x, q.codes, q.scales, q.biases, true, q.group, 4, "affine");
}

mx::array nax_affine_gemm(const NaxAffine& w, const mx::array& input, bool round_bf16) {
    if (input.ndim() != 2 || input.shape(1) != w.columns || input.shape(0) < 1)
        throw std::invalid_argument("nax affine gemm: input must be [m, columns]");
    return nax_affine_gemm_dequantized(nax_affine_dequant(w), input, round_bf16);
}

mx::array nax_affine_gemm_dequantized(const mx::array& weights, const mx::array& input, bool round_bf16) {
    if (input.ndim() != 2 || weights.ndim() != 2 || input.shape(1) != weights.shape(1) || input.shape(0) < 1)
        throw std::invalid_argument("nax affine gemm: input must be [m, columns]");
    auto x = input.dtype() == mx::float16 ? input : mx::astype(input, mx::float16);
    auto y = mx::matmul(x, mx::transpose(weights));
    // FP16 product -> BF16 rounding -> FP32 as one fused elementwise pass
    static auto to_bf = mx::compile([](const std::vector<mx::array>& a) {
        return std::vector<mx::array>{mx::astype(mx::astype(mx::astype(a[0], mx::float32), mx::bfloat16), mx::float32)};
    }, true);
    return round_bf16 ? to_bf({y})[0] : mx::astype(y, mx::float32);
}

NaxAffine nax_affine_select_rows(std::span<const uint8_t> payload, int rows, int columns, int bits, int group,
                                 std::span<const uint32_t> keep) {
    if (payload.size() != nax_affine_bytes(rows, columns, bits, group) || keep.empty() || keep.size() % 32)
        throw std::invalid_argument("nax affine select rows: bad payload or row count");
    const int blocks = rows / 32, steps = columns / 16, gpr = columns / group, n = int(keep.size());
    const uint32_t* words = reinterpret_cast<const uint32_t*>(payload.data());
    const uint32_t* high = words + size_t(blocks) * steps * 32 * 2;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(payload.data() + size_t(rows) * columns * bits / 8);
    const uint16_t* biases = scales + size_t(blocks) * gpr * 32;
    std::vector<uint8_t> codes(size_t(n) * columns);
    std::vector<uint16_t> s(size_t(n) * gpr), b(s.size());
    for (int out = 0; out < n; ++out) {
        const uint32_t r = keep[out];
        if (r >= uint32_t(rows)) throw std::invalid_argument("nax affine select rows: row out of range");
        const int blk = int(r / 32), w = int(r % 32) / 16, nin = int(r % 16), q = nin >> 2, e = nin & 3;
        for (int c = 0; c < columns; ++c) {
            const int ks = c / 16, kk = c % 16, f = kk & 7, i = (kk >> 3) * 4 + e;
            const int lane = ((f >> 2) << 4) | ((q >> 1) << 3) | (((f >> 1) & 1) << 2) | ((f & 1) << 1) | (q & 1);
            const size_t at = (size_t(blk) * steps + ks) * 32 + lane;
            uint32_t code = (words[at * 2 + w] >> (4 * i)) & 15u;
            if (bits == 6) code |= ((high[at] >> (w * 8 + 2 * (i & 3) + 16 * (i >> 2))) & 3u) << 4;
            codes[size_t(out) * columns + c] = uint8_t(code);
        }
        for (int g = 0; g < gpr; ++g) {
            const size_t from = (size_t(blk) * gpr + g) * 32 + (r % 32);
            s[size_t(out) * gpr + g] = scales[from];
            b[size_t(out) * gpr + g] = biases[from];
        }
    }
    auto packed = nax_affine_pack(codes, s, b, n, columns, bits, group);
    return nax_affine_load(packed, n, columns, bits, group);
}

NaxAffine nax_from_tq4(const Tq4Weights& t) {
    if (!t.integer_levels || t.codes.ndim() != 2 || t.codes.dtype() != mx::uint8 || t.scales.dtype() != mx::float16)
        throw std::invalid_argument("nax tq4: needs integer-level TQ4 weights");
    const int rows = t.codes.shape(0), columns = t.codes.shape(1) * 2;
    auto codes = tqllm::mlx_backend::contig_rc(t.codes), scales = tqllm::mlx_backend::contig_rc(t.scales);
    mx::eval(codes, scales);
    if (scales.shape(1) != columns / 128) throw std::invalid_argument("nax tq4: expected one scale per 128 columns");
    const uint8_t* packed = codes.data<uint8_t>();
    std::vector<uint8_t> unpacked(size_t(rows) * columns);
    for (size_t i = 0; i < unpacked.size(); ++i) {
        const uint8_t byte = packed[i / 2];
        unpacked[i] = (i % 2 ? byte >> 4 : byte) & 15u;
    }
    const uint16_t* sbits = reinterpret_cast<const uint16_t*>(scales.data<mx::float16_t>());
    std::vector<uint16_t> s(sbits, sbits + scales.size()), b(s.size(), 0);
    auto out = nax_affine_load(nax_affine_pack(unpacked, s, b, rows, columns, 4, 128), rows, columns, 4, 128);
    out.biases = mx::zeros({64}, mx::uint16);
    mx::eval(out.biases);
    out.tq4 = true;
    return out;
}

NaxAffine nax_from_q6(const Q6Weights& q) {
    if (q.blocks.ndim() != 3 || q.blocks.shape(2) != 210 || q.blocks.dtype() != mx::uint8)
        throw std::invalid_argument("nax q6: needs Q6_K blocks");
    const int rows = q.blocks.shape(0), columns = q.blocks.shape(1) * 256, gpr = columns / 16;
    auto blocks = tqllm::mlx_backend::contig_rc(q.blocks);
    mx::eval(blocks);
    const uint8_t* b = blocks.data<uint8_t>();
    std::vector<uint8_t> codes(size_t(rows) * columns);
    std::vector<int8_t> sub(size_t(rows) * gpr);
    std::vector<uint16_t> dsc(size_t(rows) * (columns / 256));
    for (size_t r = 0; r < size_t(rows); ++r)
        for (int sb = 0; sb < columns / 256; ++sb) {
            const uint8_t* p = b + (r * (columns / 256) + sb) * 210;
            dsc[r * (columns / 256) + sb] = uint16_t(p[208] | (p[209] << 8));
            for (int w = 0; w < 256; ++w) {
                const int h = w / 128, l = w % 32, c = (w % 128) / 32;
                const uint8_t lo = p[h * 64 + (c & 1) * 32 + l], hi = p[128 + h * 32 + l];
                codes[r * columns + sb * 256 + w] = uint8_t((c < 2 ? lo & 15u : lo >> 4) | (((hi >> (2 * c)) & 3u) << 4));
            }
            for (int j = 0; j < 16; ++j) sub[r * gpr + sb * 16 + j] = int8_t(p[192 + j]);
        }
    std::vector<uint16_t> zero(size_t(rows) * gpr, 0);
    auto out = nax_affine_load(nax_affine_pack(codes, zero, zero, rows, columns, 6, 16), rows, columns, 6, 16);
    // the kernel's [blocks, groups, 32] order: int8 sub-scales (two per uint16 word) and FP16 d per 256 columns; the
    // kernel multiplies them in FP32, the exact product (6.6 instead of 8 bits per weight read)
    const int spr = columns / 256;
    std::vector<int8_t> osub(sub.size());
    std::vector<uint16_t> od(dsc.size());
    for (int blk = 0; blk < rows / 32; ++blk)
        for (int j = 0; j < 32; ++j) {
            for (int g = 0; g < gpr; ++g) osub[(size_t(blk) * gpr + g) * 32 + j] = sub[size_t(blk * 32 + j) * gpr + g];
            for (int sb = 0; sb < spr; ++sb) od[(size_t(blk) * spr + sb) * 32 + j] = dsc[size_t(blk * 32 + j) * spr + sb];
        }
    out.scales = mx::array(reinterpret_cast<const uint16_t*>(osub.data()), {rows / 32, gpr, 16}, mx::uint16);
    out.biases = mx::array(od.data(), {rows / 32, spr, 32}, mx::uint16);
    mx::eval(out.scales, out.biases);
    out.q6 = true;
    return out;
}

uint64_t affine8_embedding_bytes(uint64_t rows, uint64_t columns) {
    if (rows == 0 || columns % 64) throw std::invalid_argument("affine8 embedding needs columns % 64 == 0");
    return rows * columns + rows * (columns / 64) * 4;
}

Affine8Embedding affine8_embedding_load(std::span<const uint8_t> payload, int rows, int columns) {
    if (payload.size() != affine8_embedding_bytes(rows, columns))
        throw std::invalid_argument("affine8 embedding payload has the wrong size");
    const uint8_t* at = payload.data();
    auto codes = mx::array(at, {rows, columns}, mx::uint8);
    at += size_t(rows) * columns;
    const int g = columns / 64;
    auto scales = mx::array(reinterpret_cast<const mx::bfloat16_t*>(at), {rows, g}, mx::bfloat16);
    at += size_t(rows) * g * 2;
    auto biases = mx::array(reinterpret_cast<const mx::bfloat16_t*>(at), {rows, g}, mx::bfloat16);
    mx::eval(codes, scales, biases);
    return {codes, scales, biases, rows, columns};
}

mx::array affine8_embedding(const Affine8Embedding& e, std::span<const uint32_t> tokens) {
    const int m = int(tokens.size());
    for (auto t : tokens) if (t >= uint32_t(e.rows)) throw std::invalid_argument("token id out of range");
    return affine8_embedding(e, mx::array(tokens.data(), {m}, mx::uint32));
}

mx::array affine8_embedding(const Affine8Embedding& e, const mx::array& ids) {
    const int m = ids.shape(0);
    auto q = mx::reshape(mx::astype(mx::take(e.codes, ids, 0), mx::float32), {m, e.columns / 64, 64});
    auto s = mx::expand_dims(mx::astype(mx::take(e.scales, ids, 0), mx::float32), 2);
    auto b = mx::expand_dims(mx::astype(mx::take(e.biases, ids, 0), mx::float32), 2);
    return mx::reshape(mx::add(mx::multiply(q, s), b), {m, e.columns});
}
}
