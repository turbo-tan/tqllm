#pragma once
// Metal shader sources for fused Qwen4 hyper-connection down+inject and up+mix NAX kernels.
// Included only by nax_affine.cpp.

namespace tqllm::mlx_backend::nax_hc_detail {

// Single policy-parameterized HC down+inject kernel:
//   NAX_PART == 0: single-stage (grid.y = 1, GSPLIT = 1), writes silu(v / HC) -> LOW and v -> INJ.
//   NAX_PART == 1: two-stage grid split-K (grid.y = GSPLIT, SPLIT = per-TG K-splits), writes partial sums -> PART
//                  so small-N wide-K matrices (e.g. [288, 8192] = 9 blocks on 20 GPU cores) fill all cores.
inline const char* const kHcDownInjectSrc = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
#if NAX_PART
    constexpr int BPT = 1, KS = K / (GSPLIT * SPLIT);
    const uint local = 0u;
    const uint lsplit = sg;
    const uint gs = threadgroup_position_in_grid.y;
    const int split = int(gs * uint(SPLIT) + lsplit);
    const uint blk = threadgroup_position_in_grid.x;
    const bool valid_blk = true;
#else
    constexpr int BPT = SPLIT >= 4 ? 1 : 4 / SPLIT, KS = K / SPLIT;
    const uint local = sg / uint(SPLIT);
    const uint lsplit = sg % uint(SPLIT);
    const int split = int(lsplit);
    const uint blk = threadgroup_position_in_grid.x * uint(BPT) + local;
    const bool valid_blk = blk < uint(N / 32);
#endif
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
            const half4 a1 = (MR > 8 && (fm + 8) < rows) ? nax_x4((const device void*)X, xbase + 8 * K + ks * 16, XMODE) : half4(0.0h);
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
        if (valid_blk && lsplit != 0u) {
            threadgroup float* mine = part + ((local * uint(SPLIT - 1) + uint(lsplit - 1u)) * 32u + lane) * uint(E);
            for (short i = 0; i < (MR == 8 ? 8 : 16); ++i)
                mine[i] = cc[MR == 8 && i >= 4 ? i + 4 : i];
#if NAX_WIDE
            for (short i = 0; i < 16; ++i) mine[16 + i] = cc2[i];
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lsplit != 0u || !valid_blk) return;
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
#if NAX_PART
    const size_t gs_base = size_t(gs) * size_t(rows) * uint(N);
    for (short i = 0; i < 16; ++i) {
        const short r = fm + ((i & 7) >> 2) * 8;
        const uint c = col0 + (uint(i) >> 3) * 16u + (uint(i) & 3u);
        if (r < rows) ((device float*)PART)[gs_base + size_t(r) * uint(N) + c] = float(cc[i]);
#if NAX_WIDE
        if (r + 16 < rows) ((device float*)PART)[gs_base + size_t(r + 16) * uint(N) + c] = float(cc2[i]);
#endif
    }
#else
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
#endif
)METAL";

inline const char* const kHcDownInjectReduceSrc = R"METAL(
    const uint c = threadgroup_position_in_grid.x * 32u + thread_position_in_threadgroup.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint rows = R[0];
    if (r >= rows || c >= uint(N)) return;
    float v = 0.0f;
    for (uint gs = 0u; gs < uint(GSPLIT); ++gs)
        v += ((const device float*)PART)[(size_t(gs) * size_t(rows) + size_t(r)) * uint(N) + c];
    if (c < uint(HCL)) {
        const float u = v / float(HC);
        const float s = u / (1.0f + metal::exp(-u));
        if (OFP16) ((device half*)LOW)[size_t(r) * uint(HCL) + c] = half(s);
        else ((device float*)LOW)[size_t(r) * uint(HCL) + c] = s;
    } else if (HAS_INJ && c < uint(HCL + HC)) {
        ((device float*)INJ)[size_t(r) * uint(HC) + (c - uint(HCL))] = v;
    }
)METAL";

inline const char* const kHcUpMixSrc = R"METAL(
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

}  // namespace tqllm::mlx_backend::nax_hc_detail
