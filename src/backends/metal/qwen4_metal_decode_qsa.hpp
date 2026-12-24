#pragma once
// Decode QSA (Qwen Sparse Attention) Metal kernels for single-encoder qwen4_metal_decode.cpp:
// exact bit-level port of attention_qsa.hpp (project, store raw keys + norm/RoPE Q, build 4-tok block keys,
// block scores, radix top-512 select, 16-chunk sparse attention partials into exact_merge layout).
// Included inside the anonymous namespace of qwen4_metal_decode.cpp (same convention as kernels/kernels2).

static constexpr const char* kQ4DecodeMetalQsaKernels = R"METAL(
// QSA 1. Indexer projection via M5 NAX matmul2d(16, 32, 64): X [16, H] F16 x W[o0..o0+N, H]^T F16 -> Y [8, M, N] F32.
// Grid: (1, (N + 127) / 128, 8), TG: (128, 1, 1). p.K = o0, p.N = count (128 dense or 640 sparse).
[[kernel]] void k_q4d_qsa_project(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Q4DArgs& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint ob = (tgid.y * 4u + uint(sg)) * 32u;
    const uint split = tgid.z;
    const int M = p.M, O0 = p.K, N = p.N, H = Q4G_H;
    if (int(ob) >= N) return;
    const int SLICE = H / 8;
    const int k0 = int(split) * SLICE;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)X, dextents<int32_t, 2>(H, 16));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tW((device half*)W + size_t(O0 + int(ob)) * uint(H), dextents<int32_t, 2>(H, 32));
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto xs0 = tX.template slice<64, 16>(k0, 0);
    auto ws0 = tW.template slice<64, 32>(k0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(xs0)>, metal::remove_addrspace_t<decltype(ws0)>, float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int k = 0; k < SLICE; k += 64) {
        auto lx = tX.template slice<64, 16>(k0 + k, 0);
        auto lw = tW.template slice<64, 32>(k0 + k, 0);
        op.run(lx, lw, acc);
    }
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = ob + uint(idx[0]);
        if (r < uint(M) && c < uint(N))
            Y[(size_t(split) * uint(M) + r) * uint(N) + c] = acc[i];
    }
}

// QSA 2. Reduce 8-split indexer projection -> store raw F16 keys at KI[PRE + t] and (when Q4G_HAS_INJ) norm+RoPE Q -> Q_OUT [4, 2, 16, 128] F16 (hi+lo split for 22-bit mantissa).
// Grid: (1, M * (sparse ? 5 : 1), 1), TG: (128, 1, 1).
[[kernel]] void k_q4d_qsa_store_keys_q(
    device const float* PROJ [[buffer(0)]],
    device const float* QN [[buffer(1)]],
    device const int32_t* DEP [[buffer(2)]],
    device half* KI [[buffer(3)]],
    device half* Q_OUT [[buffer(4)]],
    constant Q4DArgs& p [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint d = tid3.x, row_idx = tgid.y, M = uint(p.M), N = uint(p.N);
    if (row_idx < M) {
        const uint col = (Q4G_HAS_INJ ? 512u : 0u) + d;
        float v = 0.0f;
        for (uint s = 0u; s < 8u; ++s) v += PROJ[(size_t(s) * M + row_idx) * N + col];
        KI[size_t(p.PRE + int(row_idx)) * 128u + d] = half(v);
        return;
    }
    if (!Q4G_HAS_INJ) return;
    const uint qidx = row_idx - M, t = qidx >> 2, h = qidx & 3u;
    const uint col = h * 128u + d;
    float v = 0.0f;
    for (uint s = 0u; s < 8u; ++s) v += PROJ[(size_t(s) * M + t) * N + col];
    threadgroup float part[4];
    threadgroup float y[128];
    const float ss = simd_sum(v * v);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = ((part[0] + part[1]) + part[2]) + part[3];
    const float yv = v * rsqrt(total / 128.0f + p.eps) * QN[d];
    y[d] = yv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = yv;
    if (d < 64u) {
        const uint i = d & 31u;
        const float pos = float(p.PRE + (Q4G_TREE ? DEP[t] : int(t)));
        const float angle = pos * pow(p.theta, -float(2u * i) / 64.0f);
        const float c = cos(angle), s = sin(angle);
        o = d < 32u ? y[d] * c - y[d + 32u] * s : y[d] * c + y[d - 32u] * s;
    }
    const half oh = half(o);
    const half ol = half(o - float(oh));
    Q_OUT[(size_t(h) * 32u + t) * 128u + d] = oh;
    Q_OUT[(size_t(h) * 32u + 16u + t) * 128u + d] = ol;
}

// QSA 3. Pool 4 consecutive raw keys from KI -> RMSNorm + RoPE at block*4 -> BLK[made..want] F16.
// Grid: (1, want - made, 1), TG: (128, 1, 1). p.C_OFF = made.
[[kernel]] void k_q4d_qsa_build_blocks(
    device const half* KI [[buffer(0)]],
    device const float* BN [[buffer(1)]],
    device half* BLK [[buffer(2)]],
    constant Q4DArgs& p [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint d = tid3.x, b = uint(p.C_OFF) + tgid.y;
    const size_t at = size_t(b) * 512u + d;
    const float v = (((float(KI[at]) + float(KI[at + 128u])) + float(KI[at + 256u])) + float(KI[at + 384u])) * 0.25f;
    threadgroup float part[4];
    threadgroup float y[128];
    const float ss = simd_sum(v * v);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = ((part[0] + part[1]) + part[2]) + part[3];
    const float yv = v * rsqrt(total / 128.0f + p.eps) * BN[d];
    y[d] = yv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = yv;
    if (d < 64u) {
        const uint i = d & 31u;
        const float angle = float(b * 4u) * pow(p.theta, -float(2u * i) / 64.0f);
        const float c = cos(angle), s = sin(angle);
        o = d < 32u ? y[d] * c - y[d + 32u] * s : y[d] * c + y[d - 32u] * s;
    }
    BLK[size_t(b) * 128u + d] = half(o);
}

// QSA 4. Block scores via M5 NAX matmul2d(16, 32, 64): Q [4, 2, 16, 128] F16 (hi+lo) vs BLK [NB, 128] F16 -> S [16, NB] F32.
// 4 simdgroups x 32 blocks = 128 blocks/TG, 0 TG memory, reads BLK once for all m <= 16 rows and all 4 heads (22-bit Q precision).
// Grid: ((NB + 127) / 128, 1, 1), TG: (128, 1, 1). p.BOUND = NB (runtime, no PSO recompile).
[[kernel]] void k_q4d_qsa_scores(
    device const half* Q [[buffer(0)]],
    device const half* BLK [[buffer(1)]],
    device float* S [[buffer(2)]],
    constant Q4DArgs& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint b0 = (tgid.x * 4u + uint(sg)) * 32u;
    const uint NB = uint(p.BOUND), M = uint(p.M);
    if (b0 >= NB) return;
    if (b0 + 32u > NB) {
        const uint rem = NB - b0;
        for (uint c = 0u; c < rem; ++c) {
            const float4 b4 = float4(((const device half4*)(BLK + size_t(b0 + c) * 128u))[lane]);
            for (uint r = 0u; r < M; ++r) {
                float s = 0.0f;
                for (uint h = 0u; h < 4u; ++h) {
                    const float4 qh = float4(((const device half4*)(Q + (size_t(h) * 32u + r) * 128u))[lane]);
                    const float4 ql = float4(((const device half4*)(Q + (size_t(h) * 32u + 16u + r) * 128u))[lane]);
                    s += max(simd_sum(dot(qh + ql, b4)), 0.0f);
                }
                if (lane == 0u) S[size_t(r) * NB + b0 + c] = s * 0.08838834764831845f;
            }
        }
        return;
    }
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half*)BLK + size_t(b0) * 128u, dextents<int32_t, 2>(128, 32));
    constexpr auto dMac = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dMac, execution_simdgroup> op;
    auto b_lo = tB.template slice<64, 32>(0, 0);
    auto b_hi = tB.template slice<64, 32>(64, 0);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ0((device half*)Q, dextents<int32_t, 2>(128, 16));
    auto q0_lo = tQ0.template slice<64, 16>(0, 0);
    auto sum = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(q0_lo)>, metal::remove_addrspace_t<decltype(b_lo)>, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(q0_lo)>, metal::remove_addrspace_t<decltype(b_lo)>, float>();
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
    for (uint h = 0u; h < 4u; ++h) {
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQh((device half*)Q + size_t(h) * 4096u, dextents<int32_t, 2>(128, 16));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQl((device half*)Q + (size_t(h) * 2u + 1u) * 2048u, dextents<int32_t, 2>(128, 16));
        auto qh_lo = tQh.template slice<64, 16>(0, 0);
        auto qh_hi = tQh.template slice<64, 16>(64, 0);
        auto ql_lo = tQl.template slice<64, 16>(0, 0);
        auto ql_hi = tQl.template slice<64, 16>(64, 0);
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        op.run(qh_lo, b_lo, acc);
        op.run(qh_hi, b_hi, acc);
        op.run(ql_lo, b_lo, acc);
        op.run(ql_hi, b_hi, acc);
        for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] += max(acc[i], 0.0f);
    }
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (!sum.is_valid_element(i)) continue;
        const auto idx = sum.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = b0 + uint(idx[0]);
        if (r < M && c < NB) S[size_t(r) * NB + c] = sum[i] * 0.08838834764831845f;
    }
}

// QSA 5. Bit-exact 11+11+9-bit radix top-512 block select per row: SC [16, NB] -> SEL [16, 512] int32.
// Non-negative scores (sign bit 0): 2 passes of 2048 bins resolve 22 bits and exit early when exact, skipping pass 3;
// 512-block/chunk scatter uses 1 barrier per chunk on the common non-splitting path (exact ascending index order).
// Grid: (1, M, 1), TG: (256, 1, 1). p.CH = qsa_from, p.BOUND = NB (runtime).
[[kernel]] void k_q4d_qsa_select(
    device const float* SC [[buffer(0)]],
    device const int32_t* PLAN [[buffer(1)]],
    device int32_t* SEL [[buffer(2)]],
    constant Q4DArgs& p [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint PICK = 512u, PW = 82u, TG = 256u, NSG = 8u;
    const uint tid = tid3.x, t = tgid.y;
    const int T = PLAN[t * PW];
    if (int(t) >= p.M || T < p.CH) {
        for (uint i = tid; i < PICK; i += TG) SEL[t * PICK + i] = -1;
        return;
    }
    const uint nb = uint(T) / 4u;
    const device float* S = SC + size_t(t) * uint(p.BOUND);
    threadgroup atomic_uint hist[2048];
    threadgroup uint sg_sum[NSG];
    threadgroup uint sh[4];  // pre, msk, want, exact_bin
    if (tid == 0u) { sh[0] = 0u; sh[1] = 0u; sh[2] = PICK; sh[3] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint shifts[3] = {20u, 9u, 0u};
    const uint nbins[3] = {2048u, 2048u, 512u};
    for (int pi = 0; pi < 3; ++pi) {
        if (sh[3] != 0u) break;
        const uint shift = shifts[pi], bins = nbins[pi], bmask = bins - 1u, per = bins / TG;
        for (uint i = tid; i < bins; i += TG) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pre = sh[0], msk = sh[1], want = sh[2];
        for (uint b = tid; b < nb; b += TG) {
            const uint u = as_type<uint>(S[b]);
            if ((u & msk) == pre) atomic_fetch_add_explicit(&hist[(u >> shift) & bmask], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint d_hi = bins - 1u - tid * per;
        uint lsum = 0u;
        for (uint k = 0u; k < per; ++k) lsum += atomic_load_explicit(&hist[d_hi - k], memory_order_relaxed);
        const uint s_excl = simd_prefix_exclusive_sum(lsum);
        if (lane == 31u) sg_sum[sg] = s_excl + lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint w = 0u; w < uint(sg); ++w) sg_base += sg_sum[w];
        uint cum = sg_base + s_excl;
        if (cum < want && cum + lsum >= want) {
            for (uint k = 0u; k < per; ++k) {
                const uint d = d_hi - k;
                const uint c = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum < want && cum + c >= want) {
                    sh[2] = want - cum;
                    sh[0] = pre | (d << shift);
                    sh[1] = msk | (bmask << shift);
                    if (c == want - cum) sh[3] = 1u;
                    break;
                }
                cum += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = sh[0], need = sh[2];
    const bool exact_ge = (sh[3] != 0u);
    threadgroup uint wge_buf[2][NSG], wgt_buf[2][NSG], wtie_buf[2][NSG], wtk_buf[NSG];
    uint base_take = 0u, base_tie = 0u, buf = 0u;
    for (uint c0 = 0u; c0 < nb; c0 += TG * 2u, buf ^= 1u) {
        if (base_take >= PICK) break;
        threadgroup uint* wge = wge_buf[buf];
        threadgroup uint* wgt = wgt_buf[buf];
        threadgroup uint* wtie = wtie_buf[buf];
        const uint b0 = c0 + tid * 2u, b1 = b0 + 1u;
        const uint u0 = b0 < nb ? as_type<uint>(S[b0]) : 0u;
        const uint u1 = b1 < nb ? as_type<uint>(S[b1]) : 0u;
        if (exact_ge) {
            const bool k0 = b0 < nb && u0 >= thr, k1 = b1 < nb && u1 >= thr;
            const uint cnt = uint(k0) + uint(k1);
            const uint x = simd_prefix_exclusive_sum(cnt), s = simd_sum(cnt);
            if (lane == 0u) wge[sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tb = base_take, tot = 0u;
            for (uint w = 0u; w < NSG; ++w) { if (w < uint(sg)) tb += wge[w]; tot += wge[w]; }
            if (k0) SEL[t * PICK + tb + x] = int(b0);
            if (k1) SEL[t * PICK + tb + x + uint(k0)] = int(b1);
            base_take += tot;
            continue;
        }
        const bool g0 = b0 < nb && u0 > thr, g1 = b1 < nb && u1 > thr;
        const bool e0 = b0 < nb && u0 == thr, e1 = b1 < nb && u1 == thr;
        const uint ge_c = uint(g0 || e0) + uint(g1 || e1);
        const uint gt_c = uint(g0) + uint(g1);
        const uint eq_c = uint(e0) + uint(e1);
        const uint ge_x = simd_prefix_exclusive_sum(ge_c), ge_s = simd_sum(ge_c);
        const uint gt_x = simd_prefix_exclusive_sum(gt_c), gt_s = simd_sum(gt_c);
        const uint eq_x = simd_prefix_exclusive_sum(eq_c), eq_s = simd_sum(eq_c);
        if (lane == 0u) { wge[sg] = ge_s; wgt[sg] = gt_s; wtie[sg] = eq_s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eqb = base_tie, tot_eq = 0u, geb = base_take, tot_ge = 0u, gtb = base_take, tot_gt = 0u;
        for (uint w = 0u; w < NSG; ++w) {
            if (w < uint(sg)) { eqb += wtie[w]; geb += wge[w]; gtb += wgt[w]; }
            tot_eq += wtie[w]; tot_ge += wge[w]; tot_gt += wgt[w];
        }
        if (base_tie + tot_eq <= need) {
            if (g0 || e0) SEL[t * PICK + geb + ge_x] = int(b0);
            if (g1 || e1) SEL[t * PICK + geb + ge_x + uint(g0 || e0)] = int(b1);
            base_take += tot_ge;
        } else if (base_tie >= need) {
            if (g0) SEL[t * PICK + gtb + gt_x] = int(b0);
            if (g1) SEL[t * PICK + gtb + gt_x + uint(g0)] = int(b1);
            base_take += tot_gt;
        } else {
            const bool k0 = g0 || (e0 && eqb + eq_x < need);
            const bool k1 = g1 || (e1 && eqb + eq_x + uint(e0) < need);
            const uint tc = uint(k0) + uint(k1);
            const uint tx = simd_prefix_exclusive_sum(tc), ts = simd_sum(tc);
            if (lane == 0u) wtk_buf[sg] = ts;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tb = base_take, tot_tk = 0u;
            for (uint w = 0u; w < NSG; ++w) { if (w < uint(sg)) tb += wtk_buf[w]; tot_tk += wtk_buf[w]; }
            if (k0) SEL[t * PICK + tb + tx] = int(b0);
            if (k1) SEL[t * PICK + tb + tx + uint(k0)] = int(b1);
            base_take += tot_tk;
        }
        base_tie += tot_eq;
    }
}

// QSA 6. Sparse attention partials over 512 selected blocks in 16 chunks of 32 blocks (exact_merge layout).
// Grid: (16, M, KVH), TG: (32 * GQA, 1, 1). p.CH = qsa_from, p.CAP = kv_cap (runtime).
[[kernel]] void k_q4d_qsa_partials(
    device const ushort* QB [[buffer(0)]],
    device const ushort* K [[buffer(1)]],
    device const ushort* V [[buffer(2)]],
    device const int32_t* SEL [[buffer(3)]],
    device const int32_t* PLAN [[buffer(4)]],
    device float* PO [[buffer(5)]],
    device float* PM [[buffer(6)]],
    device float* PL [[buffer(7)]],
    constant Q4DArgs& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort h [[simdgroup_index_in_threadgroup]])
{
    constexpr uint NCH = 16u, BLK_SPAN = 32u, PICK = 512u, PW = 82u;
    const uint RKH = 16u * uint(Q4G_GQA);
    const uint c = tgid.x, t = tgid.y, kh = tgid.z;
    const int N = p.M, CAP = p.CAP, T = PLAN[t * PW];
    const size_t base = (size_t(kh) * NCH + c) * RKH + uint(h) * 16u + t;
    float acc[8];
    for (uint i = 0u; i < 8u; ++i) acc[i] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    if (int(t) < N && T >= p.CH) {
        const device ushort4* q4 = (const device ushort4*)(QB + (size_t(kh) * RKH + uint(h) * 16u + t) * 256u + uint(lane) * 8u);
        const ushort4 qa = q4[0], qb = q4[1];
        const float4 qf0(as_type<float>(uint(qa.x) << 16), as_type<float>(uint(qa.y) << 16),
                         as_type<float>(uint(qa.z) << 16), as_type<float>(uint(qa.w) << 16));
        const float4 qf1(as_type<float>(uint(qb.x) << 16), as_type<float>(uint(qb.y) << 16),
                         as_type<float>(uint(qb.z) << 16), as_type<float>(uint(qb.w) << 16));
        const float sc = p.attn_scale;
        for (uint blk = c * BLK_SPAN; blk < (c + 1u) * BLK_SPAN; ++blk) {
            const uint key0 = uint(SEL[t * PICK + blk]) * 4u;
            float pr[4];
            if (Q4G_BITS == 8) {
                const uint grp = uint(lane) >> 2;
                const device uchar* kb8 = ((const device uchar*)K) + (size_t(kh) * uint(CAP) + key0) * 272u;
                for (uint k = 0u; k < 4u; ++k) {
                    const device uchar* kr = kb8 + size_t(k) * 272u;
                    const char4 ka = ((const device char4*)kr)[uint(lane) * 2u];
                    const char4 kb_ = ((const device char4*)kr)[uint(lane) * 2u + 1u];
                    const float ks = float(((const device half*)(kr + 256u))[grp]);
                    pr[k] = simd_sum((dot(qf0, float4(ka)) + dot(qf1, float4(kb_))) * ks) * sc;
                }
                const float nm = max(m, max(max(pr[0], pr[1]), max(pr[2], pr[3])));
                const float a = m == -INFINITY ? 0.0f : fast::exp(m - nm);
                l *= a;
                for (uint i = 0u; i < 8u; ++i) acc[i] *= a;
                m = nm;
                const device uchar* vb8 = ((const device uchar*)V) + (size_t(kh) * uint(CAP) + key0) * 272u;
                for (uint k = 0u; k < 4u; ++k) {
                    const float pk = fast::exp(pr[k] - nm);
                    l += pk;
                    const device uchar* vr = vb8 + size_t(k) * 272u;
                    const char4 va = ((const device char4*)vr)[uint(lane) * 2u];
                    const char4 vb_ = ((const device char4*)vr)[uint(lane) * 2u + 1u];
                    const float vs = pk * float(((const device half*)(vr + 256u))[grp]);
                    acc[0] = fma(vs, float(va.x), acc[0]); acc[1] = fma(vs, float(va.y), acc[1]);
                    acc[2] = fma(vs, float(va.z), acc[2]); acc[3] = fma(vs, float(va.w), acc[3]);
                    acc[4] = fma(vs, float(vb_.x), acc[4]); acc[5] = fma(vs, float(vb_.y), acc[5]);
                    acc[6] = fma(vs, float(vb_.z), acc[6]); acc[7] = fma(vs, float(vb_.w), acc[7]);
                }
            } else {
                const size_t base_row = (size_t(kh) * uint(CAP) + key0) * 256u + uint(lane) * 8u;
                const device ushort4* kp = (const device ushort4*)(K + base_row);
                for (uint k = 0u; k < 4u; ++k) {
                    const ushort4 ka = kp[k * 64u], kb_ = kp[k * 64u + 1u];
                    const float4 kf0(as_type<float>(uint(ka.x) << 16), as_type<float>(uint(ka.y) << 16),
                                     as_type<float>(uint(ka.z) << 16), as_type<float>(uint(ka.w) << 16));
                    const float4 kf1(as_type<float>(uint(kb_.x) << 16), as_type<float>(uint(kb_.y) << 16),
                                     as_type<float>(uint(kb_.z) << 16), as_type<float>(uint(kb_.w) << 16));
                    pr[k] = simd_sum(dot(qf0, kf0) + dot(qf1, kf1)) * sc;
                }
                const float nm = max(m, max(max(pr[0], pr[1]), max(pr[2], pr[3])));
                const float a = m == -INFINITY ? 0.0f : fast::exp(m - nm);
                l *= a;
                for (uint i = 0u; i < 8u; ++i) acc[i] *= a;
                m = nm;
                const device ushort4* vp = (const device ushort4*)(V + base_row);
                for (uint k = 0u; k < 4u; ++k) {
                    const float pk = fast::exp(pr[k] - nm);
                    l += pk;
                    const ushort4 va = vp[k * 64u], vb_ = vp[k * 64u + 1u];
                    const float4 vf0(as_type<float>(uint(va.x) << 16), as_type<float>(uint(va.y) << 16),
                                     as_type<float>(uint(va.z) << 16), as_type<float>(uint(va.w) << 16));
                    const float4 vf1(as_type<float>(uint(vb_.x) << 16), as_type<float>(uint(vb_.y) << 16),
                                     as_type<float>(uint(vb_.z) << 16), as_type<float>(uint(vb_.w) << 16));
                    acc[0] = fma(pk, vf0.x, acc[0]); acc[1] = fma(pk, vf0.y, acc[1]);
                    acc[2] = fma(pk, vf0.z, acc[2]); acc[3] = fma(pk, vf0.w, acc[3]);
                    acc[4] = fma(pk, vf1.x, acc[4]); acc[5] = fma(pk, vf1.y, acc[5]);
                    acc[6] = fma(pk, vf1.z, acc[6]); acc[7] = fma(pk, vf1.w, acc[7]);
                }
            }
        }
    }
    for (uint i = 0u; i < 8u; ++i) PO[base * 256u + uint(lane) * 8u + i] = acc[i];
    if (lane == 0u) { PM[base] = m; PL[base] = l; }
}

// QSA 6b. M5 NAX GQA=8 sparse partials (INT8 272B packed): stages & dequants 8 blocks = 32 keys ONCE for all 8 heads.
[[kernel]] void k_q4d_qsa_partials_nax_i8(
    device const bfloat* QB [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device const int32_t* SEL [[buffer(3)]],
    device const int32_t* PLAN [[buffer(4)]],
    device float* PO [[buffer(5)]],
    device float* PM [[buffer(6)]],
    device float* PL [[buffer(7)]],
    constant Q4DArgs& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    constexpr uint NCH = 16u, BLK_SPAN = 32u, PICK = 512u, RKH = 128u, PW = 82u;
    const uint c = tgid.x, t = tgid.y, kh = tgid.z;
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint fm = ((uint(lane) >> 2) & 4u) | ((uint(lane) >> 1) & 3u);
    const uint fn = (((uint(lane) >> 2) & 2u) | (uint(lane) & 1u)) * 4u;
    const int N = p.M, T = PLAN[t * PW];
    const uint CAP = uint(p.CAP);
    const size_t base = (size_t(kh) * NCH + c) * RKH + size_t(fm) * 16u + t;
    const uint d_off = sg ? 128u : 0u;
    if (int(t) >= N || T < p.CH) {
        for (uint g = 0u; g < 8u; ++g)
            *(device float4*)(PO + base * 256u + d_off + g * 16u + fn) = float4(0.0f);
        if (sg == 0u && (lane & 9u) == 0u) { PM[base] = -INFINITY; PL[base] = 0.0f; }
        return;
    }
    const float sc = p.attn_scale;
    alignas(16) threadgroup half qsh[8 * 256];
    alignas(16) threadgroup half kvsh[32 * 256];
    alignas(16) threadgroup half pbuf[8 * 32];
    threadgroup float fbuf[8];
    for (uint it = 0u; it < 4u; ++it) {
        const uint idx = tid + it * 64u;
        const uint h = idx >> 5, ch = idx & 31u;
        const uint4 qb = *(const device uint4*)(QB + (size_t(kh) * RKH + h * 16u + t) * 256u + ch * 8u);
        const half4 q0 = half4(float4(as_type<bfloat4>(qb.xy)));
        const half4 q1 = half4(float4(as_type<bfloat4>(qb.zw)));
        *(threadgroup uint4*)(qsh + h * 256u + ch * 8u) = uint4(as_type<uint2>(q0), as_type<uint2>(q1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(qsh, dextents<int32_t, 2>(256, 8));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(kvsh, dextents<int32_t, 2>(256, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(pbuf, dextents<int32_t, 2>(32, 8));
    constexpr auto dS = matmul2d_descriptor(8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(8, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    auto v0 = tKV.slice(sg ? 128 : 0, 0);
    auto O = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tP)>, metal::remove_addrspace_t<decltype(v0)>, float>();
    for (int i = 0; i < 64; ++i) O[i] = 0.0f;
    float m0 = -INFINITY, l0 = 0.0f;
    for (uint b0 = c * BLK_SPAN; b0 < (c + 1u) * BLK_SPAN; b0 += 8u) {
        for (uint it = 0u; it < 16u; ++it) {
            const uint idx = tid + it * 64u;
            const uint row = idx >> 5, ch = idx & 31u;
            const uint key = uint(SEL[t * PICK + b0 + (row >> 2)]) * 4u + (row & 3u);
            const device uchar* kr = K + (size_t(kh) * CAP + key) * 272u;
            const uint2 q8 = *(const device uint2*)(kr + ch * 8u);
            const half ks = ((const device half*)(kr + 256u))[ch >> 2];
            const half4 lo = half4(as_type<char4>(q8.x)) * ks;
            const half4 hi = half4(as_type<char4>(q8.y)) * ks;
            *(threadgroup uint4*)(kvsh + row * 256u + ch * 8u) = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            auto S = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tQ)>, metal::remove_addrspace_t<decltype(tKV)>, float>();
            opS.run(tQ, tKV, S);
            float x0 = max(max(max(S[0], S[1]), max(S[2], S[3])), max(max(S[8], S[9]), max(S[10], S[11]))) * sc;
            x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
            const float n0 = max(m0, x0);
            const float f0 = m0 == -INFINITY ? 0.0f : fast::exp(m0 - n0);
            const float p0 = fast::exp(S[0] * sc - n0), p1 = fast::exp(S[1] * sc - n0),
                        p2 = fast::exp(S[2] * sc - n0), p3 = fast::exp(S[3] * sc - n0),
                        p4 = fast::exp(S[8] * sc - n0), p5 = fast::exp(S[9] * sc - n0),
                        p6 = fast::exp(S[10] * sc - n0), p7 = fast::exp(S[11] * sc - n0);
            *(threadgroup half4*)(pbuf + fm * 32u + fn) = half4(half(p0), half(p1), half(p2), half(p3));
            *(threadgroup half4*)(pbuf + fm * 32u + 16u + fn) = half4(half(p4), half(p5), half(p6), half(p7));
            float y0 = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
            y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
            l0 = l0 * f0 + y0; m0 = n0;
            if ((lane & 9u) == 0u) fbuf[fm] = f0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it = 0u; it < 16u; ++it) {
            const uint idx = tid + it * 64u;
            const uint row = idx >> 5, ch = idx & 31u;
            const uint key = uint(SEL[t * PICK + b0 + (row >> 2)]) * 4u + (row & 3u);
            const device uchar* vr = V + (size_t(kh) * CAP + key) * 272u;
            const uint2 q8 = *(const device uint2*)(vr + ch * 8u);
            const half vs = ((const device half*)(vr + 256u))[ch >> 2];
            const half4 lo = half4(as_type<char4>(q8.x)) * vs;
            const half4 hi = half4(as_type<char4>(q8.y)) * vs;
            *(threadgroup uint4*)(kvsh + row * 256u + ch * 8u) = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float f0 = fbuf[fm];
        for (int g = 0; g < 8; ++g) {
            O[8 * g + 0] *= f0; O[8 * g + 1] *= f0; O[8 * g + 2] *= f0; O[8 * g + 3] *= f0;
        }
        opO.run(tP, v0, O);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int g = 0; g < 8; ++g) {
        *(device float4*)(PO + base * 256u + d_off + uint(g) * 16u + fn) =
            float4(O[8 * g + 0], O[8 * g + 1], O[8 * g + 2], O[8 * g + 3]);
    }
    if (sg == 0u && (lane & 9u) == 0u) { PM[base] = m0; PL[base] = l0; }
}
)METAL";

inline void q4d_prep_qsa_layer(
    bool has_qsa, int pos, int need, int cap, int qsa_min, int kv_reserve,
    std::optional<mlx::core::array>& ki, std::optional<mlx::core::array>& bl,
    int& keyed, int& c_qsa_blocks, std::vector<mlx::core::array>& prep_evals,
    mlx::core::array*& out_idx, mlx::core::array*& out_blk, int& out_made, int& out_want, uint8_t& out_sparse) {
    namespace mx = mlx::core;
    if (!has_qsa || qsa_min == 0) return;
    if (kv_reserve > 0 && kv_reserve < qsa_min && kv_reserve <= 512 * 4) {
        keyed = std::min(keyed, pos);
        return;
    }
    if (!ki || ki->shape(2) < cap) {
        auto grown = mx::zeros({1, 1, cap, 128}, mx::float16);
        if (ki && pos > 0)
            grown = mx::slice_update(grown, mx::slice(*ki, {0, 0, 0, 0}, {1, 1, pos, 128}), {0, 0, 0, 0}, {1, 1, pos, 128});
        ki = grown;
        prep_evals.push_back(*ki);
    }
    if (pos <= keyed) keyed = need;
    const int deepest = need - 1 - 15;
    const int bound = deepest > 0 ? (deepest / 64) * 64 : 0;
    const bool sparse = bound >= qsa_min && keyed >= bound;
    const bool build_blocks = sparse || (cap >= qsa_min && bound >= 64 && keyed >= bound);
    out_idx = &*ki;
    out_sparse = uint8_t(sparse);
    if (build_blocks) {
        const int made = std::min(c_qsa_blocks, bound / 4);
        const int want = bound / 4;
        if (!bl || bl->shape(0) < want) {
            const int blk_cap = ((std::max(cap / 4, want) + 31) / 32) * 32;
            auto grown = mx::zeros({blk_cap, 128}, mx::float16);
            if (bl && made > 0)
                grown = mx::slice_update(grown, mx::slice(*bl, {0, 0}, {made, 128}), {0, 0}, {made, 128});
            bl = grown;
            prep_evals.push_back(*bl);
        }
        out_blk = &*bl;
        out_made = made;
        out_want = want;
        c_qsa_blocks = want;
    }
}
