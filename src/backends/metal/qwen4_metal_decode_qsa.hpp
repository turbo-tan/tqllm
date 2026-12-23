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

// QSA 2. Reduce 8-split indexer projection -> store raw F16 keys at KI[PRE + t] and (when Q4G_HAS_INJ) norm+RoPE Q -> Q_OUT.
// Grid: (1, M * (sparse ? 5 : 1), 1), TG: (128, 1, 1).
[[kernel]] void k_q4d_qsa_store_keys_q(
    device const float* PROJ [[buffer(0)]],
    device const float* QN [[buffer(1)]],
    device const int32_t* DEP [[buffer(2)]],
    device half* KI [[buffer(3)]],
    device float* Q_OUT [[buffer(4)]],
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
    Q_OUT[(size_t(t) * 4u + h) * 128u + d] = o;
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

// QSA 4. Block scores: Q [16, 4, 128] F32 vs BLK [NB, 128] F16 -> S [16, NB] F32.
// Grid: ((NB + 15) / 16, M <= 8 ? 1 : 2, 1), TG: (128, 1, 1). p.BOUND = NB (runtime, no PSO recompile).
[[kernel]] void k_q4d_qsa_scores(
    device const float* Q [[buffer(0)]],
    device const half* BLK [[buffer(1)]],
    device float* S [[buffer(2)]],
    constant Q4DArgs& p [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, b0 = tgid.x * 16u, half_ = tgid.y, NB = uint(p.BOUND);
    threadgroup float q[8 * 512];
    threadgroup float kb[16 * 132];
    for (uint i = tid; i < 1024u; i += 128u) ((threadgroup float4*)q)[i] = ((const device float4*)(Q + half_ * 4096u))[i];
    for (uint i = tid; i < 512u; i += 128u) {
        const uint blk_i = i >> 5, e4 = i & 31u, b = b0 + blk_i;
        float4 kv = b < NB ? float4(((const device half4*)(BLK + size_t(b) * 128u))[e4]) : float4(0.0f);
        ((threadgroup float4*)(kb + blk_i * 132u))[e4] = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bl = tid & 15u, r = tid >> 4, b = b0 + bl, t = half_ * 8u + r;
    if (b >= NB || t >= uint(p.M)) return;
    const threadgroup float4* k4 = (const threadgroup float4*)(kb + bl * 132u);
    float s = 0.0f;
    for (uint h = 0u; h < 4u; ++h) {
        const threadgroup float4* q4 = (const threadgroup float4*)(q + r * 512u + h * 128u);
        float d = 0.0f;
        for (uint e = 0u; e < 32u; ++e) d += dot(q4[e], k4[e]);
        s += max(d, 0.0f);
    }
    S[size_t(t) * NB + b] = s * 0.08838834764831845f;
}

// QSA 5. Radix top-512 block select per row: SC [16, NB] -> SEL [16, 512] int32.
// Parallel 256-thread descending prefix sum (replaces 1,024-iteration thread-0 serial loop) and
// double-buffered 2-barrier compaction (halves barriers per 256-block chunk).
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
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_sum[NSG];
    threadgroup uint sh[3];
    if (tid == 0u) { sh[0] = 0u; sh[1] = 0u; sh[2] = PICK; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pre = sh[0], msk = sh[1], want = sh[2];
        for (uint b = tid; b < nb; b += TG) {
            const uint u = as_type<uint>(S[b]);
            if ((u & msk) == pre) atomic_fetch_add_explicit(&hist[(u >> uint(shift)) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel descending prefix sum over 256 histogram bins (tid 0 -> bin 255, ..., tid 255 -> bin 0).
        const uint d = 255u - tid;
        const uint c = atomic_load_explicit(&hist[d], memory_order_relaxed);
        const uint s_excl = simd_prefix_exclusive_sum(c);
        if (lane == 31u) sg_sum[sg] = s_excl + c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint w = 0u; w < uint(sg); ++w) sg_base += sg_sum[w];
        const uint cum = sg_base + s_excl;
        if (cum < want && cum + c >= want) {
            sh[2] = want - cum;
            sh[0] = pre | (d << uint(shift));
            sh[1] = msk | (255u << uint(shift));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = sh[0], need = sh[2];
    threadgroup uint wtake_buf[2][NSG], wtie_buf[2][NSG];
    uint base_take = 0u, base_tie = 0u, buf = 0u;
    for (uint c0 = 0u; c0 < nb; c0 += TG, buf ^= 1u) {
        if (base_take >= PICK) break;
        threadgroup uint* wtake = wtake_buf[buf];
        threadgroup uint* wtie = wtie_buf[buf];
        const uint b = c0 + tid;
        const uint u = b < nb ? as_type<uint>(S[b]) : 0u;
        const bool gt = b < nb && u > thr, eq = b < nb && u == thr;
        const uint eqx = simd_prefix_exclusive_sum(uint(eq)), eqs = simd_sum(uint(eq));
        if (lane == 0u) wtie[sg] = eqs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eqb = base_tie, tot_eq = 0u;
        for (uint w = 0u; w < NSG; ++w) {
            if (w < uint(sg)) eqb += wtie[w];
            tot_eq += wtie[w];
        }
        const bool take = gt || (eq && eqb + eqx < need);
        const uint tx = simd_prefix_exclusive_sum(uint(take)), ts = simd_sum(uint(take));
        if (lane == 0u) wtake[sg] = ts;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tb = base_take, tot_tk = 0u;
        for (uint w = 0u; w < NSG; ++w) {
            if (w < uint(sg)) tb += wtake[w];
            tot_tk += wtake[w];
        }
        if (take) SEL[t * PICK + tb + tx] = int(b);
        base_take += tot_tk;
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
            const size_t base_row = (size_t(kh) * uint(CAP) + key0) * 256u + uint(lane) * 8u;
            const device ushort4* kp = (const device ushort4*)(K + base_row);
            float pr[4];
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
    for (uint i = 0u; i < 8u; ++i) PO[base * 256u + uint(lane) * 8u + i] = acc[i];
    if (lane == 0u) { PM[base] = m; PL[base] = l; }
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
            auto grown = mx::zeros({cap / 4, 128}, mx::float16);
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
