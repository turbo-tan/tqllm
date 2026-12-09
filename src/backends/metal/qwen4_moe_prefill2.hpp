#pragma once
// Qwen4 MoE prefill candidates (bench): gate/up and down with double-buffered weights and 32 x SGW simdgroup tiles.
#include "qwen4_moe_kernels.hpp"

namespace tqllm::mlx_backend {
// [P, K] fp16 rows of x in expert order (row i = x[order[i] / topk]): lets the gate/up pass read its left operand
// straight from device memory.
inline mlx::core::array qwen4_moe_mlx_prefill_gather(const mlx::core::array& x16, const Qwen4MoePrefillPlan& pl) {
    namespace mx = mlx::core;
    const int K = x16.shape(1), P = pl.n * pl.topk;
    static auto kernel = mx::fast::metal_kernel("tqllm_q4_moe_gather_rows", {"TQ_ROWS", "X", "ORDER"}, {"XG"}, R"METAL(
    const uint P = uint(TQ_ROWS[0]), K4 = uint(K) / 4u;
    const uint i = thread_position_in_grid.x;
    if (i >= P * K4) return;
    const uint p = i / K4, c = i % K4;
    ((device half4*)XG)[i] = ((const device half4*)X)[size_t(ORDER[p] / uint(TOPK)) * K4 + c];
)METAL");
    const int total = P * (K / 4);
    return kernel({kernel_rows(P), x16, pl.grp.order}, {{P, K}}, {mx::float16}, {total, 1, 1}, {256, 1, 1},
                  {{"K", K}, {"TOPK", pl.topk}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

namespace q4_moe_detail {
// Gate/up + SwiGLU over 32-row expert tiles, TN gate and TN up columns per threadgroup (one 32x32 simdgroup matmul
// each, K steps of 64 as before), the dequantized weights double-buffered in threadgroup memory: one barrier per
// step, so one simdgroup's matmul overlaps another's dequant. @XG@ 1: the left operand is read from the gathered rows
// in device memory; 0: it is staged (double-buffered) through threadgroup memory from x by the expert order.
inline std::string gu2_source(bool gathered) {
    std::string s = R"METAL(
    const uint ti = threadgroup_position_in_grid.x;
    if (ti >= NTILES[0]) return;
    constexpr uint THREADS = 2u * uint(TN) / uint(SGW) * 32u, NB = uint(TN) / uint(SGW), RPI = THREADS / 8u, XQ = 512u / THREADS, ITS = uint(TN) * 8u / THREADS;
    constexpr bool LCONST = (2 * 2 * TN * 64 * 2 + (XGM ? 0 : 2 * 32 * 64 * 2)) >= 32768;
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
    const uint e = TILES[ti * 3u + 0u], s0 = TILES[ti * 3u + 1u], tm = TILES[ti * 3u + 2u];
    const uint blk0 = threadgroup_position_in_grid.y;
    const uint K8 = uint(K) >> 3, SSTR = uint(K) / uint(GS);
    threadgroup half Wb[2 * 2 * TN * 64];
    threadgroup half Xs[XGM ? 1 : 2 * 32 * 64];
    threadgroup half lvl[LCONST ? 1 : 16];
    if (!LCONST && MXFP4 && tid < 16u) lvl[tid] = Q4N_MXFP4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, SGW, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<1>> op;
    const uint wsg = (sg >= NB ? uint(TN) : 0u) + (sg % NB) * uint(SGW);
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> bt0(
        Wb + wsg * 64u, metal::dextents<int, 2>{64, SGW}, metal::array<int, 2>{1, 64});
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> bt1(
        Wb + 2u * uint(TN) * 64u + wsg * 64u, metal::dextents<int, 2>{64, SGW}, metal::array<int, 2>{1, 64});
    auto b0 = bt0.template slice<64, SGW>(0, 0), b1 = bt1.template slice<64, SGW>(0, 0);
@ADECL@
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint wk = tid & 7u, steps = uint(K) / 64u;
    uint wg_r[ITS], wu_r[ITS];
    float sg_r[ITS], su_r[ITS], bg_r[ITS], bu_r[ITS];
@XPRE@
#define Q4M_GU2_PREFETCH(STEP) {                                                                \
    const uint k_off = (STEP) * 8u + wk, g_off = ((STEP) * 64u + wk * 8u) / uint(GS);          \
    for (uint it = 0u; it < ITS; ++it) {                                                        \
        const uint r = it * RPI + (tid >> 3);                                                   \
        const size_t wo = (size_t(e) * uint(N) + blk0 * uint(TN) + r) * K8 + k_off;             \
        const size_t so = (size_t(e) * uint(N) + blk0 * uint(TN) + r) * SSTR + g_off;           \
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
@XLOAD@}
    Q4M_GU2_PREFETCH(0u);
    for (uint st = 0u; st < steps; ++st) {
        const uint buf = st & 1u;
        threadgroup half* W = Wb + buf * (2u * uint(TN) * 64u);
@XSTORE@
        for (uint it = 0u; it < ITS; ++it) {
            const uint r = it * RPI + (tid >> 3), wg = wg_r[it], wu = wu_r[it];
            half4 vg0, vg1, vu0, vu1;
            if (MXFP4) {
                const float sg_v = sg_r[it], su_v = su_r[it];
                for (short j = 0; j < 4; ++j) {
                    const uint q0 = (wg >> (4 * j)) & 15u, q1 = (wg >> (4 * (j + 4))) & 15u;
                    const uint q2 = (wu >> (4 * j)) & 15u, q3 = (wu >> (4 * (j + 4))) & 15u;
                    vg0[j] = half(float(LCONST ? half(Q4N_MXFP4[q0]) : half(lvl[q0])) * sg_v);
                    vg1[j] = half(float(LCONST ? half(Q4N_MXFP4[q1]) : half(lvl[q1])) * sg_v);
                    vu0[j] = half(float(LCONST ? half(Q4N_MXFP4[q2]) : half(lvl[q2])) * su_v);
                    vu1[j] = half(float(LCONST ? half(Q4N_MXFP4[q3]) : half(lvl[q3])) * su_v);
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
            *(threadgroup half4*)(W + r * 64u + wk * 8u) = vg0;
            *(threadgroup half4*)(W + r * 64u + wk * 8u + 4u) = vg1;
            *(threadgroup half4*)(W + (uint(TN) + r) * 64u + wk * 8u) = vu0;
            *(threadgroup half4*)(W + (uint(TN) + r) * 64u + wk * 8u + 4u) = vu1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (st + 1u < steps) { Q4M_GU2_PREFETCH(st + 1u); }
@ARUN@
    }
#undef Q4M_GU2_PREFETCH
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* gate_sh = (threadgroup float*)Wb;
    const uint col0 = (sg % NB) * uint(SGW);
    if (sg < NB) {
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            gate_sh[uint(idx[1]) * uint(TN) + col0 + uint(idx[0])] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= NB) {
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            if (uint(idx[1]) >= tm) continue;
            const float gv = gate_sh[uint(idx[1]) * uint(TN) + col0 + uint(idx[0])];
            const float sil = gv / (1.0f + metal::exp(-gv));
            ACT[size_t(s0 + uint(idx[1])) * uint(N) + blk0 * uint(TN) + col0 + uint(idx[0])] = half(sil * acc[i]);
        }
    }
)METAL";
    auto rep = [&](const std::string& k, const std::string& v) { s.replace(s.find(k), k.size(), v); };
    if (gathered) {
        rep("@ADECL@", R"METAL(
    auto a = metal::tensor((device half*)X + size_t(s0) * uint(K), metal::dextents<int, 2>{K, int(tm)}, metal::array<int, 2>{1, K});
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a.template slice<64, 32>(0, 0))>, metal::remove_addrspace_t<decltype(b0)>, float>();)METAL");
        rep("@XPRE@", "");
        rep("@XLOAD@", "");
        rep("@XSTORE@", "");
        rep("@ARUN@", R"METAL(
        auto as = a.template slice<64, 32>(int(st) * 64, 0);
        if (buf) op.run(as, b1, acc); else op.run(as, b0, acc);)METAL");
    } else {
        rep("@ADECL@", R"METAL(
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> xt0(
        Xs, metal::dextents<int, 2>{64, 32}, metal::array<int, 2>{1, 64});
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> xt1(
        Xs + 32u * 64u, metal::dextents<int, 2>{64, 32}, metal::array<int, 2>{1, 64});
    auto a0 = xt0.template slice<64, 32>(0, 0), a1 = xt1.template slice<64, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();)METAL");
        rep("@XPRE@", R"METAL(
    half4 xv_r[XQ];
    uint tok_r[XQ];
    for (uint q = 0u; q < XQ; ++q) {
        const uint r = (tid + q * THREADS) >> 4;
        tok_r[q] = r < tm ? ORDER[s0 + r] / uint(TOPK) : 0xffffffffu;
    })METAL");
        rep("@XLOAD@", R"METAL(    for (uint q = 0u; q < XQ; ++q) {                                                            \
        const uint c4 = (tid + q * THREADS) & 15u;                                              \
        xv_r[q] = tok_r[q] != 0xffffffffu                                                       \
            ? *(const device half4*)(X + size_t(tok_r[q]) * uint(K) + (STEP) * 64u + c4 * 4u) : half4(0.0h); \
    }                                                                                           \
)METAL");
        rep("@XSTORE@", R"METAL(
        for (uint q = 0u; q < XQ; ++q) {
            const uint idx = tid + q * THREADS, r = idx >> 4, c4 = idx & 15u;
            *(threadgroup half4*)(Xs + buf * (32u * 64u) + r * 64u + c4 * 4u) = xv_r[q];
        })METAL");
        rep("@ARUN@", R"METAL(
        if (buf) op.run(a1, b1, acc); else op.run(a0, b0, acc);)METAL");
    }
    return s;
}
}  // namespace q4_moe_detail

// gathered: x16 holds the gathered rows (qwen4_moe_mlx_prefill_gather), else the [n, K] tokens. tn: 32 or 64 columns
// of gate and of up per threadgroup (64 only with gathered rows: the double buffers must fit 32 KB).
inline mlx::core::array qwen4_moe_mlx_prefill_gu2(const mlx::core::array& x16, const Qwen4MoePrefillPlan& pl,
                                                  const Qwen4ExpertBank& gate, const Qwen4ExpertBank& up,
                                                  int tn, bool gathered, int sgw = 32) {
    namespace mx = mlx::core;
    const int K = x16.shape(1), O_mid = gate.rows, P = pl.n * pl.topk;
    if ((tn != 32 && tn != 64) || (tn == 64 && !gathered) || O_mid % tn != 0)
        throw std::invalid_argument("qwen4_moe_mlx_prefill_gu2: tn 32, or 64 with gathered rows");
    const bool mxfp4 = gate.mode == "mxfp4";
    const mx::Dtype stype = mxfp4 ? mx::uint8 : mx::uint16;
    auto gb = mxfp4 ? *gate.scales : *gate.biases;
    auto ub = mxfp4 ? *up.scales : *up.biases;
    static auto k_staged = mx::fast::metal_kernel(
        "tqllm_q4_moe_mlx_prefill_gu2s", {"X", "ORDER", "TILES", "NTILES", "WG", "SG", "BG", "WU", "SU", "BU"}, {"ACT"},
        q4_moe_detail::gu2_source(false), q4_moe_detail::nax_header());
    static auto k_gathered = mx::fast::metal_kernel(
        "tqllm_q4_moe_mlx_prefill_gu2g", {"X", "ORDER", "TILES", "NTILES", "WG", "SG", "BG", "WU", "SU", "BU"}, {"ACT"},
        q4_moe_detail::gu2_source(true), q4_moe_detail::nax_header());
    auto& kernel = gathered ? k_gathered : k_staged;
    return kernel({x16, pl.grp.order, pl.tiles, pl.ntiles, gate.weight, *gate.scales, gb, up.weight, *up.scales, ub},
                  {{P, O_mid}}, {mx::float16},
                  {pl.max_tiles * (2 * tn / sgw * 32), O_mid / tn, 1}, {2 * tn / sgw * 32, 1, 1},
                  {{"K", K}, {"N", O_mid}, {"GS", gate.group}, {"TOPK", pl.topk}, {"ST", stype},
                   {"MXFP4", int(mxfp4)}, {"TN", tn}, {"XGM", int(gathered)}, {"SGW", sgw}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Down over 32-row expert tiles: the left operand (the gate/up output, already in expert order) read from device
// memory, TN output columns per threadgroup (TN / 32 simdgroups), dequantized weights double-buffered.
inline mlx::core::array qwen4_moe_mlx_prefill_dn2(const mlx::core::array& act, const Qwen4MoePrefillPlan& pl,
                                                  const Qwen4ExpertBank& down, int tn, int sgw = 32) {
    namespace mx = mlx::core;
    const int O_mid = act.shape(1), O_out = down.rows, P = pl.n * pl.topk;
    if ((tn != 64 && tn != 128) || O_out % tn != 0)
        throw std::invalid_argument("qwen4_moe_mlx_prefill_dn2: tn 64 or 128");
    const bool mxfp4 = down.mode == "mxfp4";
    const mx::Dtype stype = mxfp4 ? mx::uint8 : mx::uint16;
    auto db = mxfp4 ? *down.scales : *down.biases;
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_mlx_prefill_dn2", {"ACT", "TILES", "NTILES", "DW", "DS", "DB"}, {"DN"}, R"METAL(
    const uint ti = threadgroup_position_in_grid.x;
    if (ti >= NTILES[0]) return;
    constexpr uint THREADS = uint(TN) / uint(SGW) * 32u, RPI = THREADS / 8u, ITS = uint(TN) * 8u / THREADS;
    constexpr bool LCONST = 2 * TN * 64 * 2 >= 32768;
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
    const uint e = TILES[ti * 3u + 0u], s0 = TILES[ti * 3u + 1u], tm = TILES[ti * 3u + 2u];
    const uint col0 = threadgroup_position_in_grid.y * uint(TN);
    const uint K8 = uint(K) >> 3, SSTR = uint(K) / uint(GS);
    threadgroup half Wd[2 * TN * 64];
    threadgroup half lvl[LCONST ? 1 : 16];
    if (!LCONST && MXFP4 && tid < 16u) lvl[tid] = Q4N_MXFP4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, SGW, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<1>> op;
    auto a = metal::tensor((device half*)ACT + size_t(s0) * uint(K), metal::dextents<int, 2>{K, int(tm)}, metal::array<int, 2>{1, K});
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> bt0(
        Wd + sg * (uint(SGW) * 64u), metal::dextents<int, 2>{64, SGW}, metal::array<int, 2>{1, 64});
    metal::tensor<threadgroup half, metal::dextents<int, 2>, metal::tensor_inline> bt1(
        Wd + uint(TN) * 64u + sg * (uint(SGW) * 64u), metal::dextents<int, 2>{64, SGW}, metal::array<int, 2>{1, 64});
    auto b0 = bt0.template slice<64, SGW>(0, 0), b1 = bt1.template slice<64, SGW>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a.template slice<64, 32>(0, 0))>, metal::remove_addrspace_t<decltype(b0)>, float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint wk = tid & 7u, steps = uint(K) / 64u;
    uint wd_r[ITS];
    float sd_r[ITS], bd_r[ITS];
#define Q4M_DN2_PREFETCH(STEP) {                                                                \
    const uint k_off = (STEP) * 8u + wk, g_off = ((STEP) * 64u + wk * 8u) / uint(GS);          \
    for (uint it = 0u; it < ITS; ++it) {                                                        \
        const uint r = it * RPI + (tid >> 3);                                                   \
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
}
    Q4M_DN2_PREFETCH(0u);
    for (uint st = 0u; st < steps; ++st) {
        const uint buf = st & 1u;
        threadgroup half* W = Wd + buf * (uint(TN) * 64u);
        for (uint it = 0u; it < ITS; ++it) {
            const uint r = it * RPI + (tid >> 3), wd = wd_r[it];
            half4 vd0, vd1;
            if (MXFP4) {
                const float sd_v = sd_r[it];
                for (short j = 0; j < 4; ++j) {
                    const uint q0 = (wd >> (4 * j)) & 15u, q1 = (wd >> (4 * (j + 4))) & 15u;
                    vd0[j] = half(float(LCONST ? half(Q4N_MXFP4[q0]) : half(lvl[q0])) * sd_v);
                    vd1[j] = half(float(LCONST ? half(Q4N_MXFP4[q1]) : half(lvl[q1])) * sd_v);
                }
            } else {
                const float sd_v = sd_r[it], bd_v = bd_r[it];
                for (short j = 0; j < 4; ++j) {
                    vd0[j] = half(fma(float((wd >> (4 * j)) & 15u), sd_v, bd_v));
                    vd1[j] = half(fma(float((wd >> (4 * (j + 4))) & 15u), sd_v, bd_v));
                }
            }
            *(threadgroup half4*)(W + r * 64u + wk * 8u) = vd0;
            *(threadgroup half4*)(W + r * 64u + wk * 8u + 4u) = vd1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (st + 1u < steps) { Q4M_DN2_PREFETCH(st + 1u); }
        auto as = a.template slice<64, 32>(int(st) * 64, 0);
        if (buf) op.run(as, b1, acc); else op.run(as, b0, acc);
    }
#undef Q4M_DN2_PREFETCH
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        if (uint(idx[1]) >= tm) continue;
        DN[size_t(s0 + uint(idx[1])) * uint(N) + col0 + sg * uint(SGW) + uint(idx[0])] = half(acc[i]);
    }
)METAL",
        q4_moe_detail::nax_header());
    return kernel({act, pl.tiles, pl.ntiles, down.weight, *down.scales, db},
                  {{P, O_out}}, {mx::float16},
                  {pl.max_tiles * (tn / sgw * 32), O_out / tn, 1}, {tn / sgw * 32, 1, 1},
                  {{"K", O_mid}, {"N", O_out}, {"GS", down.group}, {"ST", stype}, {"MXFP4", int(mxfp4)}, {"TN", tn}, {"SGW", sgw}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}
}  // namespace tqllm::mlx_backend
