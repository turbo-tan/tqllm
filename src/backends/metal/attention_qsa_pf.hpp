#pragma once
// QSA prefill on device kernels, with the selection of prefill_attention_qsa_ref (mlx-lm qwen4_exp QSAIndexer): the row
// at position p attends to the kQsaPick complete 4-key blocks visible to it with the highest
// sum over the 4 indexer heads of relu(q . block) / sqrt(128) (FP32, BF16-rounded block keys; ties: the lower block),
// plus its own partial block up to p.
//   1. scores: FP32 simdgroup products, K ascending in steps of 8 into one accumulator, heads summed in order (the
//      bits of the MLX matmul + relu + sum + scale the reference runs);
//   2. select: per row a radix select of the kQsaPick-th largest score into a bitmap of the picked blocks;
//   3. union: per 16-row tile the ascending list of blocks any of its rows picked, plus the rows' own partial blocks;
//   4. attention: one threadgroup per (16-row tile, KV head), one simdgroup per query head; the tile's blocks 8 at a
//      time (32 keys) staged from the cache by block id, scores and P x V on the matrix unit, each row's own mask bits,
//      online softmax in FP32. No gather copy, no host sync; sizes go in as data, so a new prompt length compiles nothing.
// A row's result depends on the blocks its tile-mates pick (they set where the online softmax rescales), so it is the
// same run to run but not across a different chunking of the prompt.
#include "attention_qsa.hpp"
#include "contig_rc.hpp"

namespace tqllm::mlx_backend {

// the reference's score expression in MLX ops ([n, nb] FP32)
inline mlx::core::array qsa_pf_scores_ref(const mlx::core::array& qi, const mlx::core::array& blocks, int nb) {
    namespace mx = mlx::core;
    const int n = qi.shape(0);
    auto bt = mx::transpose(mx::astype(mx::astype(mx::slice(blocks, {0, 0}, {nb, kQsaDim}), mx::bfloat16), mx::float32));
    auto q2 = mx::reshape(mx::astype(qi, mx::float32), {n * kQsaHeads, kQsaDim});
    auto sc = mx::reshape(mx::maximum(mx::matmul(q2, bt), mx::array(0.0f)), {n, kQsaHeads, nb});
    return mx::multiply(mx::sum(sc, 1), mx::array(1.0f / std::sqrt(float(kQsaDim))));
}

// reference selection (MLX ops, as prefill_attention_qsa_ref): picked complete blocks of rows start .. start + n - 1,
// bool [n, nb]; qi [n, 4, 128] FP32, blocks [>= nb, 128]
inline mlx::core::array qsa_pf_select_ref(const mlx::core::array& qi, const mlx::core::array& blocks, int start, int nb) {
    namespace mx = mlx::core;
    const int n = qi.shape(0), pick = std::min(kQsaPick, nb);
    const float ninf = -std::numeric_limits<float>::infinity();
    auto pos = mx::reshape(mx::arange(start, start + n, mx::int32), {n, 1});
    auto ncomp = mx::floor_divide(mx::add(pos, mx::array(1, mx::int32)), mx::array(kQsaBlock, mx::int32));
    auto col = mx::reshape(mx::arange(nb, mx::int32), {1, nb});
    auto sc = qsa_pf_scores_ref(qi, blocks, nb);
    sc = mx::where(mx::less(col, ncomp), sc, mx::array(ninf));
    auto top = mx::astype(mx::slice(mx::argpartition(mx::negative(sc), pick - 1, -1), {0, 0}, {n, pick}), mx::int32);
    auto ok = mx::greater(mx::take_along_axis(sc, top, -1), mx::array(ninf));
    auto bm = mx::put_along_axis(mx::zeros({n, nb + 1}, mx::bool_), mx::where(ok, top, mx::array(nb, mx::int32)),
                                 mx::array(true), -1);
    return mx::slice(bm, {0, 0}, {n, nb});
}

inline mlx::core::array qsa_pf_pack_blocks(const mlx::core::array& blocks, int nb) {
    namespace mx = mlx::core;
    const int nbp = (nb + 127) / 128 * 128;
    auto bk = mx::astype(mx::astype(mx::slice(blocks, {0, 0}, {nb, kQsaDim}), mx::bfloat16), mx::float32);
    if (nbp > nb) bk = mx::pad(bk, {{0, nbp - nb}, {0, 0}});
    return tqllm::mlx_backend::contig_rc(mx::transpose(bk));  // [128, nbp]: fragments load rows
}

// device scores [n, nbp] FP32 (nbp = nb rounded up to 128; columns past nb are scores of zero keys), n a multiple of 8;
// if causal_start >= 0, tiles whose first block lies strictly past the causal window of all 8 rows early-exit.
inline mlx::core::array qsa_pf_scores_packed(const mlx::core::array& qi, const mlx::core::array& bk, int nbp, int causal_start = -1) {
    namespace mx = mlx::core;
    const int n = qi.shape(0);
    if (n % 8 || qi.ndim() != 3 || qi.shape(1) != kQsaHeads || qi.shape(2) != kQsaDim)
        throw std::invalid_argument("qsa_pf_scores: [n % 8 == 0, 4, 128] queries");
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_pf_scores", {"Q", "BLK", "P", "INV"}, {"S"}, R"METAL(
    // a threadgroup: 8 rows x 128 blocks, dims staged 32 at a time; a simdgroup: 8 rows x 32 blocks, the 4 heads in
    // their own accumulators
    const uint sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
    const uint r0 = threadgroup_position_in_grid.y * 8u;
    const uint NBP = uint(P[0]);
    const int CSTART = P[1];
    const uint bt0 = threadgroup_position_in_grid.x * 128u;
    if (CSTART >= 0 && bt0 * 4u > uint(CSTART) + r0 + 7u) return;
    threadgroup float As[32 * 32];   // [head * 8 + row][dim]
    threadgroup float Bs[32 * 128];  // [dim][block]
    simdgroup_float8x8 acc[4][4];
    _Pragma("clang loop unroll(full)") for (short h = 0; h < 4; ++h)
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) acc[h][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kc = 0; kc < 128u; kc += 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 256u; i += 128u) {
            const uint row = i >> 3, c4 = i & 7u, h = row >> 3, r = row & 7u;
            ((threadgroup float4*)As)[i] = *(const device float4*)(Q + (size_t(r0 + r) * 4u + h) * 128u + kc + c4 * 4u);
        }
        for (uint i = tid; i < 1024u; i += 128u) {
            const uint k = i >> 5, c4 = i & 31u;
            ((threadgroup float4*)Bs)[i] = *(const device float4*)(BLK + size_t(kc + k) * NBP + bt0 + c4 * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 b[4];
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) simdgroup_load(b[j], Bs + kk * 128u + sg * 32u + 8u * uint(j), 128);
            _Pragma("clang loop unroll(full)") for (short h = 0; h < 4; ++h) {
                simdgroup_float8x8 a;
                simdgroup_load(a, As + uint(h) * 256u + kk, 32);
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[h][j], a, b[j], acc[h][j]);
            }
        }
    }
    const uint b0 = bt0 + sg * 32u;
    const float inv = INV[0];
    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
        simdgroup_float8x8 o;
        for (short e = 0; e < 2; ++e) {
            float s = 0.0f;
            _Pragma("clang loop unroll(full)") for (short h = 0; h < 4; ++h) {
                const float x = acc[h][j].thread_elements()[e];
                s = (x > 0.0f ? x : 0.0f) + s;
            }
            o.thread_elements()[e] = s * inv;
        }
        simdgroup_store(o, S + size_t(r0) * NBP + b0 + 8u * uint(j), NBP);
    }
)METAL", "#include <metal_simdgroup_matrix>\n");
    const int32_t p[2] = {nbp, causal_start};
    const float inv = 1.0f / std::sqrt(float(kQsaDim));
    return kernel({tqllm::mlx_backend::contig_rc(mx::astype(qi, mx::float32)), bk, mx::array(p, {2}, mx::int32), mx::array(&inv, {1}, mx::float32)},
                  {{n, nbp}}, {mx::float32}, {nbp, n / 8, 1}, {128, 1, 1}, {},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// device scores [n, nbp] FP32 using M5 NAX matmul2d (no qsa_pf_pack_blocks transpose/pad copy).
// nbp = nb rounded up to 64. qi [n, 4, 128] (F32/F16/BF16), blocks [>= nb, 128] (F32/F16/BF16).
inline mlx::core::array qsa_pf_scores_nax(const mlx::core::array& qi, const mlx::core::array& blocks, int nb, int causal_start = -1, bool f16_out = false) {
    namespace mx = mlx::core;
    const int n = qi.shape(0);
    if (n <= 0 || qi.ndim() != 3 || qi.shape(1) != kQsaHeads || qi.shape(2) != kQsaDim ||
        blocks.ndim() != 2 || blocks.shape(0) < nb || blocks.shape(1) != kQsaDim)
        throw std::invalid_argument("qsa_pf_scores_nax: expected [n, 4, 128] queries and [>= nb, 128] blocks");
    const int qmode = qi.dtype() == mx::float16 ? 1 : (qi.dtype() == mx::bfloat16 ? 2 : 0);
    const int bmode = blocks.dtype() == mx::float16 ? 1 : (blocks.dtype() == mx::bfloat16 ? 2 : 0);
    auto q_in = (qmode != 0 || qi.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(qi) : tqllm::mlx_backend::contig_rc(mx::astype(qi, mx::float32));
    auto b_in = (bmode != 0 || blocks.dtype() == mx::float32) ? tqllm::mlx_backend::contig_rc(blocks) : tqllm::mlx_backend::contig_rc(mx::astype(blocks, mx::float32));
    const int nbp = ((nb + 63) / 64) * 64;
    static const std::string header = R"METAL(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_pf_scores_nax", {"Q", "BLK", "P", "INV"}, {"S"}, R"METAL(
    // a threadgroup: 64 blocks staged once, then RG groups of 8 rows (the same 32 x 64 x 128 product per group as one
    // group per threadgroup: the block keys load once per RG groups instead of once per group)
    using namespace mpp::tensor_ops;
    const uint tid = thread_position_in_threadgroup.x;
    const uint block0 = threadgroup_position_in_grid.x * 64u;
    const uint M = uint(P[0]), NB = uint(P[1]), NBP = uint(P[2]);
    const int CSTART = P[3];
    constexpr uint GR = uint(GROWS);  // rows per product (8 or 16)
    const uint rg0 = threadgroup_position_in_grid.y * GR * uint(RG);
    if (CSTART >= 0 && block0 * 4u > uint(CSTART) + rg0 + GR * uint(RG) - 1u) return;

    struct ScoreTile {
        alignas(16) bfloat k[64 * 128];
        union {
            alignas(16) bfloat q[GROWS * 4 * 128];
            alignas(16) float products[GROWS * 4 * 64];
        };
    };
    threadgroup ScoreTile tile;

    for (uint chunk = tid; chunk < 2048u; chunk += 256u) {
        const uint kb = chunk >> 5, c4 = chunk & 31u;
        bfloat4 kv = bfloat4(float4(0.0f));
        if (block0 + kb < NB) {
            const size_t at = size_t(block0 + kb) * 32u + c4;
            if (BMODE == 1) kv = bfloat4(float4(((const device half4*)BLK)[at]));
            else if (BMODE == 2) kv = ((const device bfloat4*)BLK)[at];
            else kv = bfloat4(((const device float4*)BLK)[at]);
        }
        ((threadgroup bfloat4*)tile.k)[chunk] = kv;
    }
    const float inv = INV[0];
    for (int gi = 0; gi < RG; ++gi) {
        const uint r0 = rg0 + uint(gi) * GR;
        if (r0 >= M) break;
        if (CSTART >= 0 && block0 * 4u > uint(CSTART) + r0 + GR - 1u) continue;  // later groups see further
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint chunk = tid; chunk < GR * 128u; chunk += 256u) {
            const uint q_row = chunk >> 5, c4 = chunk & 31u;
            const uint tok = q_row >> 2, qh = q_row & 3u;
            bfloat4 qv = bfloat4(float4(0.0f));
            if (r0 + tok < M) {
                const size_t at = (size_t(r0 + tok) * 4u + qh) * 32u + c4;
                if (QMODE == 1) qv = bfloat4(float4(((const device half4*)Q)[at]));
                else if (QMODE == 2) qv = ((const device bfloat4*)Q)[at];
                else qv = bfloat4(((const device float4*)Q)[at]);
            }
            ((threadgroup bfloat4*)tile.q)[chunk] = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto qt = tensor(tile.q, dextents<int, 2>{128, GROWS * 4}, array<int, 2>{1, 128});
        auto kt = tensor(tile.k, dextents<int, 2>{128, 64}, array<int, 2>{1, 128});
        auto pt = tensor(tile.products, dextents<int, 2>{64, GROWS * 4}, array<int, 2>{1, 64});
        auto q0 = qt.template slice<128, GROWS * 4>(0, 0);
        auto k0 = kt.template slice<128, 64>(0, 0);
        constexpr auto desc = matmul2d_descriptor(GROWS * 4, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<8>> product;
        auto dots = product.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(q0)>, metal::remove_addrspace_t<decltype(k0)>, float>();
        product.run(q0, k0, dots);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dots.store(pt.template slice<64, GROWS * 4>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < GR * 64u; i += 256u) {
            const uint row = i >> 6, key = i & 63u;
            if (r0 + row < M && block0 + key < NB) {
                float s = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint h = 0u; h < 4u; ++h) {
                    const float x = tile.products[(row * 4u + h) * 64u + key];
                    s += (x > 0.0f ? x : 0.0f);
                }
                if (F16_SC == 1) ((device half*)S)[size_t(r0 + row) * NBP + block0 + key] = half(s * inv);
                else S[size_t(r0 + row) * NBP + block0 + key] = s * inv;
            }
        }
    }
)METAL", header);
    const int32_t p[4] = {n, nb, nbp, causal_start};
    const float inv = 1.0f / std::sqrt(float(kQsaDim));
    static const int rg_env = [] { const auto* v = tqllm::debug_value("qsa_pf_sc_rg"); return v ? std::max(1, std::atoi(v->c_str())) : 8; }();
    static const int grows = tqllm::debug_on("qsa_pf_sc_g8") ? 8 : 16;
    const int rg = std::min(grows == 16 ? std::max(1, rg_env / 2) : rg_env, (n + grows - 1) / grows);
    return kernel({std::move(q_in), std::move(b_in), mx::array(p, {4}, mx::int32), mx::array(&inv, {1}, mx::float32)},
                  {{n, nbp}}, {f16_out ? mx::float16 : mx::float32}, {(nbp / 64) * 256, (n + grows * rg - 1) / (grows * rg), 1}, {256, 1, 1},
                  {{"QMODE", qmode}, {"BMODE", bmode}, {"F16_SC", int(f16_out)}, {"RG", rg}, {"GROWS", grows}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

inline mlx::core::array qsa_pf_scores(const mlx::core::array& qi, const mlx::core::array& blocks, int nb) {
    if (m5_matrix_unit()) return qsa_pf_scores_nax(qi, blocks, nb, -1);
    const int nbp = (nb + 127) / 128 * 128;
    return qsa_pf_scores_packed(qi, qsa_pf_pack_blocks(blocks, nb), nbp, -1);
}

// per row its picked blocks as a bitmap [n, W] uint32 (bit b of word b / 32); rows of the scores sc [n, nbp] at
// positions start + r; rows r >= m get none. W >= nb / 32 + 1.
inline mlx::core::array qsa_pf_select(const mlx::core::array& sc, int start, int m, int nb, int W) {
    namespace mx = mlx::core;
    const int n = sc.shape(0);
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_pf_select", {"SC", "P"}, {"BM"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint NBP = uint(P[0]), START = uint(P[1]), M = uint(P[2]), W = uint(P[3]), PICK = uint(P[4]);
    const uint nsg = 256u / 32u;
    device uint* out = BM + size_t(t) * W;
    const uint nc = t < M ? (START + t + 1u) / 4u : 0u;     // complete blocks visible to the row
    const uint nw = (nc + 31u) / 32u;
    for (uint w = nw + tid; w < W; w += 256u) out[w] = 0u;
    if (nc <= PICK) {
        for (uint w = tid; w < nw; w += 256u) {
            const uint left = nc - w * 32u;
            out[w] = left >= 32u ? 0xFFFFFFFFu : ((1u << left) - 1u);
        }
        return;
    }
    const device float* S = SC + size_t(t) * NBP;
    // radix select of the PICK-th largest bit pattern (scores >= +0 order as their bits), 4 bits at a time from the top;
    // digit counts in registers and simd sums (no threadgroup atomics: the top digits of all scores are nearly equal)
    threadgroup uint part[8][16];
    threadgroup uint sh[3];  // prefix, mask, still wanted at the prefix
    if (tid == 0u) {sh[0] = 0u; sh[1] = 0u; sh[2] = PICK;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int shift = 28; shift >= 0; shift -= 4) {
        const uint pre = sh[0], msk = sh[1];
        // digit counts packed 16 bits each (digit d in word (d >> 1) & 3 of lo (d < 8) / hi, half d & 1)
        uint4 clo = uint4(0u), chi = uint4(0u);
        for (uint b = tid; b < nc; b += 256u) {
            const uint u = as_type<uint>(S[b]);
            const uint dg = (u >> uint(shift)) & 15u;
            const bool hit = (u & msk) == pre;
            const uint4 inc = select(uint4(0u), uint4(uint(hit) << ((dg & 1u) * 16u)), uint4((dg >> 1) & 3u) == uint4(0u, 1u, 2u, 3u));
            if (dg < 8u) clo += inc; else chi += inc;
        }
        for (int d = 0; d < 16; ++d) {
            const uint4 cw = d < 8 ? clo : chi;
            const uint v = simd_sum((cw[(d >> 1) & 3] >> ((d & 1) * 16)) & 0xFFFFu);
            if (lane == 0u) part[sg][d] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cum = 0u, want = sh[2];
            int d = 15;
            for (; d > 0; --d) {
                uint cnt = 0u;
                for (uint s = 0u; s < nsg; ++s) cnt += part[s][d];
                if (cum + cnt >= want) break;
                cum += cnt;
            }
            sh[2] = want - cum; sh[0] = pre | (uint(d) << uint(shift)); sh[1] = msk | (15u << uint(shift));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = sh[0], need = sh[2];  // every block above thr, and the first `need` blocks equal to it
    threadgroup uint wtie[8];
    threadgroup uint base;
    if (tid == 0u) base = 0u;
    for (uint c0 = 0u; c0 < nw; c0 += 256u) {
        const uint w = c0 + tid;
        uint gt = 0u, eq = 0u;
        if (w < nw) {
            for (uint i = 0u; i < 32u; ++i) {
                const uint b = w * 32u + i;
                if (b < nc) {
                    const uint u = as_type<uint>(S[b]);
                    gt |= uint(u > thr) << i;
                    eq |= uint(u == thr) << i;
                }
            }
        }
        const uint ec = popcount(eq);
        const uint ex = simd_prefix_exclusive_sum(ec), es = simd_sum(ec);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) wtie[sg] = es;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = base + ex;
        for (uint s = 0u; s < sg; ++s) before += wtie[s];
        uint take = 0u;
        if (before < need) {
            uint left = need - before;
            for (uint e = eq; e != 0u && left > 0u; --left) {
                const uint low = e & (~e + 1u);
                take |= low;
                e ^= low;
            }
        }
        if (w < nw) out[w] = gt | take;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint a = 0u;
            for (uint s = 0u; s < nsg; ++s) a += wtie[s];
            base += a;
        }
    }
)METAL");
    const std::vector<int32_t> p = {sc.shape(1), start, m, W, kQsaPick};
    return kernel({sc, mx::array(p.data(), {5}, mx::int32)}, {{n, W}}, {mx::uint32}, {256, n, 1}, {256, 1, 1}, {},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}


// per row its picked blocks as a bitmap [n, W] uint32, using F16 scores (positive values: bit order == value order);
// same semantics as qsa_pf_select but 4 radix passes on 16-bit values instead of 8 passes on 32-bit.
inline mlx::core::array qsa_pf_select_f16(const mlx::core::array& sc, int start, int m, int nb, int W) {
    namespace mx = mlx::core;
    const int n = sc.shape(0);
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_pf_select_f16", {"SC", "P"}, {"BM"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint NBP = uint(P[0]), START = uint(P[1]), M = uint(P[2]), W = uint(P[3]), PICK = uint(P[4]);
    const uint nsg = 256u / 32u;
    device uint* out = BM + size_t(t) * W;
    const uint nc = t < M ? (START + t + 1u) / 4u : 0u;
    const uint nw = (nc + 31u) / 32u;
    for (uint w = nw + tid; w < W; w += 256u) out[w] = 0u;
    if (nc <= PICK) {
        for (uint w = tid; w < nw; w += 256u) {
            const uint left = nc - w * 32u;
            out[w] = left >= 32u ? 0xFFFFFFFFu : ((1u << left) - 1u);
        }
        return;
    }
    const device half* S = SC + size_t(t) * NBP;
    // 4-pass radix select on 16-bit positive F16 values (bit-pattern order == value order)
    threadgroup uint part[8][16];
    threadgroup uint sh[3];
    if (tid == 0u) {sh[0] = 0u; sh[1] = 0u; sh[2] = PICK;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int shift = 12; shift >= 0; shift -= 4) {
        const uint pre = sh[0], msk = sh[1];
        uint c[16];
        for (int d = 0; d < 16; ++d) c[d] = 0u;
        for (uint b = tid; b < nc; b += 256u) {
            const uint u = uint(as_type<ushort>(S[b]));
            const uint dg = (u >> uint(shift)) & 15u;
            const bool hit = (u & msk) == pre;
            for (int d = 0; d < 16; ++d) c[d] += uint(hit && dg == uint(d));
        }
        for (int d = 0; d < 16; ++d) {
            const uint v = simd_sum(c[d]);
            if (lane == 0u) part[sg][d] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cum = 0u, want = sh[2];
            int d = 15;
            for (; d > 0; --d) {
                uint cnt = 0u;
                for (uint s = 0u; s < nsg; ++s) cnt += part[s][d];
                if (cum + cnt >= want) break;
                cum += cnt;
            }
            sh[2] = want - cum; sh[0] = pre | (uint(d) << uint(shift)); sh[1] = msk | (15u << uint(shift));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = sh[0], need = sh[2];
    threadgroup uint wtie[8];
    threadgroup uint base;
    if (tid == 0u) base = 0u;
    for (uint c0 = 0u; c0 < nw; c0 += 256u) {
        const uint w = c0 + tid;
        uint gt = 0u, eq = 0u;
        if (w < nw) {
            for (uint i = 0u; i < 32u; ++i) {
                const uint b = w * 32u + i;
                if (b < nc) {
                    const uint u = uint(as_type<ushort>(S[b]));
                    gt |= uint(u > thr) << i;
                    eq |= uint(u == thr) << i;
                }
            }
        }
        const uint ec = popcount(eq);
        const uint ex = simd_prefix_exclusive_sum(ec), es = simd_sum(ec);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) wtie[sg] = es;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = base + ex;
        for (uint s = 0u; s < sg; ++s) before += wtie[s];
        uint take = 0u;
        if (before < need) {
            uint left = need - before;
            for (uint e = eq; e != 0u && left > 0u; --left) {
                const uint low = e & (~e + 1u);
                take |= low;
                e ^= low;
            }
        }
        if (w < nw) out[w] = gt | take;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint a = 0u;
            for (uint s = 0u; s < nsg; ++s) a += wtie[s];
            base += a;
        }
    }
)METAL");
    const std::vector<int32_t> p = {sc.shape(1), start, m, W, kQsaPick};
    return kernel({sc, mx::array(p.data(), {5}, mx::int32)}, {{n, W}}, {mx::uint32}, {256, n, 1}, {256, 1, 1}, {},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// per 16-row tile the ascending union of its rows' picked blocks and their non-empty own partial blocks:
// ids [T, W * 32] int32 (the first cnt[t] valid), cnt [T] int32; bm [T * 16, W]
inline std::vector<mlx::core::array> qsa_pf_union(const mlx::core::array& bm, int start, int m) {
    namespace mx = mlx::core;
    const int rows = bm.shape(0), W = bm.shape(1), T = rows / 16;
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_pf_union", {"BM", "P"}, {"IDS", "CNT"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint START = uint(P[0]), M = uint(P[1]), W = uint(P[2]);
    threadgroup uint wcnt[8];
    threadgroup uint base;
    if (tid == 0u) base = 0u;
    for (uint c0 = 0u; c0 < W; c0 += 256u) {
        const uint w = c0 + tid;
        uint u = 0u;
        if (w < W) {
            for (uint r = 0u; r < 16u; ++r) {
                const uint row = t * 16u + r;
                if (row >= M) break;
                u |= BM[size_t(row) * W + w];
                const uint pos = START + row, nc = (pos + 1u) / 4u;
                if (nc * 4u <= pos && (nc >> 5) == w) u |= 1u << (nc & 31u);
            }
        }
        const uint c = popcount(u);
        const uint ex = simd_prefix_exclusive_sum(c), cs = simd_sum(c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) wcnt[sg] = cs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint at = base + ex;
        for (uint s = 0u; s < sg; ++s) at += wcnt[s];
        device int* dst = IDS + size_t(t) * W * 32u;
        for (uint e = u; e != 0u; ) {
            const uint b = ctz(e);
            dst[at++] = int(w * 32u + b);
            e &= e - 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint a = 0u;
            for (uint s = 0u; s < 8u; ++s) a += wcnt[s];
            base += a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) CNT[t] = int(base);
)METAL");
    const std::vector<int32_t> p = {start, m, W};
    return kernel({bm, mx::array(p.data(), {3}, mx::int32)}, {{T, W * 32}, {T}}, {mx::int32, mx::int32}, {256, T, 1}, {256, 1, 1}, {},
                  std::nullopt, false, mx::Device(mx::Device::gpu));
}

// 8-row union packing (bid << 8) | row_mask_8 into uint32 ids [T8, W * 32], cnt [T8] int32.
inline std::vector<mlx::core::array> qsa_pf_union_8(const mlx::core::array& bm, int start, int m) {
    namespace mx = mlx::core;
    const int W = bm.shape(1), T = (m + 7) / 8;
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_pf_union_8", {"BM", "P"}, {"IDS", "CNT"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint START = uint(P[0]), M = uint(P[1]), W = uint(P[2]);
    threadgroup uint wcnt[8];
    threadgroup uint base;
    if (tid == 0u) base = 0u;
    for (uint c0 = 0u; c0 < W; c0 += 256u) {
        const uint w = c0 + tid;
        uint rb[8];
        uint u = 0u;
        if (w < W) {
            for (uint r = 0u; r < 8u; ++r) {
                const uint row = t * 8u + r;
                if (row < M) {
                    uint v = BM[size_t(row) * W + w];
                    const uint pos = START + row, nc = (pos + 1u) / 4u;
                    if (nc * 4u <= pos && (nc >> 5) == w) v |= 1u << (nc & 31u);
                    rb[r] = v;
                    u |= v;
                } else {
                    rb[r] = 0u;
                }
            }
        }
        const uint c = popcount(u);
        const uint ex = simd_prefix_exclusive_sum(c), cs = simd_sum(c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) wcnt[sg] = cs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint at = base + ex;
        for (uint s = 0u; s < sg; ++s) at += wcnt[s];
        device uint* dst = IDS + size_t(t) * W * 32u;
        while (u != 0u) {
            const uint b = ctz(u);
            uint entry = (w * 32u + b) << 8;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 8u; ++r) entry |= ((rb[r] >> b) & 1u) << r;
            dst[at++] = entry;
            u &= u - 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint a = 0u;
            for (uint s = 0u; s < 8u; ++s) a += wcnt[s];
            base += a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) CNT[t] = int(base);
)METAL");
    const std::vector<int32_t> p = {start, m, W};
    return kernel({tqllm::mlx_backend::contig_rc(bm), mx::array(p.data(), {3}, mx::int32)}, {{T, W * 32}, {T}},
                  {mx::uint32, mx::int32}, {256, T, 1}, {256, 1, 1}, {},
                  std::nullopt, false, mx::Device(mx::Device::gpu));
}

// Cooperative 8-SG (256-thread) QSA prefill attention for gqa == 8, dim == 256 on M5 matrix unit.
// 1 TG per (8-row tile, KV head) (or Split-K when T*kvh is small / very long U): M = 8 * 8 = 64 fused rows, N = 16 keys,
// 64 accumulators/thread (zero spill), 14.8 KiB TG (8 KiB stage + 4 KiB scores + 2 KiB bfloat probs + stats <= 16 KiB).
// q_in: [1, kvh, mp8, 8, 256] BF16 (zero-copy) or F16/4D; k/v: [1, kvh, cap, 256] BF16.
// out_layout == 0 -> [1, heads, m, 256]; out_layout == 1 -> [1, kvh, m, 8, 256].
inline mlx::core::array qsa_pf_attend_coop8(
    const mlx::core::array& q_in, const mlx::core::array& k, const mlx::core::array& v,
    const mlx::core::array& ids, const mlx::core::array& cnt,
    float scale, int need, int start, int m,
    bool out_f16 = false, int out_layout = 0, bool reduced_precision = false, int max_splits = -1, int step_blocks = 8) {
    namespace mx = mlx::core;
    const int kvh = k.shape(1), cap = k.shape(2), gqa = 8, heads = kvh * gqa, dim = 256;
    const int T = (m + 7) / 8, mp = T * 8;
    const int sb = step_blocks == 8 ? 8 : 4;
    if (m <= 0 || k.dtype() != mx::bfloat16 || v.shape() != k.shape() || v.dtype() != mx::bfloat16 ||
        need > cap || ids.dtype() != mx::uint32 || cnt.shape(0) != T)
        throw std::invalid_argument("qsa_pf_attend_coop8: invalid inputs (expected uint32 8-row packed ids and BF16 cache)");
    mx::array q5(0.0f);
    if (q_in.ndim() == 5) {
        if (q_in.shape(1) != kvh || q_in.shape(2) != mp || q_in.shape(3) != gqa || q_in.shape(4) != dim)
            throw std::invalid_argument("qsa_pf_attend_coop8: invalid 5D query shape");
        q5 = q_in.dtype() == mx::bfloat16 ? tqllm::mlx_backend::contig_rc(q_in) : tqllm::mlx_backend::contig_rc(mx::astype(q_in, mx::bfloat16));
    } else if (q_in.ndim() == 4) {
        if (q_in.shape(1) != heads || q_in.shape(2) < m || q_in.shape(3) != dim)
            throw std::invalid_argument("qsa_pf_attend_coop8: invalid 4D query shape");
        auto q_s = q_in.shape(2) > m ? mx::slice(q_in, {0, 0, 0, 0}, {1, heads, m, dim}) : q_in;
        auto q_bf = q_s.dtype() == mx::bfloat16 ? q_s : mx::astype(q_s, mx::bfloat16);
        if (mp > m) q_bf = mx::pad(q_bf, {{0, 0}, {0, 0}, {0, mp - m}, {0, 0}});
        q5 = mx::reshape(tqllm::mlx_backend::contig_rc(mx::transpose(mx::reshape(q_bf, {kvh, gqa, mp, dim}), {0, 2, 1, 3})),
                         {1, kvh, mp, gqa, dim});
    } else {
        throw std::invalid_argument("qsa_pf_attend_coop8: expected 4D or 5D query");
    }
    const int W32 = ids.shape(1);
    const int splits = std::min(16, max_splits > 0 ? max_splits
        : ((need >= 2048 && T * kvh <= 128) ? 4 : ((need >= 24576 && T * kvh <= 512) ? 2 : 1)));
    static const std::string header = R"METAL(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)METAL";
    static const char* kCoop8Body = R"METAL(
    using namespace mpp::tensor_ops;
    constexpr int SB = STEP_BLOCKS;
    constexpr int ST = SB * 4;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const int M = P[0], MP = P[1], START = P[2], W32 = P[3], CAP = P[4], NEED = P[5], T_CNT = P[6];
#if SPLIT_K
    const int SPLITS = P[7], KVH = P[8];
    const int t = T_CNT - 1 - int(threadgroup_position_in_grid.x);
    const int ykv = int(threadgroup_position_in_grid.y);
    const int sp = ykv / KVH, kh = ykv % KVH;
#else
    const int t = T_CNT - 1 - int(threadgroup_position_in_grid.x);
    const int kh = int(threadgroup_position_in_grid.y);
#endif
    const int r0 = t * 8;
    const float sc = SC;

    struct QsaPfScratch8 {
        alignas(16) bfloat stage[ST * 256];
        alignas(16) float scores[64 * ST];
        alignas(16) bfloat probs[64 * ST];
        float row_max[64];
        float row_sum[64];
        float prev_scale[64];
        uint entries[SB];
        atomic_uint rescale;
    };
    threadgroup QsaPfScratch8 scratch;

    const int U = CNT[t];
#if SPLIT_K
    const int ng = (U + SB - 1) / SB;
    const int step = U > 0 ? ((ng + SPLITS - 1) / SPLITS) * SB : 0;
    const int u_begin = sp * step;
    if (step == 0 || u_begin >= U) return;
    const int u_end = min(U, u_begin + step);
#else
    const int u_begin = 0, u_end = U;
#endif

    if (tid < 64u) {
        scratch.row_max[tid] = -INFINITY;
        scratch.row_sum[tid] = 0.0f;
    }

    const size_t q_base = (size_t(kh) * uint(MP) + size_t(r0)) * 8u * 256u;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> qt((device bfloat*)Q + q_base, dextents<int, 2>{256, 64}, array<int, 2>{1, 256});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> stg(scratch.stage, dextents<int, 2>{256, ST}, array<int, 2>{1, 256});
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> st(scratch.scores, dextents<int, 2>{ST, 64}, array<int, 2>{1, ST});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> pt(scratch.probs, dextents<int, 2>{ST, 64}, array<int, 2>{1, ST});
    auto q0 = qt.template slice<256, 64>(0, 0);
    auto k0 = stg.template slice<256, ST>(0, 0);
    auto s0 = st.template slice<ST, 64>(0, 0);
    auto p0 = pt.template slice<ST, 64>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(64, ST, 256, false, true, bool(REDUCED_PRECISION), matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(64, 256, ST, false, false, bool(REDUCED_PRECISION), matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<8>> qk;
    matmul2d<pv_desc, execution_simdgroups<8>> pv;
    auto running = pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0)>, metal::remove_addrspace_t<decltype(k0)>, float>();
    const bool running_full = uint(running.get_capacity()) * 256u == 64u * 256u;
    _Pragma("clang loop unroll(full)")
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running_full || running.is_valid_element(i)) running[i] = 0.0f;
    }

    const device uint* ids = IDS + size_t(t) * size_t(W32);
    const device bfloat* K_kh = (const device bfloat*)K + size_t(kh) * uint(CAP) * 256u;
    const device bfloat* V_kh = (const device bfloat*)V + size_t(kh) * uint(CAP) * 256u;

    const uint fused_row = tid >> 2;
    const uint lane_g = tid & 3u;
    const uint row_local = fused_row >> 3;
    const int r_row = r0 + int(row_local);
    const bool ok = r_row < M;
    const int pos = START + r_row;
    const int ncomp = (pos + 1) / 4;
    constexpr uint K_IT = uint(ST) / 8u;
    constexpr uint BSL = uint(SB) / 4u;

    if (u_begin >= u_end) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid < uint(SB)) scratch.entries[tid] = (u_begin + int(tid) < u_end) ? ids[u_begin + int(tid)] : 0xffffffffu;
        if (tid == 0u) atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int u0 = u_begin; u0 < u_end; u0 += SB) {
        _Pragma("clang loop unroll(full)")
        for (uint it = 0u; it < K_IT; ++it) {
            const uint chunk = tid + it * 256u;
            const uint tok = chunk >> 5, c8 = chunk & 31u;
            const uint e = scratch.entries[tok >> 2];
            const bool valid = e != 0xffffffffu;
            const int key = valid ? (int(e >> 8) * 4 + int(tok & 3u)) : NEED;
            const uint4 data = (valid && key < NEED)
                ? *(const device uint4*)(K_kh + size_t(key) * 256u + c8 * 8u)
                : uint4(0u);
            ((threadgroup uint4*)scratch.stage)[chunk] = data;
        }
        if (tid == 0u) atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto step_scores = qk.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(q0)>, metal::remove_addrspace_t<decltype(k0)>, float>();
        qk.run(q0, k0, step_scores);
        step_scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("clang loop unroll(full)")
        for (uint it = 0u; it < K_IT; ++it) {
            const uint chunk = tid + it * 256u;
            const uint tok = chunk >> 5, c8 = chunk & 31u;
            const uint e = scratch.entries[tok >> 2];
            const bool valid = e != 0xffffffffu;
            const int key = valid ? (int(e >> 8) * 4 + int(tok & 3u)) : NEED;
            const uint4 data = (valid && key < NEED)
                ? *(const device uint4*)(V_kh + size_t(key) * 256u + c8 * 8u)
                : uint4(0u);
            ((threadgroup uint4*)scratch.stage)[chunk] = data;
        }

        float4 s[BSL];
        float local_max = -INFINITY;
        _Pragma("clang loop unroll(full)")
        for (uint bi = 0u; bi < BSL; ++bi) {
            const uint b_slot = lane_g * BSL + bi;
            int lim = -1;
            if (ok) {
                const uint e = scratch.entries[b_slot];
                if (e != 0xffffffffu && ((e >> row_local) & 1u) != 0u) {
                    const int b = int(e >> 8);
                    lim = (b == ncomp) ? (pos - b * 4) : 3;
                }
            }
            const float4 raw = *(const threadgroup float4*)(scratch.scores + fused_row * uint(ST) + b_slot * 4u);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                s[bi][j] = (j <= lim) ? (raw[j] * sc) : -INFINITY;
                local_max = max(local_max, s[bi][j]);
            }
        }
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        const float prev_max = simd_shuffle(lane_g == 0u ? scratch.row_max[fused_row] : 0.0f, ushort(lane & ~3u));
        const float next_max = max(prev_max, local_max);
        float local_sum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint bi = 0u; bi < BSL; ++bi) {
            const uint b_slot = lane_g * BSL + bi;
            float4 pv_vec;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const float p = (s[bi][j] == -INFINITY) ? 0.0f : fast::exp(s[bi][j] - next_max);
                pv_vec[j] = p;
                local_sum += p;
            }
            *(threadgroup bfloat4*)(scratch.probs + fused_row * uint(ST) + b_slot * 4u) = bfloat4(pv_vec);
        }
        local_sum += simd_shuffle_xor(local_sum, 1);
        local_sum += simd_shuffle_xor(local_sum, 2);
        if (lane_g == 0u) {
            const float f = (next_max == -INFINITY || next_max == prev_max) ? 1.0f : fast::exp(prev_max - next_max);
            scratch.prev_scale[fused_row] = f;
            scratch.row_sum[fused_row] = scratch.row_sum[fused_row] * f + local_sum;
            scratch.row_max[fused_row] = next_max;
            if (f != 1.0f) atomic_store_explicit(&scratch.rescale, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool has_next = u0 + SB < u_end;
        if (has_next && tid < uint(SB)) {
            scratch.entries[tid] = (u0 + SB + int(tid) < u_end) ? ids[u0 + SB + int(tid)] : 0xffffffffu;
        }
        if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed) != 0u) {
            _Pragma("clang loop unroll(full)")
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (running_full || running.is_valid_element(i)) {
                    const auto idx = running.get_multidimensional_index(i);
                    running[i] *= scratch.prev_scale[uint(idx[1])];
                }
            }
        }
        pv.run(p0, k0, running);
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if SPLIT_K
    if (tid < 64u) {
        const int r = r0 + int(tid >> 3);
        if (r < M) {
            const size_t si = (((size_t(sp) * uint(KVH) + size_t(kh)) * uint(M) + size_t(r)) * 8u + (tid & 7u)) * 2u;
            STATS[si] = scratch.row_max[tid];
            STATS[si + 1u] = scratch.row_sum[tid];
        }
    }
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running_full && !running.is_valid_element(i)) continue;
        const auto idx = running.get_multidimensional_index(i);
        const uint col = uint(idx[0]), fr = uint(idx[1]);
        const int r = r0 + int(fr >> 3);
        if (r >= M) continue;
        const float ls = scratch.row_sum[fr];
        const float inv = ls > 0.0f ? (1.0f / ls) : 0.0f;
        PARTIALS[(((size_t(sp) * uint(KVH) + size_t(kh)) * uint(M) + size_t(r)) * 8u + (fr & 7u)) * 256u + col] =
            running[i] * inv;
    }
#else
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running_full && !running.is_valid_element(i)) continue;
        const auto idx = running.get_multidimensional_index(i);
        const uint col = uint(idx[0]), fr = uint(idx[1]);
        const int r = r0 + int(fr >> 3);
        if (r >= M) continue;
        const uint hl = fr & 7u;
        const float ls = scratch.row_sum[fr];
        const float inv = ls > 0.0f ? (1.0f / ls) : 0.0f;
        const float val = running[i] * inv;
        const size_t out_idx = OUT_LAYOUT == 1
            ? (((size_t(kh) * uint(M) + size_t(r)) * 8u + hl) * 256u + col)
            : ((size_t(uint(kh) * 8u + hl) * uint(M) + size_t(r)) * 256u + col);
        if (O_F16 == 1) ((device half*)O)[out_idx] = half(val);
        else ((device float*)O)[out_idx] = val;
    }
#endif
)METAL";
    auto k_in = tqllm::mlx_backend::contig_rc(k), v_in = tqllm::mlx_backend::contig_rc(v);
    const mx::Shape out_shape = out_layout == 1 ? mx::Shape{1, kvh, m, gqa, dim} : mx::Shape{1, heads, m, dim};
    if (splits <= 1) {
        static auto kernel1_4 = mx::fast::metal_kernel(
            "tqllm_qsa_pf_attend_coop8_1", {"Q", "K", "V", "IDS", "CNT", "P", "SC"}, {"O"},
            std::string("#define SPLIT_K 0\n#define STEP_BLOCKS 4\n") + kCoop8Body, header);
        static auto kernel1_8 = mx::fast::metal_kernel(
            "tqllm_qsa_pf_attend_coop8_1_32", {"Q", "K", "V", "IDS", "CNT", "P", "SC"}, {"O"},
            std::string("#define SPLIT_K 0\n#define STEP_BLOCKS 8\n") + kCoop8Body, header);
        const std::vector<int32_t> p = {m, mp, start, W32, cap, need, T};
        return (sb == 8 ? kernel1_8 : kernel1_4)(
            {std::move(q5), std::move(k_in), std::move(v_in), ids, cnt,
             mx::array(p.data(), {7}, mx::int32), mx::array(scale)},
            {out_shape}, {out_f16 ? mx::float16 : mx::float32},
            {T * 256, kvh, 1}, {256, 1, 1},
            {{"O_F16", int(out_f16)}, {"OUT_LAYOUT", out_layout}, {"REDUCED_PRECISION", int(reduced_precision)}},
            std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto split_kernel_4 = mx::fast::metal_kernel(
        "tqllm_qsa_pf_attend_coop8_sp", {"Q", "K", "V", "IDS", "CNT", "P", "SC"}, {"PARTIALS", "STATS"},
        std::string("#define SPLIT_K 1\n#define STEP_BLOCKS 4\n") + kCoop8Body, header);
    static auto split_kernel_8 = mx::fast::metal_kernel(
        "tqllm_qsa_pf_attend_coop8_sp_32", {"Q", "K", "V", "IDS", "CNT", "P", "SC"}, {"PARTIALS", "STATS"},
        std::string("#define SPLIT_K 1\n#define STEP_BLOCKS 8\n") + kCoop8Body, header);
    static auto reduce_kernel = mx::fast::metal_kernel(
        "tqllm_qsa_pf_attend_coop8_rd", {"PARTIALS", "STATS", "CNT", "P"}, {"O"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const int M = P[0], KVH = P[1], SPLITS = P[2], SB = P[3];
    const int row = int(threadgroup_position_in_grid.x) * 4 + int(tid >> 6);
    if (row >= M) return;
    const int head = int(threadgroup_position_in_grid.y), kh = head / 8, hl = head & 7;
    const int d4 = int(tid & 63u);
    const int U = CNT[row >> 3];
    const int ng = (U + SB - 1) / SB;
    const int step = U > 0 ? ((ng + SPLITS - 1) / SPLITS) * SB : 0;
    float ms[16], ls[16];
    float m_max = -INFINITY;
    int active = 0;
    if (step > 0) {
        for (int s = 0; s < SPLITS; ++s) {
            if (s * step >= U) break;
            const size_t si = (((size_t(s) * uint(KVH) + size_t(kh)) * size_t(M) + size_t(row)) * 8u + size_t(hl)) * 2u;
            const float m_s = STATS[si], l_s = STATS[si + 1u];
            ms[s] = m_s; ls[s] = l_s;
            if (l_s > 0.0f) m_max = max(m_max, m_s);
            active = s + 1;
        }
    }
    float ws[16];
    float l_tot = 0.0f;
    for (int s = 0; s < active; ++s) {
        const float w = ls[s] > 0.0f ? (ls[s] * fast::exp(ms[s] - m_max)) : 0.0f;
        ws[s] = w; l_tot += w;
    }
    const float inv_l = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
    float4 acc = float4(0.0f);
    for (int s = 0; s < active; ++s) {
        if (ws[s] == 0.0f) continue;
        const size_t pi = (((size_t(s) * uint(KVH) + size_t(kh)) * size_t(M) + size_t(row)) * 8u + size_t(hl)) * 64u + size_t(d4);
        acc += ((const device float4*)PARTIALS)[pi] * (ws[s] * inv_l);
    }
    const size_t oi = OUT_LAYOUT == 1
        ? (((size_t(kh) * size_t(M) + size_t(row)) * 8u + size_t(hl)) * 64u + size_t(d4))
        : ((size_t(head) * size_t(M) + size_t(row)) * 64u + size_t(d4));
    if (O_F16 == 1) ((device half4*)O)[oi] = half4(acc);
    else ((device float4*)O)[oi] = acc;
)METAL");
    const std::vector<int32_t> p = {m, mp, start, W32, cap, need, T, splits, kvh};
    auto sp = (sb == 8 ? split_kernel_8 : split_kernel_4)(
        {std::move(q5), std::move(k_in), std::move(v_in), ids, cnt,
         mx::array(p.data(), {9}, mx::int32), mx::array(scale)},
        {{splits, kvh, m, gqa, dim}, {splits, kvh, m, gqa, 2}},
        {mx::float32, mx::float32},
        {T * 256, splits * kvh, 1}, {256, 1, 1},
        {{"REDUCED_PRECISION", int(reduced_precision)}},
        std::nullopt, false, mx::Device(mx::Device::gpu));
    const std::vector<int32_t> rp = {m, kvh, splits, sb};
    return reduce_kernel({std::move(sp[0]), std::move(sp[1]), cnt, mx::array(rp.data(), {4}, mx::int32)},
                         {out_shape}, {out_f16 ? mx::float16 : mx::float32},
                         {((m + 3) / 4) * 256, heads, 1}, {256, 1, 1},
                         {{"O_F16", int(out_f16)}, {"OUT_LAYOUT", out_layout}},
                         std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// attention of rows start .. start + m - 1 over their picked blocks and own partial blocks: q16 [1, heads, T * 16, 256]
// R-row union packing (bid << 8) | row_mask_R (R <= 8) into uint32 ids [T, capw], cnt [T] int32, T = ceil(m / R);
// capw = min(W * 32, R * 516) holds any union (a row picks <= kQsaPick blocks plus its own partial block).
inline std::vector<mlx::core::array> qsa_pf_union_r(const mlx::core::array& bm, int start, int m, int R) {
    namespace mx = mlx::core;
    const int W = bm.shape(1), T = (m + R - 1) / R, capw = std::min(W * 32, R * (kQsaPick + 4));
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_pf_union_r", {"BM", "P"}, {"IDS", "CNT"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint START = uint(P[0]), M = uint(P[1]), W = uint(P[2]), CAPW = uint(P[3]);
    threadgroup uint wcnt[8];
    threadgroup uint base;
    if (tid == 0u) base = 0u;
    for (uint c0 = 0u; c0 < W; c0 += 256u) {
        const uint w = c0 + tid;
        uint rb[RR];
        uint u = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < uint(RR); ++r) {
            const uint row = t * uint(RR) + r;
            uint v = 0u;
            if (w < W && row < M) {
                v = BM[size_t(row) * W + w];
                const uint pos = START + row, nc = (pos + 1u) / 4u;
                if (nc * 4u <= pos && (nc >> 5) == w) v |= 1u << (nc & 31u);
            }
            rb[r] = v;
            u |= v;
        }
        const uint c = popcount(u);
        const uint ex = simd_prefix_exclusive_sum(c), cs = simd_sum(c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) wcnt[sg] = cs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint at = base + ex;
        for (uint s = 0u; s < sg; ++s) at += wcnt[s];
        device uint* dst = IDS + size_t(t) * CAPW;
        while (u != 0u) {
            const uint b = ctz(u);
            uint entry = (w * 32u + b) << 8;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < uint(RR); ++r) entry |= ((rb[r] >> b) & 1u) << r;
            dst[at++] = entry;
            u &= u - 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint a = 0u;
            for (uint s = 0u; s < 8u; ++s) a += wcnt[s];
            base += a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) CNT[t] = int(base);
)METAL");
    const std::vector<int32_t> p = {start, m, W, capw};
    return kernel({tqllm::mlx_backend::contig_rc(bm), mx::array(p.data(), {4}, mx::int32)}, {{T, capw}, {T}},
                  {mx::uint32, mx::int32}, {256, T, 1}, {256, 1, 1}, {{"RR", R}},
                  std::nullopt, false, mx::Device(mx::Device::gpu));
}

// QSA prefill attention over 2-row tiles for gqa == 8, dim == 256 on the M5 matrix unit: a tile's 16 fused rows are its
// 2 query rows x 8 heads, so only the union of 2 rows' picks is computed (about 1.5x the needed QK / PV against 3.6x
// for the 8-row coop8 tiles). One threadgroup of 2 simdgroups per (tile, KV head), one per half of the head dim: each
// takes the score product over its 128 dims, the halves meet in threadgroup memory (lower + upper), both run the same
// online softmax (FP32) and multiply P (BF16) into their 128 output columns. K / V fragments load straight from the cache
// by block id, Q from the 5D [1, kvh, mp, 8, 256] BF16 layout. ids / cnt from qsa_pf_union_r(..., 2).
inline mlx::core::array qsa_pf_attend_pair(
    const mlx::core::array& q5, const mlx::core::array& k, const mlx::core::array& v,
    const mlx::core::array& ids, const mlx::core::array& cnt, float scale, int need, int start, int m,
    bool out_f16 = false, int out_layout = 0, int variant = 0, int nranges = 1) {
    namespace mx = mlx::core;
    const int kvh = k.shape(1), cap = k.shape(2), gqa = 8, heads = kvh * gqa, dim = 256;
    const bool kv_i8 = (k.dtype() == mx::uint8 && k.shape(3) == 272);
    const int T = (m + 1) / 2;
    if (m <= 0 || q5.ndim() != 5 || q5.shape(1) != kvh || q5.shape(2) < T * 2 || q5.shape(3) != gqa || q5.shape(4) != dim ||
        q5.dtype() != mx::bfloat16 || (!kv_i8 && (k.dtype() != mx::bfloat16 || k.shape(3) != dim)) || v.shape() != k.shape() || v.dtype() != k.dtype() ||
        need > cap || ids.dtype() != mx::uint32 || cnt.shape(0) != T)
        throw std::invalid_argument("qsa_pf_attend_pair: invalid inputs (5D BF16 queries, BF16/Int8 cache, 2-row packed ids)");
    const int mp = q5.shape(2);
    static const std::string header = R"METAL(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)METAL";
    static const char* kBody = R"METAL(
    using namespace mpp::tensor_ops;
    const uint lane = thread_index_in_simdgroup;
    const int dh = int(simdgroup_index_in_threadgroup);  // this simdgroup's DH dims of the head
    constexpr int DH = 256 / NSG, NC = DH / 16;
    const int M = P[0], MP = P[1], START = P[2], CAPW = P[3], CAP = P[4], NEED = P[5], T_CNT = P[6];
    const int RB = P[7], KVH = P[8];
    const int t = T_CNT - 1 - int(threadgroup_position_in_grid.x);
    const int rs = int(threadgroup_position_in_grid.y) / KVH, kh = int(threadgroup_position_in_grid.y) % KVH;
    // fragment rows fm (row ra, head fm) and fm + 8 (row rb, head fm); fragment columns fn .. fn + 3 of each 16
    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = ((((lane >> 2) & 2) | (lane & 1)) * 4);
    const int ra = t * 2, rb = ra + 1;
    const int pa = START + ra, pb = START + rb;
    const int na = (pa + 1) / 4, nbk = (pb + 1) / 4;
    const bool oka = ra < M, okb = rb < M;
    const float sc = SC;
    threadgroup float xs[NSG * 512];  // [simdgroup][lane][16] partial scores
    const device uint* ids = IDS + size_t(t) * size_t(CAPW);
    // this range's part of the tile's ascending list: blocks rs * RB .. rs * RB + RB - 1
    int UB = 0, U = CNT[t];
    if (SPLIT_R) {
        const uint lo_key = uint(rs * RB) << 8, hi_key = uint(rs * RB + RB) << 8;
        int lo = 0, hi = U;
        while (lo < hi) {const int mid = (lo + hi) >> 1; if (ids[mid] < lo_key) lo = mid + 1; else hi = mid;}
        UB = lo; hi = U;
        while (lo < hi) {const int mid = (lo + hi) >> 1; if (ids[mid] < hi_key) lo = mid + 1; else hi = mid;}
        U = lo;
    }
    // Fragment layouts (matrix unit, execution_simdgroup, 16 x 32 x 16 / 16 x 32 x 32): left element h * 4 + i is
    // (column fn + i, row fm + 8 h); right K^T element j * 4 + i is (key fm + 8 j, dim fn + i); right V element
    // hk * 16 + c * 8 + jj * 4 + i is (key fm + 8 (2 hk + jj), column 16 c + fn + i); destination element c * 8 + h * 4 + i
    // is (column 16 c + fn + i, row fm + 8 h). Dims are permuted inside each 32 (dot products and P x V columns do not
    // care, the store undoes it): column fn + i of 16-chunk 2 g + c is dim 32 g + 2 fn + 4 c + i, so the 4 lanes of a
    // row read 64 contiguous bytes with one 16-byte load each.
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descv = matmul2d_descriptor(16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> opS;
    matmul2d<descv, execution_simdgroup> opV;
    auto ca = opS.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb = opS.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cs = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    auto pa_t = opV.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto vb_t = opV.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto co = opV.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa_t)>, metal::remove_addrspace_t<decltype(vb_t)>, float>();
    float o[NC * 8];
    _Pragma("clang loop unroll(full)") for (int i = 0; i < NC * 8; ++i) o[i] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int dbase = dh * DH + 2 * fn;
    const device uint4* q0 = (const device uint4*)((const device bfloat*)Q + ((size_t(kh) * uint(MP) + size_t(ra)) * 8u + size_t(fm)) * 256u + dbase);
    const device uint4* q1 = q0 + 256;
    uint4 qa[NC / 2], qb[NC / 2];
    _Pragma("clang loop unroll(full)") for (int g = 0; g < NC / 2; ++g) {qa[g] = q0[g * 4]; qb[g] = q1[g * 4];}
    // the step's key rows: fm, fm + 8, 16 + fm, 24 + fm of its 32 keys, at this simdgroup's dims; K of the next step
    // loads while this one finishes (software pipeline)
    int key_n[4];
    auto keys_of = [&](int u, thread int* kk) {
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
            const int slot = u + j * 2 + (fm >> 2);
            kk[j] = slot < U ? int(ids[slot] >> 8) * 4 + (fm & 3) : NEED;
        }
    };
    uint4 kw[NC / 2][4], vw[NC / 2][4];
    auto load_k = [&](thread const int* kk) {
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
            if (KV_I8) {
                const device uchar* kr = (const device uchar*)K + (size_t(kh) * uint(CAP) + size_t(kk[j] < NEED ? kk[j] : 0)) * 272u;
                const device half* ks = (const device half*)(kr + 256u);
                _Pragma("clang loop unroll(full)") for (int g = 0; g < NC / 2; ++g) {
                    if (kk[j] < NEED) {
                        const uint2 q8 = *(const device uint2*)(kr + dbase + g * 32);
                        const float sc_k = float(ks[dh * (NC / 2) + g]);
                        const bfloat4 lo = bfloat4(float4(as_type<char4>(q8.x)) * sc_k);
                        const bfloat4 hi = bfloat4(float4(as_type<char4>(q8.y)) * sc_k);
                        kw[g][j] = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
                    } else {
                        kw[g][j] = uint4(0u);
                    }
                }
            } else {
                const device uint4* kp = (const device uint4*)((const device bfloat*)K + (size_t(kh) * uint(CAP) + size_t(kk[j] < NEED ? kk[j] : 0)) * 256u + dbase);
                _Pragma("clang loop unroll(full)") for (int g = 0; g < NC / 2; ++g) kw[g][j] = kk[j] < NEED ? kp[g * 4] : uint4(0u);
            }
        }
    };
    keys_of(UB, key_n);
    if (KPF && UB < U) load_k(key_n);
    for (int u0 = UB; u0 < U; u0 += 8) {
        const device uint4* vp[4];
        const device uchar* vr8[4];
        bool kv[4];
        int key_c[4];
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
            key_c[j] = key_n[j];
            kv[j] = key_c[j] < NEED;
            vp[j] = (const device uint4*)((const device bfloat*)V + (size_t(kh) * uint(CAP) + size_t(kv[j] ? key_c[j] : 0)) * 256u + dbase);
            vr8[j] = (const device uchar*)V + (size_t(kh) * uint(CAP) + size_t(kv[j] ? key_c[j] : 0)) * 272u;
        }
        if (!KPF) load_k(key_c);
        if (VPF) _Pragma("clang loop unroll(full)") for (int g = 0; g < NC / 2; ++g)
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
                if (KV_I8) {
                    if (kv[j]) {
                        const uint2 q8 = *(const device uint2*)(vr8[j] + dbase + g * 32);
                        const float sc_v = float(((const device half*)(vr8[j] + 256u))[dh * (NC / 2) + g]);
                        const bfloat4 lo = bfloat4(float4(as_type<char4>(q8.x)) * sc_v);
                        const bfloat4 hi = bfloat4(float4(as_type<char4>(q8.y)) * sc_v);
                        vw[g][j] = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
                    } else {
                        vw[g][j] = uint4(0u);
                    }
                } else {
                    vw[g][j] = kv[j] ? vp[j][g * 4] : uint4(0u);
                }
            }
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) cs[i] = 0.0f;
        _Pragma("clang loop unroll(full)") for (int c = 0; c < NC; ++c) {
            const bfloat4 x0 = as_type<bfloat4>((c & 1) ? qa[c >> 1].zw : qa[c >> 1].xy);
            const bfloat4 x1 = as_type<bfloat4>((c & 1) ? qb[c >> 1].zw : qb[c >> 1].xy);
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {ca[i] = x0[i]; ca[4 + i] = x1[i];}
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
                const bfloat4 kk = as_type<bfloat4>((c & 1) ? kw[c >> 1][j].zw : kw[c >> 1][j].xy);
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) cb[j * 4 + i] = kk[i];
            }
            opS.run(ca, cb, cs);
        }
        keys_of(u0 + 8, key_n);
        if (KPF && u0 + 8 < U) load_k(key_n);
        // the simdgroups' partial scores meet in threadgroup memory, every simdgroup sums them in the same order
        float s[16];
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) xs[(dh * 32 + int(lane)) * 16 + i] = cs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) s[i] = xs[int(lane) * 16 + i];
        _Pragma("clang loop unroll(full)") for (int g = 1; g < NSG; ++g)
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) s[i] += xs[(g * 32 + int(lane)) * 16 + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int lim[2][2];
        _Pragma("clang loop unroll(full)") for (int g = 0; g < 2; ++g) {
            const int j = u0 + g * 4 + fn / 4;
            const uint e = j < U ? ids[j] : 0u;
            const int bid = int(e >> 8);
            lim[0][g] = (j < U && oka && (e & 1u) != 0u) ? (bid == na ? pa - bid * 4 : 3) : -1;
            lim[1][g] = (j < U && okb && (e & 2u) != 0u) ? (bid == nbk ? pb - bid * 4 : 3) : -1;
        }
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i++) s[i] = (i & 3) <= lim[(i & 4) ? 1 : 0][i >> 3] ? s[i] * sc : -INFINITY;
        float x0 = -INFINITY, x1 = -INFINITY;
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i++) {if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]);}
        x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
        x1 = max(x1, simd_shuffle_xor(x1, 1)); x1 = max(x1, simd_shuffle_xor(x1, 8));
        const float n0 = max(m0, x0), n1 = max(m1, x1);
        const float f0 = x0 == -INFINITY ? 1.0f : fast::exp(m0 - n0), f1 = x1 == -INFINITY ? 1.0f : fast::exp(m1 - n1);
        float y0 = 0.0f, y1 = 0.0f;
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i++) {
            const float p = s[i] == -INFINITY ? 0.0f : fast::exp(s[i] - ((i & 4) ? n1 : n0));
            pa_t[i] = bfloat(p);
            if (i & 4) y1 += p; else y0 += p;
        }
        y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
        y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 8);
        if (x0 != -INFINITY) {l0 = l0 * f0 + y0; m0 = n0;}
        if (x1 != -INFINITY) {l1 = l1 * f1 + y1; m1 = n1;}
        _Pragma("clang loop unroll(full)") for (int g = 0; g < NC / 2; ++g) {
            uint4 w[4];
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
                if (VPF) w[j] = vw[g][j];
                else if (KV_I8) {
                    if (kv[j]) {
                        const uint2 q8 = *(const device uint2*)(vr8[j] + dbase + g * 32);
                        const float sc_v = float(((const device half*)(vr8[j] + 256u))[dh * (NC / 2) + g]);
                        const bfloat4 lo = bfloat4(float4(as_type<char4>(q8.x)) * sc_v);
                        const bfloat4 hi = bfloat4(float4(as_type<char4>(q8.y)) * sc_v);
                        w[j] = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
                    } else {
                        w[j] = uint4(0u);
                    }
                } else {
                    w[j] = kv[j] ? vp[j][g * 4] : uint4(0u);
                }
            }
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) co[i] = o[g * 16 + i] * ((i & 4) ? f1 : f0);
            _Pragma("clang loop unroll(full)") for (int c = 0; c < 2; ++c)
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
                    const bfloat4 vv = as_type<bfloat4>(c ? w[j].zw : w[j].xy);
                    _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) vb_t[(j >> 1) * 16 + c * 8 + (j & 1) * 4 + i] = vv[i];
                }
            opV.run(pa_t, vb_t, co);
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) o[g * 16 + i] = co[i];
        }
    }
    const float ia = l0 > 0.0f ? 1.0f / l0 : 0.0f, ib = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    _Pragma("clang loop unroll(full)") for (int hh = 0; hh < 2; ++hh) {
        const int r = hh ? rb : ra;
        if (r >= M) continue;
        const float f = hh ? ib : ia;
        const size_t prow = ((size_t(rs) * uint(KVH) + size_t(kh)) * uint(M) + size_t(r)) * 8u + size_t(fm);
#if SPLIT_R
        if (dh == 0 && (lane & 9u) == 0u) {
            STATS[prow * 2u] = hh ? m1 : m0;
            STATS[prow * 2u + 1u] = hh ? l1 : l0;
        }
#endif
        const size_t row_at = (SPLIT_R ? prow
                               : (OUT_LAYOUT == 1 ? ((size_t(kh) * uint(M) + size_t(r)) * 8u + size_t(fm))
                                                  : (size_t(kh * 8 + fm) * uint(M) + size_t(r)))) * 256u + dbase;
        _Pragma("clang loop unroll(full)") for (int c = 0; c < NC; ++c) {
            const float4 val = float4(o[c * 8 + hh * 4], o[c * 8 + hh * 4 + 1], o[c * 8 + hh * 4 + 2], o[c * 8 + hh * 4 + 3]) * f;
            const int at = (c >> 1) * 32 + (c & 1) * 4;
            if (SPLIT_R) *(device float4*)((device float*)O + row_at + at) = val;
            else if (O_F16) *(device half4*)((device half*)O + row_at + at) = half4(val);
            else *(device float4*)((device float*)O + row_at + at) = val;
        }
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel(
        "tqllm_qsa_pf_attend_pair", {"Q", "K", "V", "IDS", "CNT", "P", "SC"}, {"O"}, std::string("#define SPLIT_R 0\n") + kBody, header);
    static auto kernel_r = mx::fast::metal_kernel(
        "tqllm_qsa_pf_attend_pair_r", {"Q", "K", "V", "IDS", "CNT", "P", "SC"}, {"O", "STATS"}, std::string("#define SPLIT_R 1\n") + kBody, header);
    static auto reduce = mx::fast::metal_kernel(
        "tqllm_qsa_pf_attend_pair_rd", {"PART", "STATS", "P"}, {"O"}, R"METAL(
    // one thread per 4 output columns of a (row, head): merge the ranges' normalised partials by their (max, sum)
    const uint tid = thread_position_in_threadgroup.x;
    const int M = P[0], KVH = P[1], NR = P[2];
    const int row = int(threadgroup_position_in_grid.x) * 4 + int(tid >> 6);
    if (row >= M) return;
    const int head = int(threadgroup_position_in_grid.y), kh = head / 8, hl = head & 7;
    const int d4 = int(tid & 63u);
    float m_max = -INFINITY;
    for (int r = 0; r < NR; ++r) {
        const size_t si = (((size_t(r) * uint(KVH) + size_t(kh)) * uint(M) + size_t(row)) * 8u + size_t(hl)) * 2u;
        if (STATS[si + 1u] > 0.0f) m_max = max(m_max, STATS[si]);
    }
    float l_tot = 0.0f;
    float4 acc = float4(0.0f);
    for (int r = 0; r < NR; ++r) {
        const size_t pr = ((size_t(r) * uint(KVH) + size_t(kh)) * uint(M) + size_t(row)) * 8u + size_t(hl);
        const float l = STATS[pr * 2u + 1u];
        if (!(l > 0.0f)) continue;
        const float w = l * fast::exp(STATS[pr * 2u] - m_max);
        l_tot += w;
        acc += ((const device float4*)PART)[pr * 64u + size_t(d4)] * w;
    }
    acc *= l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
    const size_t oi = OUT_LAYOUT == 1 ? (((size_t(kh) * uint(M) + size_t(row)) * 8u + size_t(hl)) * 64u + size_t(d4))
                                      : ((size_t(head) * uint(M) + size_t(row)) * 64u + size_t(d4));
    if (O_F16 == 1) ((device half4*)O)[oi] = half4(acc);
    else ((device float4*)O)[oi] = acc;
)METAL");
    const mx::Shape out_shape = out_layout == 1 ? mx::Shape{1, kvh, m, gqa, dim} : mx::Shape{1, heads, m, dim};
    const int nr = std::max(1, nranges), rb = (need / kQsaBlock + nr) / nr;
    const int nsg = variant > 0 ? variant / 10 : 4, vpf = variant > 0 ? variant % 10 : 0;  // variant: NSG * 10 + VPF
    if (nsg != 2 && nsg != 4) throw std::invalid_argument("qsa_pf_attend_pair: 2 or 4 simdgroups");
    const std::vector<int32_t> p = {m, mp, start, ids.shape(1), cap, need, T, rb, kvh};
    std::vector<mx::array> in = {tqllm::mlx_backend::contig_rc(q5), tqllm::mlx_backend::contig_rc(k), tqllm::mlx_backend::contig_rc(v),
                                 ids, cnt, mx::array(p.data(), {9}, mx::int32), mx::array(scale)};
    if (nr == 1)
        return kernel(in, {out_shape}, {out_f16 ? mx::float16 : mx::float32}, {T * 32 * nsg, kvh, 1}, {32 * nsg, 1, 1},
                      {{"O_F16", int(out_f16)}, {"OUT_LAYOUT", out_layout}, {"NSG", nsg}, {"VPF", vpf & 1}, {"KPF", vpf >> 1}, {"KV_I8", int(kv_i8)}},
                      std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    auto part = kernel_r(in, {{nr, kvh, m, gqa, dim}, {nr, kvh, m, gqa, 2}}, {mx::float32, mx::float32}, {T * 32 * nsg, kvh * nr, 1}, {32 * nsg, 1, 1},
                         {{"O_F16", 0}, {"OUT_LAYOUT", 0}, {"NSG", nsg}, {"VPF", vpf & 1}, {"KPF", vpf >> 1}, {"KV_I8", int(kv_i8)}},
                         std::nullopt, false, mx::Device(mx::Device::gpu));
    const std::vector<int32_t> rp = {m, kvh, nr};
    return reduce({part[0], part[1], mx::array(rp.data(), {3}, mx::int32)}, {out_shape}, {out_f16 ? mx::float16 : mx::float32},
                  {((m + 3) / 4) * 256, heads, 1}, {256, 1, 1}, {{"O_F16", int(out_f16)}, {"OUT_LAYOUT", out_layout}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// attention of rows start .. start + m - 1 over their picked blocks and own partial blocks: q16 [1, heads, T * 16, 256]
// FP16, k / v the BF16 cache [1, kvh, cap, 256] holding at least `need` keys, bm [>= m, W], ids / cnt from qsa_pf_union
// (16-row int32); returns [1, heads, m, 256] FP32 (or FP16 when out_f16 = true). splits <= 0 selects Split-K automatically.
inline mlx::core::array qsa_pf_attend(const mlx::core::array& q16, const mlx::core::array& k, const mlx::core::array& v,
                                      const mlx::core::array& bm, const mlx::core::array& ids, const mlx::core::array& cnt,
                                      float scale, int need, int start, int m, int probe = 0, bool out_f16 = false,
                                      int splits = 0) {
    namespace mx = mlx::core;
    const int kvh = k.shape(1);
    const int heads = q16.shape(1), mp = q16.shape(2), dim = q16.shape(3), cap = k.shape(2);
    const int T = mp / 16, gqa = heads / kvh;
    if (dim != 256 || mp % 16 || heads % kvh || gqa > 8 || k.dtype() != mx::bfloat16 || v.shape() != k.shape() ||
        v.dtype() != mx::bfloat16 || need > cap || q16.dtype() != mx::float16)
        throw std::invalid_argument("qsa_pf_attend: FP16 queries in 16-row tiles, head dim 256, BF16 cache");
    const int use_splits = std::min(16, splits > 0 ? splits
        : ((probe != 0 || !m5_matrix_unit() || need < 2048 || T * kvh > 64) ? 1
           : (need >= 16384 ? 8 : 4)));
    static const std::string header = R"METAL(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)METAL";
    // two simdgroups per query head over its 16 rows, one per half of the head dim (64 FP32 accumulators a thread):
    // each takes the score product over its 128 dims, the halves meet in threadgroup memory (lower + upper, the same
    // sum in both), both run the same online softmax and each multiplies P into its 128 output columns. Operand
    // fragments load straight from device memory: Q from the tile, K / V rows gathered by block id (the 8 heads of a
    // KV head share them through the cache).
    static const char* kBody = R"METAL(
    using namespace mpp::tensor_ops;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int M = P[0], MP = P[1], START = P[2], W = P[3], CAP = P[4], NEED = P[5], GQA = P[6];
#if SPLIT_K
    const int SPLITS = P[7], T_CNT = P[8], KVH = P[9];
    const int t = T_CNT - 1 - int(threadgroup_position_in_grid.x);
    const int ykv = int(threadgroup_position_in_grid.y);
    const int sp = ykv / KVH, kh = ykv % KVH;
#else
    const int t = (MP / 16) - 1 - int(threadgroup_position_in_grid.x), kh = int(threadgroup_position_in_grid.y);
#endif
    const int NB = NEED / 4;
    const int hl = int(sg >> 1), dh = int(sg & 1u);
    const int head = kh * GQA + hl;
    const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = ((((lane >> 2) & 2) | (lane & 1)) * 4);
    const int ra = t * 16 + fm, rb = ra + 8;
    const int pa = START + ra, pb = START + rb;
    const int na = (pa + 1) / 4, nbk = (pb + 1) / 4;
    const bool oka = ra < M, okb = rb < M;
    const float sc = SC;
    threadgroup float xs[8 * 512];  // [head pair][lane][16]
    const int U = CNT[t];
#if SPLIT_K
    const int ng = (U + 7) / 8;
    const int step = U > 0 ? ((ng + SPLITS - 1) / SPLITS) * 8 : 0;
    const int u_begin = sp * step;
    if (step == 0 || u_begin >= U) return;
    const int u_end = min(U, u_begin + step);
#else
    const int u_begin = 0, u_end = U;
#endif
    threadgroup float* xme = xs + hl * 512 + lane * 16;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> opS;
    matmul2d<descv, execution_simdgroup> opV;
    auto ca = opS.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto cb = opS.template get_right_input_cooperative_tensor<half, bfloat, float>();
    auto cs = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    auto pa_t = opV.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto vb_t = opV.template get_right_input_cooperative_tensor<half, bfloat, float>();
    auto co = opV.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa_t)>, metal::remove_addrspace_t<decltype(vb_t)>, float>();
    float o[4][16];
    _Pragma("clang loop unroll(full)") for (int d = 0; d < 4; ++d) _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) o[d][i] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const device int* ids = IDS + size_t(t) * size_t(W) * 32;
    const device uint* bma = BM + size_t(ra) * W;
    const device uint* bmb = BM + size_t(rb) * W;
    const device half* q0 = (const device half*)Q + (size_t(head) * MP + size_t(ra)) * 256 + dh * 128 + fn;
    const device half* q1 = q0 + 8 * 256;
    const uint2 zero2 = uint2(0u, 0u);
    for (int u0 = u_begin; u0 < u_end; u0 += 8) {
        // this thread's key rows: fm, fm + 8, 16 + fm, 24 + fm of the step's 32 keys, at its half of the dims
        const device uint2* kp[4];
        const device uint2* vp[4];
        bool kv[4];
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
            const int slot = u0 + j * 2 + (fm >> 2);
            int key = slot < u_end ? ids[slot] * 4 + (fm & 3) : NEED;
            kv[j] = key < NEED;
            key = kv[j] ? key : 0;
            const size_t off = (size_t(kh) * CAP + size_t(key)) * 256 + dh * 128 + fn;
            kp[j] = (const device uint2*)(K + off);
            vp[j] = (const device uint2*)(V + off);
        }
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) cs[i] = 0.0f;
        _Pragma("clang loop unroll(full)") for (int id = 0; id < 8; ++id) {
            const half4 x0 = *(const device half4*)(q0 + id * 16), x1 = *(const device half4*)(q1 + id * 16);
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {ca[i] = x0[i]; ca[4 + i] = x1[i];}
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
                const bfloat4 kk = as_type<bfloat4>(kv[j] ? kp[j][id * 4] : zero2);
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) cb[j * 4 + i] = kk[i];
            }
            opS.run(ca, cb, cs);
        }
        float s[16];
        if (PROBE == 3) {
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) s[i] = cs[i];
        } else {
        if (dh == 1) _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) xme[i] = cs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (dh == 0) _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) {s[i] = cs[i] + xme[i]; xme[i] = s[i];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (dh == 1) _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) s[i] = xme[i];
        }
        int lim[2][2];
        _Pragma("clang loop unroll(full)") for (int g = 0; g < 2; ++g) {
            const int j = u0 + g * 4 + fn / 4;
            const int bid = j < u_end ? ids[j] : -1;
            const bool pa_ = bid >= 0 && bid < NB && oka && ((bma[bid >> 5] >> (bid & 31)) & 1u) != 0u;
            const bool pb_ = bid >= 0 && bid < NB && okb && ((bmb[bid >> 5] >> (bid & 31)) & 1u) != 0u;
            lim[0][g] = (oka && bid == na) ? pa - bid * 4 : (pa_ ? 3 : -1);
            lim[1][g] = (okb && bid == nbk) ? pb - bid * 4 : (pb_ ? 3 : -1);
        }
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i++) s[i] = (i & 3) <= lim[(i & 4) ? 1 : 0][i >> 3] ? s[i] * sc : -INFINITY;
        float x0 = -INFINITY, x1 = -INFINITY;
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i++) {if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]);}
        x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
        x1 = max(x1, simd_shuffle_xor(x1, 1)); x1 = max(x1, simd_shuffle_xor(x1, 8));
        const float n0 = max(m0, x0), n1 = max(m1, x1);
        const float f0 = x0 == -INFINITY ? 1.0f : fast::exp(m0 - n0), f1 = x1 == -INFINITY ? 1.0f : fast::exp(m1 - n1);
        half pp[16];
        float y0 = 0.0f, y1 = 0.0f;
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i++) {
            const float p = s[i] == -INFINITY ? 0.0f : fast::exp(s[i] - ((i & 4) ? n1 : n0));
            pp[i] = half(p);
            if (i & 4) y1 += p; else y0 += p;
        }
        y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
        y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 8);
        if (x0 != -INFINITY) {l0 = l0 * f0 + y0; m0 = n0;}
        if (x1 != -INFINITY) {l1 = l1 * f1 + y1; m1 = n1;}
        _Pragma("clang loop unroll(full)") for (int d = 0; d < 4; ++d) _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; i++) o[d][i] *= (i & 4) ? f1 : f0;
        // O[:, its 32 d .. 32 d + 31] += P[:, keys 0-15] V[keys 0-15] + P[:, keys 16-31] V[keys 16-31]
        if (PROBE != 2) _Pragma("clang loop unroll(full)") for (int d = 0; d < 4; ++d) {
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) co[i] = o[d][i];
            _Pragma("clang loop unroll(full)") for (int h = 0; h < 2; ++h) {
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; ++i) pa_t[i] = pp[h * 8 + i];
                const bool k0 = kv[2 * h], k1 = kv[2 * h + 1];
                const bfloat4 a0 = as_type<bfloat4>(k0 ? vp[2 * h][d * 8] : zero2), a1 = as_type<bfloat4>(k1 ? vp[2 * h + 1][d * 8] : zero2);
                const bfloat4 c0 = as_type<bfloat4>(k0 ? vp[2 * h][d * 8 + 4] : zero2), c1 = as_type<bfloat4>(k1 ? vp[2 * h + 1][d * 8 + 4] : zero2);
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {vb_t[i] = a0[i]; vb_t[4 + i] = a1[i]; vb_t[8 + i] = c0[i]; vb_t[12 + i] = c1[i];}
                opV.run(pa_t, vb_t, co);
            }
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 16; ++i) o[d][i] = co[i];
        }
    }
    const float ia = l0 > 0.0f ? 1.0f / l0 : 0.0f, ib = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#if SPLIT_K
    const size_t sp_head = (size_t(sp) * uint(KVH * GQA) + size_t(head)) * size_t(M);
    if (dh == 0 && (lane & 9u) == 0u) {
        if (ra < M) {
            const size_t si = (sp_head + size_t(ra)) * 2u;
            STATS[si] = m0;
            STATS[si + 1u] = l0;
        }
        if (rb < M) {
            const size_t si = (sp_head + size_t(rb)) * 2u;
            STATS[si] = m1;
            STATS[si + 1u] = l1;
        }
    }
    _Pragma("clang loop unroll(full)") for (int d = 0; d < 4; ++d) {
        _Pragma("clang loop unroll(full)") for (int hh = 0; hh < 2; ++hh) {
            const int r = hh ? rb : ra;
            if (r >= M) continue;
            const float f = hh ? ib : ia;
            device float* dst = PARTIALS + (sp_head + size_t(r)) * 256u + dh * 128 + d * 32 + fn;
            *(device float4*)dst = float4(o[d][hh * 4], o[d][hh * 4 + 1], o[d][hh * 4 + 2], o[d][hh * 4 + 3]) * f;
            *(device float4*)(dst + 16) = float4(o[d][8 + hh * 4], o[d][9 + hh * 4], o[d][10 + hh * 4], o[d][11 + hh * 4]) * f;
        }
    }
#else
    _Pragma("clang loop unroll(full)") for (int d = 0; d < 4; ++d) {
        _Pragma("clang loop unroll(full)") for (int hh = 0; hh < 2; ++hh) {
            const int r = hh ? rb : ra;
            if (r >= M) continue;
            const float f = hh ? ib : ia;
            if (O_F16) {
                device half* dst = (device half*)O + (size_t(head) * M + size_t(r)) * 256 + dh * 128 + d * 32 + fn;
                *(device half4*)dst = half4(float4(o[d][hh * 4], o[d][hh * 4 + 1], o[d][hh * 4 + 2], o[d][hh * 4 + 3]) * f);
                *(device half4*)(dst + 16) = half4(float4(o[d][8 + hh * 4], o[d][9 + hh * 4], o[d][10 + hh * 4], o[d][11 + hh * 4]) * f);
            } else {
                device float* dst = (device float*)O + (size_t(head) * M + size_t(r)) * 256 + dh * 128 + d * 32 + fn;
                *(device float4*)dst = float4(o[d][hh * 4], o[d][hh * 4 + 1], o[d][hh * 4 + 2], o[d][hh * 4 + 3]) * f;
                *(device float4*)(dst + 16) = float4(o[d][8 + hh * 4], o[d][9 + hh * 4], o[d][10 + hh * 4], o[d][11 + hh * 4]) * f;
            }
        }
    }
#endif
)METAL";
    if (use_splits <= 1) {
        static auto kernel = mx::fast::metal_kernel(
            "tqllm_qsa_pf_attend", {"Q", "K", "V", "BM", "IDS", "CNT", "P", "SC"}, {"O"},
            std::string("#define SPLIT_K 0\n") + kBody, header);
        const std::vector<int32_t> p = {m, mp, start, bm.shape(1), cap, need, gqa};
        return kernel({q16, k, v, bm, ids, cnt, mx::array(p.data(), {7}, mx::int32), mx::array(scale)},
                      {{1, heads, m, dim}}, {out_f16 ? mx::float16 : mx::float32}, {T * 64 * gqa, kvh, 1}, {64 * gqa, 1, 1},
                      {{"PROBE", probe}, {"O_F16", int(out_f16)}},
                      std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto split_kernel = mx::fast::metal_kernel(
        "tqllm_qsa_pf_attend_split", {"Q", "K", "V", "BM", "IDS", "CNT", "P", "SC"}, {"PARTIALS", "STATS"},
        std::string("#define SPLIT_K 1\n") + kBody, header);
    static auto reduce_kernel = mx::fast::metal_kernel(
        "tqllm_qsa_pf_attend_reduce", {"PARTIALS", "STATS", "CNT", "P"}, {"O"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const int M = P[0], H = P[1], SPLITS = P[2];
    const int row = int(threadgroup_position_in_grid.x) * 4 + int(tid >> 6);
    if (row >= M) return;
    const int head = int(threadgroup_position_in_grid.y);
    const int d4 = int(tid & 63u);
    const int U = CNT[row >> 4];
    const int ng = (U + 7) / 8;
    const int step = U > 0 ? ((ng + SPLITS - 1) / SPLITS) * 8 : 0;
    float ms[16], ls[16];
    float m_max = -INFINITY;
    int active = 0;
    if (step > 0) {
        for (int s = 0; s < SPLITS; ++s) {
            if (s * step >= U) break;
            const size_t si = ((size_t(s) * uint(H) + size_t(head)) * size_t(M) + size_t(row)) * 2u;
            const float m_s = STATS[si];
            const float l_s = STATS[si + 1u];
            ms[s] = m_s;
            ls[s] = l_s;
            if (l_s > 0.0f) m_max = max(m_max, m_s);
            active = s + 1;
        }
    }
    float ws[16];
    float l_tot = 0.0f;
    for (int s = 0; s < active; ++s) {
        const float w = ls[s] > 0.0f ? (ls[s] * fast::exp(ms[s] - m_max)) : 0.0f;
        ws[s] = w;
        l_tot += w;
    }
    const float inv_l = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
    float4 acc = float4(0.0f);
    for (int s = 0; s < active; ++s) {
        if (ws[s] == 0.0f) continue;
        const size_t pi = ((size_t(s) * uint(H) + size_t(head)) * size_t(M) + size_t(row)) * 64u + size_t(d4);
        acc += ((const device float4*)PARTIALS)[pi] * (ws[s] * inv_l);
    }
    const size_t oi = (size_t(head) * size_t(M) + size_t(row)) * 64u + size_t(d4);
    if (O_F16) ((device half4*)O)[oi] = half4(acc);
    else ((device float4*)O)[oi] = acc;
)METAL");
    const std::vector<int32_t> p = {m, mp, start, bm.shape(1), cap, need, gqa, use_splits, T, kvh};
    auto sp = split_kernel({q16, k, v, bm, ids, cnt, mx::array(p.data(), {10}, mx::int32), mx::array(scale)},
                           {{use_splits, heads, m, dim}, {use_splits, heads, m, 2}},
                           {mx::float32, mx::float32},
                           {T * 64 * gqa, use_splits * kvh, 1}, {64 * gqa, 1, 1},
                           {{"PROBE", probe}},
                           std::nullopt, false, mx::Device(mx::Device::gpu));
    const std::vector<int32_t> rp = {m, heads, use_splits};
    return reduce_kernel({std::move(sp[0]), std::move(sp[1]), cnt, mx::array(rp.data(), {3}, mx::int32)},
                         {{1, heads, m, dim}}, {out_f16 ? mx::float16 : mx::float32},
                         {((m + 3) / 4) * 256, heads, 1}, {256, 1, 1},
                         {{"O_F16", int(out_f16)}},
                         std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// the selection bitmaps of rows start .. start + m - 1 in 16-row tiles ([ceil(m / 16) * 16, W]), scores in row groups
// that keep the score buffer near 64 MB
inline mlx::core::array qsa_pf_bitmaps(const QsaRows& qrows, int start, int m, int nb, int W, bool f16_sc = false) {
    namespace mx = mlx::core;
    const int mp = (m + 15) / 16 * 16;
    const bool use_nax = m5_matrix_unit();
    const int nbp = use_nax ? ((nb + 63) / 64 * 64) : ((nb + 127) / 128 * 128);
    // F16 scores use 2 bytes/value vs 4 for F32, so double the group budget (128 MB) -> fewer groups -> fewer concatenates
    // F32 scores always; with f16_sc use 128 MB group budget (halves group count -> fewer mx::concatenate)
    const int group = std::max(16, std::min(mp, (int(((f16_sc && use_nax ? 128ll : 64ll) << 20) / (4ll * nbp)) / 16) * 16));
    auto qi = mx::slice(qrows.q, {0, 0, 0}, {m, kQsaHeads, kQsaDim});
    if (use_nax) {
        std::vector<mx::array> parts;
        for (int r0 = 0; r0 < m; r0 += group) {
            const int r1 = std::min(m, r0 + group);
            auto sc = qsa_pf_scores_nax(mx::slice(qi, {r0, 0, 0}, {r1, kQsaHeads, kQsaDim}), qrows.blocks, nb, start + r0);
            parts.push_back(qsa_pf_select(sc, start + r0, r1 - r0, nb, W));
        }
        auto bm = parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
        if (mp > m) bm = mx::concatenate({bm, mx::zeros({mp - m, W}, mx::uint32)}, 0);
        return bm;
    }
    if (mp > m) qi = mx::pad(qi, {{0, mp - m}, {0, 0}, {0, 0}});
    auto bk = qsa_pf_pack_blocks(qrows.blocks, nb);
    std::vector<mx::array> parts;
    for (int r0 = 0; r0 < mp; r0 += group) {
        const int r1 = std::min(mp, r0 + group);
        auto sc = qsa_pf_scores_packed(mx::slice(qi, {r0, 0, 0}, {r1, kQsaHeads, kQsaDim}), bk, nbp, start + r0);
        parts.push_back(qsa_pf_select(sc, start + r0, std::max(0, std::min(m, r1) - r0), nb, W));
    }
    return parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
}

// TQLLM_DEBUG=qsaref: prefill runs the MLX-op reference (prefill_attention_qsa_ref) instead of these kernels
inline bool qsa_pf_reference_on() {
    static const bool on = tqllm::debug_on("qsaref");
    return on;
}
// TQLLM_DEBUG=qsa_pf_f16sc: use F16 scores in qsa_pf_bitmaps (halves scores buffer, eliminates concatenates)
inline bool qsa_pf_f16sc_on() {
    static const bool on = tqllm::debug_on("qsa_pf_f16sc");
    return on;
}
// TQLLM_DEBUG=qsa_pf_time: print per-stage times (scores/select, union8, attend_coop8, CNT stats) on stderr
inline bool qsa_pf_time_on() {
    static const bool on = tqllm::debug_on("qsa_pf_time");
    return on;
}
// TQLLM_DEBUG=qsa_pf_exact_from:N: under --exact on, QSA prefill from need > N keys instead of 16384 (dense SDPA below)
inline int qsa_pf_exact_from() {
    static const int n = [] { const auto* v = tqllm::debug_value("qsa_pf_exact_from"); return v ? std::atoi(v->c_str()) : 16384; }();
    return n;
}
// 2-row tile attention (qsa_pf_attend_pair) at need > 2048 by default; TQLLM_DEBUG=qsa_pf_coop8: the old 8-row coop8
// (need > 16384) and 16-row tile kernels
inline bool qsa_pf_pair_on() {
    static const bool on = !tqllm::debug_on("qsa_pf_coop8");
    return on;
}

inline mlx::core::array prefill_attention_qsa_kernels(const mlx::core::array& q, const mlx::core::array& k,
                                                      const mlx::core::array& v, float scale, int need, const QsaRows& qrows,
                                                      int start, bool out_f16 = false, int out_layout = 0,
                                                      bool reduced_precision = false) {
    namespace mx = mlx::core;
    const int m = qrows.q.shape(0), mp = (m + 15) / 16 * 16;
    const int kvh = k.shape(1), heads = q.ndim() == 5 ? (kvh * q.shape(3)) : q.shape(1);
    const int nb = need / kQsaBlock, W = nb / 32 + 1;
    const bool use_f16sc = qsa_pf_f16sc_on();
    double bm_ms = 0.0;
    if (qsa_pf_time_on()) {
        mx::eval(qrows.q, qrows.blocks, q, k, v);
        const auto tb = std::chrono::steady_clock::now();
        mx::eval(qsa_pf_bitmaps(qrows, start, m, nb, W, use_f16sc));
        bm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
    }
    auto bm = qsa_pf_bitmaps(qrows, start, m, nb, W, use_f16sc);
    if (m5_matrix_unit() && heads == kvh * 8 &&
        (q.ndim() == 5 ? (q.shape(4) == 256) : (q.shape(3) == 256 && need > 16384))) {
        const bool pair = qsa_pf_pair_on() && q.ndim() == 5 && q.dtype() == mx::bfloat16;
        if (qsa_pf_time_on()) {
            using clk = std::chrono::steady_clock;
            mx::eval(bm); auto t0 = clk::now();
            if (const auto* dp = tqllm::debug_value("qsa_pf_dump"); dp && need >= 8192) {  // bitmaps for qsa microbench
                static int ndump = 0;
                if (ndump < 48) {
                    const std::string f = *dp + "_" + std::to_string(ndump++) + ".bin";
                    if (FILE* fp = std::fopen(f.c_str(), "wb")) {
                        const int32_t hdr[5] = {start, m, nb, W, need};
                        std::fwrite(hdr, 4, 5, fp);
                        std::fwrite(bm.data<uint32_t>(), 4, size_t(m) * size_t(W), fp);
                        std::fclose(fp);
                    }
                }
            }
            auto un8 = pair ? qsa_pf_union_r(bm, start, m, 2) : qsa_pf_union_8(bm, start, m);
            mx::eval(un8[0], un8[1]); auto t1 = clk::now();
            // CNT stats from the tile counts
            const int T8 = un8[1].shape(0);
            int cnt_sum = 0, cnt_max = 0;
            std::vector<int> cnts(T8, 0);
            for (int i = 0; i < T8; ++i) { cnts[size_t(i)] = un8[1].data<int32_t>()[size_t(i)]; cnt_sum += cnts[size_t(i)]; cnt_max = std::max(cnt_max, cnts[size_t(i)]); }
            std::sort(cnts.begin(), cnts.end());
            const double cnt_mean = double(cnt_sum) / T8;
            const int cnt_p50 = cnts[size_t(T8 / 2)], cnt_p90 = cnts[size_t(T8 * 9 / 10)];
            auto att = pair ? qsa_pf_attend_pair(q, k, v, un8[0], un8[1], scale, need, start, m, out_f16, out_layout)
                            : qsa_pf_attend_coop8(q, k, v, un8[0], un8[1], scale, need, start, m, out_f16, out_layout, reduced_precision, -1, 8);
            mx::eval(att); auto t2 = clk::now();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::fprintf(stderr, "QSA_PF_STAGE need=%d m=%d f16sc=%d pair=%d bitmaps=%.2f union=%.2f attend=%.2f ms cnt mean=%.0f p50=%d p90=%d max=%d of %d\n",
                         need, m, int(use_f16sc), int(pair), bm_ms, ms(t0,t1), ms(t1,t2), cnt_mean, cnt_p50, cnt_p90, cnt_max, nb);
            return att;
        }
        if (pair) {
            auto un2 = qsa_pf_union_r(bm, start, m, 2);
            return qsa_pf_attend_pair(q, k, v, un2[0], un2[1], scale, need, start, m, out_f16, out_layout);
        }
        auto un8 = qsa_pf_union_8(bm, start, m);
        return qsa_pf_attend_coop8(q, k, v, un8[0], un8[1], scale, need, start, m, out_f16, out_layout,
                                   reduced_precision, -1, 8);
    }
    auto un = qsa_pf_union(bm, start, m);
    auto q16 = q.dtype() == mx::float16 ? q : mx::astype(q, mx::float16);
    if (q16.ndim() == 5) {
        const int gqa = q16.shape(3), qdim = q16.shape(4);
        if (q16.shape(2) > m) q16 = mx::slice(q16, {0, 0, 0, 0, 0}, {1, kvh, m, gqa, qdim});
        q16 = mx::reshape(mx::transpose(q16, {0, 1, 3, 2, 4}), {1, heads, q16.shape(2), qdim});
    }
    if (mp > q16.shape(2)) q16 = mx::pad(q16, {{0, 0}, {0, 0}, {0, mp - q16.shape(2)}, {0, 0}});
    auto out = qsa_pf_attend(tqllm::mlx_backend::contig_rc(q16), k, v, bm, un[0], un[1], scale, need, start, m, 0, out_f16);
    if (out_layout == 1) {
        const int gqa = heads / kvh, odim = out.shape(3);
        out = tqllm::mlx_backend::contig_rc(mx::transpose(mx::reshape(out, {1, kvh, gqa, m, odim}), {0, 1, 3, 2, 4}));
    }
    if (out_f16) return out.dtype() == mx::float16 ? out : mx::astype(out, mx::float16);
    return q.dtype() == mx::float32 ? out : mx::astype(out, q.dtype());
}

// compile the prefill QSA kernels at load (the MPP attention compile is seconds)
inline void warm_qsa_prefill_kernels(int heads, int kvheads) {
    namespace mx = mlx::core;
    if (heads % kvheads || heads / kvheads > 8) return;
    const int need = 2100, m = 20;
    auto q = mx::random::normal({1, heads, m, 256});
    auto k = mx::astype(mx::random::normal({1, kvheads, 2112, 256}), mx::bfloat16);
    const QsaRows qr{mx::random::normal({m, kQsaHeads, kQsaDim}), mx::random::normal({2112 / kQsaBlock, kQsaDim})};
    mx::eval(prefill_attention_qsa_kernels(q, k, k, 0.0625f, need, qr, need - m));
    auto q16 = mx::zeros({1, heads, 32, 256}, mx::float16);
    auto bm = qsa_pf_bitmaps(qr, need - m, m, need / kQsaBlock, need / kQsaBlock / 32 + 1);
    auto un = qsa_pf_union(bm, need - m, m);
    mx::eval(qsa_pf_attend(q16, k, k, bm, un[0], un[1], 0.0625f, need, need - m, m, 0, false, 1));
    if (m5_matrix_unit()) {
        mx::eval(qsa_pf_attend(q16, k, k, bm, un[0], un[1], 0.0625f, need, need - m, m, 0, true, 1));
        if (heads / kvheads == 8) {
            auto q5 = mx::zeros({1, kvheads, 24, 8, 256}, mx::bfloat16);
            auto un8 = qsa_pf_union_8(bm, need - m, m);
            mx::eval(qsa_pf_attend_coop8(q5, k, k, un8[0], un8[1], 0.0625f, need, need - m, m, true, 1, false, 1, 8));
            mx::eval(qsa_pf_attend_coop8(q5, k, k, un8[0], un8[1], 0.0625f, need, need - m, m, true, 1, false, 2, 8));
        }
    }
}
}  // namespace tqllm::mlx_backend
