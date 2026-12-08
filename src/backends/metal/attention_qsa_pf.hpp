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
    return mx::contiguous(mx::transpose(bk));  // [128, nbp]: fragments load rows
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
    return kernel({mx::contiguous(mx::astype(qi, mx::float32)), bk, mx::array(p, {2}, mx::int32), mx::array(&inv, {1}, mx::float32)},
                  {{n, nbp}}, {mx::float32}, {nbp, n / 8, 1}, {128, 1, 1}, {},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

inline mlx::core::array qsa_pf_scores(const mlx::core::array& qi, const mlx::core::array& blocks, int nb) {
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
        uint c[16];
        for (int d = 0; d < 16; ++d) c[d] = 0u;
        for (uint b = tid; b < nc; b += 256u) {
            const uint u = as_type<uint>(S[b]);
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

// attention of rows start .. start + m - 1 over their picked blocks and own partial blocks: q16 [1, heads, T * 16, 256]
// FP16, k / v the BF16 cache [1, kvh, cap, 256] holding at least `need` keys, bm [T * 16, W], ids / cnt from
// qsa_pf_union; returns [1, heads, m, 256] FP32
inline mlx::core::array qsa_pf_attend(const mlx::core::array& q16, const mlx::core::array& k, const mlx::core::array& v,
                                      const mlx::core::array& bm, const mlx::core::array& ids, const mlx::core::array& cnt,
                                      float scale, int need, int start, int m, int probe = 0) {
    namespace mx = mlx::core;
    const int heads = q16.shape(1), mp = q16.shape(2), dim = q16.shape(3), kvh = k.shape(1), cap = k.shape(2);
    const int T = mp / 16, gqa = heads / kvh;
    if (dim != 256 || mp % 16 || heads % kvh || gqa > 8 || k.dtype() != mx::bfloat16 || v.shape() != k.shape() ||
        v.dtype() != mx::bfloat16 || need > cap || q16.dtype() != mx::float16)
        throw std::invalid_argument("qsa_pf_attend: FP16 queries in 16-row tiles, head dim 256, BF16 cache");
    static const std::string header = R"METAL(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)METAL";
    // two simdgroups per query head over its 16 rows, one per half of the head dim (64 FP32 accumulators a thread):
    // each takes the score product over its 128 dims, the halves meet in threadgroup memory (lower + upper, the same
    // sum in both), both run the same online softmax and each multiplies P into its 128 output columns. Operand
    // fragments load straight from device memory: Q from the tile, K / V rows gathered by block id (the 8 heads of a
    // KV head share them through the cache).
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_pf_attend", {"Q", "K", "V", "BM", "IDS", "CNT", "P", "SC"}, {"O"}, R"METAL(
    using namespace mpp::tensor_ops;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int t = int(threadgroup_position_in_grid.x), kh = int(threadgroup_position_in_grid.y);
    const int M = P[0], MP = P[1], START = P[2], W = P[3], CAP = P[4], NEED = P[5], GQA = P[6];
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
    const int U = CNT[t];
    const device int* ids = IDS + size_t(t) * size_t(W) * 32;
    const device uint* bma = BM + size_t(ra) * W;
    const device uint* bmb = BM + size_t(rb) * W;
    const device half* q0 = (const device half*)Q + (size_t(head) * MP + size_t(ra)) * 256 + dh * 128 + fn;
    const device half* q1 = q0 + 8 * 256;
    const uint2 zero2 = uint2(0u, 0u);
    for (int u0 = 0; u0 < U; u0 += 8) {
        // this thread's key rows: fm, fm + 8, 16 + fm, 24 + fm of the step's 32 keys, at its half of the dims
        const device uint2* kp[4];
        const device uint2* vp[4];
        bool kv[4];
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
            const int slot = u0 + j * 2 + (fm >> 2);
            int key = slot < U ? ids[slot] * 4 + (fm & 3) : NEED;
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
            const int bid = j < U ? ids[j] : -1;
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
    _Pragma("clang loop unroll(full)") for (int d = 0; d < 4; ++d) {
        _Pragma("clang loop unroll(full)") for (int hh = 0; hh < 2; ++hh) {
            const int r = hh ? rb : ra;
            if (r >= M) continue;
            const float f = hh ? ib : ia;
            device float* dst = O + (size_t(head) * M + size_t(r)) * 256 + dh * 128 + d * 32 + fn;
            *(device float4*)dst = float4(o[d][hh * 4], o[d][hh * 4 + 1], o[d][hh * 4 + 2], o[d][hh * 4 + 3]) * f;
            *(device float4*)(dst + 16) = float4(o[d][8 + hh * 4], o[d][9 + hh * 4], o[d][10 + hh * 4], o[d][11 + hh * 4]) * f;
        }
    }
)METAL", header);
    const std::vector<int32_t> p = {m, mp, start, bm.shape(1), cap, need, gqa};
    return kernel({q16, k, v, bm, ids, cnt, mx::array(p.data(), {7}, mx::int32), mx::array(scale)},
                  {{1, heads, m, dim}}, {mx::float32}, {T * 64 * gqa, kvh, 1}, {64 * gqa, 1, 1}, {{"PROBE", probe}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// the selection bitmaps of rows start .. start + m - 1 in 16-row tiles ([ceil(m / 16) * 16, W]), scores in row groups
// that keep the score buffer near 64 MB
inline mlx::core::array qsa_pf_bitmaps(const QsaRows& qrows, int start, int m, int nb, int W) {
    namespace mx = mlx::core;
    const int mp = (m + 15) / 16 * 16, nbp = (nb + 127) / 128 * 128;
    const int group = std::max(16, std::min(mp, (int((64ll << 20) / (4ll * nbp)) / 16) * 16));
    auto qi = mx::slice(qrows.q, {0, 0, 0}, {m, kQsaHeads, kQsaDim});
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

inline mlx::core::array prefill_attention_qsa_kernels(const mlx::core::array& q, const mlx::core::array& k,
                                                      const mlx::core::array& v, float scale, int need, const QsaRows& qrows,
                                                      int start) {
    namespace mx = mlx::core;
    const int m = q.shape(2), mp = (m + 15) / 16 * 16, nb = need / kQsaBlock, W = nb / 32 + 1;
    auto bm = qsa_pf_bitmaps(qrows, start, m, nb, W);
    auto un = qsa_pf_union(bm, start, m);
    auto q16 = mx::astype(q, mx::float16);
    if (mp > m) q16 = mx::pad(q16, {{0, 0}, {0, 0}, {0, mp - m}, {0, 0}});
    auto out = qsa_pf_attend(mx::contiguous(q16), k, v, bm, un[0], un[1], scale, need, start, m);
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
}
}  // namespace tqllm::mlx_backend
