#pragma once
// QSA (Qwen Sparse Attention, arXiv 2608.30320) for the BF16 decode / verify path, with the indexers of
// higa2515/Qwen3.8-27B-QSA-BF16 (trained on the frozen Qwen3.8-27B backbone, so they read any quantization of it):
// per full-attention layer a 4-head MQA indexer scores 4-token key blocks, and a row attends to its top 512 blocks
// (2,048 keys) plus its recent keys. Our variant keeps decode_attention_exact's split: blocks are chosen only among
// the keys below the row's T(x) (attention_exact.hpp), which are committed and the same for a tree row and its AR step,
// and the keys from T(x) to the row (16 to 79) stay dense in the exact loop. A row is sparse when T(x) >= `from`;
// below that it runs the dense exact kernel. Every value a row uses depends only on its own query and the committed
// cache, in a fixed order, so a tree row equals its one-token step bit for bit.
#include "matrix_unit.hpp"
#include "contig_rc.hpp"
#include "debug.hpp"
#include <cstdio>
#include <chrono>
#include "kernel_rows.hpp"
#include "threadgroup_fit.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <optional>
#include <limits>
#include <cmath>
#include <string>
#include <stdexcept>
#include <vector>

namespace tqllm::mlx_backend {
constexpr int kQsaBlock = 4, kQsaPick = 512, kQsaHeads = 4, kQsaDim = 128, kQsaRope = 64, kQsaChunks = 16, kQsaSplit = 8;
constexpr int kQsaFrom = 49152;  // default --qsa-from: below 48K keys the dense 16-row kernel reads about as much (j1887)

struct QsaLayer {
    mlx::core::array w;                           // [512 query | 128 key, hidden] FP16, one projection launch
    mlx::core::array q_norm, k_norm, block_norm;  // [128] FP32, the zero-centered scale folded (1 + w)
};

// what decode_attention_exact needs for sparse rows: the rows' indexer queries [n, 4, 128] (normed, rotated) and the
// layer's block keys [>= T / 4, 128] (pooled, normed, rotated at the block start)
struct QsaRows {
    mlx::core::array q, blocks;
    int from = kQsaFrom;  // rows with T >= from are sparse (--qsa-from)
};

// x [m, hidden] FP32 times rows o0 .. o0 + count - 1 of w [out, hidden]^T, as kQsaSplit partial sums over hidden slices:
// [kQsaSplit, m, count] (qsa_norm_rope adds them in order). A threadgroup stages its slice of up to 16 rows of x once
// (two 320-wide halves) and its 8 simdgroups take 4 outputs each; every row's dot products run in a fixed order whatever
// m is, so a verify row and its AR step get the same bits.
inline mlx::core::array qsa_project(const mlx::core::array& x, const mlx::core::array& w, int o0, int count) {
    namespace mx = mlx::core;
    const int m = x.shape(0), hidden = x.shape(1);
    if (hidden % (64 * kQsaSplit)) throw std::invalid_argument("QSA projection: hidden size must split into 64-wide slices");
    if (count % 32 == 0 && w.dtype() == mx::float16 && m5_matrix_unit()) {
        static const std::string header = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
        static auto nax = mx::fast::metal_kernel("tqllm_qsa_project_nax", {"X", "W", "P"}, {"Y"}, R"METAL(
        using namespace mpp::tensor_ops;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint ob = (threadgroup_position_in_grid.y * 4u + sg) * 32u;
        const uint split = threadgroup_position_in_grid.z % uint(SPLIT);
        const uint r0 = (threadgroup_position_in_grid.z / uint(SPLIT)) * 16u;
        const int M = P[0], O0 = P[1], N = P[2];
        if (int(ob) >= N) return;
        constexpr int SLICE = H / SPLIT;
        const int k0 = int(split) * SLICE;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)X + size_t(r0) * uint(H), dextents<int32_t, 2>(H, 16));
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
            const uint r = r0 + uint(idx[1]), c = ob + uint(idx[0]);
            if (r < uint(M) && c < uint(N))
                Y[(size_t(split) * uint(M) + r) * uint(N) + c] = acc[i];
        }
)METAL", header);
        const int mpad = ((m + 15) / 16) * 16;
        auto x16 = x.dtype() == mx::float16 ? x : mx::astype(x, mx::float16);
        if (m < mpad) x16 = mx::concatenate({x16, mx::zeros({mpad - m, hidden}, mx::float16)}, 0);
        const std::vector<int32_t> p = {m, o0, count};
        return nax({tqllm::mlx_backend::contig_rc(x16), w, mx::array(p.data(), {3}, mx::int32)}, {{kQsaSplit, m, count}},
                   {mx::float32}, {128, (count + 127) / 128, (mpad / 16) * kQsaSplit}, {128, 1, 1},
                   {{"H", hidden}, {"SPLIT", kQsaSplit}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    }
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_project", {"X", "W", "P"}, {"Y"}, R"METAL(
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
    const uint split = threadgroup_position_in_grid.z % uint(SPLIT), r0 = threadgroup_position_in_grid.z / uint(SPLIT) * 16u;
    const int M = P[0], O0 = P[1], N = P[2];
    const uint ob = threadgroup_position_in_grid.y * 32u + sg * 4u;  // this simdgroup's first output (of N)
    constexpr uint SLICE = uint(H / SPLIT), HALF = SLICE / 2u;
    threadgroup float xs[16 * HALF];
    float acc[4][16];
    for (uint k = 0; k < 4u; ++k) for (uint i = 0; i < 16u; ++i) acc[k][i] = 0.0f;
    for (uint part = 0; part < 2u; ++part) {
        const uint j0 = split * SLICE + part * HALF;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 16u * HALF; e += 256u) {
            const uint i = e / HALF, j = e % HALF;
            xs[e] = r0 + i < uint(M) ? X[size_t(r0 + i) * uint(H) + j0 + j] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lane; j < HALF; j += 32u) {
            for (uint k = 0; k < 4u; ++k) {
                if (ob + k >= uint(N)) continue;
                const float wv = float(W[size_t(uint(O0) + ob + k) * uint(H) + j0 + j]);
                for (uint i = 0; i < 16u; ++i) acc[k][i] = fma(wv, xs[i * HALF + j], acc[k][i]);
            }
        }
    }
    for (uint k = 0; k < 4u; ++k)
        for (uint i = 0; i < 16u; ++i) {
            const float v = simd_sum(acc[k][i]);
            if (lane == 0u && ob + k < uint(N) && r0 + i < uint(M)) Y[(size_t(split) * uint(M) + r0 + i) * uint(N) + ob + k] = v;
        }
)METAL");
    const std::vector<int32_t> p = {m, o0, count};
    return kernel({tqllm::mlx_backend::contig_rc(mx::astype(x, mx::float32)), w, mx::array(p.data(), {3}, mx::int32)}, {{kQsaSplit, m, count}},
                  {mx::float32}, {256, (count + 31) / 32, (m + 15) / 16 * kQsaSplit}, {256, 1, 1},
                  {{"H", hidden}, {"SPLIT", kQsaSplit}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// rows [r, 128] (or [r, 4 x 128] by head): RMS norm with `scale`, then (rope) NeoX RoPE on the first 64 channels at
// pos[r] (blocks: 4 x the block index). Each row in a fixed order. pool: rows are 4-token groups of `x` averaged first;
// otherwise x may be qsa_project's [kQsaSplit, r, 128] partial sums, added in order first.
inline mlx::core::array qsa_norm_rope(const mlx::core::array& x, const mlx::core::array& scale, const mlx::core::array& pos,
                                      float theta, float eps, bool rope, bool pool) {
    namespace mx = mlx::core;
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_norm_rope", {"TQ_ROWS", "X", "S", "POS", "TH", "EPS"}, {"Y"}, R"METAL(
    const int ROWS = TQ_ROWS[0];
    const uint d = thread_position_in_threadgroup.x, r = threadgroup_position_in_grid.y;
    threadgroup float part[4];
    threadgroup float y[128];
    float v;
    if (POOL) {
        const size_t at = size_t(r) * 512u + d;
        v = (((float(X[at]) + float(X[at + 128u])) + float(X[at + 256u])) + float(X[at + 384u])) * 0.25f;
    } else {
        v = 0.0f;
        for (uint s = 0; s < uint(SPLIT); ++s) v += float(X[(size_t(s) * uint(ROWS) + r) * 128u + d]);
    }
    const float ss = simd_sum(v * v);
    if (thread_index_in_simdgroup == 0u) part[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = ((part[0] + part[1]) + part[2]) + part[3];
    const float yv = v * rsqrt(total / 128.0f + EPS) * S[d];
    y[d] = yv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = yv;
    if (ROPE && d < 64u) {
        const uint i = d & 31u;
        const float angle = float(POS[r / uint(PER)]) * pow(TH, -float(2u * i) / 64.0f);
        const float c = cos(angle), s = sin(angle);
        o = d < 32u ? y[d] * c - y[d + 32u] * s : y[d] * c + y[d - 32u] * s;
    }
    Y[size_t(r) * 128u + d] = o;
)METAL");
    const int split = !pool && x.ndim() == 3 ? x.shape(0) : 1;
    const int rows = pool ? int(x.size() / 512) : int(x.size() / 128) / split;
    const int per = pool ? 1 : std::max(1, rows / std::max(1, int(pos.size())));  // heads per position (query rows)
    return kernel({kernel_rows(rows), tqllm::mlx_backend::contig_rc(x), scale, pos, mx::array(theta), mx::array(eps)}, {{rows, 128}}, {mx::float32},
                  {128, rows, 1}, {128, 1, 1}, {{"ROPE", int(rope)}, {"POOL", int(pool)}, {"PER", per}, {"SPLIT", split}, },
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// top kQsaPick blocks (ties: the lower block) among the blocks below each sparse row's T, ascending; -1 rows elsewhere.
// q [16, 4, 128], blocks [>= nbmax, 128], plan as decode_attention_exact's; returns [16, kQsaPick] int32
// threads: the selection's threadgroup size (a power of two, 32 .. 1024; the same selection at every size); 0: the largest
// this GPU runs (1024 where allowed, #55)
inline mlx::core::array qsa_select(const mlx::core::array& q, const mlx::core::array& blocks, const mlx::core::array& plan,
                                   int n, int nbmax, int pw, int from, int threads = 0) {
    namespace mx = mlx::core;
    // scores of every row against every block below the bound: a threadgroup takes 16 blocks x 8 rows, both staged in
    // threadgroup memory, so the block keys are read once per 8 rows (coalesced); each score in the same fixed order
    static auto scores = mx::fast::metal_kernel("tqllm_qsa_scores", {"Q", "BLK", "P"}, {"S"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x, b0 = threadgroup_position_in_grid.x * 16u, half_ = threadgroup_position_in_grid.y;
    const uint NB = uint(P[2]);
    threadgroup float q[8 * 512];
    threadgroup float kb[16 * 132];
    for (uint i = tid; i < 1024u; i += 128u) ((threadgroup float4*)q)[i] = ((const device float4*)(Q + half_ * 4096u))[i];
    for (uint i = tid; i < 512u; i += 128u) {
        const uint blk_i = i >> 5, e4 = i & 31u, b = b0 + blk_i;
        float4 kv = float4(0.0f);
        if (b < NB) {
            if (IS_F16) kv = float4(((const device half4*)(BLK + size_t(b) * 128u))[e4]);
            else kv = ((const device float4*)(BLK + size_t(b) * 128u))[e4];
        }
        ((threadgroup float4*)(kb + blk_i * 132u))[e4] = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bl = tid & 15u, r = tid >> 4, b = b0 + bl, t = half_ * 8u + r;
    if (b >= NB) return;
    const threadgroup float4* k4 = (const threadgroup float4*)(kb + bl * 132u);
    float s = 0.0f;
    for (uint h = 0; h < 4u; ++h) {
        const threadgroup float4* q4 = (const threadgroup float4*)(q + r * 512u + h * 128u);
        float d = 0.0f;
        for (uint e = 0; e < 32u; ++e) d += dot(q4[e], k4[e]);
        s += max(d, 0.0f);
    }
    S[size_t(t) * NB + b] = s * 0.08838834764831845f;  // 128^-0.5; scores >= +0, so their bits order as the values
)METAL");
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_select", {"SC", "PLAN", "P"}, {"SEL"}, R"METAL(
    const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int T = PLAN[t * uint(PW)];
    if (int(t) >= P[0] || T < P[1]) {
        for (uint i = tid; i < uint(PICK); i += uint(TG)) SEL[t * uint(PICK) + i] = -1;
        return;
    }
    const uint nb = uint(T) / 4u, nsg = uint(TG) >> 5;
    const device float* S = SC + size_t(t) * uint(P[2]);
    // radix select of the PICK-th largest bit pattern, 8 bits at a time from the top
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[3];  // prefix, mask, still wanted at the prefix
    if (tid == 0u) {sh[0] = 0u; sh[1] = 0u; sh[2] = uint(PICK);}
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 256u; i += uint(TG)) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pre = sh[0], msk = sh[1];
        for (uint b = tid; b < nb; b += uint(TG)) {
            const uint u = as_type<uint>(S[b]);
            if ((u & msk) == pre) atomic_fetch_add_explicit(&hist[(u >> uint(shift)) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cum = 0u, want = sh[2];
            int d = 255;
            for (; d > 0; --d) {
                const uint c = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum + c >= want) break;
                cum += c;
            }
            sh[2] = want - cum; sh[0] = pre | (uint(d) << uint(shift)); sh[1] = msk | (255u << uint(shift));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = sh[0], need = sh[2];  // every block above thr, and the first `need` blocks equal to it
    threadgroup uint wtake[32], wtie[32], base[2];
    if (tid == 0u) {base[0] = 0u; base[1] = 0u;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c0 = 0; c0 < nb; c0 += uint(TG)) {
        if (base[0] >= uint(PICK)) break;
        const uint b = c0 + tid;
        const uint u = b < nb ? as_type<uint>(S[b]) : 0u;
        const bool gt = b < nb && u > thr, eq = b < nb && u == thr;
        const uint eqx = simd_prefix_exclusive_sum(uint(eq)), eqs = simd_sum(uint(eq));
        if (lane == 0u) wtie[sg] = eqs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eqb = base[1];
        for (uint w = 0; w < sg; ++w) eqb += wtie[w];
        const bool take = gt || (eq && eqb + eqx < need);
        const uint tx = simd_prefix_exclusive_sum(uint(take)), ts = simd_sum(uint(take));
        if (lane == 0u) wtake[sg] = ts;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tb = base[0];
        for (uint w = 0; w < sg; ++w) tb += wtake[w];
        if (take) SEL[t * uint(PICK) + tb + tx] = int(b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint a = 0u, e = 0u;
            for (uint w = 0u; w < nsg; ++w) {a += wtake[w]; e += wtie[w];}
            base[0] += a; base[1] += e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
)METAL");
    const std::vector<int32_t> p = {n, from, nbmax};
    const auto P = mx::array(p.data(), {3}, mx::int32);
    const int halves = (n > 0 && n <= 8) ? 1 : 2;
    const int is_f16 = blocks.dtype() == mx::float16 ? 1 : 0;
    auto sc = scores({tqllm::mlx_backend::contig_rc(q), blocks, P}, {{halves * 8, nbmax}}, {mx::float32}, {128 * ((nbmax + 15) / 16), halves, 1}, {128, 1, 1},
                     {{"IS_F16", is_f16}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    if (threads != 0 && (threads < 32 || threads > 1024 || (threads & (threads - 1))))
        throw std::invalid_argument("qsa_select threads: a power of two in 32 .. 1024");
    auto select = [&](const mx::array& s, const mx::array& pl, const mx::array& p, int tg) {
        return kernel({s, pl, p}, {{16, kQsaPick}}, {mx::int32}, {tg, 16, 1}, {tg, 1, 1}, {{"PICK", kQsaPick}, {"PW", pw}, {"TG", tg}},
                      std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    };
    // the largest threadgroup up to 256 the selection runs at on this GPU (fewer warps per barrier at small n)
    const int tg = threads > 0 ? threads : fit_threadgroup("QSA block selection", std::to_string(pw), {256, 128, 64, 32}, [&](int t) {
        const std::vector<int32_t> none = {0, 0, 1};
        mx::eval(select(mx::zeros({16, 1}, mx::float32), mx::zeros({16 * pw}, mx::int32), mx::array(none.data(), {3}, mx::int32), t));
    });
    if (tg == 0) throw std::runtime_error("QSA block selection: this GPU runs none of its threadgroup sizes");
    return select(sc, plan, P, tg);
}

// attention partials of the sparse rows over their selected keys, in the merge layout of decode_attention_exact
// ([kvh, kQsaChunks, 96, 256] + max / sum): chunk c holds selected keys c * 512 .. c * 512 + 511 in key order, one key at
// a time (online softmax in FP32); rows that are not sparse leave empty chunks
inline std::vector<mlx::core::array> qsa_partials(const mlx::core::array& qb, const mlx::core::array& k, const mlx::core::array& v,
                                                  const mlx::core::array& sel, const mlx::core::array& plan, int n, int pw,
                                                  const mlx::core::array& sc, int from, int gqa = 6) {
    namespace mx = mlx::core;
    static auto kernel = mx::fast::metal_kernel("tqllm_qsa_partials", {"QB", "K", "V", "SEL", "PLAN", "P", "SC"}, {"PO", "PM", "PL"}, R"METAL(
    const uint lane = thread_index_in_simdgroup, h = simdgroup_index_in_threadgroup;
    const uint c = threadgroup_position_in_grid.x, t = threadgroup_position_in_grid.y, kh = threadgroup_position_in_grid.z;
    const int N = P[0], CAP = P[2];
    const int T = PLAN[t * uint(PW)];
    const size_t base = (size_t(kh) * uint(NCH) + c) * uint(RKH) + h * 16u + t;
    float acc[8];
    for (uint i = 0; i < 8u; ++i) acc[i] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    if (int(t) < N && T >= P[1]) {
        const device ushort4* q4 = (const device ushort4*)(QB + (size_t(kh) * uint(RKH) + h * 16u + t) * 256u + lane * 8u);
        const ushort4 qa = q4[0], qb = q4[1];
        const float4 qf0(as_type<float>(uint(qa.x) << 16), as_type<float>(uint(qa.y) << 16),
                         as_type<float>(uint(qa.z) << 16), as_type<float>(uint(qa.w) << 16));
        const float4 qf1(as_type<float>(uint(qb.x) << 16), as_type<float>(uint(qb.y) << 16),
                         as_type<float>(uint(qb.z) << 16), as_type<float>(uint(qb.w) << 16));
        const float sc = SC;
        for (uint blk = c * uint(BLK_SPAN); blk < (c + 1u) * uint(BLK_SPAN); ++blk) {
            const uint key0 = uint(SEL[t * uint(PICK) + blk]) * 4u;
            const size_t base_row = (size_t(kh) * uint(CAP) + key0) * 256u + lane * 8u;
            const device ushort4* kp = (const device ushort4*)(K + base_row);
            float p[4];
            for (uint k = 0u; k < 4u; ++k) {
                const ushort4 ka = kp[k * 64u], kb_ = kp[k * 64u + 1u];
                const float4 kf0(as_type<float>(uint(ka.x) << 16), as_type<float>(uint(ka.y) << 16),
                                 as_type<float>(uint(ka.z) << 16), as_type<float>(uint(ka.w) << 16));
                const float4 kf1(as_type<float>(uint(kb_.x) << 16), as_type<float>(uint(kb_.y) << 16),
                                 as_type<float>(uint(kb_.z) << 16), as_type<float>(uint(kb_.w) << 16));
                p[k] = simd_sum(dot(qf0, kf0) + dot(qf1, kf1)) * sc;
            }
            const float nm = max(m, max(max(p[0], p[1]), max(p[2], p[3])));
            const float a = m == -INFINITY ? 0.0f : fast::exp(m - nm);
            l *= a;
            for (uint i = 0u; i < 8u; ++i) acc[i] *= a;
            m = nm;
            const device ushort4* vp = (const device ushort4*)(V + base_row);
            for (uint k = 0u; k < 4u; ++k) {
                const float pk = fast::exp(p[k] - nm);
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
    for (uint i = 0; i < 8u; ++i) PO[base * 256u + lane * 8u + i] = acc[i];
    if (lane == 0u) {PM[base] = m; PL[base] = l;}
)METAL");
    const int kvh = k.shape(1), cap = k.shape(2), rkh = 16 * gqa;
    const std::vector<int32_t> p = {n, from, cap};
    return kernel({qb, k, v, sel, plan, mx::array(p.data(), {3}, mx::int32), sc},
                  {{kvh, kQsaChunks, rkh, 256}, {kvh, kQsaChunks, rkh}, {kvh, kQsaChunks, rkh}}, {mx::float32, mx::float32, mx::float32},
                  {32 * gqa * kQsaChunks, n, kvh}, {32 * gqa, 1, 1},
                  {{"NCH", kQsaChunks}, {"BLK_SPAN", kQsaPick / kQsaChunks}, {"PICK", kQsaPick}, {"PW", pw}, {"RKH", rkh}},
                  std::nullopt, false, mx::Device(mx::Device::gpu));
}
// Tiled sparse prefill attention using QSA block scores: tiles queries in kTile=128 rows, scores representative
// queries per tile via fast FP16 matmul against blocks, selects top kQsaPick=512 far blocks + causal local window,
// gathers BF16 K/V tiles + boolean causal mask, and runs batched mx::fast::scaled_dot_product_attention.
inline mlx::core::array prefill_attention_qsa(
    const mlx::core::array& q, const mlx::core::array& k, const mlx::core::array& v,
    float scale, int need, const QsaRows& qrows, int start) {
    namespace mx = mlx::core;
    constexpr int kTile = 256, kReps = 16, kLocalWin = 256, kFar = kQsaPick * kQsaBlock;
    const int heads = q.shape(1), m = q.shape(2), dim = q.shape(3), kvh = k.shape(1);
    const bool exact_causal = (m % kTile == 0) && (start % kQsaBlock == 0) && (start >= kLocalWin);
    const int kMaxLoc = exact_causal ? (kLocalWin + kTile) : (kLocalWin + kTile + kQsaBlock);
    const int kMaxK = kFar + kMaxLoc;
    const int T = (m + kTile - 1) / kTile;
    const size_t nt = static_cast<size_t>(T);
    std::vector<int32_t> rep_idx(nt * kReps);
    std::vector<int32_t> far_ends(nt), end_pos(nt), q_starts(nt), nb_list(nt);
    for (int t = 0; t < T; ++t) {
        const int q0 = t * kTile, q1 = std::min(m, q0 + kTile), len = q1 - q0;
        const int fe = std::max(0, ((start + q0 - kLocalWin) / kQsaBlock) * kQsaBlock);
        far_ends[size_t(t)] = fe;
        end_pos[size_t(t)] = start + q1;
        q_starts[size_t(t)] = start + q0;
        nb_list[size_t(t)] = fe / kQsaBlock;
        if (t == T - 1 && len <= kReps) {
            for (int r = 0; r < kReps; ++r) rep_idx[size_t(t) * kReps + size_t(r)] = q0 + std::min(len - 1, r);
        } else if (t == T - 1) {
            const int dense = 12, early = kReps - dense;
            for (int r = 0; r < early; ++r) {
                rep_idx[size_t(t) * kReps + size_t(r)] = q0 + (r * (len - dense)) / early;
            }
            for (int r = 0; r < dense; ++r) {
                rep_idx[size_t(t) * kReps + size_t(early + r)] = q1 - dense + r;
            }
        } else {
            for (int r = 0; r < kReps; ++r) {
                rep_idx[size_t(t) * kReps + size_t(r)] = q0 + std::min(len - 1, (r * len) / kReps);
            }
        }
    }
    const int nb_max = nb_list.back();
    auto q_rep = mx::astype(mx::take(qrows.q, mx::array(rep_idx.data(), {T * kReps}, mx::int32), 0), mx::float16);
    auto bk_sub = mx::slice(qrows.blocks, {0, 0}, {nb_max, kQsaDim});
    auto bk_t = mx::transpose(bk_sub.dtype() == mx::float16 ? bk_sub : mx::astype(bk_sub, mx::float16));
    std::vector<mx::array> sc_parts;
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int ct = std::min(4, T - t0);
        auto qr_c = mx::reshape(mx::slice(q_rep, {t0 * kReps, 0, 0}, {(t0 + ct) * kReps, kQsaHeads, kQsaDim}),
                                {ct * kReps * kQsaHeads, kQsaDim});
        auto dots = mx::matmul(qr_c, bk_t);
        auto sc = mx::sum(mx::maximum(mx::reshape(dots, {ct, kReps, kQsaHeads, nb_max}), mx::array(0.0f, mx::float16)), 2);
        sc_parts.push_back(mx::astype(mx::max(sc, 1), mx::float32));
    }
    auto tile_sc = sc_parts.size() == 1 ? sc_parts[0] : mx::concatenate(sc_parts, 0);
    auto valid_b = mx::less(mx::reshape(mx::arange(nb_max, mx::int32), {1, nb_max}),
                            mx::reshape(mx::array(nb_list.data(), {T}, mx::int32), {T, 1}));
    auto masked_sc = mx::where(valid_b, tile_sc, mx::array(-1e9f, mx::float32));
    auto top_idx = mx::astype(mx::slice(mx::argpartition(mx::negative(masked_sc), kQsaPick - 1, -1), {0, 0}, {T, kQsaPick}),
                              mx::uint32);

    static auto gather_k = mx::fast::metal_kernel(
        "tqllm_qsa_prefill_gather", {"K", "V", "TOP", "FAR", "ENDP"}, {"KG", "VG"}, R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint ks0 = threadgroup_position_in_grid.x * 4u, t = threadgroup_position_in_grid.y;
    const uint far = uint(FAR[t]), endp = uint(ENDP[t]);
    for (uint koff = 0u; koff < 4u; ++koff) {
        const uint ks = ks0 + koff;
        if (ks >= uint(KMAX)) break;
        const uint src = ks < uint(KFAR)
            ? TOP[size_t(t) * uint(KPICK) + (ks >> 2)] * 4u + (ks & 3u)
            : far + (ks - uint(KFAR));
        device ushort4* dk = (device ushort4*)KG + ((size_t(t) * uint(KVH) + sg) * uint(KMAX) + ks) * uint(D4);
        device ushort4* dv = (device ushort4*)VG + ((size_t(t) * uint(KVH) + sg) * uint(KMAX) + ks) * uint(D4);
        if (src < endp) {
            const device ushort4* sk = (const device ushort4*)K + (size_t(sg) * uint(CAP) + src) * uint(D4);
            const device ushort4* sv = (const device ushort4*)V + (size_t(sg) * uint(CAP) + src) * uint(D4);
            for (uint j = lane; j < uint(D4); j += 32u) { dk[j] = sk[j]; dv[j] = sv[j]; }
        } else {
            for (uint j = lane; j < uint(D4); j += 32u) { dk[j] = ushort4(0); dv[j] = ushort4(0); }
        }
    }
)METAL");
    auto far_a = mx::array(far_ends.data(), {T}, mx::int32);
    auto end_a = mx::array(end_pos.data(), {T}, mx::int32);
    auto qs_a = mx::array(q_starts.data(), {T}, mx::int32);
    auto kv_g = gather_k({tqllm::mlx_backend::contig_rc(k), tqllm::mlx_backend::contig_rc(v), tqllm::mlx_backend::contig_rc(top_idx), far_a, end_a},
                         {{T, kvh, kMaxK, dim}, {T, kvh, kMaxK, dim}}, {mx::bfloat16, mx::bfloat16},
                         {((kMaxK + 3) / 4) * (32 * kvh), T, 1}, {32 * kvh, 1, 1},
                         {{"KFAR", kFar}, {"KPICK", kQsaPick}, {"KVH", kvh}, {"KMAX", kMaxK},
                          {"CAP", k.shape(2)}, {"D4", dim / 4}},
                         std::nullopt, false, mx::Device(mx::Device::gpu));

    static auto mask_k = mx::fast::metal_kernel(
        "tqllm_qsa_prefill_mask", {"FAR", "ENDP", "QS"}, {"M"}, R"METAL(
    const uint ks = thread_position_in_grid.x, r = thread_position_in_grid.y, t = thread_position_in_grid.z;
    if (ks >= uint(KMAX) || r >= uint(KTILE)) return;
    bool ok = true;
    if (ks >= uint(KFAR)) {
        const int p = FAR[t] + int(ks - uint(KFAR));
        const int qp = QS[t] + int(r);
        ok = (p < ENDP[t]) && (p <= qp);
    }
    M[((size_t(t) * uint(KTILE) + r) * uint(KMAX)) + ks] = ok;
)METAL");
    const int mp = T * kTile;
    auto qp = mp == m ? q : mx::pad(q, {{0, 0}, {0, 0}, {0, mp - m}, {0, 0}});
    auto qt = mx::transpose(mx::reshape(qp, {heads, T, kTile, dim}), {1, 0, 2, 3});
    mx::array out(0.0f);
    if (exact_causal) {
        out = mx::fast::scaled_dot_product_attention(qt, kv_g[0], kv_g[1], scale, "causal");
    } else {
        auto mask = mask_k({far_a, end_a, qs_a}, {{T, 1, kTile, kMaxK}}, {mx::bool_},
                           {((kMaxK + 31) / 32) * 32, kTile, T}, {32, 1, 1},
                           {{"KMAX", kMaxK}, {"KTILE", kTile}, {"KFAR", kFar}},
                           std::nullopt, false, mx::Device(mx::Device::gpu))[0];
        out = mx::fast::scaled_dot_product_attention(qt, kv_g[0], kv_g[1], scale, "", mask);
    }
    auto merged = mx::reshape(mx::transpose(out, {1, 0, 2, 3}), {1, heads, mp, dim});
    return mp == m ? merged : mx::slice(merged, {0, 0, 0, 0}, {1, heads, m, dim});
}
// Prefill rows over QSA-selected keys as the reference defines them (mlx-lm qwen4_exp QSAIndexer): with more than
// kQsaPick * kQsaBlock keys, the row at position p attends to the kQsaPick complete 4-key blocks visible to it with the
// highest sum over the 4 indexer heads of relu(q . block) / sqrt(128) (FP32, BF16 block keys), plus its own partial
// block up to p. Rows run in groups of kRows with a key mask over all `need` keys (selection-exact, dense cost).
inline mlx::core::array prefill_attention_qsa_ref(const mlx::core::array& q, const mlx::core::array& k,
                                                  const mlx::core::array& v, float scale, int need, const QsaRows& qrows,
                                                  int start) {
    namespace mx = mlx::core;
    constexpr int kRows = 256;
    const int heads = q.shape(1), m = q.shape(2), dim = q.shape(3), kvh = k.shape(1);
    const int nb = need / kQsaBlock, pick = std::min(kQsaPick, nb);
    auto bt = mx::transpose(mx::astype(mx::astype(mx::slice(qrows.blocks, {0, 0}, {nb, kQsaDim}), mx::bfloat16), mx::float32));
    auto keys = mx::astype(mx::slice(k, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float16);
    auto values = mx::astype(mx::slice(v, {0, 0, 0, 0}, {1, kvh, need, dim}), mx::float16);
    auto q16 = mx::astype(q, mx::float16);
    auto col = mx::reshape(mx::arange(nb, mx::int32), {1, nb});
    auto kpos = mx::reshape(mx::arange(need, mx::int32), {1, need});
    const float inv = 1.0f / std::sqrt(float(kQsaDim));
    std::vector<mx::array> parts;
    static const bool union_stats = tqllm::debug_on("qsaunion");
    long u_sum[3] = {0, 0, 0}, u_cnt[3] = {0, 0, 0};
    int u_max[3] = {0, 0, 0};
    for (int r0 = 0; r0 < m; r0 += kRows) {
        const int r1 = std::min(m, r0 + kRows), n = r1 - r0;
        auto pos = mx::reshape(mx::arange(start + r0, start + r1, mx::int32), {n, 1});
        auto ncomp = mx::floor_divide(mx::add(pos, mx::array(1, mx::int32)), mx::array(kQsaBlock, mx::int32));
        auto qi = mx::reshape(mx::astype(mx::slice(qrows.q, {r0, 0, 0}, {r1, kQsaHeads, kQsaDim}), mx::float32),
                              {n * kQsaHeads, kQsaDim});
        auto sc = mx::reshape(mx::maximum(mx::matmul(qi, bt), mx::array(0.0f)), {n, kQsaHeads, nb});
        sc = mx::multiply(mx::sum(sc, 1), mx::array(inv));
        sc = mx::where(mx::less(col, ncomp), sc, mx::array(-std::numeric_limits<float>::infinity()));
        auto top = mx::astype(mx::slice(mx::argpartition(mx::negative(sc), pick - 1, -1), {0, 0}, {n, pick}), mx::int32);
        auto ok = mx::greater(mx::take_along_axis(sc, top, -1), mx::array(-std::numeric_limits<float>::infinity()));
        auto bm = mx::put_along_axis(mx::zeros({n, nb + 1}, mx::bool_), mx::where(ok, top, mx::array(nb, mx::int32)),
                                     mx::array(true), -1);
        auto km = mx::reshape(mx::broadcast_to(mx::reshape(mx::slice(bm, {0, 0}, {n, nb}), {n, nb, 1}), {n, nb, kQsaBlock}),
                              {n, nb * kQsaBlock});
        if (need > nb * kQsaBlock) km = mx::pad(km, {{0, 0}, {0, need - nb * kQsaBlock}});
        auto own = mx::logical_and(mx::greater_equal(kpos, mx::multiply(ncomp, mx::array(kQsaBlock, mx::int32))),
                                   mx::less_equal(kpos, pos));
        if (union_stats && n % 64 == 0) {
            for (int ti = 0; ti < 3; ++ti) {
                const int t = 16 << ti;
                auto u = mx::astype(mx::sum(mx::any(mx::reshape(mx::slice(bm, {0, 0}, {n, nb}), {n / t, t, nb}), 1), 1), mx::int32);
                u_sum[ti] += mx::sum(u).item<int32_t>();
                u_cnt[ti] += n / t;
                u_max[ti] = std::max(u_max[ti], mx::max(u).item<int32_t>());
            }
        }
        auto mask = mx::reshape(mx::logical_or(km, own), {1, 1, n, need});
        auto qc = mx::slice(q16, {0, 0, r0, 0}, {1, heads, r1, dim});
        auto out = mx::fast::scaled_dot_product_attention(qc, keys, values, scale, "", mask);
        mx::eval(out);
        parts.push_back(out);
    }
    if (union_stats && u_cnt[0] > 0)
        std::fprintf(stderr, "QSA_UNION need %d blocks %d tile16 %.0f %d tile32 %.0f %d tile64 %.0f %d\n", need, nb,
                     double(u_sum[0]) / u_cnt[0], u_max[0], double(u_sum[1]) / u_cnt[1], u_max[1],
                     double(u_sum[2]) / u_cnt[2], u_max[2]);
    return mx::astype(parts.size() == 1 ? parts[0] : mx::concatenate(parts, 2), q.dtype());
}
}  // namespace tqllm::mlx_backend
