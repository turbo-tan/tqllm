// Volta (sm_70) multi-query verify attention (cache part): WMMA m16n16k16 FP16 tiles, FP32 accumulators and FP32 online
// softmax (attn_volta.cuh).
// WMMA fragment layouts are opaque, so S and P go through shared memory, and the per-row rescale of the output
// accumulators reads each element's row from a fragment loaded once from a 16 x 16 table of row numbers (an
// accumulator fragment maps its elements the same way for load, store and mma).
#include "attn_volta.cuh"
#include "attn_volta_common.cuh"
#include "common.cuh"

#include <math_constants.h>

#include <stdexcept>

namespace tqllm_cuda {
namespace {

using namespace v70c;

// ---- multi-query verify attention, cache part (attn_mq_k's key ranges and partial layout) ----
// Block = 8 warps for one (kv head, split); rows = nq * group <= 48 (3 m-tiles) share each 32-key K / V tile.
//   S = Q K^T: warp w < 6 -> m-tile w / 2, key n-tile w % 2 (16 k-steps).  O += P V: warp w -> dims 32 w .. 32 w + 31.
// BF16 tiles: the next tile is loaded into registers while this one is computed, then converted into shared memory.
// Tiles interleave over the splits (tile i -> split i % nsplit), so a key's split and the order of its row's sums depend
// only on its position: a query's result is the same for any verify width.
namespace v70 {
// Two shapes: V70 (Volta, 96 KB/block: up to 48 query rows) and V75 (Turing, 64 KB/block: up to 32).
constexpr int DIM = 256, TILE = 32, QS = DIM + 8, KS = DIM + 8, SCS = TILE + 4, PS = TILE + 8, OS = DIM + 4;
constexpr int SEL_KEYS = 2048;  // QSA: 512 selected blocks of 4 keys
template <int MAXR_>
struct Shape {
    static constexpr int MAXR = MAXR_, MT = (MAXR + 15) / 16;
    static constexpr size_t OFF_K = size_t(MAXR) * QS * 2, OFF_V = OFF_K + size_t(TILE) * KS * 2, OFF_SC = OFF_V + size_t(TILE) * KS * 2;
    static constexpr size_t OFF_P = OFF_SC + size_t(MAXR) * SCS * 4, OFF_ST = OFF_P + size_t(MAXR) * PS * 2;
    static constexpr size_t OFF_RID = OFF_ST + 4 * size_t(MAXR) * 4, SMEM = OFF_RID + 16 * 16 * 4;
    static_assert(SMEM <= (MAXR > 32 ? size_t(96) : size_t(64)) * 1024, "V70 (48 rows): 96 KB, V75 (32 rows): 64 KB of shared memory per block");
    static_assert(size_t(MAXR) * OS * 4 <= OFF_SC, "output staging fits in the Q / K / V tiles");
    static_assert(OFF_K % 32 == 0 && OFF_V % 32 == 0 && OFF_SC % 32 == 0 && OFF_P % 32 == 0 && OFF_RID % 32 == 0, "WMMA alignment");
};
using V70 = Shape<48>;  // 70 KB
using V75 = Shape<32>;  // 58 KB
}  // namespace v70

template <class S, int KV, bool SEL>
__global__ void __launch_bounds__(256) attn_mq_v70_k(const __nv_bfloat16 * q, const void * kc_, const void * vc_,
                                                     const __half * ksc, const __half * vsc, float * part,
                                                     const int * dseq0, int nq, int heads, int kvheads, float scale,
                                                     int nsplit, int query_offset, int pstride, int blk,
                                                     const int * dep, const int32_t * sel, int from) {
    using namespace v70;
    constexpr int MAXR = S::MAXR, MT = S::MT;
    constexpr size_t OFF_K = S::OFF_K, OFF_V = S::OFF_V, OFF_SC = S::OFF_SC, OFF_P = S::OFF_P, OFF_ST = S::OFF_ST, OFF_RID = S::OFF_RID;
    if constexpr (SEL) {
        const int z = blockIdx.z;
        if (tqllm_dev::tq_split_point(*dseq0 - 1 + (dep ? dep[z] : z)) < from) return;
        q += int64_t(z) * heads * DIM, part += int64_t(z) * heads * pstride * (DIM + 2), sel += int64_t(z) * (SEL_KEYS / 4);
        nq = 1, dep = nullptr;
    }
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half * qh = reinterpret_cast<__half *>(smem_raw);             // [MAXR][QS], Q * scale
    __half * kt = reinterpret_cast<__half *>(smem_raw + OFF_K);     // [TILE][KS]
    __half * vt = reinterpret_cast<__half *>(smem_raw + OFF_V);     // [TILE][KS]
    float * sc = reinterpret_cast<float *>(smem_raw + OFF_SC);      // [MAXR][SCS] scores
    __half * ph = reinterpret_cast<__half *>(smem_raw + OFF_P);     // [MAXR][PS] probabilities
    float * mrow = reinterpret_cast<float *>(smem_raw + OFF_ST), * lrow = mrow + MAXR, * arow = lrow + MAXR;
    int * lim = reinterpret_cast<int *>(arow + MAXR);
    float * ridm = reinterpret_cast<float *>(smem_raw + OFF_RID);  // [16][16]: row numbers
    float * obuf = reinterpret_cast<float *>(smem_raw);             // [MAXR][OS] after the last tile
    const auto * kc = static_cast<const __nv_bfloat16 *>(kc_), * vc = static_cast<const __nv_bfloat16 *>(vc_);
    const auto * kq = static_cast<const int8_t *>(kc_), * vq = static_cast<const int8_t *>(vc_);
    const int kh = blockIdx.x, split = blockIdx.y, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int g = heads / kvheads, rows = nq * g, mt = (rows + 15) / 16;
    const int seq0 = *dseq0 + query_offset, seq_last = seq0 + nq - 1;
    const int stride = nsplit * TILE, beg = split * TILE, end = SEL ? SEL_KEYS : blk ? seq0 - 1 : seq_last;
    if (t < MAXR) {
        const int z = t / g;
        lim[t] = SEL ? SEL_KEYS : blk ? tqllm_dev::tq_split_point(seq0 - 1 + (dep ? dep[min(z, nq - 1)] : z)) : seq0 + z;
        mrow[t] = -CUDART_INF_F, lrow[t] = 0.f, arow[t] = 0.f;
    }
    ridm[t] = float(t / 16);
    for (int i = t; i < MAXR * PS / 2; i += 256) reinterpret_cast<uint32_t *>(ph)[i] = 0u;  // rows past `rows` stay 0
    if constexpr (KV == KV_TQ3) {  // Q into the K basis: one (row, 32-value block) per unit
        for (int i = t; i < MAXR * 8; i += 256) {
            const int r = i / 8, b = i % 8;
            uint4 in[4] = {};
            if (r < rows) {
                const uint4 * src = reinterpret_cast<const uint4 *>(q + (int64_t(r / g) * heads + kh * g + r % g) * DIM + b * 32);
#pragma unroll
                for (int j = 0; j < 4; ++j) in[j] = src[j];
            }
            tq3_rot_q(in, scale, qh + r * QS + b * 32);
        }
    } else {
        for (int i = t; i < MAXR * (DIM / 8); i += 256) {
            const int r = i / (DIM / 8), c = i % (DIM / 8);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < rows)
                v = bf8_h8(*reinterpret_cast<const uint4 *>(q + (int64_t(r / g) * heads + kh * g + r % g) * DIM + c * 8), scale);
            *reinterpret_cast<uint4 *>(qh + r * QS + c * 8) = v;
        }
    }
    auto key_of = [&](int i) { return SEL ? sel[i / 4] * 4 + i % 4 : i; };

    uint4 kr[4], vr[4];  // BF16: the next tile in flight
    Tq3Blk k3, v3;       // TQ3: one (key t % 32, block t / 32) of the next tile
    const auto * k3g = static_cast<const uint8_t *>(kc_), * v3g = static_cast<const uint8_t *>(vc_);
    auto load = [&](int t0) {
        const int n = min(TILE, end - t0);
        if constexpr (KV == KV_TQ3) {
            const int p = t % 32, b = t / 32;
            if (p < n) {
                const int64_t rec = (int64_t(key_of(t0 + p)) * kvheads + kh) * TQ3_RB;
                k3 = tq3_load(k3g + rec, b), v3 = tq3_load(v3g + rec, b);
            } else {
                k3 = v3 = tq3_zero();
            }
            return;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t + j * 256, p = i / (DIM / 8), c = i % (DIM / 8);
            if (p < n) {
                const int64_t src = (int64_t(key_of(t0 + p)) * kvheads + kh) * DIM + c * 8;
                kr[j] = *reinterpret_cast<const uint4 *>(kc + src);
                vr[j] = *reinterpret_cast<const uint4 *>(vc + src);
            } else {  // zero tail: 0 * stale NaN in the MMA
                kr[j] = vr[j] = make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto store = [&] {
        if constexpr (KV == KV_TQ3) {
            const int p = t % 32, b = t / 32;
            tq3_dec32(k3, kt + p * KS + b * 32);
            tq3_dec32(v3, vt + p * KS + b * 32);
            return;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t + j * 256, p = i / (DIM / 8), c = i % (DIM / 8);
            *reinterpret_cast<uint4 *>(kt + p * KS + c * 8) = bf8_h8(kr[j], 1.f);
            *reinterpret_cast<uint4 *>(vt + p * KS + c * 8) = bf8_h8(vr[j], 1.f);
        }
    };
    auto stage_q8 = [&](int t0) {
        const int n = min(TILE, end - t0);
        for (int i = t; i < TILE * (DIM / 16); i += 256) {
            const int p = i / (DIM / 16), c = i % (DIM / 16);
            if (p < n) {
                const int64_t row = int64_t(t0 + p) * kvheads + kh;
                i8x16_h(*reinterpret_cast<const uint4 *>(kq + row * DIM + c * 16), __half2float(ksc[row * (DIM / 32) + c / 2]), kt + p * KS + c * 16);
                i8x16_h(*reinterpret_cast<const uint4 *>(vq + row * DIM + c * 16), __half2float(vsc[row * (DIM / 32) + c / 2]), vt + p * KS + c * 16);
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4 *>(kt + p * KS + c * 16)[0] = z, reinterpret_cast<uint4 *>(kt + p * KS + c * 16)[1] = z;
                reinterpret_cast<uint4 *>(vt + p * KS + c * 16)[0] = z, reinterpret_cast<uint4 *>(vt + p * KS + c * 16)[1] = z;
            }
        }
    };

    FragC o[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < 2; ++j) wm::fill_fragment(o[m][j], 0.f);
    __syncthreads();
    FragC rid;
    wm::load_matrix_sync(rid, ridm, 16, wm::mem_row_major);
    if (KV != KV_Q8 && beg < end) load(beg);

    for (int t0 = beg; t0 < end; t0 += stride) {
        const int n = min(TILE, end - t0);
        if constexpr (KV == KV_Q8) stage_q8(t0);
        else store();
        __syncthreads();
        if constexpr (KV != KV_Q8)
            if (t0 + stride < end) load(t0 + stride);
        if (warp < 6 && warp / 2 < mt) {
            const int m = warp / 2, nt = warp % 2;
            FragC c;
            wm::fill_fragment(c, 0.f);
#pragma unroll 4
            for (int k = 0; k < DIM / 16; ++k) {
                FragA a;
                FragBc b;
                wm::load_matrix_sync(a, qh + m * 16 * QS + k * 16, QS);
                wm::load_matrix_sync(b, kt + nt * 16 * KS + k * 16, KS);
                wm::mma_sync(c, a, b, c);
            }
            wm::store_matrix_sync(sc + m * 16 * SCS + nt * 16, c, SCS, wm::mem_row_major);
        }
        __syncthreads();
        if (t < rows * 4) {  // 4 threads per row, keys t % 4 + 4 i (quads are warp-aligned)
            const int r = t / 4, q4 = t % 4;
            const unsigned qm4 = 0xFu << (lane & 28);
            const float * row = sc + r * SCS + q4;
            float v[8], mx = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = q4 + 4 * i;
                v[i] = p < n && t0 + p < lim[r] ? row[4 * i] : -CUDART_INF_F;
                mx = fmaxf(mx, v[i]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(qm4, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(qm4, mx, 2));
            const float mold = mrow[r], mnew = fmaxf(mold, mx);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = v[i] > -CUDART_INF_F ? __expf(v[i] - mnew) : 0.f;
                ph[r * PS + q4 + 4 * i] = __float2half_rn(e);
                sum += e;
            }
            sum += __shfl_xor_sync(qm4, sum, 1);
            sum += __shfl_xor_sync(qm4, sum, 2);
            __syncwarp(qm4);
            if (q4 == 0) {
                const float alpha = mold > -CUDART_INF_F ? __expf(mold - mnew) : 0.f;
                arow[r] = alpha;
                lrow[r] = lrow[r] * alpha + sum;
                mrow[r] = mnew;
            }
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= mt) break;
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < rid.num_elements; ++i) o[m][j].x[i] *= arow[m * 16 + int(rid.x[i])];
        }
#pragma unroll
        for (int kk = 0; kk < TILE / 16; ++kk) {
            FragBr b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) wm::load_matrix_sync(b[j], vt + kk * 16 * KS + (warp * 2 + j) * 16, KS);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m >= mt) break;
                FragA a;
                wm::load_matrix_sync(a, ph + m * 16 * PS + kk * 16, PS);
#pragma unroll
                for (int j = 0; j < 2; ++j) wm::mma_sync(o[m][j], a, b[j], o[m][j]);
            }
        }
        __syncthreads();
    }
    // partial layout (attn_gen_merge_k / attn_blk_k): [z][head][pstride][DIM + 2], natural-log max
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m >= mt) break;
#pragma unroll
        for (int j = 0; j < 2; ++j) wm::store_matrix_sync(obuf + m * 16 * OS + (warp * 2 + j) * 16, o[m][j], OS, wm::mem_row_major);
    }
    __syncthreads();
    auto out = [&](int r) { return part + ((int64_t(r / g) * heads + kh * g + r % g) * pstride + split) * (DIM + 2); };
    for (int i = t; i < rows * DIM; i += 256) out(i / DIM)[i % DIM] = obuf[(i / DIM) * OS + i % DIM];
    if (t < rows) {
        out(t)[DIM] = mrow[t];
        out(t)[DIM + 1] = lrow[t];
    }
}

template <class K> void opt_in(K kern, size_t bytes, const char * name) {
    tqllm_dev::set_dyn_smem(kern, bytes, name);  // throws when the device has less
}

}  // namespace

inline bool mq_shape_v70() { return tqllm_dev::smem_optin() >= v70::V70::SMEM; }

template <class S, int KV, bool SEL>
static void mq_go_shape(const dim3 & grid, cudaStream_t s, const __nv_bfloat16 * q, const void * kc, const void * vc,
                        const __half * ksc, const __half * vsc, float * part, const int * dseq0, int nq, int heads,
                        int kvheads, float scale, int nsplit, int query_offset, int pstride, int blk, const int * dep,
                        const int32_t * sel, int from) {
    static tqllm_dev::PerDevice smem_set;
    smem_set.once([&] { opt_in(attn_mq_v70_k<S, KV, SEL>, S::SMEM, "attn_mq_v70_k"); });
    attn_mq_v70_k<S, KV, SEL><<<grid, 256, S::SMEM, s>>>(q, kc, vc, ksc, vsc, part, dseq0, nq, heads, kvheads, scale, nsplit,
                                                          query_offset, pstride, blk, dep, sel, from);
}

template <int KV, bool SEL>
static void mq_go(const dim3 & grid, cudaStream_t s, const __nv_bfloat16 * q, const void * kc, const void * vc, const __half * ksc,
                  const __half * vsc, float * part, const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit,
                  int query_offset, int pstride, int blk, const int * dep, const int32_t * sel, int from) {
    if (mq_shape_v70())
        mq_go_shape<v70::V70, KV, SEL>(grid, s, q, kc, vc, ksc, vsc, part, dseq0, nq, heads, kvheads, scale, nsplit, query_offset,
                                       pstride, blk, dep, sel, from);
    else
        mq_go_shape<v70::V75, KV, SEL>(grid, s, q, kc, vc, ksc, vsc, part, dseq0, nq, heads, kvheads, scale, nsplit, query_offset,
                                       pstride, blk, dep, sel, from);
}

void volta_mq_part(const __nv_bfloat16 * q, const void * kc, const void * vc, const __half * ksc, const __half * vsc,
                   VoltaKv kv, float * part, const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit,
                   int query_offset, int pstride, int blk, const int * dep, const int32_t * sel, int from, int gridz,
                   cudaStream_t s) {
    if (heads <= 0 || kvheads <= 0 || heads % kvheads || nq <= 0 || nsplit <= 0 || gridz <= 0 ||
        (heads / kvheads) * (sel ? 1 : nq) > (mq_shape_v70() ? v70::V70::MAXR : v70::V75::MAXR) ||
        (kv == VoltaKv::q8 && (sel || blk)))
        throw std::invalid_argument("volta_mq_part: invalid shape");
    const dim3 grid(kvheads, nsplit, gridz);
#define TQ_V70_MQ(KVK, SELV) mq_go<KVK, SELV>(grid, s, q, kc, vc, ksc, vsc, part, dseq0, nq, heads, kvheads, scale, nsplit, \
                                             query_offset, pstride, blk, dep, sel, from)
    if (kv == VoltaKv::q8) TQ_V70_MQ(KV_Q8, false);
    else if (kv == VoltaKv::tq3) { if (sel) TQ_V70_MQ(KV_TQ3, true); else TQ_V70_MQ(KV_TQ3, false); }
    else if (sel) TQ_V70_MQ(KV_BF16, true);
    else TQ_V70_MQ(KV_BF16, false);
#undef TQ_V70_MQ
}

}  // namespace tqllm_cuda
