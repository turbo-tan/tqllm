// Volta (sm_70) / Turing (sm_75) prefill attention (FA2 style), normalised BF16 output (attn_volta.cuh): WMMA m16n16k16
// FP16 tiles, FP32 accumulators and FP32 online softmax. V70 (8 warps, 64 rows, 94 KB) on a 96 KB device, V75 (4 warps,
// 32 rows, 63.5 KB) on Turing's 64 KB per block.
// Block = 8 warps for 64 (query, head) rows of one KV head (4 m-tiles). Q (scaled; TQ3: in the K basis) and one 64-key
// tile in FP16 shared memory; K and V take turns in the same tile buffer (94 KB, one block per SM on V100). Per tile:
//   K -> buffer; S = Q K^T (warp w: m-tile w / 2, key n-tiles 2 (w % 2) + {0, 1}); V -> buffer, softmax (4 threads per
//   row); O += P V (warp w: dims 32 w .. 32 w + 31, all m-tiles).
// While S is computed the tile's V is in flight into registers, while P V is computed the next tile's K.
#include "attn_volta.cuh"
#include "attn_volta_common.cuh"
#include "common.cuh"

#include <math_constants.h>

#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {
namespace {

using namespace v70c;

namespace v70p {
// Two block shapes: V70 (Volta, 96 KB/block: 8 warps x 64 rows) and V75 (Turing, 64 KB/block: 4 warps x 32 rows).
constexpr int TILE = 64, DIM = 256, QS = DIM + 8, KS = DIM + 8, SCS = TILE + 4, OS = DIM + 4;
template <int NW_, int ROWS_, int PS_>
struct Shape {
    static constexpr int NW = NW_, ROWS = ROWS_, MT = ROWS / 16, PS = PS_;
    static constexpr int NCOL = DIM / 16 / NW;  // 16-column output tiles per warp
    static constexpr size_t OFF_T = size_t(ROWS) * QS * 2, OFF_SC = OFF_T + size_t(TILE) * KS * 2;
    static constexpr size_t OFF_P = OFF_SC + size_t(ROWS) * SCS * 4, OFF_ST = OFF_P + size_t(ROWS) * PS * 2;
    static constexpr size_t OFF_RID = OFF_ST + 4 * size_t(ROWS) * 4, SMEM = OFF_RID + 16 * 16 * 4;
    static_assert(SMEM <= (NW == 8 ? size_t(96) : size_t(64)) * 1024, "V70 (8 warps): 96 KB, V75 (4 warps): 64 KB of shared memory per block");
    static_assert(size_t(ROWS) * OS * 4 <= OFF_SC, "output staging fits in the Q / tile buffers");
    static_assert(OFF_T % 32 == 0 && OFF_SC % 32 == 0 && OFF_P % 32 == 0 && OFF_RID % 32 == 0, "WMMA alignment");
    static_assert(NW == 2 * MT, "Q K^T: two warps per m-tile (warp w: m-tile w / 2, key n-tiles 2 (w % 2) + {0, 1})");
    static_assert(DIM / 16 % NW == 0, "P V: whole 16-column tiles per warp");
};
using V70 = Shape<8, 64, TILE + 8>;  // 94 KB
using V75 = Shape<4, 32, TILE>;      // 63.5 KB: Turing allows 64 KB per block
}  // namespace v70p

// one tile of K or V in flight, NT = threads per block (256 on V70, 128 on V75):
// BF16 2048 / NT x 16 B per thread; TQ3 512 / NT (key, 32-value block) units per thread
template <int KV, int NT> struct TileRegs;
template <int NT> struct TileRegs<KV_BF16, NT> {
    static constexpr int ITEMS = 2048 / NT;
    uint4 r[ITEMS];
    // rs: elements from one key's row to the next (kvheads * 256, or the fused QKV row of a varlen V)
    __device__ void load(const __nv_bfloat16 * c, int t0, int key_end, int64_t rs, int kh, int t) {
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const int i = t + j * NT, p = i / 32, x = i % 32;
            r[j] = t0 + p < key_end ? *reinterpret_cast<const uint4 *>(c + int64_t(t0 + p) * rs + kh * 256 + x * 8)
                                    : make_uint4(0, 0, 0, 0);  // zero tail: 0 * stale NaN in the MMA
        }
    }
    __device__ void store(__half * dst, int t) const {
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const int i = t + j * NT, p = i / 32, x = i % 32;
            *reinterpret_cast<uint4 *>(dst + p * v70p::KS + x * 8) = bf8_h8(r[j], 1.f);
        }
    }
};
template <int NT> struct TileRegs<KV_TQ3, NT> {
    static constexpr int ITEMS = 512 / NT;
    Tq3Blk r[ITEMS];
    __device__ void load(const uint8_t * c, int t0, int key_end, int64_t rs, int kh, int t) {  // rs: kvheads records
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const int i = t + j * NT, p = i % 64, b = i / 64;
            r[j] = t0 + p < key_end ? tq3_load(c + (int64_t(t0 + p) * rs + kh) * TQ3_RB, b) : tq3_zero();
        }
    }
    __device__ void store(__half * dst, int t) const {
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const int i = t + j * NT, p = i % 64, b = i / 64;
            tq3_dec32(r[j], dst + p * v70p::KS + b * 32);
        }
    }
};

// tiles (varlen, bidirectional BF16 only): block y takes {seg_start, seg_len, r0} = tiles[3 y .. 3 y + 2], its segment's
// q / k / y rows start at seg_start and V rows are v_stride elements apart; without tiles one sequence of nq queries.
template <class S, bool CAUSAL, int KV>
__global__ void __launch_bounds__(S::NW * 32, 1) attn_prefill_v70_k(const __nv_bfloat16 * q, const void * kc_,
                                                                     const void * vc_, __nv_bfloat16 * y,
                                                                     const int * dseq0, int nq, int heads, int kvheads,
                                                                     float scale, const int * tiles, int v_stride) {
    using namespace v70p;
    constexpr int NW = S::NW, ROWS = S::ROWS, MT = S::MT, PS = S::PS, NCOL = S::NCOL;
    constexpr size_t OFF_T = S::OFF_T, OFF_SC = S::OFF_SC, OFF_P = S::OFF_P, OFF_ST = S::OFF_ST, OFF_RID = S::OFF_RID;
    using CT = std::conditional_t<KV == KV_TQ3, uint8_t, __nv_bfloat16>;
    const CT * kc = static_cast<const CT *>(kc_), * vc = static_cast<const CT *>(vc_);
    const int64_t krs = KV == KV_TQ3 ? kvheads : int64_t(kvheads) * DIM, vrs = KV == KV_TQ3 ? kvheads : v_stride;
    int r0 = (gridDim.y - 1 - blockIdx.y) * ROWS;  // longest (latest) row blocks first
    int seq0 = 0;                                   // query i sees keys < seq0 + i
    if (tiles) {
        const int seg = tiles[3 * blockIdx.y];
        nq = tiles[3 * blockIdx.y + 1], r0 = tiles[3 * blockIdx.y + 2], seq0 = 1;
        q += int64_t(seg) * heads * DIM, y += int64_t(seg) * heads * DIM, kc += seg * krs, vc += seg * vrs;
    } else {
        seq0 = *dseq0;
    }
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half * qh = reinterpret_cast<__half *>(smem_raw);          // [ROWS][QS]
    __half * tb = reinterpret_cast<__half *>(smem_raw + OFF_T);  // [TILE][KS]: K, then V
    float * sc = reinterpret_cast<float *>(smem_raw + OFF_SC);   // [ROWS][SCS]
    __half * ph = reinterpret_cast<__half *>(smem_raw + OFF_P);  // [ROWS][PS]
    float * mrow = reinterpret_cast<float *>(smem_raw + OFF_ST), * lrow = mrow + ROWS, * arow = lrow + ROWS;
    int * lim = reinterpret_cast<int *>(arow + ROWS);
    float * ridm = reinterpret_cast<float *>(smem_raw + OFF_RID);
    const int kh = blockIdx.x, t = threadIdx.x, warp = t / 32;
    const int g = heads / kvheads, rows = nq * g;
    const int q_hi = min(r0 + ROWS - 1, rows - 1) / g;
    const int key_end = CAUSAL ? seq0 + q_hi : seq0 + nq - 1, ntile = (key_end + TILE - 1) / TILE;
    if constexpr (KV == KV_TQ3) {  // rows past the end repeat the last row
        for (int i = t; i < ROWS * 8; i += NW * 32) {
            const int r = i / 8, b = i % 8, rr = min(r0 + r, rows - 1);
            const uint4 * src = reinterpret_cast<const uint4 *>(q + (int64_t(rr / g) * heads + kh * g + rr % g) * DIM + b * 32);
            const uint4 in[4] = {src[0], src[1], src[2], src[3]};
            tq3_rot_q(in, scale, qh + r * QS + b * 32);
        }
    } else {
        for (int i = t; i < ROWS * (DIM / 8); i += NW * 32) {
            const int r = i / (DIM / 8), c = i % (DIM / 8), rr = min(r0 + r, rows - 1);
            *reinterpret_cast<uint4 *>(qh + r * QS + c * 8) =
                bf8_h8(*reinterpret_cast<const uint4 *>(q + (int64_t(rr / g) * heads + kh * g + rr % g) * DIM + c * 8), scale);
        }
    }
    for (int i = t; i < 16 * 16; i += NW * 32) ridm[i] = float(i / 16);
    if (t < ROWS) {
        lim[t] = CAUSAL ? seq0 + min(r0 + t, rows - 1) / g : key_end;  // key < lim visible
        mrow[t] = -CUDART_INF_F, lrow[t] = 0.f;
    }
    TileRegs<KV, NW * 32> kr, vr;
    FragC o[MT][NCOL];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < NCOL; ++j) wm::fill_fragment(o[m][j], 0.f);
    __syncthreads();
    FragC rid;
    wm::load_matrix_sync(rid, ridm, 16, wm::mem_row_major);
    if (ntile > 0) kr.load(kc, 0, key_end, krs, kh, t);

    for (int u = 0; u < ntile; ++u) {
        const int t0 = u * TILE;
        kr.store(tb, t);
        __syncthreads();
        vr.load(vc, t0, key_end, vrs, kh, t);
        {
            const int m = warp / 2, n0 = (warp % 2) * 2;
            FragC c0, c1;
            wm::fill_fragment(c0, 0.f);
            wm::fill_fragment(c1, 0.f);
#pragma unroll 4
            for (int k = 0; k < DIM / 16; ++k) {
                FragA a;
                FragBc b0, b1;
                wm::load_matrix_sync(a, qh + m * 16 * QS + k * 16, QS);
                wm::load_matrix_sync(b0, tb + n0 * 16 * KS + k * 16, KS);
                wm::load_matrix_sync(b1, tb + (n0 + 1) * 16 * KS + k * 16, KS);
                wm::mma_sync(c0, a, b0, c0);
                wm::mma_sync(c1, a, b1, c1);
            }
            wm::store_matrix_sync(sc + m * 16 * SCS + n0 * 16, c0, SCS, wm::mem_row_major);
            wm::store_matrix_sync(sc + m * 16 * SCS + (n0 + 1) * 16, c1, SCS, wm::mem_row_major);
        }
        __syncthreads();  // S complete; K no longer read
        vr.store(tb, t);
        {  // 4 threads per row, keys q4 + 4 i
            const int r = t / 4, q4 = t % 4;
            const float * row = sc + r * SCS + q4;
            float v[16], mx = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] = t0 + q4 + 4 * i < lim[r] ? row[4 * i] : -CUDART_INF_F;
                mx = fmaxf(mx, v[i]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mold = mrow[r], mnew = fmaxf(mold, mx);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float e = v[i] > -CUDART_INF_F ? __expf(v[i] - mnew) : 0.f;
                ph[r * PS + q4 + 4 * i] = __float2half_rn(e);
                sum += e;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            __syncwarp();
            if (q4 == 0) {
                const float alpha = mold > -CUDART_INF_F ? __expf(mold - mnew) : 0.f;
                arow[r] = alpha;
                lrow[r] = lrow[r] * alpha + sum;
                mrow[r] = mnew;
            }
        }
        __syncthreads();  // V and P complete
        if (u + 1 < ntile) kr.load(kc, t0 + TILE, key_end, krs, kh, t);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < NCOL; ++j)
#pragma unroll
                for (int i = 0; i < rid.num_elements; ++i) o[m][j].x[i] *= arow[m * 16 + int(rid.x[i])];
#pragma unroll
        for (int kk = 0; kk < TILE / 16; ++kk) {
            FragBr b[NCOL];
#pragma unroll
            for (int j = 0; j < NCOL; ++j) wm::load_matrix_sync(b[j], tb + kk * 16 * KS + (warp * NCOL + j) * 16, KS);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                FragA a;
                wm::load_matrix_sync(a, ph + m * 16 * PS + kk * 16, PS);
#pragma unroll
                for (int j = 0; j < NCOL; ++j) wm::mma_sync(o[m][j], a, b[j], o[m][j]);
            }
        }
        __syncthreads();  // the buffer and P are rewritten by the next tile
    }
    if (t < ROWS) arow[t] = lrow[t] > 0.f ? 1.f / lrow[t] : 0.f;
    __syncthreads();
    float * obuf = reinterpret_cast<float *>(smem_raw);  // Q / tile no longer read
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < NCOL; ++j) {
#pragma unroll
            for (int i = 0; i < rid.num_elements; ++i) o[m][j].x[i] *= arow[m * 16 + int(rid.x[i])];
            wm::store_matrix_sync(obuf + m * 16 * OS + (warp * NCOL + j) * 16, o[m][j], OS, wm::mem_row_major);
        }
    __syncthreads();
    for (int i = t; i < ROWS * (DIM / 2); i += NW * 32) {
        const int rr = i / (DIM / 2), d = (i % (DIM / 2)) * 2, ga = r0 + rr;
        if (ga < rows)
            *reinterpret_cast<__nv_bfloat162 *>(y + (int64_t(ga / g) * heads + kh * g + ga % g) * DIM + d) =
                __floats2bfloat162_rn(obuf[rr * OS + d], obuf[rr * OS + d + 1]);
    }
}

// V70 (96 KB/block: Volta) when the device allows it, else V75 (64 KB/block: Turing).
inline bool pref_shape_v70() { return tqllm_dev::smem_optin() >= v70p::V70::SMEM; }

template <class S, bool CAUSAL, int KV>
void go_shape(const __nv_bfloat16 * q, const void * kc, const void * vc, __nv_bfloat16 * y, const int * dseq0, int nq,
              int heads, int kvheads, float scale, cudaStream_t s) {
    static tqllm_dev::PerDevice opt_in;
    opt_in.once([&] { tqllm_dev::set_dyn_smem(attn_prefill_v70_k<S, CAUSAL, KV>, S::SMEM, "attn_prefill_v70_k"); });
    const dim3 grid(kvheads, ((heads / kvheads) * nq + S::ROWS - 1) / S::ROWS);
    attn_prefill_v70_k<S, CAUSAL, KV><<<grid, S::NW * 32, S::SMEM, s>>>(q, kc, vc, y, dseq0, nq, heads, kvheads, scale,
                                                                          nullptr, kvheads * v70p::DIM);
}

template <bool CAUSAL, int KV>
void go(const __nv_bfloat16 * q, const void * kc, const void * vc, __nv_bfloat16 * y, const int * dseq0, int nq, int heads,
        int kvheads, float scale, cudaStream_t s) {
    if (pref_shape_v70()) go_shape<v70p::V70, CAUSAL, KV>(q, kc, vc, y, dseq0, nq, heads, kvheads, scale, s);
    else go_shape<v70p::V75, CAUSAL, KV>(q, kc, vc, y, dseq0, nq, heads, kvheads, scale, s);
}

}  // namespace

void volta_prefill(const __nv_bfloat16 * q, const void * kc, const void * vc, __nv_bfloat16 * y, const int * dseq0, int nq,
                   int heads, int kvheads, float scale, bool causal, VoltaKv kv, cudaStream_t s) {
    if (heads <= 0 || kvheads <= 0 || heads % kvheads || nq <= 0 || kv == VoltaKv::q8)
        throw std::invalid_argument("volta_prefill: invalid shape or KV kind");
    if (kv == VoltaKv::tq3) {
        if (causal) go<true, KV_TQ3>(q, kc, vc, y, dseq0, nq, heads, kvheads, scale, s);
        else go<false, KV_TQ3>(q, kc, vc, y, dseq0, nq, heads, kvheads, scale, s);
    } else if (causal) {
        go<true, KV_BF16>(q, kc, vc, y, dseq0, nq, heads, kvheads, scale, s);
    } else {
        go<false, KV_BF16>(q, kc, vc, y, dseq0, nq, heads, kvheads, scale, s);
    }
}

int volta_prefill_rows() { return pref_shape_v70() ? v70p::V70::ROWS : v70p::V75::ROWS; }

void volta_prefill_bidir_varlen(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, int v_stride,
                                __nv_bfloat16 * y, const int * tiles, int ntiles, int heads, int kvheads, float scale,
                                cudaStream_t s) {
    if (heads <= 0 || kvheads <= 0 || heads % kvheads || v_stride % 8)
        throw std::invalid_argument("volta_prefill_bidir_varlen: invalid shape or V stride");
    if (pref_shape_v70()) {
        static tqllm_dev::PerDevice opt_in;
        opt_in.once([&] { tqllm_dev::set_dyn_smem(attn_prefill_v70_k<v70p::V70, false, KV_BF16>, v70p::V70::SMEM, "attn_prefill_v70_k"); });
        for (int t0 = 0; t0 < ntiles; t0 += 65535) {
            const int nt = std::min(65535, ntiles - t0);
            attn_prefill_v70_k<v70p::V70, false, KV_BF16><<<dim3(kvheads, nt), v70p::V70::NW * 32, v70p::V70::SMEM, s>>>(
                q, kc, vc, y, nullptr, 0, heads, kvheads, scale, tiles + 3 * size_t(t0), v_stride);
        }
    } else {
        static tqllm_dev::PerDevice opt_in75;
        opt_in75.once([&] { tqllm_dev::set_dyn_smem(attn_prefill_v70_k<v70p::V75, false, KV_BF16>, v70p::V75::SMEM, "attn_prefill_v70_k"); });
        for (int t0 = 0; t0 < ntiles; t0 += 65535) {
            const int nt = std::min(65535, ntiles - t0);
            attn_prefill_v70_k<v70p::V75, false, KV_BF16><<<dim3(kvheads, nt), v70p::V75::NW * 32, v70p::V75::SMEM, s>>>(
                q, kc, vc, y, nullptr, 0, heads, kvheads, scale, tiles + 3 * size_t(t0), v_stride);
        }
    }
}

}  // namespace tqllm_cuda
