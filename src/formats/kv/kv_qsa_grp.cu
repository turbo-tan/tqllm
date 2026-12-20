// Grouped-Q tensor-core QSA kernels for G == 8 (split from kv_qsa.cu).
#include "attn_route.hpp"
#include "attn_volta_common.cuh"
#include "common.cuh"
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

namespace tqllm_cuda {
namespace {
void ck(cudaError_t e, int line = __builtin_LINE()) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(cudaGetErrorString(e)) + " (kv_qsa_grp.cu:" + std::to_string(line) + ")");
}
namespace qsatc {
constexpr int D = 256, TK = 32, QP = D + 8, KP = D + 8, PP = TK + 8;
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    tqllm_dev::mma_f32_bf16_k16r(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ uint32_t pack2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return uint32_t(__bfloat16_as_ushort(lo)) | (uint32_t(__bfloat16_as_ushort(hi)) << 16);
}
__device__ __forceinline__ void cp16(void * dst, const void * src, bool on) {
    tqllm_dev::cp_async_cg16(dst, src, on ? 16 : 0);
}
__device__ __forceinline__ void cp_commit() { tqllm_dev::cp_async_commit(); }
__device__ __forceinline__ void cp_wait1() { tqllm_dev::cp_async_wait<1>(); }
}  // namespace qsatc

namespace qsagrp {
constexpr int H_SZ = 8192, H_MASK = H_SZ - 1, TK_G = 16, PP_G = TK_G + 8, BK_G = 4;
constexpr size_t union_smem_bytes() { return size_t(H_SZ) * 2 * sizeof(uint32_t) + 96; }
constexpr size_t grp_smem_bytes(int q_grp, int g = 8) {
    using namespace qsatc;
    const int nr = q_grp * g;
    return size_t(nr * QP + 2 * TK_G * KP + nr * PP_G) * 2 + size_t(2 * nr * TK_G + 3 * nr) * 4 + size_t(4 * BK_G) * 4;
}
constexpr int TK_G32 = 32, BK_G32 = 8;
constexpr size_t grp32_smem_bytes() {
    return size_t(32 * 256 * 3) * 2 + size_t(3 * 32 + 4 * BK_G32) * 4;
}
constexpr int TK_G8 = 32, BK_G8 = 8;
constexpr size_t grp8_smem_bytes() {
    return size_t(64 * 256 + 2 * TK_G8 * 256 + 64 * TK_G8) * 2 + size_t(3 * 64 + 4 * BK_G8) * 4;
}
constexpr int V70_TILE = 64, V70_BK = V70_TILE / 4;
constexpr size_t v70_grp_smem_bytes(int q_grp, int g = 8) {
    const int nr = q_grp * g, qs = 256 + 8, ks = 256 + 8, scs = V70_TILE + 4, ps = V70_TILE + 8;
    const size_t off_t = size_t(nr) * qs * 2;
    const size_t off_sc = off_t + size_t(V70_TILE) * ks * 2;
    const size_t off_p = off_sc + size_t(nr) * scs * 4;
    const size_t off_st = off_p + size_t(nr) * ps * 2;
    const size_t off_cb = off_st + 3 * size_t(nr) * 4;
    const size_t off_rid = off_cb + 4 * size_t(V70_BK) * 4;
    return off_rid + 16 * 16 * 4;
}
}  // namespace qsagrp

// Block-level union across Q_GRP consecutive queries (blk = pos >> 2, Q_GRP <= 8 fits 32-bit mask).
template<int Q_GRP>
__global__ void __launch_bounds__(256) qsa_group_union_k(
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid,
    int width, int first_cells, int tokens,
    uint32_t * __restrict__ out_blk, uint32_t * __restrict__ out_mask, int * __restrict__ out_len, int out_stride) {
    using namespace qsagrp;
    static_assert(Q_GRP == 4 || Q_GRP == 8, "qsa_group_union_k supports Q_GRP 4 or 8");
    extern __shared__ uint64_t u_sm64[];
    uint32_t * h_blk = reinterpret_cast<uint32_t *>(u_sm64);
    uint32_t * h_msk = h_blk + H_SZ;
    __shared__ int warp_tot[8], warp_off[8], total_s, ovf_s;
    const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < H_SZ; i += 256) { h_blk[i] = 0xffffffffu; h_msk[i] = 0u; }
    if (tid == 0) ovf_s = 0;
    __syncthreads();
    const int t0 = g * Q_GRP, nt = min(Q_GRP, tokens - t0);
    for (int q = 0; q < nt; ++q) {
        const int cells_q = first_cells + t0 + q;
        const int32_t * pos_q = positions + int64_t(t0 + q) * width;
        const uint8_t * val_q = valid + int64_t(t0 + q) * width;
        for (int r = tid; r < width; r += 256) {
            if (!val_q[r]) continue;
            const int pos = pos_q[r];
            if (pos < 0 || pos >= cells_q) continue;
            const uint32_t blk = uint32_t(pos) >> 2, sub = uint32_t(pos) & 3u;
            const uint32_t bit = 1u << (q * 4 + sub);
            uint32_t slot = (blk ^ (blk >> 13)) & H_MASK;
            int tries = 0;
            while (tries < H_SZ) {
                const uint32_t old = atomicCAS(&h_blk[slot], 0xffffffffu, blk);
                if (old == 0xffffffffu || old == blk) { atomicOr(&h_msk[slot], bit); break; }
                slot = (slot + 1) & H_MASK;
                ++tries;
            }
            if (tries >= H_SZ) atomicExch(&ovf_s, 1);
        }
    }
    __syncthreads();
    if (ovf_s) { if (tid == 0) out_len[g] = -1; return; }
    // Snapshot into registers so sorting in u_sm64 produces a deterministic blk order across runs.
    uint64_t my_kv[H_SZ / 256];
    int my_cnt = 0;
    for (int base = 0; base < H_SZ; base += 256) {
        const uint32_t b = h_blk[base + tid];
        if (b != 0xffffffffu) my_kv[my_cnt++] = (uint64_t(b) << 32) | uint64_t(h_msk[base + tid]);
    }
    int inc = my_cnt;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) warp_tot[warp] = inc;
    const int prev = __shfl_up_sync(0xffffffffu, inc, 1);
    const int ex = lane == 0 ? 0 : prev;
    __syncthreads();
    if (warp == 0) {
        int x = lane < 8 ? warp_tot[lane] : 0;
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane < 8) warp_off[lane] = x - warp_tot[lane];
        if (lane == 7) total_s = x;
    }
    __syncthreads();
    if (total_s == 0) { if (tid == 0) out_len[g] = 0; return; }
    const int dst = warp_off[warp] + ex;
    int sn = 1;
    while (sn < total_s) sn <<= 1;
    for (int i = 0; i < my_cnt; ++i) u_sm64[dst + i] = my_kv[i];
    for (int i = total_s + tid; i < sn; i += 256) u_sm64[i] = ~0ull;
    __syncthreads();
    const int pairs = sn >> 1;
    for (int k = 2; k <= sn; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < pairs; p += 256) {
                const int low = p & (j - 1);
                const int i = ((p - low) << 1) | low;
                const int ixj = i + j;
                const uint64_t a = u_sm64[i], b = u_sm64[ixj];
                const bool swap = ((i & k) == 0) ? (a > b) : (a < b);
                if (swap) { u_sm64[i] = b; u_sm64[ixj] = a; }
            }
            __syncthreads();
        }
    }
    uint32_t * ob = out_blk + int64_t(g) * out_stride;
    uint32_t * om = out_mask + int64_t(g) * out_stride;
    for (int i = tid; i < total_s; i += 256) {
        const uint64_t v = u_sm64[i];
        ob[i] = uint32_t(v >> 32);
        om[i] = uint32_t(v);
    }
    if (tid == 0) out_len[g] = total_s;
}

// Volta (sm_70) grouped-Q WMMA QSA prefill kernel (G == 8, Q_GRP in {4, 8}, TILE = 64, DIM = 256, <= 96 KB SMEM).
// Matches attn_prefill_v70_k architecture: FP16 WMMA m16n16k16 with FP32 accumulators in registers, overlapped K/V loads.
template<int G = 8, int Q_GRP = 4>
__global__ void __launch_bounds__(256, 1) qsa_prefill_v70_grp_k(
    const float * __restrict__ query, const __nv_bfloat16 * __restrict__ keys,
    const __nv_bfloat16 * __restrict__ values, const uint32_t * __restrict__ grp_blk,
    const uint32_t * __restrict__ grp_mask, const int * __restrict__ grp_len, float * __restrict__ output,
    int out_stride, int width, int first_cells, int kv_heads, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace v70c;
    using namespace qsagrp;
    static_assert(G == 8 && (Q_GRP == 4 || Q_GRP == 8), "qsa_prefill_v70_grp_k supports G==8, Q_GRP in {4, 8}");
    constexpr int NW = 8, ROWS = G * Q_GRP, MT = ROWS / 16, TILE = V70_TILE, BK = V70_BK, DIM = 256;
    constexpr int QS = DIM + 8, KS = DIM + 8, SCS = TILE + 4, PS = TILE + 8, OS = DIM + 4;
    constexpr size_t OFF_T = size_t(ROWS) * QS * 2;
    constexpr size_t OFF_SC = OFF_T + size_t(TILE) * KS * 2;
    constexpr size_t OFF_P = OFF_SC + size_t(ROWS) * SCS * 4;
    constexpr size_t OFF_ST = OFF_P + size_t(ROWS) * PS * 2;
    constexpr size_t OFF_CB = OFF_ST + 3 * size_t(ROWS) * 4;
    constexpr size_t OFF_RID = OFF_CB + 4 * size_t(BK) * 4;
    constexpr size_t SMEM = OFF_RID + 16 * 16 * 4;
    static_assert(SMEM <= 96 * 1024, "V100: 96 KB shared memory limit");
    static_assert(size_t(ROWS) * OS * 4 <= OFF_SC, "output staging fits in Q / tile buffers");
    static_assert(OFF_T % 32 == 0 && OFF_SC % 32 == 0 && OFF_P % 32 == 0 && OFF_RID % 32 == 0, "WMMA alignment");

    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half * qh = reinterpret_cast<__half *>(smem_raw);
    __half * tb = reinterpret_cast<__half *>(smem_raw + OFF_T);
    float * sc = reinterpret_cast<float *>(smem_raw + OFF_SC);
    __half * ph = reinterpret_cast<__half *>(smem_raw + OFF_P);
    float * mrow = reinterpret_cast<float *>(smem_raw + OFF_ST), * lrow = mrow + ROWS, * arow = lrow + ROWS;
    uint32_t * cblk = reinterpret_cast<uint32_t *>(smem_raw + OFF_CB);
    uint32_t * cmask = cblk + 2 * BK;
    float * ridm = reinterpret_cast<float *>(smem_raw + OFF_RID);

    const int g = blockIdx.x, kv_head = blockIdx.y, t = threadIdx.x, warp = t >> 5;
    const int t0 = g * Q_GRP, nt = min(Q_GRP, tokens - t0), heads = G * kv_heads;
    const bool dense = grp_blk == nullptr;
    const float scale = rsqrtf(float(DIM));

    for (int i = t; i < ROWS * (DIM / 8); i += NW * 32) {
        const int r = i >> 5, c8 = (i & 31) << 3, qt = r / G, qh_i = r % G;
        uint4 out_h = make_uint4(0u, 0u, 0u, 0u);
        if (qt < nt) {
            const float * qp = query + (int64_t(t0 + qt) * heads + kv_head * G + qh_i) * DIM + c8;
            const float4 v0 = *reinterpret_cast<const float4 *>(qp);
            const float4 v1 = *reinterpret_cast<const float4 *>(qp + 4);
            out_h = make_uint4(h2bits(v0.x * scale, v0.y * scale), h2bits(v0.z * scale, v0.w * scale),
                               h2bits(v1.x * scale, v1.y * scale), h2bits(v1.z * scale, v1.w * scale));
        }
        *reinterpret_cast<uint4 *>(qh + r * QS + c8) = out_h;
    }
    ridm[t] = float(t / 16);
    if (t < ROWS) { mrow[t] = -CUDART_INF_F; lrow[t] = 0.f; arow[t] = 0.f; }

    const int len = dense ? min(width, first_cells + t0 + nt - 1) : grp_len[g];
    const uint32_t * blks = dense ? nullptr : grp_blk + int64_t(g) * out_stride;
    const uint32_t * masks = dense ? nullptr : grp_mask + int64_t(g) * out_stride;
    const int ntiles = len <= 0 ? 0 : (dense ? ((len + TILE - 1) / TILE) : ((len + BK - 1) / BK));
    if (!dense && t < BK) {
        cblk[t] = t < len ? blks[t] : 0xffffffffu;
        cmask[t] = t < len ? masks[t] : 0u;
    }

    FragC o[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < 2; ++j) wm::fill_fragment(o[m][j], 0.f);
    __syncthreads();

    FragC rid;
    wm::load_matrix_sync(rid, ridm, 16, wm::mem_row_major);

    constexpr uint32_t kSubMask = (Q_GRP == 8) ? 0x11111111u : 0x1111u;
    auto load_tile = [&](uint4 (&reg)[8], const __nv_bfloat16 * src, int tile_u, int buf_idx) {
        const uint32_t * cb = cblk + buf_idx * BK, * cm = cmask + buf_idx * BK;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = t + j * 256, p = i >> 5, x = i & 31;
            bool on = false;
            int pos = 0;
            if (dense) {
                pos = tile_u * TILE + p;
                on = pos < len;
            } else {
                const int bi = p >> 2, sub = p & 3;
                const uint32_t blk = cb[bi];
                on = (blk != 0xffffffffu) && ((cm[bi] & (kSubMask << sub)) != 0u);
                pos = on ? int(blk * 4 + sub) : 0;
            }
            reg[j] = on ? *reinterpret_cast<const uint4 *>(src + (int64_t(pos) * kv_heads + kv_head) * DIM + x * 8)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_tile = [&](const uint4 (&reg)[8]) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = t + j * 256, p = i >> 5, x = i & 31;
            *reinterpret_cast<uint4 *>(tb + p * KS + x * 8) = bf8_h8(reg[j], 1.f);
        }
    };

    uint4 kr[8], vr[8];
    if (ntiles > 0) load_tile(kr, keys, 0, 0);

    for (int u = 0; u < ntiles; ++u) {
        const int b = u & 1;
        store_tile(kr);
        __syncthreads();
        load_tile(vr, values, u, b);
        if (!dense && u + 1 < ntiles && t < BK) {
            const int ni = (u + 1) * BK + t;
            cblk[(b ^ 1) * BK + t] = ni < len ? blks[ni] : 0xffffffffu;
            cmask[(b ^ 1) * BK + t] = ni < len ? masks[ni] : 0u;
        }
        if constexpr (MT == 2) {
            const int m = warp >> 2, n = warp & 3;
            FragC c0;
            wm::fill_fragment(c0, 0.f);
#pragma unroll 4
            for (int k = 0; k < DIM / 16; ++k) {
                FragA a;
                FragBc b0;
                wm::load_matrix_sync(a, qh + m * 16 * QS + k * 16, QS);
                wm::load_matrix_sync(b0, tb + n * 16 * KS + k * 16, KS);
                wm::mma_sync(c0, a, b0, c0);
            }
            wm::store_matrix_sync(sc + m * 16 * SCS + n * 16, c0, SCS, wm::mem_row_major);
        } else {
            const int m = warp >> 1, n0 = (warp & 1) * 2;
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
        __syncthreads();  // S complete; K no longer read, next cblk/cmask visible
        store_tile(vr);
        {
            constexpr int TPR = 256 / ROWS, KPT = TILE / TPR;
            const int r = t / TPR, qn = t % TPR, qt = r / G;
            const float * row = sc + r * SCS + qn;
            const uint32_t * cb = cblk + b * BK, * cm = cmask + b * BK;
            const int lim_q = first_cells + t0 + qt;
            const uint32_t sub = uint32_t(qn & 3), bit_shift = uint32_t(qt * 4) + sub;
            float v[KPT], mx = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < KPT; ++i) {
                const int k_col = qn + TPR * i;
                bool hit = false;
                if (dense) {
                    const int dpos = u * TILE + k_col;
                    hit = (qt < nt) && (dpos < lim_q) && (dpos < width);
                } else {
                    const int bi = k_col >> 2;
                    hit = (qt < nt) && (cb[bi] != 0xffffffffu) && (((cm[bi] >> bit_shift) & 1u) != 0u);
                }
                v[i] = hit ? row[TPR * i] : -CUDART_INF_F;
                mx = fmaxf(mx, v[i]);
            }
#pragma unroll
            for (int off = 1; off < TPR; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mold = mrow[r], mnew = fmaxf(mold, mx);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < KPT; ++i) {
                const float e = v[i] > -CUDART_INF_F ? __expf(v[i] - mnew) : 0.f;
                ph[r * PS + qn + TPR * i] = __float2half_rn(e);
                sum += e;
            }
#pragma unroll
            for (int off = 1; off < TPR; off <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            __syncwarp();
            if (qn == 0) {
                const float alpha = mold > -CUDART_INF_F ? __expf(mold - mnew) : 0.f;
                arow[r] = alpha;
                lrow[r] = lrow[r] * alpha + sum;
                mrow[r] = mnew;
            }
        }
        __syncthreads();  // V and P complete
        if (u + 1 < ntiles) load_tile(kr, keys, u + 1, b ^ 1);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < rid.num_elements; ++i) o[m][j].x[i] *= arow[m * 16 + int(rid.x[i])];
#pragma unroll
        for (int kk = 0; kk < TILE / 16; ++kk) {
            FragBr bfrag[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) wm::load_matrix_sync(bfrag[j], tb + kk * 16 * KS + (warp * 2 + j) * 16, KS);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                FragA a;
                wm::load_matrix_sync(a, ph + m * 16 * PS + kk * 16, PS);
#pragma unroll
                for (int j = 0; j < 2; ++j) wm::mma_sync(o[m][j], a, bfrag[j], o[m][j]);
            }
        }
        __syncthreads();  // tb and ph rewritten by next tile
    }

    if (t < ROWS) arow[t] = lrow[t] > 0.f ? 1.f / lrow[t] : 0.f;
    __syncthreads();
    float * obuf = reinterpret_cast<float *>(smem_raw);
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < rid.num_elements; ++i) o[m][j].x[i] *= arow[m * 16 + int(rid.x[i])];
            wm::store_matrix_sync(obuf + m * 16 * OS + (warp * 2 + j) * 16, o[m][j], OS, wm::mem_row_major);
        }
    __syncthreads();
    for (int i = t; i < ROWS * (DIM / 4); i += NW * 32) {
        const int rr = i >> 6, d = (i & 63) << 2, qt = rr / G, qh_i = rr % G;
        if (qt < nt) {
            *reinterpret_cast<float4 *>(output + (int64_t(t0 + qt) * heads + kv_head * G + qh_i) * DIM + d) =
                make_float4(obuf[rr * OS + d], obuf[rr * OS + d + 1], obuf[rr * OS + d + 2], obuf[rr * OS + d + 3]);
        }
    }
#endif
}

template<int G = 8, int Q_GRP = 4>
__global__ void __launch_bounds__(256, 2) qsa_prefill_tc_grp32_k(
    const float * __restrict__ query, const __nv_bfloat16 * __restrict__ keys,
    const __nv_bfloat16 * __restrict__ values, const uint32_t * __restrict__ grp_blk,
    const uint32_t * __restrict__ grp_mask, const int * __restrict__ grp_len, float * __restrict__ output,
    int out_stride, int width, int first_cells, int kv_heads, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace qsatc;
    using namespace qsagrp;
    static_assert(G == 8 && Q_GRP == 4, "qsa_prefill_tc_grp32_k supports G==8, Q_GRP==4");
    constexpr int NR = 32, TK = TK_G32, BK = BK_G32, DW = D / 8, NPASS = 2, JT = 4;
    auto swz256 = [](int r, int col) { return col ^ ((r & 7) << 3); };
    extern __shared__ __align__(16) unsigned char sm_raw[];
    __nv_bfloat16 * Qs = reinterpret_cast<__nv_bfloat16 *>(sm_raw);
    __nv_bfloat16 * Ks = Qs + NR * D;
    __nv_bfloat16 * Vs = Ks + TK * D;
    float * Ss = reinterpret_cast<float *>(Ks);
    __nv_bfloat16 * Ps = reinterpret_cast<__nv_bfloat16 *>(Ss + NR * TK);
    float * mrow = reinterpret_cast<float *>(Vs + TK * D), * lrow = mrow + NR, * arow = lrow + NR;
    uint32_t * cblk = reinterpret_cast<uint32_t *>(arow + NR);
    uint32_t * cmask = cblk + 2 * BK;
    const int g = blockIdx.x, kv_head = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gr = lane >> 2, tq = lane & 3;
    const int t0 = g * Q_GRP, nt = min(Q_GRP, tokens - t0), heads = G * kv_heads;
    const bool dense = grp_blk == nullptr;
    const float scale = rsqrtf(float(D));
    for (int i = tid; i < NR * (D / 8); i += 256) {
        const int r = i >> 5, c8 = (i & 31) << 3, qt = r / G, qh = r % G;
        __nv_bfloat16 tmp[8];
        if (qt < nt) {
            const float * qp = query + (int64_t(t0 + qt) * heads + kv_head * G + qh) * D + c8;
            const float4 v0 = *reinterpret_cast<const float4 *>(qp);
            const float4 v1 = *reinterpret_cast<const float4 *>(qp + 4);
            tmp[0] = __float2bfloat16(v0.x * scale); tmp[1] = __float2bfloat16(v0.y * scale);
            tmp[2] = __float2bfloat16(v0.z * scale); tmp[3] = __float2bfloat16(v0.w * scale);
            tmp[4] = __float2bfloat16(v1.x * scale); tmp[5] = __float2bfloat16(v1.y * scale);
            tmp[6] = __float2bfloat16(v1.z * scale); tmp[7] = __float2bfloat16(v1.w * scale);
        } else {
            *reinterpret_cast<uint4 *>(tmp) = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4 *>(Qs + r * D + swz256(r, c8)) = *reinterpret_cast<const uint4 *>(tmp);
    }
    if (tid < NR) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; arow[tid] = 0.f; }
    const int len = dense ? min(width, first_cells + t0 + nt - 1) : grp_len[g];
    const uint32_t * blks = dense ? nullptr : grp_blk + int64_t(g) * out_stride;
    const uint32_t * masks = dense ? nullptr : grp_mask + int64_t(g) * out_stride;
    if (!dense && tid < BK) {
        cblk[tid] = tid < len ? blks[tid] : 0xffffffffu;
        cmask[tid] = tid < len ? masks[tid] : 0u;
    }
    __syncthreads();
    float acc[NPASS][JT][4];
#pragma unroll
    for (int p = 0; p < NPASS; ++p)
#pragma unroll
        for (int j = 0; j < JT; ++j)
            acc[p][j][0] = acc[p][j][1] = acc[p][j][2] = acc[p][j][3] = 0.f;
    const int ntiles = dense ? ((len + TK - 1) / TK) : ((len + BK - 1) / BK);
    auto issue = [&](__nv_bfloat16 * dst, const __nv_bfloat16 * src, int tile_idx) {
        const int b = tile_idx & 1;
        const uint32_t * cb = cblk + b * BK, * cm = cmask + b * BK;
        for (int i = tid; i < TK * (D / 8); i += 256) {
            const int r = i >> 5, c8 = (i & 31) << 3;
            bool on = false;
            int pos = 0;
            if (dense) {
                pos = tile_idx * TK + r;
                on = pos < len;
                if (!on) pos = 0;
            } else {
                const uint32_t blk = cb[r >> 2], sub = uint32_t(r & 3);
                on = (blk != 0xffffffffu) && ((cm[r >> 2] & (0x1111u << sub)) != 0);
                pos = on ? int(blk * 4 + sub) : 0;
            }
            cp16(dst + r * D + swz256(r, c8), src + (int64_t(pos) * kv_heads + kv_head) * D + c8, on);
        }
        cp_commit();
    };
    if (ntiles > 0) { issue(Ks, keys, 0); issue(Vs, values, 0); }
    for (int tile = 0; tile < ntiles; ++tile) {
        const int b = tile & 1;
        const bool more = tile + 1 < ntiles;
        cp_wait1();
        __syncthreads();
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        const int mw = warp >> 2, nw = warp & 3, n0 = nw * 8;
        const int qrow = mw * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, krow = n0 + (lane & 7);
        const int qcol0 = (lane >> 4) * 8, kcol0 = ((lane >> 3) & 1) * 8;
#pragma unroll 4
        for (int k0 = 0; k0 < D; k0 += 16) {
            uint32_t a[4], b0, b1, t2, t3;
            tqllm_dev::ldsm_r<4, false>(a[0], a[1], a[2], a[3], Qs + qrow * D + swz256(lane & 7, k0 + qcol0));
            tqllm_dev::ldsm_r<2, false>(b0, b1, t2, t3, Ks + krow * D + swz256(lane & 7, k0 + kcol0));
            mma16816(c, a, b0, b1);
        }
        if (!dense && more && tid < BK) {
            const int ni = (tile + 1) * BK + tid;
            cblk[(b ^ 1) * BK + tid] = ni < len ? blks[ni] : 0xffffffffu;
            cmask[(b ^ 1) * BK + tid] = ni < len ? masks[ni] : 0u;
        }
        __syncthreads();
        {
            const int r0 = mw * 16 + gr;
            Ss[r0 * TK + n0 + tq * 2] = c[0]; Ss[r0 * TK + n0 + tq * 2 + 1] = c[1];
            Ss[(r0 + 8) * TK + n0 + tq * 2] = c[2]; Ss[(r0 + 8) * TK + n0 + tq * 2 + 1] = c[3];
        }
        __syncthreads();
        const int k_col = lane;
        const uint32_t em_blk = dense ? 0u : cblk[b * BK + (k_col >> 2)];
        const uint32_t em_msk = dense ? 0u : cmask[b * BK + (k_col >> 2)];
        const int sub_col = k_col & 3, dense_pos = tile * TK + k_col;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp + rr * 8, qt = r / G;
            const bool hit = dense ? (qt < nt && dense_pos < first_cells + t0 + qt && dense_pos < width)
                                   : (em_blk != 0xffffffffu && ((em_msk >> (qt * 4 + sub_col)) & 1u));
            const float sv = hit ? Ss[r * TK + k_col] : -INFINITY;
            float mx = sv;
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = mrow[r], m_new = fmaxf(m_old, mx);
            const float p = m_new == -INFINITY ? 0.f : __expf(sv - m_new);
            float sum = p;
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            Ps[r * TK + k_col] = __float2bfloat16(p);
            if (k_col == 0) {
                const float alpha = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                arow[r] = alpha; lrow[r] = lrow[r] * alpha + sum; mrow[r] = m_new;
            }
        }
        tqllm_dev::cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (int p = 0; p < NPASS; ++p) {
            const float al0 = arow[p * 16 + gr], al1 = arow[p * 16 + gr + 8];
#pragma unroll
            for (int j = 0; j < JT; ++j) {
                acc[p][j][0] *= al0; acc[p][j][1] *= al0; acc[p][j][2] *= al1; acc[p][j][3] *= al1;
            }
        }
        uint32_t ap[NPASS][2][4];
#pragma unroll
        for (int p = 0; p < NPASS; ++p) {
            const int prow = p * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                tqllm_dev::ldsm_r<4, false>(ap[p][ks][0], ap[p][ks][1], ap[p][ks][2], ap[p][ks][3], Ps + prow * TK + ks * 16 + qcol0);
        }
        __syncthreads();
        if (more) issue(Ks, keys, tile + 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vrow = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
            for (int jb = 0; jb < JT / 2; ++jb) {
                const int vcol = warp * DW + jb * 16 + qcol0;
                uint32_t b0, b1, b2, b3;
                tqllm_dev::ldsm_r<4, true>(b0, b1, b2, b3, Vs + vrow * D + swz256(lane & 7, vcol));
#pragma unroll
                for (int p = 0; p < NPASS; ++p) {
                    mma16816(acc[p][jb * 2 + 0], ap[p][ks], b0, b1);
                    mma16816(acc[p][jb * 2 + 1], ap[p][ks], b2, b3);
                }
            }
        }
        __syncthreads();
        if (more) issue(Vs, values, tile + 1);
    }
    tqllm_dev::cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        const float il0 = lrow[p * 16 + gr] > 0.f ? 1.f / lrow[p * 16 + gr] : 0.f;
        const float il1 = lrow[p * 16 + gr + 8] > 0.f ? 1.f / lrow[p * 16 + gr + 8] : 0.f;
        const int qt0 = p * 2, qt1 = p * 2 + 1;
#pragma unroll
        for (int j = 0; j < JT; ++j) {
            const int d = warp * DW + j * 8 + tq * 2;
            if (qt0 < nt) { float * o = output + (int64_t(t0 + qt0) * heads + kv_head * G + gr) * D + d; o[0] = acc[p][j][0] * il0; o[1] = acc[p][j][1] * il0; }
            if (qt1 < nt) { float * o = output + (int64_t(t0 + qt1) * heads + kv_head * G + gr) * D + d; o[0] = acc[p][j][2] * il1; o[1] = acc[p][j][3] * il1; }
        }
    }
#endif
}

template<int G = 8, int Q_GRP = 8>
__global__ void __launch_bounds__(256) qsa_prefill_tc_grp8_k(
    const float * __restrict__ query, const __nv_bfloat16 * __restrict__ keys,
    const __nv_bfloat16 * __restrict__ values, const uint32_t * __restrict__ grp_blk,
    const uint32_t * __restrict__ grp_mask, const int * __restrict__ grp_len, float * __restrict__ output,
    int out_stride, int width, int first_cells, int kv_heads, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace qsatc;
    using namespace qsagrp;
    static_assert(G == 8 && Q_GRP == 8, "qsa_prefill_tc_grp8_k supports G==8, Q_GRP==8");
    constexpr int NR = 64, TK = TK_G8, BK = BK_G8, DW = D / 8, NPASS = 4, JT = 4;
    auto swz256 = [](int r, int col) { return col ^ ((r & 7) << 3); };
    extern __shared__ __align__(16) unsigned char sm_raw[];
    __nv_bfloat16 * Qs = reinterpret_cast<__nv_bfloat16 *>(sm_raw);
    __nv_bfloat16 * Ks = Qs + NR * D;
    __nv_bfloat16 * Vs = Ks + TK * D;
    float * Ss = reinterpret_cast<float *>(Ks);
    __nv_bfloat16 * Ps = Vs + TK * D;
    float * mrow = reinterpret_cast<float *>(Ps + NR * TK), * lrow = mrow + NR, * arow = lrow + NR;
    uint32_t * cblk = reinterpret_cast<uint32_t *>(arow + NR);
    uint32_t * cmask = cblk + 2 * BK;
    const int g = blockIdx.x, kv_head = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gr = lane >> 2, tq = lane & 3;
    const int t0 = g * Q_GRP, nt = min(Q_GRP, tokens - t0), heads = G * kv_heads;
    const bool dense = grp_blk == nullptr;
    const float scale = rsqrtf(float(D));
    for (int i = tid; i < NR * (D / 8); i += 256) {
        const int r = i >> 5, c8 = (i & 31) << 3, qt = r / G, qh = r % G;
        __nv_bfloat16 tmp[8];
        if (qt < nt) {
            const float * qp = query + (int64_t(t0 + qt) * heads + kv_head * G + qh) * D + c8;
            const float4 v0 = *reinterpret_cast<const float4 *>(qp);
            const float4 v1 = *reinterpret_cast<const float4 *>(qp + 4);
            tmp[0] = __float2bfloat16(v0.x * scale); tmp[1] = __float2bfloat16(v0.y * scale);
            tmp[2] = __float2bfloat16(v0.z * scale); tmp[3] = __float2bfloat16(v0.w * scale);
            tmp[4] = __float2bfloat16(v1.x * scale); tmp[5] = __float2bfloat16(v1.y * scale);
            tmp[6] = __float2bfloat16(v1.z * scale); tmp[7] = __float2bfloat16(v1.w * scale);
        } else {
            *reinterpret_cast<uint4 *>(tmp) = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4 *>(Qs + r * D + swz256(r, c8)) = *reinterpret_cast<const uint4 *>(tmp);
    }
    if (tid < NR) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; arow[tid] = 0.f; }
    const int len = dense ? min(width, first_cells + t0 + nt - 1) : grp_len[g];
    const uint32_t * blks = dense ? nullptr : grp_blk + int64_t(g) * out_stride;
    const uint32_t * masks = dense ? nullptr : grp_mask + int64_t(g) * out_stride;
    if (!dense && tid < BK) {
        cblk[tid] = tid < len ? blks[tid] : 0xffffffffu;
        cmask[tid] = tid < len ? masks[tid] : 0u;
    }
    __syncthreads();
    float acc[NPASS][JT][4];
#pragma unroll
    for (int p = 0; p < NPASS; ++p)
#pragma unroll
        for (int j = 0; j < JT; ++j)
            acc[p][j][0] = acc[p][j][1] = acc[p][j][2] = acc[p][j][3] = 0.f;
    const int ntiles = dense ? ((len + TK - 1) / TK) : ((len + BK - 1) / BK);
    auto issue = [&](__nv_bfloat16 * dst, const __nv_bfloat16 * src, int tile_idx) {
        const int b = tile_idx & 1;
        const uint32_t * cb = cblk + b * BK, * cm = cmask + b * BK;
        for (int i = tid; i < TK * (D / 8); i += 256) {
            const int r = i >> 5, c8 = (i & 31) << 3;
            bool on = false;
            int pos = 0;
            if (dense) {
                pos = tile_idx * TK + r;
                on = pos < len;
                if (!on) pos = 0;
            } else {
                const uint32_t blk = cb[r >> 2], sub = uint32_t(r & 3);
                on = (blk != 0xffffffffu) && ((cm[r >> 2] & (0x11111111u << sub)) != 0);
                pos = on ? int(blk * 4 + sub) : 0;
            }
            cp16(dst + r * D + swz256(r, c8), src + (int64_t(pos) * kv_heads + kv_head) * D + c8, on);
        }
        cp_commit();
    };
    if (ntiles > 0) { issue(Ks, keys, 0); issue(Vs, values, 0); }
    for (int tile = 0; tile < ntiles; ++tile) {
        const int b = tile & 1;
        const bool more = tile + 1 < ntiles;
        cp_wait1();
        __syncthreads();
        float c[2][4] = {};
        const int mw = warp >> 1, nw = warp & 1, n0 = nw * 8;
        const int qrow = mw * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int qcol0 = (lane >> 4) * 8, kcol0 = ((lane >> 3) & 1) * 8;
#pragma unroll 4
        for (int k0 = 0; k0 < D; k0 += 16) {
            uint32_t a[4];
            tqllm_dev::ldsm_r<4, false>(a[0], a[1], a[2], a[3], Qs + qrow * D + swz256(lane & 7, k0 + qcol0));
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int krow = nt * 16 + n0 + (lane & 7);
                uint32_t b0, b1, t2, t3;
                tqllm_dev::ldsm_r<2, false>(b0, b1, t2, t3, Ks + krow * D + swz256(lane & 7, k0 + kcol0));
                mma16816(c[nt], a, b0, b1);
            }
        }
        if (!dense && more && tid < BK) {
            const int ni = (tile + 1) * BK + tid;
            cblk[(b ^ 1) * BK + tid] = ni < len ? blks[ni] : 0xffffffffu;
            cmask[(b ^ 1) * BK + tid] = ni < len ? masks[ni] : 0u;
        }
        __syncthreads();
        {
            const int r0 = mw * 16 + gr;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                Ss[r0 * TK + nt * 16 + n0 + tq * 2] = c[nt][0];
                Ss[r0 * TK + nt * 16 + n0 + tq * 2 + 1] = c[nt][1];
                Ss[(r0 + 8) * TK + nt * 16 + n0 + tq * 2] = c[nt][2];
                Ss[(r0 + 8) * TK + nt * 16 + n0 + tq * 2 + 1] = c[nt][3];
            }
        }
        __syncthreads();
        const int k_col = lane;
        const uint32_t em_blk = dense ? 0u : cblk[b * BK + (k_col >> 2)];
        const uint32_t em_msk = dense ? 0u : cmask[b * BK + (k_col >> 2)];
        const int sub_col = k_col & 3, dense_pos = tile * TK + k_col;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int r = warp + rr * 8, qt = r / G;
            const bool hit = dense ? (qt < nt && dense_pos < first_cells + t0 + qt && dense_pos < width)
                                   : (em_blk != 0xffffffffu && ((em_msk >> (qt * 4 + sub_col)) & 1u));
            const float sv = hit ? Ss[r * TK + k_col] : -INFINITY;
            float mx = sv;
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = mrow[r], m_new = fmaxf(m_old, mx);
            const float p = m_new == -INFINITY ? 0.f : __expf(sv - m_new);
            float sum = p;
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            Ps[r * TK + k_col] = __float2bfloat16(p);
            __syncwarp();
            if (k_col == 0) {
                const float alpha = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                arow[r] = alpha; lrow[r] = lrow[r] * alpha + sum; mrow[r] = m_new;
            }
        }
        tqllm_dev::cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (int p = 0; p < NPASS; ++p) {
            const float al0 = arow[p * 16 + gr], al1 = arow[p * 16 + gr + 8];
#pragma unroll
            for (int j = 0; j < JT; ++j) {
                acc[p][j][0] *= al0; acc[p][j][1] *= al0; acc[p][j][2] *= al1; acc[p][j][3] *= al1;
            }
        }
        if (more) issue(Ks, keys, tile + 1);
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            uint32_t ap[NPASS][4];
#pragma unroll
            for (int p = 0; p < NPASS; ++p) {
                const int prow = p * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                tqllm_dev::ldsm_r<4, false>(ap[p][0], ap[p][1], ap[p][2], ap[p][3], Ps + prow * TK + kt * 16 + qcol0);
            }
            const int vrow = kt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
            for (int jb = 0; jb < JT / 2; ++jb) {
                const int vcol = warp * DW + jb * 16 + qcol0;
                uint32_t b0, b1, b2, b3;
                tqllm_dev::ldsm_r<4, true>(b0, b1, b2, b3, Vs + vrow * D + swz256(lane & 7, vcol));
#pragma unroll
                for (int p = 0; p < NPASS; ++p) {
                    mma16816(acc[p][jb * 2 + 0], ap[p], b0, b1);
                    mma16816(acc[p][jb * 2 + 1], ap[p], b2, b3);
                }
            }
        }
        __syncthreads();
        if (more) issue(Vs, values, tile + 1);
    }
    tqllm_dev::cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        const float il0 = lrow[p * 16 + gr] > 0.f ? 1.f / lrow[p * 16 + gr] : 0.f;
        const float il1 = lrow[p * 16 + gr + 8] > 0.f ? 1.f / lrow[p * 16 + gr + 8] : 0.f;
        const int qt0 = p * 2, qt1 = p * 2 + 1;
#pragma unroll
        for (int j = 0; j < JT; ++j) {
            const int d = warp * DW + j * 8 + tq * 2;
            if (qt0 < nt) { float * o = output + (int64_t(t0 + qt0) * heads + kv_head * G + gr) * D + d; o[0] = acc[p][j][0] * il0; o[1] = acc[p][j][1] * il0; }
            if (qt1 < nt) { float * o = output + (int64_t(t0 + qt1) * heads + kv_head * G + gr) * D + d; o[0] = acc[p][j][2] * il1; o[1] = acc[p][j][3] * il1; }
        }
    }
#endif
}

// Q_GRP-token (4 or 8) grouped sparse/dense QSA tensor-core kernel for G=8, TK=16.
// When grp_blk != nullptr: iterates unique 4-cell blocks (ratio=4 coalesced); when grp_blk == nullptr: dense causal.
template<int G = 8, int Q_GRP = 4>
__global__ void __launch_bounds__(Q_GRP * 64) qsa_prefill_tc_grp_k(
    const float * __restrict__ query, const __nv_bfloat16 * __restrict__ keys,
    const __nv_bfloat16 * __restrict__ values, const uint32_t * __restrict__ grp_blk,
    const uint32_t * __restrict__ grp_mask, const int * __restrict__ grp_len, float * __restrict__ output,
    int out_stride, int width, int first_cells, int kv_heads, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace qsatc;
    using namespace qsagrp;
    static_assert(G == 8 && (Q_GRP == 4 || Q_GRP == 8), "qsa_prefill_tc_grp_k supports G==8, Q_GRP in {4, 8}");
    constexpr int NW = Q_GRP * 2, NTW = NW * 32, DW = D / NW, JT = DW / 8, NR = Q_GRP * G, NPASS = NR / 16;
    extern __shared__ __align__(16) unsigned char sm_raw[];
    __nv_bfloat16 * Qs = reinterpret_cast<__nv_bfloat16 *>(sm_raw);
    __nv_bfloat16 * Ks = Qs + NR * QP, * Vs = Ks + TK_G * KP, * Ps = Vs + TK_G * KP;
    float * Ss = reinterpret_cast<float *>(Ps + NR * PP_G), * Ss_hi = Ss + NR * TK_G;
    float * mrow = Ss_hi + NR * TK_G, * lrow = mrow + NR, * arow = lrow + NR;
    uint32_t * cblk = reinterpret_cast<uint32_t *>(arow + NR);
    uint32_t * cmask = cblk + 2 * BK_G;
    const int g = blockIdx.x, kv_head = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gr = lane >> 2, tq = lane & 3;
    const int t0 = g * Q_GRP, nt = min(Q_GRP, tokens - t0), heads = G * kv_heads;
    const bool dense = grp_blk == nullptr;
    const float scale = rsqrtf(float(D));
    for (int i = tid; i < NR * D; i += NTW) {
        const int r = i / D, d = i % D, qt = r / G, qh = r % G;
        Qs[r * QP + d] = __float2bfloat16(qt < nt ? query[(int64_t(t0 + qt) * heads + kv_head * G + qh) * D + d] * scale : 0.f);
    }
    for (int i = tid; i < NR * PP_G; i += NTW) Ps[i] = __float2bfloat16(0.f);
    if (tid < NR) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; arow[tid] = 0.f; }
    const int len = dense ? min(width, first_cells + t0 + nt - 1) : grp_len[g];
    const uint32_t * blks = dense ? nullptr : grp_blk + int64_t(g) * out_stride;
    const uint32_t * masks = dense ? nullptr : grp_mask + int64_t(g) * out_stride;
    if (!dense && tid < BK_G) {
        cblk[tid] = tid < len ? blks[tid] : 0xffffffffu;
        cmask[tid] = tid < len ? masks[tid] : 0u;
    }
    __syncthreads();
    float acc[NPASS][JT][4];
#pragma unroll
    for (int p = 0; p < NPASS; ++p)
#pragma unroll
        for (int j = 0; j < JT; ++j)
            acc[p][j][0] = acc[p][j][1] = acc[p][j][2] = acc[p][j][3] = 0.f;
    const int ntiles = dense ? ((len + TK_G - 1) / TK_G) : ((len + BK_G - 1) / BK_G);
    constexpr uint32_t all_q_nib = (Q_GRP == 8) ? 0x11111111u : 0x1111u;
    auto issue = [&](__nv_bfloat16 * dst, const __nv_bfloat16 * src, int tile_idx) {
        const int b = tile_idx & 1;
        const uint32_t * cb = cblk + b * BK_G, * cm = cmask + b * BK_G;
        for (int i = tid; i < TK_G * (D / 8); i += NTW) {
            const int r = i >> 5, c8 = (i & 31) << 3;
            bool on = false;
            int pos = 0;
            if (dense) {
                pos = tile_idx * TK_G + r;
                on = pos < len;
                if (!on) pos = 0;
            } else {
                const uint32_t blk = cb[r >> 2], sub = uint32_t(r & 3);
                on = (blk != 0xffffffffu) && ((cm[r >> 2] & (all_q_nib << sub)) != 0);
                pos = on ? int(blk * 4 + sub) : 0;
            }
            cp16(dst + r * KP + c8, src + (int64_t(pos) * kv_heads + kv_head) * D + c8, on);
        }
        cp_commit();
    };
    if (ntiles > 0) { issue(Ks, keys, 0); issue(Vs, values, 0); }
    for (int tile = 0; tile < ntiles; ++tile) {
        const int b = tile & 1;
        const bool more = tile + 1 < ntiles;
        cp_wait1();
        __syncthreads();
        {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const int mw = warp >> 2, n0 = ((warp >> 1) & 1) * 8, kw = warp & 1;
            const int k_start = kw * (D / 2);
            const __nv_bfloat16 * qp_base = Qs + (mw * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * QP + (lane >> 4) * 8;
            const __nv_bfloat16 * kp_base = Ks + (n0 + (lane & 7)) * KP + ((lane >> 3) & 1) * 8;
#pragma unroll 4
            for (int k0 = k_start; k0 < k_start + D / 2; k0 += 16) {
                uint32_t a[4], b0, b1, t2, t3;
                tqllm_dev::ldsm_r<4, false>(a[0], a[1], a[2], a[3], qp_base + k0);
                tqllm_dev::ldsm_r<2, false>(b0, b1, t2, t3, kp_base + k0);
                mma16816(c, a, b0, b1);
            }
            float * Sdst = kw ? Ss_hi : Ss;
            const int r0 = mw * 16 + gr;
            Sdst[r0 * TK_G + n0 + tq * 2] = c[0]; Sdst[r0 * TK_G + n0 + tq * 2 + 1] = c[1];
            Sdst[(r0 + 8) * TK_G + n0 + tq * 2] = c[2]; Sdst[(r0 + 8) * TK_G + n0 + tq * 2 + 1] = c[3];
        }
        if (!dense && more && tid < BK_G) {
            const int ni = (tile + 1) * BK_G + tid;
            cblk[(b ^ 1) * BK_G + tid] = ni < len ? blks[ni] : 0xffffffffu;
            cmask[(b ^ 1) * BK_G + tid] = ni < len ? masks[ni] : 0u;
        }
        __syncthreads();
        if (more) issue(Ks, keys, tile + 1); else cp_commit();
        const int k_col = lane & 15, hhalf = lane >> 4;
        const uint32_t em_blk = dense ? 0u : cblk[b * BK_G + (k_col >> 2)];
        const uint32_t em_msk = dense ? 0u : cmask[b * BK_G + (k_col >> 2)];
        const int sub_col = k_col & 3, dense_pos = tile * TK_G + k_col;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 4 + rr * 2 + hhalf, qt = r / G;
            const bool hit = dense ? (qt < nt && dense_pos < first_cells + t0 + qt && dense_pos < width)
                                   : (em_blk != 0xffffffffu && ((em_msk >> (qt * 4 + sub_col)) & 1u));
            const float sv = hit ? (Ss[r * TK_G + k_col] + Ss_hi[r * TK_G + k_col]) : -INFINITY;
            float mx = sv;
            for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = mrow[r], m_new = fmaxf(m_old, mx);
            const float p = m_new == -INFINITY ? 0.f : __expf(sv - m_new);
            float sum = p;
            for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            Ps[r * PP_G + k_col] = __float2bfloat16(p);
            __syncwarp();
            if (k_col == 0) {
                const float alpha = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                arow[r] = alpha; lrow[r] = lrow[r] * alpha + sum; mrow[r] = m_new;
            }
        }
        cp_wait1();
        __syncthreads();
        {
#pragma unroll
            for (int p = 0; p < NPASS; ++p) {
                const float al0 = arow[p * 16 + gr], al1 = arow[p * 16 + gr + 8];
#pragma unroll
                for (int j = 0; j < JT; ++j) {
                    acc[p][j][0] *= al0; acc[p][j][1] *= al0; acc[p][j][2] *= al1; acc[p][j][3] *= al1;
                }
            }
            const __nv_bfloat16 * p_base = Ps + ((lane & 7) + ((lane >> 3) & 1) * 8) * PP_G + (lane >> 4) * 8;
            uint32_t ap[NPASS][4];
#pragma unroll
            for (int p = 0; p < NPASS; ++p)
                tqllm_dev::ldsm_r<4, false>(ap[p][0], ap[p][1], ap[p][2], ap[p][3], p_base + p * 16 * PP_G);
            const __nv_bfloat16 * vp_base = Vs + (((lane >> 3) & 1) * 8 + (lane & 7)) * KP + warp * DW + (lane >> 4) * 8;
#pragma unroll
            for (int jb = 0; jb < JT / 2; ++jb) {
                uint32_t b0, b1, b2, b3;
                tqllm_dev::ldsm_r<4, true>(b0, b1, b2, b3, vp_base + jb * 16);
#pragma unroll
                for (int p = 0; p < NPASS; ++p) {
                    mma16816(acc[p][jb * 2 + 0], ap[p], b0, b1);
                    mma16816(acc[p][jb * 2 + 1], ap[p], b2, b3);
                }
            }
        }
        __syncthreads();
        if (more) issue(Vs, values, tile + 1); else cp_commit();
    }
    tqllm_dev::cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        const float il0 = lrow[p * 16 + gr] > 0.f ? 1.f / lrow[p * 16 + gr] : 0.f;
        const float il1 = lrow[p * 16 + gr + 8] > 0.f ? 1.f / lrow[p * 16 + gr + 8] : 0.f;
        const int qt0 = p * 2, qt1 = p * 2 + 1;
#pragma unroll
        for (int j = 0; j < JT; ++j) {
            const int d = warp * DW + j * 8 + tq * 2;
            if (qt0 < nt) { float * o = output + (int64_t(t0 + qt0) * heads + kv_head * G + gr) * D + d; o[0] = acc[p][j][0] * il0; o[1] = acc[p][j][1] * il0; }
            if (qt1 < nt) { float * o = output + (int64_t(t0 + qt1) * heads + kv_head * G + gr) * D + d; o[0] = acc[p][j][2] * il1; o[1] = acc[p][j][3] * il1; }
        }
    }
#endif
}
template<int G, int Q_GRP> static bool launch_qsa_grp(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                                                      const int32_t * positions, const uint8_t * valid, float * output, int width,
                                                      int first_cells, int kv_heads, int tokens, cudaStream_t stream) {
    const int ng = (tokens + Q_GRP - 1) / Q_GRP;
    if (tqllm_dev::attn_volta()) {
        if constexpr (G == 8 && (Q_GRP == 4 || Q_GRP == 8)) {
            constexpr size_t vsm = qsagrp::v70_grp_smem_bytes(Q_GRP, G);
            if (tqllm_dev::smem_optin() < vsm) return false;
            if (positions == nullptr) {
                qsa_prefill_v70_grp_k<8, Q_GRP><<<dim3(ng, kv_heads), 256, vsm, stream>>>(
                    query, keys, values, nullptr, nullptr, nullptr, output, 0, width, first_cells, kv_heads, tokens);
                ck(cudaPeekAtLastError());
                return true;
            }
            if (width > 2056 || int64_t(first_cells) + tokens > (1 << 27) || tqllm_dev::smem_optin() < qsagrp::union_smem_bytes()) return false;
            const int stride = std::min(qsagrp::H_SZ, Q_GRP * width);
            uint32_t * gblk = nullptr, * gmsk = nullptr; int * glen = nullptr;
            ck(cudaMallocAsync(reinterpret_cast<void **>(&gblk), size_t(ng) * stride * sizeof(uint32_t), stream));
            ck(cudaMallocAsync(reinterpret_cast<void **>(&gmsk), size_t(ng) * stride * sizeof(uint32_t), stream));
            ck(cudaMallocAsync(reinterpret_cast<void **>(&glen), size_t(ng) * sizeof(int), stream));
            qsa_group_union_k<Q_GRP><<<ng, 256, qsagrp::union_smem_bytes(), stream>>>(
                positions, valid, width, first_cells, tokens, gblk, gmsk, glen, stride);
            ck(cudaPeekAtLastError());
            qsa_prefill_v70_grp_k<8, Q_GRP><<<dim3(ng, kv_heads), 256, vsm, stream>>>(
                query, keys, values, gblk, gmsk, glen, output, stride, width, first_cells, kv_heads, tokens);
            ck(cudaPeekAtLastError());
            ck(cudaFreeAsync(gblk, stream)); ck(cudaFreeAsync(gmsk, stream)); ck(cudaFreeAsync(glen, stream));
            return true;
        }
        return false;
    }
    if (tqllm_dev::smem_optin() < qsagrp::grp_smem_bytes(Q_GRP)) return false;
    if (positions == nullptr) {
        if constexpr (G == 8 && Q_GRP == 4) {
            if (tqllm_dev::smem_optin() >= qsagrp::grp32_smem_bytes()) {
                qsa_prefill_tc_grp32_k<8, 4><<<dim3(ng, kv_heads), 256, qsagrp::grp32_smem_bytes(), stream>>>(
                    query, keys, values, nullptr, nullptr, nullptr, output, 0, width, first_cells, kv_heads, tokens);
                ck(cudaPeekAtLastError());
                return true;
            }
        }
        if constexpr (G == 8 && Q_GRP == 8) {
            if (tqllm_dev::smem_optin() >= qsagrp::grp8_smem_bytes()) {
                qsa_prefill_tc_grp8_k<8, 8><<<dim3(ng, kv_heads), 256, qsagrp::grp8_smem_bytes(), stream>>>(
                    query, keys, values, nullptr, nullptr, nullptr, output, 0, width, first_cells, kv_heads, tokens);
                ck(cudaPeekAtLastError());
                return true;
            }
        }
        qsa_prefill_tc_grp_k<G, Q_GRP><<<dim3(ng, kv_heads), Q_GRP * 64, qsagrp::grp_smem_bytes(Q_GRP), stream>>>(
            query, keys, values, nullptr, nullptr, nullptr, output, 0, width, first_cells, kv_heads, tokens);
        ck(cudaPeekAtLastError());
        return true;
    }
    if (width > 2056 || int64_t(first_cells) + tokens > (1 << 27) || tqllm_dev::smem_optin() < qsagrp::union_smem_bytes()) return false;
    const int stride = std::min(qsagrp::H_SZ, Q_GRP * width);
    uint32_t * gblk = nullptr, * gmsk = nullptr; int * glen = nullptr;
    ck(cudaMallocAsync(reinterpret_cast<void **>(&gblk), size_t(ng) * stride * sizeof(uint32_t), stream));
    ck(cudaMallocAsync(reinterpret_cast<void **>(&gmsk), size_t(ng) * stride * sizeof(uint32_t), stream));
    ck(cudaMallocAsync(reinterpret_cast<void **>(&glen), size_t(ng) * sizeof(int), stream));
    qsa_group_union_k<Q_GRP><<<ng, 256, qsagrp::union_smem_bytes(), stream>>>(
        positions, valid, width, first_cells, tokens, gblk, gmsk, glen, stride);
    ck(cudaPeekAtLastError());
    if constexpr (G == 8 && Q_GRP == 4) {
        if (tqllm_dev::smem_optin() >= qsagrp::grp32_smem_bytes()) {
            qsa_prefill_tc_grp32_k<8, 4><<<dim3(ng, kv_heads), 256, qsagrp::grp32_smem_bytes(), stream>>>(
                query, keys, values, gblk, gmsk, glen, output, stride, width, first_cells, kv_heads, tokens);
            ck(cudaPeekAtLastError());
            ck(cudaFreeAsync(gblk, stream)); ck(cudaFreeAsync(gmsk, stream)); ck(cudaFreeAsync(glen, stream));
            return true;
        }
    }
    if constexpr (G == 8 && Q_GRP == 8) {
        if (tqllm_dev::smem_optin() >= qsagrp::grp8_smem_bytes()) {
            qsa_prefill_tc_grp8_k<8, 8><<<dim3(ng, kv_heads), 256, qsagrp::grp8_smem_bytes(), stream>>>(
                query, keys, values, gblk, gmsk, glen, output, stride, width, first_cells, kv_heads, tokens);
            ck(cudaPeekAtLastError());
            ck(cudaFreeAsync(gblk, stream)); ck(cudaFreeAsync(gmsk, stream)); ck(cudaFreeAsync(glen, stream));
            return true;
        }
    }
    qsa_prefill_tc_grp_k<G, Q_GRP><<<dim3(ng, kv_heads), Q_GRP * 64, qsagrp::grp_smem_bytes(Q_GRP), stream>>>(
        query, keys, values, gblk, gmsk, glen, output, stride, width, first_cells, kv_heads, tokens);
    ck(cudaPeekAtLastError());
    ck(cudaFreeAsync(gblk, stream));
    ck(cudaFreeAsync(gmsk, stream));
    ck(cudaFreeAsync(glen, stream));
    return true;
}
}  // namespace

void qsa_grp_attr_g8() {
    if (tqllm_dev::smem_optin() >= qsagrp::union_smem_bytes()) {
        tqllm_dev::set_dyn_smem(qsa_group_union_k<4>, int(qsagrp::union_smem_bytes()), "qsa_group_union_k<4>");
        tqllm_dev::set_dyn_smem(qsa_group_union_k<8>, int(qsagrp::union_smem_bytes()), "qsa_group_union_k<8>");
    }
    if (tqllm_dev::attn_volta()) {
        if (tqllm_dev::smem_optin() >= qsagrp::v70_grp_smem_bytes(4, 8))
            tqllm_dev::set_dyn_smem(qsa_prefill_v70_grp_k<8, 4>, int(qsagrp::v70_grp_smem_bytes(4, 8)), "qsa_prefill_v70_grp_k<4>");
        if (tqllm_dev::smem_optin() >= qsagrp::v70_grp_smem_bytes(8, 8))
            tqllm_dev::set_dyn_smem(qsa_prefill_v70_grp_k<8, 8>, int(qsagrp::v70_grp_smem_bytes(8, 8)), "qsa_prefill_v70_grp_k<8>");
        return;
    }
    if (tqllm_dev::smem_optin() >= qsagrp::grp_smem_bytes(4))
        tqllm_dev::set_dyn_smem(qsa_prefill_tc_grp_k<8, 4>, int(qsagrp::grp_smem_bytes(4)), "qsa_prefill_tc_grp_k<4>");
    if (tqllm_dev::smem_optin() >= qsagrp::grp32_smem_bytes())
        tqllm_dev::set_dyn_smem(qsa_prefill_tc_grp32_k<8, 4>, int(qsagrp::grp32_smem_bytes()), "qsa_prefill_tc_grp32_k");
    if (tqllm_dev::smem_optin() >= qsagrp::grp8_smem_bytes())
        tqllm_dev::set_dyn_smem(qsa_prefill_tc_grp8_k<8, 8>, int(qsagrp::grp8_smem_bytes()), "qsa_prefill_tc_grp8_k");
    if (tqllm_dev::smem_optin() >= qsagrp::grp_smem_bytes(8))
        tqllm_dev::set_dyn_smem(qsa_prefill_tc_grp_k<8, 8>, int(qsagrp::grp_smem_bytes(8)), "qsa_prefill_tc_grp_k<8>");
}

bool qsa_launch_grp_g8(int q_grp, const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                       const int32_t * positions, const uint8_t * valid, float * output, int width,
                       int first_cells, int kv_heads, int tokens, cudaStream_t stream) {
    if (q_grp == 4) return launch_qsa_grp<8, 4>(query, keys, values, positions, valid, output, width, first_cells, kv_heads, tokens, stream);
    if (q_grp == 8) return launch_qsa_grp<8, 8>(query, keys, values, positions, valid, output, width, first_cells, kv_heads, tokens, stream);
    return false;
}
}  // namespace tqllm_cuda
