#include "zero_copy_guard.hpp"
#include <cstdlib>
#include <stdexcept>
#include "dflash_kernels.cuh"
#include "gumbel.hpp"

#include <math_constants.h>

namespace {

__constant__ float Q_SIGNS[32] = {+1, -1, +1, -1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, -1, +1,
                                  -1, -1, +1, -1, +1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, +1};
__constant__ float Q_CB[8] = {-1.996684f, -1.291398f, -0.740341f, -0.247508f,
                              0.230106f,  0.725222f,  1.277503f,  1.988943f};
__constant__ float Q_BOUND[7] = {-1.644041f, -1.015870f, -0.493924f, -0.008701f, 0.477664f, 1.001362f, 1.633223f};

__device__ __forceinline__ float grp8_sum(float v) {  // sum over the 8 lanes of an aligned group
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t choose(float v) {
    uint32_t idx = 0;
#pragma unroll
    for (int b = 0; b < 7; ++b) idx += v > Q_BOUND[b] ? 1u : 0u;
    return idx;
}

__device__ uint32_t encode_e3m5(float val) {
    if (!(val > 0.f)) return 0;
    int e = int(floorf(log2f(val))) + 9;
    e = e < 0 ? 0 : (e > 7 ? 7 : e);
    const float mant = val / ldexpf(1.f, e - 9) - 1.f;
    int m = int(rintf(mant * 32.f));
    m = m < 0 ? 0 : (m > 31 ? 31 : m);
    return uint32_t((e << 5) | m);
}

// One warp per 32-weight block, lane = element.
__global__ void tq3_quantize_k(const float * x, uint4 * out, int64_t nblocks) {
    const int64_t b = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (b >= nblocks) return;
    float v = x[b * 32 + lane] * Q_SIGNS[lane];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? o - v : v + o;
    }
    v *= 0.17677669529663687f;
    float scale = fmaxf(sqrtf(grp8_sum(v * v) / 8.f), 1e-10f);
    uint32_t idx = 0;
    for (int it = 0; it < 4; ++it) {
        idx = choose(v / fmaxf(scale, 1e-10f));
        const float c = Q_CB[idx];
        const float numer = grp8_sum(v * c), denom = grp8_sum(c * c);
        if (denom > 1e-12f) scale = fmaxf(numer / denom, 1e-10f);
    }
    // the reference keeps the indices of the last refinement pass (not re-chosen for the final scale)
    const int g = lane / 8, j = lane % 8;
    uint32_t word = idx << (3 * j);  // 24-bit group word
    word |= __shfl_xor_sync(0xffffffffu, word, 1);
    word |= __shfl_xor_sync(0xffffffffu, word, 2);
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    const uint32_t sb = encode_e3m5(scale) << (8 * g);
    const uint32_t g0 = __shfl_sync(0xffffffffu, word, 0), g1 = __shfl_sync(0xffffffffu, word, 8);
    const uint32_t g2 = __shfl_sync(0xffffffffu, word, 16), g3 = __shfl_sync(0xffffffffu, word, 24);
    const uint32_t scales = __shfl_sync(0xffffffffu, sb, 0) | __shfl_sync(0xffffffffu, sb, 8) |
                            __shfl_sync(0xffffffffu, sb, 16) | __shfl_sync(0xffffffffu, sb, 24);
    if (lane == 0) out[b] = make_uint4(scales, g0 | (g1 << 24), (g1 >> 8) | (g2 << 16), (g2 >> 16) | (g3 << 8));
}

__global__ void dflash_conv_k(const __nv_bfloat16 * h, const __nv_bfloat16 * dyn, int ds, const float * base, int side,
                              __nv_bfloat16 * y, int C, int group, int block) {
    const int t = blockIdx.y, tb = block > 0 ? t % block : t, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int G = C / group, gi = c / group;
    float acc = 0.f;
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        if (tb - tap < 0) continue;
        const int ci = tap + 2 * side;
        const float w = __bfloat162float(dyn[int64_t(t) * ds + gi + G * ci]) + base[c + int64_t(C) * ci];
        acc += w * __bfloat162float(h[int64_t(t - tap) * C + c]);
    }
    y[int64_t(t) * C + c] = __float2bfloat16_rn(acc);
}

// One block per row; 16 selection rounds, each an argmax over values strictly below the previous pick.
__global__ void topk16_k(const float * x, int len, float * vals, uint32_t * idx) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float last_v;
    __shared__ uint32_t last_i;
    const float * xr = x + int64_t(blockIdx.x) * len;
    if (threadIdx.x == 0) {
        last_v = CUDART_INF_F;
        last_i = 0xffffffffu;
    }
    __syncthreads();
    for (int r = 0; r < 16; ++r) {
        float bv = -CUDART_INF_F;
        uint32_t bi = 0xffffffffu;
        const float lv = last_v;
        const uint32_t li = last_i;
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            const float v = xr[i];
            const bool below = v < lv || (v == lv && uint32_t(i) > li);  // strictly after the last pick
            if (below && (v > bv || (v == bv && uint32_t(i) < bi))) {
                bv = v;
                bi = i;
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (threadIdx.x % 32 == 0) {
            sv[threadIdx.x / 32] = bv;
            si[threadIdx.x / 32] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < 8; ++w)
                if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                    bv = sv[w];
                    bi = si[w];
                }
            vals[blockIdx.x * 16 + r] = bv;
            idx[blockIdx.x * 16 + r] = bi;
            last_v = bv;
            last_i = bi;
        }
        __syncthreads();
    }
}

// Element r of vocabulary row `row` of a [vocab][rank] selector table, as the BF16 value the drafter scores with.
// Q4_K rows stay in their 144-byte blocks (one per 256 values) and are decoded here with the operations of the host
// reference (dequant.cpp q4k: d * sc, dmin * m, then d1 * q - m1, no FMA) and rounded to BF16, so the values are the
// ones the BF16 table expanded at load held.
template <bool Q4K>
__device__ __forceinline__ float sel_at(const void * t, uint32_t row, int rank, int r) {
    if constexpr (!Q4K) {
        return __bfloat162float(static_cast<const __nv_bfloat16 *>(t)[int64_t(row) * rank + r]);
    } else {
        const uint8_t * b = static_cast<const uint8_t *>(t) + (int64_t(row) * (rank / 256) + r / 256) * 144;
        const int e = r % 256, j = e / 32;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(b)));
        const float mn = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(b + 2)));
        const uint8_t * sc = b + 4;
        int s, m;
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
        const int q = (b[16 + (e / 64) * 32 + e % 32] >> ((j & 1) * 4)) & 0xF;
        const float v = __fsub_rn(__fmul_rn(__fmul_rn(d, float(s)), float(q)), __fmul_rn(mn, float(m)));
        return __bfloat162float(__float2bfloat16_rn(v));
    }
}

// grid (n - 1 positions, 16 predecessors), block = rank threads (256). Writes score[i][j][k] for positions i >= 1.
template <bool Q4K>
__global__ void dflash_lattice_k(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate, int gs,
                                 const void * next, const void * prev, uint32_t anchor,
                                 const uint32_t * anchor_dev, int rank,
                                 float * score, int cand_seq_stride = 0, int gate_seq_stride = 0,
                                 int score_seq_stride = 0) {
    __shared__ float red[32];
    const int a = blockIdx.z;
    if (a) {
        cand += int64_t(a) * cand_seq_stride;
        unary += int64_t(a) * cand_seq_stride;
        gate += int64_t(a) * gate_seq_stride;
        score += int64_t(a) * score_seq_stride;
        if (anchor_dev) anchor_dev += a;
    }
    const int i = blockIdx.x + 1, j = blockIdx.y, r = threadIdx.x;
    const uint32_t p = i == 1 ? (anchor_dev ? *anchor_dev : anchor) : cand[(i - 1) * 16 + j];
    const float cond = sel_at<Q4K>(prev, p, rank, r) * __bfloat162float(gate[int64_t(i) * gs + r]);
    for (int k = 0; k < 16; ++k) {
        float v = sel_at<Q4K>(next, cand[i * 16 + k], rank, r) * cond;
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (r % 32 == 0) red[r / 32] = v;
        __syncthreads();
        if (r == 0) {
            float t = 0.f;
            for (int w = 0; w < rank / 32; ++w) t += red[w];
            score[(int64_t(i) * 16 + j) * 16 + k] = t + unary[i * 16 + k];
        }
        __syncthreads();
    }
}

} // namespace

namespace {
__global__ void gather_rows_k(const uint8_t * src, uint8_t * dst, const uint32_t * ids, int64_t row_bytes) {
    const int64_t r = blockIdx.x;
    const uint8_t * s = src + int64_t(ids[r]) * row_bytes;
    uint8_t * d = dst + r * row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
}
__global__ void map_ids_k(uint32_t * idx, const uint32_t * ids, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) idx[i] = ids[idx[i]];
}
} // namespace

namespace tqllm_cuda {

void tq3_quantize(const float * x, void * out, int64_t nblocks, cudaStream_t s) {
    tq3_quantize_k<<<int((nblocks * 32 + 255) / 256), 256, 0, s>>>(x, static_cast<uint4 *>(out), nblocks);
}

void dflash_conv(const __nv_bfloat16 * h, const __nv_bfloat16 * dyn, int dyn_stride, const float * base, int side,
                 __nv_bfloat16 * y, int n, int channels, int group, cudaStream_t s, int block) {
    dflash_conv_k<<<dim3((channels + 255) / 256, n), 256, 0, s>>>(h, dyn, dyn_stride, base, side, y, channels, group, block);
}

void topk16(const float * x, int len, int rows, float * vals, uint32_t * idx, cudaStream_t s) {
    topk16_k<<<rows, 256, 0, s>>>(x, len, vals, idx);
}

void dflash_lattice(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate, int gate_stride,
                    SelTable next, SelTable prev, uint32_t anchor, int n, int rank,
                    float * score, cudaStream_t s, const uint32_t * anchor_dev) {
    if (n < 2) return;
    if (next.q4k != prev.q4k) throw std::runtime_error("dflash_lattice: selector tables in different formats");
    const dim3 grid(n - 1, 16);
    if (next.q4k)
        dflash_lattice_k<true><<<grid, rank, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, anchor, anchor_dev,
                                                     rank, score);
    else
        dflash_lattice_k<false><<<grid, rank, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, anchor, anchor_dev,
                                                      rank, score);
}

void dflash_lattice_multi(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate,
                          int cand_seq_stride, int gate_seq_stride, int score_seq_stride, int gate_stride,
                          SelTable next, SelTable prev, int n, int rank, float * score,
                          const uint32_t * anchor_dev, int S, cudaStream_t s) {
    if (n < 2 || S <= 0) return;
    if (next.q4k != prev.q4k) throw std::runtime_error("dflash_lattice_multi: selector tables in different formats");
    const dim3 grid(unsigned(n - 1), 16u, unsigned(S));
    if (next.q4k)
        dflash_lattice_k<true><<<grid, rank, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, 0, anchor_dev,
                                                     rank, score, cand_seq_stride, gate_seq_stride, score_seq_stride);
    else
        dflash_lattice_k<false><<<grid, rank, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, 0, anchor_dev,
                                                      rank, score, cand_seq_stride, gate_seq_stride, score_seq_stride);
}

namespace {
// One block per descriptor: row d <- row cols[d] for d = 1 .. k - 1 in order (cols[d] >= d, so no source row is
// overwritten before it is read); rows start at base + (use_pos ? pos : 0) * row_bytes.
__global__ void gather_path_k(const tqllm_cuda::PathGather * g, const int * cols, int k, int pos) {
    const auto & dsc = g[blockIdx.x];
    uint8_t * base = static_cast<uint8_t *>(dsc.base) + (dsc.use_pos ? int64_t(pos) * dsc.row_bytes : 0);
    for (int d = 1; d < k; ++d) {
        const int c = cols[d];
        if (c != d) {
            const uint4 * s = reinterpret_cast<const uint4 *>(base + int64_t(c) * dsc.row_bytes);
            uint4 * t = reinterpret_cast<uint4 *>(base + int64_t(d) * dsc.row_bytes);
            for (int64_t i = threadIdx.x; i < dsc.row_bytes / 16; i += blockDim.x) t[i] = s[i];
        }
        __syncthreads();
    }
}
}  // namespace

namespace {
// Best-first token tree over the DFlash2 lattice, on the device (one thread): node = (depth d, candidate c, parent);
// log p(c | parent's candidate) = softmax of score[d][parent cand][.] (d == 1: the anchor row 0). Writes the verify
// block: tok[0] = anchor, then budget nodes parent-before-child, with parents and depths.
__global__ void dflash_tree_k(const uint32_t * idx, const float * score, const uint32_t * anchor, int B, int budget,
                              uint32_t * tok, int * par, int * dep, float inv_temp, float min_prob) {
    if (threadIdx.x || blockIdx.x) return;
    constexpr int MAXN = 16, POOL = 256;
    float nlp[MAXN], plp[POOL];
    int ncand[MAXN], ndep[MAXN], pd[POOL], pc[POOL], pp[POOL], np = 0, n = 1;
    tok[0] = *anchor, par[0] = -1, dep[0] = 0, nlp[0] = 0.f, ncand[0] = 0, ndep[0] = 0;
    for (int i = 1; i <= budget && i < MAXN; ++i) dep[i] = -1;
    auto push = [&](int node) {
        const int d = ndep[node] + 1;
        if (d >= B) return;
        const float * row = score + (int64_t(d) * 16 + (d == 1 ? 0 : ncand[node])) * 16;
        float mx = row[0];
        for (int k = 1; k < 16; ++k) mx = fmaxf(mx, row[k]);
        float z = 0.f;
        for (int k = 0; k < 16; ++k) z += expf((row[k] - mx) * inv_temp);
        const float lz = logf(z);
        for (int k = 0; k < 16 && np < POOL; ++k, ++np) {
            plp[np] = nlp[node] + (row[k] - mx) * inv_temp - lz;
            pd[np] = d, pc[np] = k, pp[np] = node;
        }
    };
    push(0);
    const float log_min = min_prob > 0.f ? logf(min_prob) : -1e30f;
    while (n < budget + 1 && n < MAXN && np > 0) {
        int b = -1;
        for (int i = 0; i < np; ++i)
            if (b < 0 || plp[i] > plp[b]) b = i;
        if (n >= 2 && plp[b] < log_min) break;
        tok[n] = idx[pd[b] * 16 + pc[b]], par[n] = pp[b], dep[n] = pd[b];
        nlp[n] = plp[b], ncand[n] = pc[b], ndep[n] = pd[b];
        --np, plp[b] = plp[np], pd[b] = pd[np], pc[b] = pc[np], pp[b] = pp[np];
        push(n++);
    }
}
// Greedy chain through the DFlash2 lattice (dflash_draft_batch's host chain, on the device): tok[i - 1], i = 1..want,
// is the first highest-scoring candidate in the row of the previous pick.
__global__ void dflash_chain_k(const uint32_t * idx, const float * score, int want, uint32_t * tok,
                               int idx_stride = 0, int score_stride = 0) {
    if (threadIdx.x) return;
    const int a = blockIdx.x;
    if (a) {
        idx += int64_t(a) * idx_stride;
        score += int64_t(a) * score_stride;
        tok += int64_t(a) * want;
    }
    int pred = 0;
    for (int i = 1; i <= want; ++i) {
        const float * row = score + (int64_t(i) * 16 + pred) * 16;
        int b = 0;
        for (int k = 1; k < 16; ++k)
            if (row[b] < row[k]) b = k;
        pred = b;
        tok[i - 1] = idx[i * 16 + b];
    }
}
}  // namespace

namespace {
__global__ void dflash_chain_coupled_k(const uint32_t * idx, const float * score, int want, uint32_t * tok, uint64_t seed,
                                       uint32_t base, float inv_temp, float log_cut) {
    if (threadIdx.x) return;
    int pred = 0;
    for (int i = 1; i <= want; ++i) {
        const float * row = score + (int64_t(i) * 16 + pred) * 16;
        float top = row[0];
        for (int k = 1; k < 16; ++k) top = fmaxf(top, row[k]);
        const uint64_t key = tqllm::gumbel_key(seed, base + uint32_t(i - 1));
        int b = -1; float best = -CUDART_INF_F;
        for (int k = 0; k < 16; ++k) {
            const float l = (row[k] - top) * inv_temp;
            if (l < log_cut) continue;  // the cut stands in for the target's top-k / top-p (decode_rules coupled_draft_log_cut)
            const uint32_t t = idx[i * 16 + k];
            const float u = (float(tqllm::gumbel_bits(key, t)) + 0.5f) * tqllm::kGumbelUnit;
            const float v = l - logf(-logf(u));
            if (b < 0 || v > best || (v == best && t < idx[i * 16 + b])) best = v, b = k;
        }
        pred = b;
        tok[i - 1] = idx[i * 16 + b];
    }
}
}  // namespace

void dflash_chain_coupled(const uint32_t * idx, const float * score, int want, uint32_t * tok, uint64_t seed, uint32_t base,
                          float inv_temp, float log_cut, cudaStream_t s) {
    if (want > 0) dflash_chain_coupled_k<<<1, 32, 0, s>>>(idx, score, want, tok, seed, base, inv_temp, log_cut);
}

void dflash_chain(const uint32_t * idx, const float * score, int want, uint32_t * tok, cudaStream_t s) {
    if (want > 0) dflash_chain_k<<<1, 32, 0, s>>>(idx, score, want, tok);
}

void dflash_chain_multi(const uint32_t * idx, const float * score, int idx_stride, int score_stride, int want,
                        uint32_t * tok, int S, cudaStream_t s) {
    if (want > 0 && S > 0) dflash_chain_k<<<unsigned(S), 32, 0, s>>>(idx, score, want, tok, idx_stride, score_stride);
}

void dflash_tree(const uint32_t * idx, const float * score, const uint32_t * anchor, int B, int budget, uint32_t * tok,
                 int * par, int * dep, cudaStream_t s, float inv_temp, float min_prob) {
    dflash_tree_k<<<1, 32, 0, s>>>(idx, score, anchor, B, budget, tok, par, dep, inv_temp, min_prob);
}

void gather_path(const PathGather * descs, int n, const int * cols, int k, int pos, cudaStream_t s) {
    if (n > 0 && k > 1) gather_path_k<<<n, 256, 0, s>>>(descs, cols, k, pos);
}

void gather_rows(const void * src, void * dst, const uint32_t * ids, int n, int64_t row_bytes, cudaStream_t s) {
    require_device_memory(src, "gather_rows source"); require_device_memory(dst, "gather_rows destination");
    gather_rows_k<<<n, 256, 0, s>>>(static_cast<const uint8_t *>(src), static_cast<uint8_t *>(dst), ids, row_bytes);
}

void map_ids(uint32_t * idx, const uint32_t * ids, int n, cudaStream_t s) {
    map_ids_k<<<(n + 255) / 256, 256, 0, s>>>(idx, ids, n);
}

} // namespace tqllm_cuda

// ---- DFlash2 drafter layer primitives (src/spec/dflash2_drafter.cpp): the drafter's own copies of the norm / rope /
// cache / activation steps, same arithmetic as the 27B's (no RoPE scaling: the drafter GGUF has none), so the module
// depends on no model's kernels or constants ----
namespace {
__device__ float dfl_block_sum(float v, float * sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = (blockDim.x + 31) / 32;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}
__global__ void dfl_rms_k(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts, int yrs,
                          int len, int rows, float eps) {
    __shared__ float sh[32];
    const int i = blockIdx.x / rows, r = blockIdx.x % rows;
    const __nv_bfloat16 * xr = x + int64_t(i) * xts + int64_t(r) * xrs;
    __nv_bfloat16 * yr = y + int64_t(i) * yts + int64_t(r) * yrs;
    float ss = 0.f;
    for (int j = threadIdx.x; j < len; j += blockDim.x) { const float v = __bfloat162float(xr[j]); ss += v * v; }
    const float inv = rsqrtf(dfl_block_sum(ss, sh) / len + eps);
    for (int j = threadIdx.x; j < len; j += blockDim.x) yr[j] = __float2bfloat16_rn(__bfloat162float(xr[j]) * inv * w[j]);
}
__global__ void dfl_rope_k(__nv_bfloat16 * x, int ts, int heads, int dim, int rot, const int * dpos0, float theta) {
    const int tkn = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x, half = rot / 2;
    if (i >= heads * half) return;
    const int h = i / half, d = i % half;
    const int p = *dpos0 + tkn;
    const float ang = float(p) * (1.f / powf(theta, float(2 * d) / float(rot)) * (1.f + 0.f));
    const float c = __bfloat162float(__float2bfloat16_rn(cosf(ang) * 1.f));
    const float s = __bfloat162float(__float2bfloat16_rn(sinf(ang) * 1.f));
    __nv_bfloat16 * xh = x + int64_t(tkn) * ts + int64_t(h) * dim;
    const float a = __bfloat162float(xh[d]), b = __bfloat162float(xh[d + half]);
    xh[d] = __float2bfloat16_rn(a * c - b * s);
    xh[d + half] = __float2bfloat16_rn(b * c + a * s);
}
__global__ void dfl_rope_multi_k(__nv_bfloat16 * x, int seq_stride, int ts, int heads, int dim, int rot,
                                 const int * dpos0, const int * doff, const int * dn, float theta) {
    const int a = blockIdx.z, tkn = blockIdx.y;
    if (dn && tkn >= dn[a]) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x, half = rot / 2;
    if (i >= heads * half) return;
    const int h = i / half, d = i % half;
    const int p = dpos0[a] + tkn;
    const float ang = float(p) * (1.f / powf(theta, float(2 * d) / float(rot)) * (1.f + 0.f));
    const float c = __bfloat162float(__float2bfloat16_rn(cosf(ang) * 1.f));
    const float s = __bfloat162float(__float2bfloat16_rn(sinf(ang) * 1.f));
    const int64_t row_off = int64_t(a) * seq_stride + (doff ? int64_t(doff[a]) * ts : 0);
    __nv_bfloat16 * xh = x + row_off + int64_t(tkn) * ts + int64_t(h) * dim;
    const float u = __bfloat162float(xh[d]), b = __bfloat162float(xh[d + half]);
    xh[d] = __float2bfloat16_rn(u * c - b * s);
    xh[d + half] = __float2bfloat16_rn(b * c + u * s);
}
__global__ void dfl_cache_write_k(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, __nv_bfloat16 * kc,
                                  __nv_bfloat16 * vc, const int * dpos0, int width, int ring) {
    const int pos0 = *dpos0, tkn = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int64_t dst = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width + i;
    kc[dst] = k0[int64_t(tkn) * ts + i];
    vc[dst] = v0[int64_t(tkn) * ts + i];
}
__global__ void dfl_cache_write_multi_k(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int seq_stride, int ts,
                                        __nv_bfloat16 * const * kc_ptrs, __nv_bfloat16 * const * vc_ptrs,
                                        const int * dpos0, const int * doff, const int * dn, int width, int ring) {
    const int a = blockIdx.z, tkn = blockIdx.y;
    if (dn && tkn >= dn[a]) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int pos0 = dpos0[a];
    const int64_t dst = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width + i;
    const int64_t src = int64_t(a) * seq_stride + (doff ? int64_t(doff[a]) * ts : 0) + int64_t(tkn) * ts + i;
    kc_ptrs[a][dst] = k0[src];
    vc_ptrs[a][dst] = v0[src];
}
__global__ void dfl_swiglu_k(const __nv_bfloat16 * gu, int F, __nv_bfloat16 * act) {
    const int tkn = blockIdx.y, f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    const float a = __bfloat162float(gu[int64_t(tkn) * 2 * F + f]), u = __bfloat162float(gu[int64_t(tkn) * 2 * F + F + f]);
    act[int64_t(tkn) * F + f] = __float2bfloat16_rn(a / (1.f + expf(-a)) * u);
}
__global__ void dfl_residual_k(__nv_bfloat16 * x, const __nv_bfloat16 * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}
__global__ void dfl_gather_multi_v8_k(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                                      __nv_bfloat16 * dst, int width) {
    const int a = int(blockIdx.z), tkn = int(blockIdx.y);
    if (tkn >= dn[a]) return;
    const int i8 = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 8;
    if (i8 >= width) return;
    const __nv_bfloat16 * sp = src_ptrs[a] + int64_t(tkn) * width + i8;
    __nv_bfloat16 * dp = dst + (int64_t(doff[a]) + tkn) * width + i8;
    if ((reinterpret_cast<uintptr_t>(sp) & 15) == 0) {
        *reinterpret_cast<uint4 *>(dp) = *reinterpret_cast<const uint4 *>(sp);
    } else {
        for (int k = 0; k < 8; ++k) dp[k] = sp[k];
    }
}
__global__ void dfl_gather_multi_k(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                                   __nv_bfloat16 * dst, int width) {
    const int a = int(blockIdx.z), tkn = int(blockIdx.y);
    if (tkn >= dn[a]) return;
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < width) dst[(int64_t(doff[a]) + tkn) * width + i] = src_ptrs[a][int64_t(tkn) * width + i];
}
}  // namespace

namespace tqllm_cuda {
void dflash_rms(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts, int yrs, int len,
                int rows, int n, float eps, cudaStream_t s) {
    dfl_rms_k<<<rows * n, 256, 0, s>>>(x, xts, xrs, w, y, yts, yrs, len, rows, eps);
}
void dflash_rope(__nv_bfloat16 * x, int ts, int n, int heads, int dim, int rot, const int * dpos0, float theta, cudaStream_t s) {
    dfl_rope_k<<<dim3((heads * rot / 2 + 127) / 128, n), 128, 0, s>>>(x, ts, heads, dim, rot, dpos0, theta);
}
void dflash_rope_multi(__nv_bfloat16 * x, int seq_stride, int ts, int max_n, int heads, int dim, int rot,
                       const int * dpos0, const int * doff, const int * dn, int S, float theta, cudaStream_t s) {
    if (S > 0 && max_n > 0)
        dfl_rope_multi_k<<<dim3(unsigned((heads * rot / 2 + 127) / 128), unsigned(max_n), unsigned(S)), 128, 0, s>>>(
            x, seq_stride, ts, heads, dim, rot, dpos0, doff, dn, theta);
}
void dflash_cache_write(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, __nv_bfloat16 * kc,
                        __nv_bfloat16 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t s, int ring) {
    const int width = kvheads * dim;
    dfl_cache_write_k<<<dim3((width + 255) / 256, n), 256, 0, s>>>(k0, v0, ts, kc, vc, dpos0, width, ring);
}
void dflash_cache_write_multi(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int seq_stride, int ts, int max_n,
                              __nv_bfloat16 * const * kc_ptrs, __nv_bfloat16 * const * vc_ptrs,
                              const int * dpos0, const int * doff, const int * dn, int kvheads, int dim,
                              int S, cudaStream_t s, int ring) {
    const int width = kvheads * dim;
    if (S > 0 && max_n > 0)
        dfl_cache_write_multi_k<<<dim3(unsigned((width + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
            k0, v0, seq_stride, ts, kc_ptrs, vc_ptrs, dpos0, doff, dn, width, ring);
}
void dflash_swiglu(const __nv_bfloat16 * gu, int n, int F, __nv_bfloat16 * act, cudaStream_t s) {
    dfl_swiglu_k<<<dim3((F + 255) / 256, n), 256, 0, s>>>(gu, F, act);
}
void dflash_residual(__nv_bfloat16 * x, const __nv_bfloat16 * y, int n, cudaStream_t s) {
    dfl_residual_k<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
}
void dflash_gather_multi(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                         __nv_bfloat16 * dst, int width, int max_n, int S, cudaStream_t s) {
    if (S <= 0 || max_n <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        dfl_gather_multi_v8_k<<<dim3(unsigned(((width >> 3) + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
            src_ptrs, doff, dn, dst, width);
        return;
    }
    dfl_gather_multi_k<<<dim3(unsigned((width + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
        src_ptrs, doff, dn, dst, width);
}
}  // namespace tqllm_cuda
