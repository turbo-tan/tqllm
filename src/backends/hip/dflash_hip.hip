// Native AMD ROCm/HIP wave32 DFlash2 block-diffusion drafter kernels (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// System-memory TP staging and draft packing use system-scoped HIP atomics (zero __stwt / __ldcv PTX).
#include "hip_device.cuh"
#include "common_kernels.cuh"
#include "gumbel.hpp"
#include "spec/dflash_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

using tqllm_hip::bf16_u16_to_f32;
using tqllm_hip::kWave32Mask;
using tqllm_hip::load_bf16_8;
using tqllm_hip::pack_bf16_8;
using tqllm_hip::shfl;
using tqllm_hip::shfl_xor;

__device__ __forceinline__ void st_sys_u32_rel(uint32_t * p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void st_sys_u32(uint32_t * p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t ld_sys_u32(const uint32_t * p) {
    return __hip_atomic_load(const_cast<uint32_t *>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void st_sys_u16(uint16_t * p, uint16_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint16_t ld_sys_u16(const uint16_t * p) {
    return __hip_atomic_load(const_cast<uint16_t *>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint2 ld_sys_u2(const uint2 * p) {
    const uint64_t v = __hip_atomic_load(reinterpret_cast<uint64_t *>(const_cast<uint2 *>(p)),
                                         __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint2(uint32_t(v), uint32_t(v >> 32));
}

__device__ __forceinline__ void st_sys_u4(uint4 * p, uint4 v) {
    auto * q = reinterpret_cast<uint64_t *>(p);
    __hip_atomic_store(q + 0, uint64_t(v.x) | (uint64_t(v.y) << 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 1, uint64_t(v.z) | (uint64_t(v.w) << 32), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint4 ld_sys_u4(const uint4 * p) {
    auto * q = reinterpret_cast<uint64_t *>(const_cast<uint4 *>(p));
    const uint64_t lo = __hip_atomic_load(q + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}

__global__ void dflash_conv_k(const __nv_bfloat16 * h, const __nv_bfloat16 * dyn, int ds, const float * base, int side,
                              __nv_bfloat16 * y, const __nv_bfloat16 * residual, int C, int group, int block) {
    const int t = int(blockIdx.y), tb = block > 0 ? t % block : t;
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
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
    __nv_bfloat16 out = __float2bfloat16_rn(acc);
    if (residual) out = __float2bfloat16_rn(__bfloat162float(out) + __bfloat162float(residual[int64_t(t) * C + c]));
    y[int64_t(t) * C + c] = out;
}

__global__ void __launch_bounds__(128) dflash_conv_v8_k(
    const __nv_bfloat16 * __restrict__ h, const __nv_bfloat16 * __restrict__ dyn, int ds,
    const float * __restrict__ base, int side, __nv_bfloat16 * __restrict__ y,
    const __nv_bfloat16 * __restrict__ residual, int C, int group, int block
) {
    const int t = int(blockIdx.y), tb = block > 0 ? (t % block) : t;
    const int c0 = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 8;
    if (c0 >= C) return;
    const int G = C / group, gi = c0 / group;
    float acc[8] = {};
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        if (tb - tap < 0) continue;
        const int ci = tap + 2 * side;
        const float dyn_w = __bfloat162float(dyn[int64_t(t) * ds + gi + G * ci]);
        const float4 b0 = *reinterpret_cast<const float4 *>(base + int64_t(C) * ci + c0);
        const float4 b1 = *reinterpret_cast<const float4 *>(base + int64_t(C) * ci + c0 + 4);
        float hb[8];
        load_bf16_8(h + int64_t(t - tap) * C + c0, hb);
        const float bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += (dyn_w + bw[j]) * hb[j];
    }
    if (residual) {
        float rb[8];
        load_bf16_8(residual + int64_t(t) * C + c0, rb);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __bfloat162float(__float2bfloat16_rn(acc[j])) + rb[j];
    }
    *reinterpret_cast<uint4 *>(y + int64_t(t) * C + c0) = pack_bf16_8(acc);
}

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
        if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
        else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        const int q = (b[16 + (e / 64) * 32 + e % 32] >> ((j & 1) * 4)) & 0xF;
        const float v = __fsub_rn(__fmul_rn(__fmul_rn(d, float(s)), float(q)), __fmul_rn(mn, float(m)));
        return __bfloat162float(__float2bfloat16_rn(v));
    }
}

template <bool Q4K>
__global__ void dflash_lattice_k(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate, int gs,
                                 const void * next, const void * prev, uint32_t anchor, const uint32_t * anchor_dev,
                                 int rank, float * score, int cand_seq_stride = 0, int gate_seq_stride = 0,
                                 int score_seq_stride = 0) {
    __shared__ float red[32];
    const int a = int(blockIdx.z);
    if (a) {
        cand += int64_t(a) * cand_seq_stride;
        unary += int64_t(a) * cand_seq_stride;
        gate += int64_t(a) * gate_seq_stride;
        score += int64_t(a) * score_seq_stride;
        if (anchor_dev) anchor_dev += a;
    }
    const int i = int(blockIdx.x) + 1, j = int(blockIdx.y), r = int(threadIdx.x);
    const bool live = r < rank;
    const int nwarps = int(blockDim.x) >> 5;
    const uint32_t p = i == 1 ? (anchor_dev ? *anchor_dev : anchor) : cand[(i - 1) * 16 + j];
    const float cond = live ? (sel_at<Q4K>(prev, p, rank, r) * __bfloat162float(gate[int64_t(i) * gs + r])) : 0.f;
    for (int k = 0; k < 16; ++k) {
        float v = live ? (sel_at<Q4K>(next, cand[i * 16 + k], rank, r) * cond) : 0.f;
        for (int o = 16; o; o >>= 1) v += shfl_xor(kWave32Mask, v, o);
        if ((r & 31) == 0) red[r >> 5] = v;
        __syncthreads();
        if (r == 0) {
            float t = 0.f;
            for (int w = 0; w < nwarps; ++w) t += red[w];
            score[(int64_t(i) * 16 + j) * 16 + k] = t + unary[i * 16 + k];
        }
        __syncthreads();
    }
}

__global__ void map_ids_k(uint32_t * idx, const uint32_t * ids, int n) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) idx[i] = ids[idx[i]];
}

__global__ void gather_path_k(const tqllm_cuda::PathGather * g, const int * cols, int k, int pos) {
    const auto & dsc = g[blockIdx.x];
    uint8_t * base = static_cast<uint8_t *>(dsc.base) + (dsc.use_pos ? int64_t(pos) * dsc.row_bytes : 0);
    for (int d = 1; d < k; ++d) {
        const int c = cols[d];
        if (c != d) {
            const uint4 * s = reinterpret_cast<const uint4 *>(base + int64_t(c) * dsc.row_bytes);
            uint4 * t = reinterpret_cast<uint4 *>(base + int64_t(d) * dsc.row_bytes);
            for (int64_t i = int64_t(threadIdx.x); i < dsc.row_bytes / 16; i += int64_t(blockDim.x)) t[i] = s[i];
        }
        __syncthreads();
    }
}

__device__ int coupled_pick_row(const float * row, const uint32_t * ids, uint64_t key, float inv_temp,
                                float log_cut, float * val_out) {
    float mx = -INFINITY;
    bool any_fin = false;
    for (int k = 0; k < 16; ++k) {
        if (isfinite(row[k])) { mx = any_fin ? fmaxf(mx, row[k]) : row[k]; any_fin = true; }
    }
    if (!any_fin) {
        if (val_out) for (int k = 0; k < 16; ++k) val_out[k] = -INFINITY;
        return -1;
    }
    int b = -1;
    float best = -INFINITY;
    for (int k = 0; k < 16; ++k) {
        float v = -INFINITY;
        if (isfinite(row[k])) {
            const float l = (row[k] - mx) * inv_temp;
            if (isfinite(l) && l >= log_cut) {
                const float u = (float(tqllm::gumbel_bits(key, ids[k])) + 0.5f) * tqllm::kGumbelUnit;
                v = l - logf(-logf(u));
                if (isfinite(v) && (b < 0 || v > best || (v == best && ids[k] < ids[b]))) {
                    best = v;
                    b = k;
                }
            }
        }
        if (val_out) val_out[k] = v;
    }
    return b;
}

__device__ int coupled_row(const float * row, const uint32_t * ids, const tqllm_cuda::TreeNoise & w, uint32_t index,
                           float sharp, float * val) {
    const int b = coupled_pick_row(row, ids, tqllm::gumbel_key(w.seed, index), w.inv_temp, w.log_cut, val);
    if (b < 0) return -1;
    const float top = val[b];
    const float sc = fmaxf(sharp, 0.f);
    float z = 0.f;
    for (int k = 0; k < 16; ++k) {
        if (!isfinite(val[k])) { val[k] = -INFINITY; continue; }
        val[k] = (val[k] - top) * sc;
        z += expf(val[k]);
    }
    const float lz = logf(z);
    for (int k = 0; k < 16; ++k) if (isfinite(val[k])) val[k] -= lz;
    return b;
}

__global__ void dflash_tree_k(const uint32_t * idx, const float * score, const uint32_t * anchor, int B, int budget,
                              uint32_t * tok, int * par, int * dep, float inv_temp, float min_prob,
                              float * path_prob, uint32_t * chain_tok, float * chain_prob,
                              tqllm_cuda::TreeNoise noise) {
    if (threadIdx.x || blockIdx.x) return;
    constexpr int MAXN = 16, POOL = 256;
    __shared__ float nlp[MAXN], plp[POOL], val[16];
    __shared__ int ncand[MAXN], ndep[MAXN], pd[POOL], pc[POOL], pp[POOL];
    int np = 0, n = 1;
    const uint32_t anc = *anchor;
    tok[0] = anc; par[0] = -1; dep[0] = 0; nlp[0] = 0.f; ncand[0] = 0; ndep[0] = 0;
    if (path_prob) path_prob[0] = 1.f;
    for (int i = 1; i <= budget && i < MAXN; ++i) {
        dep[i] = -1;
        if (path_prob) path_prob[i] = 0.f;
    }
    auto push = [&](int node) {
        const int d = ndep[node] + 1;
        if (d >= B) return;
        const float * row = score + (int64_t(d) * 16 + (d == 1 ? 0 : ncand[node])) * 16;
        if (noise.on) {
            if (coupled_row(row, idx + d * 16, noise, noise.base + uint32_t(d - 1), inv_temp, val) < 0) return;
            for (int k = 0; k < 16 && np < POOL; ++k) {
                if (!isfinite(val[k])) continue;
                plp[np] = nlp[node] + val[k];
                pd[np] = d; pc[np] = k; pp[np] = node; ++np;
            }
            return;
        }
        float mx = row[0];
        for (int k = 1; k < 16; ++k) mx = fmaxf(mx, row[k]);
        float z = 0.f;
        for (int k = 0; k < 16; ++k) z += expf((row[k] - mx) * inv_temp);
        const float lz = logf(z);
        for (int k = 0; k < 16 && np < POOL; ++k, ++np) {
            plp[np] = nlp[node] + (row[k] - mx) * inv_temp - lz;
            pd[np] = d; pc[np] = k; pp[np] = node;
        }
    };
    if (budget > 0) push(0);
    const float log_min = min_prob > 0.f ? logf(min_prob) : -1e30f;
    while (n < budget + 1 && n < MAXN && np > 0) {
        int b = -1;
        for (int i = 0; i < np; ++i) {
            if (b < 0 || plp[i] > plp[b] ||
                (noise.on && plp[i] == plp[b] && idx[pd[i] * 16 + pc[i]] < idx[pd[b] * 16 + pc[b]])) {
                b = i;
            }
        }
        if (n >= 2 && plp[b] < log_min) break;
        tok[n] = idx[pd[b] * 16 + pc[b]];
        par[n] = pp[b];
        dep[n] = pd[b];
        nlp[n] = plp[b];
        ncand[n] = pc[b];
        ndep[n] = pd[b];
        if (path_prob) path_prob[n] = expf(plp[b]);
        --np;
        plp[b] = plp[np]; pd[b] = pd[np]; pc[b] = pc[np]; pp[b] = pp[np];
        push(n++);
    }
    if (chain_tok || chain_prob) {
        const int max_c = (budget < B - 1) ? budget : (B - 1);
        if (chain_tok) chain_tok[0] = anc;
        if (chain_prob) chain_prob[0] = 1.f;
        int pred = 0;
        float cum_lp = 0.f;
        for (int d = 1; d <= max_c && d < MAXN; ++d) {
            const float * row = score + (int64_t(d) * 16 + pred) * 16;
            int best = 0;
            if (noise.on) {
                best = coupled_row(row, idx + d * 16, noise, noise.base + uint32_t(d - 1), inv_temp, val);
                if (best < 0) break;
                cum_lp += val[best];
            } else {
                for (int k = 1; k < 16; ++k) if (row[k] > row[best]) best = k;
                const float mx = row[best];
                float z = 0.f;
                for (int k = 0; k < 16; ++k) z += expf((row[k] - mx) * inv_temp);
                cum_lp += -logf(z);
            }
            if (chain_tok) chain_tok[d] = idx[d * 16 + best];
            if (chain_prob) chain_prob[d] = expf(cum_lp);
            pred = best;
        }
    }
}

__global__ void dflash_chain_k(const uint32_t * idx, const float * score, int want, uint32_t * tok,
                               int idx_stride = 0, int score_stride = 0) {
    if (threadIdx.x) return;
    const int a = int(blockIdx.x);
    if (a) {
        idx += int64_t(a) * idx_stride;
        score += int64_t(a) * score_stride;
        tok += int64_t(a) * want;
    }
    int pred = 0;
    for (int i = 1; i <= want; ++i) {
        const float * row = score + (int64_t(i) * 16 + pred) * 16;
        int b = 0;
        for (int k = 1; k < 16; ++k) if (row[b] < row[k]) b = k;
        pred = b;
        tok[i - 1] = idx[i * 16 + b];
    }
}

__global__ void dflash_chain_coupled_k(const uint32_t * idx, const float * score, int want, uint32_t * tok,
                                       uint64_t seed, uint32_t base, float inv_temp, float log_cut) {
    if (threadIdx.x) return;
    int pred = 0;
    for (int i = 1; i <= want; ++i) {
        const float * row = score + (int64_t(i) * 16 + pred) * 16;
        int b = coupled_pick_row(row, idx + i * 16, tqllm::gumbel_key(seed, base + uint32_t(i - 1)),
                                 inv_temp, log_cut, nullptr);
        if (b < 0) {
            b = 0;
            for (int k = 1; k < 16; ++k) if (isfinite(row[k]) && (!isfinite(row[b]) || row[k] > row[b])) b = k;
        }
        pred = b;
        tok[i - 1] = idx[i * 16 + b];
    }
}

__global__ void dflash_set_int_k(int * dst, int v) { *dst = v; }

__global__ void dflash_set_anchor_pos_k(uint32_t * dst_anchor, uint32_t anchor, int * dst_pos, int pos) {
    *dst_anchor = anchor;
    *dst_pos = pos;
}

__global__ void dflash_pack_drafts_k(uint32_t anchor, const uint32_t * __restrict__ tok, int want,
                                     uint32_t * __restrict__ dst_block_dev0,
                                     uint32_t * __restrict__ dst_drafts_map,
                                     uint32_t * __restrict__ dst_block_sysmem_map) {
    const int lane = int(threadIdx.x);
    if (lane <= want) {
        const uint32_t v = (lane == 0) ? anchor : tok[lane - 1];
        dst_block_dev0[lane] = v;
        if (dst_block_sysmem_map) st_sys_u32_rel(dst_block_sysmem_map + lane, v);
        if (lane > 0 && dst_drafts_map) st_sys_u32_rel(dst_drafts_map + (lane - 1), v);
    }
}

__global__ void __launch_bounds__(32) dfl_rms_128_v8_k(const __nv_bfloat16 * x, int xts, int xrs,
                                                       const float * __restrict__ w, __nv_bfloat16 * y,
                                                       int yts, int yrs, int rows, float eps) {
    const int i = int(blockIdx.x) / rows, r = int(blockIdx.x) % rows, lane = int(threadIdx.x);
    const __nv_bfloat16 * xr = x + int64_t(i) * xts + int64_t(r) * xrs;
    __nv_bfloat16 * yr = y + int64_t(i) * yts + int64_t(r) * yrs;
    float ss = 0.f;
    float xf[8] = {}, wf[8] = {};
    if (lane < 16) {
        load_bf16_8(xr + lane * 8, xf);
        const float4 w0 = reinterpret_cast<const float4 *>(w)[lane * 2 + 0];
        const float4 w1 = reinterpret_cast<const float4 *>(w)[lane * 2 + 1];
        wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
        wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += xf[j] * xf[j];
    }
    // Full-wave32 XOR reduction with lanes 16..31 holding ss = 0.f gives exact 16-lane sum without divergent EXEC masks.
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += shfl_xor(kWave32Mask, ss, o);
    if (lane < 16) {
        const float inv = rsqrtf(ss * (1.f / 128.f) + eps);
        float out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = xf[j] * inv * wf[j];
        reinterpret_cast<uint4 *>(yr)[lane] = pack_bf16_8(out);
    }
}

__global__ void __launch_bounds__(256) dfl_rms_v8_k(const __nv_bfloat16 * x, int xts, int xrs,
                                                    const float * __restrict__ w, __nv_bfloat16 * y,
                                                    int yts, int yrs, int len, int rows, float eps) {
    __shared__ float sh[8];
    const int i = int(blockIdx.x) / rows, r = int(blockIdx.x) % rows, tid = int(threadIdx.x);
    const __nv_bfloat16 * xr = x + int64_t(i) * xts + int64_t(r) * xrs;
    __nv_bfloat16 * yr = y + int64_t(i) * yts + int64_t(r) * yrs;
    const auto * wv = reinterpret_cast<const float4 *>(w);
    const int n8 = len >> 3;
    float ss = 0.f;
    for (int j = tid; j < n8; j += 256) {
        float bx[8];
        load_bf16_8(xr + j * 8, bx);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += bx[k] * bx[k];
    }
    const float inv = rsqrtf(tqllm_cuda::common::block_sum(ss, sh) / float(len) + eps);
    for (int j = tid; j < n8; j += 256) {
        float bx[8];
        load_bf16_8(xr + j * 8, bx);
        const float4 w0 = wv[j * 2 + 0], w1 = wv[j * 2 + 1];
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float out[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = bx[k] * inv * wf[k];
        reinterpret_cast<uint4 *>(yr)[j] = pack_bf16_8(out);
    }
}

__global__ void dfl_rms_k(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts,
                          int yrs, int len, int rows, float eps) {
    __shared__ float sh[32];
    const int i = int(blockIdx.x) / rows, r = int(blockIdx.x) % rows;
    const __nv_bfloat16 * xr = x + int64_t(i) * xts + int64_t(r) * xrs;
    __nv_bfloat16 * yr = y + int64_t(i) * yts + int64_t(r) * yrs;
    float ss = 0.f;
    for (int j = int(threadIdx.x); j < len; j += int(blockDim.x)) {
        const float v = __bfloat162float(xr[j]);
        ss += v * v;
    }
    const float inv = rsqrtf(tqllm_cuda::common::block_sum(ss, sh) / float(len) + eps);
    for (int j = int(threadIdx.x); j < len; j += int(blockDim.x)) {
        yr[j] = __float2bfloat16_rn(__bfloat162float(xr[j]) * inv * w[j]);
    }
}

__global__ void dfl_rope_k(__nv_bfloat16 * x, int ts, int heads, int dim, int rot, const int * dpos0, float theta) {
    const int tkn = int(blockIdx.y), i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x), half = rot / 2;
    if (i >= heads * half) return;
    const int h = i / half, d = i % half;
    const int p = *dpos0 + tkn;
    const float ang = float(p) * (1.f / powf(theta, float(2 * d) / float(rot)));
    const float c = __bfloat162float(__float2bfloat16_rn(cosf(ang)));
    const float s = __bfloat162float(__float2bfloat16_rn(sinf(ang)));
    __nv_bfloat16 * xh = x + int64_t(tkn) * ts + int64_t(h) * dim;
    const float a = __bfloat162float(xh[d]), b = __bfloat162float(xh[d + half]);
    xh[d] = __float2bfloat16_rn(a * c - b * s);
    xh[d + half] = __float2bfloat16_rn(b * c + a * s);
}

__global__ void dfl_rope_multi_k(__nv_bfloat16 * x, int seq_stride, int ts, int heads, int dim, int rot,
                                 const int * dpos0, const int * doff, const int * dn, float theta) {
    const int a = int(blockIdx.z), tkn = int(blockIdx.y);
    if (dn && tkn >= dn[a]) return;
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x), half = rot / 2;
    if (i >= heads * half) return;
    const int h = i / half, d = i % half;
    const int p = dpos0[a] + tkn;
    const float ang = float(p) * (1.f / powf(theta, float(2 * d) / float(rot)));
    const float c = __bfloat162float(__float2bfloat16_rn(cosf(ang)));
    const float s = __bfloat162float(__float2bfloat16_rn(sinf(ang)));
    const int64_t row_off = int64_t(a) * seq_stride + (doff ? int64_t(doff[a]) * ts : 0);
    __nv_bfloat16 * xh = x + row_off + int64_t(tkn) * ts + int64_t(h) * dim;
    const float u = __bfloat162float(xh[d]), b = __bfloat162float(xh[d + half]);
    xh[d] = __float2bfloat16_rn(u * c - b * s);
    xh[d + half] = __float2bfloat16_rn(b * c + u * s);
}

__global__ void dfl_cache_write_v8_k(const __nv_bfloat16 * __restrict__ k0, const __nv_bfloat16 * __restrict__ v0,
                                     int ts, __nv_bfloat16 * __restrict__ kc, __nv_bfloat16 * __restrict__ vc,
                                     const int * __restrict__ dpos0, int width8, int ring) {
    const int pos0 = *dpos0, tkn = int(blockIdx.y), i8 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i8 >= width8) return;
    const int64_t dst8 = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width8 + i8;
    const int64_t src = int64_t(tkn) * ts + i8 * 8;
    reinterpret_cast<uint4 *>(kc)[dst8] = *reinterpret_cast<const uint4 *>(k0 + src);
    reinterpret_cast<uint4 *>(vc)[dst8] = *reinterpret_cast<const uint4 *>(v0 + src);
}

__global__ void dfl_cache_write_k(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, __nv_bfloat16 * kc,
                                  __nv_bfloat16 * vc, const int * dpos0, int width, int ring) {
    const int pos0 = *dpos0, tkn = int(blockIdx.y), i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= width) return;
    const int64_t dst = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width + i;
    kc[dst] = k0[int64_t(tkn) * ts + i];
    vc[dst] = v0[int64_t(tkn) * ts + i];
}

__global__ void dfl_cache_write_multi_k(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int seq_stride, int ts,
                                        __nv_bfloat16 * const * kc_ptrs, __nv_bfloat16 * const * vc_ptrs,
                                        const int * dpos0, const int * doff, const int * dn, int width, int ring) {
    const int a = int(blockIdx.z), tkn = int(blockIdx.y);
    if (dn && tkn >= dn[a]) return;
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= width) return;
    const int pos0 = dpos0[a];
    const int64_t dst = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width + i;
    const int64_t src = int64_t(a) * seq_stride + (doff ? int64_t(doff[a]) * ts : 0) + int64_t(tkn) * ts + i;
    kc_ptrs[a][dst] = k0[src];
    vc_ptrs[a][dst] = v0[src];
}

__global__ void dfl_swiglu_v8_k(const __nv_bfloat16 * __restrict__ gu, int F8, __nv_bfloat16 * __restrict__ act) {
    const int tkn = int(blockIdx.y), f8 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (f8 >= F8) return;
    const int C = F8 * 8;
    float gb[8], ub[8], ob[8];
    load_bf16_8(gu + int64_t(tkn) * 2 * C + f8 * 8, gb);
    load_bf16_8(gu + int64_t(tkn) * 2 * C + C + f8 * 8, ub);
#pragma unroll
    for (int j = 0; j < 8; ++j) ob[j] = (gb[j] / (1.f + expf(-gb[j]))) * ub[j];
    reinterpret_cast<uint4 *>(act + int64_t(tkn) * C)[f8] = pack_bf16_8(ob);
}

__global__ void dfl_swiglu_k(const __nv_bfloat16 * gu, int F, __nv_bfloat16 * act) {
    const int tkn = int(blockIdx.y), f = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (f >= F) return;
    const float a = __bfloat162float(gu[int64_t(tkn) * 2 * F + f]);
    const float u = __bfloat162float(gu[int64_t(tkn) * 2 * F + F + f]);
    act[int64_t(tkn) * F + f] = __float2bfloat16_rn(a / (1.f + expf(-a)) * u);
}

__global__ void dfl_gather_multi_v8_k(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                                      __nv_bfloat16 * dst, int width) {
    const int a = int(blockIdx.z), tkn = int(blockIdx.y);
    if (tkn >= dn[a]) return;
    const int i8 = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 8;
    if (i8 >= width) return;
    const __nv_bfloat16 * sp = src_ptrs[a] + int64_t(tkn) * width + i8;
    __nv_bfloat16 * dp = dst + (int64_t(doff[a]) + tkn) * width + i8;
    if ((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u) *reinterpret_cast<uint4 *>(dp) = *reinterpret_cast<const uint4 *>(sp);
    else for (int k = 0; k < 8; ++k) dp[k] = sp[k];
}

__global__ void dfl_gather_multi_k(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                                   __nv_bfloat16 * dst, int width) {
    const int a = int(blockIdx.z), tkn = int(blockIdx.y);
    if (tkn >= dn[a]) return;
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < width) dst[(int64_t(doff[a]) + tkn) * width + i] = src_ptrs[a][int64_t(tkn) * width + i];
}

__global__ void __launch_bounds__(256) dfl_tp_stage_bf16_k(const uint4 * __restrict__ src_v, uint4 * __restrict__ dst_v,
                                                           int n_vec, int n_u16) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < n_vec) st_sys_u4(dst_v + idx, src_v[idx]);
    const int rem = n_vec * 8 + idx;
    if (rem < n_u16) st_sys_u16(reinterpret_cast<uint16_t *>(dst_v) + rem, reinterpret_cast<const uint16_t *>(src_v)[rem]);
}

__global__ void __launch_bounds__(256) dfl_tp_load_bf16_k(const uint4 * __restrict__ src_v, uint4 * __restrict__ dst_v,
                                                          int n_vec, int n_u16) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < n_vec) dst_v[idx] = ld_sys_u4(src_v + idx);
    const int rem = n_vec * 8 + idx;
    if (rem < n_u16) reinterpret_cast<uint16_t *>(dst_v)[rem] = ld_sys_u16(reinterpret_cast<const uint16_t *>(src_v) + rem);
}

__global__ void __launch_bounds__(256) dfl_tp_sum_bf16_k(const uint4 * __restrict__ a0_v, const uint4 * __restrict__ a1_v,
                                                         uint4 * __restrict__ dst_v, int n_vec, int n_u16,
                                                         bool sys0, bool sys1) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < n_vec) {
        const uint4 u0 = sys0 ? ld_sys_u4(a0_v + idx) : a0_v[idx];
        const uint4 u1 = sys1 ? ld_sys_u4(a1_v + idx) : a1_v[idx];
        const uint32_t w0[4] = {u0.x, u0.y, u0.z, u0.w};
        const uint32_t w1[4] = {u1.x, u1.y, u1.z, u1.w};
        float out[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[2 * j + 0] = bf16_u16_to_f32(uint16_t(w0[j] & 0xFFFFu)) + bf16_u16_to_f32(uint16_t(w1[j] & 0xFFFFu));
            out[2 * j + 1] = bf16_u16_to_f32(uint16_t(w0[j] >> 16)) + bf16_u16_to_f32(uint16_t(w1[j] >> 16));
        }
        dst_v[idx] = pack_bf16_8(out);
    }
    const int rem = n_vec * 8 + idx;
    if (rem < n_u16) {
        const uint16_t x0 = sys0 ? ld_sys_u16(reinterpret_cast<const uint16_t *>(a0_v) + rem) : reinterpret_cast<const uint16_t *>(a0_v)[rem];
        const uint16_t x1 = sys1 ? ld_sys_u16(reinterpret_cast<const uint16_t *>(a1_v) + rem) : reinterpret_cast<const uint16_t *>(a1_v)[rem];
        reinterpret_cast<__nv_bfloat16 *>(dst_v)[rem] = __float2bfloat16_rn(bf16_u16_to_f32(x0) + bf16_u16_to_f32(x1));
    }
}

__device__ __forceinline__ void dfl_pack_bfp10_8(const float (&f)[8], uint2 & lo8, uint32_t & hi16, uint32_t & code8) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    if (!(amax > 0.0f)) { lo8 = make_uint2(0u, 0u); hi16 = 0u; code8 = 0u; return; }
    const uint32_t u_raw = __float_as_uint(amax * (1.0f / 511.0f));
    if (u_raw >= 0x7F800000u) { lo8 = make_uint2(0u, 0u); hi16 = 0u; code8 = 0u; return; }
    const uint32_t u_ceil = (u_raw + 0x001FFFFFu) & 0xFFE00000u;
    const int exp_sc = int((u_ceil >> 23) & 0xFFu);
    if (exp_sc < 85) { lo8 = make_uint2(0u, 0u); hi16 = 0u; code8 = 0u; return; }
    const uint32_t e6 = (exp_sc > 147) ? 63u : uint32_t(exp_sc - 84);
    const uint32_t m2 = (exp_sc > 147) ? 3u : ((u_ceil >> 21) & 3u);
    code8 = (e6 << 2) | m2;
    const float sc = __uint_as_float(((e6 + 84u) << 23) | (m2 << 21));
    const float inv = 1.0f / sc;
    uint32_t w0 = 0u, w1 = 0u, h16 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qi = __float2int_rn(f[j] * inv);
        qi = qi < -511 ? -511 : (qi > 511 ? 511 : qi);
        const uint32_t u = uint32_t(qi + 512) & 0x3FFu;
        w0 |= (u & 0xFFu) << (8 * j);
        h16 |= (u >> 8) << (2 * j);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qi = __float2int_rn(f[4 + j] * inv);
        qi = qi < -511 ? -511 : (qi > 511 ? 511 : qi);
        const uint32_t u = uint32_t(qi + 512) & 0x3FFu;
        w1 |= (u & 0xFFu) << (8 * j);
        h16 |= (u >> 8) << (8 + 2 * j);
    }
    lo8 = make_uint2(w0, w1);
    hi16 = h16;
}

__device__ __forceinline__ void dfl_unpack_bfp10_v8(const uint8_t * peer_bytes, size_t g_tot, int v, float (&out)[8]) {
    const auto * lo_u2 = reinterpret_cast<const uint2 *>(peer_bytes);
    const auto * hi_u32 = reinterpret_cast<const uint32_t *>(peer_bytes + g_tot * 16u);
    const auto * exp_u32 = reinterpret_cast<const uint32_t *>(peer_bytes + g_tot * 20u);
    const uint32_t code8 = (ld_sys_u32(exp_u32 + (v >> 2)) >> ((v & 3) * 8)) & 0xFFu;
    if (code8 == 0u) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = 0.0f;
        return;
    }
    const uint2 lo8 = ld_sys_u2(lo_u2 + v);
    const uint32_t hi16 = (ld_sys_u32(hi_u32 + (v >> 1)) >> ((v & 1) * 16)) & 0xFFFFu;
    const float sc = __uint_as_float((((code8 >> 2) + 84u) << 23) | ((code8 & 3u) << 21));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u0 = ((lo8.x >> (8 * j)) & 0xFFu) | (((hi16 >> (2 * j)) & 3u) << 8);
        out[j] = float(int(u0) - 512) * sc;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u1 = ((lo8.y >> (8 * j)) & 0xFFu) | (((hi16 >> (8 + 2 * j)) & 3u) << 8);
        out[4 + j] = float(int(u1) - 512) * sc;
    }
}

__global__ void __launch_bounds__(128) dfl_tp_stage_bfp10_k(const __nv_bfloat16 * __restrict__ src,
                                                            uint8_t * __restrict__ dst_bytes, size_t g_tot) {
    const size_t g = size_t(blockIdx.x) * 128u + size_t(threadIdx.x);
    const int lane = int(threadIdx.x) & 31;
    const size_t warp_g0 = size_t(blockIdx.x) * 128u + (size_t(threadIdx.x) & ~size_t(31u));
    auto * lo_u4 = reinterpret_cast<uint4 *>(dst_bytes);
    auto * hi_u32 = reinterpret_cast<uint32_t *>(dst_bytes + g_tot * 16u);
    auto * exp_u32 = reinterpret_cast<uint32_t *>(dst_bytes + g_tot * 20u);
    uint32_t e16 = 0u;
    if (g < g_tot) {
        float f0[8], f1[8];
        load_bf16_8(src + g * 16u + 0u, f0);
        load_bf16_8(src + g * 16u + 8u, f1);
        uint2 lo0, lo1;
        uint32_t hi0, hi1, c0, c1;
        dfl_pack_bfp10_8(f0, lo0, hi0, c0);
        dfl_pack_bfp10_8(f1, lo1, hi1, c1);
        st_sys_u4(lo_u4 + g, make_uint4(lo0.x, lo0.y, lo1.x, lo1.y));
        st_sys_u32(hi_u32 + g, hi0 | (hi1 << 16));
        e16 = c0 | (c1 << 8);
    }
    const uint32_t e_lo = shfl(kWave32Mask, e16, (lane << 1) & 31);
    const uint32_t e_hi = shfl(kWave32Mask, e16, ((lane << 1) + 1) & 31);
    const size_t pair_g = warp_g0 + size_t(lane << 1);
    if (lane < 16 && pair_g < g_tot) st_sys_u32(exp_u32 + (pair_g >> 1), e_lo | (e_hi << 16));
}

__global__ void __launch_bounds__(256) dfl_tp_sum_bfp10_k(const __nv_bfloat16 * __restrict__ local_b,
                                                          const uint8_t * __restrict__ peer_bytes,
                                                          uint4 * __restrict__ dst_v, size_t g_tot, int n_vec) {
    const int v = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (v < n_vec) {
        float lf[8], pf[8], out[8];
        load_bf16_8(local_b + size_t(v) * 8u, lf);
        dfl_unpack_bfp10_v8(peer_bytes, g_tot, v, pf);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = lf[j] + pf[j];
        dst_v[v] = pack_bf16_8(out);
    }
}

}  // namespace

namespace tqllm_cuda {

void dflash_conv(const __nv_bfloat16 * h, const __nv_bfloat16 * dyn, int dyn_stride, const float * base, int side,
                 __nv_bfloat16 * y, int n, int channels, int group, cudaStream_t s, int block,
                 const __nv_bfloat16 * residual, void * fq4_xt, void * fq4_meta) {
    if (n <= 0 || channels <= 0) return;
    if (fq4_xt || fq4_meta) throw std::runtime_error("dflash_conv: FQ4 prequant is not supported on the HIP backend");
    if (!h || !dyn || !base || !y) throw std::invalid_argument("dflash_conv: null pointer");
    if ((channels & 7) == 0 && (group & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(h) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(base) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(y) & 15u) == 0u &&
        (!residual || (reinterpret_cast<uintptr_t>(residual) & 15u) == 0u)) {
        const int c8 = channels >> 3;
        dflash_conv_v8_k<<<dim3(unsigned((c8 + 127) / 128), unsigned(n)), 128, 0, s>>>(
            h, dyn, dyn_stride, base, side, y, residual, channels, group, block);
    } else {
        dflash_conv_k<<<dim3(unsigned((channels + 255) / 256), unsigned(n)), 256, 0, s>>>(
            h, dyn, dyn_stride, base, side, y, residual, channels, group, block);
    }
    tqllm_hip::check_launch("dflash_conv");
}

void dflash_lattice(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate, int gate_stride,
                    SelTable next, SelTable prev, uint32_t anchor, int n, int rank,
                    float * score, cudaStream_t s, const uint32_t * anchor_dev) {
    if (n < 2) return;
    if (next.q4k != prev.q4k) throw std::runtime_error("dflash_lattice: selector tables in different formats");
    if (rank <= 0 || rank > 1024 || (next.q4k && (rank % 256) != 0) ||
        !cand || !unary || !gate || !next.p || !prev.p || !score) {
        throw std::invalid_argument("dflash_lattice: invalid rank or pointer");
    }
    const dim3 grid(unsigned(n - 1), 16u);
    const unsigned threads = unsigned(((rank + 31) / 32) * 32);
    if (next.q4k) dflash_lattice_k<true><<<grid, threads, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, anchor, anchor_dev, rank, score);
    else dflash_lattice_k<false><<<grid, threads, 0, s>>>(cand, unary, gate, gate_stride, next.p, prev.p, anchor, anchor_dev, rank, score);
    tqllm_hip::check_launch("dflash_lattice");
}

void dflash_lattice_multi(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate,
                          int cand_seq_stride, int gate_seq_stride, int score_seq_stride, int gate_stride,
                          SelTable next, SelTable prev, int n, int rank, float * score,
                          const uint32_t * anchor_dev, int S, cudaStream_t s) {
    if (n < 2 || S <= 0) return;
    if (next.q4k != prev.q4k) throw std::runtime_error("dflash_lattice_multi: selector tables in different formats");
    if (rank <= 0 || rank > 1024 || (next.q4k && (rank % 256) != 0) ||
        !cand || !unary || !gate || !next.p || !prev.p || !score) {
        throw std::invalid_argument("dflash_lattice_multi: invalid rank or pointer");
    }
    const dim3 grid(unsigned(n - 1), 16u, unsigned(S));
    const unsigned threads = unsigned(((rank + 31) / 32) * 32);
    if (next.q4k) {
        dflash_lattice_k<true><<<grid, threads, 0, s>>>(
            cand, unary, gate, gate_stride, next.p, prev.p, 0, anchor_dev, rank, score,
            cand_seq_stride, gate_seq_stride, score_seq_stride);
    } else {
        dflash_lattice_k<false><<<grid, threads, 0, s>>>(
            cand, unary, gate, gate_stride, next.p, prev.p, 0, anchor_dev, rank, score,
            cand_seq_stride, gate_seq_stride, score_seq_stride);
    }
    tqllm_hip::check_launch("dflash_lattice_multi");
}

void gather_path(const PathGather * descs, int n, const int * cols, int k, int pos, cudaStream_t s) {
    if (n > 0 && k > 1) {
        gather_path_k<<<unsigned(n), 256, 0, s>>>(descs, cols, k, pos);
        tqllm_hip::check_launch("gather_path");
    }
}

void map_ids(uint32_t * idx, const uint32_t * ids, int n, cudaStream_t s) {
    if (n <= 0) return;
    map_ids_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(idx, ids, n);
    tqllm_hip::check_launch("map_ids");
}

void dflash_tree(const uint32_t * idx, const float * score, const uint32_t * anchor, int B, int budget, uint32_t * tok,
                 int * par, int * dep, cudaStream_t s, float inv_temp, float min_prob,
                 float * path_prob, uint32_t * chain_tok, float * chain_prob, const TreeNoise & noise) {
    dflash_tree_k<<<1, 32, 0, s>>>(idx, score, anchor, B, budget, tok, par, dep, inv_temp, min_prob,
                                   path_prob, chain_tok, chain_prob, noise);
    tqllm_hip::check_launch("dflash_tree");
}

void dflash_chain(const uint32_t * idx, const float * score, int want, uint32_t * tok, cudaStream_t s) {
    if (want > 0) {
        dflash_chain_k<<<1, 32, 0, s>>>(idx, score, want, tok);
        tqllm_hip::check_launch("dflash_chain");
    }
}

void dflash_chain_coupled(const uint32_t * idx, const float * score, int want, uint32_t * tok, uint64_t seed,
                          uint32_t base, float inv_temp, float log_cut, cudaStream_t s) {
    if (want > 0) {
        dflash_chain_coupled_k<<<1, 32, 0, s>>>(idx, score, want, tok, seed, base, inv_temp, log_cut);
        tqllm_hip::check_launch("dflash_chain_coupled");
    }
}

void dflash_chain_multi(const uint32_t * idx, const float * score, int idx_stride, int score_stride, int want,
                        uint32_t * tok, int S, cudaStream_t s) {
    if (want > 0 && S > 0) {
        dflash_chain_k<<<unsigned(S), 32, 0, s>>>(idx, score, want, tok, idx_stride, score_stride);
        tqllm_hip::check_launch("dflash_chain_multi");
    }
}

void dflash_set_int(int * dst, int v, cudaStream_t s) {
    dflash_set_int_k<<<1, 1, 0, s>>>(dst, v);
    tqllm_hip::check_launch("dflash_set_int");
}

void dflash_set_anchor_pos(uint32_t * dst_anchor, uint32_t anchor, int * dst_pos, int pos, cudaStream_t s) {
    dflash_set_anchor_pos_k<<<1, 1, 0, s>>>(dst_anchor, anchor, dst_pos, pos);
    tqllm_hip::check_launch("dflash_set_anchor_pos");
}

void dflash_pack_drafts(uint32_t anchor, const uint32_t * tok, int want, uint32_t * dst_block_dev0,
                        uint32_t * dst_drafts_map, uint32_t * dst_block_sysmem_map, cudaStream_t s) {
    if (want > 0) {
        dflash_pack_drafts_k<<<1, 32, 0, s>>>(anchor, tok, want, dst_block_dev0, dst_drafts_map, dst_block_sysmem_map);
        tqllm_hip::check_launch("dflash_pack_drafts");
    }
}

void dflash_rms(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts, int yrs,
                int len, int rows, int n, float eps, cudaStream_t s, void * fq4_xt, void * fq4_meta) {
    if (rows <= 0 || n <= 0 || len <= 0) return;
    if (fq4_xt || fq4_meta) throw std::runtime_error("dflash_rms: FQ4 prequant is not supported on the HIP backend");
    if (!x || !w || !y) throw std::invalid_argument("dflash_rms: null pointer");
    const bool aligned = ((len & 7) == 0) && ((xts & 7) == 0) && ((xrs & 7) == 0) && ((yts & 7) == 0) && ((yrs & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    if (aligned && len == 128) {
        dfl_rms_128_v8_k<<<unsigned(rows * n), 32, 0, s>>>(x, xts, xrs, w, y, yts, yrs, rows, eps);
    } else if (aligned) {
        dfl_rms_v8_k<<<unsigned(rows * n), 256, 0, s>>>(x, xts, xrs, w, y, yts, yrs, len, rows, eps);
    } else {
        dfl_rms_k<<<unsigned(rows * n), 256, 0, s>>>(x, xts, xrs, w, y, yts, yrs, len, rows, eps);
    }
    tqllm_hip::check_launch("dflash_rms");
}

void dflash_rope(__nv_bfloat16 * x, int ts, int n, int heads, int dim, int rot, const int * dpos0, float theta,
                 cudaStream_t s) {
    if (n <= 0) return;
    if (!x || !dpos0 || heads <= 0 || rot < 2 || (rot % 2) != 0 || dim < rot) {
        throw std::invalid_argument("dflash_rope: invalid shape or pointer");
    }
    dfl_rope_k<<<dim3(unsigned((heads * (rot / 2) + 127) / 128), unsigned(n)), 128, 0, s>>>(x, ts, heads, dim, rot, dpos0, theta);
    tqllm_hip::check_launch("dflash_rope");
}

void dflash_rope_multi(__nv_bfloat16 * x, int seq_stride, int ts, int max_n, int heads, int dim, int rot,
                       const int * dpos0, const int * doff, const int * dn, int S, float theta, cudaStream_t s) {
    if (S <= 0 || max_n <= 0) return;
    if (!x || !dpos0 || heads <= 0 || rot < 2 || (rot % 2) != 0 || dim < rot) {
        throw std::invalid_argument("dflash_rope_multi: invalid shape or pointer");
    }
    dfl_rope_multi_k<<<dim3(unsigned((heads * (rot / 2) + 127) / 128), unsigned(max_n), unsigned(S)), 128, 0, s>>>(
        x, seq_stride, ts, heads, dim, rot, dpos0, doff, dn, theta);
    tqllm_hip::check_launch("dflash_rope_multi");
}

void dflash_cache_write(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, __nv_bfloat16 * kc,
                        __nv_bfloat16 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t s, int ring) {
    const int width = kvheads * dim;
    if (n <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (ts & 7) == 0 && (reinterpret_cast<uintptr_t>(k0) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(v0) & 15u) == 0u && (reinterpret_cast<uintptr_t>(kc) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(vc) & 15u) == 0u) {
        const int width8 = width >> 3;
        dfl_cache_write_v8_k<<<dim3(unsigned((width8 + 127) / 128), unsigned(n)), 128, 0, s>>>(
            k0, v0, ts, kc, vc, dpos0, width8, ring);
    } else {
        dfl_cache_write_k<<<dim3(unsigned((width + 255) / 256), unsigned(n)), 256, 0, s>>>(
            k0, v0, ts, kc, vc, dpos0, width, ring);
    }
    tqllm_hip::check_launch("dflash_cache_write");
}

void dflash_cache_write_multi(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int seq_stride, int ts, int max_n,
                              __nv_bfloat16 * const * kc_ptrs, __nv_bfloat16 * const * vc_ptrs,
                              const int * dpos0, const int * doff, const int * dn, int kvheads, int dim,
                              int S, cudaStream_t s, int ring) {
    const int width = kvheads * dim;
    if (S > 0 && max_n > 0 && width > 0) {
        dfl_cache_write_multi_k<<<dim3(unsigned((width + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
            k0, v0, seq_stride, ts, kc_ptrs, vc_ptrs, dpos0, doff, dn, width, ring);
        tqllm_hip::check_launch("dflash_cache_write_multi");
    }
}

void dflash_swiglu(const __nv_bfloat16 * gu, int n, int F, __nv_bfloat16 * act, cudaStream_t s,
                   void * fq4_xt, void * fq4_meta) {
    if (n <= 0 || F <= 0) return;
    if (fq4_xt || fq4_meta) throw std::runtime_error("dflash_swiglu: FQ4 prequant is not supported on the HIP backend");
    if ((F & 7) == 0 && (reinterpret_cast<uintptr_t>(gu) & 15u) == 0u &&
        act && (reinterpret_cast<uintptr_t>(act) & 15u) == 0u) {
        const int F8 = F >> 3;
        dfl_swiglu_v8_k<<<dim3(unsigned((F8 + 255) / 256), unsigned(n)), 256, 0, s>>>(gu, F8, act);
    } else {
        dfl_swiglu_k<<<dim3(unsigned((F + 255) / 256), unsigned(n)), 256, 0, s>>>(gu, F, act);
    }
    tqllm_hip::check_launch("dflash_swiglu");
}

void dflash_gather_multi(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                         __nv_bfloat16 * dst, int width, int max_n, int S, cudaStream_t s) {
    if (S <= 0 || max_n <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        dfl_gather_multi_v8_k<<<dim3(unsigned(((width >> 3) + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
            src_ptrs, doff, dn, dst, width);
    } else {
        dfl_gather_multi_k<<<dim3(unsigned((width + 255) / 256), unsigned(max_n), unsigned(S)), 256, 0, s>>>(
            src_ptrs, doff, dn, dst, width);
    }
    tqllm_hip::check_launch("dflash_gather_multi");
}

void dflash_tp_stage_bf16(const __nv_bfloat16 * src, __nv_bfloat16 * dst_sysmem, int n_bf16, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    const bool a16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst_sysmem)) & 15u) == 0u;
    const int n_vec = a16 ? (n_bf16 >> 3) : 0;
    const int blocks = (std::max(n_vec, n_bf16 - n_vec * 8) + 255) / 256;
    dfl_tp_stage_bf16_k<<<unsigned(std::max(1, blocks)), 256, 0, s>>>(
        reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst_sysmem), n_vec, n_bf16);
    tqllm_hip::check_launch("dflash_tp_stage_bf16");
}

void dflash_tp_load_bf16(const __nv_bfloat16 * src_sysmem, __nv_bfloat16 * dst_local, int n_bf16, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    const bool a16 = ((reinterpret_cast<uintptr_t>(src_sysmem) | reinterpret_cast<uintptr_t>(dst_local)) & 15u) == 0u;
    const int n_vec = a16 ? (n_bf16 >> 3) : 0;
    const int blocks = (std::max(n_vec, n_bf16 - n_vec * 8) + 255) / 256;
    dfl_tp_load_bf16_k<<<unsigned(std::max(1, blocks)), 256, 0, s>>>(
        reinterpret_cast<const uint4 *>(src_sysmem), reinterpret_cast<uint4 *>(dst_local), n_vec, n_bf16);
    tqllm_hip::check_launch("dflash_tp_load_bf16");
}

void dflash_tp_sum_bf16(const __nv_bfloat16 * a0, const __nv_bfloat16 * a1, __nv_bfloat16 * dst,
                        int n_bf16, bool sys0, bool sys1, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    const bool a16 = ((reinterpret_cast<uintptr_t>(a0) | reinterpret_cast<uintptr_t>(a1) |
                       reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u;
    const int n_vec = a16 ? (n_bf16 >> 3) : 0;
    const int blocks = (std::max(n_vec, n_bf16 - n_vec * 8) + 255) / 256;
    dfl_tp_sum_bf16_k<<<unsigned(std::max(1, blocks)), 256, 0, s>>>(
        reinterpret_cast<const uint4 *>(a0), reinterpret_cast<const uint4 *>(a1),
        reinterpret_cast<uint4 *>(dst), n_vec, n_bf16, sys0, sys1);
    tqllm_hip::check_launch("dflash_tp_sum_bf16");
}

void dflash_tp_stage_bfp10(const __nv_bfloat16 * src, __nv_bfloat16 * dst_sysmem, int n_bf16, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    if ((n_bf16 & 31) != 0 || ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst_sysmem)) & 15u) != 0u) {
        dflash_tp_stage_bf16(src, dst_sysmem, n_bf16, s);
        return;
    }
    const size_t g_tot = size_t(n_bf16) >> 4;
    dfl_tp_stage_bfp10_k<<<unsigned((g_tot + 127u) / 128u), 128, 0, s>>>(
        src, reinterpret_cast<uint8_t *>(dst_sysmem), g_tot);
    tqllm_hip::check_launch("dflash_tp_stage_bfp10");
}

void dflash_tp_sum_bfp10(const __nv_bfloat16 * a0, const __nv_bfloat16 * a1, __nv_bfloat16 * dst,
                         int n_bf16, bool sys0, bool sys1, cudaStream_t s) {
    if (n_bf16 <= 0) return;
    if ((n_bf16 & 31) != 0 || (sys0 == sys1) ||
        ((reinterpret_cast<uintptr_t>(a0) | reinterpret_cast<uintptr_t>(a1) |
          reinterpret_cast<uintptr_t>(dst)) & 15u) != 0u) {
        dflash_tp_sum_bf16(a0, a1, dst, n_bf16, sys0, sys1, s);
        return;
    }
    const __nv_bfloat16 * local_b = sys0 ? a1 : a0;
    const uint8_t * peer_bytes = reinterpret_cast<const uint8_t *>(sys0 ? a0 : a1);
    const size_t g_tot = size_t(n_bf16) >> 4;
    const int n_vec = n_bf16 >> 3;
    dfl_tp_sum_bfp10_k<<<unsigned((n_vec + 255) / 256), 256, 0, s>>>(
        local_b, peer_bytes, reinterpret_cast<uint4 *>(dst), g_tot, n_vec);
    tqllm_hip::check_launch("dflash_tp_sum_bfp10");
}

}  // namespace tqllm_cuda
