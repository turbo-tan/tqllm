// Native AMD ROCm/HIP wave32 FlashNext / Qwen4 attention prep and dense / multi / tree attention kernels
// for RDNA3 / RDNA4 (gfx11xx / gfx12xx).
#include "hip_device.cuh"
#include "hip_wmma.cuh"

#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

using tqllm_hip::bf16_u16_to_f32;
using tqllm_hip::kWave32Mask;
using tqllm_hip::shfl_xor;

constexpr int kTreeMaxN = 16;

// ---- Attention prep / dense / multi / tree ----

__device__ __forceinline__ void attn_prep_row_body(
    bool is_q, const float * src, const float * weight, const float2 * tab_row,
    float * q_dst, __nv_bfloat16 * kc_dst, __nv_bfloat16 * vc_dst, const float * v_src,
    int dim, int rotary, float eps, int lane
) {
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += shfl_xor(kWave32Mask, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float val = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab_row[d % half];
            const int od = d < half ? d + half : d - half;
            const float other = __fmul_rn(__fmul_rn(src[od], inv), weight[od]);
            val = d < half ? val * cs.x - other * cs.y : val * cs.x + other * cs.y;
        }
        if (is_q) q_dst[d] = val;
        else {
            kc_dst[d] = __float2bfloat16_rn(val);
            vc_dst[d] = __float2bfloat16_rn(v_src[d]);
        }
    }
}

__global__ void fn_attention_prep_k(const float * qg, const float * k, const float * v, const float * qw,
                                    const float * kw, float * q, __nv_bfloat16 * kc, __nv_bfloat16 * vc,
                                    const float2 * tab, int heads, int kvheads, int dim, int n, int rotary,
                                    float eps, const int * d_pos = nullptr, bool cache_linear = false) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31, qrows = heads * n;
    if (row >= qrows + kvheads * n) return;
    const bool is_q = row < qrows;
    const int r = is_q ? row : row - qrows, hs = is_q ? heads : kvheads, head = r % hs, token = r / hs;
    const float * src = is_q ? qg + (int64_t(token) * heads + head) * dim * 2 : k + (int64_t(token) * kvheads + head) * dim;
    const int half = rotary / 2;
    const int pos = d_pos ? *d_pos : 0;
    const int cpos = cache_linear ? 0 : pos;
    const float2 * tab_row = tab + int64_t(pos + token) * half;
    const int64_t dst_off = int64_t(r) * dim;
    const int64_t cache_off = (int64_t(cpos) * kvheads + r) * dim;
    attn_prep_row_body(is_q, src, is_q ? qw : kw, tab_row, q + dst_off, kc + cache_off, vc + cache_off, v + dst_off,
                       dim, rotary, eps, lane);
}

__global__ void fn_attention_prep_multi_dpos_k(
    const float * qg, const float * k, const float * v, const float * qw, const float * kw, float * q,
    const AttnPrepSeqs seqs, __nv_bfloat16 * kc_lin, __nv_bfloat16 * vc_lin, const float2 * tab,
    int heads, int kvheads, int dim, int total_n, int rotary, float eps, bool cache_linear
) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31, qrows = heads * total_n;
    if (row >= qrows + kvheads * total_n) return;
    const bool is_q = row < qrows;
    const int r = is_q ? row : row - qrows, hs = is_q ? heads : kvheads, head = r % hs, token = r / hs;
    int sq = 0;
    while (sq + 1 < seqs.count && token >= seqs.off[sq + 1]) ++sq;
    const int local_t = token - seqs.off[sq];
    const int pos = seqs.d_pos ? seqs.d_pos[sq] : seqs.pos[sq];
    const float * src = is_q ? qg + (int64_t(token) * heads + head) * dim * 2 : k + (int64_t(token) * kvheads + head) * dim;
    const int half = rotary / 2;
    const float2 * tab_row = tab + int64_t(pos + local_t) * half;
    __nv_bfloat16 * kc_base = cache_linear ? kc_lin : seqs.k[sq] + int64_t(pos) * kvheads * dim;
    __nv_bfloat16 * vc_base = cache_linear ? vc_lin : seqs.v[sq] + int64_t(pos) * kvheads * dim;
    const int k_tok = cache_linear ? token : local_t;
    const int64_t k_off = (int64_t(k_tok) * kvheads + head) * dim;
    const int64_t v_off = (int64_t(token) * kvheads + head) * dim;
    attn_prep_row_body(is_q, src, is_q ? qw : kw, tab_row,
                       q + (int64_t(token) * heads + head) * dim, kc_base + k_off, vc_base + k_off, v + v_off,
                       dim, rotary, eps, lane);
}

__global__ void fn_attention_prep_tree_k(
    const float * qg, const float * k, const float * v, const float * qw, const float * kw, float * q,
    __nv_bfloat16 * kc, __nv_bfloat16 * vc, const float2 * tab, int heads, int kvheads, int dim, int n,
    int rotary, float eps, const int * d_pos, const int * d_dep, bool cache_linear = false
) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31, qrows = heads * n;
    if (row >= qrows + kvheads * n) return;
    const bool is_q = row < qrows;
    const int r = is_q ? row : row - qrows, hs = is_q ? heads : kvheads, head = r % hs, token = r / hs;
    const float * src = is_q ? qg + (int64_t(token) * heads + head) * dim * 2 : k + (int64_t(token) * kvheads + head) * dim;
    const int half = rotary / 2;
    const int pos = *d_pos, depth = d_dep[token];
    const int cpos = cache_linear ? 0 : pos;
    const float2 * tab_row = tab + int64_t(pos + depth) * half;
    const int64_t dst_off = int64_t(r) * dim;
    const int64_t cache_off = (int64_t(cpos) * kvheads + r) * dim;
    attn_prep_row_body(is_q, src, is_q ? qw : kw, tab_row, q + dst_off, kc + cache_off, vc + cache_off, v + dst_off,
                       dim, rotary, eps, lane);
}

__device__ __forceinline__ int attn_seq_of(const AttnSeqs & s, int row) {
    int q = 0;
    while (q + 1 < s.count && row >= s.off[q + 1]) ++q;
    return q;
}

__global__ void fn_rope_table_multi_k(float2 * tab, const AttnSeqs seqs, int n, int rotary, float theta) {
    const int half = rotary / 2, i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n * half) return;
    const int row = i / half, pair = i % half, sq = attn_seq_of(seqs, row);
    const double angle = double(seqs.pos[sq] + row - seqs.off[sq]) / pow(double(theta), double(2 * pair) / rotary);
    tab[i] = make_float2(float(cos(angle)), float(sin(angle)));
}

__global__ void fn_attention_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v,
                               float * out, int heads, int kvheads, int dim, int pos) {
    const int head = int(blockIdx.x), token = int(blockIdx.y), tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int kh = head / (heads / kvheads), count = pos + token + 1;
    const float * query = q + (int64_t(token) * heads + head) * dim;
    extern __shared__ float scores[];
    __shared__ float reduction[128];
    for (int key = warp; key < count; key += 4) {
        float dot = 0.f;
        for (int d = lane; d < dim; d += 32) dot += query[d] * __bfloat162float(k[(int64_t(key) * kvheads + kh) * dim + d]);
        for (int step = 16; step; step >>= 1) dot += shfl_xor(kWave32Mask, dot, step);
        if (!lane) scores[key] = dot / sqrtf(float(dim));
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int key = tid; key < count; key += 128) maximum = fmaxf(maximum, scores[key]);
    reduction[tid] = maximum;
    __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if (tid < step) reduction[tid] = fmaxf(reduction[tid], reduction[tid + step]);
        __syncthreads();
    }
    maximum = reduction[0];
    __syncthreads();
    float sum = 0.f;
    for (int key = tid; key < count; key += 128) {
        scores[key] = expf(scores[key] - maximum);
        sum += scores[key];
    }
    reduction[tid] = sum;
    __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if (tid < step) reduction[tid] += reduction[tid + step];
        __syncthreads();
    }
    const float inv = 1.f / reduction[0];
    for (int d = tid; d < dim; d += 128) {
        float value = 0.f;
        for (int key = 0; key < count; ++key) value += scores[key] * __bfloat162float(v[(int64_t(key) * kvheads + kh) * dim + d]);
        out[(int64_t(token) * heads + head) * dim + d] = value * inv;
    }
}

__device__ __forceinline__ void attention_split_body(const float * query, const __nv_bfloat16 * k, const __nv_bfloat16 * v,
                                                     float * out, int kh, int kvheads, int dim, int count, int split, int chunk) {
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int begin = split * chunk, end = min(count, begin + chunk);
    extern __shared__ float sm[];
    float * scores = sm;
    float * acc = sm + chunk;
    __shared__ float red[8];
    if (begin >= end) {
        if (!tid) { out[dim] = -INFINITY; out[dim + 1] = 0.f; }
        return;
    }
    const float scale = 1.f / sqrtf(float(dim));
    for (int key = begin + warp; key < end; key += 8) {
        float dot = 0.f;
        const __nv_bfloat16 * kr = k + (int64_t(key) * kvheads + kh) * dim;
        for (int d = lane; d < dim; d += 32) dot += query[d] * __bfloat162float(kr[d]);
        for (int st = 16; st; st >>= 1) dot += shfl_xor(kWave32Mask, dot, st);
        if (!lane) scores[key - begin] = dot * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int i = tid; i < end - begin; i += int(blockDim.x)) m = fmaxf(m, scores[i]);
    for (int st = 16; st; st >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, st));
    if (!lane) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float l = 0.f;
    for (int i = tid; i < end - begin; i += int(blockDim.x)) {
        const float e = expf(scores[i] - m);
        scores[i] = e;
        l += e;
    }
    for (int st = 16; st; st >>= 1) l += shfl_xor(kWave32Mask, l, st);
    if (!lane) red[warp] = l;
    __syncthreads();
    float a[8] = {};
    const int per = dim / 32;
    for (int key = begin + warp; key < end; key += 8) {
        const float w = scores[key - begin];
        const __nv_bfloat16 * vr = v + (int64_t(key) * kvheads + kh) * dim;
        for (int j = 0; j < per; ++j) a[j] += w * __bfloat162float(vr[lane + 32 * j]);
    }
    for (int j = 0; j < per; ++j) acc[warp * dim + lane + 32 * j] = a[j];
    __syncthreads();
    for (int d = tid; d < dim; d += int(blockDim.x)) {
        float t = 0.f;
        for (int w = 0; w < 8; ++w) t += acc[w * dim + d];
        out[d] = t;
    }
    if (!tid) {
        float t = 0.f;
        for (int w = 0; w < 8; ++w) t += red[w];
        out[dim] = m;
        out[dim + 1] = t;
    }
}

__global__ void fn_attention_split_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                     int heads, int kvheads, int dim, int pos, int chunk, int splits) {
    const int head = int(blockIdx.x), token = int(blockIdx.y), split = int(blockIdx.z);
    attention_split_body(q + (int64_t(token) * heads + head) * dim, k, v,
                         part + ((int64_t(token) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, pos + token + 1, split, chunk);
}

__global__ void fn_attention_split_dpos_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                          int heads, int kvheads, int dim, const int * d_pos, int chunk, int splits,
                                          int tok_off = 0) {
    const int head = int(blockIdx.x), token = int(blockIdx.y), split = int(blockIdx.z);
    attention_split_body(q + (int64_t(token) * heads + head) * dim, k, v,
                         part + ((int64_t(token) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, (*d_pos) + tok_off + token + 1, split, chunk);
}

__global__ void fn_attention_split_multi_k(const float * q, const AttnSeqs seqs, float * part, int heads, int kvheads,
                                           int dim, int chunk, int splits) {
    const int head = int(blockIdx.x), row = int(blockIdx.y), split = int(blockIdx.z), sq = attn_seq_of(seqs, row);
    const int pos = seqs.d_pos ? seqs.d_pos[sq] : seqs.pos[sq];
    attention_split_body(q + (int64_t(row) * heads + head) * dim, seqs.k[sq], seqs.v[sq],
                         part + ((int64_t(row) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, pos + row - seqs.off[sq] + 1, split, chunk);
}

template <bool DPOS, int GQA_MAX = 4, int BN = 2>
__global__ void fn_attention_split_gqa_k(
    const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k, const __nv_bfloat16 * __restrict__ v,
    float * __restrict__ part, int heads, int kvheads, int dim, int n, int pos, const int * d_pos, int chunk, int splits,
    int tok_off = 0
) {
    const int kh = int(blockIdx.x), t0 = int(blockIdx.y) * BN, split = int(blockIdx.z);
    const int gqa = heads / kvheads, nt = min(BN, n - t0);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int count_base = (DPOS ? (*d_pos) : pos) + tok_off;
    const int begin = split * chunk;
    const int end_max = min(count_base + t0 + nt, begin + chunk);
    if (begin >= end_max) {
        for (int p = tid; p < gqa * nt; p += 256) {
            const int gh = p / nt, tt = p % nt;
            float * out = part + ((int64_t(t0 + tt) * heads + kh * gqa + gh) * splits + split) * (dim + 2);
            out[dim] = -INFINITY;
            out[dim + 1] = 0.f;
        }
        return;
    }
    alignas(16) __shared__ uint32_t sk[8][128];
    __shared__ float scores[GQA_MAX * BN][128];
    __shared__ float red[GQA_MAX * BN][8];
    __shared__ float red_l[GQA_MAX * BN][8];
    __shared__ float acc[8][256];
    const float scale = 1.f / sqrtf(float(dim));
    const int per = dim >> 5, vecs = dim >> 3;
    auto stage_bf16_row = [&](const __nv_bfloat16 * src, float (&dst)[8]) {
        const uint4 * sp = reinterpret_cast<const uint4 *>(src);
        for (int c = lane; c < vecs; c += 32) {
            const uint4 u = sp[c];
            sk[warp][c * 4 + 0] = u.x;
            sk[warp][c * 4 + 1] = u.y;
            sk[warp][c * 4 + 2] = u.z;
            sk[warp][c * 4 + 3] = u.w;
        }
        tqllm_hip::wmma::wave_lds_barrier();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < per) {
                const int idx = lane + 32 * j;
                const uint32_t w = sk[warp][idx >> 1];
                dst[j] = bf16_u16_to_f32((idx & 1) ? uint16_t(w >> 16) : uint16_t(w & 0xFFFFu));
            }
        }
        tqllm_hip::wmma::wave_lds_barrier();
    };
    for (int key = begin + warp; key < end_max; key += 8) {
        float kv[8];
        stage_bf16_row(k + (int64_t(key) * kvheads + kh) * dim, kv);
        for (int gh = 0; gh < gqa; ++gh) {
            const int head = kh * gqa + gh;
            for (int tt = 0; tt < nt; ++tt) {
                if (key < count_base + t0 + tt + 1) {
                    const float * qp = q + (int64_t(t0 + tt) * heads + head) * dim;
                    float dot = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) if (j < per) dot += qp[lane + 32 * j] * kv[j];
                    for (int st = 16; st; st >>= 1) dot += shfl_xor(kWave32Mask, dot, st);
                    if (!lane) scores[gh * BN + tt][key - begin] = dot * scale;
                }
            }
        }
    }
    __syncthreads();
    float m_arr[GQA_MAX * BN];
    for (int p = 0; p < gqa * nt; ++p) {
        const int gh = p / nt, tt = p % nt, sp = gh * BN + tt;
        const int end_t = min(count_base + t0 + tt + 1, begin + chunk);
        float m = -INFINITY;
        for (int i = tid; i < end_t - begin; i += 256) m = fmaxf(m, scores[sp][i]);
        for (int st = 16; st; st >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, st));
        if (!lane) red[sp][warp] = m;
    }
    __syncthreads();
    for (int p = 0; p < gqa * nt; ++p) {
        const int gh = p / nt, tt = p % nt, sp = gh * BN + tt;
        const int end_t = min(count_base + t0 + tt + 1, begin + chunk);
        float m = red[sp][0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, red[sp][w]);
        m_arr[sp] = m;
        float l = 0.f;
        for (int i = tid; i < end_t - begin; i += 256) {
            const float e = expf(scores[sp][i] - m);
            scores[sp][i] = e;
            l += e;
        }
        for (int st = 16; st; st >>= 1) l += shfl_xor(kWave32Mask, l, st);
        if (!lane) red_l[sp][warp] = l;
    }
    __syncthreads();
    float a[GQA_MAX * BN][8] = {};
    for (int key = begin + warp; key < end_max; key += 8) {
        float vv[8];
        stage_bf16_row(v + (int64_t(key) * kvheads + kh) * dim, vv);
        for (int p = 0; p < gqa * nt; ++p) {
            const int gh = p / nt, tt = p % nt, sp = gh * BN + tt;
            if (key < count_base + t0 + tt + 1) {
                const float w = scores[sp][key - begin];
#pragma unroll
                for (int j = 0; j < 8; ++j) if (j < per) a[sp][j] += w * vv[j];
            }
        }
    }
    for (int p = 0; p < gqa * nt; ++p) {
        const int gh = p / nt, tt = p % nt, sp = gh * BN + tt, head = kh * gqa + gh, tok = t0 + tt;
        const int end_t = min(count_base + tok + 1, begin + chunk);
        float * out = part + ((int64_t(tok) * heads + head) * splits + split) * (dim + 2);
        if (begin >= end_t) {
            if (!tid) { out[dim] = -INFINITY; out[dim + 1] = 0.f; }
            continue;
        }
        __syncthreads();
        for (int j = 0; j < per; ++j) acc[warp][lane + 32 * j] = a[sp][j];
        __syncthreads();
        for (int d = tid; d < dim; d += 256) {
            float t = 0.f;
            for (int w = 0; w < 8; ++w) t += acc[w][d];
            out[d] = t;
        }
        if (!tid) {
            float t = 0.f;
            for (int w = 0; w < 8; ++w) t += red_l[sp][w];
            out[dim] = m_arr[sp];
            out[dim + 1] = t;
        }
    }
}

// MODE 0: static pos; 1: d_pos; 2: tree d_pos+d_par; 3: multi-seq AttnSeqs.
template <int MODE>
__global__ void __launch_bounds__(256) fn_attention_split_gqa8_k(
    const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k, const __nv_bfloat16 * __restrict__ v,
    const AttnSeqs seqs, float * __restrict__ part, int heads, int kvheads, int /*n*/, int pos,
    const int * d_pos, const int * d_par, int chunk, int splits, int tok_off = 0
) {
    const int gqa = heads / kvheads, groups = gqa >> 3;
    const int kh = int(blockIdx.x) / groups, head = kh * gqa + (int(blockIdx.x) % groups) * 8;
    const int lt = int(blockIdx.y), tok = tok_off + lt, split = int(blockIdx.z);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int my_head = head + warp;
    __shared__ int path[kTreeMaxN], plen_s;
    if constexpr (MODE == 2) {
        if (tid == 0) {
            int tmp[kTreeMaxN], plen = 0;
            for (int a = tok; a >= 0 && plen < kTreeMaxN; a = d_par[a]) tmp[plen++] = a;
            for (int i = 0; i < plen; ++i) path[i] = tmp[plen - 1 - i];
            plen_s = plen;
        }
        __syncthreads();
    }
    const __nv_bfloat16 * k_ptr = k;
    const __nv_bfloat16 * v_ptr = v;
    int base_pos = pos;
    int count = 0;
    if constexpr (MODE == 0) {
        count = pos + tok + 1;
    } else if constexpr (MODE == 1) {
        base_pos = *d_pos;
        count = base_pos + tok + 1;
    } else if constexpr (MODE == 2) {
        base_pos = *d_pos;
        count = base_pos + plen_s;
    } else {
        int si = 0;
        while (si + 1 < seqs.count && tok >= seqs.off[si + 1]) ++si;
        base_pos = seqs.d_pos ? seqs.d_pos[si] : seqs.pos[si];
        count = base_pos + (tok - seqs.off[si]) + 1;
        k_ptr = seqs.k[si];
        v_ptr = seqs.v[si];
    }
    const int begin = split * chunk;
    const int end = min(count, begin + chunk);
    float * out_p = part + ((int64_t(lt) * heads + my_head) * splits + split) * (256 + 2);
    if (begin >= end) {
        if (lane == 0) { out_p[256] = -INFINITY; out_p[257] = 0.f; }
        return;
    }
    const float4 * q4 = reinterpret_cast<const float4 *>(q + (int64_t(lt) * heads + my_head) * 256);
    const float4 qa = q4[lane * 2], qb = q4[lane * 2 + 1];
    const float qr[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    alignas(16) __shared__ uint4 sk[8][32], sv[8][32];
    float m_val = -INFINITY, l_val = 0.f, acc[8] = {};
    constexpr float scale = 1.f / 16.f;
    for (int k0 = begin; k0 < end; k0 += 8) {
        const int n_tile = min(8, end - k0);
        if (warp < n_tile) {
            const int kl = k0 + warp;
            const int slot = (MODE == 2 && kl >= base_pos) ? (base_pos + path[kl - base_pos]) : kl;
            const int64_t kv_off = (int64_t(slot) * kvheads + kh) * 256;
            sk[warp][lane] = reinterpret_cast<const uint4 *>(k_ptr + kv_off)[lane];
            sv[warp][lane] = reinterpret_cast<const uint4 *>(v_ptr + kv_off)[lane];
        }
        __syncthreads();
        float sc[8];
        float m_tile = -INFINITY;
        for (int r = 0; r < n_tile; ++r) {
            const uint4 ku = sk[r][lane];
            const uint32_t kw[4] = {ku.x, ku.y, ku.z, ku.w};
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = fmaf(qr[2 * i + 0], bf16_u16_to_f32(uint16_t(kw[i] & 0xFFFFu)), dot);
                dot = fmaf(qr[2 * i + 1], bf16_u16_to_f32(uint16_t(kw[i] >> 16)), dot);
            }
            for (int st = 16; st; st >>= 1) dot += shfl_xor(kWave32Mask, dot, st);
            sc[r] = dot * scale;
            m_tile = fmaxf(m_tile, sc[r]);
        }
        const float m_new = fmaxf(m_val, m_tile);
        const float alpha = (m_val == -INFINITY) ? 0.f : expf(m_val - m_new);
        l_val *= alpha;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        m_val = m_new;
        for (int r = 0; r < n_tile; ++r) {
            const float p = expf(sc[r] - m_new);
            l_val += p;
            const uint4 vu = sv[r][lane];
            const uint32_t vw[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[2 * i + 0] = fmaf(p, bf16_u16_to_f32(uint16_t(vw[i] & 0xFFFFu)), acc[2 * i + 0]);
                acc[2 * i + 1] = fmaf(p, bf16_u16_to_f32(uint16_t(vw[i] >> 16)), acc[2 * i + 1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) out_p[lane * 8 + j] = acc[j];
    if (lane == 0) { out_p[256] = m_val; out_p[257] = l_val; }
}

template <int GQ>
__global__ void fn_attention_split_tree_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                          int heads, int kvheads, int dim, int total_n, const int * d_pos, const int * d_par,
                                          int chunk, int splits, int tok_off = 0) {
    const int gqa = heads / kvheads, groups = gqa / GQ;
    const int kh = int(blockIdx.x) / groups, h0 = kh * gqa + (int(blockIdx.x) % groups) * GQ;
    const int lt = int(blockIdx.y), token = tok_off + lt, split = int(blockIdx.z);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int pos = *d_pos, begin = split * chunk;
    if (begin >= pos + total_n) {
        if (tid < GQ) {
            float * o = part + ((int64_t(lt) * heads + h0 + tid) * splits + split) * (dim + 2);
            o[dim] = -INFINITY;
            o[dim + 1] = 0.f;
        }
        return;
    }
    extern __shared__ float sm[];
    float * scores = sm;
    float * acc = sm + GQ * chunk;
    __shared__ float red[GQ][8], m_s[GQ];
    __shared__ int path[kTreeMaxN], plen_s;
    if (tid == 0) {
        int tmp[kTreeMaxN], plen = 0;
        for (int a = token; a >= 0 && plen < kTreeMaxN; a = d_par[a]) tmp[plen++] = a;
        for (int i = 0; i < plen; ++i) path[i] = tmp[plen - 1 - i];
        plen_s = plen;
    }
    __syncthreads();
    const int plen = plen_s, count = pos + plen, end = min(count, begin + chunk);
    if (begin >= end) {
        if (tid < GQ) {
            float * o = part + ((int64_t(lt) * heads + h0 + tid) * splits + split) * (dim + 2);
            o[dim] = -INFINITY;
            o[dim + 1] = 0.f;
        }
        return;
    }
    const int per = dim / 32, len = end - begin;
    float qreg[GQ][8];
#pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        const float * qp = q + (int64_t(lt) * heads + h0 + gq) * dim;
        for (int j = 0; j < per; ++j) qreg[gq][j] = qp[lane + 32 * j];
    }
    const float scale = 1.f / sqrtf(float(dim));
    for (int key = begin + warp; key < end; key += 8) {
        const int slot = key < pos ? key : pos + path[key - pos];
        const __nv_bfloat16 * kr = k + (int64_t(slot) * kvheads + kh) * dim;
        float kv[8];
        for (int j = 0; j < per; ++j) kv[j] = __bfloat162float(kr[lane + 32 * j]);
#pragma unroll
        for (int gq = 0; gq < GQ; ++gq) {
            float dot = 0.f;
            for (int j = 0; j < per; ++j) dot += qreg[gq][j] * kv[j];
            for (int st = 16; st; st >>= 1) dot += shfl_xor(kWave32Mask, dot, st);
            if (!lane) scores[gq * chunk + (key - begin)] = dot * scale;
        }
    }
    __syncthreads();
#pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        float m = -INFINITY;
        for (int i = tid; i < len; i += int(blockDim.x)) m = fmaxf(m, scores[gq * chunk + i]);
        for (int st = 16; st; st >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, st));
        if (!lane) red[gq][warp] = m;
    }
    __syncthreads();
    float mv[GQ];
#pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        float m = red[gq][0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, red[gq][w]);
        if (!tid) m_s[gq] = m;
        mv[gq] = m;
    }
    __syncthreads();
#pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        float l = 0.f;
        for (int i = tid; i < len; i += int(blockDim.x)) {
            const float e = expf(scores[gq * chunk + i] - mv[gq]);
            scores[gq * chunk + i] = e;
            l += e;
        }
        for (int st = 16; st; st >>= 1) l += shfl_xor(kWave32Mask, l, st);
        if (!lane) red[gq][warp] = l;
    }
    __syncthreads();
    float a[GQ][8] = {};
    for (int key = begin + warp; key < end; key += 8) {
        const int slot = key < pos ? key : pos + path[key - pos];
        const __nv_bfloat16 * vr = v + (int64_t(slot) * kvheads + kh) * dim;
        float vv[8];
        for (int j = 0; j < per; ++j) vv[j] = __bfloat162float(vr[lane + 32 * j]);
#pragma unroll
        for (int gq = 0; gq < GQ; ++gq) {
            const float w = scores[gq * chunk + (key - begin)];
            for (int j = 0; j < per; ++j) a[gq][j] += w * vv[j];
        }
    }
#pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        if (gq) __syncthreads();
        for (int j = 0; j < per; ++j) acc[warp * dim + lane + 32 * j] = a[gq][j];
        __syncthreads();
        float * out = part + ((int64_t(lt) * heads + h0 + gq) * splits + split) * (dim + 2);
        for (int d = tid; d < dim; d += int(blockDim.x)) {
            float t = 0.f;
            for (int w = 0; w < 8; ++w) t += acc[w * dim + d];
            out[d] = t;
        }
        if (!tid) {
            float t = 0.f;
            for (int w = 0; w < 8; ++w) t += red[gq][w];
            out[dim] = m_s[gq];
            out[dim + 1] = t;
        }
    }
}

__device__ __forceinline__ void attn_merge_body(const float * part, float * out, int heads, int dim,
                                                int splits, int active, bool guard_zero) {
    const int head = int(blockIdx.x), token = int(blockIdx.y);
    const float * p = part + (int64_t(token) * heads + head) * splits * (dim + 2);
    float M = -INFINITY;
    for (int s = 0; s < active; ++s) M = fmaxf(M, p[s * (dim + 2) + dim]);
    float L = 0.f;
    for (int s = 0; s < active; ++s) {
        const float mm = p[s * (dim + 2) + dim];
        if (mm > -INFINITY) L += expf(mm - M) * p[s * (dim + 2) + dim + 1];
    }
    for (int d = int(threadIdx.x); d < dim; d += int(blockDim.x)) {
        float t = 0.f;
        for (int s = 0; s < active; ++s) {
            const float mm = p[s * (dim + 2) + dim];
            if (mm > -INFINITY) t += expf(mm - M) * p[s * (dim + 2) + d];
        }
        out[(int64_t(token) * heads + head) * dim + d] = (!guard_zero || L > 0.f) ? (t / L) : 0.f;
    }
}

__global__ void fn_attention_merge_k(const float * part, float * out, int heads, int dim, int splits) {
    attn_merge_body(part, out, heads, dim, splits, splits, false);
}

__global__ void fn_attention_merge_tree_k(const float * part, float * out, int heads, int dim, int splits,
                                          const int * d_pos, int n, int chunk) {
    const int active = min(splits, (*d_pos + n + chunk - 1) / chunk);
    attn_merge_body(part, out, heads, dim, splits, active, true);
}

int attn_workspace_block(int heads, int dim, int n, int max_splits) {
    const size_t per_query = size_t(heads) * size_t(max_splits) * size_t(dim + 2) * sizeof(float);
    return int(std::max<size_t>(1u, std::min<size_t>(size_t(n), (size_t(64) << 20) / per_query)));
}

struct AsyncFloatGuard {
    float * p = nullptr;
    cudaStream_t s = nullptr;
    ~AsyncFloatGuard() noexcept { if (p) (void) cudaFreeAsync(p, s); }
};


int attn_seqs_rows(const AttnSeqs & seqs, bool need_kv) {
    int rows = 0;
    if (seqs.count <= 0 || seqs.count > AttnSeqs::kMax) {
        throw std::invalid_argument("Flash-Next attention (multi): invalid sequence count");
    }
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.off[q] != rows || seqs.n[q] <= 0 || seqs.pos[q] < 0 ||
            int64_t(seqs.pos[q]) + seqs.n[q] > (1 << 20) || (need_kv && (!seqs.k[q] || !seqs.v[q]))) {
            throw std::invalid_argument("Flash-Next attention (multi): sequences must be contiguous, non-empty, with K/V");
        }
        rows += seqs.n[q];
    }
    return rows;
}

int attn_seqs_longest(const AttnSeqs & seqs) {
    int longest = 1;
    for (int q = 0; q < seqs.count; ++q) longest = std::max(longest, seqs.pos[q] + seqs.n[q]);
    return longest;
}

int attn_seqs_chunk(const AttnSeqs & seqs, bool exact) { return (exact || attn_seqs_longest(seqs) > 520) ? 128 : 64; }
int attn_seqs_splits(const AttnSeqs & seqs, bool exact) {
    const int c = attn_seqs_chunk(seqs, exact);
    return (attn_seqs_longest(seqs) + c - 1) / c;
}

}  // namespace

// ---- Public API definitions ----

bool fn_attention_prep(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight,
                       float * q, __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, int heads, int kvheads, int dim,
                       int n, int pos, int rot, float theta, float eps, cudaStream_t s, bool cache_linear) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n >= 64 || pos < 0 || rot < 2 || rot > dim || (rot % 2) != 0 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(eps) || eps <= 0.f ||
        !qg || !k || !v || !q_weight || !k_weight || !q || !k_cache || !v_cache) {
        throw std::invalid_argument("Flash-Next attention prep: invalid shape, position, pointer or epsilon");
    }
    const float2 * tab = fn_rope_positions(int64_t(pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_k<<<unsigned((rows + 7) / 8), 256, 0, s>>>(
        qg, k, v, q_weight, k_weight, q, k_cache, v_cache, tab + size_t(pos) * size_t(rot / 2),
        heads, kvheads, dim, n, rot, eps, nullptr, cache_linear);
    tqllm_hip::check_launch("fn_attention_prep");
    return true;
}

bool fn_attention_prep_dpos(const float * qg, const float * k, const float * v, const float * q_weight,
                            const float * k_weight, float * q, __nv_bfloat16 * k_cache_base,
                            __nv_bfloat16 * v_cache_base, int heads, int kvheads, int dim, int n,
                            const int * d_pos, int max_pos, int rot, float theta, float eps, cudaStream_t s,
                            bool cache_linear) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n >= 64 || !d_pos || max_pos < 0 ||
        rot < 2 || rot > dim || (rot % 2) != 0 || !std::isfinite(theta) || theta <= 0.f ||
        !std::isfinite(eps) || eps <= 0.f || !qg || !k || !v || !q_weight || !k_weight || !q ||
        !k_cache_base || !v_cache_base) {
        throw std::invalid_argument("Flash-Next attention prep dpos: invalid shape, pointer or epsilon");
    }
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_k<<<unsigned((rows + 7) / 8), 256, 0, s>>>(
        qg, k, v, q_weight, k_weight, q, k_cache_base, v_cache_base, tab,
        heads, kvheads, dim, n, rot, eps, d_pos, cache_linear);
    tqllm_hip::check_launch("fn_attention_prep_dpos");
    return true;
}

bool fn_attention_prep_multi_dpos(const float * qg, const float * k, const float * v, const float * q_weight,
                                  const float * k_weight, float * q, const AttnPrepSeqs & seqs,
                                  __nv_bfloat16 * k_lin, __nv_bfloat16 * v_lin, int heads, int kvheads, int dim,
                                  int rotary, float theta, float eps, cudaStream_t s, bool cache_linear) {
    if (seqs.count <= 0 || seqs.count > AttnPrepSeqs::kMax || heads <= 0 || kvheads <= 0 || dim <= 0 ||
        rotary < 2 || rotary > dim || (rotary % 2) != 0 || !std::isfinite(theta) || theta <= 0.f ||
        !std::isfinite(eps) || eps <= 0.f || !qg || !k || !v || !q_weight || !k_weight || !q) {
        throw std::invalid_argument("Flash-Next attention prep multi dpos: invalid shape or pointer");
    }
    if (cache_linear && (!k_lin || !v_lin)) {
        throw std::invalid_argument("Flash-Next attention prep multi dpos: null linear KV");
    }
    int total_n = 0;
    int64_t last_pos = 0;
    for (int i = 0; i < seqs.count; ++i) {
        if (!cache_linear && (!seqs.k[i] || !seqs.v[i])) {
            throw std::invalid_argument("Flash-Next attention prep multi dpos: null KV");
        }
        total_n += seqs.n[i];
        last_pos = std::max(last_pos, int64_t(seqs.pos[i]) + seqs.n[i] - 1);
    }
    if (total_n <= 0) return true;
    const float2 * tab = fn_rope_positions(last_pos, rotary, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * total_n;
    fn_attention_prep_multi_dpos_k<<<unsigned((rows + 7) / 8), 256, 0, s>>>(
        qg, k, v, q_weight, k_weight, q, seqs, k_lin, v_lin, tab, heads, kvheads, dim, total_n, rotary, eps, cache_linear);
    tqllm_hip::check_launch("fn_attention_prep_multi_dpos");
    return true;
}

bool fn_attention_prep_tree(const float * qg, const float * k, const float * v, const float * q_weight,
                            const float * k_weight, float * q, __nv_bfloat16 * k_cache_base,
                            __nv_bfloat16 * v_cache_base, int heads, int kvheads, int dim, int n,
                            const int * d_pos, const int * d_dep, int max_pos, int rot, float theta, float eps,
                            cudaStream_t s, bool cache_linear) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n > kTreeMaxN || !d_pos || !d_dep || max_pos < 0 ||
        rot < 2 || rot > dim || (rot % 2) != 0 || !std::isfinite(theta) || theta <= 0.f ||
        !std::isfinite(eps) || eps <= 0.f || !qg || !k || !v || !q_weight || !k_weight || !q ||
        !k_cache_base || !v_cache_base) {
        throw std::invalid_argument("Flash-Next attention prep tree: invalid shape or pointer");
    }
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_tree_k<<<unsigned((rows + 7) / 8), 256, 0, s>>>(
        qg, k, v, q_weight, k_weight, q, k_cache_base, v_cache_base, tab,
        heads, kvheads, dim, n, rot, eps, d_pos, d_dep, cache_linear);
    tqllm_hip::check_launch("fn_attention_prep_tree");
    return true;
}

namespace {

void attn_split_gqa_run(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                        int heads, int kvheads, int dim, int n, int pos, const int * d_pos, int chunk, int splits,
                        cudaStream_t s, int tok_off) {
    if (d_pos) {
        if (n == 1) fn_attention_split_gqa_k<true, 4, 1><<<dim3(unsigned(kvheads), 1u, unsigned(splits)), 256, 0, s>>>(q, k, v, part, heads, kvheads, dim, 1, 0, d_pos, chunk, splits, tok_off);
        else fn_attention_split_gqa_k<true, 4, 2><<<dim3(unsigned(kvheads), unsigned((n + 1) / 2), unsigned(splits)), 256, 0, s>>>(q, k, v, part, heads, kvheads, dim, n, 0, d_pos, chunk, splits, tok_off);
    } else {
        if (n == 1) fn_attention_split_gqa_k<false, 4, 1><<<dim3(unsigned(kvheads), 1u, unsigned(splits)), 256, 0, s>>>(q, k, v, part, heads, kvheads, dim, 1, pos, nullptr, chunk, splits, tok_off);
        else fn_attention_split_gqa_k<false, 4, 2><<<dim3(unsigned(kvheads), unsigned((n + 1) / 2), unsigned(splits)), 256, 0, s>>>(q, k, v, part, heads, kvheads, dim, n, pos, nullptr, chunk, splits, tok_off);
    }
    tqllm_hip::check_launch("fn_attention_split_gqa");
}

void attn_split_gqa8_run(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                         int heads, int kvheads, int n, int pos, const int * d_pos, int chunk, int splits,
                         cudaStream_t s, int tok_off) {
    const int gx = kvheads * ((heads / kvheads) >> 3);
    const AttnSeqs empty{};
    if (d_pos) {
        fn_attention_split_gqa8_k<1><<<dim3(unsigned(gx), unsigned(n), unsigned(splits)), 256, 0, s>>>(
            q, k, v, empty, part, heads, kvheads, n, 0, d_pos, nullptr, chunk, splits, tok_off);
    } else {
        fn_attention_split_gqa8_k<0><<<dim3(unsigned(gx), unsigned(n), unsigned(splits)), 256, 0, s>>>(
            q, k, v, empty, part, heads, kvheads, n, pos, nullptr, nullptr, chunk, splits, tok_off);
    }
    tqllm_hip::check_launch("fn_attention_split_gqa8");
}

}  // namespace

void fn_attention_split_gqa(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                            int heads, int kvheads, int dim, int n, int pos, const int * d_pos, int chunk, int splits,
                            cudaStream_t s) {
    attn_split_gqa_run(q, k, v, part, heads, kvheads, dim, n, pos, d_pos, chunk, splits, s, 0);
}

void fn_attention_split_gqa8(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                             int heads, int kvheads, int n, int pos, const int * d_pos, int chunk, int splits,
                             cudaStream_t s) {
    attn_split_gqa8_run(q, k, v, part, heads, kvheads, n, pos, d_pos, chunk, splits, s, 0);
}

bool fn_attention_split_gqa8_multi(const float * q, const AttnSeqs & seqs, float * part, int heads, int kvheads,
                                   int dim, int n, int chunk, int splits, cudaStream_t s) {
    if (dim != 256 || ((heads / kvheads) % 8) != 0 || (reinterpret_cast<uintptr_t>(q) & 15u) != 0u) return false;
    for (int i = 0; i < seqs.count; ++i) {
        if (((reinterpret_cast<uintptr_t>(seqs.k[i]) | reinterpret_cast<uintptr_t>(seqs.v[i])) & 15u) != 0u) return false;
    }
    const int gx = kvheads * ((heads / kvheads) >> 3);
    fn_attention_split_gqa8_k<3><<<dim3(unsigned(gx), unsigned(n), unsigned(splits)), 256, 0, s>>>(
        q, nullptr, nullptr, seqs, part, heads, kvheads, n, 0, nullptr, nullptr, chunk, splits);
    tqllm_hip::check_launch("fn_attention_split_gqa8_multi");
    return true;
}

size_t fn_dense_attention_workspace(int heads, int dim, int n, int pos) {
    if (heads <= 0 || dim <= 0 || n <= 0 || pos < 0 || (dim % 32) != 0 || dim > 256) return 0;
    const int chunk = 128, max_splits = (pos + n + chunk - 1) / chunk;
    const size_t per_query = size_t(heads) * size_t(max_splits) * size_t(dim + 2);
    return size_t(attn_workspace_block(heads, dim, n, max_splits)) * per_query;
}

void fn_dense_attention(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                        int heads, int kvheads, int dim, int n, int pos, cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || (heads % kvheads) != 0 || dim <= 0 || dim > 256 ||
        n <= 0 || pos < 0 || int64_t(pos) + n > (1 << 20) || !q || !k || !v || !out || out == q) {
        throw std::invalid_argument("Flash-Next dense attention: invalid shape or context exceeds QSA budget");
    }
    if ((dim % 32) == 0 && dim <= 256) {
        const int chunk = 128, max_splits = (pos + n + chunk - 1) / chunk;
        const size_t per_query = size_t(heads) * size_t(max_splits) * size_t(dim + 2) * sizeof(float);
        const int block = attn_workspace_block(heads, dim, n, max_splits);
        AsyncFloatGuard owned{nullptr, s};
        float * part = workspace;
        if (!part) {
            if (cudaMallocAsync(reinterpret_cast<void **>(&owned.p), size_t(block) * per_query, s) != cudaSuccess) {
                (void) cudaGetLastError();
                throw std::runtime_error("Flash-Next attention: workspace allocation failed");
            }
            part = owned.p;
        }
        const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;
        const bool q_aligned16 = (reinterpret_cast<uintptr_t>(q) & 15u) == 0u;
        for (int b = 0; b < n; b += block) {
            const int nb = std::min(block, n - b), splits = (pos + b + nb + chunk - 1) / chunk;
            const float * qb = q + int64_t(b) * heads * dim;
            float * ob = out + int64_t(b) * heads * dim;
            if (dim == 256 && ((heads / kvheads) % 8) == 0 && kv_aligned16 && q_aligned16) {
                fn_attention_split_gqa8(qb, k, v, part, heads, kvheads, nb, pos + b, nullptr, chunk, splits, s);
            } else if ((heads / kvheads) <= 4 && kv_aligned16) {
                fn_attention_split_gqa(qb, k, v, part, heads, kvheads, dim, nb, pos + b, nullptr, chunk, splits, s);
            } else {
                fn_attention_split_k<<<dim3(unsigned(heads), unsigned(nb), unsigned(splits)), 256,
                                       size_t(chunk + 8 * dim) * sizeof(float), s>>>(qb, k, v, part, heads, kvheads, dim, pos + b, chunk, splits);
                tqllm_hip::check_launch("fn_attention_split_k");
            }
            fn_attention_merge_k<<<dim3(unsigned(heads), unsigned(nb)), 128, 0, s>>>(part, ob, heads, dim, splits);
            tqllm_hip::check_launch("fn_attention_merge_k");
        }
        return;
    }
    fn_attention_k<<<dim3(unsigned(heads), unsigned(n)), 128, size_t(pos + n) * sizeof(float), s>>>(q, k, v, out, heads, kvheads, dim, pos);
    tqllm_hip::check_launch("fn_attention_k");
}

void fn_dense_attention_dpos(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                             int heads, int kvheads, int dim, int n, const int * d_pos, int max_pos,
                             cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || (heads % kvheads) != 0 || dim <= 0 || dim > 256 ||
        (dim % 32) != 0 || n <= 0 || !d_pos || max_pos < 0 || !q || !k || !v || !out || out == q || !workspace) {
        throw std::invalid_argument("Flash-Next dense attention dpos: invalid shape or workspace");
    }
    const int chunk = 128, splits = (max_pos + n + chunk - 1) / chunk;
    const int block = attn_workspace_block(heads, dim, n, splits);
    const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(q) & 15u) == 0u;
    for (int b = 0; b < n; b += block) {
        const int nb = std::min(block, n - b);
        const float * qb = q + int64_t(b) * heads * dim;
        float * ob = out + int64_t(b) * heads * dim;
        if (dim == 256 && ((heads / kvheads) % 8) == 0 && kv_aligned16 && q_aligned16) {
            attn_split_gqa8_run(qb, k, v, workspace, heads, kvheads, nb, 0, d_pos, chunk, splits, s, b);
        } else if ((heads / kvheads) <= 4 && kv_aligned16) {
            attn_split_gqa_run(qb, k, v, workspace, heads, kvheads, dim, nb, 0, d_pos, chunk, splits, s, b);
        } else {
            fn_attention_split_dpos_k<<<dim3(unsigned(heads), unsigned(nb), unsigned(splits)), 256,
                                        size_t(chunk + 8 * dim) * sizeof(float), s>>>(qb, k, v, workspace, heads, kvheads, dim, d_pos, chunk, splits, b);
            tqllm_hip::check_launch("fn_attention_split_dpos_k");
        }
        fn_attention_merge_k<<<dim3(unsigned(heads), unsigned(nb)), 128, 0, s>>>(workspace, ob, heads, dim, splits);
        tqllm_hip::check_launch("fn_attention_merge_k");
    }
}

void fn_dense_attention_tree(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                             int heads, int kvheads, int dim, int n, const int * d_pos, const int * d_par,
                             int max_pos, cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || (heads % kvheads) != 0 || dim <= 0 || dim > 256 ||
        (dim % 32) != 0 || n <= 0 || n > kTreeMaxN || !d_pos || !d_par || max_pos < 0 ||
        !q || !k || !v || !out || out == q || !workspace) {
        throw std::invalid_argument("Flash-Next dense attention tree: invalid shape or workspace");
    }
    const int chunk = 128, splits = (max_pos + n + chunk - 1) / chunk, gqa = heads / kvheads;
    const int block = attn_workspace_block(heads, dim, n, splits);
    const bool gqa8_ok = dim == 256 && (gqa % 8) == 0 &&
                         ((reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v) |
                           reinterpret_cast<uintptr_t>(q)) & 15u) == 0u;
    for (int b = 0; b < n; b += block) {
        const int nb = std::min(block, n - b);
        const float * qb = q + int64_t(b) * heads * dim;
        float * ob = out + int64_t(b) * heads * dim;
        if (gqa8_ok) {
            const AttnSeqs empty{};
            fn_attention_split_gqa8_k<2><<<dim3(unsigned(kvheads * (gqa / 8)), unsigned(nb), unsigned(splits)), 256, 0, s>>>(
                qb, k, v, empty, workspace, heads, kvheads, nb, 0, d_pos, d_par, chunk, splits, b);
        } else if ((gqa % 4) == 0) {
            fn_attention_split_tree_k<4><<<dim3(unsigned(kvheads * (gqa / 4)), unsigned(nb), unsigned(splits)), 256,
                                           size_t(4 * chunk + 8 * dim) * sizeof(float), s>>>(
                qb, k, v, workspace, heads, kvheads, dim, n, d_pos, d_par, chunk, splits, b);
        } else if ((gqa % 2) == 0) {
            fn_attention_split_tree_k<2><<<dim3(unsigned(kvheads * (gqa / 2)), unsigned(nb), unsigned(splits)), 256,
                                           size_t(2 * chunk + 8 * dim) * sizeof(float), s>>>(
                qb, k, v, workspace, heads, kvheads, dim, n, d_pos, d_par, chunk, splits, b);
        } else {
            fn_attention_split_tree_k<1><<<dim3(unsigned(heads), unsigned(nb), unsigned(splits)), 256,
                                           size_t(chunk + 8 * dim) * sizeof(float), s>>>(
                qb, k, v, workspace, heads, kvheads, dim, n, d_pos, d_par, chunk, splits, b);
        }
        tqllm_hip::check_launch("fn_attention_split_tree");
        fn_attention_merge_tree_k<<<dim3(unsigned(heads), unsigned(nb)), 128, 0, s>>>(workspace, ob, heads, dim, splits, d_pos, n, chunk);
        tqllm_hip::check_launch("fn_attention_merge_tree");
    }
}

void fn_rope_table_multi(float2 * table, const AttnSeqs & seqs, int rot, float theta, cudaStream_t s) {
    const int n = attn_seqs_rows(seqs, false);
    if (rot < 2 || (rot % 2) != 0 || !std::isfinite(theta) || theta <= 0.f || !table) {
        throw std::invalid_argument("Flash-Next RoPE table (multi): invalid rotary or pointer");
    }
    if (fn_rope_override_on()) {
        throw std::runtime_error("image prompt: several sequences in one step (its M-RoPE table is its own)");
    }
    fn_rope_table_multi_k<<<unsigned((n * (rot / 2) + 255) / 256), 256, 0, s>>>(table, seqs, n, rot, theta);
    tqllm_hip::check_launch("fn_rope_table_multi");
}

size_t fn_dense_attention_multi_workspace(int heads, int dim, const AttnSeqs & seqs, bool exact) {
    return size_t(attn_seqs_rows(seqs, false)) * size_t(heads) * size_t(attn_seqs_splits(seqs, exact)) * size_t(dim + 2);
}

void fn_dense_attention_multi(const float * q, const AttnSeqs & seqs, float * out, int heads, int kvheads, int dim,
                              float * workspace, cudaStream_t s, bool exact) {
    const int n = attn_seqs_rows(seqs, true);
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || (heads % kvheads) != 0 || dim <= 0 || dim > 256 ||
        (dim % 32) != 0 || n > 65535 || !q || !out || !workspace || out == q) {
        throw std::invalid_argument("Flash-Next dense attention (multi): invalid shape or pointer");
    }
    const int chunk = attn_seqs_chunk(seqs, exact), splits = attn_seqs_splits(seqs, exact);
    if (!fn_attention_split_gqa8_multi(q, seqs, workspace, heads, kvheads, dim, n, chunk, splits, s)) {
        fn_attention_split_multi_k<<<dim3(unsigned(heads), unsigned(n), unsigned(splits)), 256,
                                     size_t(chunk + 8 * dim) * sizeof(float), s>>>(q, seqs, workspace, heads, kvheads, dim, chunk, splits);
        tqllm_hip::check_launch("fn_attention_split_multi");
    }
    fn_attention_merge_k<<<dim3(unsigned(heads), unsigned(n)), 128, 0, s>>>(workspace, out, heads, dim, splits);
    tqllm_hip::check_launch("fn_attention_merge_multi");
}

}  // namespace tqllm_cuda
