// Tree verification kernels for Flash-Next Qwen4 (GDN, causal conv, RoPE prep, split dense attention).
// Keeps qwen4exp.cu under its line and launch budgets while providing bit-exact root-to-node semantics.
#include "qwen4exp_kernels.cuh"
#include "common.cuh"
#include "decode_rules.hpp"
#include "device_caps.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

constexpr int kTreeMaxN = 16;

template<class T> __device__ __forceinline__ float ldf_tree(T v);
template<> __device__ __forceinline__ float ldf_tree<float>(float v) { return v; }
template<> __device__ __forceinline__ float ldf_tree<__half>(__half v) { return __half2float(v); }

template<class T>
__global__ void ple_conv_tree_k(const T * x, const float * history, const float * kernel, const int * d_par,
                                float * out, int channels, int n, int taps, int dilation, int hist) {
    __shared__ int spar[kTreeMaxN];
    if (threadIdx.x < n) spar[threadIdx.x] = d_par[threadIdx.x];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * n) return;
    const int token = i / channels, channel = i % channels;
    float vals[8];
    vals[taps - 1] = ldf_tree(x[int64_t(token) * channels + channel]);
    int cur = token, dist = 0, tap = taps - 2, next_back = dilation;
    while (tap >= 0 && cur >= 0) {
        cur = spar[cur];
        ++dist;
        if (cur < 0) break;
        if (dist == next_back) {
            vals[tap--] = ldf_tree(x[int64_t(cur) * channels + channel]);
            next_back += dilation;
        }
    }
    if (cur < 0) {
        const int D = dist - 1;
        for (; tap >= 0; --tap)
            vals[tap] = history[int64_t(D + tap * dilation) * channels + channel];
    }
    float sum = 0.f;
    for (int t = 0; t < taps; ++t)
        sum = __fadd_rn(sum, __fmul_rn(vals[t], kernel[channel * taps + t]));
    out[i] = sum / (1.f + expf(-sum));
}

template <int VPW, int P = 0>
__global__ void fn_gdn_tree_main_k(const float * qkv, const float * qk, const float * gates, const float * state,
                                   float * out, const int * d_par, int kh, int vh, int dim, int n, bool state_f16) {
    const int head = blockIdx.x, value0 = (blockIdx.y * 4 + threadIdx.y) * VPW, lane = threadIdx.x;
    const int key_head = head % kh, channels = (2 * kh + vh) * dim;
    const int pieces = P > 0 ? P : dim / 32;
    __shared__ int spar[kTreeMaxN];
    __shared__ float S0[4][VPW][P > 0 ? P : 8][32];
    const int tid = threadIdx.y * 32 + lane;
    if (tid < n) spar[tid] = d_par[tid];
    float column[VPW][8];
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        if constexpr (P == 4) {
            if (state_f16) {
                const uint2 u = __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const __half *>(state) + base) + lane);
                const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
                const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
                column[v][0] = a.x; column[v][1] = a.y; column[v][2] = b.x; column[v][3] = b.y;
            } else {
                const float4 s4 = __ldg(reinterpret_cast<const float4 *>(state + base) + lane);
                column[v][0] = s4.x; column[v][1] = s4.y; column[v][2] = s4.z; column[v][3] = s4.w;
            }
        } else {
            for (int r = 0; r < pieces; ++r) {
                const float val = gdn_ld(state, base + r * 32 + lane, state_f16);
                column[v][r] = val;
            }
        }
    }
    __syncthreads();

    auto step_tok = [&](int t, bool write_out) {
        const float * qp = qk + (int64_t(t) * 2 * kh + key_head) * dim;
        const float * kp = qk + (int64_t(t) * 2 * kh + kh + key_head) * dim;
        float q[8], k[8], memory[VPW];
        if constexpr (P == 4) {
            const float4 q4 = __ldg(reinterpret_cast<const float4 *>(qp) + lane);
            const float4 k4 = __ldg(reinterpret_cast<const float4 *>(kp) + lane);
            q[0] = q4.x; q[1] = q4.y; q[2] = q4.z; q[3] = q4.w;
            k[0] = k4.x; k[1] = k4.y; k[2] = k4.z; k[3] = k4.w;
        } else {
            for (int r = 0; r < pieces; ++r) { q[r] = __ldg(&qp[r * 32 + lane]); k[r] = __ldg(&kp[r * 32 + lane]); }
        }
        for (int v = 0; v < VPW; ++v) {
            memory[v] = 0.f;
            for (int r = 0; r < pieces; ++r) memory[v] += column[v][r] * k[r];
        }
        for (int delta = 16; delta; delta >>= 1)
            for (int v = 0; v < VPW; ++v) memory[v] += __shfl_xor_sync(0xffffffffu, memory[v], delta);
        const float decay = __ldg(&gates[2 * (t * vh + head)]), b = __ldg(&gates[2 * (t * vh + head) + 1]);
        float result[VPW];
        for (int v = 0; v < VPW; ++v) {
            const float delta_v = (__ldg(&qkv[int64_t(t) * channels + 2 * kh * dim + head * dim + value0 + v]) - decay * memory[v]) * b;
            result[v] = 0.f;
            for (int r = 0; r < pieces; ++r) {
                column[v][r] = decay * column[v][r] + k[r] * delta_v;
                result[v] += column[v][r] * q[r];
            }
        }
        for (int delta = 16; delta; delta >>= 1)
            for (int v = 0; v < VPW; ++v) result[v] += __shfl_xor_sync(0xffffffffu, result[v], delta);
        if (write_out && !lane)
            for (int v = 0; v < VPW; ++v) out[(int64_t(t) * vh + head) * dim + value0 + v] = result[v];
    };

    step_tok(0, true);
    for (int v = 0; v < VPW; ++v)
        for (int r = 0; r < pieces; ++r)
            S0[threadIdx.y][v][r][lane] = column[v][r];
    __syncthreads();
    int prev = 0;
    for (int nd = 1; nd < n; ++nd) {
        const int p = spar[nd];
        if (p != prev) {
            for (int v = 0; v < VPW; ++v)
                for (int r = 0; r < pieces; ++r)
                    column[v][r] = S0[threadIdx.y][v][r][lane];
            int path[kTreeMaxN], plen = 0;
            for (int a = p; a > 0; a = spar[a]) path[plen++] = a;
            for (int q_idx = plen - 1; q_idx >= 0; --q_idx)
                step_tok(path[q_idx], false);
        }
        step_tok(nd, true);
        prev = nd;
    }
}

__global__ void fn_attention_prep_tree_k(const float * qg, const float * k, const float * v, const float * qw, const float * kw,
                                         float * q, __nv_bfloat16 * kc, __nv_bfloat16 * vc, const float2 * tab,
                                         int heads, int kvheads, int dim, int n, int rotary, float eps,
                                         const int * d_pos, const int * d_dep, bool cache_linear = false) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31, qrows = heads * n;
    if (row >= qrows + kvheads * n) return;
    const bool is_q = row < qrows;
    const int r = is_q ? row : row - qrows, hs = is_q ? heads : kvheads, head = r % hs, token = r / hs;
    const float * src = is_q ? qg + (int64_t(token) * heads + head) * dim * 2 : k + (int64_t(token) * kvheads + head) * dim;
    const float * weight = is_q ? qw : kw;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    const int pos = *d_pos, depth = d_dep[token];
    const int cpos = cache_linear ? 0 : pos;
    const float2 * tab_p = tab + int64_t(pos + depth) * half;
    __nv_bfloat16 * kc_p = kc + int64_t(cpos) * kvheads * dim;
    __nv_bfloat16 * vc_p = vc + int64_t(cpos) * kvheads * dim;
    for (int d = lane; d < dim; d += 32) {
        float val = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab_p[d % half];
            const float cosine = cs.x, sine = cs.y;
            const float other = __fmul_rn(__fmul_rn(src[d < half ? d + half : d - half], inv), weight[d < half ? d + half : d - half]);
            val = d < half ? val * cosine - other * sine : val * cosine + other * sine;
        }
        if (is_q) q[int64_t(r) * dim + d] = val;
        else { kc_p[int64_t(r) * dim + d] = __float2bfloat16_rn(val); vc_p[int64_t(r) * dim + d] = __float2bfloat16_rn(v[int64_t(r) * dim + d]); }
    }
}

template <int GQ>
__global__ void fn_attention_split_tree_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                          int heads, int kvheads, int dim, int n, const int * d_pos, const int * d_par,
                                          int chunk, int splits) {
    const int gqa = heads / kvheads, groups = gqa / GQ;
    const int kh = int(blockIdx.x) / groups, h0 = kh * gqa + (int(blockIdx.x) % groups) * GQ;
    const int token = int(blockIdx.y), split = int(blockIdx.z);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = *d_pos, begin = split * chunk;
    if (begin >= pos + n) {
        if (tid < GQ) {
            float * o = part + ((int64_t(token) * heads + h0 + tid) * splits + split) * (dim + 2);
            o[dim] = -INFINITY; o[dim + 1] = 0.f;
        }
        return;
    }
    extern __shared__ float sm[];  // scores[GQ * chunk] then acc[8 * dim]
    float * scores = sm; float * acc = sm + GQ * chunk;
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
            float * o = part + ((int64_t(token) * heads + h0 + tid) * splits + split) * (dim + 2);
            o[dim] = -INFINITY; o[dim + 1] = 0.f;
        }
        return;
    }
    const int per = dim / 32, len = end - begin;
    float qreg[GQ][8];
    #pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        const float * qp = q + (int64_t(token) * heads + h0 + gq) * dim;
        for (int j = 0; j < per; ++j) qreg[gq][j] = __ldg(&qp[lane + 32 * j]);
    }
    const float scale = 1.f / sqrtf(float(dim));
    for (int key = begin + warp; key < end; key += 8) {
        const int slot = key < pos ? key : pos + path[key - pos];
        const __nv_bfloat16 * kr = k + (int64_t(slot) * kvheads + kh) * dim;
        float kv[8];
        for (int j = 0; j < per; ++j) kv[j] = __bfloat162float(__ldg(kr + lane + 32 * j));
        #pragma unroll
        for (int gq = 0; gq < GQ; ++gq) {
            float dot = 0.f;
            for (int j = 0; j < per; ++j) dot += qreg[gq][j] * kv[j];
            for (int st = 16; st; st >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, st);
            if (!lane) scores[gq * chunk + (key - begin)] = dot * scale;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        float m = -INFINITY;
        for (int i = tid; i < len; i += blockDim.x) m = fmaxf(m, scores[gq * chunk + i]);
        for (int st = 16; st; st >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, st));
        if (!lane) red[gq][warp] = m;
    }
    __syncthreads();
    float mv[GQ];
    #pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        float m = red[gq][0]; for (int w = 1; w < 8; ++w) m = fmaxf(m, red[gq][w]);
        if (!tid) m_s[gq] = m;
        mv[gq] = m;
    }
    __syncthreads();
    #pragma unroll
    for (int gq = 0; gq < GQ; ++gq) {
        float l = 0.f;
        for (int i = tid; i < len; i += blockDim.x) {
            const float e = expf(scores[gq * chunk + i] - mv[gq]);
            scores[gq * chunk + i] = e;
            l += e;
        }
        for (int st = 16; st; st >>= 1) l += __shfl_xor_sync(0xffffffffu, l, st);
        if (!lane) red[gq][warp] = l;
    }
    __syncthreads();
    float a[GQ][8] = {};
    for (int key = begin + warp; key < end; key += 8) {
        const int slot = key < pos ? key : pos + path[key - pos];
        const __nv_bfloat16 * vr = v + (int64_t(slot) * kvheads + kh) * dim;
        float vv[8];
        for (int j = 0; j < per; ++j) vv[j] = __bfloat162float(__ldg(vr + lane + 32 * j));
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
        float * out = part + ((int64_t(token) * heads + h0 + gq) * splits + split) * (dim + 2);
        for (int d = tid; d < dim; d += blockDim.x) {
            float t = 0.f; for (int w = 0; w < 8; ++w) t += acc[w * dim + d]; out[d] = t;
        }
        if (!tid) { float t = 0.f; for (int w = 0; w < 8; ++w) t += red[gq][w]; out[dim] = m_s[gq]; out[dim + 1] = t; }
    }
}

__global__ void fn_attention_merge_tree_k(const float * part, float * out, int heads, int dim, int splits,
                                          const int * d_pos, int n, int chunk) {
    const int head = blockIdx.x, token = blockIdx.y;
    const int active = min(splits, (*d_pos + n + chunk - 1) / chunk);
    const float * p = part + (int64_t(token) * heads + head) * splits * (dim + 2);
    float M = -INFINITY; for (int s = 0; s < active; ++s) M = fmaxf(M, p[s * (dim + 2) + dim]);
    float L = 0.f; for (int s = 0; s < active; ++s) { const float mm = p[s * (dim + 2) + dim]; if (mm > -INFINITY) L += expf(mm - M) * p[s * (dim + 2) + dim + 1]; }
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float t = 0.f;
        for (int s = 0; s < active; ++s) { const float mm = p[s * (dim + 2) + dim]; if (mm > -INFINITY) t += expf(mm - M) * p[s * (dim + 2) + d]; }
        out[(int64_t(token) * heads + head) * dim + d] = L > 0.f ? t / L : 0.f;
    }
}

template <bool DPOS, int GQA_MAX = 4, int BN = 2>
__global__ void fn_attention_split_gqa_k(const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k,
                                         const __nv_bfloat16 * __restrict__ v, float * __restrict__ part,
                                         int heads, int kvheads, int dim, int n, int pos, const int * d_pos, int chunk, int splits) {
    const int kh = int(blockIdx.x), t0 = int(blockIdx.y) * BN, split = int(blockIdx.z);
    const int gqa = heads / kvheads, nt = min(BN, n - t0);
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int count_base = DPOS ? (*d_pos) : pos;
    const int begin = split * chunk;
    const int end_max = min(count_base + t0 + nt, begin + chunk);
    if (begin >= end_max) {
        for (int p = tid; p < gqa * nt; p += 256) {
            const int gh = p / nt, tt = p % nt;
            const int head = kh * gqa + gh, tok = t0 + tt;
            float * out = part + ((int64_t(tok) * heads + head) * splits + split) * (dim + 2);
            out[dim] = -INFINITY;
            out[dim + 1] = 0.f;
        }
        return;
    }
    __shared__ __align__(16) __nv_bfloat16 sk[8][256];
    __shared__ float scores[GQA_MAX * BN][128];
    __shared__ float red[GQA_MAX * BN][8];
    __shared__ float red_l[GQA_MAX * BN][8];
    __shared__ float acc[8][256];
    const float scale = 1.f / sqrtf(float(dim));
    const int per = dim >> 5, vecs = dim >> 3;
    for (int key = begin + warp; key < end_max; key += 8) {
        const uint4 * kp = reinterpret_cast<const uint4 *>(k + (int64_t(key) * kvheads + kh) * dim);
        uint4 * sk4 = reinterpret_cast<uint4 *>(sk[warp]);
        for (int c = lane; c < vecs; c += 32) sk4[c] = __ldg(kp + c);
        __syncwarp();
        float kv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j < per) kv[j] = __bfloat162float(sk[warp][lane + 32 * j]);
        for (int gh = 0; gh < gqa; ++gh) {
            const int head = kh * gqa + gh;
            for (int tt = 0; tt < nt; ++tt) {
                if (key < count_base + t0 + tt + 1) {
                    const float * qp = q + (int64_t(t0 + tt) * heads + head) * dim;
                    float dot = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) if (j < per) dot += qp[lane + 32 * j] * kv[j];
                    for (int st = 16; st; st >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, st);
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
        for (int st = 16; st; st >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, st));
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
        for (int st = 16; st; st >>= 1) l += __shfl_xor_sync(0xffffffffu, l, st);
        if (!lane) red_l[sp][warp] = l;
    }
    __syncthreads();
    float a[GQA_MAX * BN][8];
#pragma unroll
    for (int p = 0; p < GQA_MAX * BN; ++p)
#pragma unroll
        for (int j = 0; j < 8; ++j) a[p][j] = 0.f;
    for (int key = begin + warp; key < end_max; key += 8) {
        const uint4 * vp = reinterpret_cast<const uint4 *>(v + (int64_t(key) * kvheads + kh) * dim);
        uint4 * sv4 = reinterpret_cast<uint4 *>(sk[warp]);
        for (int c = lane; c < vecs; c += 32) sv4[c] = __ldg(vp + c);
        __syncwarp();
        float vv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j < per) vv[j] = __bfloat162float(sk[warp][lane + 32 * j]);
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

}  // namespace

void ple_conv_tree(const float * x, const float * history, const float * kernel, const int * d_par, float * out,
                   int channels, int tokens, int taps, int dilation, cudaStream_t s) {
    const int64_t hist64 = (int64_t(taps) - 1) * dilation;
    if (channels <= 0 || tokens <= 0 || tokens > kTreeMaxN || taps < 2 || taps > 8 || dilation <= 0 ||
        hist64 > std::numeric_limits<int>::max() || hist64 * channels > std::numeric_limits<int>::max() ||
        int64_t(channels) * tokens > std::numeric_limits<int>::max() || int64_t(channels) * taps > std::numeric_limits<int>::max() ||
        !x || !history || !kernel || !d_par || !out)
        throw std::invalid_argument("PLE tree conv: invalid shape or pointer");
    ple_conv_tree_k<<<(int64_t(channels) * tokens + 255) / 256, 256, 0, s>>>(x, history, kernel, d_par, out, channels, tokens, taps, dilation, int(hist64));
}

void ple_conv_tree(const __half * x, const float * history, const float * kernel, const int * d_par, float * out,
                   int channels, int tokens, int taps, int dilation, cudaStream_t s) {
    const int64_t hist64 = (int64_t(taps) - 1) * dilation;
    if (channels <= 0 || tokens <= 0 || tokens > kTreeMaxN || taps < 2 || taps > 8 || dilation <= 0 ||
        hist64 > std::numeric_limits<int>::max() || hist64 * channels > std::numeric_limits<int>::max() ||
        int64_t(channels) * tokens > std::numeric_limits<int>::max() || int64_t(channels) * taps > std::numeric_limits<int>::max() ||
        !x || !history || !kernel || !d_par || !out)
        throw std::invalid_argument("PLE tree conv (fp16): invalid shape or pointer");
    ple_conv_tree_k<<<(int64_t(channels) * tokens + 255) / 256, 256, 0, s>>>(x, history, kernel, d_par, out, channels, tokens, taps, dilation, int(hist64));
}

void fn_gdn_tree(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                 const float * state, float * out, const int * d_par, float * qk_ws, float * gates_ws,
                 int kh, int vh, int dim, int n, float eps, cudaStream_t s, bool state_f16) {
    if (kh <= 0 || vh <= 0 || vh % kh || dim < 32 || dim > 256 || dim % 32 || n <= 0 || n > kTreeMaxN ||
        !qkv || !alpha || !beta || !neg_a || !bias || !state || !out || !d_par || !qk_ws || !gates_ws ||
        !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("Flash-Next GDN tree: invalid shape, pointer or epsilon");
    fn_gdn_prep_gates(qkv, alpha, beta, neg_a, bias, qk_ws, gates_ws, kh, vh, dim, n, eps, s);
    static const bool unified = [] { int dev = 0, on = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&on, cudaDevAttrIntegrated, dev) == cudaSuccess && on; }();
    const int vpw = tqllm::flashnext::gdn_vpw(tqllm::device_caps().cc, unified, n, false, true);
    if (dim == 128) {
        if (vpw == 2) fn_gdn_tree_main_k<2, 4><<<dim3(vh, dim / 8), dim3(32, 4), 0, s>>>(qkv, qk_ws, gates_ws, state, out, d_par, kh, vh, dim, n, state_f16);
        else fn_gdn_tree_main_k<4, 4><<<dim3(vh, dim / 16), dim3(32, 4), 0, s>>>(qkv, qk_ws, gates_ws, state, out, d_par, kh, vh, dim, n, state_f16);
    } else {
        if (vpw == 2) fn_gdn_tree_main_k<2, 0><<<dim3(vh, dim / 8), dim3(32, 4), 0, s>>>(qkv, qk_ws, gates_ws, state, out, d_par, kh, vh, dim, n, state_f16);
        else fn_gdn_tree_main_k<4, 0><<<dim3(vh, dim / 16), dim3(32, 4), 0, s>>>(qkv, qk_ws, gates_ws, state, out, d_par, kh, vh, dim, n, state_f16);
    }
}

bool fn_attention_prep_tree(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight,
                            float * q, __nv_bfloat16 * k_cache_base, __nv_bfloat16 * v_cache_base, int heads, int kvheads, int dim,
                            int n, const int * d_pos, const int * d_dep, int max_pos, int rot, float theta, float eps, cudaStream_t s,
                            bool cache_linear) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n > kTreeMaxN || !d_pos || !d_dep || max_pos < 0 ||
        rot < 2 || rot > dim || rot % 2 || !std::isfinite(theta) || theta <= 0.f || !std::isfinite(eps) || eps <= 0.f ||
        !qg || !k || !v || !q_weight || !k_weight || !q || !k_cache_base || !v_cache_base)
        throw std::invalid_argument("Flash-Next attention prep tree: invalid shape or pointer");
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_tree_k<<<(rows + 7) / 8, 256, 0, s>>>(qg, k, v, q_weight, k_weight, q, k_cache_base, v_cache_base,
                                                            tab, heads, kvheads, dim, n, rot, eps, d_pos, d_dep, cache_linear);
    return true;
}

void fn_dense_attention_tree(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                             int heads, int kvheads, int dim, int n, const int * d_pos, const int * d_par,
                             int max_pos, cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || heads % kvheads || dim <= 0 || dim > 256 || dim % 32 ||
        n <= 0 || n > kTreeMaxN || !d_pos || !d_par || max_pos < 0 || !q || !k || !v || !out || out == q || !workspace)
        throw std::invalid_argument("Flash-Next dense attention tree: invalid shape or workspace");
    const int chunk = 128, splits = (max_pos + n + chunk - 1) / chunk, gqa = heads / kvheads;
    if ((gqa % 4) == 0) {
        fn_attention_split_tree_k<4><<<dim3(kvheads * (gqa / 4), n, splits), 256, (4 * chunk + 8 * dim) * sizeof(float), s>>>(
            q, k, v, workspace, heads, kvheads, dim, n, d_pos, d_par, chunk, splits);
    } else if ((gqa % 2) == 0) {
        fn_attention_split_tree_k<2><<<dim3(kvheads * (gqa / 2), n, splits), 256, (2 * chunk + 8 * dim) * sizeof(float), s>>>(
            q, k, v, workspace, heads, kvheads, dim, n, d_pos, d_par, chunk, splits);
    } else {
        fn_attention_split_tree_k<1><<<dim3(heads, n, splits), 256, (chunk + 8 * dim) * sizeof(float), s>>>(
            q, k, v, workspace, heads, kvheads, dim, n, d_pos, d_par, chunk, splits);
    }
    fn_attention_merge_tree_k<<<dim3(heads, n), 128, 0, s>>>(workspace, out, heads, dim, splits, d_pos, n, chunk);
}

void fn_attention_split_gqa(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                            int heads, int kvheads, int dim, int n, int pos, const int * d_pos, int chunk, int splits, cudaStream_t s) {
    if (d_pos) {
        if (n == 1) fn_attention_split_gqa_k<true, 4, 1><<<dim3(kvheads, 1, splits), 256, 0, s>>>(q, k, v, part, heads, kvheads, dim, 1, 0, d_pos, chunk, splits);
        else fn_attention_split_gqa_k<true, 4, 2><<<dim3(kvheads, (n + 1) / 2, splits), 256, 0, s>>>(q, k, v, part, heads, kvheads, dim, n, 0, d_pos, chunk, splits);
    } else {
        if (n == 1) fn_attention_split_gqa_k<false, 4, 1><<<dim3(kvheads, 1, splits), 256, 0, s>>>(q, k, v, part, heads, kvheads, dim, 1, pos, nullptr, chunk, splits);
        else fn_attention_split_gqa_k<false, 4, 2><<<dim3(kvheads, (n + 1) / 2, splits), 256, 0, s>>>(q, k, v, part, heads, kvheads, dim, n, pos, nullptr, chunk, splits);
    }
}

}  // namespace tqllm_cuda
