// GLM-5.3-Flash (glm5-next) decode kernels; see glm5next_kernels.cuh. Same math as tools/glm_ref.cpp.
#include "glm5next_kernels.cuh"

#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace tqllm_cuda {
namespace {
using common::warp_sum; using common::block_sum; using common::block_max; using common::sigm;

void check_launch() {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("glm5next kernel: ") + cudaGetErrorString(e));
}

__device__ float silu_f(float x) { return x / (1.f + expf(-x)); }







// one block: the 24 mixes -> pre / post / comb, then x = sum pre[i] S[i]
__global__ void hc_pre_k(const float * mix, const float * scale, const float * base, const float * S, float * x,
                         float * post, float * comb, int hidden, int iters, float eps, int mix_stride) {
    constexpr int hc = 4;
    __shared__ float pre[hc], C[hc][hc];  // C[dst][src]
    const int t = blockIdx.x;
    mix += size_t(t) * mix_stride; S += size_t(t) * hc * hidden; x += size_t(t) * hidden; post += t * hc; comb += t * hc * hc;
    if (threadIdx.x == 0) {
        for (int i = 0; i < hc; ++i) {
            pre[i] = sigm(mix[i] * scale[0] + base[i]) + eps;
            post[i] = 2.f * sigm(mix[hc + i] * scale[1] + base[hc + i]);
        }
        for (int s = 0; s < hc; ++s) {
            float m = -FLT_MAX;
            for (int d = 0; d < hc; ++d) {
                C[d][s] = mix[2 * hc + d + hc * s] * scale[2] + base[2 * hc + d + hc * s];
                m = fmaxf(m, C[d][s]);
            }
            float z = 0.f;
            for (int d = 0; d < hc; ++d) z += (C[d][s] = expf(C[d][s] - m));
            for (int d = 0; d < hc; ++d) C[d][s] = C[d][s] / z + eps;
        }
        auto cols = [&] {
            for (int d = 0; d < hc; ++d) {
                float z = 0.f;
                for (int s = 0; s < hc; ++s) z += C[d][s];
                for (int s = 0; s < hc; ++s) C[d][s] /= z + eps;
            }
        };
        auto rows = [&] {
            for (int s = 0; s < hc; ++s) {
                float z = 0.f;
                for (int d = 0; d < hc; ++d) z += C[d][s];
                for (int d = 0; d < hc; ++d) C[d][s] /= z + eps;
            }
        };
        cols();
        for (int i = 1; i < iters; ++i) { rows(); cols(); }
        for (int d = 0; d < hc; ++d) for (int s = 0; s < hc; ++s) comb[d * hc + s] = C[d][s];
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
        float v = 0.f;
        for (int i = 0; i < hc; ++i) v += pre[i] * S[size_t(i) * hidden + j];
        x[j] = v;
    }
}

__global__ void hc_post_k(const float * f, const float * S, const float * post, const float * comb, float * out, int hidden) {
    constexpr int hc = 4;
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hc * hidden) return;
    const int d = i / hidden, j = i % hidden;
    f += size_t(t) * hidden; S += size_t(t) * hc * hidden; post += t * hc; comb += t * hc * hc; out += size_t(t) * hc * hidden;
    float v = f[j] * post[d];
    for (int s = 0; s < hc; ++s) v += S[size_t(s) * hidden + j] * comb[d * hc + s];
    out[i] = v;
}

__global__ void hc_mean_k(const float * S, float * x, int hidden) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= hidden) return;
    S += size_t(t) * 4 * hidden; x += size_t(t) * hidden;
    float v = 0.f;
    for (int i = 0; i < 4; ++i) v += S[size_t(i) * hidden + j] / 4.f;
    x[j] = v;
}

// one thread per (projection, channel)
__global__ void kda_conv_k(const float * proj, float * hist, const float * w, float * out, int d, int K, int n, int ts, int ps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * d) return;
    const int p = i / d, ch = i % d;
    float * h = hist + size_t(p) * (K - 1) * d;
    const float * ww = w + size_t(p) * d * K + size_t(ch) * K;
    for (int t = 0; t < n; ++t) {
        const size_t at = size_t(t) * ts + size_t(p) * ps + ch;
        const float x = proj[at];
        float acc = 0.f;
        for (int j = 0; j < K - 1; ++j) acc += h[size_t(j) * d + ch] * ww[j];
        acc += x * ww[K - 1];
        out[at] = silu_f(acc);
        for (int j = 0; j + 1 < K - 1; ++j) h[size_t(j) * d + ch] = h[size_t(j + 1) * d + ch];
        h[size_t(K - 2) * d + ch] = x;
    }
}

__global__ void kda_gate_k(float * g, const float * dtb, const float * A, float lb, int heads, int dim, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * dim * n) return;
    const int c = i % (heads * dim);
    g[i] = lb * sigm(-((g[i] + dtb[c]) * A[c / dim]));
}

__global__ void sigmoid_k(float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = sigm(x[i]);
}

// one block per head, dim threads (dim <= 1024, multiple of 32); thread b owns state column b
__global__ void kda_recur_k(const float * q, const float * k, const float * v, const float * g, const float * beta,
                            const float * S, float * S_out, float * o, int heads, int dim, int n, int qkv_stride) {
    extern __shared__ float sh[];  // qs[dim], ks[dim], e[dim]
    __shared__ float red[32];
    float * qs = sh, * ks = sh + dim, * e = sh + 2 * dim;
    const int h = blockIdx.x, b = threadIdx.x;
    const float * Sr = S + size_t(h) * dim * dim;
    float * St = S_out ? S_out + size_t(h) * dim * dim : const_cast<float *>(S) + size_t(h) * dim * dim;
    if (S_out)  // the tokens update the copy, so the buffer they read from stays the pre-block state
        for (int a = 0; a < dim; ++a) St[size_t(a) * dim + b] = Sr[size_t(a) * dim + b];
    for (int t = 0; t < n; ++t) {
        const size_t qb = size_t(t) * qkv_stride + size_t(h) * dim, gb = (size_t(t) * heads + h) * dim;
        const float qv = q[qb + b], kv = k[qb + b];
        const float qn = block_sum(qv * qv, red), kn = block_sum(kv * kv, red);
        __syncthreads();
        qs[b] = qv * rsqrtf(qn + 1e-6f) * rsqrtf(float(dim));
        ks[b] = kv * rsqrtf(kn + 1e-6f);
        e[b] = expf(g[gb + b]);
        __syncthreads();
        float sk = 0.f;
        for (int a = 0; a < dim; ++a) {
            const float s = St[size_t(a) * dim + b] * e[a];
            St[size_t(a) * dim + b] = s;
            sk += s * ks[a];
        }
        const float dl = (v[qb + b] - sk) * beta[t * heads + h];
        float acc = 0.f;
        for (int a = 0; a < dim; ++a) {
            const float s = St[size_t(a) * dim + b] + ks[a] * dl;
            St[size_t(a) * dim + b] = s;
            acc += s * qs[a];
        }
        o[gb + b] = acc;
        __syncthreads();
    }
}

// DIM == blockDim.x: thread b owns state column b, held in shared memory (DIM x DIM FP32, one read and one write of the
// state per call). It was a register array, which spilled (1.6 KB stack a thread, GB10: 27.8 ms for a 512-token chunk of
// 64 heads, 0.11 ms a decode step; now 5.8 / 0.034 ms). The arithmetic is the register kernel's as compiled: there the
// decay product fed the key dot product rounded, and the update contracted to fma(S, e, k * dl) on the unrounded decay,
// so the state is rewritten once, in the second pass, with that fma (bit-identical: GB10 microbench at 1 / 8 / 512 tokens).
template <int DIM>
__global__ void __launch_bounds__(DIM) kda_recur_reg_k(const float * q, const float * k, const float * v, const float * g,
                                                       const float * beta, const float * S, float * S_out, float * o,
                                                       int heads, int n, int qkv_stride) {
    extern __shared__ float col[];  // [a][b]: row a of column b at col[a * DIM + b]
    __shared__ float qs[DIM], ks[DIM], e[DIM];
    __shared__ float red[32];
    const int h = blockIdx.x, b = threadIdx.x;
    const float * Sr = S + size_t(h) * DIM * DIM;
    float * St = S_out ? S_out + size_t(h) * DIM * DIM : const_cast<float *>(S) + size_t(h) * DIM * DIM;
    for (int a = 0; a < DIM; ++a) col[a * DIM + b] = Sr[size_t(a) * DIM + b];
    for (int t = 0; t < n; ++t) {
        const size_t qb = size_t(t) * qkv_stride + size_t(h) * DIM, gb = (size_t(t) * heads + h) * DIM;
        const float qv = q[qb + b], kv = k[qb + b];
        const float qn = block_sum(qv * qv, red), kn = block_sum(kv * kv, red);
        __syncthreads();
        qs[b] = qv * rsqrtf(qn + 1e-6f) * rsqrtf(float(DIM));
        ks[b] = kv * rsqrtf(kn + 1e-6f);
        e[b] = expf(g[gb + b]);
        __syncthreads();
        float sk = 0.f;
#pragma unroll 16
        for (int a = 0; a < DIM; ++a) {
            const float c = col[a * DIM + b] * e[a];
            sk += c * ks[a];
        }
        const float dl = (v[qb + b] - sk) * beta[t * heads + h];
        float acc = 0.f;
#pragma unroll 16
        for (int a = 0; a < DIM; ++a) {
            col[a * DIM + b] = __fmaf_rn(col[a * DIM + b], e[a], __fmul_rn(ks[a], dl));
            acc += col[a * DIM + b] * qs[a];
        }
        o[gb + b] = acc;
        __syncthreads();
    }
    for (int a = 0; a < DIM; ++a) St[size_t(a) * DIM + b] = col[a * DIM + b];
}

// one block per head
__global__ void kda_out_k(const float * o, const float * g2, const float * w, float * y, __half * yh, int dim, float eps) {
    __shared__ float red[32];
    const size_t base = size_t(blockIdx.x) * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += o[base + i] * o[base + i];
    ss = block_sum(ss, red);
    const float s = rsqrtf(ss / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = o[base + i] * s * w[i] * sigm(g2[base + i]);
        if (y) y[base + i] = v;
        if (yh) yh[base + i] = __float2half(v);
    }
}

// block per head, thread per latent channel j
__global__ void mla_qabs_k(const float * q, const __half * kb, float * qabs, int R, int dk) {
    extern __shared__ float qh[];
    const int h = blockIdx.x, row_id = blockIdx.x + blockIdx.y * gridDim.x;  // head; (token, head) row
    for (int i = threadIdx.x; i < dk; i += blockDim.x) qh[i] = q[size_t(row_id) * dk + i];
    __syncthreads();
    for (int j = threadIdx.x; j < R; j += blockDim.x) {
        const __half * row = kb + (size_t(h) * R + j) * dk;
        float acc = 0.f;
        for (int i = 0; i < dk; ++i) acc += __half2float(row[i]) * qh[i];
        qabs[size_t(row_id) * R + j] = acc;
    }
}

// a few tokens (a verify block): block per head, each head matrix read once for all of them; per (token, j) the same
// products in the same order as mla_qabs_k
template <int NT>
__global__ void mla_qabs_n_k(const float * q, const __half * kb, float * qabs, int R, int dk, int heads, int n_all) {
    extern __shared__ float qh[];  // [n][dk]
    const int h = blockIdx.x, t0 = blockIdx.y * NT, n = min(NT, n_all - t0);  // grid y: groups of NT tokens
    q += size_t(t0) * heads * dk;
    qabs += size_t(t0) * heads * R;
    for (int i = threadIdx.x; i < n * dk; i += blockDim.x) qh[i] = q[(size_t(i / dk) * heads + h) * dk + i % dk];
    __syncthreads();
    for (int j = threadIdx.x; j < R; j += blockDim.x) {
        const __half * row = kb + (size_t(h) * R + j) * dk;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
        for (int i = 0; i < dk; ++i) {
            const float w = __half2float(row[i]);
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t < n) acc[t] += w * qh[t * dk + i];
        }
        for (int t = 0; t < n; ++t) qabs[(size_t(t) * heads + h) * R + j] = acc[t];
    }
}

// block per head: scores over n positions (dynamic shared memory n floats + R floats)
__device__ __forceinline__ float lat_f(float x) { return x; }
__device__ __forceinline__ float lat_f(__half x) { return __half2float(x); }
template <class LT>
__global__ void mla_attn_k(const float * qabs, const LT * lat, float * kv, int R, int n0, float scale, const int * d_pos) {
    extern __shared__ float sh[];
    __shared__ float red[32];
    float * qa = sh, * p = sh + R;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int h = blockIdx.x + blockIdx.y * gridDim.x;  // (token, head) row of qabs / kv
    const int n = (d_pos ? *d_pos + 1 : n0) + int(blockIdx.y);
    for (int j = threadIdx.x; j < R; j += blockDim.x) qa[j] = qabs[size_t(h) * R + j];
    __syncthreads();
    for (int t = warp; t < n; t += nw) {
        float acc = 0.f;
        for (int j = lane; j < R; j += 32) acc += qa[j] * lat_f(lat[size_t(t) * R + j]);
        acc = warp_sum(acc);
        if (lane == 0) p[t] = acc * scale;
    }
    __syncthreads();
    float m = -FLT_MAX;
    for (int t = threadIdx.x; t < n; t += blockDim.x) m = fmaxf(m, p[t]);
    m = block_max(m, red);
    float z = 0.f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) z += (p[t] = expf(p[t] - m));
    z = block_sum(z, red);
    __syncthreads();
    for (int j = threadIdx.x; j < R; j += blockDim.x) {
        float acc = 0.f;
        for (int t = 0; t < n; ++t) acc += p[t] * lat_f(lat[size_t(t) * R + j]);
        kv[size_t(h) * R + j] = acc / z;
    }
}

__global__ void copy_rows_at_k(const float * src, float * dst, int R, int count, const int * d_pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[size_t(*d_pos) * R + i] = src[i];
}
__global__ void copy_rows_at_h_k(const float * src, __half * dst, int R, int count, const int * d_pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[size_t(*d_pos) * R + i] = __float2half(src[i]);
}

__global__ void mla_vb_k(const float * kv, const __half * vb, float * out, __half * outh, int R, int dv) {
    extern __shared__ float kh[];
    const int h = blockIdx.x, row_id = blockIdx.x + blockIdx.y * gridDim.x;
    for (int j = threadIdx.x; j < R; j += blockDim.x) kh[j] = kv[size_t(row_id) * R + j];
    __syncthreads();
    for (int i = threadIdx.x; i < dv; i += blockDim.x) {
        const __half * row = vb + (size_t(h) * dv + i) * R;
        float acc = 0.f;
        for (int j = 0; j < R; ++j) acc += __half2float(row[j]) * kh[j];
        out[size_t(row_id) * dv + i] = acc;
        if (outh) outh[size_t(row_id) * dv + i] = __float2half(acc);
    }
}

// a few tokens: block per head, as mla_qabs_n_k
template <int NT>
__global__ void mla_vb_n_k(const float * kv, const __half * vb, float * out, __half * outh, int R, int dv, int heads, int n_all) {
    extern __shared__ float kh[];  // [n][R]
    const int h = blockIdx.x, t0 = blockIdx.y * NT, n = min(NT, n_all - t0);
    kv += size_t(t0) * heads * R;
    out += size_t(t0) * heads * dv;
    if (outh) outh += size_t(t0) * heads * dv;
    for (int j = threadIdx.x; j < n * R; j += blockDim.x) kh[j] = kv[(size_t(j / R) * heads + h) * R + j % R];
    __syncthreads();
    for (int i = threadIdx.x; i < dv; i += blockDim.x) {
        const __half * row = vb + (size_t(h) * dv + i) * R;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
        for (int j = 0; j < R; ++j) {
            const float w = __half2float(row[j]);
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t < n) acc[t] += w * kh[t * R + j];
        }
        for (int t = 0; t < n; ++t) {
            const size_t o = (size_t(t) * heads + h) * dv + i;
            out[o] = acc[t];
            if (outh) outh[o] = __float2half(acc[t]);
        }
    }
}

__global__ void swiglu_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gg = __bfloat162float(g[i]), uu = __bfloat162float(u[i]);
    if (limit > 1e-6f) { gg = fminf(gg, limit); uu = fminf(fmaxf(uu, -limit), limit); }
    out[i] = __float2half(silu_f(gg) * uu);
}

__global__ void swiglu_f32_k(const float * g, const float * u, __half * out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gg = g[i], uu = u[i];
    if (limit > 1e-6f) { gg = fminf(gg, limit); uu = fminf(fmaxf(uu, -limit), limit); }
    out[i] = __float2half(silu_f(gg) * uu);
}




int blocks(int n, int t) { return (n + t - 1) / t; }

}  // namespace

void glm_hc_pre(const float * mix, const float * scale, const float * base, const float * S, float * x, float * post,
                float * comb, int hidden, int iters, float eps, cudaStream_t s, int n, int mix_stride) {
    hc_pre_k<<<n, 1024, 0, s>>>(mix, scale, base, S, x, post, comb, hidden, iters, eps, mix_stride);
    check_launch();
}
void glm_hc_post(const float * f, const float * S, const float * post, const float * comb, float * out, int hidden,
                 cudaStream_t s, int n) {
    hc_post_k<<<dim3(blocks(4 * hidden, 256), n), 256, 0, s>>>(f, S, post, comb, out, hidden);
    check_launch();
}
void glm_hc_mean(const float * S, float * x, int hidden, cudaStream_t s, int n) {
    hc_mean_k<<<dim3(blocks(hidden, 256), n), 256, 0, s>>>(S, x, hidden);
    check_launch();
}
void glm_kda_conv(const float * proj, float * hist, const float * w, float * out, int d, int K, cudaStream_t s, int n,
                  int ts, int ps) {
    if (K < 2) throw std::invalid_argument("glm_kda_conv: kernel size < 2");
    if (!ts) { ts = d; ps = n * d; }
    kda_conv_k<<<blocks(3 * d, 256), 256, 0, s>>>(proj, hist, w, out, d, K, n, ts, ps);
    check_launch();
}
void glm_kda_gate(float * g, const float * dt_bias, const float * A, float lb, int heads, int dim, cudaStream_t s, int n) {
    kda_gate_k<<<blocks(heads * dim * n, 256), 256, 0, s>>>(g, dt_bias, A, lb, heads, dim, n);
    check_launch();
}
void glm_sigmoid(float * x, int n, cudaStream_t s) {
    sigmoid_k<<<blocks(n, 256), 256, 0, s>>>(x, n);
    check_launch();
}
void glm_kda_recur(const float * q, const float * k, const float * v, const float * g, const float * beta, const float * S,
                   float * S_out, float * o, int heads, int dim, cudaStream_t s, int n, int qkv_stride) {
    if (dim % 32 || dim > 1024) throw std::invalid_argument("glm_kda_recur: head dim must be a multiple of 32, <= 1024");
    const int stride = qkv_stride ? qkv_stride : 3 * heads * dim;
    if (dim == 128) {
        static const bool attr = cudaFuncSetAttribute(kda_recur_reg_k<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 128 * 4) == cudaSuccess;
        if (!attr) throw std::runtime_error("glm_kda_recur: 64 KB of shared memory per block is not available");
        kda_recur_reg_k<128><<<heads, 128, 128 * 128 * sizeof(float), s>>>(q, k, v, g, beta, S, S_out, o, heads, n, stride);
    }
    else kda_recur_k<<<heads, dim, size_t(3) * dim * sizeof(float), s>>>(q, k, v, g, beta, S, S_out, o, heads, dim, n, stride);
    check_launch();
}
// history after m accepted tokens: row j = row (m + j) of (the K-1 old rows ++ the block's inputs), oldest first
__global__ void kda_hist_rb_k(const float * old_hist, const float * proj, float * hist, int d, int K, int m, int ts, int ps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * d) return;
    const int p = i / d, ch = i % d;
    const float * oh = old_hist + size_t(p) * (K - 1) * d;
    float * h = hist + size_t(p) * (K - 1) * d;
    float keep[8];
    for (int j = 0; j < K - 1; ++j) {
        const int row = m + j;
        keep[j] = row < K - 1 ? oh[size_t(row) * d + ch] : proj[size_t(row - (K - 1)) * ts + size_t(p) * ps + ch];
    }
    for (int j = 0; j < K - 1; ++j) h[size_t(j) * d + ch] = keep[j];
}
void glm_kda_hist_rollback(const float * old_hist, const float * proj, float * hist, int d, int K, int m, cudaStream_t s,
                           int ts, int ps) {
    if (K < 2 || K > 9) throw std::invalid_argument("glm_kda_hist_rollback: kernel size must be in [2, 9]");
    if (old_hist == hist) throw std::invalid_argument("glm_kda_hist_rollback: the old history must be a separate buffer");
    kda_hist_rb_k<<<blocks(3 * d, 256), 256, 0, s>>>(old_hist, proj, hist, d, K, m, ts, ps);
    check_launch();
}
void glm_kda_out(const float * o, const float * g2, const float * w, float * y, __half * yh, int heads, int dim, float eps,
                 cudaStream_t s, int n) {
    kda_out_k<<<heads * n, 128, 0, s>>>(o, g2, w, y, yh, dim, eps);
    check_launch();
}
void glm_mla_qabs(const float * q, const __half * kb, float * qabs, int heads, int R, int dk, cudaStream_t s, int n) {
    if (n > 1) mla_qabs_n_k<8><<<dim3(heads, (n + 7) / 8), 256, size_t(std::min(n, 8)) * dk * sizeof(float), s>>>(q, kb, qabs, R, dk, heads, n);
    else mla_qabs_k<<<dim3(heads, n), 256, size_t(dk) * sizeof(float), s>>>(q, kb, qabs, R, dk);
    check_launch();
}
void glm_mla_attn(const float * qabs, const float * lat, float * kv, int heads, int R, int n, float scale, cudaStream_t s,
                  int tokens, const int * d_pos) {
    // with d_pos, n is the largest position count the caller allows (shared memory is sized for it)
    const size_t sh = size_t(R + n + tokens - 1) * sizeof(float);
    if (sh > 48 * 1024) throw std::invalid_argument("glm_mla_attn: context beyond the dense MLA path");
    mla_attn_k<float><<<dim3(heads, tokens), 256, sh, s>>>(qabs, lat, kv, R, n, scale, d_pos);
    check_launch();
}
void glm_mla_attn(const float * qabs, const __half * lat, float * kv, int heads, int R, int n, float scale, cudaStream_t s,
                  int tokens, const int * d_pos) {
    const size_t sh = size_t(R + n + tokens - 1) * sizeof(float);
    if (sh > 48 * 1024) throw std::invalid_argument("glm_mla_attn: context beyond the dense MLA path");
    mla_attn_k<__half><<<dim3(heads, tokens), 256, sh, s>>>(qabs, lat, kv, R, n, scale, d_pos);
    check_launch();
}
void glm_copy_rows_at(const float * src, float * dst, int R, int n, const int * d_pos, cudaStream_t s) {
    copy_rows_at_k<<<blocks(R * n, 256), 256, 0, s>>>(src, dst, R, R * n, d_pos);
    check_launch();
}
void glm_copy_rows_at(const float * src, __half * dst, int R, int n, const int * d_pos, cudaStream_t s) {
    copy_rows_at_h_k<<<blocks(R * n, 256), 256, 0, s>>>(src, dst, R, R * n, d_pos);
    check_launch();
}
void glm_mla_vb(const float * kv, const __half * vb, float * out, __half * outh, int heads, int R, int dv, cudaStream_t s,
                int n) {
    if (n > 1) mla_vb_n_k<8><<<dim3(heads, (n + 7) / 8), 256, size_t(std::min(n, 8)) * R * sizeof(float), s>>>(kv, vb, out, outh, R, dv, heads, n);
    else mla_vb_k<<<dim3(heads, n), 256, size_t(R) * sizeof(float), s>>>(kv, vb, out, outh, R, dv);
    check_launch();
}
void glm_swiglu(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * out, int n, float limit, cudaStream_t s) {
    swiglu_k<<<blocks(n, 256), 256, 0, s>>>(g, u, out, n, limit);
    check_launch();
}
void glm_swiglu_f32(const float * g, const float * u, __half * out, int n, float limit, cudaStream_t s) {
    swiglu_f32_k<<<blocks(n, 256), 256, 0, s>>>(g, u, out, n, limit);
    check_launch();
}
}  // namespace tqllm_cuda
