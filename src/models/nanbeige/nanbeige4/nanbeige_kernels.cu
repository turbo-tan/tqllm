#include "nanbeige_kernels.cuh"

namespace {
using tqllm_nanbeige::bf16;

__global__ void gather_k(const bf16 * w, const uint32_t * tok, bf16 * y, int hidden) {
    const int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) y[size_t(r) * hidden + i] = w[size_t(tok[r]) * hidden + i];
}

// one block (256 threads) per row; x += res first when res is given (stored rounded to BF16, as a separate residual would), then
// y = w * rmsnorm(x). y may alias x: every value is held in registers until the whole row has been read.
template <int PER>
__global__ void __launch_bounds__(256) res_rms_k(bf16 * x, const bf16 * res, const bf16 * w, bf16 * y, int n, float eps) {
    __shared__ float s[8];
    bf16 * xr = x + size_t(blockIdx.x) * n;
    const bf16 * rr = res ? res + size_t(blockIdx.x) * n : nullptr;
    float v[PER], r[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {  // all loads first: the stores below may alias them as far as the compiler knows
        const int i = threadIdx.x + j * 256;
        v[j] = i < n ? __bfloat162float(xr[i]) : 0.f;
        r[j] = rr && i < n ? __bfloat162float(rr[i]) : 0.f;
    }
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + j * 256;
        if (rr && i < n) { v[j] = __bfloat162float(__float2bfloat16_rn(v[j] + r[j])); xr[i] = __float2bfloat16_rn(v[j]); }
        sum += v[j] * v[j];
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (threadIdx.x % 32 == 0) s[threadIdx.x / 32] = sum;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += s[i];
    const float inv = rsqrtf(t / n + eps);
    bf16 * yr = y + size_t(blockIdx.x) * n;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + j * 256;
        if (i < n) yr[i] = __float2bfloat16_rn(__bfloat162float(w[i]) * (v[j] * inv));
    }
}

__global__ void rope_k(bf16 * x, int heads, int dim, const int * dpos, float theta) {
    const int row = blockIdx.y, half = dim / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // (head, pair)
    if (i >= heads * half) return;
    const int h = i / half, d = i % half;
    bf16 * p = x + (size_t(row) * heads + h) * dim;
    const float a = __bfloat162float(p[d]), b = __bfloat162float(p[d + half]);
    const float ang = float(*dpos + row) * powf(theta, -float(2 * d) / float(dim));
    const float c = cosf(ang), s = sinf(ang);
    p[d] = __float2bfloat16_rn(a * c - b * s);
    p[d + half] = __float2bfloat16_rn(b * c + a * s);
}

__global__ void cache_k(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int kvd, const int * dpos) {
    const int row = blockIdx.y;
    const size_t dst = size_t(*dpos + row) * kvd;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kvd; i += gridDim.x * blockDim.x) {
        kc[dst + i] = k[size_t(row) * kvd + i];
        vc[dst + i] = v[size_t(row) * kvd + i];
    }
}

__global__ void residual_k(bf16 * x, const bf16 * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}

__global__ void swiglu_k(const bf16 * g, const bf16 * u, bf16 * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { const float a = __bfloat162float(g[i]); y[i] = __float2bfloat16_rn(a / (1.f + expf(-a)) * __bfloat162float(u[i])); }
}

__global__ void to_f32_k(const bf16 * x, float * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}
__global__ void to_f16_k(const bf16 * x, __half * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(__bfloat162float(x[i]));
}
__global__ void from_f16_k(const __half * x, bf16 * y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(__half2float(x[i]));
}

// One-token attention (head_dim 128, <= 8 query heads per KV head), partials in the layout of tqllm_attn_gen (per head and split:
// 128 weighted sums, max, sum). A CTA takes 32 keys of one KV head: 4 lanes per key for QK, one key per lane for the softmax,
// one thread per dimension for the value sum, so the chain is short (the shared kernel serialises 64 keys x 6 heads per thread).
constexpr int AD = 128, AKEYS = 32;
__global__ void __launch_bounds__(128) attn_dec_k(const bf16 * q, const bf16 * kc, const bf16 * vc, float * part, const int * dpos, int heads, int kvheads, float scale,
                                                  int nsplit) {
    __shared__ float qs[8][AD];
    __shared__ float sc[8][AKEYS];
    const int kh = blockIdx.x, split = blockIdx.y, t = threadIdx.x, g = heads / kvheads;
    const int hi = *dpos + 1, start = split * AKEYS, n = min(AKEYS, hi - start);
    float * out0 = part + int64_t(kh * g) * nsplit * (AD + 2);
    if (n <= 0) {
        if (t < g) { float * o = out0 + (int64_t(t) * nsplit + split) * (AD + 2); o[AD] = -INFINITY; o[AD + 1] = 0.f; }
        return;
    }
    for (int i = t; i < g * AD; i += 128) qs[i / AD][i % AD] = __bfloat162float(q[int64_t(kh * g) * AD + i]);
    __syncthreads();
    {   // QK: key = t / 4 (0..31), quarter = t % 4 owns dims quarter * 32 .. + 31
        const int key = t / 4, qt = t % 4;
        float a[8] = {};
        if (key < n) {
            const uint4 * kr = reinterpret_cast<const uint4 *>(kc + (int64_t(start + key) * kvheads + kh) * AD + qt * 32);
            uint4 raw[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) raw[c] = kr[c];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const bf16 * kv = reinterpret_cast<const bf16 *>(&raw[c]);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float kf = __bfloat162float(kv[e]);
#pragma unroll
                    for (int h = 0; h < 8; ++h) if (h < g) a[h] += qs[h][qt * 32 + c * 8 + e] * kf;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            a[h] += __shfl_xor_sync(0xffffffffu, a[h], 1);
            a[h] += __shfl_xor_sync(0xffffffffu, a[h], 2);
            if (qt == 0 && h < g) sc[h][key] = key < n ? a[h] * scale : -INFINITY;
        }
    }
    __syncthreads();
    const int warp = t / 32, lane = t % 32;
    float mx_h = 0.f, sm_h = 0.f;
    for (int h = warp; h < g; h += 4) {
        const float v = sc[h][lane];
        float m = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float e = v > -INFINITY ? expf(v - m) : 0.f;
        float z = e;
#pragma unroll
        for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        sc[h][lane] = e;
        if (lane == 0) { float * o = out0 + (int64_t(h) * nsplit + split) * (AD + 2); o[AD] = m; o[AD + 1] = z; }
    }
    __syncthreads();
    float acc[8] = {};
    const bf16 * vp = vc + (int64_t(start) * kvheads + kh) * AD + t;
#pragma unroll 8
    for (int k = 0; k < n; ++k) {
        const float v = __bfloat162float(vp[int64_t(k) * kvheads * AD]);
#pragma unroll
        for (int h = 0; h < 8; ++h) if (h < g) acc[h] += sc[h][k] * v;
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) if (h < g) out0[(int64_t(h) * nsplit + split) * (AD + 2) + t] = acc[h];
    (void)mx_h; (void)sm_h;
}

__global__ void attn_dec_merge_k(const float * part, bf16 * y, int nsplit) {
    const int h = blockIdx.x, d = threadIdx.x;
    const float * base = part + int64_t(h) * nsplit * (AD + 2);
    float m = -INFINITY;
    for (int s = 0; s < nsplit; ++s) m = fmaxf(m, base[s * (AD + 2) + AD]);
    float zz = 0.f, acc = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float * pp = base + s * (AD + 2);
        if (!(pp[AD + 1] > 0.f)) continue;
        const float w = expf(pp[AD] - m);
        zz += pp[AD + 1] * w;
        acc += pp[d] * w;
    }
    y[h * AD + d] = __float2bfloat16_rn(acc / zz);
}
}  // namespace

namespace tqllm_nanbeige {
void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t s) { to_f16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n); }
void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t s) { from_f16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n); }
void gather(const bf16 * t, const uint32_t * tok, bf16 * y, int rows, int hidden, cudaStream_t s) { gather_k<<<dim3((hidden + 255) / 256, rows), 256, 0, s>>>(t, tok, y, hidden); }
void res_rms(bf16 * x, const bf16 * res, const bf16 * w, bf16 * y, int rows, int n, float eps, cudaStream_t s) {
    if (n <= 256 * 16) res_rms_k<16><<<rows, 256, 0, s>>>(x, res, w, y, n, eps);
    else res_rms_k<48><<<rows, 256, 0, s>>>(x, res, w, y, n, eps);
}
void rms(const bf16 * x, const bf16 * w, bf16 * y, int rows, int n, float eps, cudaStream_t s) { res_rms(const_cast<bf16 *>(x), nullptr, w, y, rows, n, eps, s); }
void rope(bf16 * x, int rows, int heads, int dim, const int * dpos, float theta, cudaStream_t s) { rope_k<<<dim3((heads * (dim / 2) + 255) / 256, rows), 256, 0, s>>>(x, heads, dim, dpos, theta); }
void cache_write(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int kvd, const int * dpos, cudaStream_t s) { cache_k<<<dim3((kvd + 255) / 256, rows), 256, 0, s>>>(k, v, kc, vc, kvd, dpos); }
void residual(bf16 * x, const bf16 * y, size_t n, cudaStream_t s) { residual_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n); }
void swiglu(const bf16 * g, const bf16 * u, bf16 * y, size_t n, cudaStream_t s) { swiglu_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(g, u, y, n); }
void bf16_to_f32(const bf16 * x, float * y, size_t n, cudaStream_t s) { to_f32_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n); }
void attention_decode(const bf16 * q, const bf16 * kc, const bf16 * vc, bf16 * y, float * part, const int * dpos, int max_seq, int heads, int kvheads, float scale, cudaStream_t s) {
    const int nsplit = (max_seq + AKEYS - 1) / AKEYS;
    attn_dec_k<<<dim3(kvheads, nsplit), 128, 0, s>>>(q, kc, vc, part, dpos, heads, kvheads, scale, nsplit);
    attn_dec_merge_k<<<heads, 128, 0, s>>>(part, y, nsplit);
}
}  // namespace tqllm_nanbeige
