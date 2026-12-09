#include "nanbeige_kernels.cuh"

namespace {
using tqllm_nanbeige::bf16;

__global__ void gather_k(const bf16 * w, const uint32_t * tok, bf16 * y, int hidden) {
    const int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) y[size_t(r) * hidden + i] = w[size_t(tok[r]) * hidden + i];
}

__global__ void rms_k(const bf16 * x, const bf16 * w, bf16 * y, int n, float eps) {
    __shared__ float s[256];
    const bf16 * xr = x + size_t(blockIdx.x) * n;
    bf16 * yr = y + size_t(blockIdx.x) * n;
    float v = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float a = __bfloat162float(xr[i]); v += a * a; }
    s[threadIdx.x] = v;
    __syncthreads();
    for (int d = blockDim.x / 2; d; d >>= 1) { if (threadIdx.x < d) s[threadIdx.x] += s[threadIdx.x + d]; __syncthreads(); }
    const float inv = rsqrtf(s[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = __float2bfloat16_rn(__bfloat162float(w[i]) * (__bfloat162float(xr[i]) * inv));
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
}  // namespace

namespace tqllm_nanbeige {
void bf16_to_f16(const bf16 * x, __half * y, size_t n, cudaStream_t s) { to_f16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n); }
void f16_to_bf16(const __half * x, bf16 * y, size_t n, cudaStream_t s) { from_f16_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n); }
void gather(const bf16 * t, const uint32_t * tok, bf16 * y, int rows, int hidden, cudaStream_t s) { gather_k<<<dim3((hidden + 255) / 256, rows), 256, 0, s>>>(t, tok, y, hidden); }
void rms(const bf16 * x, const bf16 * w, bf16 * y, int rows, int n, float eps, cudaStream_t s) { rms_k<<<rows, 256, 0, s>>>(x, w, y, n, eps); }
void rope(bf16 * x, int rows, int heads, int dim, const int * dpos, float theta, cudaStream_t s) { rope_k<<<dim3((heads * (dim / 2) + 255) / 256, rows), 256, 0, s>>>(x, heads, dim, dpos, theta); }
void cache_write(const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int kvd, const int * dpos, cudaStream_t s) { cache_k<<<dim3((kvd + 255) / 256, rows), 256, 0, s>>>(k, v, kc, vc, kvd, dpos); }
void residual(bf16 * x, const bf16 * y, size_t n, cudaStream_t s) { residual_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n); }
void swiglu(const bf16 * g, const bf16 * u, bf16 * y, size_t n, cudaStream_t s) { swiglu_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(g, u, y, n); }
void bf16_to_f32(const bf16 * x, float * y, size_t n, cudaStream_t s) { to_f32_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n); }
}  // namespace tqllm_nanbeige
