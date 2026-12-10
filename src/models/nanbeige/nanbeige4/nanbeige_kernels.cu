#include <climits>
#include <stdexcept>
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

// TQ4 input rotation of the 128 values a warp holds (lane l: elements 4l .. 4l+3 of the chunk): sign flip, 128-point Hadamard, / sqrt(128).
// The same transform as tq4_rotate_h_k (src/formats/weight/tq4.cu), written FP16.
__constant__ uint32_t kRotS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
__device__ __forceinline__ void rot128(float (&v)[4], int lane, __half * out) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = ((kRotS1[lane / 8] >> ((lane * 4 + j) % 32)) & 1u) ? -v[j] : v[j];
    float a = v[0], b = v[1];
    v[0] = a + b, v[1] = a - b;
    a = v[2], b = v[3];
    v[2] = a + b, v[3] = a - b;
    a = v[0], b = v[2];
    v[0] = a + b, v[2] = a - b;
    a = v[1], b = v[3];
    v[1] = a + b, v[3] = a - b;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? other - v[j] : v[j] + other;
        }
#pragma unroll
    for (int j = 0; j < 4; ++j) out[lane * 4 + j] = __float2half_rn(v[j] * 0.08838834764831845f);
}

// x += res (BF16 rounded, stored; res may be null), then xh = rotate(w * rmsnorm(x)) as FP16. One block of 8 warps per row, a warp takes
// 128-value chunks warp, warp + 8, ... (n % 128 == 0, n <= 128 * 8 * CH).
template <int CH>
__global__ void __launch_bounds__(256) res_rms_rot_k(bf16 * x, const bf16 * res, const bf16 * w, __half * xh, int n, float eps) {
    __shared__ float s[8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    bf16 * xr = x + size_t(blockIdx.x) * n;
    const bf16 * rr = res ? res + size_t(blockIdx.x) * n : nullptr;
    float v[CH][4], r[CH][4], wv[CH][4];
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const int e = (warp + 8 * c) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool ok = e < n;
            v[c][j] = ok ? __bfloat162float(xr[e + j]) : 0.f;
            r[c][j] = rr && ok ? __bfloat162float(rr[e + j]) : 0.f;
            wv[c][j] = ok ? __bfloat162float(w[e + j]) : 0.f;
        }
    }
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const int e = (warp + 8 * c) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (rr && e < n) { v[c][j] = __bfloat162float(__float2bfloat16_rn(v[c][j] + r[c][j])); xr[e + j] = __float2bfloat16_rn(v[c][j]); }
            sum += v[c][j] * v[c][j];
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) s[warp] = sum;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += s[i];
    const float inv = rsqrtf(t / n + eps);
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const int e = (warp + 8 * c) * 128;
        if (e >= n) break;
        float y[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = __bfloat162float(__float2bfloat16_rn(wv[c][j] * (v[c][j] * inv)));
        rot128(y, lane, xh + size_t(blockIdx.x) * n + e);
    }
}

// xh = rotate(bf16(silu(g) * u)) per 128-chunk (a warp per chunk), FP16
__global__ void swiglu_rot_k(const bf16 * g, const bf16 * u, __half * xh, int n) {
    const int lane = threadIdx.x % 32, chunk = blockIdx.x * 8 + threadIdx.x / 32, row = blockIdx.y;
    if (chunk * 128 >= n) return;
    const size_t base = size_t(row) * n + size_t(chunk) * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = __bfloat162float(g[base + j]);
        v[j] = __bfloat162float(__float2bfloat16_rn(a / (1.f + expf(-a)) * __bfloat162float(u[base + j])));
    }
    rot128(v, lane, xh + base - lane * 4);
}

// RoPE on q (heads) and k (kvheads), k and v to the cache at *dpos + row: one launch. i: q pairs, then k pairs, then v values.
__global__ void rope_cache_k(bf16 * q, const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int heads, int kvheads, int dim, const int * dpos, float theta) {
    const int row = blockIdx.y, half = dim / 2, nq = heads * half, nk = kvheads * half;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t dst = size_t(*dpos + row) * kvheads * dim;
    if (i >= nq + nk) {
        i -= nq + nk;
        if (i < kvheads * dim) vc[dst + i] = v[size_t(row) * kvheads * dim + i];
        return;
    }
    const bool isk = i >= nq;
    if (isk) i -= nq;
    const int h = i / half, d = i % half;
    const bf16 * src = isk ? k + (size_t(row) * kvheads + h) * dim : q + (size_t(row) * heads + h) * dim;
    bf16 * out = isk ? kc + dst + size_t(h) * dim : q + (size_t(row) * heads + h) * dim;
    const float a = __bfloat162float(src[d]), b = __bfloat162float(src[d + half]);
    const float ang = float(*dpos + row) * powf(theta, -float(2 * d) / float(dim));
    const float c = cosf(ang), sn = sinf(ang);
    out[d] = __float2bfloat16_rn(a * c - b * sn);
    out[d + half] = __float2bfloat16_rn(b * c + a * sn);
}

// index of the largest value, the lowest index among equals (std::max_element); one block of 1024
__global__ void __launch_bounds__(1024) argmax_k(const float * x, int n, uint32_t * out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = threadIdx.x; i < n; i += 1024) if (x[i] > bv) { bv = x[i]; bi = i; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (threadIdx.x % 32 == 0) sv[threadIdx.x / 32] = bv, si[threadIdx.x / 32] = bi;
    __syncthreads();
    if (threadIdx.x < 32) {
        bv = sv[threadIdx.x], bi = si[threadIdx.x];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (threadIdx.x == 0) *out = uint32_t(bi);
    }
}

// One-token attention (head_dim 128, <= 8 query heads per KV head), partials in the layout of tqllm_attn_gen (per head and split:
// 128 weighted sums, max, sum). A CTA takes 32 keys of one KV head: 4 lanes per key for QK, one key per lane for the softmax,
// one thread per dimension for the value sum, so the chain is short (the shared kernel serialises 64 keys x 6 heads per thread).
constexpr int AD = 128, AKEYS = 32;
__global__ void __launch_bounds__(128) attn_dec_k(const bf16 * q, const bf16 * kc, const bf16 * vc, float * part, const int * dpos, int heads, int kvheads, float scale,
                                                  int nsplit) {
    __shared__ __align__(16) float buf[4 * 8 * AD];  // q (8 x 128) while scoring, then the cross-warp sums of the value products
    __shared__ float sc[8][AKEYS];
    const int kh = blockIdx.x, split = blockIdx.y, t = threadIdx.x, g = heads / kvheads;
    const int hi = *dpos + 1, start = split * AKEYS, n = min(AKEYS, hi - start);
    float * out0 = part + int64_t(kh * g) * nsplit * (AD + 2);
    if (n <= 0) {
        if (t < g) { float * o = out0 + (int64_t(t) * nsplit + split) * (AD + 2); o[AD] = -INFINITY; o[AD + 1] = 0.f; }
        return;
    }
    // every K and V load of the CTA is issued up front: QK lane group (key = t / 4, a quarter of the dims) and PV (key group t / 16, 8 dims)
    const int key = t / 4, qt = t % 4, kg = t / 16, dc = t % 16;
    uint4 kraw[4], vraw[4];
    if (key < n) {
        const uint4 * kr = reinterpret_cast<const uint4 *>(kc + (int64_t(start + key) * kvheads + kh) * AD);
#pragma unroll
        for (int c = 0; c < 4; ++c) kraw[c] = kr[c * 4 + qt];  // the four lanes of a key read 64 contiguous bytes per step
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kk = kg + 8 * i;
        vraw[i] = kk < n ? *reinterpret_cast<const uint4 *>(vc + (int64_t(start + kk) * kvheads + kh) * AD + dc * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    float (*qs)[AD] = reinterpret_cast<float (*)[AD]>(buf);
    for (int i = t; i < g * AD; i += 128) qs[i / AD][i % AD] = __bfloat162float(q[int64_t(kh * g) * AD + i]);
    __syncthreads();
    {
        float a[8] = {};
        if (key < n) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const bf16 * kv = reinterpret_cast<const bf16 *>(&kraw[c]);
                float kf[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) kf[e] = __bfloat162float(kv[e]);
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    if (h < g) {
                        const float4 q0 = *reinterpret_cast<const float4 *>(&qs[h][(c * 4 + qt) * 8]);
                        const float4 q1 = *reinterpret_cast<const float4 *>(&qs[h][(c * 4 + qt) * 8 + 4]);
                        a[h] += q0.x * kf[0] + q0.y * kf[1] + q0.z * kf[2] + q0.w * kf[3] + q1.x * kf[4] + q1.y * kf[5] + q1.z * kf[6] + q1.w * kf[7];
                    }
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
    __syncthreads();  // sc is final; qs is dead, buf takes the sums
    float acc[8][8] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bf16 * vv = reinterpret_cast<const bf16 *>(&vraw[i]);
        float vf[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) vf[e] = __bfloat162float(vv[e]);
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < g) {
                const float p = sc[h][kg + 8 * i];
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[h][e] += p * vf[e];
            }
        }
    }
    // key groups kg and kg ^ 1 share a warp (lane bit 4): add them, then the four warps through shared memory
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[h][e] += __shfl_xor_sync(0xffffffffu, acc[h][e], 16);
    if (lane < 16) {
#pragma unroll
        for (int h = 0; h < 8; ++h)
            if (h < g)
#pragma unroll
                for (int e = 0; e < 8; ++e) buf[(warp * 8 + h) * AD + dc * 8 + e] = acc[h][e];
    }
    __syncthreads();
    for (int h = 0; h < g; ++h) {
        const float r = (buf[(0 * 8 + h) * AD + t] + buf[(1 * 8 + h) * AD + t]) + (buf[(2 * 8 + h) * AD + t] + buf[(3 * 8 + h) * AD + t]);
        out0[(int64_t(h) * nsplit + split) * (AD + 2) + t] = r;
    }
}

// the softmax merge of one head's per-split partials, 128 threads: split maxima and weights in parallel, then each thread sums its
// dimension over the splits in order. wsm: nsplit floats of shared memory.
__device__ float merge_head(const float * base, int nsplit, float * wsm) {
    __shared__ float red[4];
    const int d = threadIdx.x, warp = d / 32, lane = d % 32;
    float m = -INFINITY;
    for (int s = d; s < nsplit; s += 128) m = fmaxf(m, base[s * (AD + 2) + AD]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float z = 0.f;
    for (int s = d; s < nsplit; s += 128) {
        const float sum = base[s * (AD + 2) + AD + 1];
        const float w = sum > 0.f ? expf(base[s * (AD + 2) + AD] - m) : 0.f;
        wsm[s] = w;
        z += sum > 0.f ? sum * w : 0.f;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = (red[0] + red[1]) + (red[2] + red[3]);
    float acc = 0.f;
#pragma unroll 4
    for (int s = 0; s < nsplit; ++s) {
        const float w = wsm[s];
        if (w > 0.f) acc += base[s * (AD + 2) + d] * w;
    }
    return acc / z;
}

__global__ void attn_dec_merge_k(const float * part, bf16 * y, int nsplit) {
    extern __shared__ float wsm[];
    const float r = merge_head(part + int64_t(blockIdx.x) * nsplit * (AD + 2), nsplit, wsm);
    y[blockIdx.x * AD + threadIdx.x] = __float2bfloat16_rn(r);
}

// merge of one head's partials, written as the FP16 TQ4 input rotation of the head's 128 values (the TQT o projection's input)
__global__ void attn_dec_merge_rot_k(const float * part, __half * xh, int nsplit) {
    extern __shared__ float wsm[];
    __shared__ float sv[AD];
    const int h = blockIdx.x, d = threadIdx.x;
    sv[d] = __bfloat162float(__float2bfloat16_rn(merge_head(part + int64_t(h) * nsplit * (AD + 2), nsplit, wsm)));
    __syncthreads();
    if (d < 32) {
        float v[4] = {sv[d * 4], sv[d * 4 + 1], sv[d * 4 + 2], sv[d * 4 + 3]};
        rot128(v, d, xh + h * AD);
    }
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
    attn_dec_merge_k<<<heads, 128, size_t(nsplit) * 4, s>>>(part, y, nsplit);
}
void res_rms_rot(bf16 * x, const bf16 * res, const bf16 * w, __half * xh, int rows, int n, float eps, cudaStream_t s) {
    if (n % 128 || n > 128 * 8 * 4) throw std::invalid_argument("res_rms_rot: n % 128 == 0, n <= 4096");
    res_rms_rot_k<4><<<rows, 256, 0, s>>>(x, res, w, xh, n, eps);
}
void swiglu_rot(const bf16 * g, const bf16 * u, __half * xh, int rows, int n, cudaStream_t s) {
    if (n % 128) throw std::invalid_argument("swiglu_rot: n % 128 == 0");
    swiglu_rot_k<<<dim3((n / 128 + 7) / 8, rows), 256, 0, s>>>(g, u, xh, n);
}
void rope_cache(bf16 * q, const bf16 * k, const bf16 * v, bf16 * kc, bf16 * vc, int rows, int heads, int kvheads, int dim, const int * dpos, float theta, cudaStream_t s) {
    const int total = heads * (dim / 2) + kvheads * (dim / 2) + kvheads * dim;
    rope_cache_k<<<dim3((total + 255) / 256, rows), 256, 0, s>>>(q, k, v, kc, vc, heads, kvheads, dim, dpos, theta);
}
void argmax(const float * x, int n, uint32_t * out, cudaStream_t s) { argmax_k<<<1, 1024, 0, s>>>(x, n, out); }
void attention_decode_rot(const bf16 * q, const bf16 * kc, const bf16 * vc, __half * xh, float * part, const int * dpos, int max_seq, int heads, int kvheads, float scale, cudaStream_t s) {
    const int nsplit = (max_seq + AKEYS - 1) / AKEYS;
    attn_dec_k<<<dim3(kvheads, nsplit), 128, 0, s>>>(q, kc, vc, part, dpos, heads, kvheads, scale, nsplit);
    attn_dec_merge_rot_k<<<heads, 128, size_t(nsplit) * 4, s>>>(part, xh, nsplit);
}
}  // namespace tqllm_nanbeige
