// Cache writers of the dense (BF16, int8) and Turbo3 / Turbo4 K/V formats, and the quantise -> dequantise pass of the KV
// quality experiments (it shares the Turbo tables).
#include "kv_dense.cuh"
#include "kv_turbo.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace {

__global__ void cache_write_multi_k(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, __nv_bfloat16 * kc,
                                    __nv_bfloat16 * vc, const int * dpos0, int width, int ring) {
    const int pos0 = *dpos0;
    const int tkn = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int64_t dst = int64_t(ring ? (pos0 + tkn) % ring : pos0 + tkn) * width + i;
    kc[dst] = k0[int64_t(tkn) * ts + i];
    vc[dst] = v0[int64_t(tkn) * ts + i];
}

// grid (kvheads, n), block = dim threads: each warp quantises 32 consecutive values of K and V.
template <bool WRITE_V>
__global__ void cache_write_multi_q8_k(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int8_t * kc,
                                       int8_t * vc, __half * ksc, __half * vsc, const int * dpos0, int kvheads, int dim) {
    const int kh = blockIdx.x, tkn = blockIdx.y, d = threadIdx.x, lane = d % 32;
    const int pos = *dpos0 + tkn;
    const float kf = __bfloat162float(k0[int64_t(tkn) * ts + kh * dim + d]);
    float mk = fabsf(kf);
    float mv = 0.f;
    if constexpr (WRITE_V) mv = fabsf(__bfloat162float(v0[int64_t(tkn) * ts + kh * dim + d]));
    for (int o = 16; o; o >>= 1) {
        mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, o));
        if constexpr (WRITE_V) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
    }
    const __half hk = __float2half_rn(mk / 127.f);
    const float sk = __half2float(hk);
    const int64_t o = (int64_t(pos) * kvheads + kh) * dim + d;
    kc[o] = int8_t(sk > 0.f ? max(-127, min(127, __float2int_rn(kf / sk))) : 0);
    if (lane == 0) {
        const int64_t si = (int64_t(pos) * kvheads + kh) * (dim / 32) + d / 32;
        ksc[si] = hk;
        if constexpr (WRITE_V) {
            const __half hv = __float2half_rn(mv / 127.f);
            vsc[si] = hv;
        }
    }
    if constexpr (WRITE_V) {
        const float vf = __bfloat162float(v0[int64_t(tkn) * ts + kh * dim + d]);
        const __half hv = __float2half_rn(mv / 127.f);
        const float sv = __half2float(hv);
        vc[o] = int8_t(sv > 0.f ? max(-127, min(127, __float2int_rn(vf / sv))) : 0);
    }
}

static __device__ __constant__ float turbo3_v_s1[128] = {
    -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
    -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
    -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
    -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};
static __device__ __constant__ float turbo3_v_s2[128] = {
    1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
    1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
    1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
    1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};
static __device__ __constant__ float turbo3_v_centroids[8] = {
    -0.190207f, -0.118786f, -0.066822f, -0.021663f, 0.021663f, 0.066822f, 0.118786f, 0.190207f
};

static __device__ __constant__ int turbo4_k_mag[8] = {6, 18, 31, 44, 58, 75, 96, 127};
static __device__ __constant__ float tq3_0_signs[32] = {
    1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1};
static __device__ __constant__ float tq3_0_cent[8] = {-1.996684f, -1.291398f, -0.740341f, -0.247508f,
                                                      0.230106f,  0.725222f,  1.277503f,  1.988943f};
static __device__ __constant__ float tq3_0_bound[7] = {-1.644041f, -1.015870f, -0.493924f, -0.008701f,
                                                       0.477664f,  1.001362f,  1.633223f};

// Quality experiments: quantise -> dequantise K or V rows in place (BF16) with a KV-cache format, so its accuracy can
// be measured through the unchanged BF16 attention. mode 1 = Turbo3 (128, corrected norm, 8 levels), 2 = Turbo4
// (128, corrected norm, int8 16 levels), 3 = llama.cpp-tq3 TQ3_0 (32, fp16 RMS scale, 32-point RHT, 8 levels).
// Grid (kvheads * (dim / B), n), B threads (B = 128 for modes 1-2, 32 for mode 3).
template <int B>
__global__ void kv_fakequant_k(__nv_bfloat16 * x0, int ts, int kvheads, int dim, int mode) {
    const int d = threadIdx.x, blk = blockIdx.x % (dim / B), kh = blockIdx.x / (dim / B), tkn = blockIdx.y;
    __nv_bfloat16 * x = x0 + int64_t(tkn) * ts + kh * dim + blk * B;
    __shared__ float v[B], red[B];
    const float in = __bfloat162float(x[d]);
    red[d] = in * in;
    __syncthreads();
    for (int o = B / 2; o; o >>= 1) {
        if (d < o) red[d] += red[d + o];
        __syncthreads();
    }
    const float ss = red[0];
    __syncthreads();
    auto wht = [&]() {
        for (int h = 1; h < B; h <<= 1) {
            __syncthreads();
            const int group = (d / (2 * h)) * (2 * h), l = d % (2 * h);
            if (l < h) {
                const float a = v[group + l], b = v[group + l + h];
                v[group + l] = a + b;
                v[group + l + h] = a - b;
            }
        }
        __syncthreads();
    };
    const float rs = rsqrtf(float(B));
    float out;
    if (mode == 3) {
        float rms = sqrtf(ss / B);
        if (rms < 1e-10f) rms = 1.f;
        rms = __half2float(__float2half_rn(rms));
        v[d] = in / rms * tq3_0_signs[d % 32];
        wht();
        const float r = v[d] * rs;
        int idx = 0;
        for (int b = 0; b < 7; ++b) idx = r > tq3_0_bound[b] ? b + 1 : idx;
        __syncthreads();
        v[d] = tq3_0_cent[idx];
        wht();
        out = v[d] * rs * tq3_0_signs[d % 32] * rms;
    } else {
        const float norm = sqrtf(ss);
        v[d] = (norm > 1e-10f ? in / norm : 0.f) * turbo3_v_s1[d];
        wht();
        const float r = v[d] * rs * turbo3_v_s2[d], a = fabsf(r);
        float q;
        if (mode == 1) {
            int idx = 0;
            idx = (r >= -0.154496f) + (r >= -0.092804f) + (r >= -0.044243f) + (r >= 0.f) + (r >= 0.044243f) +
                  (r >= 0.092804f) + (r >= 0.154496f);
            q = turbo3_v_centroids[idx];
        } else {
            const int rank = (a >= 0.022824f) + (a >= 0.046174f) + (a >= 0.070671f) + (a >= 0.097164f) +
                             (a >= 0.127026f) + (a >= 0.162947f) + (a >= 0.212203f);
            q = (r < 0.f ? -1.f : 1.f) * float(turbo4_k_mag[rank]) * (0.241529f / 127.f);
        }
        __syncthreads();
        red[d] = q * q;
        __syncthreads();
        for (int o = B / 2; o; o >>= 1) {
            if (d < o) red[d] += red[d + o];
            __syncthreads();
        }
        const float recon = sqrtf(red[0]);
        v[d] = q * turbo3_v_s2[d];
        wht();
        out = v[d] * rs * turbo3_v_s1[d] * (recon > 1e-10f ? norm / recon : 0.f);
    }
    x[d] = __float2bfloat16_rn(out);
}


// Grid (kvheads * (dim / 128), n), 128 threads per 128-value half of a K head vector.
// VL = false: K layout (int8 MMA operand words); VL = true: V layout (per 32-dim chunk c, 16-bit field l = 0..7 in
// word 4c + l / 2, half l % 2, holds the nibbles of dims 32c + 8j + l, j = 0..3: one PV fragment lane's values).
template <bool VL>
__global__ void cache_write_multi_turbo4_k_k(const __nv_bfloat16 * k0, int ts, tqllm_cuda::Turbo4K256 * kc,
                                             const int * dpos0, int kvheads, int dim) {
    const int d = threadIdx.x, sub = blockIdx.x % (dim / 128), kh = blockIdx.x / (dim / 128), tkn = blockIdx.y;
    const int pos = *dpos0 + tkn;
    __shared__ float x[128], scratch[128];
    __shared__ uint8_t codes[128];
    const float value = __bfloat162float(k0[int64_t(tkn) * ts + kh * dim + sub * 128 + d]);
    x[d] = value;
    scratch[d] = value * value;
    __syncthreads();
    for (int offset = 64; offset; offset >>= 1) {
        if (d < offset) scratch[d] += scratch[d + offset];
        __syncthreads();
    }
    const float norm = sqrtf(scratch[0]);
    x[d] = (norm > 1e-10f ? x[d] / norm : 0.f) * turbo3_v_s1[d];
    for (int h = 1; h < 128; h <<= 1) {
        __syncthreads();
        const int group = (d / (2 * h)) * (2 * h), lane = d % (2 * h);
        if (lane < h) {
            const float a = x[group + lane], b = x[group + lane + h];
            x[group + lane] = a + b;
            x[group + lane + h] = a - b;
        }
    }
    __syncthreads();
    const float r = x[d] * (0.08838834764831845f * turbo3_v_s2[d]), a = fabsf(r);
    const int rank = (a >= 0.022824f) + (a >= 0.046174f) + (a >= 0.070671f) + (a >= 0.097164f) + (a >= 0.127026f) +
                     (a >= 0.162947f) + (a >= 0.212203f);
    codes[d] = uint8_t(((r < 0.f) << 3) | rank);
    const float lv = float(turbo4_k_mag[rank]) * (0.241529f / 127.f);
    __syncthreads();
    scratch[d] = lv * lv;
    __syncthreads();
    for (int offset = 64; offset; offset >>= 1) {
        if (d < offset) scratch[d] += scratch[d + offset];
        __syncthreads();
    }
    tqllm_cuda::Turbo4K256 * rec = kc + int64_t(pos) * kvheads + kh;
    if (d < 16) {  // words 16 sub .. 16 sub + 15
        const int kbl = d / 4, tg = d % 4;
        uint32_t word = 0;
        for (int p = 0; p < 8; ++p) {
            const int o = VL ? 8 * (p % 4) + 2 * tg + p / 4 : (p < 4 ? 4 * tg + p : 16 + 4 * tg + (p - 4));
            word |= uint32_t(codes[kbl * 32 + o]) << (4 * p);
        }
        rec->w[16 * sub + d] = word;
    }
    if (d == 0) {
        const float recon = sqrtf(scratch[0]);
        rec->scale[sub] = __float2half_rn(recon > 1e-10f ? norm / recon * (0.241529f / 127.f) : 0.f);
    }
}

// Grid (kvheads * (dim / 128), n), 128 threads per vector.
__global__ void cache_write_multi_turbo3_v_k(const __nv_bfloat16 * v0, int ts, tqllm_cuda::Turbo3V256 * vc,
                                             const int * dpos0, int kvheads, int dim) {
    const int d = threadIdx.x, sub = blockIdx.x % (dim / 128), kh = blockIdx.x / (dim / 128), tkn = blockIdx.y;
    const int pos = *dpos0 + tkn;
    const int64_t input = int64_t(tkn) * ts + kh * dim + sub * 128;
    __shared__ float x[128];
    __shared__ float scratch[128];
    __shared__ uint8_t indices[128];
    const float value = __bfloat162float(v0[input + d]);
    x[d] = value;
    scratch[d] = value * value;
    __syncthreads();
    for (int offset = 64; offset; offset >>= 1) {
        if (d < offset) scratch[d] += scratch[d + offset];
        __syncthreads();
    }
    const float norm = sqrtf(scratch[0]);
    x[d] = (norm > 1e-10f ? x[d] / norm : 0.f) * turbo3_v_s1[d];
    for (int h = 1; h < 128; h <<= 1) {
        __syncthreads();
        const int group = (d / (2 * h)) * (2 * h), lane = d % (2 * h);
        if (lane < h) {
            const float a = x[group + lane], b = x[group + lane + h];
            x[group + lane] = a + b;
            x[group + lane + h] = a - b;
        }
    }
    __syncthreads();
    const float rotated = x[d] * (0.08838834764831845f * turbo3_v_s2[d]);
    uint8_t idx = 0;
    if (rotated >= -0.154496f) idx = 1;
    if (rotated >= -0.092804f) idx = 2;
    if (rotated >= -0.044243f) idx = 3;
    if (rotated >= 0.f) idx = 4;
    if (rotated >= 0.044243f) idx = 5;
    if (rotated >= 0.092804f) idx = 6;
    if (rotated >= 0.154496f) idx = 7;
    indices[d] = idx;
    scratch[d] = turbo3_v_centroids[idx] * turbo3_v_centroids[idx];
    __syncthreads();
    for (int offset = 64; offset; offset >>= 1) {
        if (d < offset) scratch[d] += scratch[d + offset];
        __syncthreads();
    }
    tqllm_cuda::Turbo3V256 * rec = vc + int64_t(pos) * kvheads + kh;
    __syncthreads();
    if (d < 12) {  // words 12 sub .. 12 sub + 11 hold chunks 4 sub .. 4 sub + 3 (this 128-value half)
        uint32_t word = 0;
        for (int b = 0; b < 32; ++b) {
            const int bit = d * 32 + b, cl = bit / 96, bb = bit % 96;
            const int l = bb / 12, j = (bb % 12) / 3, i = indices[cl * 32 + 8 * j + l];
            const uint32_t pos = i >= 4, code = (pos << 2) | (pos ? i - 4 : 3 - i);
            word |= ((code >> (bb % 3)) & 1u) << b;
        }
        rec->w[12 * sub + d] = word;
    }
    if (d == 0) {
        const float recon_norm = sqrtf(scratch[0]);
        rec->norm[sub] = __float2half_rn(recon_norm > 1e-10f ? norm / recon_norm : norm);
    }
}

} // namespace

namespace tqllm_cuda {

void cache_write_multi(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, __nv_bfloat16 * kc,
                       __nv_bfloat16 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t s, int ring) {
    const int width = kvheads * dim;
    cache_write_multi_k<<<dim3((width + 255) / 256, n), 256, 0, s>>>(k0, v0, ts, kc, vc, dpos0, width, ring);
}

void cache_write_multi_q8(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, int8_t * kc, int8_t * vc,
                          __half * ksc, __half * vsc, const int * dpos0, int kvheads, int dim, cudaStream_t s) {
    cache_write_multi_q8_k<true><<<dim3(kvheads, n), dim, 0, s>>>(k0, v0, ts, kc, vc, ksc, vsc, dpos0, kvheads, dim);
}

void cache_write_multi_q8_turbo3v(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, int8_t * kc,
                                  __half * ksc, Turbo3V256 * vc, const int * dpos0, int kvheads, int dim,
                                  cudaStream_t s) {
    if (dim % 128) throw std::invalid_argument("cache_write_multi_q8_turbo3v: dim must be divisible by 128");
    cache_write_multi_q8_k<false><<<dim3(kvheads, n), dim, 0, s>>>(k0, nullptr, ts, kc, nullptr, ksc, nullptr, dpos0,
                                                                   kvheads, dim);
    cache_write_multi_turbo3_v_k<<<dim3(kvheads * (dim / 128), n), 128, 0, s>>>(v0, ts, vc, dpos0, kvheads, dim);
}

void cache_write_multi_t4k_turbo3v(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, Turbo4K256 * kc,
                                   Turbo3V256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t s) {
    if (dim != 256) throw std::invalid_argument("cache_write_multi_t4k_turbo3v: head_dim must be 256");
    cache_write_multi_turbo4_k_k<false><<<dim3(kvheads * (dim / 128), n), 128, 0, s>>>(k0, ts, kc, dpos0, kvheads, dim);
    cache_write_multi_turbo3_v_k<<<dim3(kvheads * (dim / 128), n), 128, 0, s>>>(v0, ts, vc, dpos0, kvheads, dim);
}

void kv_fakequant(__nv_bfloat16 * x, int ts, int n, int kvheads, int dim, int mode, cudaStream_t s) {
    if (mode == 3) kv_fakequant_k<32><<<dim3(kvheads * (dim / 32), n), 32, 0, s>>>(x, ts, kvheads, dim, mode);
    else if (mode == 1 || mode == 2) kv_fakequant_k<128><<<dim3(kvheads * (dim / 128), n), 128, 0, s>>>(x, ts, kvheads, dim, mode);
}

void cache_write_multi_t4kv(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, Turbo4K256 * kc,
                            Turbo4K256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t s) {
    if (dim != 256) throw std::invalid_argument("cache_write_multi_t4kv: head_dim must be 256");
    cache_write_multi_turbo4_k_k<false><<<dim3(kvheads * (dim / 128), n), 128, 0, s>>>(k0, ts, kc, dpos0, kvheads, dim);
    cache_write_multi_turbo4_k_k<true><<<dim3(kvheads * (dim / 128), n), 128, 0, s>>>(v0, ts, vc, dpos0, kvheads, dim);
}

} // namespace tqllm_cuda
