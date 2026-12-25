#include "vision_kernels.cuh"

#include "common.cuh"
#include "device_caps.hpp"

#include <cmath>
#include <cstring>

namespace tqllm_cuda {
namespace {

__device__ __forceinline__ float block_sum(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : 0.f;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

__device__ __forceinline__ float block_max(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : -INFINITY;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

__device__ __forceinline__ float vis_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float vis_to_f32(__half x) { return __half2float(x); }

template <class T>
__device__ __forceinline__ T vis_from_f32(float x);

template <>
__device__ __forceinline__ float vis_from_f32<float>(float x) { return x; }

template <>
__device__ __forceinline__ __nv_bfloat16 vis_from_f32<__nv_bfloat16>(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __float2bfloat16_rn(x);
#else
    uint32_t u = __float_as_uint(x);
    uint16_t bits;
    if ((u & 0x7F800000u) == 0x7F800000u) {
        bits = uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    } else {
        u += 0x7FFFu + ((u >> 16) & 1u);
        bits = uint16_t(u >> 16);
    }
    __nv_bfloat16_raw r{bits};
    return __nv_bfloat16(r);
#endif
}

template <>
__device__ __forceinline__ __half vis_from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <class T>
__device__ __forceinline__ uint32_t vis_pack2(float a, float b);

template <>
__device__ __forceinline__ uint32_t vis_pack2<__nv_bfloat16>(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
#else
    const __nv_bfloat16_raw r0 = vis_from_f32<__nv_bfloat16>(a);
    const __nv_bfloat16_raw r1 = vis_from_f32<__nv_bfloat16>(b);
    return uint32_t(r0.x) | (uint32_t(r1.x) << 16);
#endif
}

template <>
__device__ __forceinline__ uint32_t vis_pack2<__half>(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

template <class T>
__device__ __forceinline__ void vis_unpack2(uint32_t p, float & a, float & b);

template <>
__device__ __forceinline__ void vis_unpack2<__nv_bfloat16>(uint32_t p, float & a, float & b) {
    const __nv_bfloat16_raw r0{uint16_t(p & 0xFFFFu)}, r1{uint16_t(p >> 16)};
    a = __bfloat162float(__nv_bfloat16(r0));
    b = __bfloat162float(__nv_bfloat16(r1));
}

template <>
__device__ __forceinline__ void vis_unpack2<__half>(uint32_t p, float & a, float & b) {
    const __half_raw r0{uint16_t(p & 0xFFFFu)}, r1{uint16_t(p >> 16)};
    a = __half2float(__half(r0));
    b = __half2float(__half(r1));
}

__global__ void layer_norm_k(const float * x, const float * w, const float * b, float * y, int d, float eps) {
    __shared__ float sh[32];
    const float * xr = x + int64_t(blockIdx.x) * d;
    float * yr = y + int64_t(blockIdx.x) * d;
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, sh) / d;
    float v = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = rsqrtf(block_sum(v, sh) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

template <class T>
__global__ void rms_norm_t_k(const float * x, const float * w, T * y, int d, float eps) {
    __shared__ float sh[32];
    const float * xr = x + int64_t(blockIdx.x) * d;
    T * yr = y + int64_t(blockIdx.x) * d;
    float v = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(v, sh) / float(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) yr[i] = vis_from_f32<T>(xr[i] * inv * (w ? w[i] : 1.0f));
}

__global__ void gather_rows_k(const float * src, const int * idx, float * dst, int d) {
    const int row = int(blockIdx.x);
    const int srow = idx[row];
    const float * s = src + int64_t(srow) * d;
    float * y = dst + int64_t(row) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) y[i] = s[i];
}

__global__ void bias_k(float * y, const float * b, int64_t n, int d, bool gelu) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = b ? (y[i] + b[i % d]) : y[i];
    if (gelu) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * v * (1.f + 0.044715f * v * v)));
    y[i] = v;
}

__global__ void bias_gelu_erf_k(float * y, const float * b, int64_t n, int d) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = b ? (y[i] + b[i % d]) : y[i];
    y[i] = 0.5f * v * (1.f + erff(v * 0.7071067811865475244f));
}

__global__ void swiglu_k(const float * gate, const float * up, float * out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.f + expf(-g))) * up[i];
}

__global__ void add_k(float * y, const float * x, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

template <class T>
__global__ void f32_to_16_k(const float * x, T * y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = vis_from_f32<T>(x[i]);
}

template <class T>
__global__ void unfold_merge_t_k(const float * x, T * out, int ph, int pw, int d, int merge, int nx) {
    const int g = int(blockIdx.x);
    const int gy = g / nx, gx = g % nx;
    const int m2 = merge * merge;
    const int out_w = d * m2;
    T * dst = out + int64_t(g) * out_w;
    for (int col = threadIdx.x; col < out_w; col += blockDim.x) {
        const int c = col / m2;
        const int rem = col % m2;
        const int dy = rem / merge;
        const int dx = rem % merge;
        const int py = gy * merge + dy;
        const int px = gx * merge + dx;
        dst[col] = vis_from_f32<T>((py < ph && px < pw) ? x[(int64_t(py) * pw + px) * d + c] : 0.f);
    }
}

__global__ void assemble_ds41_k(const float * grid, const float * img_start, const float * image_newline,
                                const float * img_end, float * out, int nx, int ny, int proj) {
    const int row = int(blockIdx.x);
    const int n_out = ny * (nx + 1) + 2;
    const float * src = nullptr;
    if (row == 0) {
        src = img_start;
    } else if (row == n_out - 1) {
        src = img_end;
    } else {
        const int body = row - 1;
        const int gy = body / (nx + 1);
        const int gx = body % (nx + 1);
        src = (gx == nx) ? image_newline : (grid + int64_t(gy * nx + gx) * proj);
    }
    float * dst = out + int64_t(row) * proj;
    for (int i = threadIdx.x; i < proj; i += blockDim.x) dst[i] = src[i];
}

__global__ void assemble_pixtral_k(const float * grid, const float * img_break, const float * img_end,
                                   float * out, int nx, int ny, int proj) {
    const int row = int(blockIdx.x);
    const int gy = row / (nx + 1);
    const int gx = row % (nx + 1);
    const float * src = (gx < nx) ? (grid + int64_t(gy * nx + gx) * proj)
                                  : ((gy + 1 < ny) ? img_break : img_end);
    float * dst = out + int64_t(row) * proj;
    for (int i = threadIdx.x; i < proj; i += blockDim.x) dst[i] = src[i];
}

// one block per row, one thread per (head, pair) of q and of k
__global__ void rope_k(float * qkv, const int * pos, int heads, int hd, int ld, float base) {
    const int r = blockIdx.x, half = hd / 2, quarter = hd / 4;
    float * row = qkv + int64_t(r) * ld;
    for (int t = threadIdx.x; t < 2 * heads * half; t += blockDim.x) {
        const int m = t / (heads * half), h = (t / half) % heads, j = t % half;  // m: 0 = q, 1 = k
        const float p = float(pos[2 * r + (j < quarter ? 0 : 1)]);
        const int e = j < quarter ? j : j - quarter;
        const float theta = p * powf(base, -2.f * float(e) / float(half));
        float s, c;
        sincosf(theta, &s, &c);
        float * v = row + m * heads * hd + h * hd;
        const float x0 = v[j], x1 = v[j + half];
        v[j] = x0 * c - x1 * s;
        v[j + half] = x0 * s + x1 * c;
    }
}

__global__ void softmax_k(float * s, int cols) {
    __shared__ float sh[32];
    float * r = s + int64_t(blockIdx.x) * cols;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, r[i]);
    m = block_max(m, sh);
    float z = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float e = __expf(r[i] - m);
        r[i] = e;
        z += e;
    }
    const float inv = 1.f / block_sum(z, sh);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) r[i] *= inv;
}

__global__ void scatter_k(__nv_bfloat16 * x, const int * tab, const __nv_bfloat16 * img, int h) {
    const int src = tab[4 * blockIdx.x];
    if (src < 0) return;
    for (int i = threadIdx.x; i < h; i += blockDim.x) x[int64_t(blockIdx.x) * h + i] = img[int64_t(src) * h + i];
}

unsigned blocks(int64_t n) { return unsigned((n + 255) / 256); }

__device__ __forceinline__ float vis_silu_mul(float g, float u) {
    return __fdividef(g, 1.f + __expf(-g)) * u;
}

template <class T>
__global__ void swiglu_16_k(T * __restrict__ gate, const T * __restrict__ up, int64_t n, bool aligned16) {
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (aligned16) {
        const int64_t base = tid * 8;
        if (base >= n) return;
        if (base + 8 <= n) {
            const uint4 gv = *reinterpret_cast<const uint4 *>(gate + base);
            const uint4 uv = *reinterpret_cast<const uint4 *>(up + base);
            const uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
            const uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
            uint32_t oa[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float g0, g1, u0, u1;
                vis_unpack2<T>(ga[k], g0, g1);
                vis_unpack2<T>(ua[k], u0, u1);
                oa[k] = vis_pack2<T>(vis_silu_mul(g0, u0), vis_silu_mul(g1, u1));
            }
            *reinterpret_cast<uint4 *>(gate + base) = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            return;
        }
        for (int64_t i = base; i < n; ++i) {
            gate[i] = vis_from_f32<T>(vis_silu_mul(vis_to_f32(gate[i]), vis_to_f32(up[i])));
        }
        return;
    }
    if (tid >= n) return;
    gate[tid] = vis_from_f32<T>(vis_silu_mul(vis_to_f32(gate[tid]), vis_to_f32(up[tid])));
}

// Compute each row's (cos, sin) table once in SMEM (half <= 256) and reuse across all 2 * heads Q/K heads
// with 32-bit paired loads/stores, eliminating 32x redundant powf+sincosf per row.
template <class T>
__global__ void rope_pixtral_16_k(T * __restrict__ qkv, const int * __restrict__ pos,
                                  int heads, int hd, int ld, float neg_log2_base_over_hd, bool aligned4) {
    __shared__ float sh_c[256];
    __shared__ float sh_s[256];
    const int r = int(blockIdx.x), half = hd / 2, quarter = hd / 4;
    const float py = float(pos[2 * r]);
    const float px = float(pos[2 * r + 1]);
    const bool use_sh = (half <= 256);
    if (use_sh) {
        for (int j = int(threadIdx.x); j < half; j += int(blockDim.x)) {
            const bool is_h = (j < quarter);
            const int e = is_h ? j : (j - quarter);
            const float exp_num = is_h ? float(4 * e) : float(4 * e + 2);
            const float theta = (is_h ? py : px) * exp2f(exp_num * neg_log2_base_over_hd);
            float s, c;
            __sincosf(theta, &s, &c);
            sh_c[j] = c;
            sh_s[j] = s;
        }
        __syncthreads();
    }
    T * row = qkv + int64_t(r) * ld;
    const int total = 2 * heads * half;
    for (int t = int(threadIdx.x); t < total; t += int(blockDim.x)) {
        const int m = t / (heads * half), h = (t / half) % heads, j = t % half;
        float c, s;
        if (use_sh) {
            c = sh_c[j];
            s = sh_s[j];
        } else {
            const bool is_h = (j < quarter);
            const int e = is_h ? j : (j - quarter);
            const float exp_num = is_h ? float(4 * e) : float(4 * e + 2);
            const float theta = (is_h ? py : px) * exp2f(exp_num * neg_log2_base_over_hd);
            __sincosf(theta, &s, &c);
        }
        T * v = row + (m * heads + h) * hd + 2 * j;
        if (aligned4) {
            float x0, x1;
            vis_unpack2<T>(*reinterpret_cast<const uint32_t *>(v), x0, x1);
            *reinterpret_cast<uint32_t *>(v) = vis_pack2<T>(x0 * c - x1 * s, x0 * s + x1 * c);
        } else {
            const float x0 = vis_to_f32(v[0]), x1 = vis_to_f32(v[1]);
            v[0] = vis_from_f32<T>(x0 * c - x1 * s);
            v[1] = vis_from_f32<T>(x0 * s + x1 * c);
        }
    }
}

// Fast BF16 Tensor Core (mma.m16n8k16) bidirectional FlashAttention-2 for hd == 128 on sm_80+.
// 4 warps (128 threads) per CTA, 32 KiB 3-bit XOR-swizzled SMEM (zero bank conflicts on cp.async & ldmatrix ->
// 3 CTAs/SM on sm_86/89/120), Br = 64 query rows (16/warp), Bc = 32 K/V rows/tile, exp2f(fmaf) online softmax.
__global__ void __launch_bounds__(128, 3)
flash_attn_bf16_128_k(const __nv_bfloat16 * __restrict__ qkv, __nv_bfloat16 * __restrict__ out,
                      int N, int heads, float scale) {
#if !TQLLM_SM70_PATH
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int D = 128;

    __shared__ __align__(16) __nv_bfloat16 sQ[Br][D];
    __shared__ __align__(16) __nv_bfloat16 sK[Bc][D];
    __shared__ __align__(16) __nv_bfloat16 sV[Bc][D];

    const int q_block = int(blockIdx.x) * Br;
    const int h = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;    // 0..7
    const int tid4 = lane & 3;    // 0..3
    const int64_t ld = int64_t(3) * int64_t(heads) * D;
    const int64_t ld_o = int64_t(heads) * D;
    const float scale_log2e = scale * 1.4426950408889634f;

    const int load_r = tid >> 4;        // 0..7 (8 rows loaded in parallel per step)
    const int load_c = (tid & 15) * 8;  // 0, 8, ..., 120 (8 BF16 = 16 B)

    // Preload Q tile [Br, 128] once into XOR-swizzled SMEM via cp.async (zero-fills OOB rows).
#pragma unroll
    for (int r = 0; r < Br; r += 8) {
        const int row = r + load_r;
        const int gr = q_block + row;
        const int safe_gr = (gr < N) ? gr : 0;
        const int swz_c = load_c ^ ((row & 7) << 3);
        tqllm_dev::cp_async_cg16(&sQ[row][swz_c], qkv + int64_t(safe_gr) * ld + h * D + load_c, gr < N ? 16 : 0);
    }

    float O[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        O[dt][0] = 0.f; O[dt][1] = 0.f; O[dt][2] = 0.f; O[dt][3] = 0.f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    const int q_warp_row = warp * 16;
    for (int kv0 = 0; kv0 < N; kv0 += Bc) {
        // Load K and V tiles [Bc, 128] into XOR-swizzled SMEM via branchless cp.async.
#pragma unroll
        for (int r = 0; r < Bc; r += 8) {
            const int row = r + load_r;
            const int gk = kv0 + row;
            const int safe_gk = (gk < N) ? gk : 0;
            const int swz_c = load_c ^ ((row & 7) << 3);
            const int src_b = (gk < N) ? 16 : 0;
            const __nv_bfloat16 * base = qkv + int64_t(safe_gk) * ld;
            tqllm_dev::cp_async_cg16(&sK[row][swz_c], base + (heads + h) * D + load_c, src_b);
            tqllm_dev::cp_async_cg16(&sV[row][swz_c], base + (2 * heads + h) * D + load_c, src_b);
        }
        tqllm_dev::cp_async_commit();
        tqllm_dev::cp_async_wait_all();
        __syncthreads();

        // S = Q @ K^T [16, 32] in FP32 registers (4 m16n8 tiles)
        float S[4][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < D; k0 += 16) {
            uint32_t qa[4];
            const int qr = q_warp_row + (lane & 15);
            const int qc = (k0 + ((lane >> 4) & 1) * 8) ^ ((qr & 7) << 3);
            tqllm_dev::ldsm<4, false>(qa, &sQ[qr][qc]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t kb[2];
                const int kr = nt * 8 + (lane & 7);
                const int kc = (k0 + ((lane >> 3) & 1) * 8) ^ ((kr & 7) << 3);
                tqllm_dev::ldsm<2, false>(kb, &sK[kr][kc]);
                tqllm_dev::mma_bf16(S[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            }
        }

        // Unscaled tile row maxima (scale > 0); only tail tile masks OOB columns (kv >= N).
        const bool full_tile = (kv0 + Bc <= N);
        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (full_tile) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                tm0 = fmaxf(tm0, fmaxf(S[nt][0], S[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(S[nt][2], S[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = kv0 + nt * 8 + tid4 * 2;
                const int c1 = c0 + 1;
                if (c0 >= N) { S[nt][0] = -INFINITY; S[nt][2] = -INFINITY; }
                if (c1 >= N) { S[nt][1] = -INFINITY; S[nt][3] = -INFINITY; }
                tm0 = fmaxf(tm0, fmaxf(S[nt][0], S[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(S[nt][2], S[nt][3]));
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float new_m0 = fmaxf(m0, tm0);
        const float new_m1 = fmaxf(m1, tm1);
        const float alpha0 = (m0 == -INFINITY) ? 0.f : exp2f((m0 - new_m0) * scale_log2e);
        const float alpha1 = (m1 == -INFINITY) ? 0.f : exp2f((m1 - new_m1) * scale_log2e);

        if (kv0 > 0) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                O[dt][0] *= alpha0;
                O[dt][1] *= alpha0;
                O[dt][2] *= alpha1;
                O[dt][3] *= alpha1;
            }
        }

        const float new_m0_s = new_m0 * scale_log2e;
        const float new_m1_s = new_m1 * scale_log2e;
        float tl0 = 0.f, tl1 = 0.f;
        if (full_tile) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = exp2f(fmaf(S[nt][0], scale_log2e, -new_m0_s));
                S[nt][1] = exp2f(fmaf(S[nt][1], scale_log2e, -new_m0_s));
                S[nt][2] = exp2f(fmaf(S[nt][2], scale_log2e, -new_m1_s));
                S[nt][3] = exp2f(fmaf(S[nt][3], scale_log2e, -new_m1_s));
                tl0 += S[nt][0] + S[nt][1];
                tl1 += S[nt][2] + S[nt][3];
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = (S[nt][0] == -INFINITY) ? 0.f : exp2f(fmaf(S[nt][0], scale_log2e, -new_m0_s));
                S[nt][1] = (S[nt][1] == -INFINITY) ? 0.f : exp2f(fmaf(S[nt][1], scale_log2e, -new_m0_s));
                S[nt][2] = (S[nt][2] == -INFINITY) ? 0.f : exp2f(fmaf(S[nt][2], scale_log2e, -new_m1_s));
                S[nt][3] = (S[nt][3] == -INFINITY) ? 0.f : exp2f(fmaf(S[nt][3], scale_log2e, -new_m1_s));
                tl0 += S[nt][0] + S[nt][1];
                tl1 += S[nt][2] + S[nt][3];
            }
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l0 = l0 * alpha0 + tl0;
        l1 = l1 * alpha1 + tl1;
        m0 = new_m0;
        m1 = new_m1;

        // O += P @ V [16, 128] (2 k16 steps across Bc = 32; P registers already match A fragment layout)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t pa0 = vis_pack2<__nv_bfloat16>(S[2 * ks + 0][0], S[2 * ks + 0][1]);
            const uint32_t pa1 = vis_pack2<__nv_bfloat16>(S[2 * ks + 0][2], S[2 * ks + 0][3]);
            const uint32_t pa2 = vis_pack2<__nv_bfloat16>(S[2 * ks + 1][0], S[2 * ks + 1][1]);
            const uint32_t pa3 = vis_pack2<__nv_bfloat16>(S[2 * ks + 1][2], S[2 * ks + 1][3]);
            const int vr = ks * 16 + (lane & 15);
            const int vr_swz = (vr & 7) << 3;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb[2];
                tqllm_dev::ldsm<2, true>(vb, &sV[vr][(dt * 8) ^ vr_swz]);
                tqllm_dev::mma_bf16(O[dt], pa0, pa1, pa2, pa3, vb[0], vb[1]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    const float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    const int gr0 = q_block + q_warp_row + gid;
    const int gr1 = gr0 + 8;
    if (gr0 < N) {
        __nv_bfloat16 * dst0 = out + int64_t(gr0) * ld_o + h * D;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            *reinterpret_cast<uint32_t *>(dst0 + dt * 8 + tid4 * 2) =
                vis_pack2<__nv_bfloat16>(O[dt][0] * inv0, O[dt][1] * inv0);
        }
    }
    if (gr1 < N) {
        __nv_bfloat16 * dst1 = out + int64_t(gr1) * ld_o + h * D;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            *reinterpret_cast<uint32_t *>(dst1 + dt * 8 + tid4 * 2) =
                vis_pack2<__nv_bfloat16>(O[dt][2] * inv1, O[dt][3] * inv1);
        }
    }
#else
    (void)qkv; (void)out; (void)N; (void)heads; (void)scale;
    tqllm_dev::sm70::no_tensor_mma();
#endif
}

// Portable warp-per-query bidirectional online-softmax FlashAttention for any hd > 0 and BF16/FP16 (Volta+ safe).
template <class T>
__global__ void flash_attn_generic_k(const T * __restrict__ qkv, T * __restrict__ out,
                                     int N, int heads, int hd, float scale) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qr = int(blockIdx.x) * 4 + warp;
    const int h = int(blockIdx.y);
    if (qr >= N) return;

    const int64_t ld = int64_t(3) * int64_t(heads) * hd;
    const int64_t ld_o = int64_t(heads) * hd;
    const T * q_ptr = qkv + int64_t(qr) * ld + int64_t(h) * hd;
    T * o_ptr = out + int64_t(qr) * ld_o + int64_t(h) * hd;

    if (hd <= 256) {
        float q_r[8] = {}, o_r[8] = {};
        const int nc = (hd + 31) >> 5;
        for (int c = 0; c < nc; ++c) {
            const int d = c * 32 + lane;
            if (d < hd) q_r[c] = vis_to_f32(q_ptr[d]);
        }
        float m = -INFINITY, l = 0.f;
        for (int kv = 0; kv < N; ++kv) {
            const T * base = qkv + int64_t(kv) * ld;
            const T * k_ptr = base + int64_t(heads + h) * hd;
            const T * v_ptr = base + int64_t(2 * heads + h) * hd;
            float dot = 0.f;
            for (int c = 0; c < nc; ++c) {
                const int d = c * 32 + lane;
                if (d < hd) dot += q_r[c] * vis_to_f32(k_ptr[d]);
            }
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float s = dot * scale;
            const float new_m = fmaxf(m, s);
            const float alpha = (m == -INFINITY) ? 0.f : __expf(m - new_m);
            const float p = (s == -INFINITY) ? 0.f : __expf(s - new_m);
            for (int c = 0; c < nc; ++c) {
                const int d = c * 32 + lane;
                o_r[c] = o_r[c] * alpha + (d < hd ? p * vis_to_f32(v_ptr[d]) : 0.f);
            }
            l = l * alpha + p;
            m = new_m;
        }
        const float inv = (l > 0.f) ? (1.f / l) : 0.f;
        for (int c = 0; c < nc; ++c) {
            const int d = c * 32 + lane;
            if (d < hd) o_ptr[d] = vis_from_f32<T>(o_r[c] * inv);
        }
        return;
    }

    // Rare hd > 256 fallback: two-pass online softmax over 256-dim chunks
    float m = -INFINITY, l = 0.f;
    for (int kv = 0; kv < N; ++kv) {
        const T * k_ptr = qkv + int64_t(kv) * ld + int64_t(heads + h) * hd;
        float dot = 0.f;
        for (int d = lane; d < hd; d += 32) dot += vis_to_f32(q_ptr[d]) * vis_to_f32(k_ptr[d]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float s = dot * scale;
        const float new_m = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.f : __expf(m - new_m);
        l = l * alpha + ((s == -INFINITY) ? 0.f : __expf(s - new_m));
        m = new_m;
    }
    const float inv = (l > 0.f) ? (1.f / l) : 0.f;
    for (int d0 = 0; d0 < hd; d0 += 256) {
        float acc[8] = {};
        const int nc = min(8, (hd - d0 + 31) >> 5);
        for (int kv = 0; kv < N; ++kv) {
            const T * base = qkv + int64_t(kv) * ld;
            const T * k_ptr = base + int64_t(heads + h) * hd;
            const T * v_ptr = base + int64_t(2 * heads + h) * hd;
            float dot = 0.f;
            for (int d = lane; d < hd; d += 32) dot += vis_to_f32(q_ptr[d]) * vis_to_f32(k_ptr[d]);
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float s = dot * scale;
            const float p = (s == -INFINITY) ? 0.f : (__expf(s - m) * inv);
            for (int c = 0; c < nc; ++c) {
                const int d = d0 + c * 32 + lane;
                if (d < hd) acc[c] += p * vis_to_f32(v_ptr[d]);
            }
        }
        for (int c = 0; c < nc; ++c) {
            const int d = d0 + c * 32 + lane;
            if (d < hd) o_ptr[d] = vis_from_f32<T>(acc[c]);
        }
    }
}

}  // namespace

void vis_layer_norm(const float * x, const float * w, const float * b, float * y, int n, int d, float eps, cudaStream_t s) {
    layer_norm_k<<<n, 256, 0, s>>>(x, w, b, y, d, eps);
}
void vis_rms_norm(const float * x, const float * w, float * y, int n, int d, float eps, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    rms_norm_t_k<<<unsigned(n), 256, 0, s>>>(x, w, y, d, eps);
}
void vis_gather_rows(const float * src, const int * idx, float * dst, int n, int d, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    gather_rows_k<<<unsigned(n), 256, 0, s>>>(src, idx, dst, d);
}
void vis_bias(float * y, const float * b, int n, int d, bool gelu, cudaStream_t s) {
    bias_k<<<blocks(int64_t(n) * d), 256, 0, s>>>(y, b, int64_t(n) * d, d, gelu);
}
void vis_bias_gelu_erf(float * y, const float * b, int n, int d, cudaStream_t s) {
    const int64_t total = int64_t(n) * d;
    if (total <= 0) return;
    bias_gelu_erf_k<<<blocks(total), 256, 0, s>>>(y, b, total, d);
}
void vis_swiglu(const float * gate, const float * up, float * out, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_k<<<blocks(n), 256, 0, s>>>(gate, up, out, n);
}
void vis_add(float * y, const float * x, int64_t n, cudaStream_t s) { add_k<<<blocks(n), 256, 0, s>>>(y, x, n); }
void vis_f32_to_h(const float * x, __half * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    f32_to_16_k<<<blocks(n), 256, 0, s>>>(x, y, n);
}
void vis_f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    f32_to_16_k<<<blocks(n), 256, 0, s>>>(x, y, n);
}
void vis_rope(float * qkv, const int * pos, int n, int heads, int hd, int ld, float base, cudaStream_t s) {
    rope_k<<<n, 256, 0, s>>>(qkv, pos, heads, hd, ld, base);
}
void vis_unfold_merge(const float * x, float * out, int ph, int pw, int d, int merge, cudaStream_t s) {
    if (ph <= 0 || pw <= 0 || d <= 0 || merge <= 0) return;
    const int nx = (pw + merge - 1) / merge;
    const int ny = (ph + merge - 1) / merge;
    unfold_merge_t_k<<<unsigned(nx * ny), 256, 0, s>>>(x, out, ph, pw, d, merge, nx);
}
void vis_assemble_ds41(const float * grid, const float * img_start, const float * image_newline, const float * img_end,
                       float * out, int nx, int ny, int proj, cudaStream_t s) {
    if (nx <= 0 || ny <= 0 || proj <= 0) return;
    const int n_out = ny * (nx + 1) + 2;
    assemble_ds41_k<<<unsigned(n_out), 256, 0, s>>>(grid, img_start, image_newline, img_end, out, nx, ny, proj);
}
void vis_assemble_pixtral(const float * grid, const float * img_break, const float * img_end,
                          float * out, int nx, int ny, int proj, cudaStream_t s) {
    if (nx <= 0 || ny <= 0 || proj <= 0) return;
    const int n_out = ny * (nx + 1) - (img_end ? 0 : 1);
    if (n_out <= 0) return;
    assemble_pixtral_k<<<unsigned(n_out), 256, 0, s>>>(grid, img_break, img_end, out, nx, ny, proj);
}
void mm_scatter(__nv_bfloat16 * x, const int * tab, int n, const __nv_bfloat16 * img, int h, cudaStream_t s) {
    scatter_k<<<n, 256, 0, s>>>(x, tab, img, h);
}
void vis_softmax_rows(float * s, int rows, int cols, cudaStream_t st) { softmax_k<<<rows, 256, 0, st>>>(s, cols); }

void vis_rms_norm_16(const float * x, const float * w, void * y16, int n, int d, float eps, bool bf16, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    if (bf16) rms_norm_t_k<<<unsigned(n), 256, 0, s>>>(x, w, static_cast<__nv_bfloat16 *>(y16), d, eps);
    else rms_norm_t_k<<<unsigned(n), 256, 0, s>>>(x, w, static_cast<__half *>(y16), d, eps);
}

void vis_swiglu_16(void * gate16, const void * up16, int64_t n, bool bf16, cudaStream_t s) {
    if (n <= 0) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(gate16) | reinterpret_cast<uintptr_t>(up16)) & 15u) == 0;
    const int64_t work = aligned16 ? ((n + 7) / 8) : n;
    if (bf16) {
        swiglu_16_k<<<blocks(work), 256, 0, s>>>(static_cast<__nv_bfloat16 *>(gate16),
                                                 static_cast<const __nv_bfloat16 *>(up16), n, aligned16);
    } else {
        swiglu_16_k<<<blocks(work), 256, 0, s>>>(static_cast<__half *>(gate16),
                                                 static_cast<const __half *>(up16), n, aligned16);
    }
}

void vis_rope_pixtral_16(void * qkv16, const int * pos, int n, int heads, int hd, int ld, float base, bool bf16,
                         cudaStream_t s) {
    if (n <= 0 || heads <= 0 || hd <= 0) return;
    const float neg_log2_base_over_hd = -std::log2(base) / float(hd);
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(qkv16) & 3u) == 0) && ((hd & 1) == 0) && ((ld & 1) == 0);
    if (bf16) {
        rope_pixtral_16_k<<<unsigned(n), 256, 0, s>>>(static_cast<__nv_bfloat16 *>(qkv16), pos, heads, hd, ld,
                                                      neg_log2_base_over_hd, aligned4);
    } else {
        rope_pixtral_16_k<<<unsigned(n), 256, 0, s>>>(static_cast<__half *>(qkv16), pos, heads, hd, ld,
                                                      neg_log2_base_over_hd, aligned4);
    }
}

void vis_unfold_merge_16(const float * x, void * out16, int ph, int pw, int d, int merge, bool bf16, cudaStream_t s) {
    if (ph <= 0 || pw <= 0 || d <= 0 || merge <= 0) return;
    const int nx = (pw + merge - 1) / merge;
    const int ny = (ph + merge - 1) / merge;
    if (bf16) unfold_merge_t_k<<<unsigned(nx * ny), 256, 0, s>>>(x, static_cast<__nv_bfloat16 *>(out16), ph, pw, d, merge, nx);
    else unfold_merge_t_k<<<unsigned(nx * ny), 256, 0, s>>>(x, static_cast<__half *>(out16), ph, pw, d, merge, nx);
}

void vis_flash_attn_16(const void * qkv16, void * out16, int n, int heads, int hd, float scale, bool bf16,
                       cudaStream_t s) {
    if (n <= 0 || heads <= 0 || hd <= 0) return;
    const bool aligned = ((reinterpret_cast<uintptr_t>(qkv16) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(out16) & 3u) == 0);
    if (bf16 && hd == 128 && aligned && tqllm::has_mma_m16n8()) {
        const dim3 grid(unsigned((n + 63) / 64), unsigned(heads));
        flash_attn_bf16_128_k<<<grid, 128, 0, s>>>(static_cast<const __nv_bfloat16 *>(qkv16),
                                                   static_cast<__nv_bfloat16 *>(out16), n, heads, scale);
        return;
    }
    const dim3 grid(unsigned((n + 3) / 4), unsigned(heads));
    if (bf16) {
        flash_attn_generic_k<<<grid, 128, 0, s>>>(static_cast<const __nv_bfloat16 *>(qkv16),
                                                  static_cast<__nv_bfloat16 *>(out16), n, heads, hd, scale);
    } else {
        flash_attn_generic_k<<<grid, 128, 0, s>>>(static_cast<const __half *>(qkv16),
                                                  static_cast<__half *>(out16), n, heads, hd, scale);
    }
}

}  // namespace tqllm_cuda
