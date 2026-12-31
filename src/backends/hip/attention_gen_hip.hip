// Native AMD ROCm/HIP wave32 multi-query drafter attention kernels (head_dim 128, sliding window / ring cache)
// for RDNA3 / RDNA4 (gfx11xx / gfx12xx).
#include "hip_device.cuh"
#include "core/attention_gen.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

using tqllm_hip::bf16_u16_to_f32;
using tqllm_hip::kWave32Mask;
using tqllm_hip::load_bf16_8;
using tqllm_hip::shfl_xor;

constexpr int kGenMaxG = 16;
constexpr int kGenChunk = 64;

__device__ __forceinline__ float lds_bf16_at(const uint32_t * row_u32, int d) {
    const uint32_t w = row_u32[d >> 1];
    return bf16_u16_to_f32((d & 1) ? uint16_t(w >> 16) : uint16_t(w & 0xFFFFu));
}

template <int DIM>
__device__ __forceinline__ void attn_gen_split_body(
    const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, float * part,
    int dpos_val, int z, int nq, int heads, int kvheads, float scale, int nsplit, int causal, int window, int ring
) {
    constexpr int CHUNK = kGenChunk;
    constexpr int MAXG = kGenMaxG;
    __shared__ float qs[MAXG][DIM];
    __shared__ float sc[MAXG][CHUNK];
    alignas(16) __shared__ uint32_t vs[CHUNK][DIM / 2];
    __shared__ float mx[MAXG], sm[MAXG];
    const int kh = int(blockIdx.x), split = int(blockIdx.y), t = int(threadIdx.x);
    const int g = heads / kvheads;
    const int p = dpos_val + z, hi = causal ? p + 1 : dpos_val + nq, lo = window > 0 ? max(0, p - window + 1) : 0;
    const int base = ring ? max(0, dpos_val - window + 1) / CHUNK * CHUNK : 0;
    const int start = base + split * CHUNK, a = max(start, lo), bnd = min(start + CHUNK, hi);
    const int slot0 = ring ? start % ring : start;
    float * out0 = part + (int64_t(z) * heads + kh * g) * nsplit * (DIM + 2);
    if (a >= bnd) {
        if (t < g) {
            float * o = out0 + (int64_t(t) * nsplit + split) * (DIM + 2);
            o[DIM] = -INFINITY;
            o[DIM + 1] = 0.f;
        }
        return;
    }
    const int n = bnd - start;
    for (int i = t; i < g * DIM; i += int(blockDim.x)) {
        qs[i / DIM][i % DIM] = __bfloat162float(q[(int64_t(z) * heads + kh * g + i / DIM) * DIM + i % DIM]);
    }
    for (int i = t; i < n * (DIM / 8); i += int(blockDim.x)) {
        const int pp = i / (DIM / 8), c = i % (DIM / 8);
        const uint4 u = reinterpret_cast<const uint4 *>(vc + (int64_t(slot0 + pp) * kvheads + kh) * DIM)[c];
        vs[pp][c * 4 + 0] = u.x;
        vs[pp][c * 4 + 1] = u.y;
        vs[pp][c * 4 + 2] = u.z;
        vs[pp][c * 4 + 3] = u.w;
    }
    __syncthreads();
    if (t < CHUNK) {
        float sacc[MAXG] = {};
        const bool live = t < n && start + t >= a;
        if (live) {
            const __nv_bfloat16 * kr = kc + (int64_t(slot0 + t) * kvheads + kh) * DIM;
            for (int c = 0; c < DIM / 8; ++c) {
                float kf[8];
                load_bf16_8(kr + c * 8, kf);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    for (int h = 0; h < g; ++h) sacc[h] = fmaf(qs[h][c * 8 + e], kf[e], sacc[h]);
                }
            }
        }
        for (int h = 0; h < g; ++h) sc[h][t] = live ? sacc[h] * scale : -INFINITY;
    }
    __syncthreads();
    const int warp = t >> 5, lane = t & 31, nwarps = int(blockDim.x) >> 5;
    for (int h = warp; h < g; h += nwarps) {
        float m = -INFINITY;
        for (int pp = lane; pp < CHUNK; pp += 32) m = fmaxf(m, sc[h][pp]);
        for (int o = 16; o; o >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, o));
        float zz = 0.f;
        for (int pp = lane; pp < CHUNK; pp += 32) {
            const float e = sc[h][pp] > -INFINITY ? expf(sc[h][pp] - m) : 0.f;
            sc[h][pp] = e;
            zz += e;
        }
        for (int o = 16; o; o >>= 1) zz += shfl_xor(kWave32Mask, zz, o);
        if (lane == 0) { mx[h] = m; sm[h] = zz; }
    }
    __syncthreads();
    for (int i = t; i < g * DIM; i += int(blockDim.x)) {
        const int h = i / DIM, d = i % DIM;
        float acc = 0.f;
        for (int pp = 0; pp < n; ++pp) acc = fmaf(sc[h][pp], lds_bf16_at(vs[pp], d), acc);
        float * o = out0 + (int64_t(h) * nsplit + split) * (DIM + 2);
        o[d] = acc;
        if (d == 0) { o[DIM] = mx[h]; o[DIM + 1] = sm[h]; }
    }
}

template <int DIM>
__global__ void attn_gen_split_k(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                                 float * part, const int * dpos, int nq, int heads, int kvheads, float scale,
                                 int nsplit, int causal, int window, int ring) {
    attn_gen_split_body<DIM>(q, kc, vc, part, *dpos, int(blockIdx.z), nq, heads, kvheads, scale, nsplit, causal, window, ring);
}

template <int DIM>
__global__ void attn_gen_split_multi_k(const __nv_bfloat16 * q, const __nv_bfloat16 * const * kc_ptrs,
                                       const __nv_bfloat16 * const * vc_ptrs, float * part, int q_seq_stride,
                                       int part_seq_stride, const int * dpos, int nq, int heads, int kvheads,
                                       float scale, int nsplit, int causal, int window, int ring) {
    const int a = int(blockIdx.z) / nq, z = int(blockIdx.z) % nq;
    attn_gen_split_body<DIM>(q + int64_t(a) * q_seq_stride, kc_ptrs[a], vc_ptrs[a], part + int64_t(a) * part_seq_stride,
                             dpos[a], z, nq, heads, kvheads, scale, nsplit, causal, window, ring);
}

template <int DIM>
__device__ __forceinline__ void attn_gen_mq_body(
    const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, float * part, const int * dpos,
    int nq, int heads, int kvheads, float scale, int nsplit, int causal, int window, int ring, int z_blk
) {
    constexpr int CHUNK = kGenChunk, MAXR = 32, HD = DIM / 2, SCS = CHUNK + 4;
    static_assert(DIM == 128, "attn_gen_mq_body: head_dim 128");
    alignas(16) __shared__ float qs[MAXR][DIM];
    alignas(16) __shared__ float sc[MAXR][SCS];
    alignas(16) __shared__ uint32_t vs[CHUNK][DIM / 2];
    const int kh = int(blockIdx.x), split = int(blockIdx.y), t = int(threadIdx.x);
    const int g = heads / kvheads, q_per = MAXR / g, q0 = z_blk * q_per;
    const int nq_here = min(q_per, max(0, nq - q0)), rows = nq_here * g, p0 = *dpos;
    const int lo_min = window > 0 ? max(0, p0 - window + 1) : 0, hi_max = p0 + nq;
    const int lo_blk = window > 0 ? max(0, p0 + q0 - window + 1) : 0;
    const int hi_blk = causal ? min(hi_max, p0 + q0 + nq_here) : hi_max;
    const int base = ring ? lo_min / CHUNK * CHUNK : 0;
    const int start = base + split * CHUNK, a = max(start, lo_blk), bnd = min(start + CHUNK, hi_blk);
    const int slot0 = ring ? start % ring : start;
    auto out_ptr = [&](int r) -> float * {
        return part + ((int64_t(q0 + r / g) * heads + kh * g + r % g) * nsplit + split) * (DIM + 2);
    };
    if (a >= bnd) {
        for (int r = t; r < rows; r += int(blockDim.x)) {
            float * o = out_ptr(r);
            o[DIM] = -INFINITY;
            o[DIM + 1] = 0.f;
        }
        return;
    }
    const int n = bnd - start;
    for (int i = t; i < rows * DIM; i += int(blockDim.x)) {
        const int r = i / DIM;
        qs[r][i % DIM] = __bfloat162float(q[(int64_t(q0 + r / g) * heads + kh * g + r % g) * DIM + i % DIM]);
    }
    for (int i = t; i < n * (DIM / 8); i += int(blockDim.x)) {
        const int pp = i / (DIM / 8), c = i % (DIM / 8);
        const uint4 u = reinterpret_cast<const uint4 *>(vc + (int64_t(slot0 + pp) * kvheads + kh) * DIM)[c];
        vs[pp][c * 4 + 0] = u.x;
        vs[pp][c * 4 + 1] = u.y;
        vs[pp][c * 4 + 2] = u.z;
        vs[pp][c * 4 + 3] = u.w;
    }
    for (int i = n * (DIM / 8) + t; i < CHUNK * (DIM / 8); i += int(blockDim.x)) {
        const int pp = i / (DIM / 8), c = i % (DIM / 8);
        vs[pp][c * 4 + 0] = 0u;
        vs[pp][c * 4 + 1] = 0u;
        vs[pp][c * 4 + 2] = 0u;
        vs[pp][c * 4 + 3] = 0u;
    }
    const int key = t >> 1, half = t & 1;
    float kf[HD];
    if (key < n) {
        const __nv_bfloat16 * kr = kc + (int64_t(slot0 + key) * kvheads + kh) * DIM + half * HD;
#pragma unroll
        for (int c = 0; c < HD / 8; ++c) {
            float tmp[8];
            load_bf16_8(kr + c * 8, tmp);
#pragma unroll
            for (int e = 0; e < 8; ++e) kf[c * 8 + e] = tmp[e];
        }
    } else {
#pragma unroll
        for (int i = 0; i < HD; ++i) kf[i] = 0.f;
    }
    __syncthreads();
    for (int r = 0; r < rows; ++r) {
        const float4 * qr = reinterpret_cast<const float4 *>(&qs[r][half * HD]);
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < HD / 4; ++c) {
            const float4 qv = qr[c];
            s += qv.x * kf[4 * c] + qv.y * kf[4 * c + 1] + qv.z * kf[4 * c + 2] + qv.w * kf[4 * c + 3];
        }
        s += shfl_xor(kWave32Mask, s, 1);
        if (half == 0) {
            const int p = p0 + q0 + r / g, kpos = start + key;
            const int lo = window > 0 ? max(0, p - window + 1) : 0, hi = causal ? p + 1 : hi_max;
            sc[r][key] = (key < n && kpos >= lo && kpos < hi) ? s * scale : -INFINITY;
        }
    }
    __syncthreads();
    __shared__ float mx[MAXR], sm[MAXR];
    const int warp = t >> 5, lane = t & 31;
    for (int r = warp; r < rows; r += int(blockDim.x) >> 5) {
        const float v0 = sc[r][lane], v1 = sc[r][lane + 32];
        float m = fmaxf(v0, v1);
        for (int o = 16; o; o >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, o));
        const float e0 = v0 > -INFINITY ? expf(v0 - m) : 0.f;
        const float e1 = v1 > -INFINITY ? expf(v1 - m) : 0.f;
        sc[r][lane] = e0;
        sc[r][lane + 32] = e1;
        float zz = e0 + e1;
        for (int o = 16; o; o >>= 1) zz += shfl_xor(kWave32Mask, zz, o);
        if (lane == 0) { mx[r] = m; sm[r] = zz; }
    }
    __syncthreads();
    const int d = t;
    float acc[MAXR] = {};
    for (int pp = 0; pp < CHUNK; pp += 4) {
        const float v0 = lds_bf16_at(vs[pp + 0], d), v1 = lds_bf16_at(vs[pp + 1], d);
        const float v2 = lds_bf16_at(vs[pp + 2], d), v3 = lds_bf16_at(vs[pp + 3], d);
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
            if (r >= rows) break;
            const float4 p = *reinterpret_cast<const float4 *>(&sc[r][pp]);
            acc[r] += p.x * v0 + p.y * v1 + p.z * v2 + p.w * v3;
        }
    }
#pragma unroll
    for (int r = 0; r < MAXR; ++r) {
        if (r >= rows) break;
        float * o = out_ptr(r);
        o[d] = acc[r];
        if (d == 0) { o[DIM] = mx[r]; o[DIM + 1] = sm[r]; }
    }
}

template <int DIM>
__global__ void __launch_bounds__(128) attn_gen_mq_k(const __nv_bfloat16 * q, const __nv_bfloat16 * kc,
                                                     const __nv_bfloat16 * vc, float * part, const int * dpos, int nq,
                                                     int heads, int kvheads, float scale, int nsplit, int causal,
                                                     int window, int ring) {
    attn_gen_mq_body<DIM>(q, kc, vc, part, dpos, nq, heads, kvheads, scale, nsplit, causal, window, ring, int(blockIdx.z));
}

template <int DIM>
__global__ void __launch_bounds__(128) attn_gen_mq_multi_k(
    const __nv_bfloat16 * q, const __nv_bfloat16 * const * kc_ptrs, const __nv_bfloat16 * const * vc_ptrs,
    float * part, int q_seq_stride, int part_seq_stride, const int * dpos, int nq, int heads, int kvheads,
    float scale, int nsplit, int causal, int window, int ring, int nz
) {
    const int a = int(blockIdx.z) / nz, z_blk = int(blockIdx.z) % nz;
    attn_gen_mq_body<DIM>(q + int64_t(a) * q_seq_stride, kc_ptrs[a], vc_ptrs[a], part + int64_t(a) * part_seq_stride,
                          dpos + a, nq, heads, kvheads, scale, nsplit, causal, window, ring, z_blk);
}

template <int DIM>
__device__ __forceinline__ void attn_gen_merge_body(const float * base, __nv_bfloat16 * yo, int nsplit, int h, int d) {
    float m = -INFINITY;
    for (int s = 0; s < nsplit; ++s) m = fmaxf(m, base[s * (DIM + 2) + DIM]);
    float zz = 0.f, acc = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float * pp = base + s * (DIM + 2);
        if (!(pp[DIM + 1] > 0.f)) continue;
        const float w = expf(pp[DIM] - m);
        zz += pp[DIM + 1] * w;
        acc += pp[d] * w;
    }
    yo[h * DIM + d] = __float2bfloat16_rn(acc / zz);
}

template <int DIM>
__global__ void attn_gen_merge_k(const float * part, __nv_bfloat16 * y, int nsplit, int heads) {
    const int h = int(blockIdx.x), d = int(threadIdx.x), qz = int(blockIdx.y);
    const float * base = part + (int64_t(qz) * heads + h) * nsplit * (DIM + 2);
    attn_gen_merge_body<DIM>(base, y + int64_t(qz) * heads * DIM, nsplit, h, d);
}

template <int DIM>
__global__ void attn_gen_merge_multi_k(const float * part, __nv_bfloat16 * y, int q_seq_stride, int part_seq_stride,
                                       int nsplit, int heads) {
    const int h = int(blockIdx.x), d = int(threadIdx.x), qz = int(blockIdx.y), a = int(blockIdx.z);
    const float * base = part + int64_t(a) * part_seq_stride + (int64_t(qz) * heads + h) * nsplit * (DIM + 2);
    attn_gen_merge_body<DIM>(base, y + int64_t(a) * q_seq_stride + int64_t(qz) * heads * DIM, nsplit, h, d);
}

}  // namespace

namespace tqllm_cuda {

int attention_gen_partial_floats(int heads, int context, int nq) {
    return nq * heads * ((context + kGenChunk - 1) / kGenChunk) * (128 + 2);
}

void attention_gen128(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, const int * dpos, int nq, int max_seq, int h, int kh, float scale, bool causal,
                      int window, cudaStream_t s, int ring) {
    if (!q || !kc || !vc || !y || !part || !dpos || nq <= 0 || max_seq <= 0 || h <= 0 || kh <= 0 ||
        (h % kh) != 0 || h / kh > kGenMaxG) {
        throw std::invalid_argument("attention_gen128: invalid shape or pointer (<= 16 query heads per KV head)");
    }
    if (ring && (window <= 0 || (ring % kGenChunk) != 0 || ring < window + nq + kGenChunk)) {
        throw std::invalid_argument("attention_gen128: ring needs a window, ring % 64 == 0, ring >= window + nq + 64");
    }
    const int nsplit = ring ? (window + nq + kGenChunk - 1) / kGenChunk + 1 : (max_seq + kGenChunk - 1) / kGenChunk;
    const int g = h / kh, q_per = 32 / g;
    if (!causal && q_per > 1) {
        const int nz = (nq + q_per - 1) / q_per;
        attn_gen_mq_k<128><<<dim3(unsigned(kh), unsigned(nsplit), unsigned(nz)), 128, 0, s>>>(
            q, kc, vc, part, dpos, nq, h, kh, scale, nsplit, 0, window, ring);
    } else {
        attn_gen_split_k<128><<<dim3(unsigned(kh), unsigned(nsplit), unsigned(nq)), 128, 0, s>>>(
            q, kc, vc, part, dpos, nq, h, kh, scale, nsplit, causal ? 1 : 0, window, ring);
    }
    tqllm_hip::check_launch("attention_gen128(split)");
    attn_gen_merge_k<128><<<dim3(unsigned(h), unsigned(nq)), 128, 0, s>>>(part, y, nsplit, h);
    tqllm_hip::check_launch("attention_gen128(merge)");
}

void attention_gen128_multi(const __nv_bfloat16 * q, const __nv_bfloat16 * const * kc_ptrs,
                            const __nv_bfloat16 * const * vc_ptrs, __nv_bfloat16 * y, float * part,
                            int q_seq_stride, int part_seq_stride, const int * dpos, int nq, int max_seq,
                            int h, int kh, float scale, bool causal, int window, int S, cudaStream_t s, int ring) {
    if (S <= 0) return;
    if (!q || !kc_ptrs || !vc_ptrs || !y || !part || !dpos || nq <= 0 || max_seq <= 0 || h <= 0 || kh <= 0 ||
        (h % kh) != 0 || h / kh > kGenMaxG) {
        throw std::invalid_argument("attention_gen128_multi: invalid shape or pointer (<= 16 query heads per KV head)");
    }
    if (ring && (window <= 0 || (ring % kGenChunk) != 0 || ring < window + nq + kGenChunk)) {
        throw std::invalid_argument("attention_gen128_multi: ring needs a window, ring % 64 == 0, ring >= window + nq + 64");
    }
    const int nsplit = ring ? (window + nq + kGenChunk - 1) / kGenChunk + 1 : (max_seq + kGenChunk - 1) / kGenChunk;
    const int g = h / kh, q_per = 32 / g;
    if (!causal && q_per > 1) {
        const int nz = (nq + q_per - 1) / q_per;
        attn_gen_mq_multi_k<128><<<dim3(unsigned(kh), unsigned(nsplit), unsigned(nz * S)), 128, 0, s>>>(
            q, kc_ptrs, vc_ptrs, part, q_seq_stride, part_seq_stride, dpos, nq, h, kh, scale, nsplit, 0, window, ring, nz);
    } else {
        attn_gen_split_multi_k<128><<<dim3(unsigned(kh), unsigned(nsplit), unsigned(nq * S)), 128, 0, s>>>(
            q, kc_ptrs, vc_ptrs, part, q_seq_stride, part_seq_stride, dpos, nq, h, kh, scale, nsplit, causal ? 1 : 0, window, ring);
    }
    tqllm_hip::check_launch("attention_gen128_multi(split)");
    attn_gen_merge_multi_k<128><<<dim3(unsigned(h), unsigned(nq), unsigned(S)), 128, 0, s>>>(
        part, y, q_seq_stride, part_seq_stride, nsplit, h);
    tqllm_hip::check_launch("attention_gen128_multi(merge)");
}

}  // namespace tqllm_cuda
