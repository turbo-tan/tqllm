// In-process 2-GPU Tensor Parallel (TP=2) CUDA kernels for Muse Glimmer:
// - Fused P2P UVA all-reduce + post-norm + residual + pre-norm + basis preparation
// - Sharded vocab logit scale/softcap + per-half argmax + 128-byte cross-GPU argmax merge
// - Sharded vocab full-logit gather and sharded DFlash2 top-16 candidate merge
#include "muse_kernels.cuh"
#include "common.cuh"
#include "quant_kernels.cuh"

#include <cfloat>
#include <stdexcept>

namespace {
using tqllm_muse::bf16;
using tqllm_muse::PrepOut;
using tqllm_muse::kArgmaxBlocks;

__device__ __constant__ float kTpTq3Signs[32] = {
    +1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f,
    -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f,
    -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f,
    -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f,
};

__device__ __constant__ uint32_t kTpTq4S1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

__device__ __forceinline__ float tp_tq4_sign(int d) {
    return ((kTpTq4S1[d >> 5] >> (d & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void tp_emit_tq4_256(__half * out, size_t base, int i0, int n, float val, float * sm_rot) {
    const int tid = int(threadIdx.x);
    const int i = i0 + tid;
    const int d = tid & 127;
    float v = 0.0f;
    if (i < n) {
        const bf16 b = __float2bfloat16_rn(val);
        v = __bfloat162float(b) * tp_tq4_sign(d);
    }
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (d & s) ? (o - v) : (v + o);
    }
    sm_rot[tid] = v;
    __syncthreads();
    v = (d & 32) ? (sm_rot[tid ^ 32] - v) : (v + sm_rot[tid ^ 32]);
    sm_rot[256 + tid] = v;
    __syncthreads();
    v = (d & 64) ? (sm_rot[256 + (tid ^ 64)] - v) : (v + sm_rot[256 + (tid ^ 64)]);
    if (i < n) {
        out[base + size_t(i)] = __float2half_rn(v * 0.08838834764831845f);
    }
}

__device__ __forceinline__ float tp_block_sum_256(float v, float * smem) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if ((threadIdx.x & 31) == 0) {
        smem[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        total += smem[w];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float tp_wht32(float v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663687f;
}

template <PrepOut MODE>
__device__ __forceinline__ void tp_emit_elem(void * out, size_t idx, float val, int lane) {
    const bf16 b = __float2bfloat16_rn(val);
    if constexpr (MODE == PrepOut::Bf16) {
        static_cast<bf16 *>(out)[idx] = b;
    } else if constexpr (MODE == PrepOut::F16Plain) {
        static_cast<__half *>(out)[idx] = __float2half_rn(__bfloat162float(b));
    } else {
        const float r = tp_wht32(__bfloat162float(b) * kTpTq3Signs[lane], lane);
        static_cast<__half *>(out)[idx] = __float2half_rn(r);
    }
}

__device__ __forceinline__ float tp_load_bf16_f32(const bf16 * p, bool sysmem) {
    if (sysmem) {
        const uint16_t bits = __ldcv(reinterpret_cast<const uint16_t *>(p));
        return __bfloat162float(*reinterpret_cast<const bf16 *>(&bits));
    }
    return __bfloat162float(__ldg(p));
}

__global__ void __launch_bounds__(256) tp_stage_sysmem_bf16_k(
    const uint4 * __restrict__ src_v,
    uint4 * __restrict__ dst_v,
    size_t n_vec,
    size_t n_u16
) {
    const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    if (idx < n_vec) {
        __stwt(dst_v + idx, __ldg(src_v + idx));
    }
    const size_t rem = n_vec * 8u + idx;
    if (rem < n_u16) {
        const auto * src_t = reinterpret_cast<const uint16_t *>(src_v);
        auto * dst_t = reinterpret_cast<uint16_t *>(dst_v);
        __stwt(dst_t + rem, __ldg(src_t + rem));
    }
}

__global__ void __launch_bounds__(256) tp_stage_sysmem_u32_k(
    const uint32_t * __restrict__ src,
    uint32_t * __restrict__ dst,
    size_t n_u32
) {
    const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    if (idx < n_u32) {
        __stwt(dst + idx, __ldg(src + idx));
    }
}

__global__ void __launch_bounds__(256) tp_sysmem_bf16_to_local_k(
    const uint4 * __restrict__ src_v,
    uint4 * __restrict__ dst_v,
    size_t n_vec,
    size_t n_u16
) {
    const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    if (idx < n_vec) {
        dst_v[idx] = __ldcv(src_v + idx);
    }
    const size_t rem = n_vec * 8u + idx;
    if (rem < n_u16) {
        const auto * src_t = reinterpret_cast<const uint16_t *>(src_v);
        auto * dst_t = reinterpret_cast<uint16_t *>(dst_v);
        dst_t[rem] = __ldcv(src_t + rem);
    }
}

__device__ __forceinline__ uint4 tp_load_u4(const uint4 * p, bool sysmem) {
    return sysmem ? __ldcv(p) : __ldg(p);
}

__device__ __forceinline__ void tp_unpack_bf16x8(uint4 u, float out[8]) {
    const bf16 * b = reinterpret_cast<const bf16 *>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = __bfloat162float(b[j]);
    }
}

__global__ void __launch_bounds__(256) tp_post_resid_only_k(
    const bf16 * __restrict__ pr0,
    const bf16 * __restrict__ pr1,
    const float * __restrict__ post_w,
    float post_eps,
    float post_offset,
    bf16 * __restrict__ x,
    int n,
    bool sys0,
    bool sys1
) {
    __shared__ float smem[8];
    const size_t base = size_t(blockIdx.x) * size_t(n);
    const bf16 * p0 = pr0 + base;
    const bf16 * p1 = pr1 + base;
    bf16 * xr = x + base;

    if (n <= 8192 && (n & 7) == 0) {
        const int n_vec = n >> 3;
        const auto * p0_v = reinterpret_cast<const uint4 *>(p0);
        const auto * p1_v = reinterpret_cast<const uint4 *>(p1);
        auto * xr_v = reinterpret_cast<uint4 *>(xr);
        float cache[32];
        float sum = 0.0f;
        int c = 0;
        for (int v = int(threadIdx.x); v < n_vec; v += 256) {
            float f0[8], f1[8];
            tp_unpack_bf16x8(tp_load_u4(p0_v + v, sys0), f0);
            tp_unpack_bf16x8(tp_load_u4(p1_v + v, sys1), f1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = f0[j] + f1[j];
                cache[c++] = a;
                sum += a * a;
            }
        }
        const float inv = rsqrtf(tp_block_sum_256(sum, smem) / float(n) + post_eps);
        c = 0;
        for (int v = int(threadIdx.x); v < n_vec; v += 256) {
            uint4 xv = xr_v[v];
            bf16 * xb = reinterpret_cast<bf16 *>(&xv);
            const int i0 = v * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bf16 po = __float2bfloat16_rn((post_w[i0 + j] + post_offset) * (cache[c++] * inv));
                xb[j] = __float2bfloat16_rn(__bfloat162float(xb[j]) + __bfloat162float(po));
            }
            xr_v[v] = xv;
        }
        return;
    }

    if (n <= 8192) {
        float cache[32];
        float sum = 0.0f;
        int c = 0;
        for (int i = int(threadIdx.x); i < n; i += 256) {
            const float a = tp_load_bf16_f32(p0 + i, sys0) + tp_load_bf16_f32(p1 + i, sys1);
            cache[c++] = a;
            sum += a * a;
        }
        const float inv = rsqrtf(tp_block_sum_256(sum, smem) / float(n) + post_eps);
        c = 0;
        for (int i = int(threadIdx.x); i < n; i += 256) {
            const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (cache[c++] * inv));
            xr[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
        }
        return;
    }

    float sum = 0.0f;
    for (int i = int(threadIdx.x); i < n; i += 256) {
        const float a = tp_load_bf16_f32(p0 + i, sys0) + tp_load_bf16_f32(p1 + i, sys1);
        sum += a * a;
    }
    const float inv = rsqrtf(tp_block_sum_256(sum, smem) / float(n) + post_eps);
    for (int i = int(threadIdx.x); i < n; i += 256) {
        const float a = tp_load_bf16_f32(p0 + i, sys0) + tp_load_bf16_f32(p1 + i, sys1);
        const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (a * inv));
        xr[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
    }
}

template <PrepOut MODE>
__global__ void __launch_bounds__(256) tp_post_resid_prenorm_prep_k(
    const bf16 * __restrict__ pr0,
    const bf16 * __restrict__ pr1,
    const float * __restrict__ post_w,
    float post_eps,
    float post_offset,
    bf16 * __restrict__ x,
    const float * __restrict__ next_w,
    float next_eps,
    float next_offset,
    void * __restrict__ next_out,
    int n,
    bool sys0,
    bool sys1
) {
    __shared__ float smem[8];
    __shared__ float sm_rot[MODE == PrepOut::F16Tq4Rot128 ? 512 : 1];
    const size_t base = size_t(blockIdx.x) * size_t(n);
    const bf16 * p0 = pr0 + base;
    const bf16 * p1 = pr1 + base;
    bf16 * xr = x + base;
    const int lane = int(threadIdx.x) & 31;

    if constexpr (MODE == PrepOut::Bf16 || MODE == PrepOut::F16Plain) {
        if (n <= 8192 && (n & 7) == 0) {
            const int n_vec = n >> 3;
            const auto * p0_v = reinterpret_cast<const uint4 *>(p0);
            const auto * p1_v = reinterpret_cast<const uint4 *>(p1);
            auto * xr_v = reinterpret_cast<uint4 *>(xr);
            auto * out_v = reinterpret_cast<uint4 *>(
                MODE == PrepOut::Bf16
                    ? static_cast<void *>(static_cast<bf16 *>(next_out) + base)
                    : static_cast<void *>(static_cast<__half *>(next_out) + base));
            float cache[32];
            float sum_pr = 0.0f;
            int c = 0;
            for (int v = int(threadIdx.x); v < n_vec; v += 256) {
                float f0[8], f1[8];
                tp_unpack_bf16x8(tp_load_u4(p0_v + v, sys0), f0);
                tp_unpack_bf16x8(tp_load_u4(p1_v + v, sys1), f1);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float a = f0[j] + f1[j];
                    cache[c++] = a;
                    sum_pr += a * a;
                }
            }
            const float inv_post = rsqrtf(tp_block_sum_256(sum_pr, smem) / float(n) + post_eps);

            float sum_x = 0.0f;
            c = 0;
            for (int v = int(threadIdx.x); v < n_vec; v += 256) {
                uint4 xv = xr_v[v];
                bf16 * xb = reinterpret_cast<bf16 *>(&xv);
                const int i0 = v * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const bf16 po = __float2bfloat16_rn((post_w[i0 + j] + post_offset) * (cache[c] * inv_post));
                    const bf16 x_new = __float2bfloat16_rn(__bfloat162float(xb[j]) + __bfloat162float(po));
                    xb[j] = x_new;
                    const float xn = __bfloat162float(x_new);
                    cache[c++] = xn;
                    sum_x += xn * xn;
                }
                xr_v[v] = xv;
            }
            const float inv_next = rsqrtf(tp_block_sum_256(sum_x, smem) / float(n) + next_eps);

            c = 0;
            for (int v = int(threadIdx.x); v < n_vec; v += 256) {
                uint4 ov{};
                const int i0 = v * 8;
                if constexpr (MODE == PrepOut::Bf16) {
                    bf16 * ob = reinterpret_cast<bf16 *>(&ov);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ob[j] = __float2bfloat16_rn((next_w[i0 + j] + next_offset) * (cache[c++] * inv_next));
                    }
                } else {
                    __half * oh = reinterpret_cast<__half *>(&ov);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const bf16 b = __float2bfloat16_rn((next_w[i0 + j] + next_offset) * (cache[c++] * inv_next));
                        oh[j] = __float2half_rn(__bfloat162float(b));
                    }
                }
                out_v[v] = ov;
            }
            return;
        }
    }

    if (n <= 8192) {
        float cache[32];
        float sum_pr = 0.0f;
        int c = 0;
        for (int i = int(threadIdx.x); i < n; i += 256) {
            const float a = tp_load_bf16_f32(p0 + i, sys0) + tp_load_bf16_f32(p1 + i, sys1);
            cache[c++] = a;
            sum_pr += a * a;
        }
        const float inv_post = rsqrtf(tp_block_sum_256(sum_pr, smem) / float(n) + post_eps);

        float sum_x = 0.0f;
        c = 0;
        for (int i = int(threadIdx.x); i < n; i += 256) {
            const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (cache[c] * inv_post));
            const bf16 x_new = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
            xr[i] = x_new;
            const float xn = __bfloat162float(x_new);
            cache[c++] = xn;
            sum_x += xn * xn;
        }
        const float inv_next = rsqrtf(tp_block_sum_256(sum_x, smem) / float(n) + next_eps);

        c = 0;
        if constexpr (MODE == PrepOut::F16Tq4Rot128) {
            for (int i0 = 0; i0 < n; i0 += 256) {
                const int i = i0 + int(threadIdx.x);
                const float scaled = (i < n) ? ((next_w[i] + next_offset) * (cache[c++] * inv_next)) : 0.0f;
                tp_emit_tq4_256(static_cast<__half *>(next_out), base, i0, n, scaled, sm_rot);
            }
        } else {
            for (int i = int(threadIdx.x); i < n; i += 256) {
                const float scaled = (next_w[i] + next_offset) * (cache[c++] * inv_next);
                tp_emit_elem<MODE>(next_out, base + size_t(i), scaled, lane);
            }
        }
        return;
    }

    float sum_pr = 0.0f;
    for (int i = int(threadIdx.x); i < n; i += 256) {
        const float a = tp_load_bf16_f32(p0 + i, sys0) + tp_load_bf16_f32(p1 + i, sys1);
        sum_pr += a * a;
    }
    const float inv_post = rsqrtf(tp_block_sum_256(sum_pr, smem) / float(n) + post_eps);

    float sum_x = 0.0f;
    for (int i = int(threadIdx.x); i < n; i += 256) {
        const float a = tp_load_bf16_f32(p0 + i, sys0) + tp_load_bf16_f32(p1 + i, sys1);
        const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (a * inv_post));
        const bf16 x_new = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
        xr[i] = x_new;
        const float xn = __bfloat162float(x_new);
        sum_x += xn * xn;
    }
    const float inv_next = rsqrtf(tp_block_sum_256(sum_x, smem) / float(n) + next_eps);

    if constexpr (MODE == PrepOut::F16Tq4Rot128) {
        for (int i0 = 0; i0 < n; i0 += 256) {
            const int i = i0 + int(threadIdx.x);
            const float scaled = (i < n) ? ((next_w[i] + next_offset) * (__bfloat162float(xr[i]) * inv_next)) : 0.0f;
            tp_emit_tq4_256(static_cast<__half *>(next_out), base, i0, n, scaled, sm_rot);
        }
    } else {
        for (int i = int(threadIdx.x); i < n; i += 256) {
            const float scaled = (next_w[i] + next_offset) * (__bfloat162float(xr[i]) * inv_next);
            tp_emit_elem<MODE>(next_out, base + size_t(i), scaled, lane);
        }
    }
}

__global__ void __launch_bounds__(256) tp_logit_scale_softcap_half_argmax1_k(
    float * __restrict__ logits,
    size_t v_half,
    uint32_t vocab_offset,
    float logit_scale,
    float softcap,
    float * __restrict__ part_v,
    uint32_t * __restrict__ part_i
) {
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];

    const int row = int(blockIdx.y);
    float * lr = logits + size_t(row) * v_half;
    float best_v = -FLT_MAX;
    uint32_t best_i = 0xffffffffu;
    const size_t stride = size_t(gridDim.x) * 256u;

    for (size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x); i < v_half; i += stride) {
        float v = lr[i] * logit_scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        lr[i] = v;
        const uint32_t ui = vocab_offset + uint32_t(i);
        if (v > best_v || (v == best_v && ui < best_i)) {
            best_v = v;
            best_i = ui;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float gv = smem_v[0];
        uint32_t gi = smem_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float wv = smem_v[w];
            const uint32_t wi = smem_i[w];
            if (wv > gv || (wv == gv && wi < gi)) {
                gv = wv;
                gi = wi;
            }
        }
        const size_t idx = size_t(row) * size_t(kArgmaxBlocks) + size_t(blockIdx.x);
        part_v[idx] = gv;
        part_i[idx] = gi;
    }
}

__global__ void __launch_bounds__(256) tp_half_argmax2_k(
    const float * __restrict__ part_v,
    const uint32_t * __restrict__ part_i,
    float * __restrict__ out_best_v,
    uint32_t * __restrict__ out_best_i
) {
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];

    const int row = int(blockIdx.x);
    const size_t base = size_t(row) * size_t(kArgmaxBlocks);
    float best_v = part_v[base + size_t(threadIdx.x)];
    uint32_t best_i = part_i[base + size_t(threadIdx.x)];

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float gv = smem_v[0];
        uint32_t gi = smem_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float wv = smem_v[w];
            const uint32_t wi = smem_i[w];
            if (wv > gv || (wv == gv && wi < gi)) {
                gv = wv;
                gi = wi;
            }
        }
        __stwt(out_best_v + row, gv);
        __stwt(out_best_i + row, gi);
    }
}

__global__ void tp_merge_argmax_rows_k(
    const float * __restrict__ v0,
    const uint32_t * __restrict__ i0,
    const float * __restrict__ v1,
    const uint32_t * __restrict__ i1,
    uint32_t * __restrict__ out_amax,
    int rows,
    uint32_t * __restrict__ out_host_map
) {
    const int r = int(threadIdx.x);
    if (r < rows) {
        const float a_v = __ldcv(v0 + r);
        const uint32_t a_i = __ldcv(i0 + r);
        const float b_v = __ldcv(v1 + r);
        const uint32_t b_i = __ldcv(i1 + r);
        uint32_t win = a_i;
        if (b_v > a_v || (b_v == a_v && b_i < a_i)) {
            win = b_i;
        }
        const uint32_t res = (win == 0xffffffffu) ? 0u : win;
        out_amax[r] = res;
        if (out_host_map) {
            __stwt(out_host_map + r, res);
        }
    }
}

__global__ void tp_gather_vocab_rows_k(
    const float * __restrict__ half0,
    const float * __restrict__ half1,
    float * __restrict__ full_out,
    size_t v_half,
    size_t v_full
) {
    const int r = int(blockIdx.y);
    float * dst = full_out + size_t(r) * v_full;
    const float * s0 = half0 + size_t(r) * v_half;
    const float * s1 = half1 + size_t(r) * (v_full - v_half);
    for (size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
         i < v_full;
         i += size_t(gridDim.x) * size_t(blockDim.x)) {
        dst[i] = (i < v_half) ? __ldg(s0 + i) : __ldg(s1 + (i - v_half));
    }
}

__global__ void tp_merge_topk16_rows_k(
    const float * __restrict__ v0,
    const uint32_t * __restrict__ i0,
    const float * __restrict__ v1,
    const uint32_t * __restrict__ i1,
    uint32_t vocab_offset1,
    float * __restrict__ out_v,
    uint32_t * __restrict__ out_i
) {
    const int r = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    float val = (lane < 16) ? __ldcv(v0 + r * 16 + lane) : __ldcv(v1 + r * 16 + (lane - 16));
    uint32_t id = (lane < 16) ? __ldcv(i0 + r * 16 + lane) : (__ldcv(i1 + r * 16 + (lane - 16)) + vocab_offset1);

    for (int k = 0; k < 16; ++k) {
        float best_v = val;
        uint32_t best_i = id;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_v[r * 16 + k] = best_v;
            out_i[r * 16 + k] = best_i;
        }
        if (id == best_i && val == best_v) {
            val = -FLT_MAX;
            id = 0xffffffffu;
        }
    }
}

}  // namespace

namespace tqllm_muse {

void tp_stage_sysmem_bf16(const bf16 * src, bf16 * dst_sysmem, size_t n_bf16, cudaStream_t s) {
    if (n_bf16 == 0) return;
    const size_t n_vec = n_bf16 / 8u;
    const size_t blocks = (std::max<size_t>(n_vec, n_bf16 - n_vec * 8u) + 255u) / 256u;
    tp_stage_sysmem_bf16_k<<<unsigned(std::max<size_t>(1u, blocks)), 256, 0, s>>>(
        reinterpret_cast<const uint4 *>(src),
        reinterpret_cast<uint4 *>(dst_sysmem),
        n_vec,
        n_bf16);
}

void tp_stage_sysmem_u32(const void * src, void * dst_sysmem, size_t n_u32, cudaStream_t s) {
    if (n_u32 == 0) return;
    const unsigned blocks = unsigned((n_u32 + 255u) / 256u);
    tp_stage_sysmem_u32_k<<<blocks, 256, 0, s>>>(
        static_cast<const uint32_t *>(src), static_cast<uint32_t *>(dst_sysmem), n_u32);
}

void tp_sysmem_bf16_to_local(const bf16 * src_sysmem, bf16 * dst_local, size_t n_bf16, cudaStream_t s) {
    if (n_bf16 == 0) return;
    const size_t n_vec = n_bf16 / 8u;
    const size_t blocks = (std::max<size_t>(n_vec, n_bf16 - n_vec * 8u) + 255u) / 256u;
    tp_sysmem_bf16_to_local_k<<<unsigned(std::max<size_t>(1u, blocks)), 256, 0, s>>>(
        reinterpret_cast<const uint4 *>(src_sysmem),
        reinterpret_cast<uint4 *>(dst_local),
        n_vec,
        n_bf16);
}

void tp_post_resid_prenorm_prep(const bf16 * pr0, const bf16 * pr1,
                                const float * post_w, float post_eps, float post_offset,
                                bf16 * x, const float * next_w, float next_eps, float next_offset,
                                void * next_out, int rows, int n, PrepOut next_mode, cudaStream_t s,
                                bool sysmem_p0, bool sysmem_p1) {
    if (rows <= 0 || n <= 0) return;
    if (!next_w || !next_out) {
        tp_post_resid_only_k<<<unsigned(rows), 256, 0, s>>>(pr0, pr1, post_w, post_eps, post_offset, x, n, sysmem_p0, sysmem_p1);
        return;
    }
    switch (next_mode) {
        case PrepOut::Bf16:
            tp_post_resid_prenorm_prep_k<PrepOut::Bf16><<<unsigned(rows), 256, 0, s>>>(
                pr0, pr1, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset, next_out, n, sysmem_p0, sysmem_p1);
            break;
        case PrepOut::F16Plain:
            tp_post_resid_prenorm_prep_k<PrepOut::F16Plain><<<unsigned(rows), 256, 0, s>>>(
                pr0, pr1, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset, next_out, n, sysmem_p0, sysmem_p1);
            break;
        case PrepOut::F16Tq3Rot32:
            tp_post_resid_prenorm_prep_k<PrepOut::F16Tq3Rot32><<<unsigned(rows), 256, 0, s>>>(
                pr0, pr1, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset, next_out, n, sysmem_p0, sysmem_p1);
            break;
        case PrepOut::F16Tq4Rot128:
            tp_post_resid_prenorm_prep_k<PrepOut::F16Tq4Rot128><<<unsigned(rows), 256, 0, s>>>(
                pr0, pr1, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset, next_out, n, sysmem_p0, sysmem_p1);
            break;
    }
}

void tp_logit_scale_softcap_half_argmax_rows(float * logits_half, int rows, size_t v_half, uint32_t vocab_offset,
                                             float logit_scale, float softcap,
                                             float * part_v, uint32_t * part_i,
                                             float * out_best_v, uint32_t * out_best_i, cudaStream_t s) {
    if (rows <= 0 || v_half == 0) return;
    tp_logit_scale_softcap_half_argmax1_k<<<dim3(unsigned(kArgmaxBlocks), unsigned(rows)), 256, 0, s>>>(
        logits_half, v_half, vocab_offset, logit_scale, softcap, part_v, part_i);
    tp_half_argmax2_k<<<unsigned(rows), 256, 0, s>>>(part_v, part_i, out_best_v, out_best_i);
}

void tp_merge_argmax_rows(const float * v0, const uint32_t * i0,
                          const float * v1, const uint32_t * i1,
                          uint32_t * out_amax, int rows, cudaStream_t s,
                          uint32_t * out_host_map) {
    if (rows <= 0 || rows > 32) {
        throw std::invalid_argument("tp_merge_argmax_rows: expected 1..32 rows");
    }
    tp_merge_argmax_rows_k<<<1, 32, 0, s>>>(v0, i0, v1, i1, out_amax, rows, out_host_map);
}

void tp_gather_vocab_rows(const float * half0, const float * half1,
                          float * full_out, int rows, size_t v_half, size_t v_full, cudaStream_t s) {
    if (rows <= 0 || v_full == 0) return;
    const size_t blocks = (v_full + 255u) / 256u;
    const unsigned gx = unsigned(blocks < 4096u ? blocks : 4096u);
    tp_gather_vocab_rows_k<<<dim3(gx, unsigned(rows)), 256, 0, s>>>(half0, half1, full_out, v_half, v_full);
}

void tp_merge_topk16_rows(const float * v0, const uint32_t * i0,
                          const float * v1, const uint32_t * i1, uint32_t vocab_offset1,
                          float * out_v, uint32_t * out_i, int rows, cudaStream_t s) {
    if (rows <= 0) return;
    tp_merge_topk16_rows_k<<<unsigned(rows), 32, 0, s>>>(v0, i0, v1, i1, vocab_offset1, out_v, out_i);
}

namespace {

__device__ __forceinline__ float tp_block_max_256(float v, float * smem) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if ((threadIdx.x & 31) == 0) {
        smem[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float m = smem[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        m = fmaxf(m, smem[w]);
    }
    __syncthreads();
    return m;
}

__device__ __forceinline__ uint4 tp_pack_bfp15x8(const float f[8]) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fabsf(f[j]));
    }
    const int exp_bits = (__float_as_int(amax) >> 23) & 0xFF;
    if (exp_bits < 15 || exp_bits >= 254) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    const uint32_t e_sc = uint32_t(exp_bits - 13);
    const float inv = __int_as_float((267 - exp_bits) << 23);
    uint32_t u[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int qi = __float2int_rn(f[j] * inv);
        qi = qi < -16383 ? -16383 : (qi > 16383 ? 16383 : qi);
        u[j] = uint32_t(qi + 16384) & 0x7FFFu;
    }
    return make_uint4(
        u[0] | (u[1] << 15) | ((e_sc & 0x03u) << 30),
        u[2] | (u[3] << 15) | (((e_sc >> 2) & 0x03u) << 30),
        u[4] | (u[5] << 15) | (((e_sc >> 4) & 0x03u) << 30),
        u[6] | (u[7] << 15) | (((e_sc >> 6) & 0x03u) << 30));
}

__device__ __forceinline__ void tp_unpack_bfp15x8(uint4 up, float out[8]) {
    const uint32_t e_sc = (up.x >> 30) | ((up.y >> 30) << 2) | ((up.z >> 30) << 4) | ((up.w >> 30) << 6);
    if (e_sc == 0u) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = 0.0f;
        }
        return;
    }
    const float sc = __int_as_float(int(e_sc << 23));
    out[0] = float(int(up.x & 0x7FFFu) - 16384) * sc;
    out[1] = float(int((up.x >> 15) & 0x7FFFu) - 16384) * sc;
    out[2] = float(int(up.y & 0x7FFFu) - 16384) * sc;
    out[3] = float(int((up.y >> 15) & 0x7FFFu) - 16384) * sc;
    out[4] = float(int(up.z & 0x7FFFu) - 16384) * sc;
    out[5] = float(int((up.z >> 15) & 0x7FFFu) - 16384) * sc;
    out[6] = float(int(up.w & 0x7FFFu) - 16384) * sc;
    out[7] = float(int((up.w >> 15) & 0x7FFFu) - 16384) * sc;
}

// 10-bit signed mantissa [-511, +511] + 8-bit E6M2 ceiling scale per 8 floats (352 bytes = 22 uint4 per 256 floats = 88 KB / 65536 floats).
// Packed per 256-float warp tile into shared memory and streamed as one flat contiguous uint4 array on both __stwt and __ldcv.
__device__ __forceinline__ void tp_pack_bfp10_8(const float f[8], uint2 & lo8, uint32_t & hi16, uint32_t & code8) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fabsf(f[j]));
    }
    if (!(amax > 0.0f)) {
        lo8 = make_uint2(0u, 0u);
        hi16 = 0u;
        code8 = 0u;
        return;
    }
    const uint32_t u_raw = __float_as_uint(amax * (1.0f / 511.0f));
    if (u_raw >= 0x7F800000u) {
        lo8 = make_uint2(0u, 0u);
        hi16 = 0u;
        code8 = 0u;
        return;
    }
    const uint32_t u_ceil = (u_raw + 0x001FFFFFu) & 0xFFE00000u;
    const int exp_sc = int((u_ceil >> 23) & 0xFFu);
    if (exp_sc < 85) {
        lo8 = make_uint2(0u, 0u);
        hi16 = 0u;
        code8 = 0u;
        return;
    }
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

__device__ __forceinline__ void tp_unpack_bfp10_smem_v8(const uint4 * sm_tok_u4, int v, float out[8]) {
    const uint8_t * tile_b = reinterpret_cast<const uint8_t *>(sm_tok_u4 + (v >> 5) * 22);
    const int l32 = v & 31;
    const uint32_t code8 = tile_b[320 + l32];
    if (code8 == 0u) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = 0.0f;
        }
        return;
    }
    const uint2 lo8 = reinterpret_cast<const uint2 *>(tile_b)[l32];
    const uint32_t hi16 = reinterpret_cast<const uint16_t *>(tile_b + 256)[l32];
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

__global__ void __launch_bounds__(256) tp_stage_sysmem_bfp10_warp_k(
    const float4 * __restrict__ src_v4,
    uint4 * __restrict__ dst_u4,
    size_t total_grp256
) {
    __shared__ alignas(16) uint4 sm_cta[8 * 22];
    const size_t cta_g0 = size_t(blockIdx.x) * 8u;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t grp256 = cta_g0 + size_t(warp);

    if (grp256 < total_grp256) {
        uint8_t * tile_b = reinterpret_cast<uint8_t *>(sm_cta + warp * 22);
        const size_t v8 = grp256 * 32u + size_t(lane);
        const float4 a = __ldg(src_v4 + 2u * v8);
        const float4 b = __ldg(src_v4 + 2u * v8 + 1u);
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        uint2 lo8;
        uint32_t hi16, code8;
        tp_pack_bfp10_8(f, lo8, hi16, code8);
        reinterpret_cast<uint2 *>(tile_b)[lane] = lo8;
        reinterpret_cast<uint16_t *>(tile_b + 256u)[lane] = uint16_t(hi16);
        tile_b[320u + size_t(lane)] = uint8_t(code8);
    }
    __syncthreads();

    const size_t rem_g = (cta_g0 < total_grp256) ? (total_grp256 - cta_g0) : 0u;
    const size_t valid_u4 = ((rem_g < 8u) ? rem_g : 8u) * 22u;
    if (size_t(tid) < valid_u4) {
        __stwt(dst_u4 + cta_g0 * 22u + size_t(tid), sm_cta[tid]);
    }
}

__global__ void __launch_bounds__(256) tp_stage_sysmem_f16s_k(
    const float4 * __restrict__ src_v,
    uint4 * __restrict__ dst_v,
    size_t n_u4,
    size_t n_elem
) {
    const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    if (idx < n_u4) {
        const float4 a = __ldg(src_v + 2u * idx);
        const float4 b = __ldg(src_v + 2u * idx + 1u);
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        __stwt(dst_v + idx, tp_pack_bfp15x8(f));
    }
    (void) n_elem;
}

__device__ __forceinline__ void tp_zero_fq4_pad_tok(uint2 * x_tiles, int tok, int n) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ng = n >> 8;
    const int nb32 = n >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    for (int grp = warp; grp < ng; grp += 8) {
        const size_t b32 = size_t(grp) * 8u + size_t(u_step);
        x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(0u, 0u);
    }
}

template <int MAX_C>
__device__ __forceinline__ void tp_quant_regs_to_fq4(
    const uint4 uh[MAX_C],
    float amax_thread,
    float * smem8,
    uint32_t sm_w[8][64],
    uint2 * x_tiles,
    tqllm_cuda::Fq4ActGrp * meta,
    int tok,
    int n
) {
    const float amax = tp_block_max_256(amax_thread, smem8);
    const float sx = __half2float(__float2half_rn(fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f)));
    const float inv = 1.0f / sx;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ng = n >> 8;
    const int nb32 = n >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    tqllm_cuda::Fq4ActGrp * mr = meta + size_t(tok) * size_t(ng);

#pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int grp = c * 8 + warp;
        if (grp < ng) {
            const __half * hp = reinterpret_cast<const __half *>(&uh[c]);
            uint32_t p_lo = 0u, p_hi = 0u;
            int s_lane = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0 = __float2int_rn(__half2float(hp[j]) * inv);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                s_lane += q0;
                p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q1 = __float2int_rn(__half2float(hp[4 + j]) * inv);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                s_lane += q1;
                p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
            }
            if (lane == 0) {
                mr[grp] = tqllm_cuda::Fq4ActGrp{sx, s_lane};
            }
            reinterpret_cast<uint2 *>(sm_w[warp])[lane] = make_uint2(p_lo, p_hi);
            __syncwarp();
            const uint32_t b0 = sm_w[warp][u_step * 8 + t];
            const uint32_t b1 = sm_w[warp][u_step * 8 + 4 + t];
            const size_t b32 = size_t(grp) * 8u + size_t(u_step);
            x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(b0, b1);
            __syncwarp();
        }
    }
}

template <int MAX_N>
__global__ void __launch_bounds__(256) tp_post_resid_prenorm_prep_fq4_fast_k(
    const float * __restrict__ local_f32,
    const float * __restrict__ peer_f32,
    const __half * __restrict__ peer_f16s,
    bool use_sysmem_f16s,
    const float * __restrict__ post_w,
    float post_eps,
    float post_offset,
    bf16 * __restrict__ x,
    const float * __restrict__ next_w,
    float next_eps,
    float next_offset,
    uint2 * __restrict__ fq4_xt,
    tqllm_cuda::Fq4ActGrp * __restrict__ fq4_meta,
    int valid_rows,
    int n,
    bf16 * __restrict__ feat_dst,
    size_t feat_stride
) {
    __shared__ float smem[8];
    __shared__ alignas(16) uint32_t sm_w[8][64];
    __shared__ alignas(16) uint4 sm_raw[(MAX_N >> 8) * 22];

    const int tok = int(blockIdx.x);
    if (tok >= valid_rows) {
        tp_zero_fq4_pad_tok(fq4_xt, tok, n);
        return;
    }

    const size_t base = size_t(tok) * size_t(n);
    const auto * lf_v = reinterpret_cast<const float4 *>(local_f32 + base);
    const auto * pf_v = peer_f32 ? reinterpret_cast<const float4 *>(peer_f32 + base) : nullptr;
    auto * x_v = reinterpret_cast<uint4 *>(x + base);
    auto * feat_v = feat_dst ? reinterpret_cast<uint4 *>(feat_dst + size_t(tok) * feat_stride) : nullptr;
    const auto * pw_v = reinterpret_cast<const float4 *>(post_w);
    const auto * nw_v = reinterpret_cast<const float4 *>(next_w);
    const int tid = int(threadIdx.x);
    const int n_vec = n >> 3;
    constexpr int kMaxC = (MAX_N + 2047) / 2048;

    float cache[kMaxC][8];
    float sum_pr = 0.0f;
    if (use_sysmem_f16s) {
        const size_t u4_per_tok = size_t(n >> 8) * 22u;
        const uint4 * ph_u4 = reinterpret_cast<const uint4 *>(peer_f16s) + size_t(tok) * u4_per_tok;
        for (size_t u = size_t(tid); u < u4_per_tok; u += 256u) {
            sm_raw[u] = __ldcv(ph_u4 + u);
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < kMaxC; ++c) {
            const int v = c * 256 + tid;
            if (v < n_vec) {
                const float4 l0 = __ldg(lf_v + 2 * v);
                const float4 l1 = __ldg(lf_v + 2 * v + 1);
                float pf8[8];
                tp_unpack_bfp10_smem_v8(sm_raw, v, pf8);
                const float lf8[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float a = __bfloat162float(__float2bfloat16_rn(lf8[j] + pf8[j]));
                    cache[c][j] = a;
                    sum_pr += a * a;
                }
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < kMaxC; ++c) {
            const int v = c * 256 + tid;
            if (v < n_vec) {
                const float4 l0 = __ldg(lf_v + 2 * v);
                const float4 l1 = __ldg(lf_v + 2 * v + 1);
                const float4 p0 = __ldg(pf_v + 2 * v);
                const float4 p1 = __ldg(pf_v + 2 * v + 1);
                const float lf8[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
                const float pf8[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float a = __bfloat162float(__float2bfloat16_rn(lf8[j] + pf8[j]));
                    cache[c][j] = a;
                    sum_pr += a * a;
                }
            }
        }
    }
    const float inv_post = rsqrtf(tp_block_sum_256(sum_pr, smem) / float(n) + post_eps);

    float sum_x = 0.0f;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const uint4 ux = __ldg(x_v + v);
            const bf16 * bx = reinterpret_cast<const bf16 *>(&ux);
            const float4 w0 = __ldg(pw_v + 2 * v);
            const float4 w1 = __ldg(pw_v + 2 * v + 1);
            const float pw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            uint4 uo{};
            bf16 * bo = reinterpret_cast<bf16 *>(&uo);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bf16 po = __float2bfloat16_rn((pw[j] + post_offset) * (cache[c][j] * inv_post));
                const bf16 x_new = __float2bfloat16_rn(__bfloat162float(bx[j]) + __bfloat162float(po));
                bo[j] = x_new;
                const float xn = __bfloat162float(x_new);
                cache[c][j] = xn;
                sum_x += xn * xn;
            }
            x_v[v] = uo;
            if (feat_v) {
                feat_v[v] = uo;
            }
        }
    }
    const float inv_next = rsqrtf(tp_block_sum_256(sum_x, smem) / float(n) + next_eps);

    uint4 uh[kMaxC];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const float4 w0 = __ldg(nw_v + 2 * v);
            const float4 w1 = __ldg(nw_v + 2 * v + 1);
            const float nw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            __half * hp = reinterpret_cast<__half *>(&uh[c]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float scaled = (nw[j] + next_offset) * (cache[c][j] * inv_next);
                const __half h = __float2half_rn(__bfloat162float(__float2bfloat16_rn(scaled)));
                hp[j] = h;
                amax = fmaxf(amax, fabsf(__half2float(h)));
            }
        }
    }
    tp_quant_regs_to_fq4<kMaxC>(uh, amax, smem, sm_w, fq4_xt, fq4_meta, tok, n);
}

__global__ void __launch_bounds__(256) tp_post_resid_prenorm_prep_f32q16_k(
    const float * __restrict__ local_f32,
    const float * __restrict__ peer_f32,
    const __half * __restrict__ peer_f16s,
    bool use_sysmem_f16s,
    const float * __restrict__ post_w,
    float post_eps,
    float post_offset,
    bf16 * __restrict__ x,
    const float * __restrict__ next_w,
    float next_eps,
    float next_offset,
    void * __restrict__ next_out,
    uint2 * __restrict__ fq4_xt,
    tqllm_cuda::Fq4ActGrp * __restrict__ fq4_meta,
    bool emit_fq4,
    int valid_rows,
    int n,
    PrepOut next_mode,
    bf16 * __restrict__ feat_dst,
    size_t feat_stride
) {
    __shared__ float smem[8];
    union SharedRawOrX {
        uint4 raw[704];
        __half x[8192];
    };
    __shared__ alignas(16) SharedRawOrX sm_px;
    __half * sm_x = sm_px.x;
    __shared__ alignas(16) uint32_t sm_w[8][64];

    const int tok = int(blockIdx.x);
    if (tok >= valid_rows) {
        if (emit_fq4 && fq4_xt) {
            tp_zero_fq4_pad_tok(fq4_xt, tok, n);
        }
        return;
    }

    const size_t base = size_t(tok) * size_t(n);
    const float * lf = local_f32 + base;
    const float * pf = peer_f32 ? (peer_f32 + base) : nullptr;
    const __half * ph = peer_f16s ? (peer_f16s + base) : nullptr;
    bf16 * xr = x + base;
    bf16 * fr = feat_dst ? (feat_dst + size_t(tok) * feat_stride) : nullptr;

    float cache[32];
    float sum_pr = 0.0f;
    if (use_sysmem_f16s) {
        if ((n & 255) == 0 && n <= 8192) {
            const size_t u4_per_tok = size_t(n >> 8) * 22u;
            const uint4 * ph_u4 = reinterpret_cast<const uint4 *>(peer_f16s) + size_t(tok) * u4_per_tok;
            for (size_t u = size_t(threadIdx.x); u < u4_per_tok; u += 256u) {
                sm_px.raw[u] = __ldcv(ph_u4 + u);
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < 32; ++c) {
                const int i = c * 256 + int(threadIdx.x);
                if (i < n) {
                    float pf8[8];
                    tp_unpack_bfp10_smem_v8(sm_px.raw, i >> 3, pf8);
                    const float a = __bfloat162float(__float2bfloat16_rn(__ldg(lf + i) + pf8[i & 7]));
                    cache[c] = a;
                    sum_pr += a * a;
                }
            }
            __syncthreads();
        } else {
            const auto * ph_v = reinterpret_cast<const uint4 *>(ph);
#pragma unroll
            for (int c = 0; c < 32; ++c) {
                const int i = c * 256 + int(threadIdx.x);
                if (i < n) {
                    float pf8[8];
                    tp_unpack_bfp15x8(__ldcv(ph_v + (i >> 3)), pf8);
                    const float a = __bfloat162float(__float2bfloat16_rn(__ldg(lf + i) + pf8[i & 7]));
                    cache[c] = a;
                    sum_pr += a * a;
                }
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int i = c * 256 + int(threadIdx.x);
            if (i < n) {
                const float a = __bfloat162float(__float2bfloat16_rn(__ldg(lf + i) + __ldg(pf + i)));
                cache[c] = a;
                sum_pr += a * a;
            }
        }
    }
    const float inv_post = rsqrtf(tp_block_sum_256(sum_pr, smem) / float(n) + post_eps);

    if (!next_w || (!next_out && !emit_fq4)) {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int i = c * 256 + int(threadIdx.x);
            if (i < n) {
                const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (cache[c] * inv_post));
                const bf16 x_new = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
                xr[i] = x_new;
                if (fr) {
                    fr[i] = x_new;
                }
            }
        }
        return;
    }

    float sum_x = 0.0f;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const int i = c * 256 + int(threadIdx.x);
        if (i < n) {
            const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (cache[c] * inv_post));
            const bf16 x_new = __float2bfloat16_rn(__bfloat162float(xr[i]) + __bfloat162float(po));
            xr[i] = x_new;
            if (fr) {
                fr[i] = x_new;
            }
            const float xn = __bfloat162float(x_new);
            cache[c] = xn;
            sum_x += xn * xn;
        }
    }
    const float inv_next = rsqrtf(tp_block_sum_256(sum_x, smem) / float(n) + next_eps);

    if (emit_fq4) {
        float amax = 0.0f;
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int i = c * 256 + int(threadIdx.x);
            if (i < n) {
                const float scaled = (next_w[i] + next_offset) * (cache[c] * inv_next);
                const __half h = __float2half_rn(__bfloat162float(__float2bfloat16_rn(scaled)));
                sm_x[i] = h;
                amax = fmaxf(amax, fabsf(__half2float(h)));
            }
        }
        amax = tp_block_max_256(amax, smem);
        const float sx = __half2float(__float2half_rn(fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f)));
        const float inv = 1.0f / sx;

        const int tid = int(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int ng = n >> 8;
        const int nb32 = n >> 5;
        const int ab = tok >> 3;
        const int g = tok & 7;
        const int u_step = lane >> 2;
        const int t = lane & 3;
        tqllm_cuda::Fq4ActGrp * mr = fq4_meta + size_t(tok) * size_t(ng);

        for (int grp = warp; grp < ng; grp += 8) {
            const uint4 u = *reinterpret_cast<const uint4 *>(sm_x + grp * 256 + lane * 8);
            const __half * hp = reinterpret_cast<const __half *>(&u);
            uint32_t p_lo = 0u, p_hi = 0u;
            int s_lane = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0 = __float2int_rn(__half2float(hp[j]) * inv);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                s_lane += q0;
                p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q1 = __float2int_rn(__half2float(hp[4 + j]) * inv);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                s_lane += q1;
                p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
            }
            if (lane == 0) {
                mr[grp] = tqllm_cuda::Fq4ActGrp{sx, s_lane};
            }
            reinterpret_cast<uint2 *>(sm_w[warp])[lane] = make_uint2(p_lo, p_hi);
            __syncwarp();
            const uint32_t b0 = sm_w[warp][u_step * 8 + t];
            const uint32_t b1 = sm_w[warp][u_step * 8 + 4 + t];
            const size_t b32 = size_t(grp) * 8u + size_t(u_step);
            fq4_xt[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(b0, b1);
            __syncwarp();
        }
        return;
    }

    const int lane = int(threadIdx.x) & 31;
    if (next_mode == PrepOut::Bf16) {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int i = c * 256 + int(threadIdx.x);
            if (i < n) tp_emit_elem<PrepOut::Bf16>(next_out, base + size_t(i), (next_w[i] + next_offset) * (cache[c] * inv_next), lane);
        }
    } else if (next_mode == PrepOut::F16Plain) {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int i = c * 256 + int(threadIdx.x);
            if (i < n) tp_emit_elem<PrepOut::F16Plain>(next_out, base + size_t(i), (next_w[i] + next_offset) * (cache[c] * inv_next), lane);
        }
    } else if (next_mode == PrepOut::F16Tq3Rot32) {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int i = c * 256 + int(threadIdx.x);
            if (i < n) tp_emit_elem<PrepOut::F16Tq3Rot32>(next_out, base + size_t(i), (next_w[i] + next_offset) * (cache[c] * inv_next), lane);
        }
    } else {
        float * sm_rot = reinterpret_cast<float *>(sm_x);
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int i0 = c * 256;
            if (i0 < n) {
                const int i = i0 + int(threadIdx.x);
                const float scaled = (i < n) ? ((next_w[i] + next_offset) * (cache[c] * inv_next)) : 0.0f;
                tp_emit_tq4_256(static_cast<__half *>(next_out), base, i0, n, scaled, sm_rot);
            }
        }
    }
}

}  // namespace

void tp_stage_sysmem_f16s(const float * src_f32, __half * dst_f16s, int rows, int n, cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 255) == 0 && n <= 8192) {
        const size_t total_grp256 = size_t(rows) * size_t(n >> 8);
        const size_t blocks = (total_grp256 + 7u) / 8u;
        tp_stage_sysmem_bfp10_warp_k<<<unsigned(std::max<size_t>(1u, blocks)), 256, 0, s>>>(
            reinterpret_cast<const float4 *>(src_f32), reinterpret_cast<uint4 *>(dst_f16s), total_grp256);
        return;
    }
    const size_t n_elem = size_t(rows) * size_t(n);
    const size_t n_u4 = n_elem >> 3;
    const size_t blocks = (std::max(n_u4, n_elem - n_u4 * 8u) + 255u) / 256u;
    tp_stage_sysmem_f16s_k<<<unsigned(std::max<size_t>(1u, blocks)), 256, 0, s>>>(
        reinterpret_cast<const float4 *>(src_f32), reinterpret_cast<uint4 *>(dst_f16s), n_u4, n_elem);
}

void tp_post_resid_prenorm_prep_f32q16(const float * local_f32, const float * peer_f32,
                                       const __half * peer_f16s, bool use_sysmem_f16s,
                                       const float * post_w, float post_eps, float post_offset,
                                       bf16 * x, const float * next_w, float next_eps, float next_offset,
                                       void * next_out, void * fq4_xt, void * fq4_meta, bool emit_fq4,
                                       int rows, int n, PrepOut next_mode, cudaStream_t s,
                                       bf16 * feat_dst, size_t feat_stride) {
    if (rows <= 0 || n <= 0) return;
    const unsigned grid = emit_fq4 ? ((rows <= 8) ? 8u : 16u) : unsigned(rows);
    const bool feat_aligned = !feat_dst || (((feat_stride & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(feat_dst) & 15u) == 0u));
    if (emit_fq4 && next_w && fq4_xt && fq4_meta && (n & 255) == 0 && n <= 8192 && feat_aligned) {
        if (n <= 4096) {
            tp_post_resid_prenorm_prep_fq4_fast_k<4096><<<grid, 256, 0, s>>>(
                local_f32, peer_f32, peer_f16s, use_sysmem_f16s,
                post_w, post_eps, post_offset, x, next_w, next_eps, next_offset,
                static_cast<uint2 *>(fq4_xt), static_cast<tqllm_cuda::Fq4ActGrp *>(fq4_meta),
                rows, n, feat_dst, feat_stride);
        } else if (n <= 5120) {
            tp_post_resid_prenorm_prep_fq4_fast_k<5120><<<grid, 256, 0, s>>>(
                local_f32, peer_f32, peer_f16s, use_sysmem_f16s,
                post_w, post_eps, post_offset, x, next_w, next_eps, next_offset,
                static_cast<uint2 *>(fq4_xt), static_cast<tqllm_cuda::Fq4ActGrp *>(fq4_meta),
                rows, n, feat_dst, feat_stride);
        } else {
            tp_post_resid_prenorm_prep_fq4_fast_k<8192><<<grid, 256, 0, s>>>(
                local_f32, peer_f32, peer_f16s, use_sysmem_f16s,
                post_w, post_eps, post_offset, x, next_w, next_eps, next_offset,
                static_cast<uint2 *>(fq4_xt), static_cast<tqllm_cuda::Fq4ActGrp *>(fq4_meta),
                rows, n, feat_dst, feat_stride);
        }
        return;
    }
    tp_post_resid_prenorm_prep_f32q16_k<<<grid, 256, 0, s>>>(
        local_f32, peer_f32, peer_f16s, use_sysmem_f16s,
        post_w, post_eps, post_offset, x, next_w, next_eps, next_offset,
        next_out, static_cast<uint2 *>(fq4_xt), static_cast<tqllm_cuda::Fq4ActGrp *>(fq4_meta),
        emit_fq4, rows, n, next_mode, feat_dst, feat_stride);
}

namespace {

template <int MAX_C>
__device__ __forceinline__ void muse_quant_regs_to_fq4(
    const uint4 uh[MAX_C],
    float amax_thread,
    float * smem8,
    uint32_t sm_w[8][64],
    uint2 * x_tiles,
    tqllm_cuda::Fq4ActGrp * meta,
    int tok,
    int n
) {
    const float amax = tp_block_max_256(amax_thread, smem8);
    const float sx = __half2float(__float2half_rn(fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f)));
    const float inv = 1.0f / sx;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ng = n >> 8;
    const int nb32 = n >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    tqllm_cuda::Fq4ActGrp * mr = meta + size_t(tok) * size_t(ng);

#pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int grp = c * 8 + warp;
        if (grp < ng) {
            const __half * hp = reinterpret_cast<const __half *>(&uh[c]);
            uint32_t p_lo = 0u, p_hi = 0u;
            int s_lane = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0 = __float2int_rn(__half2float(hp[j]) * inv);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                s_lane += q0;
                p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q1 = __float2int_rn(__half2float(hp[4 + j]) * inv);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                s_lane += q1;
                p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
            }
            if (lane == 0) {
                mr[grp] = tqllm_cuda::Fq4ActGrp{sx, s_lane};
            }
            reinterpret_cast<uint2 *>(sm_w[warp])[lane] = make_uint2(p_lo, p_hi);
            __syncwarp();
            const uint32_t b0 = sm_w[warp][u_step * 8 + t];
            const uint32_t b1 = sm_w[warp][u_step * 8 + 4 + t];
            const size_t b32 = size_t(grp) * 8u + size_t(u_step);
            x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(b0, b1);
            __syncwarp();
        }
    }
}

__global__ void __launch_bounds__(256) muse_rms_scaleless_and_prenorm_fq4_k(
    bf16 * __restrict__ x,
    const float * __restrict__ attn_norm_w,
    uint2 * __restrict__ x_tiles,
    tqllm_cuda::Fq4ActGrp * __restrict__ meta,
    int valid_rows,
    int n,
    float eps,
    float offset
) {
    __shared__ float smem[8];
    __shared__ alignas(16) uint32_t sm_w[8][64];
    const int tok = int(blockIdx.x);
    if (tok >= valid_rows) {
        tp_zero_fq4_pad_tok(x_tiles, tok, n);
        return;
    }
    auto * x_v = reinterpret_cast<uint4 *>(x + size_t(tok) * size_t(n));
    const auto * nw_v = reinterpret_cast<const float4 *>(attn_norm_w);
    const int tid = int(threadIdx.x);
    const int n_vec = n >> 3;

    float cache[4][8];
    float sum0 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const uint4 ux = __ldg(x_v + v);
            const bf16 * bx = reinterpret_cast<const bf16 *>(&ux);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = __bfloat162float(bx[j]);
                cache[c][j] = a;
                sum0 += a * a;
            }
        }
    }
    const float inv0 = rsqrtf(tp_block_sum_256(sum0, smem) / float(n) + eps);

    float sum1 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            uint4 uo{};
            bf16 * bo = reinterpret_cast<bf16 *>(&uo);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bf16 xb = __float2bfloat16_rn(cache[c][j] * inv0);
                bo[j] = xb;
                const float xn = __bfloat162float(xb);
                cache[c][j] = xn;
                sum1 += xn * xn;
            }
            x_v[v] = uo;
        }
    }
    const float inv1 = rsqrtf(tp_block_sum_256(sum1, smem) / float(n) + eps);

    uint4 uh[4];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const float4 w0 = __ldg(nw_v + v * 2);
            const float4 w1 = __ldg(nw_v + v * 2 + 1);
            const float nw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            __half * hp = reinterpret_cast<__half *>(&uh[c]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float scaled = (nw[j] + offset) * (cache[c][j] * inv1);
                const __half h = __float2half_rn(__bfloat162float(__float2bfloat16_rn(scaled)));
                hp[j] = h;
                amax = fmaxf(amax, fabsf(__half2float(h)));
            }
        }
    }
    muse_quant_regs_to_fq4<4>(uh, amax, smem, sm_w, x_tiles, meta, tok, n);
}

template <int MAX_C>
__global__ void __launch_bounds__(256) muse_rms_centered_prep_fq4_k(
    const bf16 * __restrict__ x,
    const float * __restrict__ w,
    uint2 * __restrict__ x_tiles,
    tqllm_cuda::Fq4ActGrp * __restrict__ meta,
    int valid_rows,
    int n,
    float eps,
    float offset
) {
    __shared__ float smem[8];
    __shared__ alignas(16) uint32_t sm_w[8][64];
    const int tok = int(blockIdx.x);
    if (tok >= valid_rows) {
        tp_zero_fq4_pad_tok(x_tiles, tok, n);
        return;
    }
    const auto * x_v = reinterpret_cast<const uint4 *>(x + size_t(tok) * size_t(n));
    const auto * nw_v = reinterpret_cast<const float4 *>(w);
    const int tid = int(threadIdx.x);
    const int n_vec = n >> 3;

    float cache[MAX_C][8];
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const uint4 ux = __ldg(x_v + v);
            const bf16 * bx = reinterpret_cast<const bf16 *>(&ux);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = __bfloat162float(bx[j]);
                cache[c][j] = a;
                sum += a * a;
            }
        }
    }
    const float inv = rsqrtf(tp_block_sum_256(sum, smem) / float(n) + eps);

    uint4 uh[MAX_C];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const float4 w0 = __ldg(nw_v + v * 2);
            const float4 w1 = __ldg(nw_v + v * 2 + 1);
            const float nw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            __half * hp = reinterpret_cast<__half *>(&uh[c]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float scaled = (nw[j] + offset) * (cache[c][j] * inv);
                const __half h = __float2half_rn(__bfloat162float(__float2bfloat16_rn(scaled)));
                hp[j] = h;
                amax = fmaxf(amax, fabsf(__half2float(h)));
            }
        }
    }
    muse_quant_regs_to_fq4<MAX_C>(uh, amax, smem, sm_w, x_tiles, meta, tok, n);
}

template <int MAX_C>
__global__ void __launch_bounds__(256) muse_post_resid_prenorm_prep_fq4_k(
    const bf16 * __restrict__ pr,
    const float * __restrict__ post_w,
    float post_eps,
    float post_offset,
    bf16 * __restrict__ x,
    const float * __restrict__ next_w,
    float next_eps,
    float next_offset,
    uint2 * __restrict__ x_tiles,
    tqllm_cuda::Fq4ActGrp * __restrict__ meta,
    int valid_rows,
    int n,
    bf16 * __restrict__ feat_dst,
    size_t feat_stride
) {
    __shared__ float smem[8];
    __shared__ alignas(16) uint32_t sm_w[8][64];
    const int tok = int(blockIdx.x);
    if (tok >= valid_rows) {
        tp_zero_fq4_pad_tok(x_tiles, tok, n);
        return;
    }
    const size_t base = size_t(tok) * size_t(n);
    const auto * pr_v = reinterpret_cast<const uint4 *>(pr + base);
    auto * x_v = reinterpret_cast<uint4 *>(x + base);
    auto * feat_v = feat_dst ? reinterpret_cast<uint4 *>(feat_dst + size_t(tok) * feat_stride) : nullptr;
    const auto * pw_v = reinterpret_cast<const float4 *>(post_w);
    const auto * nw_v = reinterpret_cast<const float4 *>(next_w);
    const int tid = int(threadIdx.x);
    const int n_vec = n >> 3;

    float cache[MAX_C][8];
    float sum_pr = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const uint4 up = __ldg(pr_v + v);
            const bf16 * bp = reinterpret_cast<const bf16 *>(&up);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = __bfloat162float(bp[j]);
                cache[c][j] = a;
                sum_pr += a * a;
            }
        }
    }
    const float inv_post = rsqrtf(tp_block_sum_256(sum_pr, smem) / float(n) + post_eps);

    float sum_x = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const uint4 ux = __ldg(x_v + v);
            const bf16 * bx = reinterpret_cast<const bf16 *>(&ux);
            const float4 w0 = __ldg(pw_v + v * 2);
            const float4 w1 = __ldg(pw_v + v * 2 + 1);
            const float pw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            uint4 uo{};
            bf16 * bo = reinterpret_cast<bf16 *>(&uo);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bf16 po = __float2bfloat16_rn((pw[j] + post_offset) * (cache[c][j] * inv_post));
                const bf16 x_new = __float2bfloat16_rn(__bfloat162float(bx[j]) + __bfloat162float(po));
                bo[j] = x_new;
                const float xn = __bfloat162float(x_new);
                cache[c][j] = xn;
                sum_x += xn * xn;
            }
            x_v[v] = uo;
            if (feat_v) {
                feat_v[v] = uo;
            }
        }
    }
    const float inv_next = rsqrtf(tp_block_sum_256(sum_x, smem) / float(n) + next_eps);

    uint4 uh[MAX_C];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int v = c * 256 + tid;
        if (v < n_vec) {
            const float4 w0 = __ldg(nw_v + v * 2);
            const float4 w1 = __ldg(nw_v + v * 2 + 1);
            const float nw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            __half * hp = reinterpret_cast<__half *>(&uh[c]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float scaled = (nw[j] + next_offset) * (cache[c][j] * inv_next);
                const __half h = __float2half_rn(__bfloat162float(__float2bfloat16_rn(scaled)));
                hp[j] = h;
                amax = fmaxf(amax, fabsf(__half2float(h)));
            }
        }
    }
    muse_quant_regs_to_fq4<MAX_C>(uh, amax, smem, sm_w, x_tiles, meta, tok, n);
}

// Pass 1 of multi-CTA SwiGLU -> FQ4: 4 warps = 4 groups of 256 elements per CTA (320 CTAs across 82 SMs at M=16, FF=19968).
__global__ void __launch_bounds__(128) muse_swiglu_f16_part_k(
    const bf16 * __restrict__ gate_in,
    const bf16 * __restrict__ up_in,
    size_t in_stride,
    __half * __restrict__ f16_out,
    float * __restrict__ part_amax,
    int ff
) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int grp = int(blockIdx.x) * 4 + warp;
    const int tok = int(blockIdx.y);
    const int ng = ff >> 8;
    if (grp >= ng) return;

    const size_t row_off = size_t(tok) * in_stride + size_t(grp) * 256u + size_t(lane) * 8u;
    const uint4 gv = __ldg(reinterpret_cast<const uint4 *>(gate_in + row_off));
    const uint4 uv = __ldg(reinterpret_cast<const uint4 *>(up_in + row_off));
    const bf16 * gb = reinterpret_cast<const bf16 *>(&gv);
    const bf16 * ub = reinterpret_cast<const bf16 *>(&uv);

    uint4 hv{};
    __half * hp = reinterpret_cast<__half *>(&hv);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = __bfloat162float(gb[j]);
        const float u = __bfloat162float(ub[j]);
        const float val = (a / (1.0f + expf(-a))) * u;
        const __half h = __float2half_rn(__bfloat162float(__float2bfloat16_rn(val)));
        hp[j] = h;
        amax = fmaxf(amax, fabsf(__half2float(h)));
    }
    *reinterpret_cast<uint4 *>(f16_out + size_t(tok) * size_t(ff) + size_t(grp) * 256u + size_t(lane) * 8u) = hv;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) {
        part_amax[size_t(tok) * size_t(ng) + size_t(grp)] = amax;
    }
}

__global__ void __launch_bounds__(128) muse_reduce_part_amax_k(
    const float * __restrict__ part_amax,
    float * __restrict__ out_amax,
    int ng,
    bool sysmem_out
) {
    __shared__ float sm_f[4];
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float amax = (tid < ng) ? __ldg(part_amax + size_t(tok) * size_t(ng) + size_t(tid)) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) {
        sm_f[warp] = amax;
    }
    __syncthreads();
    if (tid == 0) {
        const float m0 = fmaxf(sm_f[0], sm_f[1]);
        const float m1 = fmaxf(sm_f[2], sm_f[3]);
        const float total = fmaxf(m0, m1);
        if (sysmem_out) {
            __stwt(out_amax + tok, total);
        } else {
            out_amax[tok] = total;
        }
    }
}

// Pass 2 of multi-CTA SwiGLU -> FQ4: 8 warps = 8 groups per CTA (160 CTAs across 82 SMs, reads hot L2 f16_out).
__global__ void __launch_bounds__(256) muse_quant_f16_from_part_k(
    const __half * __restrict__ f16_in,
    const float * __restrict__ part_amax,
    const float * __restrict__ peer_amax,
    bool sysmem_peer,
    uint2 * __restrict__ x_tiles,
    tqllm_cuda::Fq4ActGrp * __restrict__ meta,
    int valid_rows,
    int ff
) {
    __shared__ float sm_f[8];
    __shared__ alignas(16) uint32_t sm_w[8][64];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = int(blockIdx.x) * 8 + warp;
    const int tok = int(blockIdx.y);
    const int ng = ff >> 8;
    const int nb32 = ff >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    const size_t b32 = size_t(grp) * 8u + size_t(u_step);

    if (tok >= valid_rows) {
        if (grp < ng) {
            x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(0u, 0u);
        }
        return;
    }

    const float pv = (tid < ng) ? __ldg(part_amax + size_t(tok) * size_t(ng) + size_t(tid)) : 0.0f;
    float amax = tp_block_max_256(pv, sm_f);
    if (peer_amax) {
        const float pam = sysmem_peer ? __ldcv(peer_amax + tok) : __ldg(peer_amax + tok);
        amax = fmaxf(amax, pam);
    }
    if (grp >= ng) return;

    const float sx = __half2float(__float2half_rn(fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f)));
    const float inv = 1.0f / sx;

    const uint4 u = __ldg(reinterpret_cast<const uint4 *>(f16_in + size_t(tok) * size_t(ff) + size_t(grp) * 256u + size_t(lane) * 8u));
    const __half * hp = reinterpret_cast<const __half *>(&u);
    uint32_t p_lo = 0u, p_hi = 0u;
    int s_lane = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q0 = __float2int_rn(__half2float(hp[j]) * inv);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        s_lane += q0;
        p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q1 = __float2int_rn(__half2float(hp[4 + j]) * inv);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        s_lane += q1;
        p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
    }
    if (lane == 0) {
        meta[size_t(tok) * size_t(ng) + size_t(grp)] = tqllm_cuda::Fq4ActGrp{sx, s_lane};
    }
    reinterpret_cast<uint2 *>(sm_w[warp])[lane] = make_uint2(p_lo, p_hi);
    __syncwarp();
    const uint32_t b0 = sm_w[warp][u_step * 8 + t];
    const uint32_t b1 = sm_w[warp][u_step * 8 + 4 + t];
    x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(b0, b1);
}

}  // namespace

void rms_scaleless_and_prenorm_fq4(bf16 * x, const float * attn_norm_w, void * x_tiles, void * act_meta,
                                   int rows, int n, float eps, float offset, cudaStream_t s) {
    if (rows <= 0) return;
    const unsigned pad_b = (rows <= 8) ? 8u : 16u;
    muse_rms_scaleless_and_prenorm_fq4_k<<<pad_b, 256, 0, s>>>(
        x, attn_norm_w, static_cast<uint2 *>(x_tiles), static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta),
        rows, n, eps, offset);
}

void rms_centered_prep_fq4(const bf16 * x, const float * w, void * x_tiles, void * act_meta,
                           int rows, int n, float eps, float offset, cudaStream_t s) {
    if (rows <= 0) return;
    const unsigned pad_b = (rows <= 8) ? 8u : 16u;
    if (n <= 4096) {
        muse_rms_centered_prep_fq4_k<2><<<pad_b, 256, 0, s>>>(
            x, w, static_cast<uint2 *>(x_tiles), static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta),
            rows, n, eps, offset);
    } else if (n <= 6144) {
        muse_rms_centered_prep_fq4_k<3><<<pad_b, 256, 0, s>>>(
            x, w, static_cast<uint2 *>(x_tiles), static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta),
            rows, n, eps, offset);
    } else {
        muse_rms_centered_prep_fq4_k<4><<<pad_b, 256, 0, s>>>(
            x, w, static_cast<uint2 *>(x_tiles), static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta),
            rows, n, eps, offset);
    }
}

void post_resid_prenorm_prep_fq4(const bf16 * pr, const float * post_w, float post_eps, float post_offset,
                                 bf16 * x, const float * next_w, float next_eps, float next_offset,
                                 void * x_tiles, void * act_meta, int rows, int n, cudaStream_t s,
                                 bf16 * feat_dst, size_t feat_stride) {
    if (rows <= 0) return;
    const unsigned pad_b = (rows <= 8) ? 8u : 16u;
    if (n <= 4096) {
        muse_post_resid_prenorm_prep_fq4_k<2><<<pad_b, 256, 0, s>>>(
            pr, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset,
            static_cast<uint2 *>(x_tiles), static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta),
            rows, n, feat_dst, feat_stride);
    } else if (n <= 6144) {
        muse_post_resid_prenorm_prep_fq4_k<3><<<pad_b, 256, 0, s>>>(
            pr, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset,
            static_cast<uint2 *>(x_tiles), static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta),
            rows, n, feat_dst, feat_stride);
    } else {
        muse_post_resid_prenorm_prep_fq4_k<4><<<pad_b, 256, 0, s>>>(
            pr, post_w, post_eps, post_offset, x, next_w, next_eps, next_offset,
            static_cast<uint2 *>(x_tiles), static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta),
            rows, n, feat_dst, feat_stride);
    }
}

void swiglu_prep_fq4(const bf16 * gate_in, const bf16 * up_in, size_t in_stride,
                     void * x_tiles, void * act_meta, void * scratch_f16, int rows, int ff, cudaStream_t s) {
    if (rows <= 0) return;
    const unsigned pad_b = (rows <= 8) ? 8u : 16u;
    const int ng = ff >> 8;
    auto * f16_buf = static_cast<__half *>(scratch_f16);
    auto * part_amax = reinterpret_cast<float *>(f16_buf + 16u * size_t(ff));
    muse_swiglu_f16_part_k<<<dim3(unsigned((ng + 3) / 4), unsigned(rows)), 128, 0, s>>>(
        gate_in, up_in, in_stride, f16_buf, part_amax, ff);
    muse_quant_f16_from_part_k<<<dim3(unsigned((ng + 7) / 8), pad_b), 256, 0, s>>>(
        f16_buf, part_amax, nullptr, false, static_cast<uint2 *>(x_tiles),
        static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta), rows, ff);
}

void swiglu_prep_fq4_part1(const bf16 * gate_in, const bf16 * up_in, size_t in_stride,
                           void * scratch_f16, float * local_amax_out, bool sysmem_out,
                           int rows, int ff, cudaStream_t s) {
    if (rows <= 0) return;
    const int ng = ff >> 8;
    auto * f16_buf = static_cast<__half *>(scratch_f16);
    auto * part_amax = reinterpret_cast<float *>(f16_buf + 16u * size_t(ff));
    muse_swiglu_f16_part_k<<<dim3(unsigned((ng + 3) / 4), unsigned(rows)), 128, 0, s>>>(
        gate_in, up_in, in_stride, f16_buf, part_amax, ff);
    if (local_amax_out) {
        muse_reduce_part_amax_k<<<unsigned(rows), 128, 0, s>>>(part_amax, local_amax_out, ng, sysmem_out);
    }
}

void swiglu_prep_fq4_part2(const void * scratch_f16, const float * peer_amax, bool sysmem_peer,
                           void * x_tiles, void * act_meta, int rows, int ff, cudaStream_t s) {
    if (rows <= 0) return;
    const unsigned pad_b = (rows <= 8) ? 8u : 16u;
    const int ng = ff >> 8;
    const auto * f16_buf = static_cast<const __half *>(scratch_f16);
    const auto * part_amax = reinterpret_cast<const float *>(f16_buf + 16u * size_t(ff));
    muse_quant_f16_from_part_k<<<dim3(unsigned((ng + 7) / 8), pad_b), 256, 0, s>>>(
        f16_buf, part_amax, peer_amax, sysmem_peer, static_cast<uint2 *>(x_tiles),
        static_cast<tqllm_cuda::Fq4ActGrp *>(act_meta), rows, ff);
}

}  // namespace tqllm_muse
