// GGML_FQ4 (type 325) CUDA kernels: dynamic INT8 activation x packed INT4 weight 2D-tiled m16n8k32 Tensor-Core matvec,
// fused greedy vocab argmax, native quantized embedding gather, FP16 dequant, and direct INT8 prefill dequant (sm_80+).
#include "common.cuh"
#include "device_caps.hpp"
#include "quant_kernels.cuh"

#include <array>
#include <cfloat>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace {

using tqllm_cuda::Fq4ActGrp;

__device__ __forceinline__ Fq4ActGrp load_act_grp(const Fq4ActGrp * p) {
    const uint2 u = __ldg(reinterpret_cast<const uint2 *>(p));
    return Fq4ActGrp{__uint_as_float(u.x), int32_t(u.y)};
}

struct Fq4DevScratch {
    cudaStream_t stream = nullptr;
    bool bound = false;
    int8_t * xq = nullptr;
    Fq4ActGrp * meta = nullptr;
    float * part_amax = nullptr;
    size_t xq_cap = 0;
    size_t meta_cap = 0;
};

std::mutex & fq4_scratch_mutex() {
    static std::mutex m;
    return m;
}

std::array<std::array<Fq4DevScratch, 8>, 16> & fq4_scratch_table() {
    static std::array<std::array<Fq4DevScratch, 8>, 16> t{};
    return t;
}

std::array<uint32_t, 16> & fq4_scratch_next() {
    static std::array<uint32_t, 16> n{};
    return n;
}

Fq4DevScratch get_fq4_scratch(int cols, int tokens, cudaStream_t stream = nullptr) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        throw std::runtime_error("fq4: invalid CUDA device index");
    }
    const int pad_tokens = (tokens <= 16) ? 16 : ((tokens <= 512) ? 512 : tokens);
    const int pad_cols = (tokens <= 16 || cols >= 20480) ? cols : 20480;
    const size_t need_xq = size_t(pad_tokens) * size_t(pad_cols);
    const size_t need_meta = size_t(pad_tokens) * size_t(pad_cols >> 8);
    auto & tbl = fq4_scratch_table()[size_t(dev)];
    std::lock_guard<std::mutex> lk(fq4_scratch_mutex());
    int slot = -1;
    for (int i = 0; i < 8; ++i) {
        if (tbl[size_t(i)].bound && tbl[size_t(i)].stream == stream) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        slot = int(fq4_scratch_next()[size_t(dev)]++ & 7u);
        tbl[size_t(slot)].stream = stream;
        tbl[size_t(slot)].bound = true;
    }
    Fq4DevScratch & s = tbl[size_t(slot)];
    if (need_xq > s.xq_cap || need_meta > s.meta_cap) {
        const size_t new_xq = need_xq > s.xq_cap ? need_xq : s.xq_cap;
        const size_t new_meta = need_meta > s.meta_cap ? need_meta : s.meta_cap;
        int8_t * nq = nullptr;
        Fq4ActGrp * nm = nullptr;
        if (cudaMalloc(&nq, new_xq) != cudaSuccess ||
            cudaMalloc(&nm, new_meta * (sizeof(Fq4ActGrp) + sizeof(float))) != cudaSuccess) {
            if (nq) cudaFree(nq);
            if (nm) cudaFree(nm);
            (void) cudaGetLastError();
            throw std::runtime_error("fq4: scratch allocation failed");
        }
        if (s.xq || s.meta) {
            (void) cudaDeviceSynchronize();
            if (s.xq) cudaFree(s.xq);
            if (s.meta) cudaFree(s.meta);
        }
        s.xq = nq;
        s.meta = nm;
        s.part_amax = reinterpret_cast<float *>(nm + new_meta);
        s.xq_cap = new_xq;
        s.meta_cap = new_meta;
    }
    return s;
}

__device__ __forceinline__ float block_max_256(float v, float * sm) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if ((threadIdx.x & 31) == 0) {
        sm[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float m = sm[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        m = fmaxf(m, sm[w]);
    }
    __syncthreads();
    return m;
}

template <typename InT>
__device__ __forceinline__ void unpack_vec8_f32(uint4 u, float fv[8]);

template <>
__device__ __forceinline__ void unpack_vec8_f32<__half>(uint4 u, float fv[8]) {
    const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        fv[2 * j] = f.x;
        fv[2 * j + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void unpack_vec8_f32<__nv_bfloat16>(uint4 u, float fv[8]) {
    const __nv_bfloat16 * b = reinterpret_cast<const __nv_bfloat16 *>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        fv[j] = __bfloat162float(b[j]);
    }
}

__global__ void __launch_bounds__(256) fq4_row_amax_h_k(
    const __half * __restrict__ x,
    float * __restrict__ out_amax,
    int k,
    bool sysmem_out
) {
    __shared__ float sm_f[8];
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const auto * xr_v = reinterpret_cast<const uint4 *>(x + size_t(tok) * size_t(k));
    const int n_vec = k >> 3;
    float amax = 0.0f;
    for (int v = tid; v < n_vec; v += 256) {
        float fv[8];
        unpack_vec8_f32<__half>(__ldg(xr_v + v), fv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            amax = fmaxf(amax, fabsf(fv[j]));
        }
    }
    amax = block_max_256(amax, sm_f);
    if (tid == 0) {
        if (sysmem_out) {
            __stwt(out_amax + tok, amax);
        } else {
            out_amax[tok] = amax;
        }
    }
}

// Target QAT dynamic per-token symmetric INT8 activation quantization + 1-warp-per-group uint2 B-fragment pre-tiling.
template <typename InT>
__global__ void __launch_bounds__(256) fq4_quant_act_token_k(
    const InT * __restrict__ x,
    uint2 * __restrict__ x_tiles,
    Fq4ActGrp * __restrict__ meta,
    int k,
    int valid_tokens,
    const float * __restrict__ peer_amax,
    bool sysmem_peer
) {
    __shared__ float sm_f[8];
    __shared__ alignas(16) uint32_t sm_w[8][64];
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ng = k >> 8;
    const int nb32 = k >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;

    if (tok >= valid_tokens) {
        const int u_step = lane >> 2;
        const int t = lane & 3;
        for (int grp = warp; grp < ng; grp += 8) {
            const size_t b32 = size_t(grp) * 8u + size_t(u_step);
            x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(0u, 0u);
        }
        return;
    }

    const InT * xr = x + size_t(tok) * size_t(k);
    const auto * xr_v = reinterpret_cast<const uint4 *>(xr);
    const int n_vec = k >> 3;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    Fq4ActGrp * mr = meta + size_t(tok) * size_t(ng);

    if (ng <= 32) {
        float fv_reg[4][8];
        float amax = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int v = c * 256 + tid;
            if (v < n_vec) {
                unpack_vec8_f32<InT>(__ldg(xr_v + v), fv_reg[c]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    amax = fmaxf(amax, fabsf(fv_reg[c][j]));
                }
            }
        }
        amax = block_max_256(amax, sm_f);
        if (peer_amax) {
            const float pam = sysmem_peer ? __ldcv(peer_amax + tok) : __ldg(peer_amax + tok);
            amax = fmaxf(amax, pam);
        }
        const float sx = __half2float(__float2half_rn(fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f)));
        const float inv = 1.0f / sx;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int grp = c * 8 + warp;
            if (grp < ng) {
                uint32_t p_lo = 0u, p_hi = 0u;
                int s_lane = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int q0 = __float2int_rn(fv_reg[c][j] * inv);
                    q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                    s_lane += q0;
                    p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int q1 = __float2int_rn(fv_reg[c][4 + j] * inv);
                    q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                    s_lane += q1;
                    p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
                }
                if (lane == 0) {
                    mr[grp] = Fq4ActGrp{sx, s_lane};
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
        return;
    }

    float amax = 0.0f;
    for (int v = tid; v < n_vec; v += 256) {
        float fv[8];
        unpack_vec8_f32<InT>(__ldg(xr_v + v), fv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            amax = fmaxf(amax, fabsf(fv[j]));
        }
    }
    amax = block_max_256(amax, sm_f);
    if (peer_amax) {
        const float pam = sysmem_peer ? __ldcv(peer_amax + tok) : __ldg(peer_amax + tok);
        amax = fmaxf(amax, pam);
    }
    const float sx = __half2float(__float2half_rn(fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f)));
    const float inv = 1.0f / sx;

    for (int grp = warp; grp < ng; grp += 8) {
        float fv[8];
        unpack_vec8_f32<InT>(__ldg(xr_v + size_t(grp) * 32u + size_t(lane)), fv);
        uint32_t p_lo = 0u, p_hi = 0u;
        int s_lane = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q0 = __float2int_rn(fv[j] * inv);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            s_lane += q0;
            p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q1 = __float2int_rn(fv[4 + j] * inv);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
            s_lane += q1;
            p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
        }
        if (lane == 0) {
            mr[grp] = Fq4ActGrp{sx, s_lane};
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

// Multi-CTA per-256-group partial amax pass (4 warps = 4 groups per CTA, zero smem, zero syncthreads).
template <typename InT>
__global__ void __launch_bounds__(128) fq4_part_amax_k(
    const InT * __restrict__ x,
    float * __restrict__ part_amax,
    int k
) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int grp = int(blockIdx.x) * 4 + warp;
    const int tok = int(blockIdx.y);
    const int ng = k >> 8;
    if (grp >= ng) return;
    const auto * xr_v = reinterpret_cast<const uint4 *>(x + size_t(tok) * size_t(k));
    float fv[8];
    unpack_vec8_f32<InT>(__ldg(xr_v + size_t(grp) * 32u + size_t(lane)), fv);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fabsf(fv[j]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) {
        part_amax[size_t(tok) * size_t(ng) + size_t(grp)] = amax;
    }
}

// Multi-CTA per-token INT8 quantizer from precomputed row amax or per-group part_amax (8 groups = 8 warps per CTA).
template <typename InT>
__global__ void __launch_bounds__(256) fq4_quant_from_part_k(
    const InT * __restrict__ x,
    uint2 * __restrict__ x_tiles,
    Fq4ActGrp * __restrict__ meta,
    const float * __restrict__ part_amax,
    const float * __restrict__ local_amax,
    bool sysmem_local,
    const float * __restrict__ peer_amax,
    bool sysmem_peer,
    int k,
    int valid_tokens
) {
    __shared__ float sm_f[8];
    __shared__ alignas(16) uint32_t sm_w[8][64];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = int(blockIdx.x) * 8 + warp;
    const int tok = int(blockIdx.y);
    const int ng = k >> 8;
    const int nb32 = k >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    const size_t b32 = size_t(grp) * 8u + size_t(u_step);

    if (tok >= valid_tokens) {
        if (grp < ng) {
            x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(0u, 0u);
        }
        return;
    }

    float amax = 0.0f;
    if (local_amax) {
        amax = sysmem_local ? __ldcv(local_amax + tok) : __ldg(local_amax + tok);
    } else {
        float pv = (tid < ng) ? __ldg(part_amax + size_t(tok) * size_t(ng) + size_t(tid)) : 0.0f;
        amax = block_max_256(pv, sm_f);
    }
    if (peer_amax) {
        const float pam = sysmem_peer ? __ldcv(peer_amax + tok) : __ldg(peer_amax + tok);
        amax = fmaxf(amax, pam);
    }
    if (grp >= ng) return;

    const float sx = __half2float(__float2half_rn(fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f)));
    const float inv = 1.0f / sx;

    const auto * xr_v = reinterpret_cast<const uint4 *>(x + size_t(tok) * size_t(k));
    float fv[8];
    unpack_vec8_f32<InT>(__ldg(xr_v + size_t(grp) * 32u + size_t(lane)), fv);
    uint32_t p_lo = 0u, p_hi = 0u;
    int s_lane = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q0 = __float2int_rn(fv[j] * inv);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        s_lane += q0;
        p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q1 = __float2int_rn(fv[4 + j] * inv);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        s_lane += q1;
        p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
    }
    if (lane == 0) {
        meta[size_t(tok) * size_t(ng) + size_t(grp)] = Fq4ActGrp{sx, s_lane};
    }
    reinterpret_cast<uint2 *>(sm_w[warp])[lane] = make_uint2(p_lo, p_hi);
    __syncwarp();
    const uint32_t b0 = sm_w[warp][u_step * 8 + t];
    const uint32_t b1 = sm_w[warp][u_step * 8 + 4 + t];
    x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(b0, b1);
}

// Per-256-group dynamic symmetric INT8 activation quantization (8 groups = 8 warps per CTA, zero __syncthreads).
template <typename InT>
__global__ void __launch_bounds__(256) fq4_quant_act_group_k(
    const InT * __restrict__ x,
    uint2 * __restrict__ x_tiles,
    Fq4ActGrp * __restrict__ meta,
    int k,
    int valid_tokens
) {
    __shared__ alignas(16) uint32_t sm_w[8][64];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = int(blockIdx.x) * 8 + warp;
    const int tok = int(blockIdx.y);
    const int ng = k >> 8;
    if (grp >= ng) {
        return;
    }
    const int nb32 = k >> 5;
    const int ab = tok >> 3;
    const int g = tok & 7;
    const int u_step = lane >> 2;
    const int t = lane & 3;
    const size_t b32 = size_t(grp) * 8u + size_t(u_step);

    if (tok >= valid_tokens) {
        x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(0u, 0u);
        return;
    }

    const auto * xr_v = reinterpret_cast<const uint4 *>(x + size_t(tok) * size_t(k));
    float fv[8];
    unpack_vec8_f32<InT>(__ldg(xr_v + size_t(grp) * 32u + size_t(lane)), fv);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fabsf(fv[j]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sx = fmaxf(amax * (1.0f / 127.0f), 5.96046448e-8f);
    const float inv = 1.0f / sx;

    uint32_t p_lo = 0u, p_hi = 0u;
    int s_lane = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q0 = __float2int_rn(fv[j] * inv);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        s_lane += q0;
        p_lo |= (uint32_t(uint8_t(int8_t(q0))) << (8 * j));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q1 = __float2int_rn(fv[4 + j] * inv);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        s_lane += q1;
        p_hi |= (uint32_t(uint8_t(int8_t(q1))) << (8 * j));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_lane += __shfl_xor_sync(0xffffffffu, s_lane, off);
    }
    if (lane == 0) {
        meta[size_t(tok) * size_t(ng) + size_t(grp)] = Fq4ActGrp{sx, s_lane};
    }
    reinterpret_cast<uint2 *>(sm_w[warp])[lane] = make_uint2(p_lo, p_hi);
    __syncwarp();
    const uint32_t b0 = sm_w[warp][u_step * 8 + t];
    const uint32_t b1 = sm_w[warp][u_step * 8 + 4 + t];
    x_tiles[(size_t(ab) * size_t(nb32) + b32) * 32u + size_t(g * 4 + t)] = make_uint2(b0, b1);
}

// 2D CTA tiling: ROW_WARPS independent 16-row tiles x K_WARPS K-split warps per CTA.
// Reuses x_tiles and act_meta across ROW_WARPS*16 output rows in L1 cache and eliminates 26%8 warp tail waste.
template <int ROW_WARPS, int K_WARPS, bool TWO_GROUPS, bool F32_OUT>
__global__ void __launch_bounds__(ROW_WARPS * K_WARPS * 32, (ROW_WARPS * K_WARPS <= 4) ? 6 : 3) fq4_matvec_2d_k(
    const uint2 * __restrict__ w_tiles,
    const __half2 * __restrict__ aux_h2,
    const uint2 * __restrict__ x_tiles,
    const Fq4ActGrp * __restrict__ act_meta,
    void * __restrict__ y,
    int rows,
    int k,
    int n,
    int ldy
) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    constexpr int kOutVals = TWO_GROUPS ? 8 : 4;
    constexpr int kRedSlices = (K_WARPS > 1) ? (K_WARPS - 1) : 1;
    __shared__ float red[ROW_WARPS][kRedSlices][32][kOutVals];

    const int lane = int(threadIdx.x) & 31;
    const int wid = int(threadIdx.x) >> 5;
    const int rw = wid / K_WARPS;
    const int kp = wid % K_WARPS;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int rt = int(blockIdx.x) * ROW_WARPS + rw;
    const int row0 = rt * 16;
    const int r_lo = row0 + g;
    const int r_hi = r_lo + 8;

    const int nb32 = k >> 5;
    const int ng256 = k >> 8;

    const int t0 = 2 * t;
    const int t1 = t0 + 1;
    const int t2 = 8 + t0;
    const int t3 = 8 + t1;

    float acc[kOutVals] = {};

    if (row0 < rows) {
        const uint2 * tile_base = w_tiles + size_t(rt) * size_t(nb32) * 32u + size_t(lane);
        const uint2 * aux_base = reinterpret_cast<const uint2 *>(aux_h2) + size_t(rt) * size_t(ng256) * 8u + size_t(g);
        const uint2 * xa_base = x_tiles + size_t(lane);
        const uint2 * xb_base = x_tiles + size_t(nb32) * 32u + size_t(lane);

        for (int grp = kp; grp < ng256; grp += K_WARPS) {
            int s0[4] = {0, 0, 0, 0};
            int s1[4] = {0, 0, 0, 0};
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const size_t b32 = size_t(grp) * 8u + size_t(u);
                const uint2 wv = __ldg(tile_base + b32 * 32u);
                const uint32_t a0 = wv.x & 0x0F0F0F0Fu;
                const uint32_t a1 = (wv.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t a2 = wv.y & 0x0F0F0F0Fu;
                const uint32_t a3 = (wv.y >> 4) & 0x0F0F0F0Fu;

                const uint2 ba = __ldg(xa_base + b32 * 32u);
                tqllm_dev::mma_s8(s0, a0, a1, a2, a3, ba.x, ba.y);

                if constexpr (TWO_GROUPS) {
                    const uint2 bb = __ldg(xb_base + b32 * 32u);
                    tqllm_dev::mma_s8(s1, a0, a1, a2, a3, bb.x, bb.y);
                }
            }

            const uint2 aux_pair = __ldg(aux_base + size_t(grp) * 8u);
            const float2 so_lo = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.x));
            const float2 so_hi = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.y));

            const Fq4ActGrp am0 = (t0 < n) ? load_act_grp(act_meta + size_t(t0) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
            const Fq4ActGrp am1 = (t1 < n) ? load_act_grp(act_meta + size_t(t1) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};

            acc[0] += am0.sx * (so_lo.x * (float(s0[0]) + so_lo.y * float(am0.xsum)));
            acc[1] += am1.sx * (so_lo.x * (float(s0[1]) + so_lo.y * float(am1.xsum)));
            acc[2] += am0.sx * (so_hi.x * (float(s0[2]) + so_hi.y * float(am0.xsum)));
            acc[3] += am1.sx * (so_hi.x * (float(s0[3]) + so_hi.y * float(am1.xsum)));

            if constexpr (TWO_GROUPS) {
                const Fq4ActGrp am2 = (t2 < n) ? load_act_grp(act_meta + size_t(t2) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                const Fq4ActGrp am3 = (t3 < n) ? load_act_grp(act_meta + size_t(t3) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                acc[4] += am2.sx * (so_lo.x * (float(s1[0]) + so_lo.y * float(am2.xsum)));
                acc[5] += am3.sx * (so_lo.x * (float(s1[1]) + so_lo.y * float(am3.xsum)));
                acc[6] += am2.sx * (so_hi.x * (float(s1[2]) + so_hi.y * float(am2.xsum)));
                acc[7] += am3.sx * (so_hi.x * (float(s1[3]) + so_hi.y * float(am3.xsum)));
            }
        }
    }

    if constexpr (K_WARPS > 1) {
        if (kp > 0) {
#pragma unroll
            for (int i = 0; i < kOutVals; ++i) {
                red[rw][kp - 1][lane][i] = acc[i];
            }
        }
        __syncthreads();
    }

    if (kp == 0 && row0 < rows) {
        if constexpr (K_WARPS > 1) {
            for (int w2 = 1; w2 < K_WARPS; ++w2) {
#pragma unroll
                for (int i = 0; i < kOutVals; ++i) {
                    acc[i] += red[rw][w2 - 1][lane][i];
                }
            }
        }
        auto store = [&](int tok, int r, float val) {
            if (tok < n && r < rows) {
                const size_t idx = size_t(tok) * size_t(ldy) + size_t(r);
                if constexpr (F32_OUT) {
                    static_cast<float *>(y)[idx] = val;
                } else {
                    static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(val);
                }
            }
        };
        store(t0, r_lo, acc[0]);
        store(t1, r_lo, acc[1]);
        store(t0, r_hi, acc[2]);
        store(t1, r_hi, acc[3]);
        if constexpr (TWO_GROUPS) {
            store(t2, r_lo, acc[4]);
            store(t3, r_lo, acc[5]);
            store(t2, r_hi, acc[6]);
            store(t3, r_hi, acc[7]);
        }
    }
#endif
}

// 64-row x (8*NG)-token native FQ4 group-256 INT8 Tensor-Core (m16n8k32) prefill GEMM: reads 4-bit weights once per 32/64 tokens.
template <int NG>
__global__ void __launch_bounds__(128, (NG <= 4) ? 4 : 3) fq4_gemm_2d_k(
    const uint2 * __restrict__ w_tiles,
    const __half2 * __restrict__ aux_h2,
    const uint2 * __restrict__ x_tiles,
    const Fq4ActGrp * __restrict__ act_meta,
    __nv_bfloat16 * __restrict__ y,
    int rows,
    int k,
    int n,
    int ldy
) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    __shared__ alignas(16) uint2 sm_x[NG][8][32];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int rw = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int rt = int(blockIdx.x) * 4 + rw;
    const int row0 = rt * 16;
    const bool active_row = (row0 < rows);
    const int r_lo = row0 + g;
    const int r_hi = r_lo + 8;

    const int nb32 = k >> 5;
    const int ng256 = k >> 8;
    const int ab0 = int(blockIdx.y) * NG;
    const int tok_base = ab0 * 8 + 2 * t;

    float acc[NG][4] = {};

    const uint2 * tile_base = active_row ? (w_tiles + size_t(rt) * size_t(nb32) * 32u + size_t(lane)) : nullptr;
    const uint2 * aux_base = active_row ? (reinterpret_cast<const uint2 *>(aux_h2) + size_t(rt) * size_t(ng256) * 8u + size_t(g)) : nullptr;

    for (int grp = 0; grp < ng256; ++grp) {
#pragma unroll
        for (int m = 0; m < NG; ++m) {
            const uint4 * src4 = reinterpret_cast<const uint4 *>(
                x_tiles + (size_t(ab0 + m) * size_t(nb32) + size_t(grp) * 8u) * 32u);
            reinterpret_cast<uint4 *>(&sm_x[m][0][0])[tid] = __ldg(src4 + tid);
        }
        __syncthreads();

        if (active_row) {
            int s[NG][4] = {};
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const size_t b32 = size_t(grp) * 8u + size_t(u);
                const uint2 wv = __ldg(tile_base + b32 * 32u);
                const uint32_t a0 = wv.x & 0x0F0F0F0Fu;
                const uint32_t a1 = (wv.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t a2 = wv.y & 0x0F0F0F0Fu;
                const uint32_t a3 = (wv.y >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                for (int m = 0; m < NG; ++m) {
                    const uint2 bm = sm_x[m][u][lane];
                    tqllm_dev::mma_s8(s[m], a0, a1, a2, a3, bm.x, bm.y);
                }
            }
            const uint2 aux_pair = __ldg(aux_base + size_t(grp) * 8u);
            const float2 so_lo = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.x));
            const float2 so_hi = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.y));
#pragma unroll
            for (int m = 0; m < NG; ++m) {
                const int t0 = tok_base + m * 8;
                const int t1 = t0 + 1;
                const Fq4ActGrp am0 = (t0 < n) ? load_act_grp(act_meta + size_t(t0) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                const Fq4ActGrp am1 = (t1 < n) ? load_act_grp(act_meta + size_t(t1) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                acc[m][0] += am0.sx * (so_lo.x * (float(s[m][0]) + so_lo.y * float(am0.xsum)));
                acc[m][1] += am1.sx * (so_lo.x * (float(s[m][1]) + so_lo.y * float(am1.xsum)));
                acc[m][2] += am0.sx * (so_hi.x * (float(s[m][2]) + so_hi.y * float(am0.xsum)));
                acc[m][3] += am1.sx * (so_hi.x * (float(s[m][3]) + so_hi.y * float(am1.xsum)));
            }
        }
        __syncthreads();
    }

    if (active_row) {
#pragma unroll
        for (int m = 0; m < NG; ++m) {
            const int t0 = tok_base + m * 8;
            const int t1 = t0 + 1;
            if (t0 < n && r_lo < rows) y[size_t(t0) * size_t(ldy) + size_t(r_lo)] = __float2bfloat16_rn(acc[m][0]);
            if (t1 < n && r_lo < rows) y[size_t(t1) * size_t(ldy) + size_t(r_lo)] = __float2bfloat16_rn(acc[m][1]);
            if (t0 < n && r_hi < rows) y[size_t(t0) * size_t(ldy) + size_t(r_hi)] = __float2bfloat16_rn(acc[m][2]);
            if (t1 < n && r_hi < rows) y[size_t(t1) * size_t(ldy) + size_t(r_hi)] = __float2bfloat16_rn(acc[m][3]);
        }
    }
#endif
}

// Fused 64-row-per-CTA FQ4 vocab head + logit_scale + tanh softcap + per-CTA argmax (eliminates 40 MB vlog_ round-trip).
template <bool TWO_GROUPS>
__global__ void __launch_bounds__(256, 4) fq4_matvec_argmax1_k(
    const uint2 * __restrict__ w_tiles,
    const __half2 * __restrict__ aux_h2,
    const uint2 * __restrict__ x_tiles,
    const Fq4ActGrp * __restrict__ act_meta,
    int rows,
    int k,
    int n,
    uint32_t vocab_offset,
    float logit_scale,
    float softcap,
    float * __restrict__ part_v,
    uint32_t * __restrict__ part_i
) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    constexpr int ROW_WARPS = 4;
    constexpr int K_WARPS = 2;
    constexpr int kOutVals = TWO_GROUPS ? 8 : 4;
    constexpr int kMaxTok = TWO_GROUPS ? 16 : 8;
    union SharedBuf {
        float red[ROW_WARPS][32][kOutVals];
        float lg[kMaxTok][65];
    };
    __shared__ SharedBuf sm;

    const int lane = int(threadIdx.x) & 31;
    const int wid = int(threadIdx.x) >> 5;
    const int rw = wid / K_WARPS;
    const int kp = wid % K_WARPS;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int cta_row0 = int(blockIdx.x) * 64;
    const int rt = int(blockIdx.x) * ROW_WARPS + rw;
    const int row0 = rt * 16;
    const int r_lo = row0 + g;
    const int r_hi = r_lo + 8;

    const int nb32 = k >> 5;
    const int ng256 = k >> 8;

    const int t0 = 2 * t;
    const int t1 = t0 + 1;
    const int t2 = 8 + t0;
    const int t3 = 8 + t1;

    float acc[kOutVals] = {};

    if (row0 < rows) {
        const uint2 * tile_base = w_tiles + size_t(rt) * size_t(nb32) * 32u + size_t(lane);
        const uint2 * aux_base = reinterpret_cast<const uint2 *>(aux_h2) + size_t(rt) * size_t(ng256) * 8u + size_t(g);
        const uint2 * xa_base = x_tiles + size_t(lane);
        const uint2 * xb_base = x_tiles + size_t(nb32) * 32u + size_t(lane);

        for (int grp = kp; grp < ng256; grp += K_WARPS) {
            int s0[4] = {0, 0, 0, 0};
            int s1[4] = {0, 0, 0, 0};
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const size_t b32 = size_t(grp) * 8u + size_t(u);
                const uint2 wv = __ldg(tile_base + b32 * 32u);
                const uint32_t a0 = wv.x & 0x0F0F0F0Fu;
                const uint32_t a1 = (wv.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t a2 = wv.y & 0x0F0F0F0Fu;
                const uint32_t a3 = (wv.y >> 4) & 0x0F0F0F0Fu;

                const uint2 ba = __ldg(xa_base + b32 * 32u);
                tqllm_dev::mma_s8(s0, a0, a1, a2, a3, ba.x, ba.y);

                if constexpr (TWO_GROUPS) {
                    const uint2 bb = __ldg(xb_base + b32 * 32u);
                    tqllm_dev::mma_s8(s1, a0, a1, a2, a3, bb.x, bb.y);
                }
            }

            const uint2 aux_pair = __ldg(aux_base + size_t(grp) * 8u);
            const float2 so_lo = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.x));
            const float2 so_hi = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.y));

            const Fq4ActGrp am0 = (t0 < n) ? load_act_grp(act_meta + size_t(t0) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
            const Fq4ActGrp am1 = (t1 < n) ? load_act_grp(act_meta + size_t(t1) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};

            acc[0] += am0.sx * (so_lo.x * (float(s0[0]) + so_lo.y * float(am0.xsum)));
            acc[1] += am1.sx * (so_lo.x * (float(s0[1]) + so_lo.y * float(am1.xsum)));
            acc[2] += am0.sx * (so_hi.x * (float(s0[2]) + so_hi.y * float(am0.xsum)));
            acc[3] += am1.sx * (so_hi.x * (float(s0[3]) + so_hi.y * float(am1.xsum)));

            if constexpr (TWO_GROUPS) {
                const Fq4ActGrp am2 = (t2 < n) ? load_act_grp(act_meta + size_t(t2) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                const Fq4ActGrp am3 = (t3 < n) ? load_act_grp(act_meta + size_t(t3) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                acc[4] += am2.sx * (so_lo.x * (float(s1[0]) + so_lo.y * float(am2.xsum)));
                acc[5] += am3.sx * (so_lo.x * (float(s1[1]) + so_lo.y * float(am3.xsum)));
                acc[6] += am2.sx * (so_hi.x * (float(s1[2]) + so_hi.y * float(am2.xsum)));
                acc[7] += am3.sx * (so_hi.x * (float(s1[3]) + so_hi.y * float(am3.xsum)));
            }
        }
    }

    if (kp > 0) {
#pragma unroll
        for (int i = 0; i < kOutVals; ++i) {
            sm.red[rw][lane][i] = acc[i];
        }
    }
    __syncthreads();

    if (kp == 0) {
#pragma unroll
        for (int i = 0; i < kOutVals; ++i) {
            acc[i] += sm.red[rw][lane][i];
        }
    }
    __syncthreads();

    if (kp == 0) {
        auto xform = [&](int r, float val) -> float {
            if (r >= rows) return -FLT_MAX;
            float v = val * logit_scale;
            if (softcap > 0.0f) {
                v = softcap * tanhf(v / softcap);
            }
            return v;
        };
        const int c_lo = rw * 16 + g;
        const int c_hi = c_lo + 8;
        if (t0 < n) { sm.lg[t0][c_lo] = xform(r_lo, acc[0]); sm.lg[t0][c_hi] = xform(r_hi, acc[2]); }
        if (t1 < n) { sm.lg[t1][c_lo] = xform(r_lo, acc[1]); sm.lg[t1][c_hi] = xform(r_hi, acc[3]); }
        if constexpr (TWO_GROUPS) {
            if (t2 < n) { sm.lg[t2][c_lo] = xform(r_lo, acc[4]); sm.lg[t2][c_hi] = xform(r_hi, acc[6]); }
            if (t3 < n) { sm.lg[t3][c_lo] = xform(r_lo, acc[5]); sm.lg[t3][c_hi] = xform(r_hi, acc[7]); }
        }
    }
    __syncthreads();

    for (int tok = wid; tok < n; tok += 8) {
        const int r0 = cta_row0 + lane;
        const int r1 = r0 + 32;
        float bv = (r0 < rows) ? sm.lg[tok][lane] : -FLT_MAX;
        uint32_t bi = (r0 < rows) ? (vocab_offset + uint32_t(r0)) : 0xffffffffu;
        if (r1 < rows) {
            const float v1 = sm.lg[tok][lane + 32];
            const uint32_t i1 = vocab_offset + uint32_t(r1);
            if (v1 > bv || (v1 == bv && i1 < bi)) {
                bv = v1;
                bi = i1;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            const size_t idx = size_t(tok) * size_t(gridDim.x) + size_t(blockIdx.x);
            part_v[idx] = bv;
            part_i[idx] = bi;
        }
    }
#endif
}

__global__ void __launch_bounds__(256) fq4_argmax2_k(
    const float * __restrict__ part_v,
    const uint32_t * __restrict__ part_i,
    int n_blocks,
    float * __restrict__ out_best_v,
    uint32_t * __restrict__ out_best_i,
    uint32_t * __restrict__ out_amax,
    bool sysmem_best
) {
    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];

    const int row = int(blockIdx.x);
    const size_t base = size_t(row) * size_t(n_blocks);
    float best_v = -FLT_MAX;
    uint32_t best_i = 0xffffffffu;
    for (int i = int(threadIdx.x); i < n_blocks; i += 256) {
        const float v = part_v[base + size_t(i)];
        const uint32_t ui = part_i[base + size_t(i)];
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
        if (out_best_v && out_best_i) {
            if (sysmem_best) {
                __stwt(out_best_v + row, gv);
                __stwt(out_best_i + row, gi);
            } else {
                out_best_v[row] = gv;
                out_best_i[row] = gi;
            }
        }
        if (out_amax) {
            out_amax[row] = (gi == 0xffffffffu) ? 0u : gi;
        }
    }
}

constexpr int kFq4TopkChunks = 246;

template <bool TWO_GROUPS>
__global__ void __launch_bounds__(256, 3) fq4_matvec_topk16_k(
    const uint2 * __restrict__ w_tiles,
    const __half2 * __restrict__ aux_h2,
    const uint2 * __restrict__ x_tiles,
    const Fq4ActGrp * __restrict__ act_meta,
    int rows,
    int k,
    int n,
    int nchunks,
    float * __restrict__ cv,
    uint32_t * __restrict__ ci
) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    constexpr int ROW_WARPS = 4;
    constexpr int K_WARPS = 2;
    constexpr int PASSES = TWO_GROUPS ? 2 : 1;
    constexpr int kOutVals = TWO_GROUPS ? 8 : 4;
    constexpr int kMaxTok = TWO_GROUPS ? 16 : 8;
    union SharedBuf {
        float red[ROW_WARPS][32][kOutVals];
        float lg[kMaxTok][65];
    };
    __shared__ SharedBuf sm;

    const int lane = int(threadIdx.x) & 31;
    const int wid = int(threadIdx.x) >> 5;
    const int rw = wid / K_WARPS;
    const int kp = wid % K_WARPS;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nb32 = k >> 5;
    const int ng256 = k >> 8;

    const int t0 = 2 * t;
    const int t1 = t0 + 1;
    const int t2 = 8 + t0;
    const int t3 = 8 + t1;

    float my_v[PASSES];
    uint32_t my_i[PASSES];
    float mv[PASSES];
    uint32_t mi[PASSES];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        my_v[p] = -FLT_MAX;
        my_i[p] = 0xffffffffu;
        mv[p] = -FLT_MAX;
        mi[p] = 0xffffffffu;
    }

    auto beats = [](float a, uint32_t ai, float b, uint32_t bi) {
        return a > b || (a == b && ai < bi);
    };

    const uint2 * xa_base = x_tiles + size_t(lane);
    const uint2 * xb_base = x_tiles + size_t(nb32) * 32u + size_t(lane);
    const int total_tiles64 = (rows + 63) / 64;

    for (int tile64 = int(blockIdx.x); tile64 < total_tiles64; tile64 += nchunks) {
        if (tile64 > int(blockIdx.x)) {
            __syncthreads();
        }
        const int cta_row0 = tile64 * 64;
        const int rt = tile64 * ROW_WARPS + rw;
        const int row0 = rt * 16;
        const int r_lo = row0 + g;
        const int r_hi = r_lo + 8;

        float acc[kOutVals] = {};
        if (row0 < rows) {
            const uint2 * tile_base = w_tiles + size_t(rt) * size_t(nb32) * 32u + size_t(lane);
            const uint2 * aux_base = reinterpret_cast<const uint2 *>(aux_h2) + size_t(rt) * size_t(ng256) * 8u + size_t(g);

            for (int grp = kp; grp < ng256; grp += K_WARPS) {
                int s0[4] = {0, 0, 0, 0};
                int s1[4] = {0, 0, 0, 0};
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const size_t b32 = size_t(grp) * 8u + size_t(u);
                    const uint2 wv = __ldg(tile_base + b32 * 32u);
                    const uint32_t a0 = wv.x & 0x0F0F0F0Fu;
                    const uint32_t a1 = (wv.x >> 4) & 0x0F0F0F0Fu;
                    const uint32_t a2 = wv.y & 0x0F0F0F0Fu;
                    const uint32_t a3 = (wv.y >> 4) & 0x0F0F0F0Fu;

                    const uint2 ba = __ldg(xa_base + b32 * 32u);
                    tqllm_dev::mma_s8(s0, a0, a1, a2, a3, ba.x, ba.y);

                    if constexpr (TWO_GROUPS) {
                        const uint2 bb = __ldg(xb_base + b32 * 32u);
                        tqllm_dev::mma_s8(s1, a0, a1, a2, a3, bb.x, bb.y);
                    }
                }

                const uint2 aux_pair = __ldg(aux_base + size_t(grp) * 8u);
                const float2 so_lo = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.x));
                const float2 so_hi = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.y));

                const Fq4ActGrp am0 = (t0 < n) ? load_act_grp(act_meta + size_t(t0) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                const Fq4ActGrp am1 = (t1 < n) ? load_act_grp(act_meta + size_t(t1) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};

                acc[0] += am0.sx * (so_lo.x * (float(s0[0]) + so_lo.y * float(am0.xsum)));
                acc[1] += am1.sx * (so_lo.x * (float(s0[1]) + so_lo.y * float(am1.xsum)));
                acc[2] += am0.sx * (so_hi.x * (float(s0[2]) + so_hi.y * float(am0.xsum)));
                acc[3] += am1.sx * (so_hi.x * (float(s0[3]) + so_hi.y * float(am1.xsum)));

                if constexpr (TWO_GROUPS) {
                    const Fq4ActGrp am2 = (t2 < n) ? load_act_grp(act_meta + size_t(t2) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                    const Fq4ActGrp am3 = (t3 < n) ? load_act_grp(act_meta + size_t(t3) * size_t(ng256) + size_t(grp)) : Fq4ActGrp{0.0f, 0};
                    acc[4] += am2.sx * (so_lo.x * (float(s1[0]) + so_lo.y * float(am2.xsum)));
                    acc[5] += am3.sx * (so_lo.x * (float(s1[1]) + so_lo.y * float(am3.xsum)));
                    acc[6] += am2.sx * (so_hi.x * (float(s1[2]) + so_hi.y * float(am2.xsum)));
                    acc[7] += am3.sx * (so_hi.x * (float(s1[3]) + so_hi.y * float(am3.xsum)));
                }
            }
        }

        if (kp > 0) {
#pragma unroll
            for (int i = 0; i < kOutVals; ++i) {
                sm.red[rw][lane][i] = acc[i];
            }
        }
        __syncthreads();

        if (kp == 0) {
#pragma unroll
            for (int i = 0; i < kOutVals; ++i) {
                acc[i] += sm.red[rw][lane][i];
            }
        }
        __syncthreads();

        if (kp == 0) {
            const int c_lo = rw * 16 + g;
            const int c_hi = c_lo + 8;
            const float vlo0 = (r_lo < rows) ? acc[0] : -FLT_MAX;
            const float vlo1 = (r_lo < rows) ? acc[1] : -FLT_MAX;
            const float vhi0 = (r_hi < rows) ? acc[2] : -FLT_MAX;
            const float vhi1 = (r_hi < rows) ? acc[3] : -FLT_MAX;
            if (t0 < n) { sm.lg[t0][c_lo] = vlo0; sm.lg[t0][c_hi] = vhi0; }
            if (t1 < n) { sm.lg[t1][c_lo] = vlo1; sm.lg[t1][c_hi] = vhi1; }
            if constexpr (TWO_GROUPS) {
                const float vlo2 = (r_lo < rows) ? acc[4] : -FLT_MAX;
                const float vlo3 = (r_lo < rows) ? acc[5] : -FLT_MAX;
                const float vhi2 = (r_hi < rows) ? acc[6] : -FLT_MAX;
                const float vhi3 = (r_hi < rows) ? acc[7] : -FLT_MAX;
                if (t2 < n) { sm.lg[t2][c_lo] = vlo2; sm.lg[t2][c_hi] = vhi2; }
                if (t3 < n) { sm.lg[t3][c_lo] = vlo3; sm.lg[t3][c_hi] = vhi3; }
            }
        }
        __syncthreads();

#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int tok = p * 8 + wid;
            if (tok < n) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int c_off = half * 32;
                    const int r = cta_row0 + c_off + lane;
                    const bool active = (r < rows);
                    const float val = active ? sm.lg[tok][c_off + lane] : -FLT_MAX;
                    uint32_t hmask = __ballot_sync(0xffffffffu, active && beats(val, uint32_t(r), mv[p], mi[p]));
                    while (hmask) {
                        const int bit = __ffs(hmask) - 1;
                        hmask &= hmask - 1;
                        const float nv = __shfl_sync(0xffffffffu, val, bit);
                        const uint32_t ni = uint32_t(cta_row0 + c_off + bit);
                        if (!beats(nv, ni, mv[p], mi[p])) continue;
                        const uint32_t bmask = __ballot_sync(0xffffffffu, (lane < 16) && beats(my_v[p], my_i[p], nv, ni));
                        const int pos = __popc(bmask);
                        const float up_v = __shfl_up_sync(0xffffffffu, my_v[p], 1);
                        const uint32_t up_i = __shfl_up_sync(0xffffffffu, my_i[p], 1);
                        if (lane < 16) {
                            if (lane == pos) { my_v[p] = nv; my_i[p] = ni; }
                            else if (lane > pos) { my_v[p] = up_v; my_i[p] = up_i; }
                        }
                        mv[p] = __shfl_sync(0xffffffffu, my_v[p], 15);
                        mi[p] = __shfl_sync(0xffffffffu, my_i[p], 15);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int tok = p * 8 + wid;
        if (tok < n && lane < 16) {
            const size_t dst = (size_t(tok) * size_t(nchunks) + size_t(blockIdx.x)) * 16u + size_t(lane);
            cv[dst] = my_v[p];
            ci[dst] = my_i[p];
        }
    }
#endif
}

__global__ void __launch_bounds__(256) fq4_topk16_merge_k(
    const float * __restrict__ cv,
    const uint32_t * __restrict__ ci,
    int ncand,
    float * __restrict__ vals,
    uint32_t * __restrict__ idx,
    bool sysmem_out
) {
    __shared__ float sv[8][16];
    __shared__ uint32_t si[8][16];
    __shared__ float out_v[16];
    __shared__ uint32_t out_i[16];

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * v = cv + size_t(row) * size_t(ncand);
    const uint32_t * ix = ci + size_t(row) * size_t(ncand);

    float mv[16];
    uint32_t mi[16];
    const int base = warp * 32 * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = base + lane + j * 32;
        mv[j] = (i < ncand) ? v[i] : -FLT_MAX;
        mi[j] = (i < ncand) ? ix[i] : 0xffffffffu;
    }

    float lv = FLT_MAX;
    uint32_t li = 0xffffffffu;
    for (int r = 0; r < 16; ++r) {
        float bv = -FLT_MAX;
        uint32_t bi = 0xffffffffu;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float a = mv[j];
            const uint32_t id = mi[j];
            if ((a < lv || (a == lv && id > li)) && (a > bv || (a == bv && id < bi))) {
                bv = a;
                bi = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sv[warp][r] = bv;
            si[warp][r] = bi;
        }
        lv = bv;
        li = bi;
    }
    __syncthreads();

    if (warp == 0) {
        float c_v[4];
        uint32_t c_i[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k2 = lane + j * 32;
            c_v[j] = sv[k2 >> 4][k2 & 15];
            c_i[j] = si[k2 >> 4][k2 & 15];
        }
        float glv = FLT_MAX;
        uint32_t gli = 0xffffffffu;
        for (int r = 0; r < 16; ++r) {
            float bv = -FLT_MAX;
            uint32_t bi = 0xffffffffu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = c_v[j];
                const uint32_t id = c_i[j];
                if ((a < glv || (a == glv && id > gli)) && (a > bv || (a == bv && id < bi))) {
                    bv = a;
                    bi = id;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                out_v[r] = bv;
                out_i[r] = bi;
            }
            glv = bv;
            gli = bi;
        }
        __syncwarp();
        if (lane < 16) {
            if (sysmem_out) {
                __stwt(vals + size_t(row) * 16u + size_t(lane), out_v[lane]);
                __stwt(idx + size_t(row) * 16u + size_t(lane), out_i[lane]);
            } else {
                vals[size_t(row) * 16u + size_t(lane)] = out_v[lane];
                idx[size_t(row) * 16u + size_t(lane)] = out_i[lane];
            }
        }
    }
}

__device__ __forceinline__ void write4_fp16(__half * dst, uint32_t p4, float2 so) {
    const float f0 = (float(p4 & 0xFFu) + so.y) * so.x;
    const float f1 = (float((p4 >> 8) & 0xFFu) + so.y) * so.x;
    const float f2 = (float((p4 >> 16) & 0xFFu) + so.y) * so.x;
    const float f3 = (float((p4 >> 24) & 0xFFu) + so.y) * so.x;
    uint2 out2;
    *reinterpret_cast<__half2 *>(&out2.x) = __floats2half2_rn(f0, f1);
    *reinterpret_cast<__half2 *>(&out2.y) = __floats2half2_rn(f2, f3);
    *reinterpret_cast<uint2 *>(dst) = out2;
}

__global__ void __launch_bounds__(256) fq4_dequant_h_k(
    const uint2 * __restrict__ w_tiles,
    const __half2 * __restrict__ aux_h2,
    __half * __restrict__ out,
    int rows,
    int k,
    size_t total_tiles
) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nb32 = k >> 5;
    const int ng256 = k >> 8;

    for (size_t ti = size_t(blockIdx.x) * 8u + size_t(warp); ti < total_tiles; ti += size_t(gridDim.x) * 8u) {
        const int rt = int(ti / size_t(nb32));
        const int b32 = int(ti % size_t(nb32));
        const int grp = b32 >> 3;
        const int r_lo = rt * 16 + g;
        const int r_hi = r_lo + 8;
        const int col0 = b32 * 32 + 4 * t;

        const uint2 wv = __ldg(w_tiles + ti * 32u + size_t(lane));
        const uint32_t a0 = wv.x & 0x0F0F0F0Fu;
        const uint32_t a1 = (wv.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t a2 = wv.y & 0x0F0F0F0Fu;
        const uint32_t a3 = (wv.y >> 4) & 0x0F0F0F0Fu;

        const uint2 aux_pair = __ldg(reinterpret_cast<const uint2 *>(aux_h2) + (size_t(rt) * size_t(ng256) + size_t(grp)) * 8u + size_t(g));
        if (r_lo < rows) {
            const float2 so = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.x));
            write4_fp16(out + size_t(r_lo) * size_t(k) + size_t(col0), a0, so);
            write4_fp16(out + size_t(r_lo) * size_t(k) + size_t(col0 + 16), a2, so);
        }
        if (r_hi < rows) {
            const float2 so = __half22float2(*reinterpret_cast<const __half2 *>(&aux_pair.y));
            write4_fp16(out + size_t(r_hi) * size_t(k) + size_t(col0), a1, so);
            write4_fp16(out + size_t(r_hi) * size_t(k) + size_t(col0 + 16), a3, so);
        }
    }
}

__device__ __forceinline__ uint32_t pack4_i8(uint32_t p4, float2 so, float inv) {
    uint32_t out = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = (float((p4 >> (8 * j)) & 0xFFu) + so.y) * so.x;
        int q = __float2int_rn(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        out |= (uint32_t(uint8_t(int8_t(q))) << (8 * j));
    }
    return out;
}

__global__ void __launch_bounds__(256) fq4_dequant_i8_k(
    const uint2 * __restrict__ w_tiles,
    const __half2 * __restrict__ aux_h2,
    int8_t * __restrict__ w8,
    float * __restrict__ row_scale,
    int k
) {
    __shared__ float sm_f[8];
    const int r = int(blockIdx.x);
    const int rt = r >> 4;
    const int g = r & 7;
    const int shift = (r & 8) ? 4 : 0;
    const int tid = int(threadIdx.x);
    const int sub_b = tid >> 2;
    const int t = tid & 3;
    const int lane_in_tile = g * 4 + t;
    const int nb32 = k >> 5;
    const int ng256 = k >> 8;
    const int is_hi = (r >> 3) & 1;
    const __half2 * aux_r_base = aux_h2 + size_t(rt) * size_t(ng256) * 16u + size_t(g) * 2u + size_t(is_hi);

    float amax = 0.0f;
    for (int b32 = sub_b; b32 < nb32; b32 += 64) {
        const uint2 wv = __ldg(w_tiles + (size_t(rt) * size_t(nb32) + size_t(b32)) * 32u + size_t(lane_in_tile));
        const uint32_t p_lo = (wv.x >> shift) & 0x0F0F0F0Fu;
        const uint32_t p_hi = (wv.y >> shift) & 0x0F0F0F0Fu;
        const float2 so = __half22float2(__ldg(aux_r_base + size_t(b32 >> 3) * 16u));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            amax = fmaxf(amax, fabsf((float((p_lo >> (8 * j)) & 0xFFu) + so.y) * so.x));
            amax = fmaxf(amax, fabsf((float((p_hi >> (8 * j)) & 0xFFu) + so.y) * so.x));
        }
    }
    amax = block_max_256(amax, sm_f);
    const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = amax > 0.0f ? (1.0f / sc) : 0.0f;
    if (tid == 0) {
        row_scale[r] = sc;
    }

    int8_t * dst_r = w8 + size_t(r) * size_t(k);
    for (int b32 = sub_b; b32 < nb32; b32 += 64) {
        const uint2 wv = __ldg(w_tiles + (size_t(rt) * size_t(nb32) + size_t(b32)) * 32u + size_t(lane_in_tile));
        const uint32_t p_lo = (wv.x >> shift) & 0x0F0F0F0Fu;
        const uint32_t p_hi = (wv.y >> shift) & 0x0F0F0F0Fu;
        const float2 so = __half22float2(__ldg(aux_r_base + size_t(b32 >> 3) * 16u));
        const int col0 = b32 * 32 + 4 * t;
        *reinterpret_cast<uint32_t *>(dst_r + col0) = pack4_i8(p_lo, so, inv);
        *reinterpret_cast<uint32_t *>(dst_r + col0 + 16) = pack4_i8(p_hi, so, inv);
    }
}

__global__ void __launch_bounds__(128) embed_multi_fq4_k(
    const uint8_t * __restrict__ w,
    const uint32_t * __restrict__ dtok,
    __nv_bfloat16 * __restrict__ y,
    int k
) {
    const int grp = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int ng = k >> 8;
    const uint8_t * blk = w + (size_t(dtok[r]) * size_t(ng) + size_t(grp)) * 132u;
    const float2 so = __half22float2(__ldg(reinterpret_cast<const __half2 *>(blk)));
    const uint8_t byte = __ldg(blk + 4u + size_t(threadIdx.x));
    const float v0 = (float(byte & 0x0Fu) + so.y) * so.x;
    const float v1 = (float(byte >> 4) + so.y) * so.x;
    *reinterpret_cast<__nv_bfloat162 *>(y + size_t(r) * size_t(k) + size_t(grp) * 256u + size_t(threadIdx.x) * 2u) =
        __floats2bfloat162_rn(v0, v1);
}

template <int ROW_WARPS, int K_WARPS>
void launch_fq4_2d(const uint2 * wt, const __half2 * ah, const uint2 * xt, const Fq4ActGrp * meta,
                   void * yc, bool f32_out, int rows, int k, int b, int ldy, cudaStream_t s) {
    constexpr int rows_per_cta = ROW_WARPS * 16;
    const unsigned grid = unsigned((rows + rows_per_cta - 1) / rows_per_cta);
    constexpr unsigned threads = unsigned(ROW_WARPS * K_WARPS * 32);
    if (b <= 8) {
        if (f32_out) {
            fq4_matvec_2d_k<ROW_WARPS, K_WARPS, false, true><<<grid, threads, 0, s>>>(wt, ah, xt, meta, yc, rows, k, b, ldy);
        } else {
            fq4_matvec_2d_k<ROW_WARPS, K_WARPS, false, false><<<grid, threads, 0, s>>>(wt, ah, xt, meta, yc, rows, k, b, ldy);
        }
    } else {
        if (f32_out) {
            fq4_matvec_2d_k<ROW_WARPS, K_WARPS, true, true><<<grid, threads, 0, s>>>(wt, ah, xt, meta, yc, rows, k, b, ldy);
        } else {
            fq4_matvec_2d_k<ROW_WARPS, K_WARPS, true, false><<<grid, threads, 0, s>>>(wt, ah, xt, meta, yc, rows, k, b, ldy);
        }
    }
}

void dispatch_fq4_prequant_block(const uint2 * wt, const __half2 * ah, const uint2 * xt, const Fq4ActGrp * meta,
                                 void * yc, bool f32_out, int rows, int k, int b, int ldy, cudaStream_t s) {
    const int ng256 = k >> 8;
    if ((rows >= 19200 && ng256 < 64) || (rows >= 8192 && ng256 < 32)) {
        launch_fq4_2d<4, 2>(wt, ah, xt, meta, yc, f32_out, rows, k, b, ldy, s);
    } else if (rows >= 4096 && ng256 >= 32) {
        launch_fq4_2d<2, 4>(wt, ah, xt, meta, yc, f32_out, rows, k, b, ldy, s);
    } else if (rows >= 4096 && ng256 < 32) {
        launch_fq4_2d<2, 2>(wt, ah, xt, meta, yc, f32_out, rows, k, b, ldy, s);
    } else {
        launch_fq4_2d<1, 4>(wt, ah, xt, meta, yc, f32_out, rows, k, b, ldy, s);
    }
}

template <typename InT>
void fq4_matvec_impl(const void * w, const void * aux, const InT * x, void * y, bool f32_out,
                     int rows, int k, int n, uint32_t act_mode, cudaStream_t s, int ldy) {
    tqllm::require_mma("fq4_matvec");
    if (!w || !aux || !x || !y || rows <= 0 || k <= 0 || (k & 255) || n <= 0) {
        throw std::invalid_argument("fq4_matvec: invalid shape");
    }
    if (!ldy) {
        ldy = rows;
    }
    const auto * wt = static_cast<const uint2 *>(w);
    const auto * ah = static_cast<const __half2 *>(aux);
    const int ng = k >> 8;

    for (int c0 = 0; c0 < n; c0 += 16) {
        const int b = (n - c0 < 16) ? (n - c0) : 16;
        const unsigned pad_b = (b <= 8) ? 8u : 16u;
        const Fq4DevScratch scr = get_fq4_scratch(k, int(pad_b), s);
        uint2 * xt = reinterpret_cast<uint2 *>(scr.xq);
        const InT * xc = x + size_t(c0) * size_t(k);
        if (act_mode == 0u) {
            if (ng > 32 && ng <= 256) {
                fq4_part_amax_k<InT><<<dim3(unsigned((ng + 3) / 4), unsigned(b)), 128, 0, s>>>(xc, scr.part_amax, k);
                fq4_quant_from_part_k<InT><<<dim3(unsigned((ng + 7) / 8), pad_b), 256, 0, s>>>(
                    xc, xt, scr.meta, scr.part_amax, nullptr, false, nullptr, false, k, b);
            } else {
                fq4_quant_act_token_k<InT><<<pad_b, 256, 0, s>>>(xc, xt, scr.meta, k, b, nullptr, false);
            }
        } else {
            const unsigned grp_blocks = unsigned((ng + 7) / 8);
            fq4_quant_act_group_k<InT><<<dim3(grp_blocks, pad_b), 256, 0, s>>>(xc, xt, scr.meta, k, b);
        }
        void * yc = f32_out
            ? static_cast<void *>(static_cast<float *>(y) + size_t(c0) * size_t(ldy))
            : static_cast<void *>(static_cast<__nv_bfloat16 *>(y) + size_t(c0) * size_t(ldy));
        dispatch_fq4_prequant_block(wt, ah, xt, scr.meta, yc, f32_out, rows, k, b, ldy, s);
    }
}

}  // namespace

namespace tqllm_cuda {

void fq4_ensure_scratch(int max_cols, int max_tokens, cudaStream_t s) {
    if (max_cols > 0 && (max_cols % 256) == 0 && max_tokens > 0) {
        (void) get_fq4_scratch(max_cols, max_tokens, s);
    }
}

void fq4_row_amax_h(const __half * x, float * out_amax, int k, int n, cudaStream_t s, bool sysmem_out) {
    if (n <= 0) return;
    fq4_row_amax_h_k<<<unsigned(n), 256, 0, s>>>(x, out_amax, k, sysmem_out);
}

void fq4_quant_act_h(const __half * x, void * x_tiles, Fq4ActGrp * meta, int k, int n, uint32_t act_mode, cudaStream_t s,
                     const float * peer_amax, bool sysmem_peer, const float * local_amax, bool sysmem_local) {
    if (n <= 0 || n > 16) {
        throw std::invalid_argument("fq4_quant_act_h: expected 1..16 tokens");
    }
    const unsigned pad_b = (n <= 8) ? 8u : 16u;
    const int ng = k >> 8;
    auto * xt = static_cast<uint2 *>(x_tiles);
    if (act_mode == 0u) {
        if (local_amax) {
            fq4_quant_from_part_k<__half><<<dim3(unsigned((ng + 7) / 8), pad_b), 256, 0, s>>>(
                x, xt, meta, nullptr, local_amax, sysmem_local, peer_amax, sysmem_peer, k, n);
        } else {
            fq4_quant_act_token_k<__half><<<pad_b, 256, 0, s>>>(x, xt, meta, k, n, peer_amax, sysmem_peer);
        }
    } else {
        const unsigned grp_blocks = unsigned((ng + 7) / 8);
        fq4_quant_act_group_k<__half><<<dim3(grp_blocks, pad_b), 256, 0, s>>>(x, xt, meta, k, n);
    }
}

void fq4_quant_act_bf16(const __nv_bfloat16 * x, void * x_tiles, Fq4ActGrp * meta, int k, int n, uint32_t act_mode, cudaStream_t s) {
    if (n <= 0 || n > 16) {
        throw std::invalid_argument("fq4_quant_act_bf16: expected 1..16 tokens");
    }
    const unsigned pad_b = (n <= 8) ? 8u : 16u;
    auto * xt = static_cast<uint2 *>(x_tiles);
    if (act_mode == 0u) {
        fq4_quant_act_token_k<__nv_bfloat16><<<pad_b, 256, 0, s>>>(x, xt, meta, k, n, nullptr, false);
    } else {
        const unsigned grp_blocks = unsigned(((k >> 8) + 7) / 8);
        fq4_quant_act_group_k<__nv_bfloat16><<<dim3(grp_blocks, pad_b), 256, 0, s>>>(x, xt, meta, k, n);
    }
}

void fq4_matvec_prequant(const void * w, const void * aux, const void * x_tiles, const Fq4ActGrp * act_meta,
                         void * y, bool f32_out, int rows, int k, int n, cudaStream_t s, int ldy) {
    tqllm::require_mma("fq4_matvec_prequant");
    if (!w || !aux || !x_tiles || !act_meta || !y || rows <= 0 || k <= 0 || (k & 255) || n <= 0 || n > 16) {
        throw std::invalid_argument("fq4_matvec_prequant: invalid shape");
    }
    if (!ldy) {
        ldy = rows;
    }
    dispatch_fq4_prequant_block(static_cast<const uint2 *>(w), static_cast<const __half2 *>(aux),
                                static_cast<const uint2 *>(x_tiles), act_meta,
                                y, f32_out, rows, k, n, ldy, s);
}

int fq4_argmax_blocks(int rows) {
    return (rows > 0) ? ((rows + 63) / 64) : 1;
}

void fq4_matvec_prequant_argmax(const void * w, const void * aux, const void * x_tiles, const Fq4ActGrp * act_meta,
                                int rows, int k, int n, uint32_t vocab_offset, float logit_scale, float softcap,
                                float * part_v, uint32_t * part_i, float * out_best_v, uint32_t * out_best_i,
                                uint32_t * out_amax, bool sysmem_best, cudaStream_t s) {
    tqllm::require_mma("fq4_matvec_prequant_argmax");
    if (!w || !aux || !x_tiles || !act_meta || !part_v || !part_i || rows <= 0 || k <= 0 || (k & 255) || n <= 0 || n > 16) {
        throw std::invalid_argument("fq4_matvec_prequant_argmax: invalid shape");
    }
    const int n_blocks = (rows + 63) / 64;
    const auto * wt = static_cast<const uint2 *>(w);
    const auto * ah = static_cast<const __half2 *>(aux);
    const auto * xt = static_cast<const uint2 *>(x_tiles);
    if (n <= 8) {
        fq4_matvec_argmax1_k<false><<<unsigned(n_blocks), 256, 0, s>>>(
            wt, ah, xt, act_meta, rows, k, n, vocab_offset, logit_scale, softcap, part_v, part_i);
    } else {
        fq4_matvec_argmax1_k<true><<<unsigned(n_blocks), 256, 0, s>>>(
            wt, ah, xt, act_meta, rows, k, n, vocab_offset, logit_scale, softcap, part_v, part_i);
    }
    fq4_argmax2_k<<<unsigned(n), 256, 0, s>>>(
        part_v, part_i, n_blocks, out_best_v, out_best_i, out_amax, sysmem_best);
}

void fq4_matvec_prequant_topk16(const void * w, const void * aux, const void * x_tiles, const Fq4ActGrp * act_meta,
                                int rows, int k, int n, float * vals, uint32_t * idx, void * scratch,
                                bool sysmem_out, cudaStream_t s) {
    tqllm::require_mma("fq4_matvec_prequant_topk16");
    if (!w || !aux || !x_tiles || !act_meta || !vals || !idx || !scratch ||
        rows <= 0 || k <= 0 || (k & 255) || n <= 0 || n > 16) {
        throw std::invalid_argument("fq4_matvec_prequant_topk16: invalid shape");
    }
    const int total_tiles64 = (rows + 63) / 64;
    const int nchunks = (total_tiles64 < kFq4TopkChunks) ? total_tiles64 : kFq4TopkChunks;
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(n) * size_t(nchunks) * 16u);
    const auto * wt = static_cast<const uint2 *>(w);
    const auto * ah = static_cast<const __half2 *>(aux);
    const auto * xt = static_cast<const uint2 *>(x_tiles);
    if (n <= 8) {
        fq4_matvec_topk16_k<false><<<unsigned(nchunks), 256, 0, s>>>(
            wt, ah, xt, act_meta, rows, k, n, nchunks, cv, ci);
    } else {
        fq4_matvec_topk16_k<true><<<unsigned(nchunks), 256, 0, s>>>(
            wt, ah, xt, act_meta, rows, k, n, nchunks, cv, ci);
    }
    fq4_topk16_merge_k<<<unsigned(n), 256, 0, s>>>(cv, ci, nchunks * 16, vals, idx, sysmem_out);
}

void fq4_matvec(const void * w, const void * aux, const __half * x, void * y, bool f32_out,
                int rows, int k, int n, uint32_t act_mode, cudaStream_t s, int ldy) {
    fq4_matvec_impl<__half>(w, aux, x, y, f32_out, rows, k, n, act_mode, s, ldy);
}

void fq4_matvec_bf16(const void * w, const void * aux, const __nv_bfloat16 * x, void * y, bool f32_out,
                     int rows, int k, int n, uint32_t act_mode, cudaStream_t s, int ldy) {
    fq4_matvec_impl<__nv_bfloat16>(w, aux, x, y, f32_out, rows, k, n, act_mode, s, ldy);
}

void fq4_gemm_h(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                int rows, int k, int n, uint32_t act_mode, cudaStream_t s, int ldy) {
    tqllm::require_mma("fq4_gemm_h");
    if (!w || !aux || !x || !y || rows <= 0 || k <= 0 || (k & 255) || n <= 0) {
        throw std::invalid_argument("fq4_gemm_h: invalid shape");
    }
    if (!ldy) {
        ldy = rows;
    }
    const auto * wt = static_cast<const uint2 *>(w);
    const auto * ah = static_cast<const __half2 *>(aux);
    const int ng = k >> 8;
    const unsigned grid_x = unsigned((rows + 63) / 64);

    for (int c0 = 0; c0 < n; c0 += 512) {
        const int b = (n - c0 < 512) ? (n - c0) : 512;
        const bool use_ng4 = (b <= 32);
        const unsigned pad_b = use_ng4 ? 32u : ((unsigned(b) + 63u) & ~63u);
        const Fq4DevScratch scr = get_fq4_scratch(k, int(pad_b), s);
        uint2 * xt = reinterpret_cast<uint2 *>(scr.xq);
        const __half * xc = x + size_t(c0) * size_t(k);
        if (act_mode == 0u) {
            if (ng > 32 && ng <= 256) {
                fq4_part_amax_k<__half><<<dim3(unsigned((ng + 3) / 4), unsigned(b)), 128, 0, s>>>(xc, scr.part_amax, k);
                fq4_quant_from_part_k<__half><<<dim3(unsigned((ng + 7) / 8), pad_b), 256, 0, s>>>(
                    xc, xt, scr.meta, scr.part_amax, nullptr, false, nullptr, false, k, b);
            } else {
                fq4_quant_act_token_k<__half><<<pad_b, 256, 0, s>>>(xc, xt, scr.meta, k, b, nullptr, false);
            }
        } else {
            const unsigned grp_blocks = unsigned((ng + 7) / 8);
            fq4_quant_act_group_k<__half><<<dim3(grp_blocks, pad_b), 256, 0, s>>>(xc, xt, scr.meta, k, b);
        }
        __nv_bfloat16 * yc = y + size_t(c0) * size_t(ldy);
        if (use_ng4) {
            fq4_gemm_2d_k<4><<<dim3(grid_x, pad_b / 32u), 128, 0, s>>>(wt, ah, xt, scr.meta, yc, rows, k, b, ldy);
        } else {
            fq4_gemm_2d_k<8><<<dim3(grid_x, pad_b / 64u), 128, 0, s>>>(wt, ah, xt, scr.meta, yc, rows, k, b, ldy);
        }
    }
}

void fq4_dequant_h(const void * w, const void * aux, __half * out, int rows, int k, cudaStream_t s) {
    tqllm::require_mma("fq4_dequant_h");
    if (!w || !aux || !out || rows <= 0 || k <= 0 || (k & 255)) {
        throw std::invalid_argument("fq4_dequant_h: invalid shape");
    }
    const size_t total_tiles = size_t((rows + 15) / 16) * size_t(k >> 5);
    const size_t cta_need = (total_tiles + 7u) / 8u;
    const unsigned grid = unsigned(cta_need < 65535u ? cta_need : 65535u);
    fq4_dequant_h_k<<<grid, 256, 0, s>>>(
        static_cast<const uint2 *>(w), static_cast<const __half2 *>(aux), out, rows, k, total_tiles);
}

void fq4_dequant_i8(const void * w, const void * aux, int8_t * w8, float * row_scale, int rows, int k, cudaStream_t s) {
    tqllm::require_mma("fq4_dequant_i8");
    if (!w || !aux || !w8 || !row_scale || rows <= 0 || k <= 0 || (k & 255)) {
        throw std::invalid_argument("fq4_dequant_i8: invalid shape");
    }
    fq4_dequant_i8_k<<<unsigned(rows), 256, 0, s>>>(
        static_cast<const uint2 *>(w), static_cast<const __half2 *>(aux), w8, row_scale, k);
}

void embed_multi_fq4(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    if (n <= 0) return;
    if (!w || !dtok || !y || k <= 0 || (k & 255)) {
        throw std::invalid_argument("embed_multi_fq4: invalid shape");
    }
    embed_multi_fq4_k<<<dim3(unsigned(k >> 8), unsigned(n)), 128, 0, s>>>(
        static_cast<const uint8_t *>(w), dtok, y, k);
}

}  // namespace tqllm_cuda
