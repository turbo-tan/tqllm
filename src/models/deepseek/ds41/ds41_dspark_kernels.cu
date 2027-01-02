// Auxiliary CUDA kernels for DeepSeek-V4.1 DSpark speculative drafting (`mtp.0..2`):
//   - ds41_hc_collapse_into: collapse hc streams (pre-weighted or uniform mean) into a strided row buffer
//   - ds41_dspark_gather_row / add_argmax / conf_dot: device-side Markov + confidence head step
//   - ds41_dspark_f32_to_half_rowscale / scale_rows: power-of-two FP16 overflow guard for fc(taps_)
#include "ds41_kernels.cuh"
#include "common_kernels.cuh"
#include "gumbel.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

__global__ void k_hc_collapse_into(const float * __restrict__ h, const float * __restrict__ pre,
                                   float * __restrict__ dst, int col_off, int stride,
                                   int hc, int H, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || i >= H) return;
    const float * ht = h + size_t(t) * size_t(hc) * size_t(H);
    float sum = 0.0f;
    if (pre) {
        const float * pt = pre + size_t(t) * size_t(hc);
        for (int c = 0; c < hc; ++c) sum = __fmaf_rn(pt[c], ht[size_t(c) * size_t(H) + i], sum);
    } else {
        const float inv = 1.0f / float(hc);
        for (int c = 0; c < hc; ++c) sum += ht[size_t(c) * size_t(H) + i];
        sum *= inv;
    }
    dst[size_t(t) * size_t(stride) + size_t(col_off) + size_t(i)] = sum;
}

__global__ void k_dspark_gather_row(const void * __restrict__ table, DsparkRowType dtype,
                                    const int * __restrict__ tok_id, float * __restrict__ out_f32,
                                    __half * __restrict__ out_h, int rows, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int id = tok_id[0];
    float v = 0.0f;
    if (id >= 0 && id < rows) {
        if (dtype == DsparkRowType::BF16) {
            const auto * row = static_cast<const __nv_bfloat16 *>(table) + size_t(id) * size_t(width);
            v = __bfloat162float(row[i]);
        } else if (dtype == DsparkRowType::F16) {
            const auto * row = static_cast<const __half *>(table) + size_t(id) * size_t(width);
            v = __half2float(row[i]);
        } else if (dtype == DsparkRowType::F32) {
            const auto * row = static_cast<const float *>(table) + size_t(id) * size_t(width);
            v = row[i];
        }
    }
    if (out_f32) out_f32[i] = v;
    if (out_h) out_h[i] = __float2half_rn(v);
}

__device__ __forceinline__ bool dspark_better_max(float v, int idx, float bv, int bi) {
    if (bi < 0) return true;
    return (v > bv) || (v == bv && idx < bi);
}

template <int WARPS>
__device__ __forceinline__ void block_argmax_reduce(float & bv, int & bi) {
    __shared__ float sv[WARPS];
    __shared__ int si[WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (oi >= 0 && dspark_better_max(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < WARPS) ? sv[lane] : -INFINITY;
        bi = (lane < WARPS) ? si[lane] : -1;
#pragma unroll
        for (int o = WARPS >> 1; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi >= 0 && dspark_better_max(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
    }
}

__global__ void k_dspark_add_argmax_stage1(const float * __restrict__ logits, const float * __restrict__ add, int n,
                                           float * __restrict__ blk_val, int * __restrict__ blk_idx) {
    float bv = -INFINITY;
    int bi = -1;
    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); i < n; i += stride) {
        const float v = logits[i] + add[i];
        if (!isnan(v) && dspark_better_max(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    block_argmax_reduce<8>(bv, bi);
    if (threadIdx.x == 0) {
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

template <int WARPS>
__device__ __forceinline__ float block_max_reduce(float bv) {
    __shared__ float sv[WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, o));
    if (lane == 0) sv[warp] = bv;
    __syncthreads();
    if (warp == 0) {
        bv = (lane < WARPS) ? sv[lane] : -INFINITY;
#pragma unroll
        for (int o = WARPS >> 1; o; o >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, o));
    }
    return bv;
}

__global__ void k_dspark_max_stage1(const float * __restrict__ logits, const float * __restrict__ add, int n,
                                    float * __restrict__ blk_val) {
    float bv = -INFINITY;
    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); i < n; i += stride) {
        const float v = logits[i] + add[i];
        if (isfinite(v) && v > bv) bv = v;
    }
    bv = block_max_reduce<8>(bv);
    if (threadIdx.x == 0) blk_val[blockIdx.x] = bv;
}

__global__ void k_dspark_max_stage2(const float * __restrict__ blk_val, int n_blocks,
                                    float * __restrict__ row_max_buf) {
    const int tid = int(threadIdx.x);
    float bv = (tid < n_blocks) ? blk_val[tid] : -INFINITY;
    bv = block_max_reduce<4>(bv);
    if (tid == 0) row_max_buf[0] = bv;
}

__device__ __forceinline__ float dspark_gumbel(uint64_t key, uint32_t id) {
    const float u = (float(tqllm::gumbel_bits(key, id)) + 0.5f) * tqllm::kGumbelUnit;
    return -logf(-logf(u));
}

template <bool WithCut>
__global__ void k_dspark_add_argmax_coupled_stage1(const float * __restrict__ logits, const float * __restrict__ add,
                                                   int n, const DsparkDraftNoise * __restrict__ noise, int pos_step,
                                                   const float * __restrict__ row_max_buf,
                                                   float * __restrict__ blk_val, int * __restrict__ blk_idx) {
    const DsparkDraftNoise p = *noise;
    float bv = -INFINITY;
    int bi = -1;
    const float mx = WithCut ? row_max_buf[0] : 0.0f;
    if (!WithCut || isfinite(mx)) {
        const uint64_t key = tqllm::gumbel_key(p.seed, p.pos_base + uint32_t(pos_step));
        const bool scale_logit = (p.temp > 1.0f);
        const bool subnormal_t = WithCut && !isfinite(p.inv_temp);
        const float mx_scaled = (WithCut && scale_logit) ? (mx * p.inv_temp) : 0.0f;
        const int stride = int(gridDim.x) * int(blockDim.x);
        for (int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); i < n; i += stride) {
            const float v_raw = logits[i] + add[i];
            if (!isfinite(v_raw)) continue;
            float v;
            if constexpr (WithCut) {
                float d;
                if (subnormal_t) {
                    const double dd = (v_raw == mx) ? 0.0 : ((double(v_raw) - double(mx)) / double(p.temp));
                    if (!(dd >= double(p.log_cut))) continue;
                    d = float(dd);
                } else if (scale_logit) {
                    d = __fmaf_rn(v_raw, p.inv_temp, -mx_scaled);
                    if (!isfinite(d) || d < p.log_cut) continue;
                } else {
                    d = (v_raw - mx) * p.inv_temp;
                    if (!isfinite(d) || d < p.log_cut) continue;
                }
                v = d + dspark_gumbel(key, uint32_t(i));
            } else {
                const float g = dspark_gumbel(key, uint32_t(i));
                v = scale_logit ? __fmaf_rn(v_raw, p.inv_temp, g) : __fmaf_rn(p.temp, g, v_raw);
            }
            if (isfinite(v) && dspark_better_max(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
    }
    block_argmax_reduce<8>(bv, bi);
    if (threadIdx.x == 0) {
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

__global__ void k_dspark_argmax_stage2(const float * __restrict__ blk_val, const int * __restrict__ blk_idx,
                                       int n_blocks, int * __restrict__ out_tok) {
    const int tid = int(threadIdx.x);
    float bv = (tid < n_blocks) ? blk_val[tid] : -INFINITY;
    int bi = (tid < n_blocks) ? blk_idx[tid] : -1;
    block_argmax_reduce<4>(bv, bi);
    if (tid == 0) out_tok[0] = bi >= 0 ? bi : 0;
}

__global__ void k_dspark_conf_dot(const float * __restrict__ conf_w, const float * __restrict__ h_norm,
                                  const float * __restrict__ m_vec, int H, int R, float conf_bias,
                                  float * __restrict__ out_prob) {
    __shared__ float red[32];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) sum = __fmaf_rn(conf_w[i], h_norm[i], sum);
    for (int i = threadIdx.x; i < R; i += blockDim.x) sum = __fmaf_rn(conf_w[H + i], m_vec[i], sum);
    sum = common::warp_sum(sum);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        float tot = lane < nw ? red[lane] : 0.0f;
        tot = common::warp_sum(tot);
        if (lane == 0) out_prob[0] = common::sigm(tot + conf_bias);
    }
}

__global__ void k_dspark_f32_to_half_rowscale(const float * __restrict__ x, __half * __restrict__ out_h,
                                              float * __restrict__ row_scales, int cols) {
    __shared__ float smax[32];
    const int row = blockIdx.x;
    const float * xr = x + size_t(row) * size_t(cols);
    __half * yr = out_h + size_t(row) * size_t(cols);
    float amax = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = fabsf(xr[i]);
        if (v > amax) amax = v;
    }
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        float m = lane < nw ? smax[lane] : 0.0f;
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) smax[0] = m;
    }
    __syncthreads();
    const float m = smax[0];
    // Keep values inside [-64, 64] with an exact power-of-two scale (zero extra mantissa rounding).
    const float scale = (m > 64.0f) ? exp2f(ceilf(log2f(m * (1.0f / 64.0f)))) : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) row_scales[row] = scale;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) yr[i] = __float2half_rn(xr[i] * inv_scale);
}

__global__ void k_dspark_scale_rows(float * __restrict__ y, const float * __restrict__ row_scales, int cols) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    const float s = row_scales[row];
    if (s != 1.0f) y[size_t(row) * size_t(cols) + size_t(col)] *= s;
}

}  // namespace

void ds41_hc_collapse_into(const float * h, const float * pre, float * dst,
                           int col_off, int stride, int hc, int H, int n, cudaStream_t s) {
    if (n <= 0 || H <= 0 || hc <= 0) return;
    const dim3 grid(unsigned((H + 255) / 256), unsigned(n));
    k_hc_collapse_into<<<grid, 256, 0, s>>>(h, pre, dst, col_off, stride, hc, H, n);
}

void ds41_dspark_gather_row(const void * table, DsparkRowType dtype, const int * tok_id,
                            float * out_f32, __half * out_h, int rows, int width, cudaStream_t s) {
    if (width <= 0 || rows <= 0) return;
    k_dspark_gather_row<<<unsigned((width + 255) / 256), 256, 0, s>>>(table, dtype, tok_id, out_f32, out_h, rows, width);
}

void ds41_dspark_add_argmax(const float * logits, const float * add, int n, float * tmp_vals, int * tmp_idx,
                            int * out_tok, cudaStream_t s) {
    if (n <= 0) return;
    const int nb = std::min(kDsparkArgmaxBlocks, (n + 255) / 256);
    k_dspark_add_argmax_stage1<<<unsigned(nb), 256, 0, s>>>(logits, add, n, tmp_vals, tmp_idx);
    k_dspark_argmax_stage2<<<1, 128, 0, s>>>(tmp_vals, tmp_idx, nb, out_tok);
}

void ds41_dspark_add_argmax_coupled(const float * logits, const float * add, int n,
                                    const DsparkDraftNoise * noise, int pos_step, bool use_log_cut,
                                    float * row_max_buf, float * tmp_vals, int * tmp_idx,
                                    int * out_tok, cudaStream_t s) {
    if (n <= 0) return;
    if (!noise)
        throw std::invalid_argument("ds41_dspark_add_argmax_coupled: noise must not be null");
    const int nb = std::min(kDsparkArgmaxBlocks, (n + 255) / 256);
    if (use_log_cut) {
        if (!row_max_buf)
            throw std::invalid_argument("ds41_dspark_add_argmax_coupled: row_max_buf required when use_log_cut is true");
        const auto raddr = reinterpret_cast<uintptr_t>(row_max_buf);
        const auto taddr = reinterpret_cast<uintptr_t>(tmp_vals);
        if (raddr >= taddr && (raddr - taddr) < size_t(nb) * sizeof(float))
            throw std::invalid_argument("ds41_dspark_add_argmax_coupled: row_max_buf must not alias tmp_vals[0..nb-1]");
        k_dspark_max_stage1<<<unsigned(nb), 256, 0, s>>>(logits, add, n, tmp_vals);
        k_dspark_max_stage2<<<1, 128, 0, s>>>(tmp_vals, nb, row_max_buf);
        k_dspark_add_argmax_coupled_stage1<true><<<unsigned(nb), 256, 0, s>>>(
            logits, add, n, noise, pos_step, row_max_buf, tmp_vals, tmp_idx);
    } else {
        k_dspark_add_argmax_coupled_stage1<false><<<unsigned(nb), 256, 0, s>>>(
            logits, add, n, noise, pos_step, nullptr, tmp_vals, tmp_idx);
    }
    k_dspark_argmax_stage2<<<1, 128, 0, s>>>(tmp_vals, tmp_idx, nb, out_tok);
}

void ds41_dspark_conf_dot(const float * conf_w, const float * h_norm, const float * m_vec,
                          int H, int R, float * out_prob, cudaStream_t s, float conf_bias) {
    k_dspark_conf_dot<<<1, 256, 0, s>>>(conf_w, h_norm, m_vec, H, R, conf_bias, out_prob);
}

void ds41_dspark_f32_to_half_rowscale(const float * x, __half * out_h, float * row_scales,
                                      int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    k_dspark_f32_to_half_rowscale<<<unsigned(rows), 256, 0, s>>>(x, out_h, row_scales, cols);
}

void ds41_dspark_scale_rows(float * y, const float * row_scales, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 grid(unsigned((cols + 255) / 256), unsigned(rows));
    k_dspark_scale_rows<<<grid, 256, 0, s>>>(y, row_scales, cols);
}

}  // namespace tqllm_cuda
