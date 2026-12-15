#include "deepseek41_kernels.cuh"
#include "common.cuh"
#include "common_kernels.cuh"
#include "device_caps.hpp"

#include <cub/cub.cuh>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

void ck_launch(const char * where) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sigm_d(float x) {
    return x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
}

__device__ __forceinline__ float softplus_d(float x) {
    if (x > 20.f) return x;
    if (x < -20.f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float silu_d(float x) {
    return x * sigm_d(x);
}

constexpr uint32_t kMaxHc = 8;

__global__ void hc_mixes_k(const float * __restrict__ h, const float * __restrict__ mixes_raw,
                           const float * __restrict__ scale, const float * __restrict__ base,
                           uint32_t hc, uint32_t H, uint32_t iters, float hc_eps, float norm_eps,
                           float * __restrict__ pre_out, float * __restrict__ post_out,
                           float * __restrict__ comb_out) {
    __shared__ float red[32];
    const uint32_t t = blockIdx.x;
    const uint32_t total = hc * H;
    const uint32_t mix_hc = (2 + hc) * hc;
    const float * h_t = h + size_t(t) * total;
    const float * mix_t = mixes_raw + size_t(t) * mix_hc;
    float * pre_t = pre_out + size_t(t) * hc;
    float * post_t = post_out + size_t(t) * hc;
    float * comb_t = comb_out + size_t(t) * hc * hc;

    double ss = 0.0;
    for (uint32_t i = threadIdx.x; i < total; i += blockDim.x) {
        const double v = double(h_t[i]);
        ss += v * v;
    }
    const float ss_f = common::block_sum(static_cast<float>(ss), red);
    if (hc == 4u) {
        if (threadIdx.x >= 32u) return;
        const uint32_t lane = threadIdx.x;
        const float rs = rsqrtf(ss_f / float(total) + norm_eps);
        const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        if (lane < 4u) {
            pre_t[lane] = sigm_d((mix_t[lane] * rs) * sc0 + base[lane]) + hc_eps;
            post_t[lane] = 2.f * sigm_d((mix_t[4u + lane] * rs) * sc1 + base[4u + lane]);
        }
        if (lane < 16u) {
            float v = (mix_t[8u + lane] * rs) * sc2 + base[8u + lane];
            float mx = v;
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFu, mx, 2));
            float e = expf(v - mx);
            float rsum = e;
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 2);
            e = e / rsum + hc_eps;
            float csum = e;
            csum += __shfl_xor_sync(0xFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFu, csum, 8);
            e /= (csum + hc_eps);
            for (uint32_t it = 1; it < iters; ++it) {
                float rs2 = e;
                rs2 += __shfl_xor_sync(0xFFFFu, rs2, 1);
                rs2 += __shfl_xor_sync(0xFFFFu, rs2, 2);
                e /= (rs2 + hc_eps);
                float cs2 = e;
                cs2 += __shfl_xor_sync(0xFFFFu, cs2, 4);
                cs2 += __shfl_xor_sync(0xFFFFu, cs2, 8);
                e /= (cs2 + hc_eps);
            }
            comb_t[lane] = e;
        }
        return;
    }
    const float total_ss = ss_f;
    if (threadIdx.x != 0) return;

    const float rs = rsqrtf(total_ss / float(total) + norm_eps);
    const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
    for (uint32_t j = 0; j < hc; ++j) {
        pre_t[j] = sigm_d((mix_t[j] * rs) * sc0 + base[j]) + hc_eps;
        post_t[j] = 2.f * sigm_d((mix_t[hc + j] * rs) * sc1 + base[hc + j]);
    }
    float comb[kMaxHc * kMaxHc];
    for (uint32_t r = 0; r < hc; ++r) {
        float mx = -FLT_MAX;
        for (uint32_t c = 0; c < hc; ++c) {
            const float v = (mix_t[2 * hc + r * hc + c] * rs) * sc2 + base[2 * hc + r * hc + c];
            comb[r * hc + c] = v;
            mx = fmaxf(mx, v);
        }
        float rsum = 0.f;
        for (uint32_t c = 0; c < hc; ++c) {
            const float e = expf(comb[r * hc + c] - mx);
            comb[r * hc + c] = e;
            rsum += e;
        }
        for (uint32_t c = 0; c < hc; ++c) {
            comb[r * hc + c] = comb[r * hc + c] / rsum + hc_eps;
        }
    }
    for (uint32_t c = 0; c < hc; ++c) {
        float csum = 0.f;
        for (uint32_t r = 0; r < hc; ++r) csum += comb[r * hc + c];
        const float inv = 1.f / (csum + hc_eps);
        for (uint32_t r = 0; r < hc; ++r) comb[r * hc + c] *= inv;
    }
    for (uint32_t it = 1; it < iters; ++it) {
        for (uint32_t r = 0; r < hc; ++r) {
            float rsum = 0.f;
            for (uint32_t c = 0; c < hc; ++c) rsum += comb[r * hc + c];
            const float inv = 1.f / (rsum + hc_eps);
            for (uint32_t c = 0; c < hc; ++c) comb[r * hc + c] *= inv;
        }
        for (uint32_t c = 0; c < hc; ++c) {
            float csum = 0.f;
            for (uint32_t r = 0; r < hc; ++r) csum += comb[r * hc + c];
            const float inv = 1.f / (csum + hc_eps);
            for (uint32_t r = 0; r < hc; ++r) comb[r * hc + c] *= inv;
        }
    }
    for (uint32_t i = 0; i < hc * hc; ++i) comb_t[i] = comb[i];
}

__global__ void hc_pre_rmsnorm_k(const float * __restrict__ h, const float * __restrict__ pre,
                                 const float * __restrict__ norm_w, uint32_t hc, uint32_t H, float norm_eps,
                                 float * __restrict__ out_f32, __half * __restrict__ out_f16) {
    __shared__ float red[32];
    __shared__ float pw[kMaxHc];
    const uint32_t t = blockIdx.x;
    const float * h_t = h + size_t(t) * hc * H;
    const float * pre_t = pre + size_t(t) * hc;
    float * of32 = out_f32 + size_t(t) * H;
    __half * of16 = out_f16 ? (out_f16 + size_t(t) * H) : nullptr;
    if (threadIdx.x < hc) pw[threadIdx.x] = pre_t[threadIdx.x];
    __syncthreads();

    double ss = 0.0;
    for (uint32_t j = threadIdx.x; j < H; j += blockDim.x) {
        float acc = 0.f;
        for (uint32_t s = 0; s < hc; ++s) acc += pw[s] * h_t[size_t(s) * H + j];
        of32[j] = acc;
        ss += double(acc) * double(acc);
    }
    const float inv = rsqrtf(common::block_sum(static_cast<float>(ss), red) / float(H) + norm_eps);
    for (uint32_t j = threadIdx.x; j < H; j += blockDim.x) {
        float v = of32[j] * inv;
        if (norm_w) v *= norm_w[j];
        of32[j] = v;
        if (of16) of16[j] = __float2half(v);
    }
}

__global__ void hc_post_k(const float * __restrict__ f, const float * __restrict__ h_in,
                          const float * __restrict__ post, const float * __restrict__ comb, uint32_t hc, uint32_t H,
                          float * __restrict__ h_out) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const uint32_t t = blockIdx.y;
    const float fj = f[size_t(t) * H + j];
    const float * h_t = h_in + size_t(t) * hc * H;
    const float * post_t = post + size_t(t) * hc;
    const float * comb_t = comb + size_t(t) * hc * hc;
    float * out_t = h_out + size_t(t) * hc * H;
    for (uint32_t d = 0; d < hc; ++d) {
        float acc = post_t[d] * fj;
        for (uint32_t s = 0; s < hc; ++s) acc += comb_t[s * hc + d] * h_t[size_t(s) * H + j];
        out_t[size_t(d) * H + j] = acc;
    }
}

__global__ void engram_gate_add_k(float * __restrict__ h, const float * __restrict__ ekv,
                                  const float * __restrict__ egate, uint32_t hc, uint32_t H, float norm_eps) {
    __shared__ float red[32];
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    float * hc_ptr = h + (size_t(t) * hc + c) * H;
    const float * k_ptr = ekv + (size_t(t) * (hc + 1) + c) * H;
    const float * w_ptr = egate + size_t(c) * H;
    const float * val = ekv + (size_t(t) * (hc + 1) + hc) * H;

    float sh = 0.f, sk = 0.f, dot = 0.f;
    for (uint32_t j = threadIdx.x; j < H; j += blockDim.x) {
        const float hv = hc_ptr[j], kv = k_ptr[j], wv = w_ptr[j];
        sh += hv * hv;
        sk += kv * kv;
        dot += hv * wv * kv;
    }
    const float rsh = common::block_sum(sh, red);
    const float rsk = common::block_sum(sk, red);
    const float rdot = common::block_sum(dot, red);
    const float rstd_h = rsqrtf(rsh / float(H) + norm_eps);
    const float rstd_k = rsqrtf(rsk / float(H) + norm_eps);
    const float ndot = rdot * rstd_h * rstd_k * rsqrtf(float(H));
    const float ssqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
    const float gate = sigm_d(ssqrt);
    for (uint32_t j = threadIdx.x; j < H; j += blockDim.x) {
        hc_ptr[j] += gate * val[j];
    }
}

__global__ void rope_interleaved_last_k(float * __restrict__ vec, uint32_t n_vecs, uint32_t full_dim, uint32_t rope_dim,
                                        const float * __restrict__ cos_row, const float * __restrict__ sin_row,
                                        float sgn) {
    const uint32_t half = rope_dim >> 1;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vecs * half) return;
    const uint32_t v = idx / half;
    const uint32_t i = idx % half;
    const uint32_t off = v * full_dim + (full_dim - rope_dim) + 2 * i;
    const float re = vec[off], im = vec[off + 1];
    const float c = cos_row[i], s = sgn * sin_row[i];
    vec[off] = re * c - im * s;
    vec[off + 1] = re * s + im * c;
}

__global__ void rope_interleaved_last_batch_k(float * __restrict__ vec, uint32_t n, uint32_t vecs_per_tok,
                                              uint32_t full_dim, uint32_t rope_dim,
                                              const float * __restrict__ cos_table,
                                              const float * __restrict__ sin_table, uint32_t pos0, uint32_t pos_step,
                                              float sgn) {
    const uint32_t half = rope_dim >> 1;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n * vecs_per_tok * half;
    if (idx >= total) return;
    const uint32_t t = idx / (vecs_per_tok * half);
    const uint32_t rem = idx % (vecs_per_tok * half);
    const uint32_t v = rem / half;
    const uint32_t i = rem % half;
    const uint32_t off = (t * vecs_per_tok + v) * full_dim + (full_dim - rope_dim) + 2 * i;
    const float re = vec[off], im = vec[off + 1];
    const size_t ro = size_t(pos0 + t * pos_step) * half + i;
    const float c = cos_table[ro], s = sgn * sin_table[ro];
    vec[off] = re * c - im * s;
    vec[off + 1] = re * s + im * c;
}

__global__ void compress_pool_r1_batch_k(const float * __restrict__ ckv, const float * __restrict__ norm_w,
                                         uint32_t pos0, uint32_t kd, float norm_eps,
                                         float * __restrict__ compress_kv, float * __restrict__ idx_latent_out) {
    __shared__ float red[32];
    const uint32_t t = blockIdx.x;
    const float * x = ckv + size_t(t) * kd;
    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        const float v = x[d];
        ss += v * v;
    }
    const float inv = rsqrtf(common::block_sum(ss, red) / float(kd) + norm_eps);
    float * ck = compress_kv + size_t(pos0 + t) * kd;
    float * il = idx_latent_out ? (idx_latent_out + size_t(t) * kd) : nullptr;
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        const float y = x[d] * inv * norm_w[d];
        ck[d] = y;
        if (il) il[d] = y;
    }
}

__global__ void compress_pool_aligned_batch_k(const float * __restrict__ ckv, const float * __restrict__ cgate,
                                              const float * __restrict__ norm_w, uint32_t g0, uint32_t t_base,
                                              uint32_t out_off, uint32_t ratio, uint32_t kd, float norm_eps,
                                              float * __restrict__ compress_kv, float * __restrict__ idx_latent_out) {
    __shared__ float red[32];
    const uint32_t b = blockIdx.x;
    const uint32_t t0 = t_base + b * ratio;
    float * ck = compress_kv + size_t(g0 + b) * kd;
    float * il = idx_latent_out ? (idx_latent_out + size_t(out_off + b) * kd) : nullptr;

    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        float mx = -FLT_MAX;
        for (uint32_t s = 0; s < ratio; ++s) mx = fmaxf(mx, cgate[size_t(t0 + s) * kd + d]);
        float se = 0.f, acc = 0.f;
        for (uint32_t s = 0; s < ratio; ++s) {
            const float e = expf(cgate[size_t(t0 + s) * kd + d] - mx);
            se += e;
            acc += e * ckv[size_t(t0 + s) * kd + d];
        }
        const float p = acc / se;
        ck[d] = p;
        ss += p * p;
    }
    const float inv = rsqrtf(common::block_sum(ss, red) / float(kd) + norm_eps);
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        const float y = ck[d] * inv * norm_w[d];
        ck[d] = y;
        if (il) il[d] = y;
    }
}

__global__ void compress_store_pool_k(const float * __restrict__ ckv, const float * __restrict__ cgate,
                                      const float * __restrict__ norm_w, float * __restrict__ kv_state,
                                      float * __restrict__ sc_state, uint32_t slot, uint32_t ratio, uint32_t kd,
                                      float norm_eps, bool pool_now, float * __restrict__ latent_out) {
    __shared__ float red[32];
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        kv_state[size_t(slot) * kd + d] = ckv[d];
        sc_state[size_t(slot) * kd + d] = cgate[d];
    }
    __syncthreads();
    if (!pool_now || !latent_out) return;

    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        float mx = -FLT_MAX;
        for (uint32_t s = 0; s < ratio; ++s) mx = fmaxf(mx, sc_state[size_t(s) * kd + d]);
        float se = 0.f, acc = 0.f;
        for (uint32_t s = 0; s < ratio; ++s) {
            const float e = expf(sc_state[size_t(s) * kd + d] - mx);
            se += e;
            acc += e * kv_state[size_t(s) * kd + d];
        }
        const float p = acc / se;
        latent_out[d] = p;
        ss += p * p;
    }
    const float inv = rsqrtf(common::block_sum(ss, red) / float(kd) + norm_eps);
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        latent_out[d] = latent_out[d] * inv * norm_w[d];
    }
}

__global__ void indexer_score_k(const float * __restrict__ iq, const float * __restrict__ iw,
                                const float * __restrict__ idx_k_cache, uint32_t compress_len, uint32_t ih,
                                uint32_t ikd, float iw_scale, float * __restrict__ scores_out) {
    __shared__ float red[32];
    const uint32_t t = blockIdx.x;
    if (t >= compress_len) return;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const float * kptr = idx_k_cache + size_t(t) * ikd;

    float acc = 0.f;
    for (uint32_t h = warp; h < ih; h += nw) {
        const float * qptr = iq + size_t(h) * ikd;
        float dp = 0.f;
        for (uint32_t d = lane; d < ikd; d += 32) dp += qptr[d] * kptr[d];
        dp = common::warp_sum(dp);
        if (lane == 0 && dp > 0.f) acc += dp * (iw[h] * iw_scale);
    }
    const float total = common::block_sum(acc, red);
    if (threadIdx.x == 0) scores_out[t] = (total == 0.f ? 0.f : total);  // avoid -0.0f for radix sort tie-break
}

__global__ void block_max_k(const float * __restrict__ scores, uint32_t compress_len, uint32_t bs, uint32_t last_blk,
                            float * __restrict__ blk_scores) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nblk = (compress_len + bs - 1) / bs;
    if (b >= nblk) return;
    if (b == last_blk) {
        blk_scores[b] = FLT_MAX;
        return;
    }
    const uint32_t t0 = b * bs;
    const uint32_t t1 = min(t0 + bs, compress_len);
    float mx = -FLT_MAX;
    for (uint32_t t = t0; t < t1; ++t) mx = fmaxf(mx, scores[t]);
    blk_scores[b] = (mx == 0.f ? 0.f : mx);
}

__global__ void iota_i32_k(int32_t * __restrict__ out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = static_cast<int32_t>(i);
}

__global__ void clear_u8_k(uint8_t * __restrict__ dst, uint32_t n, uint8_t val) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void mark_blocks_k(uint8_t * __restrict__ mask, uint32_t compress_len, uint32_t bs,
                              const float * __restrict__ blk_sorted, const int32_t * __restrict__ blk_ids,
                              uint32_t keep_blks) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= keep_blks) return;
    if (blk_sorted[k] <= -FLT_MAX * 0.5f) return;
    const uint32_t b = static_cast<uint32_t>(blk_ids[k]);
    const uint32_t t0 = b * bs;
    const uint32_t t1 = min(t0 + bs, compress_len);
    for (uint32_t t = t0; t < t1; ++t) mask[t] = 1;
}

__global__ void apply_cand_mask_k(float * __restrict__ scores, const uint8_t * __restrict__ mask, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !mask[i]) scores[i] = -FLT_MAX;
}

__global__ void sparse_attn_sink_k(const float * __restrict__ q, const float * __restrict__ win_kv,
                                   const float * __restrict__ compress_kv, const int32_t * __restrict__ topk_idxs,
                                   const float * __restrict__ attn_sinks, uint32_t win_start, uint32_t n_win,
                                   uint32_t win_size, uint32_t kd, uint32_t n_comp, float * __restrict__ o_out) {
    extern __shared__ float sh_logits[];
    __shared__ float red[32];
    const uint32_t h = blockIdx.x;
    const uint32_t M = n_win + n_comp;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const float * qh = q + size_t(h) * kd;
    const float scale = rsqrtf(float(kd));

    auto kv_row = [&](uint32_t m) -> const float * {
        if (m < n_win) {
            const uint32_t t = win_start + m;
            return win_kv + size_t(t % win_size) * kd;
        }
        return compress_kv + size_t(topk_idxs[m - n_win]) * kd;
    };

    for (uint32_t m = warp; m < M; m += nw) {
        const float * kptr = kv_row(m);
        float dp = 0.f;
        for (uint32_t d = lane; d < kd; d += 32) dp += qh[d] * kptr[d];
        dp = common::warp_sum(dp);
        if (lane == 0) sh_logits[m] = dp * scale;
    }
    __syncthreads();

    const float sink = attn_sinks[h];
    float local_mx = sink;
    for (uint32_t m = threadIdx.x; m < M; m += blockDim.x) local_mx = fmaxf(local_mx, sh_logits[m]);
    const float mx = common::block_max(local_mx, red);

    float local_sum = 0.f;
    for (uint32_t m = threadIdx.x; m < M; m += blockDim.x) {
        const float e = expf(sh_logits[m] - mx);
        sh_logits[m] = e;
        local_sum += e;
    }
    const float denom = common::block_sum(local_sum, red) + expf(sink - mx);
    const float inv_denom = 1.f / denom;
    __syncthreads();

    float * oh = o_out + size_t(h) * kd;
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        float acc = 0.f;
        for (uint32_t m = 0; m < M; ++m) acc += sh_logits[m] * kv_row(m)[d];
        oh[d] = acc * inv_denom;
    }
}

__global__ void sparse_attn_sink_batch_k(const float * __restrict__ q, const float * __restrict__ win_kv,
                                         const float * __restrict__ chunk_kv, const float * __restrict__ compress_kv,
                                         const int32_t * __restrict__ topk_idxs, uint32_t topk_cap,
                                         const float * __restrict__ attn_sinks, uint32_t pos0, uint32_t win_size,
                                         uint32_t kd, uint32_t heads, uint32_t ratio, float * __restrict__ o_out) {
    extern __shared__ float sh_logits[];
    __shared__ float red[32];
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t pos = pos0 + t;
    const uint32_t n_win = min(pos + 1, win_size);
    const uint32_t win_start = pos + 1 - n_win;
    const uint32_t compress_len = ratio ? (pos + 1) / ratio : 0;
    const uint32_t n_comp = topk_cap ? min(topk_cap, compress_len) : 0;
    const uint32_t M = n_win + n_comp;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const float * qh = q + (size_t(t) * heads + h) * kd;
    const int32_t * tk_t = topk_idxs ? (topk_idxs + size_t(t) * topk_cap) : nullptr;
    const float scale = rsqrtf(float(kd));

    auto kv_row = [&](uint32_t m) -> const float * {
        if (m < n_win) {
            const uint32_t w = win_start + m;
            if (w >= pos0) return chunk_kv + size_t(w - pos0) * kd;
            return win_kv + size_t(w % win_size) * kd;
        }
        const uint32_t j = m - n_win;
        const int32_t ci = (compress_len <= topk_cap || !tk_t) ? int32_t(j) : tk_t[j];
        return compress_kv + size_t(ci) * kd;
    };

    for (uint32_t m = warp; m < M; m += nw) {
        const float * kptr = kv_row(m);
        float dp = 0.f;
        for (uint32_t d = lane; d < kd; d += 32) dp += qh[d] * kptr[d];
        dp = common::warp_sum(dp);
        if (lane == 0) sh_logits[m] = dp * scale;
    }
    __syncthreads();

    const float sink = attn_sinks[h];
    float local_mx = sink;
    for (uint32_t m = threadIdx.x; m < M; m += blockDim.x) local_mx = fmaxf(local_mx, sh_logits[m]);
    const float mx = common::block_max(local_mx, red);

    float local_sum = 0.f;
    for (uint32_t m = threadIdx.x; m < M; m += blockDim.x) {
        const float e = expf(sh_logits[m] - mx);
        sh_logits[m] = e;
        local_sum += e;
    }
    const float denom = common::block_sum(local_sum, red) + expf(sink - mx);
    const float inv_denom = 1.f / denom;
    __syncthreads();

    float * oh = o_out + (size_t(t) * heads + h) * kd;
    for (uint32_t d = threadIdx.x; d < kd; d += blockDim.x) {
        float acc = 0.f;
        for (uint32_t m = 0; m < M; ++m) acc += sh_logits[m] * kv_row(m)[d];
        oh[d] = acc * inv_denom;
    }
}

template <int H_TILE, int KV_TILE, bool BATCH>
__global__ void __launch_bounds__(256) sparse_attn_gqa_k(
    const float * __restrict__ q, const float * __restrict__ win_kv, const float * __restrict__ chunk_kv,
    const float * __restrict__ compress_kv, const int32_t * __restrict__ topk_idxs, uint32_t topk_cap,
    const float * __restrict__ attn_sinks, uint32_t pos0, uint32_t win_size, uint32_t kd, uint32_t heads,
    uint32_t ratio, float * __restrict__ o_out) {
    extern __shared__ float sh_mem[];
    const uint32_t h0 = blockIdx.x * uint32_t(H_TILE);
    const uint32_t t = blockIdx.y;
    const uint32_t pos = pos0 + t;
    const uint32_t n_win = min(pos + 1, win_size);
    const uint32_t win_start = pos + 1 - n_win;
    const uint32_t compress_len = BATCH ? (ratio ? (pos + 1) / ratio : 0u) : topk_cap;
    const uint32_t n_comp = BATCH ? (topk_cap ? min(topk_cap, compress_len) : 0u) : topk_cap;
    const uint32_t M = n_win + n_comp;
    const int32_t * tk_t = topk_idxs ? (topk_idxs + size_t(t) * topk_cap) : nullptr;
    const float scale = rsqrtf(float(kd));

    float * Q_s = sh_mem;
    float * K_tile = Q_s + size_t(H_TILE) * kd;
    float * sh_s = K_tile + size_t(KV_TILE) * kd;
    float * sh_p = sh_s + size_t(H_TILE) * KV_TILE;
    float * sh_alpha = sh_p + size_t(H_TILE) * KV_TILE;
    float * m_s = sh_alpha + H_TILE;
    float * l_s = m_s + H_TILE;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (uint32_t i = tid; i < uint32_t(H_TILE) * kd; i += 256) {
        const uint32_t hi = i / kd, d = i % kd;
        const uint32_t h = h0 + hi;
        Q_s[i] = (h < heads) ? q[(size_t(t) * heads + h) * kd + d] : 0.f;
    }
    if (tid < uint32_t(H_TILE)) {
        const uint32_t h = h0 + tid;
        m_s[tid] = (h < heads) ? attn_sinks[h] : 0.f;
        l_s[tid] = 1.f;
    }
    __syncthreads();

    float acc0[H_TILE]{};
    float acc1[H_TILE]{};
    const uint32_t d0 = tid, d1 = tid + 256;

    auto kv_row = [&](uint32_t m) -> const float * {
        if (m < n_win) {
            const uint32_t w = win_start + m;
            if (BATCH && w >= pos0) return chunk_kv + size_t(w - pos0) * kd;
            return win_kv + size_t(w % win_size) * kd;
        }
        const uint32_t j = m - n_win;
        const int32_t ci = (!BATCH) ? (tk_t ? tk_t[j] : int32_t(j))
                                    : ((compress_len <= topk_cap || !tk_t) ? int32_t(j) : tk_t[j]);
        return compress_kv + size_t(ci) * kd;
    };

    for (uint32_t m0 = 0; m0 < M; m0 += uint32_t(KV_TILE)) {
        const uint32_t cnt = min(uint32_t(KV_TILE), M - m0);
        if (warp < cnt) {
            const float * kptr = kv_row(m0 + warp);
            float dp[H_TILE]{};
            for (uint32_t d = lane; d < kd; d += 32) {
                const float kv = kptr[d];
                K_tile[size_t(warp) * kd + d] = kv;
#pragma unroll
                for (int hi = 0; hi < H_TILE; ++hi) dp[hi] += Q_s[size_t(hi) * kd + d] * kv;
            }
#pragma unroll
            for (int hi = 0; hi < H_TILE; ++hi) {
                const float s = common::warp_sum(dp[hi]);
                if (lane == 0) sh_s[hi * KV_TILE + int(warp)] = s * scale;
            }
        }
        __syncthreads();

        if (tid < uint32_t(H_TILE)) {
            float m_new = m_s[tid];
            for (uint32_t w = 0; w < cnt; ++w) m_new = fmaxf(m_new, sh_s[int(tid) * KV_TILE + int(w)]);
            const float alpha = expf(m_s[tid] - m_new);
            float l_add = 0.f;
            for (uint32_t w = 0; w < cnt; ++w) {
                const float p = expf(sh_s[int(tid) * KV_TILE + int(w)] - m_new);
                sh_p[int(tid) * KV_TILE + int(w)] = p;
                l_add += p;
            }
            sh_alpha[tid] = alpha;
            m_s[tid] = m_new;
            l_s[tid] = l_s[tid] * alpha + l_add;
        }
        __syncthreads();

        if (d0 < kd) {
#pragma unroll
            for (int hi = 0; hi < H_TILE; ++hi) {
                float a = acc0[hi] * sh_alpha[hi];
                for (uint32_t w = 0; w < cnt; ++w) a += sh_p[hi * KV_TILE + int(w)] * K_tile[size_t(w) * kd + d0];
                acc0[hi] = a;
            }
        }
        if (d1 < kd) {
#pragma unroll
            for (int hi = 0; hi < H_TILE; ++hi) {
                float a = acc1[hi] * sh_alpha[hi];
                for (uint32_t w = 0; w < cnt; ++w) a += sh_p[hi * KV_TILE + int(w)] * K_tile[size_t(w) * kd + d1];
                acc1[hi] = a;
            }
        }
        __syncthreads();
    }

    for (int hi = 0; hi < H_TILE; ++hi) {
        const uint32_t h = h0 + uint32_t(hi);
        if (h >= heads) continue;
        const float inv = 1.f / l_s[hi];
        float * oh = o_out + (size_t(t) * heads + h) * kd;
        if (d0 < kd) oh[d0] = acc0[hi] * inv;
        if (d1 < kd) oh[d1] = acc1[hi] * inv;
    }
}

#if !TQLLM_SM70_PATH
template <int KD>
__global__ void __launch_bounds__(256, 2) sparse_attn_tc_k(
    const float * __restrict__ q, const float * __restrict__ win_kv, const float * __restrict__ chunk_kv,
    const float * __restrict__ compress_kv, const int32_t * __restrict__ topk_idxs, uint32_t topk_cap,
    const float * __restrict__ attn_sinks, uint32_t pos0, uint32_t win_size, uint32_t heads,
    uint32_t ratio, float * __restrict__ o_out) {
    constexpr int H_TILE = 16, KV_TILE = 16, SQ = KD + 8, SP = 24;
    constexpr int D_PER_WARP = KD / 8;
    constexpr int DS_STEPS = D_PER_WARP / 8;
    __shared__ __align__(16) __half Q_s[H_TILE * SQ];
    __shared__ __align__(16) __half K_tile[KV_TILE * SQ];
    __shared__ __align__(16) __half P_s[H_TILE * SP];
    __shared__ float S_red[8][16][16];
    __shared__ float alpha_s[16], m_s[16], l_s[16];

    const uint32_t h0 = blockIdx.x * uint32_t(H_TILE);
    const uint32_t t = blockIdx.y;
    const uint32_t pos = pos0 + t;
    const uint32_t n_win = min(pos + 1, win_size);
    const uint32_t win_start = pos + 1 - n_win;
    const uint32_t compress_len = ratio ? (pos + 1) / ratio : 0u;
    const uint32_t n_comp = topk_cap ? min(topk_cap, compress_len) : 0u;
    const uint32_t M = n_win + n_comp;
    const int32_t * tk_t = topk_idxs ? (topk_idxs + size_t(t) * topk_cap) : nullptr;
    const float scale = rsqrtf(float(KD));

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, l = lane & 3;
    for (uint32_t i = tid; i < uint32_t(H_TILE * KD); i += 256) {
        const uint32_t hi = i / uint32_t(KD), d = i % uint32_t(KD);
        const uint32_t h = h0 + hi;
        Q_s[hi * SQ + d] = (h < heads) ? __float2half_rn(q[(size_t(t) * heads + h) * KD + d]) : __float2half_rn(0.f);
    }
    if (tid < uint32_t(H_TILE)) {
        const uint32_t h = h0 + tid;
        m_s[tid] = (h < heads) ? attn_sinks[h] : 0.f;
        l_s[tid] = 1.f;
    }
    __syncthreads();

    float acc[DS_STEPS][4] = {};
    auto kv_row = [&](uint32_t m) -> const float * {
        if (m < n_win) {
            const uint32_t w = win_start + m;
            if (w >= pos0) return chunk_kv + size_t(w - pos0) * KD;
            return win_kv + size_t(w % win_size) * KD;
        }
        const uint32_t j = m - n_win;
        const int32_t ci = (compress_len <= topk_cap || !tk_t) ? int32_t(j) : tk_t[j];
        return compress_kv + size_t(ci) * KD;
    };

    for (uint32_t m0 = 0; m0 < M; m0 += uint32_t(KV_TILE)) {
        const uint32_t cnt = min(uint32_t(KV_TILE), M - m0);
        for (uint32_t w = 0; w < cnt; ++w) {
            const float * kptr = kv_row(m0 + w);
            for (uint32_t d = tid; d < uint32_t(KD); d += 256) K_tile[w * SQ + d] = __float2half_rn(kptr[d]);
        }
        for (uint32_t w = cnt; w < uint32_t(KV_TILE); ++w) {
            for (uint32_t d = tid; d < uint32_t(KD); d += 256) K_tile[w * SQ + d] = __float2half_rn(0.f);
        }
        __syncthreads();

        const int k_start = int(warp) * D_PER_WARP;
#pragma unroll
        for (int j = 0; j < 16; j += 8) {
            float sc[4] = {};
            for (int kk = 0; kk < D_PER_WARP; kk += 16) {
                uint32_t a[4], b[2];
                tqllm_dev::ldsm_x4(a, &Q_s[(lane & 15) * SQ + k_start + kk + (lane >> 4) * 8]);
                tqllm_dev::ldsm<2, false>(b, &K_tile[(j + (lane & 7)) * SQ + k_start + kk + ((lane >> 3) & 1) * 8]);
                tqllm_dev::mma_f32_f16_k16r(sc[0], sc[1], sc[2], sc[3], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
            S_red[warp][g][j + 2 * l] = sc[0];
            S_red[warp][g][j + 2 * l + 1] = sc[1];
            S_red[warp][g + 8][j + 2 * l] = sc[2];
            S_red[warp][g + 8][j + 2 * l + 1] = sc[3];
        }
        __syncthreads();

        {
            const uint32_t row = tid >> 4, col = tid & 15;
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += S_red[w][row][col];
            const float sv = (col < cnt) ? (sum * scale) : -1e30f;
            float mx = sv;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = m_s[row];
            const float m_new = fmaxf(m_old, mx);
            const float alpha_r = expf(m_old - m_new);
            const float p = (col < cnt) ? expf(sv - m_new) : 0.f;
            P_s[row * SP + col] = __float2half_rn(p);
            float l_add = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) l_add += __shfl_xor_sync(0xffffffffu, l_add, o);
            if (col == 0) {
                alpha_s[row] = alpha_r;
                m_s[row] = m_new;
                l_s[row] = l_s[row] * alpha_r + l_add;
            }
        }
        __syncthreads();

        uint32_t pa[4];
        tqllm_dev::ldsm_x4(pa, &P_s[(lane & 15) * SP + (lane >> 4) * 8]);
        const float ag = alpha_s[g], ag8 = alpha_s[g + 8];
#pragma unroll
        for (int ds = 0; ds < DS_STEPS; ++ds) {
            acc[ds][0] *= ag;
            acc[ds][1] *= ag;
            acc[ds][2] *= ag8;
            acc[ds][3] *= ag8;
            uint32_t pb[2];
            tqllm_dev::ldsm<2, true>(pb, &K_tile[((lane & 7) + ((lane >> 3) & 1) * 8) * SQ + k_start + ds * 8]);
            tqllm_dev::mma_f32_f16_k16r(acc[ds][0], acc[ds][1], acc[ds][2], acc[ds][3], pa[0], pa[1], pa[2], pa[3], pb[0], pb[1]);
        }
        __syncthreads();
    }

    const int d_base = int(warp) * D_PER_WARP;
    const float inv_g = ((h0 + g) < heads) ? (1.f / l_s[g]) : 0.f;
    const float inv_g8 = ((h0 + g + 8) < heads) ? (1.f / l_s[g + 8]) : 0.f;
    float * oh0 = o_out + (size_t(t) * heads + h0 + g) * KD + d_base;
    float * oh1 = o_out + (size_t(t) * heads + h0 + g + 8) * KD + d_base;
#pragma unroll
    for (int ds = 0; ds < DS_STEPS; ++ds) {
        const int c = ds * 8 + 2 * int(l);
        if (h0 + g < heads) {
            oh0[c] = acc[ds][0] * inv_g;
            oh0[c + 1] = acc[ds][1] * inv_g;
        }
        if (h0 + g + 8 < heads) {
            oh1[c] = acc[ds][2] * inv_g8;
            oh1[c + 1] = acc[ds][3] * inv_g8;
        }
    }
}
#endif

__global__ void commit_win_kv_k(const float * __restrict__ chunk_kv, float * __restrict__ win_kv, uint32_t pos0,
                                uint32_t t0, uint32_t cnt, uint32_t win_size, uint32_t kd) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cnt * kd) return;
    const uint32_t local_t = t0 + idx / kd;
    const uint32_t d = idx % kd;
    const uint32_t slot = (pos0 + local_t) % win_size;
    win_kv[size_t(slot) * kd + d] = chunk_kv[size_t(local_t) * kd + d];
}

__global__ void snapshot_win_kv_k(const float * __restrict__ win_kv, float * __restrict__ bak, uint32_t pos0,
                                  uint32_t cnt, uint32_t win_size, uint32_t kd) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cnt * kd) return;
    const uint32_t local_t = idx / kd;
    const uint32_t d = idx % kd;
    const uint32_t slot = (pos0 + local_t) % win_size;
    bak[size_t(local_t) * kd + d] = win_kv[size_t(slot) * kd + d];
}

__global__ void restore_win_kv_k(const float * __restrict__ bak, float * __restrict__ win_kv, uint32_t pos0, uint32_t k,
                                 uint32_t cnt, uint32_t win_size, uint32_t kd) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cnt * kd) return;
    const uint32_t local_t = k + idx / kd;
    const uint32_t d = idx % kd;
    const uint32_t slot = (pos0 + local_t) % win_size;
    win_kv[size_t(slot) * kd + d] = bak[size_t(local_t) * kd + d];
}

__global__ void route_sqrtsoftplus_k(const float * __restrict__ logits, const float * __restrict__ bias,
                                     uint32_t n_exp, uint32_t k, bool norm, float scale,
                                     int32_t * __restrict__ ids_out, float * __restrict__ weights_out) {
    extern __shared__ float sh[];  // [2 * n_exp]: scores then sel_scores
    const uint32_t t = blockIdx.x;
    const float * log_t = logits + size_t(t) * n_exp;
    int32_t * ids_t = ids_out + size_t(t) * k;
    float * w_t = weights_out + size_t(t) * k;
    float * scores = sh;
    float * sel = sh + n_exp;
    for (uint32_t e = threadIdx.x; e < n_exp; e += blockDim.x) {
        const float s = sqrtf(softplus_d(log_t[e]));
        scores[e] = s;
        sel[e] = s + (bias ? bias[e] : 0.f);
    }
    __syncthreads();
    if (threadIdx.x >= 32) return;

    const int lane = int(threadIdx.x);
    float wsum = 0.f;
    for (uint32_t i = 0; i < k; ++i) {
        float best_v = -FLT_MAX;
        int best_id = 0x7fffffff;
        for (int e = lane; e < int(n_exp); e += 32) {
            const float v = sel[e];
            if (v > best_v || (v == best_v && e < best_id)) {
                best_v = v;
                best_id = e;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
            if (ov > best_v || (ov == best_v && oi < best_id)) {
                best_v = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            ids_t[i] = best_id;
            const float sc = scores[best_id];
            w_t[i] = sc;
            wsum += sc;
            sel[best_id] = -FLT_MAX;
        }
        __syncwarp();
    }
    if (lane == 0) {
        for (uint32_t i = 0; i < k; ++i) {
            float w = w_t[i];
            if (norm && k > 1) w /= (wsum + 1e-20f);
            w_t[i] = w * scale;
        }
    }
}

__global__ void swiglu_clamp_f32_k(const float * __restrict__ gate, const float * __restrict__ up,
                                   __half * __restrict__ out, float * __restrict__ out_f32, uint32_t n, float limit) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i], u = up[i];
    if (limit > 0.f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
    }
    const float v = silu_d(g) * u;
    out[i] = __float2half(v);
    if (out_f32) out_f32[i] = v;
}

__global__ void swiglu_clamp_bf16_k(const __nv_bfloat16 * __restrict__ gate, const __nv_bfloat16 * __restrict__ up,
                                    __half * __restrict__ out, uint32_t n, float limit) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]), u = __bfloat162float(up[i]);
    if (limit > 0.f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
    }
    out[i] = __float2half(silu_d(g) * u);
}

__global__ void expert_mv_f32_k(const float * __restrict__ exps, const __half * __restrict__ x,
                                  __nv_bfloat16 * __restrict__ y, int rows, int cols,
                                  const int * __restrict__ ids, bool per_expert_input) {
    const int k = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int eid = ids[k];
    const float * wrow = exps + (size_t(eid) * rows + r) * cols;
    const __half * xr = per_expert_input ? (x + size_t(k) * cols) : x;
    __shared__ float red[32];
    float acc = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += wrow[c] * __half2float(xr[c]);
    acc = common::block_sum(acc, red);
    if (threadIdx.x == 0) y[size_t(k) * rows + r] = __float2bfloat16(acc);
}

}  // namespace

void ds41_hc_mixes(const float * h, const float * mixes_raw, const float * scale, const float * base, uint32_t hc,
                   uint32_t H, uint32_t iters, float hc_eps, float norm_eps, float * pre_out, float * post_out,
                   float * comb_out, cudaStream_t s, uint32_t n) {
    if (hc == 0 || hc > kMaxHc) throw std::invalid_argument("ds41_hc_mixes: unsupported hc stream count");
    if (n == 0) return;
    hc_mixes_k<<<n, 256, 0, s>>>(h, mixes_raw, scale, base, hc, H, iters, hc_eps, norm_eps, pre_out, post_out,
                                 comb_out);
    ck_launch("ds41_hc_mixes");
}

void ds41_hc_pre_rmsnorm(const float * h, const float * pre, const float * norm_w, uint32_t hc, uint32_t H,
                         float norm_eps, float * out_f32, __half * out_f16, cudaStream_t s, uint32_t n) {
    if (hc == 0 || hc > kMaxHc) throw std::invalid_argument("ds41_hc_pre_rmsnorm: unsupported hc stream count");
    if (n == 0) return;
    hc_pre_rmsnorm_k<<<n, 256, 0, s>>>(h, pre, norm_w, hc, H, norm_eps, out_f32, out_f16);
    ck_launch("ds41_hc_pre_rmsnorm");
}

void ds41_hc_post(const float * f, const float * h_in, const float * post, const float * comb, uint32_t hc, uint32_t H,
                  float * h_out, cudaStream_t s, uint32_t n) {
    if (n == 0) return;
    hc_post_k<<<dim3((H + 255) / 256, n), 256, 0, s>>>(f, h_in, post, comb, hc, H, h_out);
    ck_launch("ds41_hc_post");
}

void ds41_engram_gate_add(float * h, const float * ekv, const float * egate, uint32_t hc, uint32_t H, float norm_eps,
                          cudaStream_t s, uint32_t n) {
    if (n == 0) return;
    engram_gate_add_k<<<dim3(hc, n), 256, 0, s>>>(h, ekv, egate, hc, H, norm_eps);
    ck_launch("ds41_engram_gate_add");
}

void ds41_rope_interleaved_last(float * vec, uint32_t n_vecs, uint32_t full_dim, uint32_t rope_dim,
                                const float * cos_row, const float * sin_row, bool inverse, cudaStream_t s) {
    const uint32_t total = n_vecs * (rope_dim >> 1);
    rope_interleaved_last_k<<<(total + 255) / 256, 256, 0, s>>>(vec, n_vecs, full_dim, rope_dim, cos_row, sin_row,
                                                                inverse ? -1.f : 1.f);
    ck_launch("ds41_rope_interleaved_last");
}

void ds41_rope_interleaved_last_batch(float * vec, uint32_t n, uint32_t vecs_per_tok, uint32_t full_dim,
                                      uint32_t rope_dim, const float * cos_table, const float * sin_table,
                                      uint32_t pos0, uint32_t pos_step, bool inverse, cudaStream_t s) {
    const uint32_t total = n * vecs_per_tok * (rope_dim >> 1);
    if (total == 0) return;
    rope_interleaved_last_batch_k<<<(total + 255) / 256, 256, 0, s>>>(vec, n, vecs_per_tok, full_dim, rope_dim,
                                                                      cos_table, sin_table, pos0, pos_step,
                                                                      inverse ? -1.f : 1.f);
    ck_launch("ds41_rope_interleaved_last_batch");
}

void ds41_compress_store_and_pool(const float * ckv, const float * cgate, const float * norm_w, float * comp_kv_state,
                                  float * comp_sc_state, uint32_t pos, uint32_t ratio, uint32_t kd, float norm_eps,
                                  float * latent_out, cudaStream_t s) {
    const uint32_t slot = pos % ratio;
    const bool pool_now = ((pos + 1) % ratio == 0);
    compress_store_pool_k<<<1, 256, 0, s>>>(ckv, cgate, norm_w, comp_kv_state, comp_sc_state, slot, ratio, kd,
                                            norm_eps, pool_now, latent_out);
    ck_launch("ds41_compress_store_and_pool");
}

void ds41_compress_store_and_pool_batch(const float * ckv, const float * cgate, const float * norm_w,
                                        float * comp_kv_state, float * comp_sc_state, uint32_t pos0, uint32_t n,
                                        uint32_t ratio, uint32_t kd, float norm_eps, float * compress_kv,
                                        float * idx_latent_out, cudaStream_t s) {
    if (n == 0 || ratio == 0) return;
    if (ratio == 1) {
        compress_pool_r1_batch_k<<<n, 256, 0, s>>>(ckv, norm_w, pos0, kd, norm_eps, compress_kv, idx_latent_out);
        ck_launch("ds41_compress_store_and_pool_batch_r1");
        return;
    }
    uint32_t t = 0;
    uint32_t out_off = 0;
    while (t < n && ((pos0 + t) % ratio) != 0) {
        const uint32_t p = pos0 + t;
        const uint32_t slot = p % ratio;
        const bool pool_now = ((p + 1) % ratio == 0);
        float * out_ptr = pool_now && idx_latent_out ? (idx_latent_out + size_t(out_off) * kd) : nullptr;
        compress_store_pool_k<<<1, 256, 0, s>>>(ckv + size_t(t) * kd, cgate + size_t(t) * kd, norm_w,
                                                comp_kv_state, comp_sc_state, slot, ratio, kd, norm_eps, pool_now,
                                                out_ptr);
        if (pool_now && out_ptr) {
            cudaMemcpyAsync(compress_kv + size_t(p / ratio) * kd, out_ptr, size_t(kd) * sizeof(float),
                            cudaMemcpyDeviceToDevice, s);
            ++out_off;
        } else if (pool_now) {
            // idx_latent_out may be null if caller only updates compress_kv (shouldn't happen in ds41)
            float * ck = compress_kv + size_t(p / ratio) * kd;
            compress_store_pool_k<<<1, 256, 0, s>>>(ckv + size_t(t) * kd, cgate + size_t(t) * kd, norm_w,
                                                    comp_kv_state, comp_sc_state, slot, ratio, kd, norm_eps, true, ck);
        }
        ++t;
    }
    const uint32_t rem = n - t;
    const uint32_t full_groups = rem / ratio;
    if (full_groups > 0) {
        const uint32_t g0 = (pos0 + t) / ratio;
        compress_pool_aligned_batch_k<<<full_groups, 256, 0, s>>>(ckv, cgate, norm_w, g0, t, out_off, ratio, kd,
                                                                  norm_eps, compress_kv, idx_latent_out);
        t += full_groups * ratio;
        out_off += full_groups;
    }
    while (t < n) {
        const uint32_t p = pos0 + t;
        const uint32_t slot = p % ratio;
        compress_store_pool_k<<<1, 256, 0, s>>>(ckv + size_t(t) * kd, cgate + size_t(t) * kd, norm_w,
                                                comp_kv_state, comp_sc_state, slot, ratio, kd, norm_eps, false,
                                                nullptr);
        ++t;
    }
    ck_launch("ds41_compress_store_and_pool_batch");
}

void ds41_indexer_score(const float * iq, const float * iw, const float * idx_k_cache, uint32_t compress_len,
                        uint32_t ih, uint32_t ikd, float iw_scale, float * scores_out, cudaStream_t s) {
    if (compress_len == 0) return;
    indexer_score_k<<<compress_len, 256, 0, s>>>(iq, iw, idx_k_cache, compress_len, ih, ikd, iw_scale, scores_out);
    ck_launch("ds41_indexer_score");
}

size_t ds41_select_scratch_bytes(uint32_t max_compress_len) {
    const uint32_t n = std::max<uint32_t>(1, max_compress_len);
    size_t temp_pairs = 0, temp_keys = 0;
    cub::DeviceRadixSort::SortPairsDescending(nullptr, temp_pairs, static_cast<const float *>(nullptr),
                                              static_cast<float *>(nullptr), static_cast<const int32_t *>(nullptr),
                                              static_cast<int32_t *>(nullptr), static_cast<int>(n));
    cub::DeviceRadixSort::SortKeys(nullptr, temp_keys, static_cast<const int32_t *>(nullptr),
                                   static_cast<int32_t *>(nullptr), static_cast<int>(n));
    const size_t cub_temp = std::max(temp_pairs, temp_keys);
    // sorted_f[n] + blk_sc[n] + blk_sorted[n] + ids_in[n] + ids_out[n] + blk_ids_in[n] + blk_ids_out[n] + cub
    return size_t(n) * (3 * sizeof(float) + 4 * sizeof(int32_t)) + cub_temp + 4096;
}

void ds41_select_topk(float * scores, uint32_t compress_len, uint32_t topk, bool is_cand_src, bool use_cand,
                      uint32_t cand_bs, uint32_t cand_topk_blks, uint8_t * cand_mask, void * scratch,
                      size_t scratch_bytes, int32_t * out_idxs, cudaStream_t s) {
    if (compress_len == 0) return;
    const uint32_t k = std::min(topk, compress_len);
    char * base = static_cast<char *>(scratch);
    auto align16 = [](char * p) {
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        return reinterpret_cast<char *>((u + 15) & ~uintptr_t(15));
    };
    float * sorted_f = reinterpret_cast<float *>(base);
    float * blk_sc = sorted_f + compress_len;
    float * blk_sorted = blk_sc + compress_len;
    int32_t * ids_in = reinterpret_cast<int32_t *>(blk_sorted + compress_len);
    int32_t * ids_out = ids_in + compress_len;
    int32_t * blk_ids_in = ids_out + compress_len;
    int32_t * blk_ids_out = blk_ids_in + compress_len;
    char * temp_ptr = align16(reinterpret_cast<char *>(blk_ids_out + compress_len));
    if (static_cast<size_t>(temp_ptr - base) >= scratch_bytes) {
        throw std::invalid_argument("ds41_select_topk: scratch buffer too small");
    }
    size_t temp_bytes = scratch_bytes - static_cast<size_t>(temp_ptr - base);

    if (is_cand_src) {
        const uint32_t nblk = (compress_len + cand_bs - 1) / cand_bs;
        if (nblk <= cand_topk_blks) {
            clear_u8_k<<<(compress_len + 255) / 256, 256, 0, s>>>(cand_mask, compress_len, 1);
        } else {
            const uint32_t last_blk = (compress_len - 1) / cand_bs;
            block_max_k<<<(nblk + 255) / 256, 256, 0, s>>>(scores, compress_len, cand_bs, last_blk, blk_sc);
            iota_i32_k<<<(nblk + 255) / 256, 256, 0, s>>>(blk_ids_in, nblk);
            size_t t = temp_bytes;
            if (cub::DeviceRadixSort::SortPairsDescending(temp_ptr, t, blk_sc, blk_sorted, blk_ids_in, blk_ids_out,
                                                          static_cast<int>(nblk), 0, 32, s) != cudaSuccess) {
                throw std::runtime_error("ds41_select_topk: candidate block sort failed");
            }
            clear_u8_k<<<(compress_len + 255) / 256, 256, 0, s>>>(cand_mask, compress_len, 0);
            mark_blocks_k<<<(cand_topk_blks + 255) / 256, 256, 0, s>>>(cand_mask, compress_len, cand_bs, blk_sorted,
                                                                       blk_ids_out, cand_topk_blks);
        }
        ck_launch("ds41_select_cand");
    } else if (use_cand) {
        apply_cand_mask_k<<<(compress_len + 255) / 256, 256, 0, s>>>(scores, cand_mask, compress_len);
        ck_launch("ds41_apply_cand");
    }

    if (compress_len <= topk) {
        iota_i32_k<<<(k + 255) / 256, 256, 0, s>>>(out_idxs, k);
        ck_launch("ds41_iota_topk");
        return;
    }

    iota_i32_k<<<(compress_len + 255) / 256, 256, 0, s>>>(ids_in, compress_len);
    size_t t1 = temp_bytes;
    if (cub::DeviceRadixSort::SortPairsDescending(temp_ptr, t1, scores, sorted_f, ids_in, ids_out,
                                                  static_cast<int>(compress_len), 0, 32, s) != cudaSuccess) {
        throw std::runtime_error("ds41_select_topk: score sort failed");
    }
    size_t t2 = temp_bytes;
    if (cub::DeviceRadixSort::SortKeys(temp_ptr, t2, ids_out, out_idxs, static_cast<int>(k), 0, 32, s) != cudaSuccess) {
        throw std::runtime_error("ds41_select_topk: index sort failed");
    }
    ck_launch("ds41_select_topk");
}

void ds41_sparse_attn_sink(const float * q, const float * win_kv, const float * compress_kv, const int32_t * topk_idxs,
                           const float * attn_sinks, uint32_t pos, uint32_t win_size, uint32_t kd, uint32_t heads,
                           uint32_t n_comp, float * o_out, cudaStream_t s) {
    const uint32_t n_win = std::min(pos + 1, win_size);
    const uint32_t win_start = pos + 1 - n_win;
    const uint32_t M = n_win + n_comp;
    const size_t smem = size_t(((M + 3) / 4) * 4 + 4) * sizeof(float);
    sparse_attn_sink_k<<<heads, 256, smem, s>>>(q, win_kv, compress_kv, topk_idxs, attn_sinks, win_start, n_win,
                                                win_size, kd, n_comp, o_out);
    ck_launch("ds41_sparse_attn_sink");
}

void ds41_sparse_attn_sink_batch(const float * q, const float * win_kv, const float * chunk_kv,
                                 const float * compress_kv, const int32_t * topk_idxs, uint32_t topk_cap,
                                 const float * attn_sinks, uint32_t pos0, uint32_t n, uint32_t win_size, uint32_t kd,
                                 uint32_t heads, uint32_t ratio, float * o_out, cudaStream_t s) {
    if (n == 0) return;
#if !TQLLM_SM70_PATH
    if ((kd == 256 || kd == 512) && (heads % 16) == 0 && n >= 2 && tqllm::has_mma_m16n8()) {
        if (kd == 512) {
            sparse_attn_tc_k<512><<<dim3(heads / 16, n), 256, 0, s>>>(
                q, win_kv, chunk_kv, compress_kv, topk_idxs, topk_cap, attn_sinks, pos0, win_size, heads, ratio, o_out);
        } else {
            sparse_attn_tc_k<256><<<dim3(heads / 16, n), 256, 0, s>>>(
                q, win_kv, chunk_kv, compress_kv, topk_idxs, topk_cap, attn_sinks, pos0, win_size, heads, ratio, o_out);
        }
        ck_launch("ds41_sparse_attn_sink_batch");
        return;
    }
#endif
    if (kd <= 512 && (kd % 32) == 0 && (heads % 8) == 0 && n >= 2) {
        const size_t smem = (size_t(8 + 8) * kd + 8 * 8 * 2 + 24) * sizeof(float);
        if (smem > 48u * 1024u)
            cudaFuncSetAttribute(sparse_attn_gqa_k<8, 8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
        sparse_attn_gqa_k<8, 8, true><<<dim3(heads / 8, n), 256, smem, s>>>(
            q, win_kv, chunk_kv, compress_kv, topk_idxs, topk_cap, attn_sinks, pos0, win_size, kd, heads, ratio, o_out);
        ck_launch("ds41_sparse_attn_sink_batch");
        return;
    }
    const uint32_t max_win = std::min(pos0 + n, win_size);
    const uint32_t max_comp = ratio ? std::min(topk_cap, (pos0 + n) / ratio) : 0;
    const uint32_t M = max_win + max_comp;
    const size_t smem = size_t(((M + 3) / 4) * 4 + 4) * sizeof(float);
    sparse_attn_sink_batch_k<<<dim3(heads, n), 256, smem, s>>>(q, win_kv, chunk_kv, compress_kv, topk_idxs, topk_cap,
                                                               attn_sinks, pos0, win_size, kd, heads, ratio, o_out);
    ck_launch("ds41_sparse_attn_sink_batch");
}

void ds41_commit_win_kv(const float * chunk_kv, float * win_kv, uint32_t pos0, uint32_t n, uint32_t win_size,
                        uint32_t kd, cudaStream_t s) {
    if (n == 0 || win_size == 0) return;
    const uint32_t t0 = n > win_size ? (n - win_size) : 0;
    const uint32_t cnt = n - t0;
    const uint32_t total = cnt * kd;
    commit_win_kv_k<<<(total + 255) / 256, 256, 0, s>>>(chunk_kv, win_kv, pos0, t0, cnt, win_size, kd);
    ck_launch("ds41_commit_win_kv");
}

void ds41_snapshot_win_kv(const float * win_kv, float * bak, uint32_t pos0, uint32_t n, uint32_t win_size, uint32_t kd,
                          cudaStream_t s) {
    if (n == 0 || win_size == 0) return;
    const uint32_t total = n * kd;
    snapshot_win_kv_k<<<(total + 255) / 256, 256, 0, s>>>(win_kv, bak, pos0, n, win_size, kd);
    ck_launch("ds41_snapshot_win_kv");
}

void ds41_restore_win_kv(const float * bak, float * win_kv, uint32_t pos0, uint32_t k, uint32_t n, uint32_t win_size,
                         uint32_t kd, cudaStream_t s) {
    if (k >= n || win_size == 0) return;
    const uint32_t total = (n - k) * kd;
    restore_win_kv_k<<<(total + 255) / 256, 256, 0, s>>>(bak, win_kv, pos0, k, n - k, win_size, kd);
    ck_launch("ds41_restore_win_kv");
}

void ds41_route_sqrtsoftplus(const float * logits, const float * bias, uint32_t n_exp, uint32_t k, bool norm,
                             float scale, int32_t * ids_out, float * weights_out, cudaStream_t s, uint32_t n) {
    if (n == 0) return;
    const size_t smem = size_t(n_exp) * 2 * sizeof(float);
    route_sqrtsoftplus_k<<<n, 256, smem, s>>>(logits, bias, n_exp, k, norm, scale, ids_out, weights_out);
    ck_launch("ds41_route_sqrtsoftplus");
}

void ds41_swiglu_clamp_f32(const float * gate, const float * up, __half * out, float * out_f32, uint32_t n, float limit,
                           cudaStream_t s) {
    swiglu_clamp_f32_k<<<(n + 255) / 256, 256, 0, s>>>(gate, up, out, out_f32, n, limit);
    ck_launch("ds41_swiglu_clamp_f32");
}

void ds41_swiglu_clamp_bf16(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * out, uint32_t n,
                            float limit, cudaStream_t s) {
    swiglu_clamp_bf16_k<<<(n + 255) / 256, 256, 0, s>>>(gate, up, out, n, limit);
    ck_launch("ds41_swiglu_clamp_bf16");
}

void ds41_expert_mv_f32(const float * exps, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                        const int * ids, int topk, bool per_expert_input, cudaStream_t s) {
    expert_mv_f32_k<<<dim3(unsigned(rows), unsigned(topk)), 256, 0, s>>>(exps, x, y, rows, cols, ids, per_expert_input);
    ck_launch("ds41_expert_mv_f32");
}

__global__ void pack_strided_h_k(const __half * src, __half * dst, uint32_t n, uint32_t cols, uint32_t lds) {
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = uint64_t(n) * cols;
    if (idx >= total) return;
    const uint32_t t = uint32_t(idx / cols), c = uint32_t(idx % cols);
    dst[idx] = src[uint64_t(t) * lds + c];
}

__global__ void unpack_strided_f32_k(const float * src, float * dst, uint32_t n, uint32_t cols, uint32_t ldd) {
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = uint64_t(n) * cols;
    if (idx >= total) return;
    const uint32_t t = uint32_t(idx / cols), c = uint32_t(idx % cols);
    dst[uint64_t(t) * ldd + c] = src[idx];
}

void ds41_pack_strided_h(const __half * src, __half * dst, uint32_t n, uint32_t cols, uint32_t lds, cudaStream_t s) {
    const uint64_t total = uint64_t(n) * cols;
    pack_strided_h_k<<<unsigned((total + 255) / 256), 256, 0, s>>>(src, dst, n, cols, lds);
    ck_launch("ds41_pack_strided_h");
}

void ds41_unpack_strided_f32(const float * src, float * dst, uint32_t n, uint32_t cols, uint32_t ldd, cudaStream_t s) {
    const uint64_t total = uint64_t(n) * cols;
    unpack_strided_f32_k<<<unsigned((total + 255) / 256), 256, 0, s>>>(src, dst, n, cols, ldd);
    ck_launch("ds41_unpack_strided_f32");
}

}  // namespace tqllm_cuda
