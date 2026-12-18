#include "nemochonk_kernels.cuh"
#include "common_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tqllm::nemochonk_cuda {
namespace {

using tqllm_cuda::common::warp_sum;

void check_attn_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
}

constexpr float kNegInf = -3.402823466e+38f;

__device__ __forceinline__ uint32_t float_to_order_key(float f) {
    if (isnan(f)) return 0u;  // sort NaN lowest so it never displaces finite scores
    if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f -> +0.0f
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void dsa_kv_write_k(const float * __restrict__ k_in, const float * __restrict__ v_in,
                               const float * __restrict__ ik_in,
                               __nv_bfloat16 * __restrict__ k_cache, __nv_bfloat16 * __restrict__ v_cache,
                               float * __restrict__ ik_cache, int head_dim, int idx_dim, int pos, int n) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const size_t dst_pos = size_t(pos + t);
    if (d < head_dim) {
        k_cache[dst_pos * size_t(head_dim) + d] = __float2bfloat16_rn(k_in[size_t(t) * size_t(head_dim) + d]);
        v_cache[dst_pos * size_t(head_dim) + d] = __float2bfloat16_rn(v_in[size_t(t) * size_t(head_dim) + d]);
    }
    if (d < idx_dim) {
        ik_cache[dst_pos * size_t(idx_dim) + d] = ik_in[size_t(t) * size_t(idx_dim) + d];
    }
}

// 4-warp online softmax NoPE MQA kernel (supports head_dim <= 512, both dense and sparse modes).
template <bool kSparse>
__global__ void dsa_mqa_k(const float * __restrict__ q, const __nv_bfloat16 * __restrict__ k_cache,
                          const __nv_bfloat16 * __restrict__ v_cache, const int * __restrict__ topk_ids,
                          float * __restrict__ out, int n_head, int head_dim, int pos, int top_k, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31

    const int valid_len = pos + t + 1;
    const bool use_sparse = kSparse && (valid_len > top_k);
    const int n_sel = use_sparse ? top_k : valid_len;
    const int * sel_row = use_sparse ? (topk_ids + size_t(t) * size_t(top_k)) : nullptr;

    const float * qh = q + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(head_dim);
    constexpr int kMaxRegs = 16;  // up to head_dim = 512
    const int n_iters = (head_dim + 31) >> 5;

    float q_reg[kMaxRegs];
    float o_reg[kMaxRegs];
    for (int i = 0; i < n_iters; ++i) {
        const int d = i * 32 + lane;
        q_reg[i] = (d < head_dim) ? (qh[d] * scale) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int si = warp; si < n_sel; si += 4) {
        const int j = use_sparse ? sel_row[si] : si;
        if (j < 0) continue;
        const __nv_bfloat16 * kj = k_cache + size_t(j) * size_t(head_dim);
        const __nv_bfloat16 * vj = v_cache + size_t(j) * size_t(head_dim);

        float dot = 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dot += q_reg[i] * __bfloat162float(kj[d]);
        }
        const float sc = warp_sum(dot);

        const float m_new = (isnan(m_w) || isnan(sc)) ? NAN : fmaxf(m_w, sc);
        const float alpha = (l_w > 0.0f || isnan(l_w) || isnan(m_new)) ? expf(m_w - m_new) : 0.0f;
        const float p = (m_new == -INFINITY) ? 0.0f : expf(sc - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        for (int i = 0; i < n_iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) o_reg[i] = o_reg[i] * alpha + p * __bfloat162float(vj[d]);
        }
    }

    // Merge the 4 warps in shared memory
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    extern __shared__ float s_o[];  // [4 * head_dim]

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    for (int i = 0; i < n_iters; ++i) {
        const int d = i * 32 + lane;
        if (d < head_dim) s_o[warp * head_dim + d] = o_reg[i];
    }
    __syncthreads();

    const bool any_nan = isnan(s_m[0]) || isnan(s_m[1]) || isnan(s_m[2]) || isnan(s_m[3]) ||
                         isnan(s_l[0]) || isnan(s_l[1]) || isnan(s_l[2]) || isnan(s_l[3]);
    float m_all = any_nan ? NAN : fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    auto warp_w = [m_all](float l, float m) -> float {
        return (l > 0.0f && m_all > -INFINITY) ? expf(m - m_all) : 0.0f;
    };
    const float w0 = warp_w(s_l[0], s_m[0]);
    const float w1 = warp_w(s_l[1], s_m[1]);
    const float w2 = warp_w(s_l[2], s_m[2]);
    const float w3 = warp_w(s_l[3], s_m[3]);
    const float denom = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    const float inv_l = any_nan ? NAN : ((denom > 0.0f) ? (1.0f / denom) : 0.0f);

    float * oh = out + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(head_dim);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = w0 * s_o[0 * head_dim + d] + w1 * s_o[1 * head_dim + d] +
                        w2 * s_o[2 * head_dim + d] + w3 * s_o[3 * head_dim + d];
        oh[d] = any_nan ? NAN : (v * inv_l);
    }
}

__global__ void dsa_indexer_scores_k(const float * __restrict__ iq, const float * __restrict__ iw,
                                     const float * __restrict__ ik_cache, float * __restrict__ scores_buf,
                                     int idx_n_head, int idx_dim, int pos, int seq_len) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ float sh[];
    float * s_iq = sh;                                // [idx_n_head * idx_dim]
    float * s_iw = s_iq + idx_n_head * idx_dim;       // [idx_n_head]

    const float * iq_t = iq + size_t(t) * size_t(idx_n_head) * size_t(idx_dim);
    const float * iw_t = iw + size_t(t) * size_t(idx_n_head);
    const float w_scale = rsqrtf(float(idx_n_head * idx_dim));
    const int q_elems = idx_n_head * idx_dim;
    for (int i = threadIdx.x; i < q_elems; i += blockDim.x) s_iq[i] = iq_t[i];
    for (int h = threadIdx.x; h < idx_n_head; h += blockDim.x) s_iw[h] = iw_t[h] * w_scale;
    __syncthreads();

    if (j >= seq_len) return;
    if (j > pos + t) {
        scores_buf[size_t(t) * size_t(seq_len) + size_t(j)] = kNegInf;
        return;
    }

    const float * ik_j = ik_cache + size_t(j) * size_t(idx_dim);
    float total = 0.0f;
    for (int h = 0; h < idx_n_head; ++h) {
        const float * qh = s_iq + h * idx_dim;
        float dot = 0.0f;
        for (int d = 0; d < idx_dim; ++d) dot += qh[d] * ik_j[d];
        if (dot > 0.0f) total += dot * s_iw[h];
    }
    scores_buf[size_t(t) * size_t(seq_len) + size_t(j)] = total;
}

// Exact 4-pass 8-bit MSB radix threshold + deterministic ascending tie compaction per token t.
__global__ void dsa_select_topk_k(const float * __restrict__ scores_buf, int * __restrict__ topk_ids,
                                  int pos, int seq_len, int top_k) {
    const int t = blockIdx.x;
    const int tx = threadIdx.x;  // 0..255
    const int valid = pos + t + 1;
    int * out_row = topk_ids + size_t(t) * size_t(top_k);

    if (valid <= top_k) {
        for (int i = tx; i < top_k; i += blockDim.x) out_row[i] = (i < valid) ? i : -1;
        return;
    }

    const float * sc = scores_buf + size_t(t) * size_t(seq_len);
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t rem_k;
    __shared__ uint32_t write_pos;
    __shared__ uint32_t block_flags[256];

    if (tx == 0) {
        prefix_val = 0u;
        rem_k = uint32_t(top_k);
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tx] = 0u;
        __syncthreads();

        const uint32_t cur_pref = prefix_val;
        for (int j = tx; j < valid; j += blockDim.x) {
            const uint32_t key = float_to_order_key(sc[j]);
            if ((key & mask) == cur_pref) {
                const uint32_t bucket = (key >> shift) & 0xffu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tx == 0) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (acc + c >= rem_k) {
                    chosen = uint32_t(b);
                    rem_k -= acc;
                    break;
                }
                acc += c;
            }
            prefix_val = cur_pref | (chosen << shift);
        }
        mask |= (0xffu << shift);
        __syncthreads();
    }

    const uint32_t thresh = prefix_val;
    if (tx == 0) write_pos = 0u;
    __syncthreads();

    // Pass 0: strictly greater (> thresh); Pass 1: ties (== thresh) in ascending j order until top_k filled.
    for (int eq_pass = 0; eq_pass < 2; ++eq_pass) {
        for (int base = 0; base < valid && (!eq_pass || int(write_pos) < top_k); base += 256) {
            const int j = base + tx;
            uint32_t flag = 0u;
            if (j < valid) {
                const uint32_t key = float_to_order_key(sc[j]);
                flag = (eq_pass ? (key == thresh) : (key > thresh)) ? 1u : 0u;
            }
            block_flags[tx] = flag;
            __syncthreads();
            for (int off = 1; off < 256; off <<= 1) {
                const uint32_t v = (tx >= off) ? block_flags[tx - off] : 0u;
                __syncthreads();
                block_flags[tx] += v;
                __syncthreads();
            }
            const uint32_t base_out = write_pos;
            if (flag) {
                const uint32_t dst = base_out + block_flags[tx] - 1u;
                if (int(dst) < top_k) out_row[dst] = j;
            }
            __syncthreads();
            if (tx == 0) write_pos = min(uint32_t(top_k), base_out + block_flags[255]);
            __syncthreads();
        }
    }
}

}  // namespace

void dsa_kv_write(const float * k_in, const float * v_in, const float * ik_in,
                  __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, float * ik_cache,
                  int head_dim, int idx_dim, int pos, int n, cudaStream_t s) {
    if (n <= 0) return;
    const int width = (head_dim > idx_dim) ? head_dim : idx_dim;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, n);
    dsa_kv_write_k<<<grid, threads, 0, s>>>(k_in, v_in, ik_in, k_cache, v_cache, ik_cache, head_dim, idx_dim, pos, n);
    check_attn_launch("dsa_kv_write");
}

void dsa_dense_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                   float * out, int n_head, int head_dim, int pos, int n, float scale, cudaStream_t s) {
    if (n <= 0 || n_head <= 0) return;
    if (head_dim < 1 || head_dim > 512)
        throw std::invalid_argument("nemochonk: dsa_dense_mqa head_dim out of range [1, 512]");
    const dim3 grid(n_head, n);
    const size_t smem = size_t(4 * head_dim) * sizeof(float);
    dsa_mqa_k<false><<<grid, 128, smem, s>>>(q, k_cache, v_cache, nullptr, out, n_head, head_dim, pos, 0, scale);
    check_attn_launch("dsa_dense_mqa");
}

void dsa_indexer_topk(const float * iq, const float * iw, const float * ik_cache,
                      float * scores_buf, int * topk_ids,
                      int idx_n_head, int idx_dim, int pos, int n, int top_k, cudaStream_t s) {
    if (n <= 0) return;
    const int seq_len = pos + n;
    const int threads = 128;
    const dim3 grid((seq_len + threads - 1) / threads, n);
    const size_t smem = size_t(idx_n_head * idx_dim + idx_n_head) * sizeof(float);
    if (smem > 48u * 1024u)
        throw std::invalid_argument("nemochonk: dsa_indexer_topk shared memory exceeds 48 KiB");
    dsa_indexer_scores_k<<<grid, threads, smem, s>>>(iq, iw, ik_cache, scores_buf, idx_n_head, idx_dim, pos, seq_len);
    check_attn_launch("dsa_indexer_scores");
    dsa_select_topk_k<<<n, 256, 0, s>>>(scores_buf, topk_ids, pos, seq_len, top_k);
    check_attn_launch("dsa_select_topk");
}

void dsa_sparse_mqa(const float * q, const __nv_bfloat16 * k_cache, const __nv_bfloat16 * v_cache,
                    const int * topk_ids, float * out,
                    int n_head, int head_dim, int pos, int n, int top_k, float scale, cudaStream_t s) {
    if (n <= 0 || n_head <= 0) return;
    if (head_dim < 1 || head_dim > 512)
        throw std::invalid_argument("nemochonk: dsa_sparse_mqa head_dim out of range [1, 512]");
    const dim3 grid(n_head, n);
    const size_t smem = size_t(4 * head_dim) * sizeof(float);
    dsa_mqa_k<true><<<grid, 128, smem, s>>>(q, k_cache, v_cache, topk_ids, out, n_head, head_dim, pos, top_k, scale);
    check_attn_launch("dsa_sparse_mqa");
}

}  // namespace tqllm::nemochonk_cuda
