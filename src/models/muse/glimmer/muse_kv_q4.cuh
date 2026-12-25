#pragma once
// Symmetric Q8-g32 and Q4-g32 KV cache helpers and kernels for Muse Glimmer HD = 128 global NoPE layers
// (with independent K_BITS and V_BITS in {16, 8, 4}).
// Included from muse_kv_quant.cu inside its anonymous namespace.

__device__ __forceinline__ float muse_warp_max(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, s));
    }
    return v;
}

// Writes one 32-element block (owned by one warp, lane = 0..31) as 16 packed Q4 bytes + 1 FP16 scale.
// Format: biased signed 4-bit q in [-8..7] stored as (q + 8) in [0..15]; low nibble = even lane, high = odd lane.
__device__ __forceinline__ void muse_q4_write_blk32(float val, uint8_t * dst_q16, __half * dst_s, int lane) {
    const float amax = muse_warp_max(fabsf(val));
    const float sc = amax * (1.0f / 7.0f);
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    q = max(-8, min(7, q));
    const uint32_t qb = uint32_t(q + 8);
    const uint32_t q_odd = __shfl_down_sync(0xffffffffu, qb, 1);
    if ((lane & 1) == 0) {
        dst_q16[lane >> 1] = uint8_t((qb & 0xFu) | ((q_odd & 0xFu) << 4));
    }
    if (lane == 0) {
        *dst_s = __float2half_rn(sc);
    }
}

// Writes one 32-element block (owned by one warp, lane = 0..31) as 32 signed Q8 int8 bytes + 1 FP16 scale.
__device__ __forceinline__ void muse_q8_write_blk32(float val, int8_t * dst_q32, __half * dst_s, int lane) {
    const float amax = muse_warp_max(fabsf(val));
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    q = max(-127, min(127, q));
    dst_q32[lane] = int8_t(q);
    if (lane == 0) {
        *dst_s = __float2half_rn(sc);
    }
}

template <int BITS>
__device__ __forceinline__ void muse_kv_write_blk32(
    float val, void * plane, __half * scales, size_t h_off, int warp, int lane
) {
    static_assert(BITS == 16 || BITS == 8 || BITS == 4, "BITS must be 16, 8, or 4");
    if constexpr (BITS == 16) {
        (static_cast<bf16 *>(plane) + h_off * 128u + size_t(warp) * 32u)[lane] = __float2bfloat16_rn(val);
    } else if constexpr (BITS == 8) {
        muse_q8_write_blk32(val, static_cast<int8_t *>(plane) + h_off * 128u + size_t(warp) * 32u,
                            scales + h_off * 4u + size_t(warp), lane);
    } else {
        muse_q4_write_blk32(val, static_cast<uint8_t *>(plane) + h_off * 64u + size_t(warp) * 16u,
                            scales + h_off * 4u + size_t(warp), lane);
    }
}

template <int BITS>
__device__ __forceinline__ void muse_kv_load4(
    const void * __restrict__ plane,
    const __half * __restrict__ scales,
    size_t h_idx,
    int lane,
    float & v0,
    float & v1,
    float & v2,
    float & v3
) {
    static_assert(BITS == 16 || BITS == 8 || BITS == 4, "BITS must be 16, 8, or 4");
    if constexpr (BITS == 16) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(plane) + h_idx * 32u + size_t(lane));
        const __nv_bfloat162 * b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        v0 = f0.x;
        v1 = f0.y;
        v2 = f1.x;
        v3 = f1.y;
    } else if constexpr (BITS == 8) {
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t *>(plane) + h_idx * 32u + size_t(lane));
        const float sc = __half2float(__ldg(scales + h_idx * 4u + size_t(lane >> 3)));
        v0 = float(int8_t(pk & 0xFFu)) * sc;
        v1 = float(int8_t((pk >> 8) & 0xFFu)) * sc;
        v2 = float(int8_t((pk >> 16) & 0xFFu)) * sc;
        v3 = float(int8_t((pk >> 24) & 0xFFu)) * sc;
    } else {
        const uint16_t pk = __ldg(reinterpret_cast<const uint16_t *>(plane) + h_idx * 32u + size_t(lane));
        const float sc = __half2float(__ldg(scales + h_idx * 4u + size_t(lane >> 3)));
        v0 = float(int(pk & 0xFu) - 8) * sc;
        v1 = float(int((pk >> 4) & 0xFu) - 8) * sc;
        v2 = float(int((pk >> 8) & 0xFu) - 8) * sc;
        v3 = float(int((pk >> 12) & 0xFu) - 8) * sc;
    }
}

// Quantized K/V writer for HD = 128 global NoPE layers (ring == 0).
// Grid: dim3(n_head + n_head_kv, rows), blockDim.x = 128 (4 warps = 4 x 32-elem blocks).
template <int K_BITS, int V_BITS>
__global__ void __launch_bounds__(128) muse_prep_qkv_quant_k(
    const bf16 * __restrict__ q_in, size_t q_in_stride,
    const bf16 * __restrict__ k_in, size_t k_in_stride,
    const bf16 * __restrict__ v_in, size_t v_in_stride,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    bf16 * __restrict__ q_out,
    void * __restrict__ kc,
    void * __restrict__ vc,
    __half * __restrict__ kc_s,
    __half * __restrict__ vc_s,
    int n_head,
    int n_head_kv,
    int head_dim,
    float eps,
    const int * __restrict__ dpos
) {
    __shared__ float s_red[4];

    const int h_idx = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = *dpos + row;
    const bool is_k = (h_idx >= n_head);
    const int kh = h_idx - n_head;

    const bf16 * src = is_k
        ? (k_in + size_t(row) * k_in_stride + size_t(kh) * size_t(head_dim))
        : (q_in + size_t(row) * q_in_stride + size_t(h_idx) * size_t(head_dim));
    const float * nw = is_k ? k_norm_w : q_norm_w;

    const float val = __bfloat162float(src[tid]);
    const float sum = warp_sum(val * val);
    if (lane == 0) {
        s_red[warp] = sum;
    }
    __syncthreads();
    const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv = rsqrtf(total / float(head_dim) + eps);
    const float normed = nw[tid] * (val * inv);

    if (!is_k) {
        bf16 * q_dst = q_out + (size_t(row) * size_t(n_head) + size_t(h_idx)) * size_t(head_dim);
        q_dst[tid] = __float2bfloat16_rn(normed);
        return;
    }

    const size_t h_off = size_t(pos) * size_t(n_head_kv) + size_t(kh);
    muse_kv_write_blk32<K_BITS>(normed, kc, kc_s, h_off, warp, lane);

    const bf16 * v_src = v_in + size_t(row) * v_in_stride + size_t(kh) * size_t(head_dim);
    const float v_val = __bfloat162float(v_src[tid]);
    muse_kv_write_blk32<V_BITS>(v_val, vc, vc_s, h_off, warp, lane);
}

// Quantized split-K decode attention kernel for HD = 128 global NoPE layers (ring == 0).
template <int K_BITS, int V_BITS>
__global__ void __launch_bounds__(512) muse_attn_decode_split_hd128_quant_k(
    const bf16 * __restrict__ q,
    const void * __restrict__ kc,
    const void * __restrict__ vc,
    const __half * __restrict__ kc_s,
    const __half * __restrict__ vc_s,
    float * __restrict__ part,
    const int * __restrict__ dpos,
    int n_head,
    int n_head_kv,
    int gqa_chunks,
    int n_splits,
    int row_offset,
    float scale,
    const int * __restrict__ tree_dep = nullptr,
    const uint16_t * __restrict__ tree_anc = nullptr,
    const int32_t * __restrict__ picks = nullptr,
    int pick_width = 0,
    uint32_t row_mask = 0xffffffffu
) {
    (void)tree_dep;
    const int split_id = int(blockIdx.x);
    const int kv_chunk = int(blockIdx.y);
    const int kv_h = kv_chunk / gqa_chunks;
    const int gqa = n_head / n_head_kv;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int h_local = (kv_chunk % gqa_chunks) * 16 + warp;
    if (h_local >= gqa) {
        return;
    }
    const int h = kv_h * gqa + h_local;
    const int row = int(blockIdx.z);
    if (picks && row_mask != 0xffffffffu && (row >= 32 || !((row_mask >> row) & 1u))) {
        return;
    }

    const int base_pos = picks ? (pick_width - 1) : *dpos;
    const int qr = row_offset + row;
    const int q_pos = picks ? (pick_width - 1) : (base_pos + qr);
    const uint16_t * eff_tanc = picks ? nullptr : tree_anc;
    const uint16_t tree_mask = eff_tanc ? eff_tanc[qr] : 0xffffu;
    const int32_t * row_picks = picks ? (picks + size_t(row) * size_t(pick_width)) : nullptr;
    const int k_end = picks ? pick_width : (q_pos + 1);
    const int chunk = (k_end + n_splits - 1) / n_splits;
    const int s_beg = split_id * chunk;
    const int s_end = min(k_end, s_beg + chunk);

    float * rec = part + ((size_t(row) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(split_id)) * size_t(kAttnDecodeSplitStride);
    if (s_beg >= s_end) {
        if (lane == 0) {
            rec[0] = -FLT_MAX;
            rec[1] = 0.0f;
        }
        return;
    }

    const uint2 qraw = reinterpret_cast<const uint2 *>(q + (size_t(row) * size_t(n_head) + size_t(h)) * 128u)[lane];
    const __nv_bfloat162 * q2 = reinterpret_cast<const __nv_bfloat162 *>(&qraw);
    const float2 qf0 = __bfloat1622float2(q2[0]);
    const float2 qf1 = __bfloat1622float2(q2[1]);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float m = -FLT_MAX;
    float l = 0.0f;

    int kpos = s_beg;
    for (; kpos + 3 < s_end && (!eff_tanc || kpos + 3 < base_pos); kpos += 4) {
        int slots[4];
        float sc[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            slots[u] = row_picks ? __ldg(row_picks + kpos + u) : (kpos + u);
            const size_t hu = size_t(slots[u]) * size_t(n_head_kv) + size_t(kv_h);
            float k0, k1, k2, k3;
            muse_kv_load4<K_BITS>(kc, kc_s, hu, lane, k0, k1, k2, k3);
            const float dot = qf0.x * k0 + qf0.y * k1 + qf1.x * k2 + qf1.y * k3;
            sc[u] = warp_sum(dot) * scale;
        }

        const float m_blk = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        const float m_new = fmaxf(m, m_blk);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float bt0 = __expf(sc[0] - m_new);
        const float bt1 = __expf(sc[1] - m_new);
        const float bt2 = __expf(sc[2] - m_new);
        const float bt3 = __expf(sc[3] - m_new);
        l = l * alpha + (bt0 + bt1 + bt2 + bt3);
        m = m_new;

        acc0 *= alpha;
        acc1 *= alpha;
        acc2 *= alpha;
        acc3 *= alpha;

        const float bts[4] = {bt0, bt1, bt2, bt3};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const size_t hu = size_t(slots[u]) * size_t(n_head_kv) + size_t(kv_h);
            float v0, v1, v2, v3;
            muse_kv_load4<V_BITS>(vc, vc_s, hu, lane, v0, v1, v2, v3);
            acc0 += bts[u] * v0;
            acc1 += bts[u] * v1;
            acc2 += bts[u] * v2;
            acc3 += bts[u] * v3;
        }
    }

    for (; kpos < s_end; ++kpos) {
        if (eff_tanc && kpos >= base_pos && !((tree_mask >> (kpos - base_pos)) & 1u)) {
            continue;
        }
        const int slot = row_picks ? __ldg(row_picks + kpos) : kpos;
        const size_t h_idx = size_t(slot) * size_t(n_head_kv) + size_t(kv_h);
        float k0, k1, k2, k3;
        muse_kv_load4<K_BITS>(kc, kc_s, h_idx, lane, k0, k1, k2, k3);
        const float dot = qf0.x * k0 + qf0.y * k1 + qf1.x * k2 + qf1.y * k3;
        const float score = warp_sum(dot) * scale;

        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float beta = __expf(score - m_new);
        l = l * alpha + beta;
        m = m_new;

        float v0, v1, v2, v3;
        muse_kv_load4<V_BITS>(vc, vc_s, h_idx, lane, v0, v1, v2, v3);
        acc0 = acc0 * alpha + beta * v0;
        acc1 = acc1 * alpha + beta * v1;
        acc2 = acc2 * alpha + beta * v2;
        acc3 = acc3 * alpha + beta * v3;
    }

    if (lane == 0) {
        rec[0] = m;
        rec[1] = l;
    }
    *reinterpret_cast<float4 *>(rec + 4 + 4 * lane) = make_float4(acc0, acc1, acc2, acc3);
}
