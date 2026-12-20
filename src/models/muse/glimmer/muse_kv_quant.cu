// Quantized global NoPE KV dispatch for Muse Glimmer (HD = 128, independent k_bits / v_bits in {16, 8, 4}).
#include "muse_kernels.cuh"
#include "common.cuh"

#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace {
using tqllm_muse::bf16;
using tqllm_muse::PrepOut;
using tqllm_muse::kAttnDecodeMaxSplits;
using tqllm_muse::kAttnDecodeSplitStride;

__device__ __constant__ float kMuseTq3Signs[32] = {
    +1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f,
    -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f,
    -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f,
    -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f,
};

__device__ __constant__ uint32_t kMuseTq4S1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

__device__ __forceinline__ float muse_tq4_sign(int d) {
    return ((kMuseTq4S1[d >> 5] >> (d & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float muse_wht32(float v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663687f;
}

#include "muse_kv_q4.cuh"
#include "muse_attn_tc.cuh"
#include "muse_attn_tc_volta.cuh"

template <int K_BITS, int V_BITS>
void launch_prep_qkv_quant(const bf16 * q_in, size_t q_in_stride,
                           const bf16 * k_in, size_t k_in_stride,
                           const bf16 * v_in, size_t v_in_stride,
                           const float * q_norm_w, const float * k_norm_w,
                           bf16 * q_out, void * kc, void * vc,
                           __half * kc_s, __half * vc_s,
                           int rows, int n_head, int n_head_kv, int head_dim,
                           float eps, const int * dpos, cudaStream_t s) {
    const dim3 grid(unsigned(n_head + n_head_kv), unsigned(rows));
    muse_prep_qkv_quant_k<K_BITS, V_BITS><<<grid, 128, 0, s>>>(
        q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride,
        q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s,
        n_head, n_head_kv, head_dim, eps, dpos);
}

template <int K_BITS, int V_BITS>
void launch_attn_hd128_quant(const bf16 * q, const void * kc, const void * vc,
                             const __half * kc_s, const __half * vc_s,
                             const bf16 * gate, size_t gate_stride,
                             void * out, float * part, const int * dpos,
                             int rows, int seq_hint, int n_head, int n_head_kv,
                             float scale, PrepOut mode, cudaStream_t s) {
    const int gqa = n_head / n_head_kv;
    if (rows > 16) {
        const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>((rows * gqa + 63) / 64), 1u);
        switch (mode) {
            case PrepOut::Bf16:
                muse_attn_prefill_tc_hd128_k<PrepOut::Bf16, 64, 32, K_BITS, V_BITS><<<grid, 128, 0, s>>>(
                    q, kc, vc, kc_s, vc_s, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, 0, 0);
                break;
            case PrepOut::F16Plain:
                muse_attn_prefill_tc_hd128_k<PrepOut::F16Plain, 64, 32, K_BITS, V_BITS><<<grid, 128, 0, s>>>(
                    q, kc, vc, kc_s, vc_s, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, 0, 0);
                break;
            case PrepOut::F16Tq3Rot32:
                muse_attn_prefill_tc_hd128_k<PrepOut::F16Tq3Rot32, 64, 32, K_BITS, V_BITS><<<grid, 128, 0, s>>>(
                    q, kc, vc, kc_s, vc_s, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, 0, 0);
                break;
            case PrepOut::F16Tq4Rot128:
                muse_attn_prefill_tc_hd128_k<PrepOut::F16Tq4Rot128, 64, 32, K_BITS, V_BITS><<<grid, 128, 0, s>>>(
                    q, kc, vc, kc_s, vc_s, gate, gate_stride, out, dpos, rows, n_head, n_head_kv, scale, 0, 0);
                break;
        }
        return;
    }

    const int eff_seq = std::max(1, seq_hint);
    if (muse_dev_is_sm70()) {
        const int n_splits = std::clamp((eff_seq + 63) / 64, 4, 24);
        constexpr int scratch_rows = tqllm_muse::kAttnSplitScratchRows;
        const size_t row_elems = size_t(n_head) * 128u;
        for (int row_offset = 0; row_offset < rows; row_offset += scratch_rows) {
            const int chunk_rows = std::min(rows - row_offset, scratch_rows);
            const size_t offset = size_t(row_offset) * row_elems;
            const int q_blocks = (chunk_rows * gqa + 31) / 32;
            const dim3 tc_grid{unsigned(n_splits), unsigned(n_head_kv), unsigned(q_blocks)};
            muse_attn_decode_tc_volta_split_hd128_k<K_BITS, V_BITS><<<tc_grid, 128, 0, s>>>(
                q + offset, kc, vc, kc_s, vc_s, part, dpos, chunk_rows, n_head, n_head_kv,
                n_splits, row_offset, scale, 0, 0);
            tqllm_muse::attention_hd128_merge_gate(part, gate + size_t(row_offset) * gate_stride, gate_stride,
                                                 static_cast<char *>(out) + offset * sizeof(bf16),
                                                 chunk_rows, n_head, n_splits, mode, s);
        }
        return;
    }
    const int n_splits = std::clamp((eff_seq + 15) / 16, 4, kAttnDecodeMaxSplits);
    const int gqa_chunks = (gqa + 15) / 16;
    const int threads = std::min(gqa, 16) * 32;
    constexpr int scratch_rows = tqllm_muse::kAttnSplitScratchRows;
    const size_t row_elems = size_t(n_head) * 128u;
    for (int row_offset = 0; row_offset < rows; row_offset += scratch_rows) {
        const int chunk_rows = std::min(rows - row_offset, scratch_rows);
        const size_t offset = size_t(row_offset) * row_elems;
        const dim3 split_grid(unsigned(n_splits), unsigned(n_head_kv * gqa_chunks), unsigned(chunk_rows));
        muse_attn_decode_split_hd128_quant_k<K_BITS, V_BITS><<<split_grid, unsigned(threads), 0, s>>>(
            q + offset, kc, vc, kc_s, vc_s, part, dpos, n_head, n_head_kv, gqa_chunks,
            n_splits, row_offset, scale);
        tqllm_muse::attention_hd128_merge_gate(part, gate + size_t(row_offset) * gate_stride, gate_stride,
                                             static_cast<char *>(out) + offset * sizeof(bf16),
                                             chunk_rows, n_head, n_splits, mode, s);
    }
}

}  // namespace

namespace tqllm_muse {

void prep_qkv_quant(const bf16 * q_in, size_t q_in_stride,
                    const bf16 * k_in, size_t k_in_stride,
                    const bf16 * v_in, size_t v_in_stride,
                    const float * q_norm_w, const float * k_norm_w,
                    bf16 * q_out, void * kc, void * vc,
                    __half * kc_s, __half * vc_s,
                    int k_bits, int v_bits,
                    int rows, int n_head, int n_head_kv, int head_dim,
                    float eps, const int * dpos, cudaStream_t s) {
    const int code = k_bits * 100 + v_bits;
    switch (code) {
        case 1616:
            prep_qkv(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride,
                     q_norm_w, k_norm_w, q_out, static_cast<bf16 *>(kc), static_cast<bf16 *>(vc),
                     rows, n_head, n_head_kv, head_dim, 0, eps, dpos, false, 0.0f, false, 0, s);
            return;
        case 808: launch_prep_qkv_quant<8, 8>(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride, q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s, rows, n_head, n_head_kv, head_dim, eps, dpos, s); return;
        case 404: launch_prep_qkv_quant<4, 4>(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride, q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s, rows, n_head, n_head_kv, head_dim, eps, dpos, s); return;
        case 804: launch_prep_qkv_quant<8, 4>(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride, q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s, rows, n_head, n_head_kv, head_dim, eps, dpos, s); return;
        case 408: launch_prep_qkv_quant<4, 8>(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride, q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s, rows, n_head, n_head_kv, head_dim, eps, dpos, s); return;
        case 1608: launch_prep_qkv_quant<16, 8>(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride, q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s, rows, n_head, n_head_kv, head_dim, eps, dpos, s); return;
        case 816: launch_prep_qkv_quant<8, 16>(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride, q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s, rows, n_head, n_head_kv, head_dim, eps, dpos, s); return;
        case 1604: launch_prep_qkv_quant<16, 4>(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride, q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s, rows, n_head, n_head_kv, head_dim, eps, dpos, s); return;
        case 416: launch_prep_qkv_quant<4, 16>(q_in, q_in_stride, k_in, k_in_stride, v_in, v_in_stride, q_norm_w, k_norm_w, q_out, kc, vc, kc_s, vc_s, rows, n_head, n_head_kv, head_dim, eps, dpos, s); return;
        default:
            throw std::invalid_argument("muse: unsupported KV bit pair");
    }
}

void attention_hd128_gated_quant(const bf16 * q, const void * kc, const void * vc,
                                 const __half * kc_s, const __half * vc_s,
                                 int k_bits, int v_bits,
                                 const bf16 * gate, size_t gate_stride,
                                 void * out, float * part, const int * dpos,
                                 int rows, int seq_hint, int n_head, int n_head_kv,
                                 float scale, PrepOut mode, cudaStream_t s) {
    const int code = k_bits * 100 + v_bits;
    switch (code) {
        case 1616:
            attention_hd128_gated(q, static_cast<const bf16 *>(kc), static_cast<const bf16 *>(vc),
                                  gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv,
                                  scale, 0, 0, mode, s);
            return;
        case 808: launch_attn_hd128_quant<8, 8>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s); return;
        case 404: launch_attn_hd128_quant<4, 4>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s); return;
        case 804: launch_attn_hd128_quant<8, 4>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s); return;
        case 408: launch_attn_hd128_quant<4, 8>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s); return;
        case 1608: launch_attn_hd128_quant<16, 8>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s); return;
        case 816: launch_attn_hd128_quant<8, 16>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s); return;
        case 1604: launch_attn_hd128_quant<16, 4>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s); return;
        case 416: launch_attn_hd128_quant<4, 16>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s); return;
        default:
            throw std::invalid_argument("muse: unsupported KV bit pair");
    }
}

}  // namespace tqllm_muse
