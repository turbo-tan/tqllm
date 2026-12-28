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
                             float scale, PrepOut mode, cudaStream_t s,
                             const int * d_tree_dep, const uint16_t * d_tree_anc,
                             const int32_t * picks = nullptr, int pick_width = 0,
                             uint32_t row_mask = 0xffffffffu) {
    if (picks) {
        if (rows <= 0 || pick_width <= 0 || row_mask == 0u) return;
        if (rows > 32) {
            throw std::invalid_argument("muse: indirect QSA attention supports at most 32 rows");
        }
    }
    const int gqa = n_head / n_head_kv;
    if (rows > 16 && !picks && muse_dev_has_tc_sm80()) {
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

    const int eff_seq = picks ? std::max(1, pick_width) : std::max(1, seq_hint);
    const uint32_t active_mask = picks ? row_mask : 0xffffffffu;
    auto chunk_row_mask = [&](int row_offset, int chunk_rows) -> uint32_t {
        if (active_mask == 0xffffffffu) return 0xffffffffu;
        const uint32_t shifted = active_mask >> row_offset;
        const uint32_t low = (chunk_rows >= 32) ? 0xffffffffu : ((1u << chunk_rows) - 1u);
        return shifted & low;
    };

    constexpr int scratch_rows = tqllm_muse::kAttnSplitScratchRows;
    const size_t row_elems = size_t(n_head) * 128u;
    static_assert(sizeof(bf16) == sizeof(__half), "all PrepOut modes store 2-byte elements");
    if (muse_dev_has_tc_sm80()) {
        const int n_splits = std::clamp((eff_seq + 63) / 64, 4, 24);
        for (int row_offset = 0; row_offset < rows; row_offset += scratch_rows) {
            const int chunk_rows = std::min(rows - row_offset, scratch_rows);
            const uint32_t cmask = chunk_row_mask(row_offset, chunk_rows);
            if (cmask == 0u) continue;
            const size_t offset = size_t(row_offset) * row_elems;
            const int32_t * chunk_picks = picks ? (picks + size_t(row_offset) * size_t(pick_width)) : nullptr;
            const dim3 tc_grid = picks
                ? dim3{static_cast<unsigned>(chunk_rows * ((gqa + 63) / 64)),
                       static_cast<unsigned>(n_splits),
                       static_cast<unsigned>(n_head_kv)}
                : dim3{static_cast<unsigned>(n_splits),
                       static_cast<unsigned>(n_head_kv),
                       static_cast<unsigned>((chunk_rows * gqa + 63) / 64)};
            muse_attn_decode_tc_split_hd128_k<64, 32, K_BITS, V_BITS><<<tc_grid, 128, 0, s>>>(
                q + offset, kc, vc, kc_s, vc_s, part, dpos, chunk_rows, n_head, n_head_kv, n_splits, scale, 0, 0,
                picks ? nullptr : d_tree_dep, picks ? nullptr : d_tree_anc,
                chunk_picks, pick_width, cmask);
            tqllm_muse::attention_hd128_merge_gate(part, gate + size_t(row_offset) * gate_stride, gate_stride,
                                                 static_cast<char *>(out) + offset * sizeof(bf16),
                                                 chunk_rows, n_head, n_splits, mode, s, cmask);
        }
        return;
    }
    if (muse_dev_is_sm70()) {
        const int n_splits = std::clamp((eff_seq + 63) / 64, 4, 24);
        for (int row_offset = 0; row_offset < rows; row_offset += scratch_rows) {
            const int chunk_rows = std::min(rows - row_offset, scratch_rows);
            const uint32_t cmask = chunk_row_mask(row_offset, chunk_rows);
            if (cmask == 0u) continue;
            const size_t offset = size_t(row_offset) * row_elems;
            const int32_t * chunk_picks = picks ? (picks + size_t(row_offset) * size_t(pick_width)) : nullptr;
            const dim3 tc_grid = picks
                ? dim3{unsigned(chunk_rows * ((gqa + 31) / 32)), unsigned(n_splits), unsigned(n_head_kv)}
                : dim3{unsigned(n_splits), unsigned(n_head_kv), unsigned((chunk_rows * gqa + 31) / 32)};
            muse_attn_decode_tc_volta_split_hd128_k<K_BITS, V_BITS><<<tc_grid, 128, 0, s>>>(
                q + offset, kc, vc, kc_s, vc_s, part, dpos, chunk_rows, n_head, n_head_kv,
                n_splits, row_offset, scale, 0, 0,
                picks ? nullptr : d_tree_dep, picks ? nullptr : d_tree_anc,
                chunk_picks, pick_width, cmask);
            tqllm_muse::attention_hd128_merge_gate(part, gate + size_t(row_offset) * gate_stride, gate_stride,
                                                 static_cast<char *>(out) + offset * sizeof(bf16),
                                                 chunk_rows, n_head, n_splits, mode, s, cmask);
        }
        return;
    }
    const int n_splits = std::clamp((eff_seq + 15) / 16, 4, kAttnDecodeMaxSplits);
    const int gqa_chunks = (gqa + 15) / 16;
    const int threads = std::min(gqa, 16) * 32;
    for (int row_offset = 0; row_offset < rows; row_offset += scratch_rows) {
        const int chunk_rows = std::min(rows - row_offset, scratch_rows);
        const uint32_t cmask = chunk_row_mask(row_offset, chunk_rows);
        if (cmask == 0u) continue;
        const size_t offset = size_t(row_offset) * row_elems;
        const int32_t * chunk_picks = picks ? (picks + size_t(row_offset) * size_t(pick_width)) : nullptr;
        const dim3 split_grid(unsigned(n_splits), unsigned(n_head_kv * gqa_chunks), unsigned(chunk_rows));
        muse_attn_decode_split_hd128_quant_k<K_BITS, V_BITS><<<split_grid, unsigned(threads), 0, s>>>(
            q + offset, kc, vc, kc_s, vc_s, part, dpos, n_head, n_head_kv, gqa_chunks,
            n_splits, row_offset, scale,
            picks ? nullptr : d_tree_dep, picks ? nullptr : d_tree_anc,
            chunk_picks, pick_width, cmask);
        tqllm_muse::attention_hd128_merge_gate(part, gate + size_t(row_offset) * gate_stride, gate_stride,
                                             static_cast<char *>(out) + offset * sizeof(bf16),
                                             chunk_rows, n_head, n_splits, mode, s, cmask);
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
                                 float scale, PrepOut mode, cudaStream_t s,
                                 const int * d_tree_dep, const uint16_t * d_tree_anc,
                                 const int32_t * picks, int pick_width, uint32_t row_mask) {
    const int code = k_bits * 100 + v_bits;
    switch (code) {
        case 1616:
            attention_hd128_gated(q, static_cast<const bf16 *>(kc), static_cast<const bf16 *>(vc),
                                  gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv,
                                  scale, 0, 0, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask);
            return;
        case 808: launch_attn_hd128_quant<8, 8>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask); return;
        case 404: launch_attn_hd128_quant<4, 4>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask); return;
        case 804: launch_attn_hd128_quant<8, 4>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask); return;
        case 408: launch_attn_hd128_quant<4, 8>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask); return;
        case 1608: launch_attn_hd128_quant<16, 8>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask); return;
        case 816: launch_attn_hd128_quant<8, 16>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask); return;
        case 1604: launch_attn_hd128_quant<16, 4>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask); return;
        case 416: launch_attn_hd128_quant<4, 16>(q, kc, vc, kc_s, vc_s, gate, gate_stride, out, part, dpos, rows, seq_hint, n_head, n_head_kv, scale, mode, s, d_tree_dep, d_tree_anc, picks, pick_width, row_mask); return;
        default:
            throw std::invalid_argument("muse: unsupported KV bit pair");
    }
}

namespace {

__global__ void tp_stage_pos_and_tokens_u32_k(
    int * __restrict__ dpos,
    int pos_val,
    const uint32_t * __restrict__ src_tok,
    uint32_t * __restrict__ dst_sysmem,
    size_t n_tok
) {
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (idx == 0) {
        *dpos = pos_val;
        if (dst_sysmem) {
            __stwt(dst_sysmem, uint32_t(pos_val));
        }
    }
    if (dst_sysmem && idx < n_tok) {
        __stwt(dst_sysmem + 1u + idx, __ldg(src_tok + idx));
    }
}

__global__ void tp_load_pos_and_tokens_u32_k(
    const uint32_t * __restrict__ src_sysmem,
    const int * __restrict__ src_dpos,
    const uint32_t * __restrict__ src_tok,
    int * __restrict__ dst_dpos,
    uint32_t * __restrict__ dst_tok,
    size_t n_tok
) {
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (idx == 0) {
        *dst_dpos = src_sysmem ? int(__ldcv(src_sysmem)) : __ldcv(src_dpos);
    }
    if (idx < n_tok) {
        dst_tok[idx] = src_sysmem ? __ldcv(src_sysmem + 1u + idx) : __ldcv(src_tok + idx);
    }
}

__global__ void tp_stage_pair_sysmem_u2_k(
    const uint2 * __restrict__ src_a,
    size_t n2_a,
    const uint2 * __restrict__ src_b,
    size_t n2_total,
    uint2 * __restrict__ dst_sysmem
) {
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (idx < n2_a) {
        __stwt(dst_sysmem + idx, __ldg(src_a + idx));
    } else if (idx < n2_total) {
        __stwt(dst_sysmem + idx, __ldg(src_b + (idx - n2_a)));
    }
}

__global__ void tp_load_pair_sysmem_u2_k(
    const uint2 * __restrict__ src_sysmem,
    uint2 * __restrict__ dst_a,
    size_t n2_a,
    uint2 * __restrict__ dst_b,
    size_t n2_total
) {
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (idx < n2_a) {
        dst_a[idx] = __ldcv(src_sysmem + idx);
    } else if (idx < n2_total) {
        dst_b[idx - n2_a] = __ldcv(src_sysmem + idx);
    }
}

}  // namespace

void tp_stage_pos_and_tokens_u32(int * dpos, int pos_val, const uint32_t * src_tok,
                                 uint32_t * dst_sysmem, size_t n_tok, cudaStream_t s) {
    const unsigned threads = (dst_sysmem && n_tok > 32u) ? 256u : 32u;
    const unsigned blocks = dst_sysmem ? unsigned(std::max<size_t>(1u, (n_tok + threads - 1u) / threads)) : 1u;
    tp_stage_pos_and_tokens_u32_k<<<blocks, threads, 0, s>>>(dpos, pos_val, src_tok, dst_sysmem, n_tok);
}

void tp_load_pos_and_tokens_u32(const uint32_t * src_sysmem, const int * src_dpos, const uint32_t * src_tok,
                                int * dst_dpos, uint32_t * dst_tok, size_t n_tok, cudaStream_t s) {
    const unsigned threads = (n_tok > 32u) ? 256u : 32u;
    const unsigned blocks = unsigned(std::max<size_t>(1u, (n_tok + threads - 1u) / threads));
    tp_load_pos_and_tokens_u32_k<<<blocks, threads, 0, s>>>(src_sysmem, src_dpos, src_tok, dst_dpos, dst_tok, n_tok);
}

void tp_stage_pair_sysmem_u2(const void * src_a, size_t bytes_a, const void * src_b, size_t bytes_b,
                             void * dst_sysmem, cudaStream_t s) {
    const size_t n2_a = bytes_a >> 3;
    const size_t n2_total = n2_a + (bytes_b >> 3);
    if (n2_total == 0) return;
    const unsigned blocks = unsigned((n2_total + 255u) / 256u);
    tp_stage_pair_sysmem_u2_k<<<blocks, 256, 0, s>>>(
        static_cast<const uint2 *>(src_a), n2_a,
        static_cast<const uint2 *>(src_b), n2_total,
        static_cast<uint2 *>(dst_sysmem));
}

void tp_load_pair_sysmem_u2(const void * src_sysmem, void * dst_a, size_t bytes_a,
                            void * dst_b, size_t bytes_b, cudaStream_t s) {
    const size_t n2_a = bytes_a >> 3;
    const size_t n2_total = n2_a + (bytes_b >> 3);
    if (n2_total == 0) return;
    const unsigned blocks = unsigned((n2_total + 255u) / 256u);
    tp_load_pair_sysmem_u2_k<<<blocks, 256, 0, s>>>(
        static_cast<const uint2 *>(src_sysmem),
        static_cast<uint2 *>(dst_a), n2_a,
        static_cast<uint2 *>(dst_b), n2_total);
}

namespace {
__global__ void __launch_bounds__(256) muse_compact_tree_kv_k(
    const MuseTreeKvDesc * __restrict__ descs,
    const int * __restrict__ path,
    int m,
    int pos
) {
    const MuseTreeKvDesc d = descs[blockIdx.x];
    auto copy_plane = [&](void * base, size_t rb, int src_slot, int dst_slot) {
        if (!base || rb == 0) return;
        const auto * s = static_cast<const uint8_t *>(base) + size_t(src_slot) * rb;
        auto * t = static_cast<uint8_t *>(base) + size_t(dst_slot) * rb;
        if ((rb & 15u) == 0u && (reinterpret_cast<uintptr_t>(s) & 15u) == 0u && (reinterpret_cast<uintptr_t>(t) & 15u) == 0u) {
            const size_t nv = rb >> 4;
            const auto * s4 = reinterpret_cast<const uint4 *>(s);
            auto * t4 = reinterpret_cast<uint4 *>(t);
            for (size_t i = size_t(threadIdx.x); i < nv; i += size_t(blockDim.x)) {
                t4[i] = s4[i];
            }
        } else {
            for (size_t i = size_t(threadIdx.x); i < rb; i += size_t(blockDim.x)) {
                t[i] = s[i];
            }
        }
    };
    for (int j = 1; j < m; ++j) {
        const int src_rel = path[j];
        if (src_rel != j) {
            const int dst_slot = (d.ring > 0) ? ((pos + j) % d.ring) : (pos + j);
            const int src_slot = (d.ring > 0) ? ((pos + src_rel) % d.ring) : (pos + src_rel);
            copy_plane(d.kc, d.row_bytes_k, src_slot, dst_slot);
            copy_plane(d.vc, d.row_bytes_v, src_slot, dst_slot);
            copy_plane(d.kc_s, d.row_bytes_s, src_slot, dst_slot);
            copy_plane(d.vc_s, d.row_bytes_s, src_slot, dst_slot);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) muse_compact_tree_feat_k(
    bf16 * __restrict__ feat,
    size_t feat_dim,
    const int * __restrict__ path,
    int m
) {
    const size_t nv = (feat_dim * sizeof(bf16)) >> 4;
    for (int j = 1; j < m; ++j) {
        const int src_rel = path[j];
        if (src_rel != j) {
            const auto * s4 = reinterpret_cast<const uint4 *>(feat + size_t(src_rel) * feat_dim);
            auto * t4 = reinterpret_cast<uint4 *>(feat + size_t(j) * feat_dim);
            for (size_t i = size_t(threadIdx.x); i < nv; i += size_t(blockDim.x)) {
                t4[i] = s4[i];
            }
        }
        __syncthreads();
    }
}
}  // namespace

void compact_tree_kv(const MuseTreeKvDesc * d_descs, int n_layers, const int * d_path, int m, int pos, cudaStream_t s) {
    if (n_layers > 0 && m > 1) {
        muse_compact_tree_kv_k<<<unsigned(n_layers), 256, 0, s>>>(d_descs, d_path, m, pos);
    }
}

void compact_tree_feat(bf16 * feat, size_t feat_dim, const int * d_path, int m, cudaStream_t s) {
    if (feat && feat_dim > 0 && m > 1) {
        muse_compact_tree_feat_k<<<1, 256, 0, s>>>(feat, feat_dim, d_path, m);
    }
}

}  // namespace tqllm_muse
