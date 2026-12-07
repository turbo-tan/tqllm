#include "quant_u4h.cuh"  // split from quant.cu: int8-activation GEMMs (grouped and dense) and their activation quantiser

namespace tqllm_cuda {
void quant_i8_set_tiled(int v) { cudaMemcpyToSymbol(c_tiled_experts, &v, sizeof v); }

// fmt: 0 u4h, 1 k4, 2 k3, 4 iq3, 5 iq3x, 6 k5, 7 k6, 8-12 UD types (u4h_matvec_k's FMT); gemm only: 13 iq4n, 14 iq4l, 15 i8h, 18 q8e
void k_expert_gemm_i8(int fmt, const uint8_t * w, const void * aux, const int8_t * xq, const float * xs, const int16_t * xsum,
                      __nv_bfloat16 * y, int rows, int cols, const int * counts, const int * groups,
                      int capacity, int experts, int topk, bool per_expert_input, cudaStream_t stream, int mode) {
    tqllm::require_mma("k_expert_gemm_i8");
    if (!w || !aux || !xq || !xs || !xsum || !y || !counts || !groups || rows <= 0 || cols <= 0 ||
        cols % (fmt == 14 || fmt == 15 || fmt == 16 || fmt == 18 ? 128 : 256) || capacity <= 0 || capacity > 65535 * 64 ||
        experts <= 0 || experts > 65535 || topk <= 0)
        throw std::invalid_argument("k_expert_gemm_i8: invalid shape");
    const dim3 grid(unsigned((rows + 63) / 64), unsigned((capacity + 63) / 64), unsigned(experts));
    const auto * scales = static_cast<const __half2 *>(aux);
#define TQ_I8G(F) do { if (mode >= 3) { const int bn3 = i8_offset<F>() == 0 ? 64 : 128; const dim3 g3(unsigned((rows + 127) / 128), unsigned((capacity + bn3 - 1) / bn3), unsigned(experts)); \
                         if (mode == 4) u4h_i8v3_gemm_k<F, true><<<g3, 256, 0, stream>>>(w, scales, xq, xs, xsum, y, rows, cols, counts, groups, capacity, topk, per_expert_input); \
                         else u4h_i8v3_gemm_k<F, false><<<g3, 256, 0, stream>>>(w, scales, xq, xs, xsum, y, rows, cols, counts, groups, capacity, topk, per_expert_input); } \
                       else if (mode == 2) u4h_i8_gemm_k<F, true, true><<<grid, 256, 0, stream>>>(w, scales, xq, xs, xsum, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input); \
                       else u4h_i8_gemm_k<F, true, false><<<grid, 256, 0, stream>>>(w, scales, xq, xs, xsum, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input); } while (0)
    switch (fmt) {
        case 1: TQ_I8G(1); break;
        case 4: TQ_I8G(4); break;
        case 5: TQ_I8G(5); break;
        case 6: TQ_I8G(6); break;
        case 7: TQ_I8G(7); break;
        case 10: TQ_I8G(10); break;
        case 13: TQ_I8G(13); break;
        case 14: TQ_I8G(14); break;
        case 15: TQ_I8G(15); break;
        case 18: TQ_I8G(18); break;
        default: throw std::invalid_argument("k_expert_gemm_i8: unsupported format");
    }
#undef TQ_I8G
}
void k_quant_act_rows(const __half * x, const int * rows_of, const int * counts, int cap, int slots, int nrows, int k,
                      int8_t * q, float * s, int16_t * qsum, cudaStream_t stream, int mode) {
    if (k % 32 || !x || !q || !s || !qsum) throw std::invalid_argument("k_quant_act_rows: invalid shape");
    if (!rows_of) {
        if (nrows <= 0) return;
        if (mode == 2 || mode == 4) quant_act_rows_k<true><<<unsigned(nrows), 256, 0, stream>>>(x, nullptr, nullptr, 0, k, q, s, qsum);
        else quant_act_rows_k<false><<<unsigned(nrows), 256, 0, stream>>>(x, nullptr, nullptr, 0, k, q, s, qsum);
    } else if (cap > 0 && slots > 0) {
        if (mode == 2 || mode == 4) quant_act_rows_k<true><<<dim3(unsigned(cap), unsigned(slots)), 256, 0, stream>>>(x, rows_of, counts, cap, k, q, s, qsum);
        else quant_act_rows_k<false><<<dim3(unsigned(cap), unsigned(slots)), 256, 0, stream>>>(x, rows_of, counts, cap, k, q, s, qsum);
    }
}

// dense (non-grouped) int8-activation GEMM, f32 output: the layer-major dense projections (TQFN_DENSE_INT8)
bool u4h_family_gemm_i8_f32(int fmt, const uint8_t * w, const void * aux, const int8_t * xq, const float * xs, const int16_t * xsum,
                            float * y, int rows, int k, int ncols, cudaStream_t s, int ldy, int mode) {
    if (k % 64 || rows <= 0 || ncols <= 0 || !tqllm::has_mma_m16n8()) return false;
    const dim3 grid(unsigned((rows + 63) / 64), unsigned((ncols + 63) / 64));
    const auto * scales = static_cast<const __half2 *>(aux);
#define TQ_I8D(F) do { if (mode == 2) u4h_i8_gemm_k<F, false, true, float><<<grid, 256, 0, s>>>(w, scales, xq, xs, xsum, y, rows, k, ncols, ldy ? ldy : rows, nullptr, nullptr, 0, 1, false); \
                       else u4h_i8_gemm_k<F, false, false, float><<<grid, 256, 0, s>>>(w, scales, xq, xs, xsum, y, rows, k, ncols, ldy ? ldy : rows, nullptr, nullptr, 0, 1, false); } while (0)
    switch (fmt) {
        case 1: TQ_I8D(1); break;
        case 4: TQ_I8D(4); break;
        case 5: TQ_I8D(5); break;
        case 6: TQ_I8D(6); break;
        case 7: TQ_I8D(7); break;
        case 10: TQ_I8D(10); break;
        case 13: TQ_I8D(13); break;
        case 14: TQ_I8D(14); break;
        case 15: TQ_I8D(15); break;
        case 18: TQ_I8D(18); break;
        default: return false;
    }
#undef TQ_I8D
    return true;
}

static __global__ void q8e_dequant_h_k(const int8_t * w8, const __half * sc, __half * out, int64_t ngroups) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int4 raw = reinterpret_cast<const int4 *>(w8)[g];
    const int8_t * q = reinterpret_cast<const int8_t *>(&raw);
    const __half s = sc[g >> 1];
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] = __hmul(__int2half_rn(q[e]), s);
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

void q8e_dequant_h(const int8_t * w8, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    q8e_dequant_h_k<<<unsigned((ng + 255) / 256), 256, 0, s>>>(w8, sc, out, ng);
}
} // namespace tqllm_cuda
