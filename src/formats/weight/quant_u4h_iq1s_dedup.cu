// Dedicated dedup grouped expert matvec / paired gate+up kernels for IQ1_S (FMT 11).
// Split from quant_experts.cu to keep per-object compile time and SASS size well under
// AGENTS.md rule 12 build budget.
#include "quant_u4h.cuh"

namespace tqllm_cuda {

void quant_iq1s_dedup_set_tiled(int v) {
    (void) cudaMemcpyToSymbol(c_tiled_experts, &v, sizeof v);
}

void k_iq1s_expert_matvec_dedup(const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                int rows, int cols, const int * dmap, int groups, int mt, cudaStream_t stream) {
    const dim3 grid(unsigned((rows + 16 * mt - 1) / (16 * mt)), unsigned(std::min(groups, kDedupGridGroups)));
    const auto * sc = static_cast<const __half2 *>(aux);
#define TQ_IQ1S_DEDUP_NW(M, NW) \
    u4h_matvec_k<kDedupCols, __nv_bfloat16, M, 11, 0, true, 1, false, NW><<<grid, (NW) * 32, 0, stream>>>( \
        w, sc, x, y, rows, cols, 0, nullptr, 0, dmap, 1, false, nullptr, nullptr, nullptr, groups)
#define TQ_IQ1S_DEDUP(M) (cols <= 512 ? TQ_IQ1S_DEDUP_NW(M, 4) : TQ_IQ1S_DEDUP_NW(M, 8))
    if (mt == 4) TQ_IQ1S_DEDUP(4);
    else if (mt == 1) TQ_IQ1S_DEDUP(1);
    else TQ_IQ1S_DEDUP(2);
#undef TQ_IQ1S_DEDUP
#undef TQ_IQ1S_DEDUP_NW
}

void k_iq1s_expert_matvec_dedup2(const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb,
                                 const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                 int rows, int cols, const int * dmap, int groups, int mt, bool pf, cudaStream_t stream) {
    const dim3 grid(unsigned((rows + 16 * mt - 1) / (16 * mt)), unsigned(std::min(groups, kDedupGridGroups)), 2u);
    const auto * sa = static_cast<const __half2 *>(auxa);
    const auto * sb = static_cast<const __half2 *>(auxb);
    if (mt == 2) {
        u4h_matvec_k<kDedupCols, __nv_bfloat16, 2, 11, 0, true><<<grid, 256, 0, stream>>>(
            wa, sa, x, ya, rows, cols, 0, nullptr, 0, dmap, 1, false, wb, sb, yb, groups);
    } else if (pf) {
        u4h_matvec_k<kDedupCols, __nv_bfloat16, 1, 11, 1, true><<<grid, 256, 0, stream>>>(
            wa, sa, x, ya, rows, cols, 0, nullptr, 0, dmap, 1, false, wb, sb, yb, groups);
    } else {
        u4h_matvec_k<kDedupCols, __nv_bfloat16, 1, 11, 0, true><<<grid, 256, 0, stream>>>(
            wa, sa, x, ya, rows, cols, 0, nullptr, 0, dmap, 1, false, wb, sb, yb, groups);
    }
}

}  // namespace tqllm_cuda
