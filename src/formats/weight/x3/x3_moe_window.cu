// Routed-expert window GEMV, prompt GEMV, and routing list builders for X3 codecs
// (split from dispatch.cu per AGENTS.md rule 12).
#include "x3_dispatch_internal.cuh"
#include "codec_mul1.cuh"
#include "moe_window.cuh"
#include "x3.cuh"

#include <stdexcept>

namespace tqllm {
namespace x3 {

template <int KH>
void x3_mul1_moe(const XwMoeList* L, int parts, int max_cols, int n, int rows, int cols, int kparts,
                 __nv_bfloat16* ya, __nv_bfloat16* yb, cudaStream_t stream) {
    xw_moe_matvec<Mul1Codec<KH>>(L, parts, max_cols, n, rows, cols, kparts, ya, yb, stream);
}

template <int KH>
void x3_mul1_moe_warm() {
    xw_moe_warm<Mul1Codec<KH>>();
}

template <int KH>
void x3_mul1_moe_preflight(int parts, int n, int cols, int kparts, cudaStream_t stream) {
    xw_moe_preflight<Mul1Codec<KH>>(parts, n, cols, kparts, stream);
}

template <int KH>
void x3_mul1_pmoe(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x, __nv_bfloat16* y,
                  cudaStream_t stream) {
    xw_pmoe_matvec<Mul1Codec<KH>>(L, parts, rows, cols, kparts, x, y, stream);
}

void x3_mul1_mix_pmoe(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x,
                      __nv_bfloat16* y, cudaStream_t stream) {
    xw_pmoe_matvec<Mul1MixCodec>(L, parts, rows, cols, kparts, x, y, stream);
}

void x3_pmoe_had_in(const XwPmoeList* L, int parts, int n, int cols, const half* x, cudaStream_t stream) {
    if (parts > 0 && n > 0 && cols > 0)
        xw_pmoe_had_in<<<ceil_div(parts * n * (cols / 128), 8), 256, 0, stream>>>(L, x);
}

void x3_pmoe_out(const XwPmoeList* L, int parts, int n, int rows, __nv_bfloat16* y, cudaStream_t stream) {
    if (parts > 0 && n > 0 && rows > 0)
        xw_pmoe_out<<<ceil_div(parts * n * (rows / 128), 8), 256, 0, stream>>>(L, y);
}

void x3_moe_build(const int* ids, int count, int topk, bool per_slot_input, const XwBank& bank, int rows, int cols,
                  int kparts, int ncodec, const half* x, half* A, float* P, XwMoeList* lists, cudaStream_t stream) {
    if (count < 0 || count > XW_MOE_MAX_PARTS) throw std::runtime_error("x3 moe: routed slot count out of range");
    xw_moe_build_k<false><<<1, XW_DEDUP_THREADS, 0, stream>>>(ids, count, topk, per_slot_input, bank, bank, rows, cols,
                                                              kparts, ncodec, x, A, P, lists);
}

void x3_moe_build_dedup(const int* ids, int n, int topk, const XwBank& bank, int rows, int cols, int kparts, int ncodec,
                        const half* x, bool per_slot_input, half* A, float* P, int* aindex, XwMoeList* lists,
                        cudaStream_t stream) {
    if (n <= 0 || topk <= 0 || n > XW_MAX_N || topk > XW_MOE_MAX_PARTS / n)
        throw std::runtime_error("x3 moe: verify block out of range");
    xw_moe_build_dedup_k<false><<<1, XW_DEDUP_THREADS, 0, stream>>>(ids, n, topk, bank, bank, rows, cols, kparts,
                                                                    ncodec, x, per_slot_input, A, P, aindex, lists);
}

void x3_moe_build2(const int* ids, int count, int topk, const XwBank& bankA, const XwBank& bankB, int rows, int cols,
                   int kparts, int ncodec, const half* x, half* A, float* P, XwMoeList* lists,
                   cudaStream_t stream) {
    if (count < 0 || count > XW_MOE_MAX_PARTS / 2)
        throw std::runtime_error("x3 moe: paired slot count out of range");
    xw_moe_build_k<true><<<1, XW_DEDUP_THREADS, 0, stream>>>(ids, count, topk, false, bankA, bankB, rows, cols, kparts,
                                                             ncodec, x, A, P, lists);
}

void x3_moe_build_dedup2(const int* ids, int n, int topk, const XwBank& bankA, const XwBank& bankB, int rows, int cols,
                         int kparts, int ncodec, const half* x, half* A, float* P, int* aindex,
                         XwMoeList* lists, cudaStream_t stream) {
    if (n <= 0 || topk <= 0 || n > XW_MAX_N || topk > (XW_MOE_MAX_PARTS / 2) / n)
        throw std::runtime_error("x3 moe: paired verify block out of range");
    xw_moe_build_dedup_k<true><<<1, XW_DEDUP_THREADS, 0, stream>>>(ids, n, topk, bankA, bankB, rows, cols, kparts,
                                                                   ncodec, x, false, A, P, aindex, lists);
}

void x3_dmap_build(const int* dmap, int groups, const XwBank& bank, int rows, int cols, int kparts, int ncodec,
                   const half* x, half* A, float* P, XwMoeList* lists, cudaStream_t stream) {
    if (groups < 0 || groups > XW_MOE_MAX_PARTS) throw std::runtime_error("x3 moe: dmap groups out of range");
    if (ncodec > 0)
        xw_dmap_build_k<false><<<1, XW_DEDUP_THREADS, 0, stream>>>(dmap, groups, bank, bank, rows, cols, kparts,
                                                                   ncodec, x, A, P, lists);
}

void x3_dmap_build2(const int* dmap, int groups, const XwBank& bankA, const XwBank& bankB, int rows, int cols,
                    int kparts, int ncodec, const half* x, half* A, float* P, XwMoeList* lists,
                    cudaStream_t stream) {
    if (groups < 0 || 2 * groups > XW_MOE_MAX_PARTS)
        throw std::runtime_error("x3 moe: paired dmap groups out of range");
    if (ncodec > 0)
        xw_dmap_build_k<true><<<1, XW_DEDUP_THREADS, 0, stream>>>(dmap, groups, bankA, bankB, rows, cols, kparts,
                                                                  ncodec, x, A, P, lists);
}

// Padded slots on the prompt path: the host picked each list's kernel from its own copy of the slots' widths. Every
// part's slot must hold that width when the launch runs, else *fault (accumulated in SMEM, single aligned store).
static __global__ void xw_slot_check(const XwPmoeList* __restrict__ lists, int count, XwBank bank) {
    __shared__ int s_fault;
    if (threadIdx.x == 0) s_fault = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count * XW_PMOE_MAX_PARTS; i += gridDim.x * blockDim.x) {
        const XwPmoeList& L = lists[i / XW_PMOE_MAX_PARTS];
        const int u = i % XW_PMOE_MAX_PARTS;
        if (u >= L.count) continue;
        const char* slot = reinterpret_cast<const char*>(L.p[u].B) - bank.trellis;
        const X3Record& r = *reinterpret_cast<const X3Record*>(slot);
        if (bank.padded_codec(r) == XwBank::XW_NO_CODEC || r.words != uint32_t(L.p[u].out_off))
            atomicMax(&s_fault, bank.slot_of(slot) + 1);
    }
    __syncthreads();
    if (threadIdx.x == 0 && s_fault && bank.fault) *bank.fault = s_fault;
}
void x3_slot_check(const XwPmoeList* lists, int count, const XwBank& bank, cudaStream_t stream) {
    if (count > 0) xw_slot_check<<<1, 256, 0, stream>>>(lists, count, bank);
}

void x3_moe_gather(const half* x, const int* group, int count, int topk, bool per_slot_input, int cols, half* out,
                   cudaStream_t stream) {
    if (count > 0 && cols % 8 == 0)
        xw_moe_gather<<<dim3(unsigned(ceil_div(cols, 8 * 256)), unsigned(count)), 256, 0, stream>>>(
            x, group, count, topk, per_slot_input, cols, out);
}

void x3_moe_scatter(const float* in, const int* group, int count, int rows, __nv_bfloat16* y, cudaStream_t stream) {
    if (count > 0)
        xw_moe_scatter<<<dim3(unsigned(ceil_div(rows, 256)), unsigned(count)), 256, 0, stream>>>(in, group, rows, y);
}

#define INST_MOE(KH)                                                                                                  \
    template void x3_mul1_moe<KH>(const XwMoeList*, int, int, int, int, int, int, __nv_bfloat16*, __nv_bfloat16*,     \
                                  cudaStream_t);                                                                       \
    template void x3_mul1_moe_warm<KH>();                                                                             \
    template void x3_mul1_moe_preflight<KH>(int, int, int, int, cudaStream_t);                                        \
    template void x3_mul1_pmoe<KH>(const XwPmoeList*, int, int, int, int, const half*, __nv_bfloat16*, cudaStream_t);

INST_MOE(2)
INST_MOE(3)
INST_MOE(4)
INST_MOE(5)
INST_MOE(6)
INST_MOE(7)
INST_MOE(8)
INST_MOE(10)
INST_MOE(12)
INST_MOE(16)

#undef INST_MOE

}  // namespace x3
}  // namespace tqllm
