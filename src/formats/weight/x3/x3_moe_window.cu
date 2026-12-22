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
void x3_mul1_moe(const XwMoeList* L, int parts, int n, int rows, int cols, int kparts, __nv_bfloat16* y, int ldy,
                 cudaStream_t stream) {
    xw_moe_matvec<Mul1Codec<KH>>(L, parts, n, rows, cols, kparts, y, ldy, stream);
}

template <int KH>
void x3_mul1_pmoe(const XwMoeList* L, int parts, int rows, int cols, int kparts, const half* x, __nv_bfloat16* y,
                  cudaStream_t stream) {
    xw_pmoe_matvec<Mul1Codec<KH>>(L, parts, rows, cols, kparts, x, y, stream);
}

void x3_moe_build(const int* ids, int count, int topk, bool per_slot_input, const XwBank& bank, int rows, int cols,
                  int kparts, int ncodec, const half* x, half* A, float* P, XwMoeList* lists, cudaStream_t stream) {
    if (count > XW_MOE_MAX_PARTS) throw std::runtime_error("x3 moe: more than XW_MOE_MAX_PARTS routed slots");
    xw_moe_build<<<1, 32, 0, stream>>>(ids, count, topk, per_slot_input, bank, rows, cols, kparts, ncodec, x, A, P,
                                       lists);
}

void x3_moe_build_dedup(const int* ids, int n, int topk, const XwBank& bank, int rows, int cols, int kparts, int ncodec,
                        const half* x, bool per_slot_input, half* A, float* P, int* aindex, XwMoeList* lists,
                        cudaStream_t stream) {
    if (n * topk > XW_MOE_MAX_PARTS || n > XW_MAX_N) throw std::runtime_error("x3 moe: verify block too wide");
    xw_moe_build_dedup<<<1, XW_DEDUP_THREADS, 0, stream>>>(ids, n, topk, bank, rows, cols, kparts, ncodec, x,
                                                           per_slot_input, A, P, aindex, lists);
}

void x3_moe_build2(const int* ids, int count, int topk, const XwBank& bankA, const XwBank& bankB, int rows, int cols,
                   int kparts, int ncodec, const half* x, int up_base, half* A, float* P, XwMoeList* lists,
                   cudaStream_t stream) {
    if (2 * count > XW_MOE_MAX_PARTS) throw std::runtime_error("x3 moe: paired slots exceed XW_MOE_MAX_PARTS");
    xw_moe_build2<<<1, 32, 0, stream>>>(ids, count, topk, bankA, bankB, rows, cols, kparts, ncodec, x, up_base, A, P,
                                        lists);
}

void x3_moe_build_dedup2(const int* ids, int n, int topk, const XwBank& bankA, const XwBank& bankB, int rows, int cols,
                         int kparts, int ncodec, const half* x, int up_base, half* A, float* P, int* aindex,
                         XwMoeList* lists, cudaStream_t stream) {
    if (2 * n * topk > XW_MOE_MAX_PARTS || n > XW_MAX_N) throw std::runtime_error("x3 moe: paired verify block too wide");
    xw_moe_build_dedup2<<<1, XW_DEDUP_THREADS, 0, stream>>>(ids, n, topk, bankA, bankB, rows, cols, kparts, ncodec, x,
                                                            up_base, A, P, aindex, lists);
}

// Padded slots on the prompt path: the host picked each list's kernel from its own copy of the slots' widths. Every
// part's slot must hold that width when the launch runs, else *fault.
static __global__ void xw_slot_check(const XwMoeList* __restrict__ lists, int count, XwBank bank) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count * XW_MOE_MAX_PARTS; i += gridDim.x * blockDim.x) {
        const XwMoeList& L = lists[i / XW_MOE_MAX_PARTS];
        const int u = i % XW_MOE_MAX_PARTS;
        if (u >= L.count) continue;
        const char* slot = reinterpret_cast<const char*>(L.p[u].B) - bank.trellis;
        const X3Record& r = *reinterpret_cast<const X3Record*>(slot);
        if (bank.padded_codec(r) == XwBank::XW_NO_CODEC || r.words != uint32_t(L.p[u].out_off))
            *bank.fault = int((slot - bank.base) / ptrdiff_t(bank.stride)) + 1;
    }
}
void x3_slot_check(const XwMoeList* lists, int count, const XwBank& bank, cudaStream_t stream) {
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
    template void x3_mul1_moe<KH>(const XwMoeList*, int, int, int, int, int, __nv_bfloat16*, int, cudaStream_t);      \
    template void x3_mul1_pmoe<KH>(const XwMoeList*, int, int, int, int, const half*, __nv_bfloat16*, cudaStream_t);

INST_MOE(2)
INST_MOE(3)
INST_MOE(4)
INST_MOE(5)
INST_MOE(6)
INST_MOE(7)
INST_MOE(8)
INST_MOE(10)
INST_MOE(12)

#undef INST_MOE

}  // namespace x3
}  // namespace tqllm
