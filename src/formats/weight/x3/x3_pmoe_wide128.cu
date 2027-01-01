// Extra-wide K-tiled prompt-chunk MoE GEMV (BN = 128, K_TILE = 4) for X3 codecs (split TU per AGENTS.md rule 12).
// Implementation lives in pmoe_wide.cuh; BN = 64 is instantiated separately in x3_pmoe_wide.cu.
#include "x3_dispatch_internal.cuh"
#include "codec_mul1.cuh"
#include "pmoe_wide.cuh"

namespace tqllm {
namespace x3 {

template <int KH>
void x3_mul1_pmoe_wide128(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x,
                          __nv_bfloat16* y, cudaStream_t stream) {
    xw_pmoe_reg_matvec<Mul1Codec<KH>, XW_PMOE_WIDE128_N, 4>(L, parts, rows, cols, kparts, x, y, stream);
}

void x3_mul1_mix_pmoe_wide128(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x,
                              __nv_bfloat16* y, cudaStream_t stream) {
    xw_pmoe_reg_matvec<Mul1MixCodec, XW_PMOE_WIDE128_N, 4>(L, parts, rows, cols, kparts, x, y, stream);
}

#define INST_PMOE_WIDE128(KH)                                                                                          \
    template void x3_mul1_pmoe_wide128<KH>(const XwPmoeList*, int, int, int, int, const half*, __nv_bfloat16*,         \
                                           cudaStream_t);

INST_PMOE_WIDE128(2)
INST_PMOE_WIDE128(3)
INST_PMOE_WIDE128(4)
INST_PMOE_WIDE128(5)
INST_PMOE_WIDE128(6)
INST_PMOE_WIDE128(7)
INST_PMOE_WIDE128(8)
INST_PMOE_WIDE128(10)
INST_PMOE_WIDE128(12)
INST_PMOE_WIDE128(16)

#undef INST_PMOE_WIDE128

}  // namespace x3
}  // namespace tqllm
