// Dense window GEMV instantiations for X3 codecs (split from dispatch.cu per AGENTS.md rule 12).
#include "x3_dispatch_internal.cuh"
#include "codec_mul1.cuh"
#include "gemv_window.cuh"

namespace tqllm {
namespace x3 {

template <int KH>
void x3_mul1_window(const XwList& L, const half* x, __nv_bfloat16* y, int ldy, cudaStream_t stream) {
    xw_matvec<Mul1Codec<KH>>(L, x, y, ldy, stream);
}

template <int KH>
void x3_mul1_window_f32(const XwList& L, const half* x, float* y, int ldy, cudaStream_t stream) {
    xw_matvec_f32<Mul1Codec<KH>>(L, x, y, ldy, stream);
}

#define INST_WIN(KH)                                                                                      \
    template void x3_mul1_window<KH>(const XwList&, const half*, __nv_bfloat16*, int, cudaStream_t);      \
    template void x3_mul1_window_f32<KH>(const XwList&, const half*, float*, int, cudaStream_t);

INST_WIN(3)
INST_WIN(4)
INST_WIN(5)
INST_WIN(6)
INST_WIN(7)
INST_WIN(8)
INST_WIN(10)
INST_WIN(12)
INST_WIN(16)

#undef INST_WIN

}  // namespace x3
}  // namespace tqllm
