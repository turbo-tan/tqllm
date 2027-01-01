// Reconstruct / dequantization kernel instantiations for X3 codecs (split from dispatch.cu per AGENTS.md rule 12).
#include "x3_dispatch_internal.cuh"
#include "codec_mul1.cuh"
#include "codec_testscalar.cuh"
#include "reconstruct.cuh"

namespace tqllm {
namespace x3 {

template <int KH>
void x3_mul1_dequant(half* W, const uint16_t* T, const half* suh, const half* svh, int rows, int cols,
                     cudaStream_t stream) {
    reconstruct_had<Mul1Codec<KH>>(W, T, suh, svh, cols, rows, stream);
}

template <int KH>
void x3_mul1_dequant_rows(half* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows, int cols,
                          cudaStream_t stream) {
    reconstruct_had_rows<Mul1Codec<KH>>(W, ld, T, suh, svh, cols, rows, stream);
}

template <int KH>
void x3_mul1_dequant_rows_range(half* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                                int cols, int r0, int nr, cudaStream_t stream) {
    reconstruct_had_rows_range<Mul1Codec<KH>>(W, ld, T, suh, svh, cols, rows, r0, nr, stream);
}

template <int KH>
void x3_mul1_dequant_rows_i8(int8_t* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                             int cols, const float* sc, cudaStream_t stream) {
    reconstruct_had_rows_i8<Mul1Codec<KH>>(W, ld, T, suh, svh, cols, rows, sc, stream);
}

void x3_testscalar_dequant(half* W, const uint16_t* T, const half* suh, const half* svh, int rows, int cols,
                           cudaStream_t stream) {
    reconstruct_had<TestScalarCodec>(W, T, suh, svh, cols, rows, stream);
}

void x3_testscalar_dequant_rows(half* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                                int cols, cudaStream_t stream) {
    reconstruct_had_rows<TestScalarCodec>(W, ld, T, suh, svh, cols, rows, stream);
}

void x3_testscalar_dequant_rows_range(half* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                                      int cols, int r0, int nr, cudaStream_t stream) {
    reconstruct_had_rows_range<TestScalarCodec>(W, ld, T, suh, svh, cols, rows, r0, nr, stream);
}

void x3_testscalar_dequant_rows_i8(int8_t* W, int ld, const uint16_t* T, const half* suh, const half* svh, int rows,
                                   int cols, const float* sc, cudaStream_t stream) {
    reconstruct_had_rows_i8<TestScalarCodec>(W, ld, T, suh, svh, cols, rows, sc, stream);
}

#define INST_RECON(KH)                                                                                             \
    template void x3_mul1_dequant<KH>(half*, const uint16_t*, const half*, const half*, int, int, cudaStream_t);   \
    template void x3_mul1_dequant_rows<KH>(half*, int, const uint16_t*, const half*, const half*, int, int,        \
                                           cudaStream_t);                                                          \
    template void x3_mul1_dequant_rows_range<KH>(half*, int, const uint16_t*, const half*, const half*, int, int,  \
                                                 int, int, cudaStream_t);                                          \
    template void x3_mul1_dequant_rows_i8<KH>(int8_t*, int, const uint16_t*, const half*, const half*, int, int,   \
                                              const float*, cudaStream_t);

INST_RECON(2)
INST_RECON(3)
INST_RECON(4)
INST_RECON(5)
INST_RECON(6)
INST_RECON(7)
INST_RECON(8)
INST_RECON(10)
INST_RECON(12)
INST_RECON(16)

#undef INST_RECON

}  // namespace x3
}  // namespace tqllm
