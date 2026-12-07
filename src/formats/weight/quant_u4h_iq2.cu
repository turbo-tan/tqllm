#include "quant_u4h_launch.cuh"  // split from quant.cu: dense u4h_launch for IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M + udq_dequant_h

namespace tqllm_cuda {
TQ_U4H_BOTH(8);
TQ_U4H_BOTH(9);
TQ_U4H_BOTH(10);
TQ_U4H_BOTH(11);
TQ_U4H_BOTH(17);

template <int FMT>
__global__ void udq_dequant_h_k(const uint8_t * w, const uint8_t * kr, __half * out, int64_t ngroups, int k) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    const int64_t blk = g / 2, row = blk / (k / 32);
    const int h = int(g % 2), sblk = int(blk % (k / 32));
    const auto * wp = reinterpret_cast<const uint32_t *>(w + blk * ud_bpb(FMT));
    const uint32_t w0 = wp[0], w1 = ud_bpb(FMT) == 8 ? wp[1] : 0u;
    const uint8_t * rec = kr + (row * (k / 256) + sblk / 8) * ud_rb(FMT);
    const uint32_t * grid = nullptr;
    if constexpr (FMT <= 11 || FMT == 17) grid = ud_grid_src<FMT>();
    uint32_t c[4];
    __half2 sm;
    ud_group<FMT>(w0, w1, rec, sblk, h, grid, c, sm);
    __align__(16) __half v[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] = __hfma(__int2half_rn(int((c[e / 4] >> (8 * (e % 4))) & 0xFF)), __low2half(sm), __high2half(sm));
    reinterpret_cast<uint4 *>(out)[g * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[g * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}

void udq_dequant_h(int fmt, const uint8_t * w, const uint8_t * rec, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t ng = int64_t(rows) * k / 16;
    const unsigned nbk = unsigned((ng + 255) / 256);
    switch (fmt) {
        case 8: udq_dequant_h_k<8><<<nbk, 256, 0, s>>>(w, rec, out, ng, k); break;
        case 9: udq_dequant_h_k<9><<<nbk, 256, 0, s>>>(w, rec, out, ng, k); break;
        case 10: udq_dequant_h_k<10><<<nbk, 256, 0, s>>>(w, rec, out, ng, k); break;
        case 11: udq_dequant_h_k<11><<<nbk, 256, 0, s>>>(w, rec, out, ng, k); break;
        case 12: udq_dequant_h_k<12><<<nbk, 256, 0, s>>>(w, rec, out, ng, k); break;
        case 17: udq_dequant_h_k<17><<<nbk, 256, 0, s>>>(w, rec, out, ng, k); break;
        default: throw std::invalid_argument("udq_dequant_h: unknown format");
    }
}
} // namespace tqllm_cuda
