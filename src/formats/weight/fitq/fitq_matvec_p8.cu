#include "fitq_matvec.cuh"

namespace tqllm::fitq {
namespace {

__device__ __forceinline__ uint4 load_x16(const int8_t * base, size_t off, bool vec16, bool vec4) {
    if (vec16) return __ldg(reinterpret_cast<const uint4 *>(base + off));
    if (vec4) {
        const auto * p = reinterpret_cast<const uint32_t *>(base + off);
        return make_uint4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
    }
    uint32_t w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const auto * b = reinterpret_cast<const uint8_t *>(base + off + size_t(4 * k));
        w[k] = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Coalesced plain8 dp4a GEMV for small batches (1..8 tokens):
// 1 warp per output row reads 512 contiguous bytes per iteration (uint4 x 32 lanes),
// saturating DRAM bandwidth instead of wasting half-cachelines across 8 rows.
// When FusedEpilogue is true (rot_out == 1, e.g. lm_head), scales and stores directly
// with zero intermediate accum buffer and zero epilogue launch.
template<int MaxTok, bool FusedEpilogue>
__global__ void __launch_bounds__(128) fitq_p8_gemv_k(Mat m, A8Act act, int tokens, int * accum, void * out, A8OutMode mode) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= m.rows) return;

    const int n16 = m.cols >> 4;
    const size_t x_stride = size_t(act_stride(m.cols));
    const auto * w_row = reinterpret_cast<const uint4 *>(static_cast<const char *>(m.p) + size_t(row) * m.cols);
    const bool x_vec16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0;
    const bool x_vec4 = (reinterpret_cast<uintptr_t>(act.q) & 3u) == 0;

    int acc[MaxTok] = {};
    for (int i = lane; i < n16; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const uint32_t w0 = wv.x ^ 0x80808080u;
        const uint32_t w1 = wv.y ^ 0x80808080u;
        const uint32_t w2 = wv.z ^ 0x80808080u;
        const uint32_t w3 = wv.w ^ 0x80808080u;
        #pragma unroll
        for (int t = 0; t < MaxTok; ++t) {
            if (MaxTok == 1 || t < tokens) {
                const uint4 xv = load_x16(act.q, size_t(t) * x_stride + size_t(i) * 16u, x_vec16, x_vec4);
                acc[t] = __dp4a(int(w0), int(xv.x), acc[t]);
                acc[t] = __dp4a(int(w1), int(xv.y), acc[t]);
                acc[t] = __dp4a(int(w2), int(xv.z), acc[t]);
                acc[t] = __dp4a(int(w3), int(xv.w), acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MaxTok; ++t) {
        if (MaxTok == 1 || t < tokens) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], off);
        }
    }

    if (lane == 0) {
        if constexpr (FusedEpilogue) {
            const float scale = __half2float(__ldg(static_cast<const __half *>(m.aux) + row));
            #pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (MaxTok == 1 || t < tokens) {
                    const float step = __fdiv_rn(__ldg(act.amax + t), 127.f);
                    const float val = __fmul_rn(__fmul_rn(float(acc[t]), step), scale);
                    const size_t idx = size_t(t) * m.rows + row;
                    switch (mode) {
                        case A8OutMode::F32:         static_cast<float *>(out)[idx] = val; break;
                        case A8OutMode::BF16:        static_cast<__nv_bfloat16 *>(out)[idx] = __float2bfloat16_rn(val); break;
                        case A8OutMode::BF16AsF32:   static_cast<float *>(out)[idx] = __bfloat162float(__float2bfloat16_rn(val)); break;
                        case A8OutMode::F16FromBf16: static_cast<__half *>(out)[idx] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(val))); break;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (MaxTok == 1 || t < tokens) accum[size_t(t) * m.rows + row] = acc[t];
            }
        }
    }
}

template<bool Fused>
void launch_p8_gemv(const Mat & m, A8Act act, int tokens, int * accum, void * out, A8OutMode mode, cudaStream_t s) {
    const dim3 grid((m.rows + 3) / 4);
    if (tokens == 1) fitq_p8_gemv_k<1, Fused><<<grid, 128, 0, s>>>(m, act, tokens, accum, out, mode);
    else if (tokens <= 4) fitq_p8_gemv_k<4, Fused><<<grid, 128, 0, s>>>(m, act, tokens, accum, out, mode);
    else fitq_p8_gemv_k<8, Fused><<<grid, 128, 0, s>>>(m, act, tokens, accum, out, mode);
    check_cuda(cudaGetLastError());
}

} // namespace

void p8_gemv(const Mat & m, A8Act act, int tokens, int * accum, void * out, A8OutMode mode, bool fused_epilogue, cudaStream_t s) {
    if (fused_epilogue) launch_p8_gemv<true>(m, act, tokens, accum, out, mode, s);
    else launch_p8_gemv<false>(m, act, tokens, accum, out, mode, s);
}

void mma_p8(const Mat & m, A8Act a, int n, int tile, int splits, int * out, cudaStream_t s) {
    launch_mma<7>(m, a, n, tile, splits, out, s);
}

} // namespace tqllm::fitq
