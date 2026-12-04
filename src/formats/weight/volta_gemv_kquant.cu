// SIMT decode matvec for the K-quant family in the device layouts of q4.cpp / i8h.cpp (volta_gemv.hpp): codes as bytes into
// dp4a against the int8 activations, the block's scales applied once per 16 / 32 weights in FP32.
#include "volta_iq_formats.cuh"
#include "volta_kq_formats.cuh"
#include "quant_kernels.cuh"

#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace tqllm_cuda::volta {
namespace {

template <class OUT>
void kq_dispatch(int fmt, const uint8_t * w, const void * aux, const __half * x, OUT * y, int rows, int k, int ncols,
                 cudaStream_t s, int ldy, const uint32_t * rid) {
    if constexpr (std::is_same_v<OUT, float>) {
        if (fmt == 15 && k % 64 == 0 && !rid) {
            i8h_matvec_fast_ld(reinterpret_cast<const int8_t *>(w), static_cast<const __half *>(aux), x, y, rows, k, ncols, s, ldy);
            return;
        }
    }
    const Args a{w, aux, rows, k, ldy, rid};
    if (fmt != 15 && fmt != 14 && k % 256) throw std::invalid_argument("volta kq_gemv: k must be a multiple of 256");
    switch (fmt) {
        case 0: launch<U4h>(a, x, y, ncols, s); break;
        case 1: launch<K4>(a, x, y, ncols, s); break;
        case 2: launch<K3>(a, x, y, ncols, s); break;
        case 6: launch<K5>(a, x, y, ncols, s); break;
        case 7: launch<K6>(a, x, y, ncols, s); break;
        case 15: launch<I8h>(a, x, y, ncols, s); break;
        case 4: launch<Iq3s>(a, x, y, ncols, s); break;
        case 5: launch<Iq3x>(a, x, y, ncols, s); break;
        case 10: launch<Iq2s>(a, x, y, ncols, s); break;
        case 13: launch<Iq4x>(a, x, y, ncols, s); break;
        case 14: launch<Iq4l>(a, x, y, ncols, s); break;
        default: throw std::invalid_argument("volta kq_gemv: no SIMT kernel for u4h-family format " + std::to_string(fmt));
    }
}
}  // namespace

bool kq_supported(int fmt) {
    return fmt == 0 || fmt == 1 || fmt == 2 || fmt == 4 || fmt == 5 || fmt == 6 || fmt == 7 || fmt == 10 || fmt == 13 || fmt == 14 || fmt == 15;
}
void kq_gemv(int fmt, const uint8_t * w, const void * aux, const __half * x, float * y, int rows, int k, int ncols,
             cudaStream_t s, int ldy, const uint32_t * rid) {
    kq_dispatch(fmt, w, aux, x, y, rows, k, ncols, s, ldy, rid);
}
void kq_gemv(int fmt, const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y, int rows, int k, int ncols,
             cudaStream_t s, int ldy, const uint32_t * rid) {
    kq_dispatch(fmt, w, aux, x, y, rows, k, ncols, s, ldy, rid);
}

}  // namespace tqllm_cuda::volta
