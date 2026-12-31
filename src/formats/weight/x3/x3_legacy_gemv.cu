// Legacy x3v / sq GEMV instantiations for X3 codecs (split from dispatch.cu per AGENTS.md rule 12).
#include "x3_dispatch_internal.cuh"
#include "codec_mul1.cuh"
#include "codec_testscalar.cuh"
#include "device_caps.hpp"
#include "debug.hpp"
#include "gemv_sq.cuh"
#include "gemv_x3v.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tqllm {
namespace x3 {
namespace {

bool x3_use_sq() {
    static const bool v = tqllm::debug_on("x3sq");
    return v;
}

int dispatch_num_sms() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0)
        throw std::runtime_error("x3: invalid or unsupported CUDA device");
    const int sm = tqllm::device_caps(dev).sm_count;
    return sm > 0 ? sm : 1;
}

template <class Codec, int MMODE, int CFG>
void x3v_launch(const float* A, const uint16_t* B, float* C, int size_m, int size_k, int size_n,
                const half* suh, half* a_had, const half* svh, cudaStream_t stream) {
    auto fn = x3v_gemv_kernel<Codec, true, MMODE, CFG>;
    const int block_dim = CFG == 0 ? 512 : 256;
    const int cols = CFG == 0 ? 32 : 64;
    int maxb = 1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, fn, block_dim, 0) != cudaSuccess) maxb = 1;
    int grid = std::min(size_n / cols, maxb * dispatch_num_sms());
    if (grid < 1) grid = 1;

    int* locks = nullptr;
    const int a_f32 = 1;
    void* args[] = {(void*) &A, (void*) &B, (void*) &C, (void*) &size_m, (void*) &size_k, (void*) &size_n,
                    (void*) &locks, (void*) &suh, (void*) &a_had, (void*) &svh, (void*) &a_f32};
    const cudaError_t err = cudaLaunchCooperativeKernel((const void*) fn, dim3(grid), dim3(block_dim), args, 0, stream);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("x3 x3v cooperative launch: ") + cudaGetErrorString(err));
}

inline int x3v_cfg(int size_m, int size_k, int size_n, int bits) {
    (void) size_k;
    (void) bits;
    if (size_m > X3V_MAX_M) return -1;
    if (size_n % 128) return -1;
    return size_n <= 8192 ? 0 : 1;
}

template <class Codec>
void codec_gemv(const float* A, const uint16_t* B, float* C, int size_m, int size_k, int size_n,
                const half* suh, half* a_had, const half* svh, int* locks, cudaStream_t stream) {
    if (size_m == 1) {
        if constexpr (Codec::supports_sq)
            if (x3_use_sq() || !Codec::supports_gemv_x3v) {
                launch_sq<Codec, true>(A, B, C, size_k, size_n, suh, svh, locks, stream);
                return;
            }
    }
    if constexpr (!Codec::supports_gemv_x3v) {
        throw std::runtime_error("x3: this codec has no gemv for a batch > 1");
    } else {
        const int cfg = x3v_cfg(size_m, size_k, size_n, Codec::bits);
        if (cfg < 0) throw std::runtime_error("x3: no gemv config for this shape");
        if (cfg == 0) x3v_launch<Codec, 1, 0>(A, B, C, size_m, size_k, size_n, suh, a_had, svh, stream);
        else          x3v_launch<Codec, 1, 1>(A, B, C, size_m, size_k, size_n, suh, a_had, svh, stream);
    }
}

template <class Codec>
size_t codec_ws_bytes(int size_k, int size_n) {
    if constexpr (Codec::supports_sq) return sq_workspace_bytes(size_k, size_n);
    else { (void) size_k; (void) size_n; return 0; }
}

}  // namespace

template <int KH>
void x3_mul1_gemv(const float* A, const uint16_t* B, float* C, int size_m, int size_k, int size_n,
                  const half* suh, half* a_had, const half* svh, int* locks, cudaStream_t stream) {
    codec_gemv<Mul1Codec<KH>>(A, B, C, size_m, size_k, size_n, suh, a_had, svh, locks, stream);
}

template <int KH>
size_t x3_mul1_ws_bytes(int size_k, int size_n) {
    return codec_ws_bytes<Mul1Codec<KH>>(size_k, size_n);
}

void x3_testscalar_gemv(const float* A, const uint16_t* B, float* C, int size_m, int size_k, int size_n,
                        const half* suh, half* a_had, const half* svh, int* locks, cudaStream_t stream) {
    codec_gemv<TestScalarCodec>(A, B, C, size_m, size_k, size_n, suh, a_had, svh, locks, stream);
}

size_t x3_testscalar_ws_bytes(int size_k, int size_n) {
    return codec_ws_bytes<TestScalarCodec>(size_k, size_n);
}

#define INST_LEGACY(KH)                                                                                      \
    template void x3_mul1_gemv<KH>(const float*, const uint16_t*, float*, int, int, int, const half*, half*, \
                                   const half*, int*, cudaStream_t);                                         \
    template size_t x3_mul1_ws_bytes<KH>(int, int);

INST_LEGACY(2)
INST_LEGACY(3)
INST_LEGACY(4)
INST_LEGACY(5)
INST_LEGACY(6)
INST_LEGACY(7)
INST_LEGACY(8)
INST_LEGACY(10)
INST_LEGACY(12)
INST_LEGACY(16)

#undef INST_LEGACY

}  // namespace x3
}  // namespace tqllm
