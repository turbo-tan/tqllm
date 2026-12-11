#include "fitq.hpp"
#include "fitq_codes.cuh"
#include "gguf.hpp"

#include <cublasLt.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

namespace tqllm::fitq {
namespace {

template<int Code>
__global__ void __launch_bounds__(256) fitq_dequant_s8_k(Mat m, int8_t * __restrict__ dst) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t nt = uint32_t(m.rows) >> 4;
    const uint32_t kt = uint32_t(m.cols) >> 4;

    const uint32_t rt = blockIdx.x * 4u + (warp & 3u);
    const uint32_t kti = blockIdx.y * 2u + (warp >> 2);
    const uint32_t srt = rt < nt ? rt : 0u;
    const uint32_t skt = kti < kt ? kti : 0u;

    const WarpTileDecoder<Code> dec(lane);
    const uint32_t * tile = static_cast<const uint32_t *>(m.p) + (size_t(skt) * nt + srt) * fitq_tile_words(Code);
    uint32_t q_lo, q_hi;
    dec.template decode_tile<true>(tile, lane, q_lo, q_hi);

    if (rt < nt && kti < kt) {
        auto * out32 = reinterpret_cast<uint32_t *>(dst);
        const size_t row_words = size_t(m.cols) >> 2;
        const size_t col_word = (size_t(kti) << 2) + t;
        out32[(size_t(rt) * 16u + g) * row_words + col_word] = q_lo;
        out32[(size_t(rt) * 16u + g + 8u) * row_words + col_word] = q_hi;
    }
}

__global__ void __launch_bounds__(256) fitq_xor80_u4_k(const uint4 * __restrict__ src, uint4 * __restrict__ dst, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    uint4 v = __ldg(src + i);
    v.x ^= 0x80808080u;
    v.y ^= 0x80808080u;
    v.z ^= 0x80808080u;
    v.w ^= 0x80808080u;
    dst[i] = v;
}

__global__ void __launch_bounds__(256) fitq_xor80_u1_k(const uint8_t * __restrict__ src, int8_t * __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = int8_t(__ldg(src + i) ^ 0x80u);
}

struct LtCache {
    std::mutex mu;
    std::map<int, cublasLtHandle_t> handles;
    std::map<std::tuple<int, int, int, int, int>, cublasLtMatmulAlgo_t> algos;
};

LtCache & lt_cache() {
    static LtCache * c = new LtCache();
    return *c;
}

} // namespace

void dequant_s8(const Mat & m, int8_t * dst, cudaStream_t s) {
    const uint32_t code = m.type - GGML_FITQ_T2;
    if (code == 7u) {
        const size_t total = size_t(m.rows) * size_t(m.cols);
        if ((total & 15u) == 0 && (reinterpret_cast<uintptr_t>(m.p) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
            const size_t n4 = total >> 4;
            fitq_xor80_u4_k<<<unsigned((n4 + 255) / 256), 256, 0, s>>>(
                static_cast<const uint4 *>(m.p), reinterpret_cast<uint4 *>(dst), n4);
        } else {
            fitq_xor80_u1_k<<<unsigned((total + 255) / 256), 256, 0, s>>>(
                static_cast<const uint8_t *>(m.p), dst, total);
        }
        check_cuda(cudaGetLastError());
        return;
    }
    const dim3 grid((unsigned(m.rows >> 4) + 3u) / 4u, (unsigned(m.cols >> 4) + 1u) / 2u);
    switch (code) {
        case 0: fitq_dequant_s8_k<0><<<grid, 256, 0, s>>>(m, dst); break;
        case 1: fitq_dequant_s8_k<1><<<grid, 256, 0, s>>>(m, dst); break;
        case 2: fitq_dequant_s8_k<2><<<grid, 256, 0, s>>>(m, dst); break;
        case 3: fitq_dequant_s8_k<3><<<grid, 256, 0, s>>>(m, dst); break;
        case 4: fitq_dequant_s8_k<4><<<grid, 256, 0, s>>>(m, dst); break;
        case 5: fitq_dequant_s8_k<5><<<grid, 256, 0, s>>>(m, dst); break;
        case 6: fitq_dequant_s8_k<6><<<grid, 256, 0, s>>>(m, dst); break;
        default: throw std::runtime_error("FITQ: invalid code for int8 dequant");
    }
    check_cuda(cudaGetLastError());
}

bool gemm_i8_cublas(const int8_t * w8, const int8_t * xq, int rows, int cols, int ldx, int tokens,
                    int * accum, void * ws, size_t ws_bytes, cudaStream_t s) {
    if ((rows & 3) || (cols & 3) || (ldx & 3)) return false;
    if ((reinterpret_cast<uintptr_t>(w8) & 15u) || (reinterpret_cast<uintptr_t>(xq) & 15u) ||
        (reinterpret_cast<uintptr_t>(accum) & 15u) || (ws && (reinterpret_cast<uintptr_t>(ws) & 255u))) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;

    cublasLtHandle_t lt = nullptr;
    {
        auto & c = lt_cache();
        std::lock_guard<std::mutex> lk(c.mu);
        auto it = c.handles.find(dev);
        if (it == c.handles.end()) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(s, &cap);
            if (cap != cudaStreamCaptureStatusNone) return false;
            if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return false;
            c.handles.emplace(dev, lt);
        } else {
            lt = it->second;
        }
    }

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    auto cleanup = [&] {
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
    };
    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&la, CUDA_R_8I, cols, rows, cols) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I, cols, tokens, ldx) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32I, rows, tokens, rows) != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }

    cublasLtMatmulAlgo_t algo{};
    bool have_algo = false;
    const auto key = std::make_tuple(dev, rows, cols, tokens, ldx);
    {
        auto & c = lt_cache();
        std::lock_guard<std::mutex> lk(c.mu);
        auto it = c.algos.find(key);
        if (it != c.algos.end()) {
            algo = it->second;
            have_algo = true;
        }
    }
    if (!have_algo) {
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return false;
        }
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t h[1]{};
        int nh = 0;
        const auto hr = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, h, &nh);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hr != CUBLAS_STATUS_SUCCESS || nh == 0) {
            cleanup();
            return false;
        }
        algo = h[0].algo;
        auto & c = lt_cache();
        std::lock_guard<std::mutex> lk(c.mu);
        if (c.algos.size() >= 1024) c.algos.clear();
        c.algos.emplace(key, algo);
    }

    const int32_t alpha = 1, beta = 0;
    const auto rc = cublasLtMatmul(lt, op, &alpha, w8, la, xq, lb, &beta, accum, lc, accum, lc,
                                   &algo, ws, ws_bytes, s);
    cleanup();
    return rc == CUBLAS_STATUS_SUCCESS;
}

} // namespace tqllm::fitq
