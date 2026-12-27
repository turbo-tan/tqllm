#include "dev_alloc.cuh"
#include "fp8_gemm.cuh"
#include "mxfp8_quant.cuh"

#include <cuda_fp8.h>

#include <stdexcept>
#include <string>

namespace tqllm_cuda {
namespace {
constexpr float kE4M3Max = kMxfp8E4M3Max;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("fp8 gemm: ") + what + ": " + cudaGetErrorString(e));
}
void cl(cublasStatus_t e, const char * what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("fp8 gemm: ") + what + ": cublas status " + std::to_string(int(e)));
}

__global__ void __launch_bounds__(256) quant_rows_k(const __half * in, int cols, int ld_in, uint8_t * out, float * scale) {
    const int r = blockIdx.x;
    const __half * row = in + size_t(r) * ld_in;
    float m = 0.f;
    for (int c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, fabsf(__half2float(row[c])));
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    const float sc = red[0] > 0.f ? red[0] / kE4M3Max : 1.f, inv = 1.f / sc;
    if (threadIdx.x == 0) scale[r] = sc;
    uint8_t * o = out + size_t(r) * cols;
    for (int c = threadIdx.x; c < cols; c += 256) {
        const __nv_fp8_e4m3 q(__half2float(row[c]) * inv);
        o[c] = q.__x;
    }
}

__global__ void scale_out_k(__half * y, int ldo, int nrows, int ncols, const float * sw, const float * sx, float mul) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (n >= nrows || m >= ncols) return;
    __half & v = y[size_t(m) * ldo + n];
    v = __float2half(__half2float(v) * sw[n] * sx[m] * mul);
}
__global__ void h_to_bf16_scaled_k(const __half * c, __nv_bfloat16 * out, int ldo, const float * sw, const float * sx, float mul) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (n >= ldo) return;
    const size_t i = size_t(m) * ldo + n;
    out[i] = __float2bfloat16(__half2float(c[i]) * sw[n] * sx[m] * mul);
}

__global__ void fill_float_k(float * dst, int n, float v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = v;
}

// Quantize row-major FP16 [rows, cols] (stride ld_in, cols % 32 == 0) to FP8 E4M3 + 128x4 swizzled UE8M0 scales.
// Grid: ((r_pad / 2), (kb_pad / 4)), 256 threads (8 warps = 2 rows x 4 k-blocks). Tail rows/k-blocks write scale 127 (1.0).
__global__ void __launch_bounds__(256) quant_mxfp8_k(const __half * in, int rows, int cols, int ld_in,
                                                     uint8_t * out, uint8_t * scale_swiz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = int(blockIdx.x) * 2 + (warp_id >> 2);
    const int kb = int(blockIdx.y) * 4 + (warp_id & 3);
    const int k_blocks = cols >> 5;
    const int k_tiles = (k_blocks + 3) >> 2;
    if (r >= rows || kb >= k_blocks) {
        if (lane == 0) scale_swiz[mxfp8_swiz_idx(r, kb, k_tiles)] = 127;
        return;
    }
    const float v = __half2float(in[size_t(r) * ld_in + kb * 32 + lane]);
    float amax = fabsf(v);
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    uint8_t sc_u8 = 127;
    float inv = 1.f;
    mxfp8_ue8m0_from_amax(amax, sc_u8, inv);
    const __nv_fp8_e4m3 q(v * inv);
    out[size_t(r) * cols + kb * 32 + lane] = q.__x;
    if (lane == 0) scale_swiz[mxfp8_swiz_idx(r, kb, k_tiles)] = sc_u8;
}

// Vectorized 4-elems/thread MXFP8 quantization: 8 threads/k-block, 1 warp/row, 8 rows x 4 k-blocks per CTA.
__global__ void __launch_bounds__(256) quant_mxfp8_vec4_k(const __half * __restrict__ in, int rows, int cols, int ld_in,
                                                          uint8_t * __restrict__ out, uint8_t * __restrict__ scale_swiz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = int(blockIdx.x) * 8 + warp_id;
    const int kb = int(blockIdx.y) * 4 + (lane >> 3);
    const int lane8 = lane & 7;
    const int k_blocks = cols >> 5;
    const int k_tiles = (k_blocks + 3) >> 2;
    if (r >= rows || kb >= k_blocks) {
        if (lane8 == 0) scale_swiz[mxfp8_swiz_idx(r, kb, k_tiles)] = 127;
        return;
    }
    const uint2 p = *reinterpret_cast<const uint2 *>(in + size_t(r) * ld_in + kb * 32 + (lane8 << 2));
    const __half * hp = reinterpret_cast<const __half *>(&p);
    mxfp8_quant_vec4_store(__half2float(hp[0]), __half2float(hp[1]), __half2float(hp[2]), __half2float(hp[3]),
                           r, kb, k_tiles, cols, lane8, out, scale_swiz);
}

void launch_quant_mxfp8(const __half * in, int rows, int cols, int ld_in, uint8_t * out, uint8_t * scale_swiz, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    const int r_pad = ((rows + 127) / 128) * 128;
    const int kb_pad = (((cols / 32) + 3) / 4) * 4;
    if ((ld_in & 3) == 0 && (cols & 31) == 0 &&
        (reinterpret_cast<uintptr_t>(in) & 7) == 0 && (reinterpret_cast<uintptr_t>(out) & 3) == 0) {
        quant_mxfp8_vec4_k<<<dim3(r_pad / 8, kb_pad / 4), 256, 0, s>>>(in, rows, cols, ld_in, out, scale_swiz);
        return;
    }
    quant_mxfp8_k<<<dim3(r_pad / 2, kb_pad / 4), 256, 0, s>>>(in, rows, cols, ld_in, out, scale_swiz);
}

__device__ __forceinline__ uint32_t load_packed_u32(const uint8_t * p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return __ldg(reinterpret_cast<const uint32_t *>(p));
    return uint32_t(__ldg(p)) | (uint32_t(__ldg(p + 1)) << 8) |
           (uint32_t(__ldg(p + 2)) << 16) | (uint32_t(__ldg(p + 3)) << 24);
}

__global__ void __launch_bounds__(256) mxfp8_unpack_swiz_k(const uint8_t * __restrict__ packed_w, int rows, int cols,
                                                           uint8_t * __restrict__ w8, uint8_t * __restrict__ scale_swiz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = int(blockIdx.x) * 8 + warp_id;
    const int kb = int(blockIdx.y) * 4 + (lane >> 3);
    const int lane8 = lane & 7;
    const int k_blocks = cols >> 5;
    const int k_tiles = (k_blocks + 3) >> 2;
    if (r >= rows || kb >= k_blocks) {
        if (lane8 == 0) scale_swiz[mxfp8_swiz_idx(r, kb, k_tiles)] = 127;
        return;
    }
    const uint8_t * wr = packed_w + size_t(r) * size_t(cols + k_blocks);
    *reinterpret_cast<uint32_t *>(w8 + size_t(r) * size_t(cols) + size_t(kb) * 32u + size_t(lane8 << 2)) =
        load_packed_u32(wr + size_t(kb) * 32u + size_t(lane8 << 2));
    if (lane8 == 0) scale_swiz[mxfp8_swiz_idx(r, kb, k_tiles)] = __ldg(wr + size_t(cols) + size_t(kb));
}
}  // namespace

void fp8_h_to_bf16_scaled(const __half * c, __nv_bfloat16 * out, int ntok, int ldo, const float * sw, const float * sx,
                          float mul, cudaStream_t s) {
    if (ntok <= 0 || ldo <= 0) return;
    h_to_bf16_scaled_k<<<dim3((ldo + 255) / 256, ntok), 256, 0, s>>>(c, out, ldo, sw, sx, mul);
}

void fp8_quant_rows(const __half * in, int rows, int cols, int ld_in, uint8_t * out, float * scale, cudaStream_t s) {
    if (rows <= 0) return;
    quant_rows_k<<<rows, 256, 0, s>>>(in, cols, ld_in, out, scale);
}

void fp8_scale_out(__half * y, int ldo, int nrows, int ncols, const float * sw, const float * sx, float mul, cudaStream_t s) {
    if (nrows <= 0 || ncols <= 0) return;
    scale_out_k<<<dim3((nrows + 255) / 256, ncols), 256, 0, s>>>(y, ldo, nrows, ncols, sw, sx, mul);
}

bool Fp8Gemm::supported() {
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev);
    return ma * 10 + mi >= 89;
}

bool Fp8Gemm::mxfp8_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    int dev = 0, ma = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev);
    return ma >= 12;
#else
    return false;
#endif
}

size_t Fp8Gemm::mxfp8_scale_bytes(int rows, int k) {
    const size_t r_pad = size_t((rows + 127) / 128) * 128;
    const size_t kb_pad = size_t(((k / 32) + 3) / 4) * 4;
    return r_pad * kb_pad;
}

bool Fp8Gemm::default_on() {
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev);
    // GB10 measured 2026-10-09: +40 % prefill but KLD 0.010-0.014 vs FP16 prefill (TQ_S / TQ_XS, PPL +2.7 %) and a wrong
    // 16K answer - quality first: opt-in everywhere (--prefill-fp8 on) until a finer-scaled FP8 passes that gate
    return (void)ma, (void)mi, false;
}

void Fp8Gemm::init(size_t max_w, size_t max_x, int max_rows, int max_tok, size_t resident_bytes, size_t ws_bytes) {
    res_budget_ = resident_bytes;
    ws_bytes_ = ws_bytes;
    mxfp8_ = mxfp8_supported();
    cl(cublasLtCreate(&lt_), "create");
    ck(tqllm_cuda::dev_malloc(&w8_, max_w), "w8");
    w8_cap_ = max_w;
    ck(tqllm_cuda::dev_malloc(&x8_, max_x), "x8");
    x8_cap_ = x8_init_ = max_x;
    ck(tqllm_cuda::dev_malloc(&sw_, size_t(max_rows) * 4), "sw");
    sw_bytes_ = size_t(max_rows) * 4;
    ck(tqllm_cuda::dev_malloc(&sx_, size_t(max_tok) * 4), "sx");
    sx_bytes_ = size_t(max_tok) * 4;
    if (mxfp8_) {
        const size_t req_sw = max_w / 32 + size_t(max_rows) * 4 + 262144;
        const size_t req_sx = max_x / 32 + size_t(max_tok) * 4 + 262144;
        ck(tqllm_cuda::dev_malloc(&mx_sw_, req_sw), "mx_sw");
        mx_sw_cap_ = req_sw;
        ck(tqllm_cuda::dev_malloc(&mx_sx_, req_sx), "mx_sx");
        mx_sx_cap_ = mx_sx_init_ = req_sx;
        // Keep sw_ / sx_ at 1/448 so legacy callers invoking fp8_h_to_bf16_scaled(..., kMul) multiply by 1.0
        const float unit = 1.f / kE4M3Max;
        if (max_rows > 0) fill_float_k<<<(max_rows + 255) / 256, 256>>>(sw_, max_rows, unit);
        if (max_tok > 0) fill_float_k<<<(max_tok + 255) / 256, 256>>>(sx_, max_tok, unit);
    }
    ck(tqllm_cuda::dev_malloc(&ws_, ws_bytes_), "workspace");
}

size_t Fp8Gemm::evict_res_to(size_t budget) {
    res_budget_ = budget;
    if (res_used_ <= res_budget_ || res_.empty()) return 0;
    ck(cudaDeviceSynchronize(), "evict res sync");
    size_t freed = 0;
    for (auto it = res_.begin(); it != res_.end() && res_used_ > res_budget_;) {
        Resident & r = it->second;
        if (r.w8) tqllm_cuda::dev_free(r.w8);
        if (r.sw) tqllm_cuda::dev_free(r.sw);
        if (r.mx_sw) tqllm_cuda::dev_free(r.mx_sw);
        res_used_ -= r.bytes;
        freed += r.bytes;
        it = res_.erase(it);
    }
    return freed;
}

bool Fp8Gemm::needs_shrink(size_t max_w, size_t max_x, int max_rows, int max_tok, size_t ws_bytes) const {
    const size_t target_mx_sw = mxfp8_ ? max_w / 32 + size_t(max_rows) * 4 + 262144 : 0;
    const size_t target_mx_sx = mxfp8_ ? max_x / 32 + size_t(max_tok) * 4 + 262144 : 0;
    return (w8_ && w8_cap_ > max_w) || (x8_ && (x8_cap_ > max_x || x8_init_ > max_x)) ||
           (mxfp8_ && ((mx_sw_ && mx_sw_cap_ > target_mx_sw) ||
                       (mx_sx_ && (mx_sx_cap_ > target_mx_sx || mx_sx_init_ > target_mx_sx)))) ||
           (ws_ && ws_bytes_ > ws_bytes);
}

size_t Fp8Gemm::shrink_to(size_t max_w, size_t max_x, int max_rows, int max_tok, size_t resident_bytes, size_t ws_bytes) {
    size_t freed = evict_res_to(resident_bytes);
    if (!needs_shrink(max_w, max_x, max_rows, max_tok, ws_bytes)) return freed;
    ck(cudaDeviceSynchronize(), "fp8 shrink sync");
    auto shrink_u8 = [&](uint8_t *& p, size_t & cap, size_t target, const char * tag) {
        if (!p || cap <= target) return;
        const size_t old = cap;
        tqllm_cuda::dev_free(p); p = nullptr; cap = 0;
        ck(tqllm_cuda::dev_malloc(&p, target), tag);
        cap = target;
        freed += old - target;
    };
    shrink_u8(w8_, w8_cap_, max_w, "w8 shrink");
    if (x8_init_ > max_x) x8_init_ = max_x;
    shrink_u8(x8_, x8_cap_, max_x, "x8 shrink");
    if (mxfp8_) {
        const size_t target_mx_sw = max_w / 32 + size_t(max_rows) * 4 + 262144;
        const size_t target_mx_sx = max_x / 32 + size_t(max_tok) * 4 + 262144;
        shrink_u8(mx_sw_, mx_sw_cap_, target_mx_sw, "mx_sw shrink");
        if (mx_sx_init_ > target_mx_sx) mx_sx_init_ = target_mx_sx;
        shrink_u8(mx_sx_, mx_sx_cap_, target_mx_sx, "mx_sx shrink");
    }
    if (ws_ && ws_bytes_ > ws_bytes) {
        const size_t old = ws_bytes_;
        tqllm_cuda::dev_free(ws_); ws_ = nullptr; ws_bytes_ = 0;
        ck(tqllm_cuda::dev_malloc(&ws_, ws_bytes), "ws shrink");
        ws_bytes_ = ws_bytes;
        algos_.clear();
        freed += old - ws_bytes;
    }
    return freed;
}

Fp8Gemm::~Fp8Gemm() {
    for (auto & [k, r] : res_) {
        if (r.w8) tqllm_cuda::dev_free(r.w8);
        if (r.sw) tqllm_cuda::dev_free(r.sw);
        if (r.mx_sw) tqllm_cuda::dev_free(r.mx_sw);
    }
    for (void * p : {static_cast<void *>(w8_), static_cast<void *>(x8_), static_cast<void *>(sw_), static_cast<void *>(sx_),
                     static_cast<void *>(mx_sw_), static_cast<void *>(mx_sx_), ws_})
        if (p) tqllm_cuda::dev_free(p);
    if (lt_) cublasLtDestroy(lt_);
}

cublasLtMatmulAlgo_t Fp8Gemm::pick_algo(cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                                         cublasLtMatrixLayout_t lc, int rows, int k, int tok, int ldo, int out_type,
                                         const uint8_t * w8, void * y, float a0, const char * tag, cudaStream_t s) {
    const auto key = std::make_tuple(rows, k, tok, ldo, out_type);
    if (auto it = algos_.find(key); it != algos_.end()) return it->second;
    const int tok_b = ((tok + 63) / 64) * 64;
    if (tok != tok_b) {
        const auto bkey = std::make_tuple(rows, k, tok_b, ldo, out_type);
        if (auto bit = algos_.find(bkey); bit != algos_.end()) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(lt_, op, la, lb, lc, lc, &bit->second, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes_) {
                return algos_.emplace(key, bit->second).first->second;
            }
        }
    }
    cublasLtMatmulPreference_t pref;
    cl(cublasLtMatmulPreferenceCreate(&pref), "pref");
    cl(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_)), "pref ws");
    cublasLtMatmulHeuristicResult_t h[8]{};
    int nh = 0;
    cl(cublasLtMatmulAlgoGetHeuristic(lt_, op, la, lb, lc, lc, pref, 8, h, &nh), tag);
    cublasLtMatmulPreferenceDestroy(pref);
    if (!nh) throw std::runtime_error("fp8 gemm: no cuBLASLt algorithm for this shape");
    int best = 0;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cap);
    if (nh > 1 && cap == cudaStreamCaptureStatusNone && (tok % 64 == 0 || tok >= 512)) {
        const float b0 = 0.f;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float best_ms = 1e30f;
        for (int i = 0; i < nh; ++i) {
            if (cublasLtMatmul(lt_, op, &a0, w8, la, x8_, lb, &b0, y, lc, y, lc, &h[i].algo, ws_, ws_bytes_, s) != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(e0, s);
            const bool ok = cublasLtMatmul(lt_, op, &a0, w8, la, x8_, lb, &b0, y, lc, y, lc, &h[i].algo, ws_, ws_bytes_, s) == CUBLAS_STATUS_SUCCESS;
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ok && ms < best_ms) best_ms = ms, best = i;
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    return algos_.emplace(key, h[best].algo).first->second;
}

void Fp8Gemm::matmul(const uint8_t * w8, int rows, int k, int tok, __half * y, int ldo, cudaStream_t s) {
    cublasLtMatmulDesc_t op;
    cl(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
    cublasLtMatrixLayout_t la, lb, lc;
    cl(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, rows, k), "la");
    cl(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, tok, k), "lb");
    cl(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, rows, tok, ldo), "lc");
    const auto algo = pick_algo(op, la, lb, lc, rows, k, tok, ldo, int(CUDA_R_16F), w8, y, 1.f / (kE4M3Max * kE4M3Max), "heuristic", s);
    const float alpha = 1.f / (kE4M3Max * kE4M3Max), beta = 0.f;
    const std::string shape = "matmul rows " + std::to_string(rows) + " k " + std::to_string(k) + " tok " + std::to_string(tok) +
                              " ldo " + std::to_string(ldo) + " y%16 " + std::to_string(reinterpret_cast<uintptr_t>(y) % 16);
    cl(cublasLtMatmul(lt_, op, &alpha, w8, la, x8_, lb, &beta, y, lc, y, lc, &algo, ws_, ws_bytes_, s), shape.c_str());
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(op);
}

void Fp8Gemm::matmul_mxfp8(const uint8_t * w8, const uint8_t * mx_sw, int rows, int k, int tok, void * y, int ldo,
                           cudaDataType_t out_type, cudaStream_t s) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    cublasLtMatmulDesc_t op;
    cl(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "mxfp8 desc");
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "mxfp8 transa");
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "mxfp8 transb");
    const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)), "mxfp8 a scale mode");
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)), "mxfp8 b scale mode");
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &mx_sw, sizeof(mx_sw)), "mxfp8 a scale ptr");
    const uint8_t * mx_sx = mx_sx_;
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &mx_sx, sizeof(mx_sx)), "mxfp8 b scale ptr");
    cublasLtMatrixLayout_t la, lb, lc;
    cl(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, rows, k), "mxfp8 la");
    cl(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, tok, k), "mxfp8 lb");
    cl(cublasLtMatrixLayoutCreate(&lc, out_type, rows, tok, ldo), "mxfp8 lc");
    const auto algo = pick_algo(op, la, lb, lc, rows, k, tok, ldo, int(out_type), w8, y, 1.f, "mxfp8 heuristic", s);
    const float alpha = 1.f, beta = 0.f;
    const std::string shape = "mxfp8 matmul rows " + std::to_string(rows) + " k " + std::to_string(k) + " tok " + std::to_string(tok) +
                              " ldo " + std::to_string(ldo) + " y%16 " + std::to_string(reinterpret_cast<uintptr_t>(y) % 16);
    cl(cublasLtMatmul(lt_, op, &alpha, w8, la, x8_, lb, &beta, y, lc, y, lc, &algo, ws_, ws_bytes_, s), shape.c_str());
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(op);
#else
    (void)w8; (void)mx_sw; (void)rows; (void)k; (void)tok; (void)y; (void)ldo; (void)out_type; (void)s;
    throw std::runtime_error("fp8 gemm: MXFP8 requires CUDA 12.8+");
#endif
}

void Fp8Gemm::ensure_mxfp8_w(const void * key, const __half * w, int rows, int k, cudaStream_t s,
                             const uint8_t *& w8_out, const uint8_t *& mx_sw_out) {
    const size_t sbytes = mxfp8_scale_bytes(rows, k);
    auto it = res_.find(key);
    if (it == res_.end()) {
        if (!w) throw std::invalid_argument("fp8 gemm: weights neither resident nor given");
        if (key && res_used_ + size_t(rows) * k + sbytes <= res_budget_) {
            Resident r{};
            ck(tqllm_cuda::dev_malloc(&r.w8, size_t(rows) * k), "resident w8");
            try { ck(tqllm_cuda::dev_malloc(&r.mx_sw, sbytes), "resident mx_sw"); }
            catch (...) { tqllm_cuda::dev_free(r.w8); throw; }
            r.bytes = size_t(rows) * k + sbytes;
            launch_quant_mxfp8(w, rows, k, k, r.w8, r.mx_sw, s);
            res_used_ += r.bytes;
            it = res_.emplace(key, r).first;
        }
    }
    if (it != res_.end()) {
        w8_out = it->second.w8;
        mx_sw_out = it->second.mx_sw;
        return;
    }
    const size_t wbytes = size_t(rows) * k;
    if (wbytes > w8_cap_) {
        if (w8_) { tqllm_cuda::dev_free(w8_); w8_ = nullptr; w8_cap_ = 0; }
        ck(tqllm_cuda::dev_malloc(&w8_, wbytes), "w8 grow");
        w8_cap_ = wbytes;
    }
    if (sbytes > mx_sw_cap_) {
        if (mx_sw_) { tqllm_cuda::dev_free(mx_sw_); mx_sw_ = nullptr; mx_sw_cap_ = 0; }
        ck(tqllm_cuda::dev_malloc(&mx_sw_, sbytes), "mx_sw grow");
        mx_sw_cap_ = sbytes;
    }
    launch_quant_mxfp8(w, rows, k, k, w8_, mx_sw_, s);
    w8_out = w8_;
    mx_sw_out = mx_sw_;
}

size_t Fp8Gemm::shrink_x() {
    size_t freed = 0;
    if (x8_cap_ > x8_init_ || (mxfp8_ && mx_sx_cap_ > mx_sx_init_)) ck(cudaDeviceSynchronize(), "shrink sync");
    if (x8_cap_ > x8_init_) {
        const size_t old = x8_cap_;
        tqllm_cuda::dev_free(x8_); x8_ = nullptr; x8_cap_ = 0;
        ck(tqllm_cuda::dev_malloc(&x8_, x8_init_), "x8 shrink");
        x8_cap_ = x8_init_; freed += old - x8_init_;
    }
    if (mxfp8_ && mx_sx_cap_ > mx_sx_init_) {
        const size_t old = mx_sx_cap_;
        tqllm_cuda::dev_free(mx_sx_); mx_sx_ = nullptr; mx_sx_cap_ = 0;
        ck(tqllm_cuda::dev_malloc(&mx_sx_, mx_sx_init_), "mx_sx shrink");
        mx_sx_cap_ = mx_sx_init_; freed += old - mx_sx_init_;
    }
    return freed;
}

bool Fp8Gemm::prepare_prequant_x(int tok, int k, uint8_t ** out_x8, uint8_t ** out_sx) {
    if (!mxfp8_ || (k % 32) != 0 || tok <= 0) return false;
    const size_t xbytes = size_t(tok) * k;
    if (xbytes > x8_cap_) {
        if (x8_) { tqllm_cuda::dev_free(x8_); x8_ = nullptr; x8_cap_ = 0; }
        ck(tqllm_cuda::dev_malloc(&x8_, xbytes), "x8 grow");
        x8_cap_ = xbytes;
    }
    const size_t sbytes = mxfp8_scale_bytes(tok, k);
    if (sbytes > mx_sx_cap_) {
        if (mx_sx_) { tqllm_cuda::dev_free(mx_sx_); mx_sx_ = nullptr; mx_sx_cap_ = 0; }
        ck(tqllm_cuda::dev_malloc(&mx_sx_, sbytes), "mx_sx grow");
        mx_sx_cap_ = sbytes;
    }
    *out_x8 = x8_;
    *out_sx = mx_sx_;
    return true;
}

void Fp8Gemm::quant_x(const __half * x, int ldx, int tok, int k, cudaStream_t s) {
    if (mxfp8_) {
        if (k % 32) throw std::invalid_argument("fp8 gemm: MXFP8 requires k to be a multiple of 32");
        uint8_t * unused_x8 = nullptr, * unused_sx = nullptr;
        prepare_prequant_x(tok, k, &unused_x8, &unused_sx);
        launch_quant_mxfp8(x, tok, k, ldx, x8_, mx_sx_, s);
        return;
    }
    fp8_quant_rows(x, tok, k, ldx, x8_, sx_, s);
}

void Fp8Gemm::gemm(const void * key, const __half * w, int rows, int k, int tok, __half * y, int ldo, float * sw_out, cudaStream_t s) {
    if (mxfp8_) {
        if (k % 32) throw std::invalid_argument("fp8 gemm: MXFP8 requires k to be a multiple of 32");
        const uint8_t * w8 = nullptr, * mx_sw = nullptr;
        ensure_mxfp8_w(key, w, rows, k, s, w8, mx_sw);
        matmul_mxfp8(w8, mx_sw, rows, k, tok, y, ldo, CUDA_R_16F, s);
        if (sw_out) ck(cudaMemcpyAsync(sw_out, sw_, size_t(rows) * 4, cudaMemcpyDeviceToDevice, s), "mxfp8 compat scales");
        return;
    }
    if (k % 16) throw std::invalid_argument("fp8 gemm: k must be a multiple of 16");
    auto it = res_.find(key);
    if (it == res_.end()) {
        if (!w) throw std::invalid_argument("fp8 gemm: weights neither resident nor given");
        const size_t bytes = size_t(rows) * k + size_t(rows) * 4;
        if (key && res_used_ + bytes <= res_budget_) {  // quantise once, keep
            Resident r{};
            ck(tqllm_cuda::dev_malloc(&r.w8, size_t(rows) * k), "resident w8");
            try { ck(tqllm_cuda::dev_malloc(&r.sw, size_t(rows) * 4), "resident sw"); }
            catch (...) { tqllm_cuda::dev_free(r.w8); throw; }
            r.bytes = bytes;
            fp8_quant_rows(w, rows, k, k, r.w8, r.sw, s);
            res_used_ += bytes;
            it = res_.emplace(key, r).first;
        }
    }
    const uint8_t * w8 = w8_;
    const float * sw = sw_;
    if (it != res_.end()) {
        w8 = it->second.w8;
        sw = it->second.sw;
    } else {
        fp8_quant_rows(w, rows, k, k, w8_, sw_, s);
    }
    matmul(w8, rows, k, tok, y, ldo, s);
    if (sw_out) ck(cudaMemcpyAsync(sw_out, sw, size_t(rows) * 4, cudaMemcpyDeviceToDevice, s), "row scales");
}

void Fp8Gemm::gemm_bf16(const void * key, const __half * w, int rows, int k, int tok, __nv_bfloat16 * y, int ldo, cudaStream_t s) {
    if (!mxfp8_) throw std::logic_error("fp8 gemm: gemm_bf16 requires MXFP8");
    if (k % 32) throw std::invalid_argument("fp8 gemm: MXFP8 requires k to be a multiple of 32");
    const uint8_t * w8 = nullptr, * mx_sw = nullptr;
    ensure_mxfp8_w(key, w, rows, k, s, w8, mx_sw);
    matmul_mxfp8(w8, mx_sw, rows, k, tok, y, ldo, CUDA_R_16BF, s);
}

void Fp8Gemm::gemm_f32(const void * key, const __half * w, int rows, int k, int tok, float * y, int ldo, cudaStream_t s) {
    if (!mxfp8_) throw std::logic_error("fp8 gemm: gemm_f32 requires MXFP8");
    if (k % 32) throw std::invalid_argument("fp8 gemm: MXFP8 requires k to be a multiple of 32");
    const uint8_t * w8 = nullptr, * mx_sw = nullptr;
    ensure_mxfp8_w(key, w, rows, k, s, w8, mx_sw);
    matmul_mxfp8(w8, mx_sw, rows, k, tok, y, ldo, CUDA_R_32F, s);
}

void Fp8Gemm::gemm_mxfp8_packed_f32(const uint8_t * packed_w, int rows, int k, int tok, float * y, int ldo, cudaStream_t s) {
    if (!mxfp8_) throw std::logic_error("fp8 gemm: gemm_mxfp8_packed_f32 requires MXFP8");
    if (!packed_w || rows <= 0 || k <= 0 || tok <= 0 || (k % 32) != 0)
        throw std::invalid_argument("fp8 gemm: invalid packed MXFP8 geometry");
    const size_t wbytes = size_t(rows) * size_t(k);
    if (wbytes > w8_cap_) {
        if (w8_) { tqllm_cuda::dev_free(w8_); w8_ = nullptr; w8_cap_ = 0; }
        ck(tqllm_cuda::dev_malloc(&w8_, wbytes), "w8 grow");
        w8_cap_ = wbytes;
    }
    const size_t sbytes = mxfp8_scale_bytes(rows, k);
    if (sbytes > mx_sw_cap_) {
        if (mx_sw_) { tqllm_cuda::dev_free(mx_sw_); mx_sw_ = nullptr; mx_sw_cap_ = 0; }
        ck(tqllm_cuda::dev_malloc(&mx_sw_, sbytes), "mx_sw grow");
        mx_sw_cap_ = sbytes;
    }
    const int r_pad = ((rows + 127) / 128) * 128;
    const int kb_pad = (((k / 32) + 3) / 4) * 4;
    mxfp8_unpack_swiz_k<<<dim3(r_pad / 8, kb_pad / 4), 256, 0, s>>>(packed_w, rows, k, w8_, mx_sw_);
    matmul_mxfp8(w8_, mx_sw_, rows, k, tok, y, ldo, CUDA_R_32F, s);
}

void Fp8Gemm::run(const __half * w, int rows, int k, const __half * x, int ldx, int tok, __half * y, int ldo, cudaStream_t s) {
    quant_x(x, ldx, tok, k, s);
    gemm(nullptr, w, rows, k, tok, y, ldo, nullptr, s);  // transient: the row scales stay in sw_
    if (!mxfp8_) fp8_scale_out(y, ldo, rows, tok, sw_, sx_, kMul, s);
}

}  // namespace tqllm_cuda
