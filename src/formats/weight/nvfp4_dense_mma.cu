// Native SM120/SM121 (Blackwell / GB10) dense NVFP4 Tensor-Core GEMM & matvec via cuBLASLt CUDA_R_4F_E2M1
// + CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 (static input_scale for W4A4 decode/prefill; dynamic batch amax
// + on-the-fly untile for W4A16_NVFP4 prefill).
#include "nvfp4_dense_mma.cuh"
#include "nvfp4_mma_experts.cuh"

#include <cublasLt.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace tqllm_cuda {
namespace {

constexpr int kMaxScratchTokens = 4096;
constexpr size_t kLtWorkspaceBytes = size_t(32) << 20;

inline void ck_cuda(cudaError_t e, const char * msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("nvfp4_dense_mma: ") + msg + ": " + cudaGetErrorString(e));
    }
}

inline void ck_lt(cublasStatus_t e, const char * msg) {
    if (e != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("nvfp4_dense_mma: ") + msg + ": status " + std::to_string(int(e)));
    }
}

__host__ __device__ __forceinline__ size_t vec16_swizzle_off(int r, int g, int nk4) {
    return (size_t(r >> 7) * size_t(nk4) + size_t(g >> 2)) * 512u +
           size_t(r & 31) * 16u + size_t((r & 127) >> 5) * 4u + size_t(g & 3);
}

struct Nvfp4DenseScratch {
    cudaStream_t stream = nullptr;
    bool bound = false;
    uint8_t * codes = nullptr;
    uint8_t * scales_swz = nullptr;
    float * f32_tmp = nullptr;
    uint8_t * w_untiled = nullptr;
    uint32_t * d_amax_bits = nullptr;
    float * d_dyn_alpha = nullptr;
    float * d_dyn_inv_isc = nullptr;
    size_t codes_cap = 0;
    size_t scales_cap = 0;
    size_t f32_cap = 0;
    size_t w_cap = 0;
};

struct Nvfp4LtDevCtx {
    cublasLtHandle_t lt = nullptr;
    void * ws = nullptr;
    float * d_zero = nullptr;
    std::map<std::tuple<int, int, int, int, int>, cublasLtMatmulAlgo_t> algos;
};

std::mutex & dense_mu() {
    static std::mutex m;
    return m;
}

std::array<std::array<Nvfp4DenseScratch, 8>, 16> & dense_scratch_tbl() {
    static std::array<std::array<Nvfp4DenseScratch, 8>, 16> t{};
    return t;
}

std::array<uint32_t, 16> & dense_scratch_next() {
    static std::array<uint32_t, 16> n{};
    return n;
}

std::array<Nvfp4LtDevCtx, 16> & lt_ctx_tbl() {
    static std::array<Nvfp4LtDevCtx, 16> t{};
    return t;
}

Nvfp4LtDevCtx & ensure_lt_ctx_locked(int dev) {
    Nvfp4LtDevCtx & c = lt_ctx_tbl()[size_t(dev)];
    if (!c.lt) {
        ck_lt(cublasLtCreate(&c.lt), "cublasLtCreate");
        ck_cuda(cudaMalloc(&c.ws, kLtWorkspaceBytes), "workspace alloc");
        ck_cuda(cudaMalloc(&c.d_zero, sizeof(float)), "d_zero alloc");
        ck_cuda(cudaMemset(c.d_zero, 0, sizeof(float)), "d_zero zero");
    }
    return c;
}

Nvfp4DenseScratch get_dense_scratch(int cols, int tokens, int f32_rows, size_t need_w,
                                    cudaStream_t stream, bool init_lt = true) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        throw std::runtime_error("nvfp4_dense_mma: invalid CUDA device");
    }
    const int cap_tok = ((std::max(std::min(tokens, kMaxScratchTokens), 128) + 127) / 128) * 128;
    const int ng = cols >> 4;
    const int nk4 = (ng + 3) >> 2;
    const size_t need_codes = size_t(cap_tok) * size_t(cols >> 1);
    const size_t need_scales = size_t(cap_tok >> 7) * size_t(nk4) * 512u;
    const size_t need_f32 = (f32_rows > 0) ? (size_t(cap_tok) * size_t(f32_rows)) : 0u;

    std::lock_guard<std::mutex> lk(dense_mu());
    if (init_lt) {
        (void) ensure_lt_ctx_locked(dev);
    }
    auto & tbl = dense_scratch_tbl()[size_t(dev)];
    int slot = -1;
    for (int i = 0; i < 8; ++i) {
        if (tbl[size_t(i)].bound && tbl[size_t(i)].stream == stream) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        slot = int(dense_scratch_next()[size_t(dev)]++ & 7u);
        tbl[size_t(slot)].stream = stream;
        tbl[size_t(slot)].bound = true;
    }
    Nvfp4DenseScratch & s = tbl[size_t(slot)];
    if (!s.d_amax_bits) {
        uint32_t * da = nullptr;
        if (cudaMalloc(&da, 3 * sizeof(uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            throw std::runtime_error("nvfp4_dense_mma: scalar scratch alloc failed");
        }
        s.d_amax_bits = da;
        s.d_dyn_alpha = reinterpret_cast<float *>(da + 1);
        s.d_dyn_inv_isc = reinterpret_cast<float *>(da + 2);
    }
    if (need_codes > s.codes_cap || need_scales > s.scales_cap || need_f32 > s.f32_cap || need_w > s.w_cap) {
        const size_t nc = std::max(need_codes, s.codes_cap);
        const size_t ns = std::max(need_scales, s.scales_cap);
        const size_t nf = std::max(need_f32, s.f32_cap);
        const size_t nw = std::max(need_w, s.w_cap);
        uint8_t * dc = nullptr;
        uint8_t * ds = nullptr;
        float * df = nullptr;
        uint8_t * dw = nullptr;
        if (cudaMalloc(&dc, nc) != cudaSuccess ||
            cudaMalloc(&ds, ns) != cudaSuccess ||
            (nf > 0 && cudaMalloc(&df, nf * sizeof(float)) != cudaSuccess) ||
            (nw > 0 && cudaMalloc(&dw, nw) != cudaSuccess)) {
            if (dc) cudaFree(dc);
            if (ds) cudaFree(ds);
            if (df) cudaFree(df);
            if (dw) cudaFree(dw);
            (void) cudaGetLastError();
            throw std::runtime_error("nvfp4_dense_mma: scratch allocation failed");
        }
        if (s.codes || s.scales_swz || s.f32_tmp || s.w_untiled) {
            (void) cudaDeviceSynchronize();
            if (s.codes) cudaFree(s.codes);
            if (s.scales_swz) cudaFree(s.scales_swz);
            if (s.f32_tmp) cudaFree(s.f32_tmp);
            if (s.w_untiled) cudaFree(s.w_untiled);
        }
        s.codes = dc;
        s.scales_swz = ds;
        s.f32_tmp = df;
        s.w_untiled = dw;
        s.codes_cap = nc;
        s.scales_cap = ns;
        s.f32_cap = nf;
        s.w_cap = nw;
    }
    return s;
}

__device__ __forceinline__ float e4m3f(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return float(v);
}

__device__ __forceinline__ uint8_t fp32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0;
    const __nv_fp8_e4m3 v(x);
    return v.__x;
}

__global__ void __launch_bounds__(256) nvf4t_untile_k(
    const uint4 * __restrict__ w_tiled, uint4 * __restrict__ w_out, int rows, int nb) {
    const int64_t total = int64_t(rows) * int64_t(nb);
    const int64_t idx = int64_t(blockIdx.x) * 256 + int64_t(threadIdx.x);
    if (idx >= total) return;
    const int r = int(idx / nb);
    const int s = int(idx - int64_t(r) * nb);
    const int64_t src_blk = ((int64_t(r >> 4) * (nb >> 2) + (s >> 2)) * 16 + (r & 15)) * 4 + (s & 3);
    w_out[idx] = w_tiled[src_blk];
}

__global__ void __launch_bounds__(256) nvfp4_batch_amax_k(
    const __half * __restrict__ x, size_t n_elems, uint32_t * __restrict__ d_amax_bits) {
    float m = 0.0f;
    const size_t n2 = n_elems >> 1;
    const __half2 * x2 = reinterpret_cast<const __half2 *>(x);
    for (size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x); i < n2; i += size_t(gridDim.x) * 256u) {
        const float2 f = __half22float2(x2[i]);
        m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    __shared__ float wmax[8];
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    if (lane == 0) wmax[warp] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = 0.0f;
        for (int w = 0; w < 8; ++w) bm = fmaxf(bm, wmax[w]);
        if (bm > 0.0f) {
            atomicMax(d_amax_bits, __float_as_uint(bm));
        }
    }
}

__global__ void nvfp4_finalize_alpha_k(const uint32_t * __restrict__ d_amax_bits, float wg_mul,
                                       float * __restrict__ d_alpha, float * __restrict__ d_inv_isc) {
    const float amax = __uint_as_float(*d_amax_bits);
    const float isc = (amax > 0.0f) ? fmaxf(amax * (1.0f / (6.0f * 448.0f)), 1e-8f) : (1.0f / 16.0f);
    *d_alpha = wg_mul * isc;
    *d_inv_isc = 1.0f / isc;
}

// Single-pass streaming activation quantizer -> untiled E2M1 nibbles + 512B-swizzled VEC16_UE4M3 scales.
__global__ void __launch_bounds__(256) nvfp4_quant_act_swizzled_k(
    const __half * __restrict__ x, int ncols, int cols, const float * __restrict__ d_inv_isc,
    int pad_cols, int ng, int nk4,
    uint8_t * __restrict__ codes, uint8_t * __restrict__ scales_swz) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int g_pad = nk4 * 4;
    const int total = pad_cols * g_pad;
    if (idx >= total) return;

    const int col = idx / g_pad;
    const int g = idx - col * g_pad;
    const size_t swz = vec16_swizzle_off(col, g, nk4);
    if (col >= ncols || g >= ng) {
        scales_swz[swz] = 0u;
        return;
    }

    const float inv_isc = *d_inv_isc;
    const uint4 * gp = reinterpret_cast<const uint4 *>(x + int64_t(col) * cols + g * 16);
    const uint4 v0 = gp[0];
    const uint4 v1 = gp[1];
    const __half * hs0 = reinterpret_cast<const __half *>(&v0);
    const __half * hs1 = reinterpret_cast<const __half *>(&v1);
    float vals[16];
    float gm = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        vals[k] = __half2float(hs0[k]) * inv_isc;
        vals[k + 8] = __half2float(hs1[k]) * inv_isc;
        gm = fmaxf(gm, fmaxf(fabsf(vals[k]), fabsf(vals[k + 8])));
    }
    uint8_t s = fp32_to_ue4m3(gm * (1.0f / 6.0f));
    if (s > 0x7eu) s = 0x7eu;
    const float sd = e4m3f(s);
    const float inv_s = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
    uint16_t out16[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_fp4x4_e2m1 q(make_float4(vals[4 * j + 0] * inv_s, vals[4 * j + 1] * inv_s,
                                            vals[4 * j + 2] * inv_s, vals[4 * j + 3] * inv_s));
        out16[j] = q.__x;
    }
    *reinterpret_cast<uint64_t *>(codes + int64_t(col) * (cols >> 1) + g * 8) =
        *reinterpret_cast<const uint64_t *>(out16);
    scales_swz[swz] = s;
}

template <bool F32_OUT>
__global__ void __launch_bounds__(256) nvfp4_scale_rows_k(
    const float * __restrict__ src, int ld_src, const float * __restrict__ row_wg,
    void * __restrict__ dst, int ld_dst, int rows, int ncols) {
    const int r = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int c = int(blockIdx.y);
    if (r >= rows || c >= ncols) return;
    const float v = src[int64_t(c) * ld_src + r] * row_wg[r];
    if constexpr (F32_OUT) {
        static_cast<float *>(dst)[int64_t(c) * ld_dst + r] = v;
    } else {
        static_cast<__nv_bfloat16 *>(dst)[int64_t(c) * ld_dst + r] = __float2bfloat16_rn(v);
    }
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
void run_lt_fp4(const uint8_t * w, const uint8_t * as_swz, const uint8_t * b_codes, const uint8_t * bs_swz,
                const float * d_alpha, void * y, cudaDataType_t out_type,
                int rows, int cols, int cur, int ld, cudaStream_t s) {
    int dev = 0;
    ck_cuda(cudaGetDevice(&dev), "cudaGetDevice");

    cublasLtHandle_t lt = nullptr;
    void * ws = nullptr;
    const float * d_zero = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool have_algo = false;
    const auto key = std::make_tuple(rows, cols, cur, ld, int(out_type));
    {
        std::lock_guard<std::mutex> lk(dense_mu());
        Nvfp4LtDevCtx & ctx = ensure_lt_ctx_locked(dev);
        lt = ctx.lt;
        ws = ctx.ws;
        d_zero = ctx.d_zero;
        auto it = ctx.algos.find(key);
        if (it != ctx.algos.end()) {
            algo = it->second;
            have_algo = true;
        }
    }

    cublasLtMatmulDesc_t op = nullptr;
    ck_lt(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc create");
    const cublasOperation_t tA = CUBLAS_OP_T;
    const cublasOperation_t tB = CUBLAS_OP_N;
    const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    ck_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)), "transa");
    ck_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB)), "transb");
    ck_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)), "ptr mode");
    ck_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)), "a scale mode");
    ck_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)), "b scale mode");
    ck_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &as_swz, sizeof(as_swz)), "a scale ptr");
    ck_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bs_swz, sizeof(bs_swz)), "b scale ptr");

    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    ck_lt(cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, cols, rows, cols), "layout A");
    ck_lt(cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, cols, cur, cols), "layout B");
    ck_lt(cublasLtMatrixLayoutCreate(&lC, out_type, rows, cur, ld), "layout C");

    if (!have_algo) {
        cublasLtMatmulPreference_t pref = nullptr;
        ck_lt(cublasLtMatmulPreferenceCreate(&pref), "pref create");
        const size_t ws_bytes = kLtWorkspaceBytes;
        ck_lt(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &ws_bytes, sizeof(ws_bytes)), "pref ws");
        cublasLtMatmulHeuristicResult_t hr{};
        int nret = 0;
        const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, op, lA, lB, lC, lC, pref, 1, &hr, &nret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || nret == 0) {
            cublasLtMatrixLayoutDestroy(lA);
            cublasLtMatrixLayoutDestroy(lB);
            cublasLtMatrixLayoutDestroy(lC);
            cublasLtMatmulDescDestroy(op);
            throw std::runtime_error("nvfp4_dense_mma: no cuBLASLt FP4 heuristic found");
        }
        algo = hr.algo;
        std::lock_guard<std::mutex> lk(dense_mu());
        lt_ctx_tbl()[size_t(dev)].algos.emplace(key, algo);
    }

    const cublasStatus_t ms = cublasLtMatmul(lt, op, d_alpha, w, lA, b_codes, lB, d_zero,
                                             y, lC, y, lC, &algo, ws, kLtWorkspaceBytes, s);
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(op);
    ck_lt(ms, "cublasLtMatmul FP4");
}
#endif

}  // namespace

void nvfp4_dense_ensure_scratch(int cols, int max_tokens, cudaStream_t s, int max_rows, size_t max_untile_bytes) {
    if (cols > 0 && (cols % 128) == 0 && max_tokens > 0 && nvfp4_mma_available()) {
        (void) get_dense_scratch(cols, max_tokens, max_rows, max_untile_bytes, s, true);
    }
}

bool nvfp4_dense_mma_supported(int rows, int cols) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    return rows > 0 && cols > 0 && (rows % 16) == 0 && (cols % 128) == 0 && nvfp4_mma_available();
#else
    (void) rows;
    (void) cols;
    return false;
#endif
}

std::unique_ptr<Nvfp4LtMeta> nvfp4_dense_prepare_meta(
    const void * d_aux, int rows, int cols, float input_scale,
    const std::function<const void *(const void *, size_t)> & upload,
    cudaStream_t s) {
    if (!d_aux || rows <= 0 || cols <= 0 || (rows % 16) != 0 || (cols % 128) != 0) {
        throw std::invalid_argument("nvfp4_dense_prepare_meta: invalid matrix shape or aux");
    }
    const int ng = cols >> 4;
    const size_t aux_stride = static_cast<size_t>(ng) + 4u;
    std::vector<uint8_t> h_aux(static_cast<size_t>(rows) * aux_stride);
    ck_cuda(cudaMemcpyAsync(h_aux.data(), d_aux, h_aux.size(), cudaMemcpyDeviceToHost, s), "read d_aux");
    ck_cuda(cudaStreamSynchronize(s), "sync d_aux");

    float wg0 = 0.0f;
    std::memcpy(&wg0, h_aux.data() + ng, sizeof(float));
    bool uniform_wg = true;
    std::vector<float> h_wg(static_cast<size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(&h_wg[static_cast<size_t>(r)], h_aux.data() + static_cast<size_t>(r) * aux_stride + ng, sizeof(float));
        if (h_wg[static_cast<size_t>(r)] != wg0) {
            uniform_wg = false;
        }
    }

    const int nk4 = (ng + 3) >> 2;
    const int r128 = (rows + 127) >> 7;
    std::vector<uint8_t> h_swz(static_cast<size_t>(r128) * static_cast<size_t>(nk4) * 512u, 0u);
    for (int r = 0; r < rows; ++r) {
        const uint8_t * sr = h_aux.data() + static_cast<size_t>(r) * aux_stride;
        for (int g = 0; g < ng; ++g) {
            h_swz[vec16_swizzle_off(r, g, nk4)] = sr[g];
        }
    }

    auto meta = std::make_unique<Nvfp4LtMeta>();
    meta->as_swz = static_cast<const uint8_t *>(upload(h_swz.data(), h_swz.size()));
    meta->d_row_wg = uniform_wg ? nullptr : static_cast<const float *>(upload(h_wg.data(), h_wg.size() * sizeof(float)));
    meta->wg0 = wg0;
    meta->rows = rows;
    meta->cols = cols;
    if (std::isfinite(input_scale) && input_scale > 0.0f) {
        meta->dynamic_isc = false;
        meta->input_scale = input_scale;
        const float alpha_val = uniform_wg ? (wg0 * input_scale) : input_scale;
        const float inv_isc = 1.0f / input_scale;
        meta->d_alpha = static_cast<const float *>(upload(&alpha_val, sizeof(float)));
        meta->d_inv_isc = static_cast<const float *>(upload(&inv_isc, sizeof(float)));
    } else {
        meta->dynamic_isc = true;
        meta->input_scale = 0.0f;
        meta->d_alpha = nullptr;
        meta->d_inv_isc = nullptr;
    }
    return meta;
}

void nvfp4_dense_mma(const uint8_t * w, const void * aux, const void * meta, bool tiled,
                     const __half * xh, void * y, bool f32_out,
                     int rows, int cols, int ncols, int ldy, cudaStream_t s) {
    (void) aux;
    if (ncols <= 0) return;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const auto * m = static_cast<const Nvfp4LtMeta *>(meta);
    if (!w || !m || !m->as_swz || (!m->dynamic_isc && (!m->d_alpha || !m->d_inv_isc)) || !xh || !y ||
        rows <= 0 || cols <= 0 || (rows % 16) != 0 || (cols % 128) != 0) {
        throw std::invalid_argument("nvfp4_dense_mma: requires NVF4/NVF4T matrix with prepared Nvfp4LtMeta");
    }
    const int ld = ldy > 0 ? ldy : rows;
    const bool need_row_wg = (m->d_row_wg != nullptr);
    const int f32_scratch_rows = (need_row_wg && !f32_out) ? rows : 0;
    const size_t need_untile = tiled ? (static_cast<size_t>(rows) * static_cast<size_t>(cols >> 1)) : 0u;
    const Nvfp4DenseScratch scr = get_dense_scratch(cols, std::min(ncols, kMaxScratchTokens),
                                                    f32_scratch_rows, need_untile, s, true);
    const uint8_t * w_ptr = w;
    if (tiled) {
        const int nb = cols >> 5;
        const int64_t n_blks = int64_t(rows) * int64_t(nb);
        nvf4t_untile_k<<<unsigned((n_blks + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const uint4 *>(w), reinterpret_cast<uint4 *>(scr.w_untiled), rows, nb);
        w_ptr = scr.w_untiled;
    }

    const int ng = cols >> 4;
    const int nk4 = (ng + 3) >> 2;

    for (int c0 = 0; c0 < ncols; c0 += kMaxScratchTokens) {
        const int cur = std::min(kMaxScratchTokens, ncols - c0);
        const int pad_cols = ((cur + 127) >> 7) << 7;
        const int total_grp = pad_cols * (nk4 * 4);
        const __half * xc = xh + int64_t(c0) * cols;
        void * yc = f32_out
            ? static_cast<void *>(static_cast<float *>(y) + int64_t(c0) * ld)
            : static_cast<void *>(static_cast<__nv_bfloat16 *>(y) + int64_t(c0) * ld);

        const float * d_alpha_ptr = m->d_alpha;
        const float * d_inv_isc_ptr = m->d_inv_isc;
        if (m->dynamic_isc) {
            ck_cuda(cudaMemsetAsync(scr.d_amax_bits, 0, sizeof(uint32_t), s), "zero amax");
            const size_t n_elems = static_cast<size_t>(cur) * static_cast<size_t>(cols);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n_elems / 2u + 255u) / 256u, 512u));
            nvfp4_batch_amax_k<<<std::max(1u, blocks), 256, 0, s>>>(xc, n_elems, scr.d_amax_bits);
            nvfp4_finalize_alpha_k<<<1, 1, 0, s>>>(scr.d_amax_bits, need_row_wg ? 1.0f : m->wg0,
                                                   scr.d_dyn_alpha, scr.d_dyn_inv_isc);
            d_alpha_ptr = scr.d_dyn_alpha;
            d_inv_isc_ptr = scr.d_dyn_inv_isc;
        }

        nvfp4_quant_act_swizzled_k<<<unsigned((total_grp + 255) / 256), 256, 0, s>>>(
            xc, cur, cols, d_inv_isc_ptr, pad_cols, ng, nk4, scr.codes, scr.scales_swz);

        if (!need_row_wg) {
            run_lt_fp4(w_ptr, m->as_swz, scr.codes, scr.scales_swz, d_alpha_ptr,
                       yc, f32_out ? CUDA_R_32F : CUDA_R_16BF, rows, cols, cur, ld, s);
        } else {
            float * tmp = f32_out ? static_cast<float *>(yc) : scr.f32_tmp;
            const int ld_tmp = f32_out ? ld : rows;
            run_lt_fp4(w_ptr, m->as_swz, scr.codes, scr.scales_swz, d_alpha_ptr,
                       tmp, CUDA_R_32F, rows, cols, cur, ld_tmp, s);
            const dim3 grid(unsigned((rows + 255) / 256), unsigned(cur));
            if (f32_out) {
                nvfp4_scale_rows_k<true><<<grid, 256, 0, s>>>(tmp, ld_tmp, m->d_row_wg, yc, ld, rows, cur);
            } else {
                nvfp4_scale_rows_k<false><<<grid, 256, 0, s>>>(tmp, ld_tmp, m->d_row_wg, yc, ld, rows, cur);
            }
        }
    }
#else
    (void) w; (void) meta; (void) tiled; (void) xh; (void) y; (void) f32_out;
    (void) rows; (void) cols; (void) ldy; (void) s;
    throw std::runtime_error("nvfp4_dense_mma: requires CUDA 12.8+");
#endif
}

}  // namespace tqllm_cuda
