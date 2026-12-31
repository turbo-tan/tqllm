// Native AMD ROCm/HIP BLAS handle implementation backing shim/cublas_v2.h.
// Routes eligible FP16/BF16 GEMM and strided batched GEMM calls through hipBLASLt (native RDNA3/RDNA4
// WMMA Tensile kernels) and tall-skinny FP32 TN SGEMM calls through blas_sgemm_hip.hip, with per-handle
// plan caching, zero global mutable state, and safe fallback to hipBLAS.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "blas_sgemm_hip.hpp"
#include "formats/weight/dequant.hpp"

#include <cublas_v2.h>
#include <hip/hip_version.h>

#ifdef TQLLM_HIP_WITH_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace tqllm_hip_blas {

namespace {

inline float load_f16_ptr(const void * p) noexcept {
    uint16_t bits = 0u;
    std::memcpy(&bits, p, sizeof(bits));
    return tqllm::half_to_float(bits);
}

// Restores the caller's active HIP device on exit without clobbering pre-existing sticky errors.
struct ScopedDevice {
    int prev = -1;
    bool switched = false;
    bool ok = true;

    explicit ScopedDevice(int target) noexcept {
        if (target < 0) {
            ok = false;
            return;
        }
        const hipError_t prior = hipPeekAtLastError();
        if (hipGetDevice(&prev) != hipSuccess) {
            if (prior == hipSuccess) (void) hipGetLastError();
            ok = false;
            return;
        }
        if (prev != target) {
            if (hipSetDevice(target) == hipSuccess) {
                switched = true;
            } else {
                if (prior == hipSuccess) (void) hipGetLastError();
                ok = false;
            }
        }
    }

    ~ScopedDevice() {
        if (switched) {
            const hipError_t prior = hipPeekAtLastError();
            if (hipSetDevice(prev) != hipSuccess && prior == hipSuccess) {
                (void) hipGetLastError();
            }
        }
    }

    ScopedDevice(const ScopedDevice &) = delete;
    ScopedDevice & operator=(const ScopedDevice &) = delete;
};

#ifdef TQLLM_HIP_WITH_HIPBLASLT
constexpr size_t kCacheSize = 128;
static_assert((kCacheSize & (kCacheSize - 1u)) == 0u);
constexpr size_t kOwnWorkspaceBytes = 8ull << 20;      // 8 MiB per handle (lazily allocated outside capture)
constexpr size_t kMinFreeForLtInitBytes = 64ull << 20; // Guard ROCm 7.1 hipblasLtCreate's internal 25 MiB alloc

struct GemmKey {
    hipblasOperation_t transa = HIPBLAS_OP_N;
    hipblasOperation_t transb = HIPBLAS_OP_N;
    hipDataType ta = HIP_R_16F;  // Atype == Btype enforced before keying
    hipDataType tc = HIP_R_32F;
    int m = 0, n = 0, k = 0;
    int lda = 0, ldb = 0, ldc = 0;
    int batch_count = 1;
    int64_t stride_a = 0, stride_b = 0, stride_c = 0;
    size_t ws_bytes = 0;

    bool operator==(const GemmKey &) const = default;
};

size_t hash_key(const GemmKey & key) noexcept {
    auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        return h;
    };
    uint64_t h = 14695981039346656037ull;
    h = mix(h, (uint64_t(uint32_t(key.transa)) << 32) | uint32_t(key.transb));
    h = mix(h, (uint64_t(uint32_t(key.ta)) << 32) | uint32_t(key.tc));
    h = mix(h, (uint64_t(uint32_t(key.m)) << 32) | uint32_t(key.n));
    h = mix(h, (uint64_t(uint32_t(key.k)) << 32) | uint32_t(key.lda));
    h = mix(h, (uint64_t(uint32_t(key.ldb)) << 32) | uint32_t(key.ldc));
    h = mix(h, (uint64_t(uint32_t(key.batch_count)) << 32) ^ uint64_t(key.ws_bytes));
    if (key.batch_count > 1) {
        h = mix(h, uint64_t(key.stride_a));
        h = mix(h, uint64_t(key.stride_b));
        h = mix(h, uint64_t(key.stride_c));
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return size_t(h) & (kCacheSize - 1u);
}

struct LtPrefGuard {
    hipblasLtMatmulPreference_t h = nullptr;
    ~LtPrefGuard() { if (h) (void) hipblasLtMatmulPreferenceDestroy(h); }
    LtPrefGuard() = default;
    LtPrefGuard(const LtPrefGuard &) = delete;
    LtPrefGuard & operator=(const LtPrefGuard &) = delete;
};

struct PlanEntry {
    GemmKey key{};
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t la = nullptr;
    hipblasLtMatrixLayout_t lb = nullptr;
    hipblasLtMatrixLayout_t lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    size_t ws_req = 0;
    bool valid = false;
    bool has_algo = false;

    PlanEntry() = default;
    ~PlanEntry() { release_handles(); }
    PlanEntry(const PlanEntry &) = delete;
    PlanEntry & operator=(const PlanEntry &) = delete;

    void release_handles() noexcept {
        if (lc) { (void) hipblasLtMatrixLayoutDestroy(lc); lc = nullptr; }
        if (lb) { (void) hipblasLtMatrixLayoutDestroy(lb); lb = nullptr; }
        if (la) { (void) hipblasLtMatrixLayoutDestroy(la); la = nullptr; }
        if (desc) { (void) hipblasLtMatmulDescDestroy(desc); desc = nullptr; }
    }

    void reset() noexcept {
        release_handles();
        ws_req = 0;
        valid = false;
        has_algo = false;
    }
};

enum class LtOutcome : uint8_t { Skipped, Succeeded, Failed };

struct LtStatus {
    LtOutcome outcome = LtOutcome::Skipped;
    hipblasStatus_t status = HIPBLAS_STATUS_SUCCESS;
};

bool is_stream_capturing(cudaStream_t s) noexcept {
    const hipError_t prior = hipPeekAtLastError();
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    const hipError_t e = hipStreamIsCapturing(s, &st);
    if (e != hipSuccess) {
        if (prior == hipSuccess) (void) hipGetLastError();
        return true;
    }
    return st != hipStreamCaptureStatusNone;
}

bool stream_capture_invalidated(cudaStream_t s) noexcept {
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(s, &st) == hipSuccess && st == hipStreamCaptureStatusInvalidated;
}

bool resolve_stream_id(cudaStream_t s, unsigned long long & out_id) noexcept {
#if defined(HIP_VERSION) && HIP_VERSION >= 70100000
    const hipError_t prior = hipPeekAtLastError();
    if (hipStreamGetId(s, &out_id) == hipSuccess) return true;
    if (prior == hipSuccess) (void) hipGetLastError();
#else
    (void) s;
    (void) out_id;
#endif
    return false;
}

bool set_layout_batch(hipblasLtMatrixLayout_t layout, int32_t batch_count, int64_t stride) noexcept {
    return hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                             &batch_count, sizeof(batch_count)) == HIPBLAS_STATUS_SUCCESS &&
           hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                             &stride, sizeof(stride)) == HIPBLAS_STATUS_SUCCESS;
}

struct LtState {
    hipblasLtHandle_t handle = nullptr;
    void * own_ws = nullptr;
    size_t own_ws_bytes = 0;
    unsigned long long own_ws_stream_id = 0ull;
    bool own_ws_stream_valid = false;
    bool own_ws_tried = false;
    uint64_t hits = 0;
    std::array<PlanEntry, kCacheSize> cache{};

    LtState() = default;
    ~LtState() { destroy(); }
    LtState(const LtState &) = delete;
    LtState & operator=(const LtState &) = delete;

    void init() noexcept {
        // ROCm 7.1 hipblasLtCreate allocates ~25 MiB internally and runs a synchronous hipMemset
        // wrapped in an exit(1) error macro; verify headroom before calling.
        if (hipPeekAtLastError() != hipSuccess) return;
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
            (void) hipGetLastError();
            return;
        }
        if (free_b < kMinFreeForLtInitBytes) {
            std::fprintf(stderr, "tqllm HIP: less than %zu MiB free for hipBLASLt; falling back to hipBLAS\n",
                         kMinFreeForLtInitBytes >> 20);
            return;
        }
        const auto status = hipblasLtCreate(&handle);
        if (status != HIPBLAS_STATUS_SUCCESS) {
            (void) hipGetLastError();
            handle = nullptr;
            std::fprintf(stderr, "tqllm HIP: hipblasLtCreate failed (status %d); falling back to hipBLAS\n", int(status));
        }
    }

    void destroy() noexcept {
        for (auto & e : cache) e.reset();
        // Relax capture mode so freeing own_ws and destroying hipblasLt (which calls hipFree) never
        // invalidates an unrelated sibling capture or triggers ROCm 7.1's exit-on-error macro.
        tqllm_hip_shim::ScopedRelaxedCapture relaxed;
        if (own_ws) {
            (void) hipFree(own_ws);
            own_ws = nullptr;
            own_ws_bytes = 0;
            own_ws_stream_id = 0ull;
            own_ws_stream_valid = false;
        }
        if (handle) {
            (void) hipblasLtDestroy(handle);
            handle = nullptr;
        }
    }

    bool eligible(hipblasOperation_t transa, hipblasOperation_t transb,
                  int m, int n, int k, const void * alpha,
                  const void * A, hipDataType Atype, int lda, int64_t stride_a,
                  const void * B, hipDataType Btype, int ldb, int64_t stride_b,
                  const void * beta, void * C, hipDataType Ctype, int ldc, int64_t stride_c,
                  int batch_count, hipblasComputeType_t computeType) const noexcept {
        if (!handle || m <= 0 || n <= 0 || k <= 0 || batch_count <= 0) return false;
        // ROCm 7.1 TensileLite packs strided batch offsets as uint32_t in kernel arguments; route wider
        // or negative strides through hipBLAS's 64-bit-safe fallback.
        constexpr int64_t kMaxLtStride = int64_t(std::numeric_limits<uint32_t>::max());
        if (batch_count > 1 && (stride_a < 0 || stride_b < 0 || stride_c < 0 ||
                                stride_a > kMaxLtStride || stride_b > kMaxLtStride || stride_c > kMaxLtStride))
            return false;
        if (!alpha || !beta || !A || !B || !C) return false;
        if ((transa != HIPBLAS_OP_N && transa != HIPBLAS_OP_T) ||
            (transb != HIPBLAS_OP_N && transb != HIPBLAS_OP_T)) return false;
        const int min_lda = (transa == HIPBLAS_OP_N) ? m : k;
        const int min_ldb = (transb == HIPBLAS_OP_N) ? k : n;
        if (lda < min_lda || ldb < min_ldb || ldc < m) return false;
        const bool f16_acc = (computeType == HIPBLAS_COMPUTE_16F && Atype == HIP_R_16F &&
                              Btype == HIP_R_16F && Ctype == HIP_R_16F);
        if (computeType != HIPBLAS_COMPUTE_32F && !f16_acc) return false;
        if (Atype != Btype || (Atype != HIP_R_16F && Atype != HIP_R_16BF)) return false;
        if (Ctype != Atype && Ctype != HIP_R_32F) return false;
        return true;
    }

    LtStatus run(cudaStream_t stream, void * ext_ws, size_t ext_ws_bytes,
                 hipblasOperation_t transa, hipblasOperation_t transb,
                 int m, int n, int k, const void * alpha,
                 const void * A, hipDataType Atype, int lda, int64_t stride_a,
                 const void * B, hipDataType Btype, int ldb, int64_t stride_b,
                 const void * beta, void * C, hipDataType Ctype, int ldc, int64_t stride_c,
                 int batch_count, hipblasComputeType_t computeType) {
        if (!eligible(transa, transb, m, n, k, alpha, A, Atype, lda, stride_a, B, Btype, ldb, stride_b,
                      beta, C, Ctype, ldc, stride_c, batch_count, computeType)) {
            return {LtOutcome::Skipped, HIPBLAS_STATUS_SUCCESS};
        }

        const bool capturing = is_stream_capturing(stream);
        void * ws = nullptr;
        size_t ws_bytes = 0;
        if (ext_ws && ext_ws_bytes > 0) {
            // Engine-owned workspace (cublasSetWorkspace) stays valid across eager and captured replay.
            ws = ext_ws;
            ws_bytes = ext_ws_bytes;
        } else if (!capturing) {
            // Never embed handle-owned scratch in a captured graph (replaying the graph on another stream
            // could otherwise race with eager GEMMs on the handle). Bind eager own_ws strictly to the
            // resolved runtime stream ID (unique per thread even for PTDS on ROCm >= 7.1).
            unsigned long long cur_sid = 0ull;
            const bool have_sid = resolve_stream_id(stream, cur_sid);
            if (!own_ws && !own_ws_tried && have_sid) {
                own_ws_tried = true;
                tqllm_hip_shim::ScopedRelaxedCapture relaxed;
                if (hipMalloc(&own_ws, kOwnWorkspaceBytes) == hipSuccess) {
                    own_ws_bytes = kOwnWorkspaceBytes;
                    own_ws_stream_id = cur_sid;
                    own_ws_stream_valid = true;
                } else {
                    (void) hipGetLastError();
                    own_ws = nullptr;
                    own_ws_bytes = 0;
                    own_ws_stream_id = 0ull;
                    own_ws_stream_valid = false;
                }
            }
            if (own_ws && own_ws_stream_valid && have_sid && cur_sid == own_ws_stream_id) {
                ws = own_ws;
                ws_bytes = own_ws_bytes;
            }
        }

        const GemmKey key{
            transa, transb, Atype, Ctype, m, n, k, lda, ldb, ldc,
            batch_count, batch_count > 1 ? stride_a : 0, batch_count > 1 ? stride_b : 0,
            batch_count > 1 ? stride_c : 0, ws_bytes};
        PlanEntry & entry = cache[hash_key(key)];
        if (!entry.valid || !(entry.key == key)) {
            entry.reset();
            entry.key = key;

            const uint64_t a_rows = (transa == HIPBLAS_OP_N) ? uint64_t(m) : uint64_t(k);
            const uint64_t a_cols = (transa == HIPBLAS_OP_N) ? uint64_t(k) : uint64_t(m);
            const uint64_t b_rows = (transb == HIPBLAS_OP_N) ? uint64_t(k) : uint64_t(n);
            const uint64_t b_cols = (transb == HIPBLAS_OP_N) ? uint64_t(n) : uint64_t(k);

            bool desc_ok =
                hipblasLtMatmulDescCreate(&entry.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulDescSetAttribute(entry.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) ==
                    HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulDescSetAttribute(entry.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) ==
                    HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&entry.la, Atype, a_rows, a_cols, lda) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&entry.lb, Btype, b_rows, b_cols, ldb) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&entry.lc, Ctype, uint64_t(m), uint64_t(n), ldc) == HIPBLAS_STATUS_SUCCESS;
            if (desc_ok && batch_count > 1) {
                desc_ok = set_layout_batch(entry.la, int32_t(batch_count), stride_a) &&
                          set_layout_batch(entry.lb, int32_t(batch_count), stride_b) &&
                          set_layout_batch(entry.lc, int32_t(batch_count), stride_c);
            }

            bool queried = false;
            if (desc_ok) {
                LtPrefGuard pref;
                const uint64_t max_ws = uint64_t(ws_bytes);
                if (hipblasLtMatmulPreferenceCreate(&pref.h) == HIPBLAS_STATUS_SUCCESS &&
                    hipblasLtMatmulPreferenceSetAttribute(pref.h, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &max_ws, sizeof(max_ws)) == HIPBLAS_STATUS_SUCCESS) {
                    hipblasLtMatmulHeuristicResult_t heur[4]{};
                    int n_res = 0;
                    const hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(
                        handle, entry.desc, entry.la, entry.lb, entry.lc, entry.lc, pref.h, 4, heur, &n_res);
                    if (hs == HIPBLAS_STATUS_SUCCESS || hs == HIPBLAS_STATUS_NOT_SUPPORTED) {
                        queried = true;
                        if (hs == HIPBLAS_STATUS_SUCCESS) {
                            const int lim = std::min(n_res, 4);
                            for (int i = 0; i < lim; ++i) {
                                if (heur[i].state == HIPBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= ws_bytes) {
                                    entry.algo = heur[i].algo;
                                    entry.ws_req = heur[i].workspaceSize;
                                    entry.has_algo = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (entry.has_algo) {
                entry.valid = true;
            } else {
                entry.release_handles();
                // Cache negative result only when setup succeeded and the heuristic genuinely found no algo.
                entry.valid = queried;
            }
        }

        if (!entry.has_algo) return {LtOutcome::Skipped, HIPBLAS_STATUS_SUCCESS};

        void * const exec_ws = (entry.ws_req > 0) ? ws : nullptr;
        const size_t exec_ws_bytes = (entry.ws_req > 0) ? ws_bytes : 0;
        float alpha_f = 0.0f, beta_f = 0.0f;
        const void * exec_alpha = alpha;
        const void * exec_beta = beta;
        if (computeType == HIPBLAS_COMPUTE_16F) {
            alpha_f = load_f16_ptr(alpha);
            beta_f = load_f16_ptr(beta);
            exec_alpha = &alpha_f;
            exec_beta = &beta_f;
        }
        const hipblasStatus_t st = hipblasLtMatmul(
            handle, entry.desc, exec_alpha, A, entry.la, B, entry.lb, exec_beta, C, entry.lc, C, entry.lc,
            &entry.algo, exec_ws, exec_ws_bytes, stream);
        if (st == HIPBLAS_STATUS_SUCCESS) {
            ++hits;
            return {LtOutcome::Succeeded, HIPBLAS_STATUS_SUCCESS};
        }
        // Only fall back to hipBLAS on pre-launch rejections when stream capture was not invalidated
        // and no capture-related sticky error was raised. Never retry after HIPBLAS_STATUS_EXECUTION_FAILED.
        const bool pre_launch_reject =
            st == HIPBLAS_STATUS_NOT_SUPPORTED || st == HIPBLAS_STATUS_ARCH_MISMATCH || st == HIPBLAS_STATUS_INVALID_VALUE;
        const hipError_t le = hipPeekAtLastError();
        const bool capture_err =
            le == hipErrorStreamCaptureInvalidated || le == hipErrorStreamCaptureUnsupported ||
            (capturing && stream_capture_invalidated(stream));
        if (pre_launch_reject && !capture_err) {
            if (le != hipSuccess) (void) hipGetLastError();
            return {LtOutcome::Skipped, HIPBLAS_STATUS_SUCCESS};
        }
        return {LtOutcome::Failed, st};
    }

    bool has_resources() const noexcept { return handle != nullptr || own_ws != nullptr; }
};
#else
struct LtState {
    void * handle = nullptr;
    uint64_t hits = 0;
    void init() noexcept {}
    void destroy() noexcept {}
    bool has_resources() const noexcept { return false; }
};
#endif

}  // namespace

struct Handle {
    int dev = -1;
    cudaStream_t stream = nullptr;
    void * ext_ws = nullptr;
    size_t ext_ws_bytes = 0;
    hipblasHandle_t blas = nullptr;
    LtState lt{};

    Handle() = default;
    ~Handle() {
        if (!blas && !lt.has_resources()) return;
        ScopedDevice dev_guard(dev);
        tqllm_hip_shim::ScopedRelaxedCapture relaxed;
        lt.destroy();
        if (blas) {
            (void) hipblasDestroy(blas);
            blas = nullptr;
        }
    }
    Handle(const Handle &) = delete;
    Handle & operator=(const Handle &) = delete;
};

hipblasStatus_t create(Handle ** out) {
    if (!out) return HIPBLAS_STATUS_INVALID_VALUE;
    *out = nullptr;
    // Handle creation is a load-time operation and must run outside stream capture (both CUDA cuBLAS
    // and ROCm 7.1 rocBLAS/hipBLASLt execute synchronous allocations/memsets during handle init).
    if (!tqllm_hip_shim::capture_table().empty()) return HIPBLAS_STATUS_NOT_INITIALIZED;
    auto h = std::unique_ptr<Handle>(new (std::nothrow) Handle());
    if (!h) return HIPBLAS_STATUS_ALLOC_FAILED;
    if (hipGetDevice(&h->dev) != hipSuccess || h->dev < 0) return HIPBLAS_STATUS_NOT_INITIALIZED;
    hipblasStatus_t st = hipblasCreate(&h->blas);
    if (st != HIPBLAS_STATUS_SUCCESS) return st;
    const cudaStream_t def_s = tqllm_hip_shim::normalize_stream(nullptr);
    if (def_s != nullptr) {
        st = set_stream(h.get(), def_s);
        if (st != HIPBLAS_STATUS_SUCCESS) return st;
    }
    h->lt.init();
    *out = h.release();
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t destroy(Handle * h) {
    if (!h) return HIPBLAS_STATUS_NOT_INITIALIZED;
    hipblasStatus_t st = HIPBLAS_STATUS_SUCCESS;
    {
        ScopedDevice dev_guard(h->dev);
        tqllm_hip_shim::ScopedRelaxedCapture relaxed;
        h->lt.destroy();
        if (h->blas) {
            st = hipblasDestroy(h->blas);
            h->blas = nullptr;
        }
    }
    delete h;
    return st;
}

hipblasStatus_t set_stream(Handle * h, cudaStream_t s) {
    if (!h || !h->blas) return HIPBLAS_STATUS_NOT_INITIALIZED;
    s = tqllm_hip_shim::normalize_stream(s);
    if (s != nullptr && s != hipStreamPerThread && s != hipStreamLegacy) {
        const hipError_t prior = hipPeekAtLastError();
        hipDevice_t sdev = -1;
        if (hipStreamGetDevice(s, &sdev) != hipSuccess) {
            if (prior == hipSuccess) (void) hipGetLastError();
            return HIPBLAS_STATUS_INVALID_VALUE;
        }
        if (int(sdev) != h->dev) return HIPBLAS_STATUS_INVALID_VALUE;
    }
    ScopedDevice dev_guard(h->dev);
    if (!dev_guard.ok) return HIPBLAS_STATUS_EXECUTION_FAILED;
    // rocBLAS hipblasSetStream queries the handle's previous stream internally, which would
    // otherwise invalidate an unrelated sibling stream's active capture on this thread.
    tqllm_hip_shim::ScopedRelaxedCapture relaxed;
    const hipblasStatus_t st = hipblasSetStream(h->blas, s);
    if (st == HIPBLAS_STATUS_SUCCESS) {
        h->stream = s;
        // Match NVIDIA cuBLAS: cublasSetStream resets any user-supplied workspace binding.
        if (h->ext_ws != nullptr || h->ext_ws_bytes != 0) {
            (void) hipblasSetWorkspace(h->blas, nullptr, 0);
            h->ext_ws = nullptr;
            h->ext_ws_bytes = 0;
        }
    }
    return st;
}

hipblasStatus_t set_workspace(Handle * h, void * workspace, size_t bytes) {
    if (!h || !h->blas) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!workspace && bytes != 0) return HIPBLAS_STATUS_INVALID_VALUE;
    // Match cuBLAS's 256-byte workspace alignment contract (also satisfies hipBLASLt's 16-byte requirement).
    if (workspace && (reinterpret_cast<uintptr_t>(workspace) & 255u) != 0u) return HIPBLAS_STATUS_INVALID_VALUE;
    ScopedDevice dev_guard(h->dev);
    if (!dev_guard.ok) return HIPBLAS_STATUS_EXECUTION_FAILED;
    tqllm_hip_shim::ScopedRelaxedCapture relaxed;
    const hipblasStatus_t st = hipblasSetWorkspace(h->blas, workspace, bytes);
    if (st == HIPBLAS_STATUS_SUCCESS) {
        h->ext_ws = workspace;
        h->ext_ws_bytes = workspace ? bytes : 0;
    }
    return st;
}

hipblasStatus_t sgemm(Handle * h, hipblasOperation_t transa, hipblasOperation_t transb,
                      int m, int n, int k, const float * alpha,
                      const float * A, int lda, const float * B, int ldb,
                      const float * beta, float * C, int ldc) {
    if (!h || !h->blas) return HIPBLAS_STATUS_NOT_INITIALIZED;
    ScopedDevice dev_guard(h->dev);
    if (!dev_guard.ok) return HIPBLAS_STATUS_EXECUTION_FAILED;
    if (const auto st = try_tn_sgemm(h->stream, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)) {
        return *st;
    }
    return hipblasSgemm(h->blas, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

hipblasStatus_t gemm_ex(Handle * h, hipblasOperation_t transa, hipblasOperation_t transb,
                        int m, int n, int k, const void * alpha,
                        const void * A, hipDataType Atype, int lda,
                        const void * B, hipDataType Btype, int ldb,
                        const void * beta, void * C, hipDataType Ctype, int ldc,
                        hipblasComputeType_t computeType, hipblasGemmAlgo_t algo) {
    if (!h || !h->blas) return HIPBLAS_STATUS_NOT_INITIALIZED;
    // Surface pre-existing sticky HIP errors before entering hipBLASLt (which calls hipGetLastError()
    // internally during lazy module lookup and could otherwise consume a pending launch error).
    if (hipPeekAtLastError() != hipSuccess) return HIPBLAS_STATUS_EXECUTION_FAILED;
    ScopedDevice dev_guard(h->dev);
    if (!dev_guard.ok) return HIPBLAS_STATUS_EXECUTION_FAILED;
#ifdef TQLLM_HIP_WITH_HIPBLASLT
    const LtStatus lt = h->lt.run(h->stream, h->ext_ws, h->ext_ws_bytes, transa, transb,
                                  m, n, k, alpha, A, Atype, lda, 0, B, Btype, ldb, 0,
                                  beta, C, Ctype, ldc, 0, 1, computeType);
    if (lt.outcome == LtOutcome::Succeeded) return HIPBLAS_STATUS_SUCCESS;
    if (lt.outcome == LtOutcome::Failed) return lt.status;
#endif
    return hipblasGemmEx(h->blas, transa, transb, m, n, k, alpha,
                         A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}

hipblasStatus_t gemm_strided_batched_ex(
    Handle * h, hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k, const void * alpha,
    const void * A, hipDataType Atype, int lda, long long strideA,
    const void * B, hipDataType Btype, int ldb, long long strideB,
    const void * beta, void * C, hipDataType Ctype, int ldc, long long strideC,
    int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo) {
    if (!h || !h->blas) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (hipPeekAtLastError() != hipSuccess) return HIPBLAS_STATUS_EXECUTION_FAILED;
    ScopedDevice dev_guard(h->dev);
    if (!dev_guard.ok) return HIPBLAS_STATUS_EXECUTION_FAILED;
#ifdef TQLLM_HIP_WITH_HIPBLASLT
    const LtStatus lt = h->lt.run(h->stream, h->ext_ws, h->ext_ws_bytes, transa, transb,
                                  m, n, k, alpha, A, Atype, lda, int64_t(strideA),
                                  B, Btype, ldb, int64_t(strideB), beta, C, Ctype, ldc, int64_t(strideC),
                                  batchCount, computeType);
    if (lt.outcome == LtOutcome::Succeeded) return HIPBLAS_STATUS_SUCCESS;
    if (lt.outcome == LtOutcome::Failed) return lt.status;
#endif
    return hipblasGemmStridedBatchedEx(
        h->blas, transa, transb, m, n, k, alpha,
        A, Atype, lda, strideA, B, Btype, ldb, strideB,
        beta, C, Ctype, ldc, strideC, batchCount, computeType, algo);
}

bool lt_active(const Handle * h) noexcept {
    return h && h->lt.handle != nullptr;
}

uint64_t lt_hits(const Handle * h) noexcept {
    return h ? h->lt.hits : 0u;
}

}  // namespace tqllm_hip_blas
