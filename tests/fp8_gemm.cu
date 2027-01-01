// FP8 prefill GEMM vs an FP32 reference (cuBLAS SGEMM on the same FP16 inputs), with outlier weight rows and outlier
// tokens (per-row / per-token scales must keep the other rows accurate), a zero row, and an output column offset.
// Needs FP8 tensor cores (sm_89+); skipped elsewhere.
#include "fp8_gemm.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <random>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char * what, double v) {
    std::printf("%-58s %.5f %s\n", what, v, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
}  // namespace

int main() {
    if (!tqllm_cuda::Fp8Gemm::supported()) { std::puts("fp8_gemm: skipped (no FP8 tensor cores)"); return 0; }
    const int N = 1024, K = 5120, M = 200, LDO = 3 * N, OFF = N;  // output written at column OFF of a wider buffer
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<__half> hw(size_t(N) * K), hx(size_t(M) * K);
    for (int n = 0; n < N; ++n) {
        const float s = n == 5 ? 0.f : n % 97 == 3 ? 2.f : 0.02f;  // row 5 zero, a few outlier rows 100x larger
        for (int k = 0; k < K; ++k) hw[size_t(n) * K + k] = __float2half(s * g(rng));
    }
    for (int m = 0; m < M; ++m) {
        const float s = m % 50 == 7 ? 30.f : 1.f;  // outlier tokens (massive activations)
        for (int k = 0; k < K; ++k) hx[size_t(m) * K + k] = __float2half(s * g(rng) * (k % 512 == 1 ? 20.f : 1.f));
    }
    __half *dw, *dx, *dy;
    float *fw, *fx, *fy;
    cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dy, size_t(M) * LDO * 2);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, size_t(M) * LDO * 2);
    std::vector<float> w32(hw.size()), x32(hx.size());
    for (size_t i = 0; i < hw.size(); ++i) w32[i] = __half2float(hw[i]);
    for (size_t i = 0; i < hx.size(); ++i) x32[i] = __half2float(hx[i]);
    cudaMalloc(&fw, w32.size() * 4); cudaMalloc(&fx, x32.size() * 4); cudaMalloc(&fy, size_t(M) * N * 4);
    cudaMemcpy(fw, w32.data(), w32.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(fx, x32.data(), x32.size() * 4, cudaMemcpyHostToDevice);
    cublasHandle_t b;
    cublasCreate(&b);
    const float one = 1.f, zero = 0.f;
    cublasSetMathMode(b, CUBLAS_PEDANTIC_MATH);
    cublasSgemm(b, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, fw, K, fx, K, &zero, fy, N);

    tqllm_cuda::Fp8Gemm f8;
    f8.init(size_t(N) * K, size_t(M) * K, N, M);
    f8.run(dw, N, K, dx, K, M, dy + OFF, LDO, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL: CUDA error"); return 1; }

    std::vector<float> ref(size_t(M) * N);
    std::vector<__half> got(size_t(M) * LDO);
    cudaMemcpy(ref.data(), fy, ref.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), dy, got.size() * 2, cudaMemcpyDeviceToHost);
    float ref_max = 0.f;
    for (float v : ref) ref_max = std::fmax(ref_max, std::fabs(v));
    check(ref_max < 60000.f, "reference fits FP16 (as the FP16 prefill path requires)", ref_max);
    // relative error per output row-group: normal rows x normal tokens, outlier rows, outlier tokens
    double e[3] = {}, r[3] = {};
    bool untouched = true, zero_row = true, finite = true;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < LDO; ++n) {
            const float v = __half2float(got[size_t(m) * LDO + n]);
            if (n < OFF || n >= OFF + N) { untouched &= v == 0.f; continue; }
            const int c = n - OFF;
            finite &= std::isfinite(v);
            if (c == 5) { zero_row &= v == 0.f; continue; }
            const double d = double(v) - ref[size_t(m) * N + c], t = ref[size_t(m) * N + c];
            const int grp = c % 97 == 3 ? 1 : m % 50 == 7 ? 2 : 0;
            e[grp] += d * d; r[grp] += t * t;
        }
    check(finite, "all outputs finite", 0);
    check(untouched, "columns outside [OFF, OFF + N) untouched", 0);
    check(zero_row, "zero weight row gives zeros", 0);
    // E4M3 has 3 mantissa bits: per-product relative error ~2^-4, the dot product averages it down to a few percent
    const double rel0 = std::sqrt(e[0] / r[0]), rel1 = std::sqrt(e[1] / r[1]), rel2 = std::sqrt(e[2] / r[2]);
    check(rel0 < 0.05, "relative error, normal rows x normal tokens", rel0);
    check(rel1 < 0.05, "relative error, outlier weight rows", rel1);
    check(rel2 < 0.05, "relative error, outlier tokens", rel2);
    // split form, as the engine uses it: X quantised once, resident weights (second call without the FP16 copy),
    // unscaled GEMM, scales applied by the fused BF16 conversion -> must match run() exactly
    {
        tqllm_cuda::Fp8Gemm g;
        g.init(size_t(N) * K, size_t(M) * K, N, M,
               size_t(N) * K + std::max<size_t>(size_t(N) * 4, tqllm_cuda::Fp8Gemm::mxfp8_scale_bytes(N, K)));
        float * sw_all;
        __half * yc;
        __nv_bfloat16 * yb;
        cudaMalloc(&sw_all, size_t(N) * 4); cudaMalloc(&yc, size_t(M) * N * 2); cudaMalloc(&yb, size_t(M) * N * 2);
        g.quant_x(dx, K, M, K, nullptr);
        g.gemm(dw, dw, N, K, M, yc, N, sw_all, nullptr);           // first call: quantise and keep
        const bool kept = g.cached(dw);
        g.gemm(dw, nullptr, N, K, M, yc, N, sw_all, nullptr);      // second: resident, no FP16 weights
        tqllm_cuda::fp8_h_to_bf16_scaled(yc, yb, M, N, sw_all, g.sx(), tqllm_cuda::Fp8Gemm::kMul, nullptr);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hb(size_t(M) * N);
        cudaMemcpy(hb.data(), yb, hb.size() * 2, cudaMemcpyDeviceToHost);
        double maxd = 0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                const double a = __bfloat162float(hb[size_t(m) * N + n]), b = __half2float(got[size_t(m) * LDO + OFF + n]);
                maxd = std::max(maxd, std::fabs(a - b) / (std::fabs(b) + 1e-3));
            }
        check(kept, "weights kept resident after the first call", 0);
        check(maxd < 0.01, "split + resident + fused BF16 conversion vs run() (max rel diff, BF16 rounding)", maxd);
        if (g.mxfp8()) {
            g.gemm_bf16(dw, nullptr, N, K, M, yb, N, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(hb.data(), yb, hb.size() * 2, cudaMemcpyDeviceToHost);
            double md_bf = 0;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    const double a = __bfloat162float(hb[size_t(m) * N + n]), b = __half2float(got[size_t(m) * LDO + OFF + n]);
                    md_bf = std::max(md_bf, std::fabs(a - b) / (std::fabs(b) + 1e-3));
                }
            check(md_bf < 0.01, "MXFP8 direct BF16 output vs run() (max rel diff)", md_bf);
            float * yf = nullptr;
            cudaMalloc(&yf, size_t(M) * N * sizeof(float));
            g.gemm_f32(dw, nullptr, N, K, M, yf, N, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> hf(size_t(M) * N);
            cudaMemcpy(hf.data(), yf, hf.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(yf);
            double md_f32 = 0;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    const double a = hf[size_t(m) * N + n], b = __half2float(got[size_t(m) * LDO + OFF + n]);
                    md_f32 = std::max(md_f32, std::fabs(a - b) / (std::fabs(b) + 1e-3));
                }
            check(md_f32 < 0.01, "MXFP8 direct F32 output vs run() (max rel diff)", md_f32);
        }
        // verify-sized batches (--draft-max > 7 on GB10: 9-16 tree columns reach the prefill GEMM): every token count
        // must run and match run() on the same tokens
        for (int t : {9, 11, 13, 15, 16, 17}) {
            bool threw = false;
            try {
                g.quant_x(dx, K, t, K, nullptr);
                g.gemm(dw, nullptr, N, K, t, yc, N, sw_all, nullptr);
                tqllm_cuda::fp8_h_to_bf16_scaled(yc, yb, t, N, sw_all, g.sx(), tqllm_cuda::Fp8Gemm::kMul, nullptr);
                cudaDeviceSynchronize();
            } catch (const std::exception & e) {
                threw = true;
                std::printf("  %d tokens: %s\n", t, e.what());
            }
            double md = 1e30;
            if (!threw) {
                cudaMemcpy(hb.data(), yb, size_t(t) * N * 2, cudaMemcpyDeviceToHost);
                md = 0;
                for (int m = 0; m < t; ++m)
                    for (int n = 0; n < N; ++n) {
                        const double a = __bfloat162float(hb[size_t(m) * N + n]), b = __half2float(got[size_t(m) * LDO + OFF + n]);
                        md = std::max(md, std::fabs(a - b) / (std::fabs(b) + 1e-3));
                    }
            }
            char what[96];
            std::snprintf(what, sizeof what, "%d-token batch runs and matches run() (max rel diff)", t);
            check(!threw && md < 0.01, what, md);
        }
    }
    // the 27B shape that failed on GB10 with --draft-max 10 (2026-10-09: "matmul rows 16384 k 5120 tok 16 ... status 14"),
    // engine sizing (max tokens of a prefill chunk), resident weights, a verify-sized batch after a prefill-sized one
    {
        const int R = 16384, KK = 5120, T = 16, MAXT = 4096;
        std::vector<__half> w2(size_t(R) * KK), x2(size_t(MAXT) * KK);
        for (auto & v : w2) v = __float2half(0.02f * g(rng));
        for (auto & v : x2) v = __float2half(g(rng));
        __half *dw2, *dx2, *y2;
        float * sw2;
        cudaMalloc(&dw2, w2.size() * 2); cudaMalloc(&dx2, x2.size() * 2); cudaMalloc(&y2, size_t(MAXT) * R * 2); cudaMalloc(&sw2, size_t(R) * 4);
        cudaMemcpy(dw2, w2.data(), w2.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx2, x2.data(), x2.size() * 2, cudaMemcpyHostToDevice);
        tqllm_cuda::Fp8Gemm g2;
        g2.init(size_t(R) * KK, size_t(MAXT) * KK, R, MAXT,
                size_t(R) * KK + std::max<size_t>(size_t(R) * 4, tqllm_cuda::Fp8Gemm::mxfp8_scale_bytes(R, KK)));
        for (int t : {MAXT, T, 9, 12}) {
            std::string err;
            try {
                g2.quant_x(dx2, KK, t, KK, nullptr);
                g2.gemm(dw2, dw2, R, KK, t, y2, R, sw2, nullptr);
                cudaDeviceSynchronize();
            } catch (const std::exception & e) {
                err = e.what();
            }
            char what[128];
            std::snprintf(what, sizeof what, "27B shape %d x %d, %d tokens runs%s%s", R, KK, t, err.empty() ? "" : ": ", err.c_str());
            check(err.empty(), what, 0);
        }
        // verify steps are captured into CUDA graphs: a token count first seen during capture must still run (the
        // per-shape algorithm timing cannot synchronise inside a capture), and the replayed graph must match an
        // uncaptured call on the same inputs
        {
            const int t = 10;
            cudaStream_t cs;
            cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
            std::string err;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            try {
                cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
                g2.quant_x(dx2, KK, t, KK, cs);
                g2.gemm(dw2, nullptr, R, KK, t, y2, R, sw2, cs);
            } catch (const std::exception & e) {
                err = e.what();
            }
            const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
            if (err.empty() && ce != cudaSuccess) err = std::string("capture: ") + cudaGetErrorString(ce);
            if (err.empty() && cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) err = "graph instantiate failed";
            std::vector<__half> a(size_t(t) * R), b(size_t(t) * R);
            if (err.empty()) {
                cudaGraphLaunch(exec, cs);
                cudaStreamSynchronize(cs);
                cudaMemcpy(a.data(), y2, a.size() * 2, cudaMemcpyDeviceToHost);
                g2.quant_x(dx2, KK, t, KK, cs);
                g2.gemm(dw2, nullptr, R, KK, t, y2, R, sw2, cs);
                cudaStreamSynchronize(cs);
                cudaMemcpy(b.data(), y2, b.size() * 2, cudaMemcpyDeviceToHost);
            }
            cudaGetLastError();
            const bool same = err.empty() && std::memcmp(a.data(), b.data(), a.size() * 2) == 0;
            char what[160];
            std::snprintf(what, sizeof what, "new shape (%d tokens) inside graph capture runs, replay == direct%s%s", t,
                          err.empty() ? "" : ": ", err.c_str());
            check(same, what, 0);
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            cudaStreamDestroy(cs);
        }
        // #260 review: scratch_bytes() excludes res_used_, evict_res_to() frees resident weights down to budget,
        // shrink_to() shrinks Full -> Compact cleanly, and OOM during growth never double-frees in ~Fp8Gemm().
        {
            tqllm_cuda::Fp8Gemm sg;
            check(sg.scratch_bytes() == 0 && sg.device_bytes() == 0, "uninitialized Fp8Gemm reports 0 scratch/device bytes", 0);
            const size_t w_sz = size_t(R) * KK, x_sz = size_t(512) * KK;
            const size_t res_cap = w_sz + tqllm_cuda::Fp8Gemm::mxfp8_scale_bytes(R, KK) + R * 4 + 262144;
            sg.init(w_sz, x_sz, R, 512, res_cap * 2, tqllm_cuda::Fp8Gemm::kDefaultWsBytes);
            const size_t scr0 = sg.scratch_bytes();
            check(scr0 > 0 && sg.device_bytes() == scr0 && sg.resident_used() == 0, "scratch_bytes equals device_bytes before res_", 0);
            sg.quant_x(dx2, KK, 256, KK, nullptr);
            sg.gemm(dw2, dw2, R, KK, 256, y2, R, sw2, nullptr);
            cudaDeviceSynchronize();
            const size_t res_used = sg.resident_used();
            check(res_used > 0 && sg.scratch_bytes() == scr0 && sg.device_bytes() == scr0 + res_used,
                  "scratch_bytes excludes res_used_ after caching weight", double(res_used));
            const size_t evicted = sg.evict_res_to(0);
            check(evicted == res_used && sg.resident_used() == 0 && !sg.cached(dw2) && sg.scratch_bytes() == scr0,
                  "evict_res_to(0) frees only res_ and preserves Full scratch", double(evicted));
            check(sg.evict_res_to(0) == 0, "evict_res_to(0) is a no-op when res_used == 0", 0);
            const size_t shrank = sg.shrink_to(w_sz, size_t(256) * KK, R, 512, 0, tqllm_cuda::Fp8Gemm::kCompactWsBytes);
            check(shrank > 0 && sg.scratch_bytes() < scr0 && sg.scratch_bytes() == scr0 - shrank,
                  "shrink_to shrinks Full -> Compact scratch after evict_res_to", double(shrank));
            check(sg.shrink_to(w_sz, size_t(256) * KK, R, 512, 0, tqllm_cuda::Fp8Gemm::kCompactWsBytes) == 0,
                  "shrink_to is a no-op when already Compact", 0);
            sg.quant_x(dx2, KK, 128, KK, nullptr);
            sg.gemm(dw2, dw2, R, KK, 128, y2, R, sw2, nullptr);
            check(cudaDeviceSynchronize() == cudaSuccess, "GEMM succeeds after shrink_to Full -> Compact", 0);
            // Separate head_fp8 instance survives releasing transient prefill instance when free VRAM is ample.
            {
                auto head_g = std::make_unique<tqllm_cuda::Fp8Gemm>();
                head_g->init(w_sz, x_sz, R, 512, res_cap * 2, tqllm_cuda::Fp8Gemm::kDefaultWsBytes);
                head_g->quant_x(dx2, KK, 64, KK, nullptr);
                head_g->gemm(dw2, dw2, R, KK, 64, y2, R, sw2, nullptr);
                cudaDeviceSynchronize();
                const size_t head_res = head_g->resident_used();
                auto pref_g = std::make_unique<tqllm_cuda::Fp8Gemm>();
                pref_g->init(w_sz, x_sz, R, 512, 0, tqllm_cuda::Fp8Gemm::kCompactWsBytes);
                pref_g.reset();
                check(head_g && head_g->cached(dw2) && head_g->resident_used() == head_res,
                      "cached head Fp8Gemm survives releasing transient prefill Fp8Gemm", double(head_res));
                head_g->quant_x(dx2, KK, 64, KK, nullptr);
                head_g->gemm(dw2, nullptr, R, KK, 64, y2, R, sw2, nullptr);
                check(cudaDeviceSynchronize() == cudaSuccess, "cached head Fp8Gemm runs without re-quantizing", 0);
            }
            // OOM safety: impossible growth throws without double-freeing previously freed x8_ on destruction.
            bool threw_oom = false;
            try {
                uint8_t * ox8 = nullptr, * osx = nullptr;
                (void) sg.prepare_prequant_x(1 << 28, KK, &ox8, &osx);
            } catch (const std::exception &) {
                threw_oom = true;
                cudaGetLastError();
            }
            check(!sg.mxfp8() || threw_oom, "oversized prepare_prequant_x throws cleanly without double-free", 0);
        }
        cudaFree(dw2); cudaFree(dx2); cudaFree(y2); cudaFree(sw2);
    }
    // #666: MXFP8 algorithm selection must be deterministic across runs, capture vs eager, and request history.
    if (tqllm_cuda::Fp8Gemm::mxfp8_supported()) {
        const int R3 = 2048, K3 = 4096, MAXT3 = 2048;
        std::vector<__half> w3(size_t(R3) * K3), x3(size_t(MAXT3) * K3);
        for (auto & v : w3) v = __float2half(0.02f * g(rng));
        for (auto & v : x3) v = __float2half(g(rng));
        __half * dw3 = nullptr, * dx3 = nullptr;
        float * y3a = nullptr, * y3b = nullptr;
        auto has_nonzero = [](const std::vector<float> & v) {
            for (float x : v) if (x != 0.f) return true;
            return false;
        };
        const bool alloc_ok =
            cudaMalloc(&dw3, w3.size() * 2) == cudaSuccess &&
            cudaMalloc(&dx3, x3.size() * 2) == cudaSuccess &&
            cudaMalloc(&y3a, size_t(MAXT3) * R3 * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&y3b, size_t(MAXT3) * R3 * sizeof(float)) == cudaSuccess &&
            cudaMemcpy(dw3, w3.data(), w3.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dx3, x3.data(), x3.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
        check(alloc_ok, "#666: MXFP8 determinism test allocations", 0);
        if (alloc_ok) {
            const size_t res_cap3 = size_t(R3) * K3 + tqllm_cuda::Fp8Gemm::mxfp8_scale_bytes(R3, K3) + size_t(R3) * 4 + 262144;

            // 1) Eager vs CUDA graph capture at tok=256 must select the same deterministic heuristic.
            {
                const int t = 256;
                tqllm_cuda::Fp8Gemm g_eager, g_cap;
                g_eager.init(size_t(R3) * K3, size_t(MAXT3) * K3, R3, MAXT3, res_cap3);
                g_cap.init(size_t(R3) * K3, size_t(MAXT3) * K3, R3, MAXT3, res_cap3);
                std::string err;
                cudaStream_t cs = nullptr;
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                std::vector<float> a(size_t(t) * R3), b(size_t(t) * R3);
                try {
                    if (cudaMemset(y3a, 0, a.size() * sizeof(float)) != cudaSuccess ||
                        cudaMemset(y3b, 0, b.size() * sizeof(float)) != cudaSuccess) {
                        err = "memset failed";
                    }
                    g_eager.quant_x(dx3, K3, t, K3, nullptr);
                    g_eager.gemm_f32(dw3, dw3, R3, K3, t, y3a, R3, nullptr);
                    // Pre-cache weight residency before stream capture (key at t=1 differs from t=256).
                    g_cap.quant_x(dx3, K3, 1, K3, nullptr);
                    g_cap.gemm_f32(dw3, dw3, R3, K3, 1, y3b, R3, nullptr);
                    if (cudaDeviceSynchronize() != cudaSuccess && err.empty()) err = "eager sync failed";
                    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess && err.empty()) {
                        err = "stream create failed";
                    } else if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                        if (err.empty()) err = "begin capture failed";
                    } else {
                        try {
                            g_cap.quant_x(dx3, K3, t, K3, cs);
                            g_cap.gemm_f32(dw3, nullptr, R3, K3, t, y3b, R3, cs);
                        } catch (const std::exception & e) {
                            err = e.what();
                        }
                        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
                        if (err.empty() && ce != cudaSuccess) err = std::string("end capture: ") + cudaGetErrorString(ce);
                    }
                    if (err.empty() && cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) err = "graph instantiate failed";
                    if (err.empty() && cudaMemsetAsync(y3b, 0, b.size() * sizeof(float), cs) != cudaSuccess) err = "memset capture failed";
                    if (err.empty() && cudaGraphLaunch(exec, cs) != cudaSuccess) err = "graph launch failed";
                    if (err.empty() && cudaStreamSynchronize(cs) != cudaSuccess) err = "capture sync failed";
                    if (err.empty() && cudaMemcpy(a.data(), y3a, a.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "memcpy y3a failed";
                    }
                    if (err.empty() && cudaMemcpy(b.data(), y3b, b.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "memcpy y3b failed";
                    }
                } catch (const std::exception & e) {
                    if (err.empty()) err = e.what();
                }
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                if (graph) cudaGraphDestroy(graph);
                if (cs) cudaStreamDestroy(cs);
                const bool ok = err.empty() && has_nonzero(a) && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
                check(ok, "#666: MXFP8 eager == CUDA graph capture at tok=256", 0);
            }

            // 2) Cross-request history independence: tok=255 alone must match tok=255 after tok=256.
            {
                tqllm_cuda::Fp8Gemm g_solo, g_hist;
                g_solo.init(size_t(R3) * K3, size_t(MAXT3) * K3, R3, MAXT3, res_cap3);
                g_hist.init(size_t(R3) * K3, size_t(MAXT3) * K3, R3, MAXT3, res_cap3);
                std::vector<float> a(size_t(255) * R3), b(size_t(255) * R3);
                bool ok = cudaMemset(y3a, 0, a.size() * sizeof(float)) == cudaSuccess &&
                          cudaMemset(y3b, 0, size_t(256) * R3 * sizeof(float)) == cudaSuccess;
                try {
                    g_solo.quant_x(dx3, K3, 255, K3, nullptr);
                    g_solo.gemm_f32(dw3, dw3, R3, K3, 255, y3a, R3, nullptr);
                    g_hist.quant_x(dx3, K3, 256, K3, nullptr);
                    g_hist.gemm_f32(dw3, dw3, R3, K3, 256, y3b, R3, nullptr);
                    ok = ok && cudaMemset(y3b, 0, size_t(256) * R3 * sizeof(float)) == cudaSuccess;
                    g_hist.quant_x(dx3, K3, 255, K3, nullptr);
                    g_hist.gemm_f32(dw3, dw3, R3, K3, 255, y3b, R3, nullptr);
                    ok = ok && cudaDeviceSynchronize() == cudaSuccess &&
                         cudaMemcpy(a.data(), y3a, a.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                         cudaMemcpy(b.data(), y3b, b.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                         has_nonzero(a) &&
                         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
                } catch (const std::exception &) {
                    ok = false;
                }
                cudaGetLastError();
                check(ok, "#666: MXFP8 tok=255 independent of prior tok=256", 0);
            }

            // 3) Repeated independent instances at tok=512 and tok=2048 must be bit-identical.
            for (int t : {512, 2048}) {
                std::vector<float> ref(size_t(t) * R3), cur(size_t(t) * R3);
                bool all_eq = true;
                for (int run = 0; run < 4; ++run) {
                    tqllm_cuda::Fp8Gemm gr;
                    gr.init(size_t(R3) * K3, size_t(MAXT3) * K3, R3, MAXT3, res_cap3);
                    try {
                        if (cudaMemset(y3a, 0, ref.size() * sizeof(float)) != cudaSuccess) all_eq = false;
                        gr.quant_x(dx3, K3, t, K3, nullptr);
                        gr.gemm_f32(dw3, dw3, R3, K3, t, y3a, R3, nullptr);
                        if (cudaDeviceSynchronize() != cudaSuccess ||
                            cudaMemcpy(run == 0 ? ref.data() : cur.data(), y3a, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                            all_eq = false;
                        }
                    } catch (const std::exception &) {
                        all_eq = false;
                    }
                    cudaGetLastError();
                    if (run == 0 && !has_nonzero(ref)) all_eq = false;
                    if (run > 0 && std::memcmp(ref.data(), cur.data(), ref.size() * sizeof(float)) != 0) all_eq = false;
                }
                char what[96];
                std::snprintf(what, sizeof what, "#666: MXFP8 4 independent runs bit-identical at tok=%d", t);
                check(all_eq, what, 0);
            }
        }

        cudaFree(dw3); cudaFree(dx3); cudaFree(y3a); cudaFree(y3b);
    }
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::puts("fp8_gemm: ok");
    return 0;
}
