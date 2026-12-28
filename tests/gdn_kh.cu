// Key-head gated-delta prefill vs the per-token kernel at the Flash-Next shape: max relative error of the outputs and the
// final state, and the time per call of both. Exit 1 when the error exceeds 1e-3.
#include "qwen4exp_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
static float rel(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY; num = std::max(num, double(std::fabs(a[i] - b[i]))); den = std::max(den, double(std::fabs(a[i]))); }
    return float(num / std::max(den, 1e-12));
}
int main() {
    const int kh = 16, dim = 128; const float eps = 1e-6f;
    bool ok = true;
    for (int vh : {32, 48}) {
    const int channels = (2 * kh + vh) * dim;
    for (int n : {64, 200, 1024, 2048}) {
        std::vector<float> x(size_t(n) * channels), a(size_t(n) * vh), b(size_t(n) * vh), neg(vh), bias(vh), st(size_t(vh) * dim * dim);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.7f * std::sin(float(i) * .0137f + n) + 0.2f * std::cos(float(i) * .00071f);
        for (size_t i = 0; i < a.size(); ++i) { a[i] = .9f * std::cos(float(i) * 1.3f); b[i] = .8f * std::sin(float(i) * .7f); }
        for (int i = 0; i < vh; ++i) { neg[i] = -.2f - .017f * i; bias[i] = .1f * std::cos(float(i)); }
        for (size_t i = 0; i < st.size(); ++i) st[i] = .05f * std::sin(float(i) * .021f);
        float *dx, *da, *db, *dn, *dw, *ds, *dnext, *dy;
        cudaMalloc(&dx, x.size() * 4); cudaMalloc(&da, a.size() * 4); cudaMalloc(&db, b.size() * 4); cudaMalloc(&dn, vh * 4);
        cudaMalloc(&dw, vh * 4); cudaMalloc(&ds, st.size() * 4); cudaMalloc(&dnext, st.size() * 4); cudaMalloc(&dy, size_t(n) * vh * dim * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(da, a.data(), a.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db, b.data(), b.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dn, neg.data(), vh * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, bias.data(), vh * 4, cudaMemcpyHostToDevice); cudaMemcpy(ds, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
        std::vector<float> y[2], nx[2]; float us[2];
        for (int mode = 0; mode < 2; ++mode) {
            tqllm_cuda::fn_gdn_set_chunk_min(0); tqllm_cuda::fn_gdn_set_kh(mode);
            tqllm_cuda::fn_gdn(dx, da, db, dn, dw, ds, dnext, dy, kh, vh, dim, n, eps, nullptr);
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
            y[mode].resize(size_t(n) * vh * dim); nx[mode].resize(st.size());
            cudaMemcpy(y[mode].data(), dy, y[mode].size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(nx[mode].data(), dnext, nx[mode].size() * 4, cudaMemcpyDeviceToHost);
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            const int reps = 20; cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) tqllm_cuda::fn_gdn(dx, da, db, dn, dw, ds, dnext, dy, kh, vh, dim, n, eps, nullptr);
            cudaEventRecord(e1); cudaEventSynchronize(e1); float ms = 0; cudaEventElapsedTime(&ms, e0, e1); us[mode] = 1000.f * ms / reps;
        }
        const float ey = rel(y[0], y[1]), es = rel(nx[0], nx[1]);
        ok = ok && ey < 1e-3f && es < 1e-3f;
        std::printf("GDN n=%d per-token %.1f us, key-head %.1f us (%.1fx); max rel err out %.2e, state %.2e\n", n, us[0], us[1], us[0] / us[1], ey, es);
        if (vh == 2 * kh) for (int m : {256, 1000, n}) {  // the tensor-core scan: whole chunks, a short last chunk, value heads grouped by key head or not
            if (m > n || n < 1024) continue;
            for (int v = 0; v < 4; ++v) {
                const bool grouped = v & 1, hard = v & 2;  // hard: every fifth token clears the state (a decay near 0), as real text does
                std::vector<float> ah(a); if (hard) for (size_t i = 0; i < ah.size(); ++i) if (i / vh % 5 == 2) ah[i] = 300.f;
                cudaMemcpy(da, ah.data(), ah.size() * 4, cudaMemcpyHostToDevice);
                std::vector<float> yr[2], sr[2]; tqllm_cuda::fn_gdn_set_kh(1);
                for (int fast = 0; fast < 2; ++fast) {
                    cudaMemset(dy, 0xff, size_t(m) * vh * dim * 4); cudaMemset(dnext, 0xff, st.size() * 4);  // NaN: a value that is not written fails
                    tqllm_cuda::fn_gdn(dx, da, db, dn, dw, ds, dnext, dy, kh, vh, dim, m, eps, nullptr, false, grouped, fast != 0);
                    if (cudaDeviceSynchronize() != cudaSuccess) return 1;
                    yr[fast].resize(size_t(m) * vh * dim); sr[fast].resize(st.size());
                    cudaMemcpy(yr[fast].data(), dy, yr[fast].size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(sr[fast].data(), dnext, sr[fast].size() * 4, cudaMemcpyDeviceToHost);
                }
                const float eo = rel(yr[0], yr[1]), en = rel(sr[0], sr[1]);
                ok = ok && eo < 2e-3f && en < 2e-3f;  // false for NaN too
                std::printf("GDN n=%d grouped %d cleared %d tensor-core scan: max rel err out %.2e, state %.2e\n", m, int(grouped), int(hard), eo, en);
            }
        }
        if (n == 64) {
            std::vector<__half> st_h(st.size());
            for (size_t i = 0; i < st.size(); ++i) st_h[i] = __float2half_rn(st[i]);
            float * dsh = nullptr, * dnh = nullptr;
            cudaMalloc(&dsh, st_h.size() * sizeof(__half));
            cudaMalloc(&dnh, st_h.size() * sizeof(__half));
            cudaMemcpy(dsh, st_h.data(), st_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
            std::vector<float> yh[2], nh[2];
            for (int mode = 0; mode < 2; ++mode) {
                tqllm_cuda::fn_gdn_set_chunk_min(0);
                tqllm_cuda::fn_gdn_set_kh(mode);
                tqllm_cuda::fn_gdn(dx, da, db, dn, dw, dsh, dnh, dy, kh, vh, dim, n, eps, nullptr, true);
                if (cudaDeviceSynchronize() != cudaSuccess) return 1;
                yh[mode].resize(size_t(n) * vh * dim);
                std::vector<__half> raw(st.size());
                cudaMemcpy(yh[mode].data(), dy, yh[mode].size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(raw.data(), dnh, raw.size() * sizeof(__half), cudaMemcpyDeviceToHost);
                nh[mode].resize(st.size());
                for (size_t i = 0; i < st.size(); ++i) nh[mode][i] = __half2float(raw[i]);
            }
            const float ey16 = rel(yh[0], yh[1]), es16 = rel(nh[0], nh[1]);
            const float ey_ref = rel(y[0], yh[1]), es_ref = rel(nx[0], nh[1]);
            ok = ok && ey16 < 1e-3f && es16 < 1e-3f && ey_ref < 5e-3f && es_ref < 5e-3f;
            std::printf("GDN n=%d state_f16 kh vs per-token out %.2e state %.2e | vs f32 out %.2e state %.2e\n", n, ey16, es16, ey_ref, es_ref);
            cudaFree(dsh); cudaFree(dnh);
        }
        cudaFree(dx); cudaFree(da); cudaFree(db); cudaFree(dn); cudaFree(dw); cudaFree(ds); cudaFree(dnext); cudaFree(dy);
    }
    }
    // values outside the FP16 range: the last token flips the state (update -2v); 40000: only the update overflows, 100000: the
    // state too, 1e-9: both would round to 0
    for (float big : {40000.f, 100000.f, 1e-9f}) {
        const int vh = 32, n = 256, channels = (2 * kh + vh) * dim; const size_t ns = size_t(vh) * dim * dim, no = size_t(n) * vh * dim;
        std::vector<float> x(size_t(n) * channels), a(size_t(n) * vh, -30.f), b(size_t(n) * vh, 30.f), neg(vh, -1.f), bias(vh), st(ns);
        for (int t = n - 2; t < n; ++t) {
            float * r = &x[size_t(t) * channels];
            for (int h = 0; h < kh; ++h) { r[h * dim] = 1.f; r[(kh + h) * dim] = t == n - 2 ? 1.f : -1.f; }
            for (int h = 0; h < vh; ++h) r[(2 * kh + h) * dim] = big;
        }
        auto up = [](const std::vector<float> & v) { float * p; cudaMalloc(&p, v.size() * 4); cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice); return p; };
        float * dx = up(x), * da = up(a), * db = up(b), * dn = up(neg), * dw = up(bias), * ds = up(st), * dnext = up(st), * dy; cudaMalloc(&dy, no * 4);
        std::vector<float> y[2], nx[2]; tqllm_cuda::fn_gdn_set_kh(1);
        for (int fast = 0; fast < 2; ++fast) {
            cudaMemset(dy, 0xff, no * 4); cudaMemset(dnext, 0xff, ns * 4); y[fast].resize(no); nx[fast].resize(ns);
            tqllm_cuda::fn_gdn(dx, da, db, dn, dw, ds, dnext, dy, kh, vh, dim, n, eps, nullptr, false, false, fast != 0);
            cudaMemcpy(y[fast].data(), dy, no * 4, cudaMemcpyDeviceToHost); cudaMemcpy(nx[fast].data(), dnext, ns * 4, cudaMemcpyDeviceToHost);
        }
        const float eo = rel(y[0], y[1]), en = rel(nx[0], nx[1]); ok = ok && eo < 2e-3f && en < 2e-3f && nx[0][0] < -.97f * big;
        std::printf("GDN value %g: state %g, max rel err out %.2e, state %.2e\n", big, nx[1][0], eo, en);
        for (float * p : {dx, da, db, dn, dw, ds, dnext, dy}) cudaFree(p);
    }
    std::printf(ok ? "GDN_KH PASS\n" : "GDN_KH FAIL\n");
    return ok ? 0 : 1;
}
