// INT8 prefill GEMM (Ampere) vs an FP32 reference (cuBLAS SGEMM on the same FP16 inputs), with outlier weight rows and outlier
// tokens (per-row / per-token scales must keep the other rows accurate), a zero row, and an output column offset.
// Needs an sm_8x GPU without FP8 (Ampere); skipped elsewhere.
#include "int8_gemm.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char * what, double v) {
    std::printf("%-58s %.5f %s\n", what, v, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
}  // namespace

int main() {
    if (!tqllm_cuda::Int8Gemm::supported()) { std::puts("int8_gemm: skipped (no int8 tensor cores)"); return 0; }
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
        for (int k = 0; k < K; ++k) hx[size_t(m) * K + k] = __float2half(s * g(rng) * (k % 512 == 1 ? 3.5f : 1.f)  /* channel outliers after the engine's 32-group rotation (x20 / sqrt(32)) */);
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

    tqllm_cuda::Int8Gemm g8;
    g8.init(size_t(N) * K, size_t(M) * K, N, M);
    int32_t * acc; float * sw_all; __nv_bfloat16 * yb; float * yf;
    cudaMalloc(&acc, size_t(M) * LDO * 4); cudaMalloc(&sw_all, size_t(LDO) * 4);
    cudaMalloc(&yb, size_t(M) * LDO * 2); cudaMalloc(&yf, size_t(M) * LDO * 4);
    cudaMemset(acc, 0, size_t(M) * LDO * 4); cudaMemset(sw_all, 0, size_t(LDO) * 4);
    g8.quant_x(dx, K, M, K, nullptr);
    g8.gemm(dw, N, K, M, acc + OFF, LDO, sw_all + OFF, nullptr);
    tqllm_cuda::int8_i32_to_h_scaled(acc, dy, M, LDO, sw_all, g8.sx(), nullptr);
    tqllm_cuda::int8_i32_to_bf16_scaled(acc, yb, M, LDO, sw_all, g8.sx(), nullptr);
    tqllm_cuda::int8_i32_to_f32_scaled(acc, yf, M, LDO, sw_all, g8.sx(), nullptr);
    // In-place aliasing check: overwrite acc in place as float* and verify bit-identical to out-of-place yf.
    tqllm_cuda::int8_i32_to_f32_scaled(acc, reinterpret_cast<float *>(acc), M, LDO, sw_all, g8.sx(), nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL: CUDA error"); return 1; }
    // a shape larger than init() reserved is refused by name; before, cuBLAS read past the buffer
    auto refused = [&](auto && call) { try { call(); } catch (const std::invalid_argument &) { return true; } return false; };
    check(refused([&] { g8.quant_x(dx, K, M + 1, K, nullptr); }), "more tokens than reserved are refused", 0);
    check(refused([&] { g8.quant_x(dx, 2 * K, M, 2 * K, nullptr); }), "wider input than reserved is refused", 0);
    check(refused([&] { g8.gemm_prequant(N / 8 * 4, 4 * K, M, acc, LDO, nullptr); }), "wider weights than reserved are refused", 0);
    check(refused([&] { g8.gemm_prequant(4, 2 * K, M, acc, LDO, nullptr); }), "multiply with a wider input is refused", 0);

    std::vector<float> ref(size_t(M) * N);
    std::vector<__half> got(size_t(M) * LDO);
    std::vector<__nv_bfloat16> gotb(size_t(M) * LDO);
    std::vector<float> gotf(size_t(M) * LDO), gotf_ip(size_t(M) * LDO);
    cudaMemcpy(ref.data(), fy, ref.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), dy, got.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(gotb.data(), yb, gotb.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(gotf.data(), yf, gotf.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gotf_ip.data(), acc, gotf_ip.size() * 4, cudaMemcpyDeviceToHost);
    float ref_max = 0.f;
    for (float v : ref) ref_max = std::fmax(ref_max, std::fabs(v));
    check(ref_max < 60000.f, "reference fits FP16", ref_max);
    double e[3] = {}, r[3] = {}, eb = 0, rb = 0, ef = 0;
    bool untouched = true, zero_row = true, finite = true, f32_inplace_exact = true;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < LDO; ++n) {
            const size_t idx = size_t(m) * LDO + n;
            const float v = __half2float(got[idx]);
            const float vf = gotf[idx];
            if (vf != gotf_ip[idx]) f32_inplace_exact = false;
            if (n < OFF || n >= OFF + N) { untouched &= (v == 0.f && vf == 0.f); continue; }
            const int c = n - OFF;
            finite &= (std::isfinite(v) && std::isfinite(vf));
            if (c == 5) { zero_row &= (v == 0.f && vf == 0.f); continue; }
            const double t = ref[size_t(m) * N + c], d = double(v) - t, db = double(__bfloat162float(gotb[idx])) - t;
            const double df = double(vf) - t;
            const int grp = c % 97 == 3 ? 1 : m % 50 == 7 ? 2 : 0;
            e[grp] += d * d; r[grp] += t * t; eb += db * db; rb += t * t; ef += df * df;
        }
    check(finite, "all outputs finite", 0);
    check(untouched, "columns outside [OFF, OFF + N) zero (sw 0 there)", 0);
    check(zero_row, "zero weight row gives zeros", 0);
    check(f32_inplace_exact, "f32 in-place aliasing bit-identical to out-of-place", 0);
    const double rel0 = std::sqrt(e[0] / r[0]), rel1 = std::sqrt(e[1] / r[1]), rel2 = std::sqrt(e[2] / r[2]);
    check(rel0 < 0.05, "relative error, normal rows x normal tokens (fp16 out)", rel0);
    check(rel1 < 0.05, "relative error, outlier weight rows", rel1);
    check(rel2 < 0.05, "relative error, outlier tokens", rel2);
    check(std::sqrt(eb / rb) < 0.05, "relative error, bf16 output", std::sqrt(eb / rb));
    check(std::sqrt(ef / rb) < 0.05, "relative error, f32 output", std::sqrt(ef / rb));

    // ---- FP32 quant_x_f32 + gemm_prequant_ext + strided-batched grouped OA -> fused OB ----
    {
        // 1) quant_x_f32 + gemm_prequant_ext with external w8 matches FP32 reference.
        int8_t * ext_w8 = nullptr;
        float * ext_sw = nullptr, * ext_yf = nullptr;
        cudaMalloc(&ext_w8, size_t(N) * K);
        cudaMalloc(&ext_sw, size_t(N) * 4);
        cudaMalloc(&ext_yf, size_t(M) * N * 4);
        tqllm_cuda::int8_quant_rows(dw, N, K, K, ext_w8, ext_sw, nullptr);
        g8.quant_x_f32(fx, K, M, K, nullptr);
        g8.gemm_prequant_ext(ext_w8, nullptr, N, K, M, reinterpret_cast<int32_t *>(ext_yf), N, nullptr);
        tqllm_cuda::int8_i32_to_f32_scaled(reinterpret_cast<const int32_t *>(ext_yf), ext_yf, M, N, ext_sw, g8.sx(), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL: CUDA error (ext)"); return 1; }
        std::vector<float> got_ext(size_t(M) * N);
        cudaMemcpy(got_ext.data(), ext_yf, got_ext.size() * 4, cudaMemcpyDeviceToHost);
        double ee = 0.0, rr = 0.0;
        bool z_ok = true;
        for (int m = 0; m < M; ++m)
            for (int c = 0; c < N; ++c) {
                const float v = got_ext[size_t(m) * N + c];
                if (c == 5) { z_ok &= (v == 0.f); continue; }
                const double t = ref[size_t(m) * N + c], d = double(v) - t;
                ee += d * d; rr += t * t;
            }
        check(z_ok, "quant_x_f32 + gemm_prequant_ext zero row stays zero", 0);
        check(std::sqrt(ee / rr) < 0.05, "relative error, quant_x_f32 + gemm_prequant_ext", std::sqrt(ee / rr));
        cudaFree(ext_w8); cudaFree(ext_sw); cudaFree(ext_yf);

        // 2) Grouped transpose-quant + strided-batched INT8 GEMM + grouped f32 (in-place & out-of-place)
        //    + fused grouped_to_i8 chained into a second external INT8 GEMM (DS41 OA -> OB path).
        const int G = 4, R = 64, W = 256, T = 96, H_out = 128;
        const int mid_stride = G * R, att_stride = G * W;
        std::vector<__half> h_att(size_t(T) * att_stride);
        std::vector<__half> h_oa(size_t(G) * R * W);
        std::vector<__half> h_ob(size_t(H_out) * mid_stride);
        for (int m = 0; m < T; ++m) {
            const float s = (m == 7) ? 0.f : (m == 19 ? 12.f : 1.f);
            for (int c = 0; c < att_stride; ++c) h_att[size_t(m) * att_stride + c] = __float2half(s * g(rng));
        }
        for (int gr = 0; gr < G; ++gr)
            for (int r = 0; r < R; ++r) {
                const float s = (gr == 1 && r == 3) ? 0.f : 0.05f;
                for (int c = 0; c < W; ++c) h_oa[(size_t(gr) * R + r) * W + c] = __float2half(s * g(rng));
            }
        for (int o = 0; o < H_out; ++o)
            for (int c = 0; c < mid_stride; ++c) h_ob[size_t(o) * mid_stride + c] = __float2half(0.05f * g(rng));

        // CPU FP32 reference for OA and OA -> OB.
        std::vector<float> ref_mid(size_t(T) * mid_stride, 0.f), ref_y(size_t(T) * H_out, 0.f);
        for (int m = 0; m < T; ++m) {
            for (int gr = 0; gr < G; ++gr) {
                for (int r = 0; r < R; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < W; ++c)
                        s += double(__half2float(h_att[size_t(m) * att_stride + gr * W + c])) *
                             double(__half2float(h_oa[(size_t(gr) * R + r) * W + c]));
                    ref_mid[size_t(m) * mid_stride + gr * R + r] = float(s);
                }
            }
            for (int o = 0; o < H_out; ++o) {
                double s = 0.0;
                for (int c = 0; c < mid_stride; ++c)
                    s += double(ref_mid[size_t(m) * mid_stride + c]) * double(__half2float(h_ob[size_t(o) * mid_stride + c]));
                ref_y[size_t(m) * H_out + o] = float(s);
            }
        }

        __half *d_att, *d_oa_h, *d_ob_h;
        int8_t *d_oa8, *d_ob8, *d_x8_oa, *d_x8_ob;
        float *d_oa_sw, *d_ob_sw, *d_sx_oa, *d_sx_ob, *d_mid_f32, *d_y_f32;
        int32_t *d_mid_i32;
        cudaMalloc(&d_att, h_att.size() * 2); cudaMalloc(&d_oa_h, h_oa.size() * 2); cudaMalloc(&d_ob_h, h_ob.size() * 2);
        cudaMalloc(&d_oa8, h_oa.size()); cudaMalloc(&d_ob8, h_ob.size());
        cudaMalloc(&d_x8_oa, h_att.size()); cudaMalloc(&d_x8_ob, size_t(T) * mid_stride);
        cudaMalloc(&d_oa_sw, size_t(mid_stride) * 4); cudaMalloc(&d_ob_sw, size_t(H_out) * 4);
        cudaMalloc(&d_sx_oa, size_t(G) * T * 4); cudaMalloc(&d_sx_ob, size_t(T) * 4);
        cudaMalloc(&d_mid_i32, size_t(T) * mid_stride * 4);
        cudaMalloc(&d_mid_f32, size_t(T) * mid_stride * 4);
        cudaMalloc(&d_y_f32, size_t(T) * H_out * 4);
        cudaMemcpy(d_att, h_att.data(), h_att.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_oa_h, h_oa.data(), h_oa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ob_h, h_ob.data(), h_ob.size() * 2, cudaMemcpyHostToDevice);

        tqllm_cuda::int8_quant_rows(d_oa_h, G * R, W, W, d_oa8, d_oa_sw, nullptr);
        tqllm_cuda::int8_quant_rows(d_ob_h, H_out, mid_stride, mid_stride, d_ob8, d_ob_sw, nullptr);
        tqllm_cuda::int8_quant_grouped_rows(d_att, T, G, W, d_x8_oa, d_sx_oa, nullptr);
        g8.gemm_prequant_batched(d_oa8, (long long)R * W, d_x8_oa, (long long)T * W,
                                 R, W, T, d_mid_i32, mid_stride, (long long)R, G, nullptr);
        tqllm_cuda::int8_i32_grouped_to_f32_scaled(d_mid_i32, d_mid_f32, T, G, R, d_oa_sw, d_sx_oa, nullptr);
        tqllm_cuda::int8_i32_grouped_to_i8_scaled(d_mid_i32, d_x8_ob, d_sx_ob, T, G, R, d_oa_sw, d_sx_oa, nullptr);
        // Verify in-place grouped_to_f32 matches out-of-place bit-for-bit.
        tqllm_cuda::int8_i32_grouped_to_f32_scaled(d_mid_i32, reinterpret_cast<float *>(d_mid_i32), T, G, R, d_oa_sw, d_sx_oa, nullptr);
        g8.gemm_prequant_ext(d_ob8, d_x8_ob, H_out, mid_stride, T, reinterpret_cast<int32_t *>(d_y_f32), H_out, nullptr);
        tqllm_cuda::int8_i32_to_f32_scaled(reinterpret_cast<const int32_t *>(d_y_f32), d_y_f32, T, H_out, d_ob_sw, d_sx_ob, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL: CUDA error (grouped)"); return 1; }

        std::vector<float> got_mid(size_t(T) * mid_stride), got_mid_ip(size_t(T) * mid_stride), got_y(size_t(T) * H_out);
        cudaMemcpy(got_mid.data(), d_mid_f32, got_mid.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_mid_ip.data(), d_mid_i32, got_mid_ip.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_y.data(), d_y_f32, got_y.size() * 4, cudaMemcpyDeviceToHost);
        bool grp_ip_exact = true, grp_zero_ok = true;
        double em = 0.0, rm = 0.0, ey = 0.0, ry = 0.0;
        for (size_t i = 0; i < got_mid.size(); ++i) {
            if (got_mid[i] != got_mid_ip[i]) grp_ip_exact = false;
            const int m = int(i / size_t(mid_stride)), col = int(i % size_t(mid_stride));
            if (m == 7 || col == R + 3) { grp_zero_ok &= (got_mid[i] == 0.f); continue; }
            const double d = double(got_mid[i]) - double(ref_mid[i]);
            em += d * d; rm += double(ref_mid[i]) * double(ref_mid[i]);
        }
        for (size_t i = 0; i < got_y.size(); ++i) {
            const int m = int(i / size_t(H_out));
            if (m == 7) { grp_zero_ok &= (got_y[i] == 0.f); continue; }
            const double d = double(got_y[i]) - double(ref_y[i]);
            ey += d * d; ry += double(ref_y[i]) * double(ref_y[i]);
        }
        check(grp_ip_exact, "grouped_to_f32 in-place matches out-of-place bitwise", 0);
        check(grp_zero_ok, "grouped zero token and zero weight row stay zero", 0);
        check(std::sqrt(em / rm) < 0.05, "relative error, strided-batched grouped INT8 OA", std::sqrt(em / rm));
        check(std::sqrt(ey / ry) < 0.06, "relative error, fused grouped OA -> OB INT8 chain", std::sqrt(ey / ry));
        check(refused([&] { g8.gemm_prequant_batched(nullptr, 0, d_x8_oa, 0, R, W, T, d_mid_i32, mid_stride, R, G, nullptr); }),
              "batched multiply refuses null w8", 0);
        check(refused([&] { g8.gemm_prequant_batched(d_oa8, 0, nullptr, 0, R, W, T, d_mid_i32, mid_stride, R, G, nullptr); }),
              "batched multiply refuses null x8", 0);
        check(refused([&] { g8.gemm_prequant_ext(d_ob8, d_x8_ob, H_out + 4, mid_stride, T, d_mid_i32, H_out, nullptr); }),
              "gemm_prequant_ext refuses rows > ldo", 0);
        check(refused([&] { g8.quant_x_f32(fx, K, M + 1, K, nullptr); }),
              "quant_x_f32 refuses tok > max_tok", 0);

        cudaFree(d_att); cudaFree(d_oa_h); cudaFree(d_ob_h);
        cudaFree(d_oa8); cudaFree(d_ob8); cudaFree(d_x8_oa); cudaFree(d_x8_ob);
        cudaFree(d_oa_sw); cudaFree(d_ob_sw); cudaFree(d_sx_oa); cudaFree(d_sx_ob);
        cudaFree(d_mid_i32); cudaFree(d_mid_f32); cudaFree(d_y_f32);

        // 3) Unaligned/non-vec8 shapes, strided ld_in, subnormal scale guard, and 20x cross-group imbalance.
        const int uG = 3, uR = 66, uW = 132, uT = 10, uMid = uG * uR, uAtt = uG * uW;
        std::vector<float> h_sub(size_t(4) * 140, 0.f);
        h_sub[0] = 1e-38f;  // subnormal sc -> must clamp inv to 0, scale=1, all outputs 0 (never -127)
        h_sub[1 * 140 + 7] = 2.5f;
        float * d_sub = nullptr;
        cudaMalloc(&d_sub, h_sub.size() * 4);
        cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * 4, cudaMemcpyHostToDevice);
        g8.quant_x_f32(d_sub, 140, 4, 132, nullptr);
        cudaDeviceSynchronize();
        std::vector<int8_t> sub_q(size_t(4) * 132);
        std::vector<float> sub_sc(4);
        cudaMemcpy(sub_q.data(), g8.x8(), sub_q.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(sub_sc.data(), g8.sx(), 16, cudaMemcpyDeviceToHost);
        bool sub_ok = (sub_sc[0] == 1.f && sub_sc[2] == 1.f && sub_q[1 * 132 + 7] == 127);
        for (int c = 0; c < 132; ++c) sub_ok &= (sub_q[c] == 0 && sub_q[2 * 132 + c] == 0);
        check(sub_ok, "quant_x_f32 unaligned ld_in + subnormal/zero rows -> 0", 0);
        cudaFree(d_sub);

        std::vector<__half> u_att(size_t(uT) * uAtt);
        std::vector<int32_t> u_c(size_t(uT) * uMid);
        std::vector<float> u_sw(uMid), u_sx(size_t(uG) * uT);
        for (int m = 0; m < uT; ++m)
            for (int gr = 0; gr < uG; ++gr) {
                const float gmul = (gr == 0) ? 20.f : 1.f;
                u_sx[size_t(gr) * uT + m] = 0.01f * gmul;
                for (int c = 0; c < uW; ++c) u_att[size_t(m) * uAtt + gr * uW + c] = __float2half(0.25f * g(rng));
                for (int r = 0; r < uR; ++r) {
                    u_sw[gr * uR + r] = 0.02f;
                    u_c[size_t(m) * uMid + gr * uR + r] = (m == 2) ? 0 : int32_t(1000.f * g(rng));
                }
            }
        __half * du_att = nullptr;
        int8_t * du_x8 = nullptr, * du_o8 = nullptr;
        int32_t * du_c = nullptr;
        float * du_sw = nullptr, * du_sx = nullptr, * du_osx = nullptr, * du_f32 = nullptr;
        cudaMalloc(&du_att, u_att.size() * 2); cudaMalloc(&du_x8, u_att.size());
        cudaMalloc(&du_o8, u_c.size()); cudaMalloc(&du_c, u_c.size() * 4);
        cudaMalloc(&du_sw, u_sw.size() * 4); cudaMalloc(&du_sx, u_sx.size() * 4);
        cudaMalloc(&du_osx, size_t(uT) * 4); cudaMalloc(&du_f32, u_c.size() * 4);
        cudaMemcpy(du_att, u_att.data(), u_att.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(du_c, u_c.data(), u_c.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(du_sw, u_sw.data(), u_sw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(du_sx, u_sx.data(), u_sx.size() * 4, cudaMemcpyHostToDevice);
        tqllm_cuda::int8_quant_grouped_rows(du_att, uT, uG, uW, du_x8, du_sx, nullptr);
        cudaMemcpy(du_sx, u_sx.data(), u_sx.size() * 4, cudaMemcpyHostToDevice);
        tqllm_cuda::int8_i32_grouped_to_f32_scaled(du_c, du_f32, uT, uG, uR, du_sw, du_sx, nullptr);
        tqllm_cuda::int8_i32_grouped_to_i8_scaled(du_c, du_o8, du_osx, uT, uG, uR, du_sw, du_sx, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL: CUDA error (unaligned grouped)"); return 1; }
        std::vector<float> gu_f32(u_c.size()), gu_osx(uT);
        std::vector<int8_t> gu_o8(u_c.size());
        cudaMemcpy(gu_f32.data(), du_f32, gu_f32.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gu_o8.data(), du_o8, gu_o8.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(gu_osx.data(), du_osx, gu_osx.size() * 4, cudaMemcpyDeviceToHost);
        bool u_ok = (gu_osx[2] == 1.f);
        double ue = 0.0, ur = 0.0;
        for (int m = 0; m < uT; ++m)
            for (int col = 0; col < uMid; ++col) {
                const size_t i = size_t(m) * uMid + col;
                const float refv = float(u_c[i]) * u_sw[col] * u_sx[size_t(col / uR) * uT + m];
                if (std::fabs(gu_f32[i] - refv) > 1e-5f * std::fmax(1.f, std::fabs(refv))) u_ok = false;
                if (m == 2) { u_ok &= (gu_o8[i] == 0); continue; }
                const double d = double(gu_o8[i]) * double(gu_osx[m]) - double(refv);
                ue += d * d; ur += double(refv) * double(refv);
            }
        check(u_ok && std::sqrt(ue / ur) < 0.03, "unaligned grouped (uW=132, uR=66, 20x imbalance) f32+i8", std::sqrt(ue / ur));

        // 4) Strided sx_stride slicing for grouped_to_f32 (vec4 & scalar) and grouped_to_i8, plus vec8 i32_to_h_scaled.
        const int fullT = 16, offT = 5, subT = 7, sG = 4;
        auto check_strided_sx = [&](int sR, const char * label) {
            const int sMid = sG * sR;
            std::vector<int32_t> sc(size_t(subT) * sMid);
            std::vector<float> ssw(sMid), ssx_full(size_t(sG) * fullT), ssx_pack(size_t(sG) * subT);
            for (int col = 0; col < sMid; ++col) ssw[col] = 0.015f * (1.f + 0.1f * (col % 7));
            for (int gr = 0; gr < sG; ++gr)
                for (int t = 0; t < fullT; ++t) ssx_full[size_t(gr) * fullT + t] = 0.005f * (1.f + 0.25f * gr + 0.05f * t);
            for (int gr = 0; gr < sG; ++gr)
                for (int t = 0; t < subT; ++t) ssx_pack[size_t(gr) * subT + t] = ssx_full[size_t(gr) * fullT + offT + t];
            for (int m = 0; m < subT; ++m)
                for (int col = 0; col < sMid; ++col) sc[size_t(m) * sMid + col] = (m == 3) ? 0 : int32_t(900.f * g(rng));
            int32_t * dc = nullptr;
            float * dsw = nullptr, * dsx_f = nullptr, * dsx_p = nullptr, * df_str = nullptr, * df_ref = nullptr;
            float * dosx_str = nullptr, * dosx_ref = nullptr;
            int8_t * do8_str = nullptr, * do8_ref = nullptr;
            cudaMalloc(&dc, sc.size() * 4); cudaMalloc(&dsw, ssw.size() * 4);
            cudaMalloc(&dsx_f, ssx_full.size() * 4); cudaMalloc(&dsx_p, ssx_pack.size() * 4);
            cudaMalloc(&df_str, sc.size() * 4); cudaMalloc(&df_ref, sc.size() * 4);
            cudaMalloc(&do8_str, sc.size()); cudaMalloc(&do8_ref, sc.size());
            cudaMalloc(&dosx_str, size_t(subT) * 4); cudaMalloc(&dosx_ref, size_t(subT) * 4);
            cudaMemcpy(dc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dsw, ssw.data(), ssw.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dsx_f, ssx_full.data(), ssx_full.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dsx_p, ssx_pack.data(), ssx_pack.size() * 4, cudaMemcpyHostToDevice);
            tqllm_cuda::int8_i32_grouped_to_f32_scaled(dc, df_ref, subT, sG, sR, dsw, dsx_p, nullptr);
            tqllm_cuda::int8_i32_grouped_to_f32_scaled(dc, df_str, subT, sG, sR, dsw, dsx_f + offT, nullptr, fullT);
            tqllm_cuda::int8_i32_grouped_to_i8_scaled(dc, do8_ref, dosx_ref, subT, sG, sR, dsw, dsx_p, nullptr);
            tqllm_cuda::int8_i32_grouped_to_i8_scaled(dc, do8_str, dosx_str, subT, sG, sR, dsw, dsx_f + offT, nullptr, fullT);
            if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL: CUDA error (strided sx)"); failures++; }
            std::vector<float> vf_ref(sc.size()), vf_str(sc.size()), vx_ref(subT), vx_str(subT);
            std::vector<int8_t> v8_ref(sc.size()), v8_str(sc.size());
            cudaMemcpy(vf_ref.data(), df_ref, vf_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(vf_str.data(), df_str, vf_str.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(vx_ref.data(), dosx_ref, vx_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(vx_str.data(), dosx_str, vx_str.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(v8_ref.data(), do8_ref, v8_ref.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(v8_str.data(), do8_str, v8_str.size(), cudaMemcpyDeviceToHost);
            check(vf_ref == vf_str && v8_ref == v8_str && vx_ref == vx_str, label, 0);
            // Explicit sx_stride == ntok must also match default sx_stride == 0 bitwise.
            tqllm_cuda::int8_i32_grouped_to_f32_scaled(dc, df_str, subT, sG, sR, dsw, dsx_p, nullptr, subT);
            tqllm_cuda::int8_i32_grouped_to_i8_scaled(dc, do8_str, dosx_str, subT, sG, sR, dsw, dsx_p, nullptr, subT);
            if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL: CUDA error (sx_stride==ntok)"); failures++; }
            cudaMemcpy(vf_str.data(), df_str, vf_str.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(vx_str.data(), dosx_str, vx_str.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(v8_str.data(), do8_str, v8_str.size(), cudaMemcpyDeviceToHost);
            check(vf_ref == vf_str && v8_ref == v8_str && vx_ref == vx_str,
                  "grouped sx_stride == ntok matches default bitwise", 0);
            check(refused([&] { tqllm_cuda::int8_i32_grouped_to_f32_scaled(dc, df_str, subT, sG, sR, dsw, dsx_f, nullptr, subT - 1); }),
                  "grouped_to_f32 refuses sx_stride < ntok", 0);
            check(refused([&] { tqllm_cuda::int8_i32_grouped_to_f32_scaled(dc, df_str, subT, sG, sR, dsw, dsx_f, nullptr, -1); }),
                  "grouped_to_f32 refuses sx_stride < 0", 0);
            check(refused([&] { tqllm_cuda::int8_i32_grouped_to_i8_scaled(dc, do8_str, dosx_str, subT, sG, sR, dsw, dsx_f, nullptr, subT - 1); }),
                  "grouped_to_i8 refuses sx_stride < ntok", 0);
            check(refused([&] { tqllm_cuda::int8_i32_grouped_to_i8_scaled(dc, do8_str, dosx_str, subT, sG, sR, dsw, dsx_f, nullptr, -1); }),
                  "grouped_to_i8 refuses sx_stride < 0", 0);
            cudaFree(dc); cudaFree(dsw); cudaFree(dsx_f); cudaFree(dsx_p);
            cudaFree(df_str); cudaFree(df_ref); cudaFree(do8_str); cudaFree(do8_ref);
            cudaFree(dosx_str); cudaFree(dosx_ref);
        };
        check_strided_sx(64, "strided sx_stride > ntok matches packed bitwise (vec4/vec8)");
        check_strided_sx(68, "strided sx_stride > ntok matches packed bitwise (r%4==0 && r%8!=0)");
        check_strided_sx(66, "strided sx_stride > ntok matches packed bitwise (scalar)");

        auto check_i32_to_h = [&](int ntok_h, int ldo_h, int c_shift, int h_shift, const char * label) {
            const size_t n_el = size_t(ntok_h) * size_t(ldo_h);
            std::vector<int32_t> hc(n_el);
            std::vector<float> hsw(ldo_h), hsx(ntok_h);
            for (int c = 0; c < ldo_h; ++c) hsw[c] = 0.01f * (1.f + 0.05f * (c % 13));
            for (int m = 0; m < ntok_h; ++m) hsx[m] = 0.02f * (1.f + 0.1f * m);
            for (auto & v : hc) v = int32_t(1200.f * g(rng));
            int32_t * dc_base = nullptr;
            __half * dh_base = nullptr;
            float * dsw = nullptr, * dsx = nullptr;
            cudaMalloc(&dc_base, (n_el + size_t(c_shift)) * 4);
            cudaMalloc(&dh_base, (n_el + size_t(h_shift)) * 2);
            cudaMalloc(&dsw, hsw.size() * 4);
            cudaMalloc(&dsx, hsx.size() * 4);
            int32_t * dc = dc_base + c_shift;
            __half * dh = dh_base + h_shift;
            cudaMemcpy(dc, hc.data(), n_el * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dsw, hsw.data(), hsw.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dsx, hsx.data(), hsx.size() * 4, cudaMemcpyHostToDevice);
            tqllm_cuda::int8_i32_to_h_scaled(dc, dh, ntok_h, ldo_h, dsw, dsx, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL: CUDA error (i32_to_h)"); failures++; }
            std::vector<__half> got_h(n_el);
            cudaMemcpy(got_h.data(), dh, n_el * 2, cudaMemcpyDeviceToHost);
            bool exact_h = true;
            for (int m = 0; m < ntok_h && exact_h; ++m) {
                for (int c = 0; c < ldo_h; ++c) {
                    const size_t i = size_t(m) * ldo_h + c;
                    const __half exp_h = __float2half(float(hc[i]) * hsw[c] * hsx[m]);
                    uint16_t a_b = 0, b_b = 0;
                    std::memcpy(&a_b, &got_h[i], 2);
                    std::memcpy(&b_b, &exp_h, 2);
                    if (a_b != b_b) { exact_h = false; break; }
                }
            }
            check(exact_h, label, 0);
            cudaFree(dh_base); cudaFree(dc_base); cudaFree(dsw); cudaFree(dsx);
        };
        check_i32_to_h(11, 256, 0, 0, "int8_i32_to_h_scaled vec8 disjoint matches host bitwise");
        check_i32_to_h(11, 132, 0, 0, "int8_i32_to_h_scaled scalar tail matches host bitwise");
        check_i32_to_h(11, 256, 1, 1, "int8_i32_to_h_scaled unaligned pointers fall back cleanly");
        // Overlapping c/out (4B->2B data race) must be rejected; immediately adjacent non-overlapping region must pass.
        {
            const int ntok_h = 7, ldo_h = 128;
            const size_t n_el = size_t(ntok_h) * size_t(ldo_h);
            uint8_t * slab = nullptr;
            float * dsw = nullptr, * dsx = nullptr;
            cudaMalloc(&slab, n_el * 6);
            cudaMalloc(&dsw, size_t(ldo_h) * 4);
            cudaMalloc(&dsx, size_t(ntok_h) * 4);
            cudaMemset(slab, 0, n_el * 6);
            cudaMemset(dsw, 0, size_t(ldo_h) * 4);
            cudaMemset(dsx, 0, size_t(ntok_h) * 4);
            auto * dc = reinterpret_cast<int32_t *>(slab);
            check(refused([&] { tqllm_cuda::int8_i32_to_h_scaled(dc, reinterpret_cast<__half *>(slab), ntok_h, ldo_h, dsw, dsx, nullptr); }),
                  "int8_i32_to_h_scaled refuses exact overlap", 0);
            check(refused([&] { tqllm_cuda::int8_i32_to_h_scaled(dc, reinterpret_cast<__half *>(slab + n_el * 4 - 2), ntok_h, ldo_h, dsw, dsx, nullptr); }),
                  "int8_i32_to_h_scaled refuses partial tail overlap", 0);
            tqllm_cuda::int8_i32_to_h_scaled(dc, reinterpret_cast<__half *>(slab + n_el * 4), ntok_h, ldo_h, dsw, dsx, nullptr);
            check(cudaDeviceSynchronize() == cudaSuccess, "int8_i32_to_h_scaled allows adjacent disjoint boundary", 0);
            cudaFree(slab); cudaFree(dsw); cudaFree(dsx);
        }

        cudaFree(du_att); cudaFree(du_x8); cudaFree(du_o8); cudaFree(du_c);
        cudaFree(du_sw); cudaFree(du_sx); cudaFree(du_osx); cudaFree(du_f32);
    }

    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::puts("int8_gemm: ok");
    return 0;
}
