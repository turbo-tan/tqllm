// Backend-neutral vision kernel & edge-case tests (complements vision-workspace, vision-ds41,
// vision-nemochonk, vision-muse, and scheduler-vision).
// Covers: vis_gather_rows, mm_scatter, vis_layer_norm/vis_rms_norm/vis_bias/vis_unfold_merge_16 FP16,
// vis_swiglu_16 tail/unaligned paths, vis_rope_pixtral_16 FP16/unaligned/large-hd (+ V immutability),
// vis_flash_attn_16 numerical regressions (large-magnitude constant Q/K, all--Inf tile 0 + finite tile 1,
// partial tiles + OOB guard row + determinism, negative scale, out-only misalignment, FP16 hd=320),
// vis_flash_attn_bf16_128_tc refusal guards, zero-size nullptr no-ops, and oversized grid rejection.
#include "device_caps.hpp"
#include "vision_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int fails = 0;

void check(bool cond, const char * msg) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", msg);
    if (!cond) ++fails;
}

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

template <class T>
struct DevBuf {
    T * p = nullptr;
    explicit DevBuf(size_t n) {
        if (n) ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    }
    ~DevBuf() {
        if (p) (void) cudaFree(p);
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
};

uint32_t rng_state = 0x9E3779B9u;
float rand_f32(float scale = 1.0f) {
    rng_state = rng_state * 1664525u + 1013904223u;
    const int v = int((rng_state >> 16) & 0x7FFFu) - 16384;
    return float(v) * (scale / 16384.0f);
}

uint16_t f32_to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

float bf16_to_f32(uint16_t b) {
    return __bfloat162float(__ushort_as_bfloat16(b));
}

uint16_t f32_to_f16(float x) {
    const __half h = __float2half_rn(x);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

float f16_to_f32(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

double finite_max_abs_16(const std::vector<uint16_t> & got, const std::vector<float> & ref, bool bf16) {
    if (got.size() != ref.size()) return INFINITY;
    double ma = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float v = bf16 ? bf16_to_f32(got[i]) : f16_to_f32(got[i]);
        if (!std::isfinite(v) || !std::isfinite(ref[i])) return INFINITY;
        ma = std::max(ma, std::abs(double(v) - double(ref[i])));
    }
    return ma;
}

double finite_max_abs_f32(const std::vector<float> & got, const std::vector<float> & ref) {
    if (got.size() != ref.size()) return INFINITY;
    double ma = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return INFINITY;
        ma = std::max(ma, std::abs(double(got[i]) - double(ref[i])));
    }
    return ma;
}

void test_gather_rows(cudaStream_t st) {
    constexpr int kSrcRows = 17, kOutRows = 11, kD = 311;
    std::vector<float> src(size_t(kSrcRows) * kD);
    for (float & v : src) v = rand_f32(2.0f);
    std::vector<int> idx = {16, 0, 5, 5, 12, 3, 1, 15, 7, 2, 16};
    DevBuf<float> d_src(src.size()), d_dst(size_t(kOutRows) * kD);
    DevBuf<int> d_idx(idx.size());
    ck(cudaMemcpyAsync(d_src.p, src.data(), src.size() * 4, cudaMemcpyHostToDevice, st), "gather H2D src");
    ck(cudaMemcpyAsync(d_idx.p, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice, st), "gather H2D idx");
    tqllm_cuda::vis_gather_rows(d_src.p, d_idx.p, d_dst.p, kOutRows, kD, st);
    tqllm_cuda::vis_gather_rows(d_src.p, d_idx.p, d_dst.p, 0, kD, st);
    std::vector<float> got(size_t(kOutRows) * kD, 0.0f);
    ck(cudaMemcpyAsync(got.data(), d_dst.p, got.size() * 4, cudaMemcpyDeviceToHost, st), "gather D2H");
    ck(cudaStreamSynchronize(st), "gather sync");
    bool exact = true;
    for (int r = 0; r < kOutRows; ++r) {
        for (int c = 0; c < kD; ++c) {
            if (got[size_t(r) * kD + c] != src[size_t(idx[size_t(r)]) * kD + c]) {
                exact = false;
                break;
            }
        }
    }
    check(exact, "vis_gather_rows exact copy (odd dim=311, duplicate indices, n=0 no-op)");
}

void test_mm_scatter(cudaStream_t st) {
    constexpr int kTok = 9, kImgRows = 4, kH = 300;
    std::vector<uint16_t> x(size_t(kTok) * kH), img(size_t(kImgRows) * kH);
    for (uint16_t & b : x) b = f32_to_bf16(rand_f32(1.0f));
    for (uint16_t & b : img) b = f32_to_bf16(rand_f32(2.0f) + 5.0f);
    std::vector<int> tab(size_t(kTok) * 4, 0);
    const int map[kTok] = {-1, 2, -1, 0, 3, -1, 1, 2, -1};
    for (int i = 0; i < kTok; ++i) tab[size_t(i) * 4] = map[i];

    std::vector<uint16_t> ref = x;
    for (int i = 0; i < kTok; ++i) {
        if (map[i] >= 0) {
            std::copy_n(img.data() + size_t(map[i]) * kH, kH, ref.data() + size_t(i) * kH);
        }
    }

    DevBuf<uint16_t> d_x(x.size()), d_img(img.size());
    DevBuf<int> d_tab(tab.size());
    ck(cudaMemcpyAsync(d_x.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice, st), "scatter H2D x");
    ck(cudaMemcpyAsync(d_img.p, img.data(), img.size() * 2, cudaMemcpyHostToDevice, st), "scatter H2D img");
    ck(cudaMemcpyAsync(d_tab.p, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice, st), "scatter H2D tab");
    tqllm_cuda::mm_scatter(reinterpret_cast<__nv_bfloat16 *>(d_x.p), d_tab.p, kTok,
                           reinterpret_cast<const __nv_bfloat16 *>(d_img.p), kH, st);
    tqllm_cuda::mm_scatter(reinterpret_cast<__nv_bfloat16 *>(d_x.p), d_tab.p, 0,
                           reinterpret_cast<const __nv_bfloat16 *>(d_img.p), kH, st);
    std::vector<uint16_t> got(x.size(), 0);
    ck(cudaMemcpyAsync(got.data(), d_x.p, got.size() * 2, cudaMemcpyDeviceToHost, st), "scatter D2H");
    ck(cudaStreamSynchronize(st), "scatter sync");
    check(got == ref, "mm_scatter exact BF16 scatter (negative skip, non-negative copy, n=0 no-op)");
}

void test_norm_bias_and_fp16_unfold(cudaStream_t st) {
    // 1. vis_layer_norm (odd d=311) + vis_rms_norm (w=nullptr) + vis_rms_norm_16 (FP16, w=nullptr)
    constexpr int kRows = 7, kD = 311;
    constexpr float kEps = 1e-5f;
    std::vector<float> x(size_t(kRows) * kD), w(kD), b(kD);
    for (float & v : x) v = rand_f32(2.0f);
    for (int i = 0; i < kD; ++i) {
        w[size_t(i)] = 1.0f + rand_f32(0.3f);
        b[size_t(i)] = rand_f32(0.5f);
    }
    std::vector<float> ref_ln(x.size()), ref_rms(x.size()), ref_gelu(x.size());
    for (int r = 0; r < kRows; ++r) {
        double mean = 0.0, ss = 0.0;
        for (int c = 0; c < kD; ++c) {
            const double xv = x[size_t(r) * kD + c];
            mean += xv;
            ss += xv * xv;
        }
        mean /= double(kD);
        double var = 0.0;
        for (int c = 0; c < kD; ++c) {
            const double diff = double(x[size_t(r) * kD + c]) - mean;
            var += diff * diff;
        }
        const double inv_ln = 1.0 / std::sqrt(var / double(kD) + double(kEps));
        const double inv_rms = 1.0 / std::sqrt(ss / double(kD) + double(kEps));
        for (int c = 0; c < kD; ++c) {
            const size_t i = size_t(r) * kD + c;
            ref_ln[i] = float((double(x[i]) - mean) * inv_ln * double(w[size_t(c)]) + double(b[size_t(c)]));
            ref_rms[i] = float(double(x[i]) * inv_rms);
            const double v = double(x[i]) + double(b[size_t(c)]);
            ref_gelu[i] = float(0.5 * v * (1.0 + std::tanh(0.7978845608028654 * v * (1.0 + 0.044715 * v * v))));
        }
    }
    DevBuf<float> d_x(x.size()), d_w(kD), d_b(kD), d_y(x.size());
    DevBuf<uint16_t> d_y16(x.size());
    ck(cudaMemcpyAsync(d_x.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice, st), "norm H2D x");
    ck(cudaMemcpyAsync(d_w.p, w.data(), kD * 4, cudaMemcpyHostToDevice, st), "norm H2D w");
    ck(cudaMemcpyAsync(d_b.p, b.data(), kD * 4, cudaMemcpyHostToDevice, st), "norm H2D b");

    std::vector<float> got_ln(x.size()), got_rms(x.size()), got_gelu(x.size());
    std::vector<uint16_t> got_rms16(x.size());
    tqllm_cuda::vis_layer_norm(d_x.p, d_w.p, d_b.p, d_y.p, kRows, kD, kEps, st);
    ck(cudaMemcpyAsync(got_ln.data(), d_y.p, got_ln.size() * 4, cudaMemcpyDeviceToHost, st), "ln D2H");

    tqllm_cuda::vis_rms_norm(d_x.p, nullptr, d_y.p, kRows, kD, kEps, st);
    ck(cudaMemcpyAsync(got_rms.data(), d_y.p, got_rms.size() * 4, cudaMemcpyDeviceToHost, st), "rms D2H");

    tqllm_cuda::vis_rms_norm_16(d_x.p, nullptr, d_y16.p, kRows, kD, kEps, false, st);
    ck(cudaMemcpyAsync(got_rms16.data(), d_y16.p, got_rms16.size() * 2, cudaMemcpyDeviceToHost, st), "rms16 D2H");

    ck(cudaMemcpyAsync(d_y.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice, st), "bias H2D");
    tqllm_cuda::vis_bias(d_y.p, d_b.p, kRows, kD, true, st);
    ck(cudaMemcpyAsync(got_gelu.data(), d_y.p, got_gelu.size() * 4, cudaMemcpyDeviceToHost, st), "bias D2H");
    ck(cudaStreamSynchronize(st), "norm/bias sync");

    check(finite_max_abs_f32(got_ln, ref_ln) < 1e-5, "vis_layer_norm odd d=311 matches CPU oracle");
    check(finite_max_abs_f32(got_rms, ref_rms) < 1e-5, "vis_rms_norm w=nullptr odd d=311 matches CPU oracle");
    check(finite_max_abs_16(got_rms16, ref_rms, false) < 3e-3, "vis_rms_norm_16 FP16 w=nullptr matches CPU oracle");
    check(finite_max_abs_f32(got_gelu, ref_gelu) < 1e-5, "vis_bias gelu_tanh with non-null bias matches CPU oracle");

    // 2. vis_unfold_merge_16 FP16 with non-divisible ph=5, pw=7, merge=3 (zero-padded border)
    constexpr int ph = 5, pw = 7, d = 13, merge = 3;
    constexpr int nx = (pw + merge - 1) / merge;
    constexpr int ny = (ph + merge - 1) / merge;
    constexpr int m2 = merge * merge;
    constexpr int out_w = d * m2;
    std::vector<float> u_in(size_t(ph) * pw * d);
    for (float & v : u_in) v = rand_f32(2.0f);
    std::vector<float> u_ref(size_t(nx) * ny * out_w, 0.0f);
    for (int gy = 0; gy < ny; ++gy) {
        for (int gx = 0; gx < nx; ++gx) {
            const int g = gy * nx + gx;
            for (int c = 0; c < d; ++c) {
                for (int dy = 0; dy < merge; ++dy) {
                    for (int dx = 0; dx < merge; ++dx) {
                        const int py = gy * merge + dy, px = gx * merge + dx;
                        const int col = (c * merge + dy) * merge + dx;
                        u_ref[size_t(g) * out_w + col] =
                            (py < ph && px < pw) ? u_in[(size_t(py) * pw + px) * d + c] : 0.0f;
                    }
                }
            }
        }
    }
    DevBuf<float> d_uin(u_in.size());
    DevBuf<uint16_t> d_uout(u_ref.size());
    ck(cudaMemcpyAsync(d_uin.p, u_in.data(), u_in.size() * 4, cudaMemcpyHostToDevice, st), "unfold H2D");
    tqllm_cuda::vis_unfold_merge_16(d_uin.p, d_uout.p, ph, pw, d, merge, false, st);
    std::vector<uint16_t> u_got(u_ref.size(), 0u);
    ck(cudaMemcpyAsync(u_got.data(), d_uout.p, u_got.size() * 2, cudaMemcpyDeviceToHost, st), "unfold D2H");
    ck(cudaStreamSynchronize(st), "unfold sync");
    check(finite_max_abs_16(u_got, u_ref, false) < 3e-3, "vis_unfold_merge_16 FP16 zero-padded border matches oracle");
}

void test_swiglu_16_edge_cases(cudaStream_t st) {
    auto run = [&](int64_t n, bool bf16, size_t byte_shift, const char * label) {
        std::vector<uint16_t> gate(static_cast<size_t>(n)), up(static_cast<size_t>(n));
        std::vector<float> ref(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const float gv = rand_f32(3.0f);
            const float uv = rand_f32(2.0f);
            gate[size_t(i)] = bf16 ? f32_to_bf16(gv) : f32_to_f16(gv);
            up[size_t(i)] = bf16 ? f32_to_bf16(uv) : f32_to_f16(uv);
            const float gq = bf16 ? bf16_to_f32(gate[size_t(i)]) : f16_to_f32(gate[size_t(i)]);
            const float uq = bf16 ? bf16_to_f32(up[size_t(i)]) : f16_to_f32(up[size_t(i)]);
            ref[size_t(i)] = (gq / (1.0f + std::exp(-gq))) * uq;
        }
        DevBuf<char> d_g(size_t(n) * 2u + byte_shift), d_u(size_t(n) * 2u + byte_shift);
        void * pg = d_g.p + byte_shift;
        void * pu = d_u.p + byte_shift;
        ck(cudaMemcpyAsync(pg, gate.data(), size_t(n) * 2u, cudaMemcpyHostToDevice, st), "swiglu H2D g");
        ck(cudaMemcpyAsync(pu, up.data(), size_t(n) * 2u, cudaMemcpyHostToDevice, st), "swiglu H2D u");
        tqllm_cuda::vis_swiglu_16(pg, pu, n, bf16, st);
        std::vector<uint16_t> got(size_t(n), 0);
        ck(cudaMemcpyAsync(got.data(), pg, size_t(n) * 2u, cudaMemcpyDeviceToHost, st), "swiglu D2H");
        ck(cudaStreamSynchronize(st), "swiglu sync");
        const double max_abs = finite_max_abs_16(got, ref, bf16);
        const double tol = bf16 ? 2e-2 : 5e-3;
        check(std::isfinite(max_abs) && max_abs < tol, label);
    };
    run(29, true, 0u, "vis_swiglu_16 BF16 aligned16 with non-multiple-of-8 tail (n=29)");
    run(29, false, 0u, "vis_swiglu_16 FP16 aligned16 with non-multiple-of-8 tail (n=29)");
    run(29, true, 2u, "vis_swiglu_16 BF16 unaligned scalar fallback (n=29, +2B)");
    run(29, false, 2u, "vis_swiglu_16 FP16 unaligned scalar fallback (n=29, +2B)");
}

void test_rope_pixtral_16_edge_cases(cudaStream_t st) {
    auto run = [&](int n, int heads, int hd, bool bf16, size_t byte_shift, const char * label) {
        const int ld = 3 * heads * hd;
        const float base = 10000.0f;
        std::vector<uint16_t> qkv(size_t(n) * ld);
        std::vector<float> ref(size_t(n) * ld);
        std::vector<int> pos(size_t(n) * 2);
        for (int r = 0; r < n; ++r) {
            pos[size_t(2 * r)] = r / 3;
            pos[size_t(2 * r + 1)] = r % 3;
        }
        for (size_t i = 0; i < qkv.size(); ++i) {
            const float v = rand_f32(1.5f);
            qkv[i] = bf16 ? f32_to_bf16(v) : f32_to_f16(v);
            ref[i] = bf16 ? bf16_to_f32(qkv[i]) : f16_to_f32(qkv[i]);
        }
        const int half = hd / 2, quarter = hd / 4;
        for (int r = 0; r < n; ++r) {
            for (int m = 0; m < 2; ++m) {
                for (int h = 0; h < heads; ++h) {
                    float * row = ref.data() + size_t(r) * ld + size_t((m * heads + h) * hd);
                    for (int j = 0; j < half; ++j) {
                        const bool is_h = (j < quarter);
                        const int e = is_h ? j : (j - quarter);
                        const int fidx = is_h ? (2 * e) : (2 * e + 1);
                        const double theta = double(pos[size_t(2 * r + (is_h ? 0 : 1))]) *
                                             std::pow(double(base), -2.0 * double(fidx) / double(hd));
                        const double c = std::cos(theta), s = std::sin(theta);
                        const double x0 = row[2 * j], x1 = row[2 * j + 1];
                        row[2 * j] = float(x0 * c - x1 * s);
                        row[2 * j + 1] = float(x0 * s + x1 * c);
                    }
                }
            }
        }
        DevBuf<char> d_qkv(qkv.size() * 2u + byte_shift);
        DevBuf<int> d_pos(pos.size());
        void * ptr = d_qkv.p + byte_shift;
        ck(cudaMemcpyAsync(ptr, qkv.data(), qkv.size() * 2u, cudaMemcpyHostToDevice, st), "rope H2D qkv");
        ck(cudaMemcpyAsync(d_pos.p, pos.data(), pos.size() * 4u, cudaMemcpyHostToDevice, st), "rope H2D pos");
        tqllm_cuda::vis_rope_pixtral_16(ptr, d_pos.p, n, heads, hd, ld, base, bf16, st);
        std::vector<uint16_t> got(qkv.size(), 0);
        ck(cudaMemcpyAsync(got.data(), ptr, got.size() * 2u, cudaMemcpyDeviceToHost, st), "rope D2H");
        ck(cudaStreamSynchronize(st), "rope sync");
        const double max_abs = finite_max_abs_16(got, ref, bf16);
        bool v_exact = true;
        const int v_off = 2 * heads * hd;
        for (int r = 0; r < n && v_exact; ++r) {
            for (int c = v_off; c < ld; ++c) {
                if (got[size_t(r) * ld + c] != qkv[size_t(r) * ld + c]) {
                    v_exact = false;
                    break;
                }
            }
        }
        const double tol = bf16 ? 2e-2 : 5e-3;
        check(std::isfinite(max_abs) && max_abs < tol && v_exact, label);
    };
    run(7, 2, 128, false, 0u, "vis_rope_pixtral_16 FP16 aligned4 (+ V bit-exact)");
    run(7, 2, 128, true, 2u, "vis_rope_pixtral_16 BF16 unaligned +2B fallback (+ V bit-exact)");
    run(5, 1, 520, true, 0u, "vis_rope_pixtral_16 BF16 large hd=520 non-SMEM fallback (+ V bit-exact)");
}

void test_flash_attn_edge_cases(cudaStream_t st) {
    const float sc128 = 1.0f / std::sqrt(128.0f);

    // 1. Large-magnitude constant Q=K=16640 (BF16-exact), V=1 -> must return 1.0, never 0.0 from FMA residual drift.
    if (tqllm::has_bf16()) {
        constexpr int N = 32, H = 1, D = 128;
        std::vector<uint16_t> qkv(size_t(N) * 3 * D);
        const uint16_t b_qk = f32_to_bf16(16640.0f);
        const uint16_t b_v = f32_to_bf16(1.0f);
        for (int r = 0; r < N; ++r) {
            for (int d = 0; d < D; ++d) {
                qkv[size_t(r) * 3 * D + d] = b_qk;
                qkv[size_t(r) * 3 * D + D + d] = b_qk;
                qkv[size_t(r) * 3 * D + 2 * D + d] = b_v;
            }
        }
        DevBuf<uint16_t> d_qkv(qkv.size()), d_o(size_t(N) * D);
        ck(cudaMemcpyAsync(d_qkv.p, qkv.data(), qkv.size() * 2, cudaMemcpyHostToDevice, st), "constqk H2D");
        tqllm_cuda::vis_flash_attn_16(d_qkv.p, d_o.p, N, H, D, sc128, true, st);
        std::vector<uint16_t> got(size_t(N) * D, 0u);
        ck(cudaMemcpyAsync(got.data(), d_o.p, got.size() * 2, cudaMemcpyDeviceToHost, st), "constqk D2H");
        ck(cudaStreamSynchronize(st), "constqk sync");
        std::vector<float> ref(size_t(N) * D, 1.0f);
        const double ma = finite_max_abs_16(got, ref, true);
        check(std::isfinite(ma) && ma < 1e-2, "flash_attn BF16 large constant Q=K=16640 returns 1.0 (not 0.0)");
    }

    // 2. All--INFINITY full tile 0 followed by finite tile 1 -> must recover finite V from tile 1, never NaN.
    if (tqllm::has_bf16()) {
        constexpr int N = 64, H = 1, D = 128;
        std::vector<uint16_t> qkv(size_t(N) * 3 * D);
        const uint16_t b_q = f32_to_bf16(1e20f);
        const uint16_t b_k_neg = f32_to_bf16(-1e20f);  // 128 * 1e20 * (-1e20) -> -INFINITY in FP32
        const uint16_t b_k_fin = f32_to_bf16(1e-20f);  // 128 * 1e20 * 1e-20 -> ~128.0 finite
        const uint16_t b_v0 = f32_to_bf16(100.0f);
        const uint16_t b_v1 = f32_to_bf16(2.5f);
        for (int r = 0; r < N; ++r) {
            for (int d = 0; d < D; ++d) {
                qkv[size_t(r) * 3 * D + d] = b_q;
                qkv[size_t(r) * 3 * D + D + d] = (r < 32) ? b_k_neg : b_k_fin;
                qkv[size_t(r) * 3 * D + 2 * D + d] = (r < 32) ? b_v0 : b_v1;
            }
        }
        DevBuf<uint16_t> d_qkv(qkv.size()), d_o(size_t(N) * D);
        ck(cudaMemcpyAsync(d_qkv.p, qkv.data(), qkv.size() * 2, cudaMemcpyHostToDevice, st), "neginf H2D");
        tqllm_cuda::vis_flash_attn_16(d_qkv.p, d_o.p, N, H, D, sc128, true, st);
        std::vector<uint16_t> got(size_t(N) * D, 0u);
        ck(cudaMemcpyAsync(got.data(), d_o.p, got.size() * 2, cudaMemcpyDeviceToHost, st), "neginf D2H");
        ck(cudaStreamSynchronize(st), "neginf sync");
        std::vector<float> ref(size_t(N) * D, 2.5f);
        const double ma = finite_max_abs_16(got, ref, true);
        check(std::isfinite(ma) && ma < 2e-2, "flash_attn BF16 all--Inf tile 0 + finite tile 1 recovers finite V");
    }

    // 3. Deterministic widely separated negative scale: key 0 has dot=+10 (V=+5), key 1 has dot=-10 (V=-5).
    //    With scale=-1.0, key 1 must dominate (output == -5.0); positive-scale WMMA would pick key 0 (+5.0).
    {
        constexpr int N = 32, H = 1, D = 128;
        std::vector<uint16_t> qkv(size_t(N) * 3 * D, 0u);
        const uint16_t b_one = f32_to_bf16(1.0f);
        const uint16_t b_pos = f32_to_bf16(10.0f);
        const uint16_t b_neg = f32_to_bf16(-10.0f);
        const uint16_t b_vp = f32_to_bf16(5.0f);
        const uint16_t b_vn = f32_to_bf16(-5.0f);
        for (int r = 0; r < N; ++r) {
            qkv[size_t(r) * 3 * D + 0] = b_one;  // Q[:, 0] = 1
            if (r == 0) {
                qkv[size_t(r) * 3 * D + D + 0] = b_pos;  // K[0, 0] = +10 -> dot = +10
                for (int d = 0; d < D; ++d) qkv[size_t(r) * 3 * D + 2 * D + d] = b_vp;
            } else if (r == 1) {
                qkv[size_t(r) * 3 * D + D + 0] = b_neg;  // K[1, 0] = -10 -> dot = -10
                for (int d = 0; d < D; ++d) qkv[size_t(r) * 3 * D + 2 * D + d] = b_vn;
            }
        }
        DevBuf<uint16_t> d_qkv(qkv.size()), d_o(size_t(N) * D);
        ck(cudaMemcpyAsync(d_qkv.p, qkv.data(), qkv.size() * 2, cudaMemcpyHostToDevice, st), "negsc H2D");
        tqllm_cuda::vis_flash_attn_16(d_qkv.p, d_o.p, N, H, D, -1.0f, true, st);
        std::vector<uint16_t> got(size_t(N) * D, 0u);
        ck(cudaMemcpyAsync(got.data(), d_o.p, got.size() * 2, cudaMemcpyDeviceToHost, st), "negsc D2H");
        ck(cudaStreamSynchronize(st), "negsc sync");
        std::vector<float> ref(size_t(N) * D, -5.0f);
        const double ma = finite_max_abs_16(got, ref, true);
        check(std::isfinite(ma) && ma < 5e-2, "flash_attn BF16 negative scale selects negative-dot key (-5.0, not +5.0)");

        // Same buffer with scale == 0.0f -> uniform average over N=32 keys (V[0]=+5, V[1]=-5, rest 0 -> 0.0).
        tqllm_cuda::vis_flash_attn_16(d_qkv.p, d_o.p, N, H, D, 0.0f, true, st);
        ck(cudaMemcpyAsync(got.data(), d_o.p, got.size() * 2, cudaMemcpyDeviceToHost, st), "zerosc D2H");
        ck(cudaStreamSynchronize(st), "zerosc sync");
        std::vector<float> ref_zero(size_t(N) * D, 0.0f);
        const double maz = finite_max_abs_16(got, ref_zero, true);
        check(std::isfinite(maz) && maz < 1e-2, "flash_attn BF16 scale=0 falls back cleanly to uniform V average");
    }

    // 4. Partial tiles {9, 15, 16, 17, 31, 63} with OOB 0xBEEF guard row + bit-exact determinism + out-only unaligned + FP16 hd=320.
    auto run_oracle = [&](int N, int heads, int hd, bool bf16, float scale, size_t out_shift, bool check_oob_and_det,
                          const char * label) {
        const int D = heads * hd;
        const int ld = 3 * D;
        std::vector<float> qkv_f(size_t(N) * ld);
        std::vector<uint16_t> qkv_16(qkv_f.size());
        for (size_t i = 0; i < qkv_f.size(); ++i) {
            const float v = rand_f32(0.8f);
            qkv_16[i] = bf16 ? f32_to_bf16(v) : f32_to_f16(v);
            qkv_f[i] = bf16 ? bf16_to_f32(qkv_16[i]) : f16_to_f32(qkv_16[i]);
        }
        std::vector<float> ref(size_t(N) * D, 0.0f);
        for (int h = 0; h < heads; ++h) {
            for (int q = 0; q < N; ++q) {
                const float * qp = qkv_f.data() + size_t(q) * ld + size_t(h * hd);
                std::vector<double> sc(static_cast<size_t>(N));
                double mx = -1e30;
                for (int k = 0; k < N; ++k) {
                    const float * kp = qkv_f.data() + size_t(k) * ld + size_t((heads + h) * hd);
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += double(qp[d]) * double(kp[d]);
                    sc[size_t(k)] = dot * double(scale);
                    mx = std::max(mx, sc[size_t(k)]);
                }
                double z = 0.0;
                for (double & s : sc) {
                    s = std::exp(s - mx);
                    z += s;
                }
                float * op = ref.data() + size_t(q) * D + size_t(h * hd);
                for (int k = 0; k < N; ++k) {
                    const double p = sc[size_t(k)] / z;
                    const float * vp = qkv_f.data() + size_t(k) * ld + size_t((2 * heads + h) * hd);
                    for (int d = 0; d < hd; ++d) op[d] += float(p * double(vp[d]));
                }
            }
        }
        const size_t guard_elems = check_oob_and_det ? size_t(D) : 0u;
        const size_t total_o = ref.size() + guard_elems;
        DevBuf<char> d_qkv(qkv_16.size() * 2u), d_o(total_o * 2u + out_shift);
        void * po = d_o.p + out_shift;
        std::vector<uint16_t> sentinel(total_o, uint16_t(0xBEEFu));
        ck(cudaMemcpyAsync(d_qkv.p, qkv_16.data(), qkv_16.size() * 2u, cudaMemcpyHostToDevice, st), "fa H2D");
        ck(cudaMemcpyAsync(po, sentinel.data(), total_o * 2u, cudaMemcpyHostToDevice, st), "fa sentinel H2D");
        tqllm_cuda::vis_flash_attn_16(d_qkv.p, po, N, heads, hd, scale, bf16, st);
        std::vector<uint16_t> got_all(total_o, 0u);
        ck(cudaMemcpyAsync(got_all.data(), po, total_o * 2u, cudaMemcpyDeviceToHost, st), "fa D2H");
        ck(cudaStreamSynchronize(st), "fa sync");
        std::vector<uint16_t> got(got_all.begin(), got_all.begin() + ptrdiff_t(ref.size()));
        bool guard_ok = true;
        for (size_t i = ref.size(); i < total_o; ++i) {
            if (got_all[i] != uint16_t(0xBEEFu)) guard_ok = false;
        }
        bool det_ok = true;
        if (check_oob_and_det) {
            tqllm_cuda::vis_flash_attn_16(d_qkv.p, po, N, heads, hd, scale, bf16, st);
            std::vector<uint16_t> got2(total_o, 0u);
            ck(cudaMemcpyAsync(got2.data(), po, total_o * 2u, cudaMemcpyDeviceToHost, st), "fa D2H 2");
            ck(cudaStreamSynchronize(st), "fa sync 2");
            det_ok = (got2 == got_all);
        }
        const double ma = finite_max_abs_16(got, ref, bf16);
        check(std::isfinite(ma) && ma < 1.5e-2 && guard_ok && det_ok, label);
    };

    for (int n_tail : {9, 15, 16, 17, 31, 63}) {
        const std::string lbl = "flash_attn BF16 partial tile N=" + std::to_string(n_tail) + " (+ OOB guard & determinism)";
        run_oracle(n_tail, 2, 128, true, sc128, 0u, true, lbl.c_str());
    }
    run_oracle(37, 2, 128, true, sc128, 4u, false, "flash_attn BF16 out-4B-aligned only (safe generic fallback)");
    run_oracle(17, 1, 320, false, 1.0f / std::sqrt(320.0f), 0u, false, "flash_attn FP16 hd=320 two-pass generic fallback");

    // 5. Direct vis_flash_attn_bf16_128_tc fast-path refusal guards (must return false cleanly without error).
    {
        DevBuf<char> buf(4096);
        const auto * q = reinterpret_cast<const __nv_bfloat16 *>(buf.p);
        auto * o = reinterpret_cast<__nv_bfloat16 *>(buf.p + 2048);
        auto * o_4b = reinterpret_cast<__nv_bfloat16 *>(buf.p + 2052);
        check(!tqllm_cuda::vis_flash_attn_bf16_128_tc(q, o, 32, 1, 0.0f, st), "bf16_128_tc refuses scale == 0");
        check(!tqllm_cuda::vis_flash_attn_bf16_128_tc(q, o, 32, 1, -sc128, st), "bf16_128_tc refuses scale < 0");
        check(!tqllm_cuda::vis_flash_attn_bf16_128_tc(q, o, 32, 1, INFINITY, st), "bf16_128_tc refuses scale == +Inf");
        check(!tqllm_cuda::vis_flash_attn_bf16_128_tc(q, o, 32, 1, NAN, st), "bf16_128_tc refuses scale == NaN");
        check(!tqllm_cuda::vis_flash_attn_bf16_128_tc(q, o, 32, 65536, sc128, st), "bf16_128_tc refuses heads > 65535");
        check(!tqllm_cuda::vis_flash_attn_bf16_128_tc(q, o_4b, 32, 1, sc128, st), "bf16_128_tc refuses 4B-only out alignment");
        check(cudaGetLastError() == cudaSuccess, "bf16_128_tc refusal guards leave clean stream state");
    }

    // 6. Zero-size nullptr no-op guards and 32-bit work-item / grid.y overflow rejection.
    tqllm_cuda::vis_flash_attn_16(nullptr, nullptr, 0, 2, 128, sc128, true, st);
    tqllm_cuda::vis_layer_norm(nullptr, nullptr, nullptr, nullptr, 0, 32, 1e-5f, st);
    tqllm_cuda::vis_rms_norm(nullptr, nullptr, nullptr, 0, 32, 1e-5f, st);
    tqllm_cuda::vis_rms_norm_16(nullptr, nullptr, nullptr, 0, 32, 1e-5f, true, st);
    tqllm_cuda::vis_bias(nullptr, nullptr, 0, 32, true, st);
    tqllm_cuda::vis_bias_gelu_erf(nullptr, nullptr, 0, 32, st);
    tqllm_cuda::vis_swiglu(nullptr, nullptr, nullptr, 0, st);
    tqllm_cuda::vis_swiglu_16(nullptr, nullptr, 0, true, st);
    tqllm_cuda::vis_softmax_rows(nullptr, 0, 32, st);
    tqllm_cuda::vis_rope(nullptr, nullptr, 0, 2, 128, 768, 10000.0f, st);
    tqllm_cuda::vis_rope_pixtral_16(nullptr, nullptr, 0, 2, 128, 768, 10000.0f, true, st);
    tqllm_cuda::vis_unfold_merge(nullptr, nullptr, 0, 4, 8, 2, st);
    tqllm_cuda::vis_unfold_merge_16(nullptr, nullptr, 0, 4, 8, 2, false, st);
    tqllm_cuda::vis_assemble_ds41(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 8, st);
    tqllm_cuda::vis_assemble_pixtral(nullptr, nullptr, nullptr, nullptr, 0, 4, 8, st);
    ck(cudaStreamSynchronize(st), "no-op guards sync");
    check(cudaGetLastError() == cudaSuccess, "vision zero-size nullptr no-op guards leave clean stream state");

    bool threw_grid = false, threw_heads = false;
    try {
        tqllm_cuda::vis_gather_rows(nullptr, nullptr, nullptr, 1 << 24, 1, st);
    } catch (const std::invalid_argument &) {
        threw_grid = true;
    }
    try {
        tqllm_cuda::vis_flash_attn_16(nullptr, nullptr, 32, 65536, 128, sc128, true, st);
    } catch (const std::invalid_argument &) {
        threw_heads = true;
    }
    check(threw_grid && threw_heads && cudaGetLastError() == cudaSuccess,
          "vision launchers reject 32-bit work-item overflow (1<<24 rows) and heads > 65535");
}

}  // namespace

int main() try {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        (void) cudaGetLastError();
        std::puts("SKIP vision-hip (no GPU device)");
        return 77;
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream create");
    test_gather_rows(st);
    test_mm_scatter(st);
    test_norm_bias_and_fp16_unfold(st);
    test_swiglu_16_edge_cases(st);
    test_rope_pixtral_16_edge_cases(st);
    test_flash_attn_edge_cases(st);
    ck(cudaStreamDestroy(st), "stream destroy");
    if (fails) {
        std::printf("vision-hip: %d FAILED\n", fails);
        return 1;
    }
    std::puts("vision-hip: ok");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "vision-hip: %s\n", e.what());
    return 1;
}
