// Unit tests for multi-CTA Muse norm/prep kernels (parity vs single-CTA reference, determinism,
// d_part poison/bounds/fallback guards, boundary parity, row-count invariance, and CUDA-graph capture).
#include "muse_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kPartPoisonBits = 0x7fc00000u;
constexpr size_t kPartMaxFloats = 64u * 64u * 2u;
constexpr size_t kPartCanaryFloats = 64u;
constexpr size_t kPartAllocFloats = kPartMaxFloats + kPartCanaryFloats;

void ck_cuda(cudaError_t err, const char * where, int & fails) {
    if (err != cudaSuccess) {
        std::printf("FAIL [multicta_norm]: CUDA error at %s: %s\n", where, cudaGetErrorString(err));
        ++fails;
    }
}

void ck_last(const char * where, int & fails) {
    ck_cuda(cudaGetLastError(), where, fails);
    ck_cuda(cudaDeviceSynchronize(), where, fails);
}

bool dev_is_sm70(int & fails) {
    int dev = 0, maj = 0, min = 0;
    ck_cuda(cudaGetDevice(&dev), "cudaGetDevice", fails);
    ck_cuda(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev), "cc_major", fails);
    ck_cuda(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev), "cc_minor", fails);
    return maj == 7 && min == 0;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t u) {
    uint32_t b = uint32_t(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

std::vector<float> det_values(size_t n, uint32_t seed, float scale) {
    std::vector<float> out(n);
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        const float u = float(x & 0xffffu) / 32768.0f - 1.0f;
        out[i] = u * scale;
    }
    return out;
}

std::vector<char> encode_bf16(const std::vector<float> & vals) {
    std::vector<char> out(vals.size() * 2u);
    auto * dst = reinterpret_cast<uint16_t *>(out.data());
    for (size_t i = 0; i < vals.size(); ++i) {
        dst[i] = f32_to_bf16(vals[i]);
    }
    return out;
}

__nv_bfloat16 * dev_bf16(const std::vector<float> & v, int & fails) {
    auto bytes = encode_bf16(v);
    __nv_bfloat16 * p = nullptr;
    ck_cuda(cudaMalloc(&p, bytes.size()), "cudaMalloc(bf16)", fails);
    ck_cuda(cudaMemcpy(p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "cudaMemcpy(bf16)", fails);
    return p;
}

float * dev_f32(const std::vector<float> & v, int & fails) {
    float * p = nullptr;
    ck_cuda(cudaMalloc(&p, v.size() * sizeof(float)), "cudaMalloc(f32)", fails);
    ck_cuda(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(f32)", fails);
    return p;
}

std::vector<uint8_t> host_bytes(const void * p, size_t bytes, int & fails) {
    std::vector<uint8_t> h(bytes);
    ck_cuda(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(D2H)", fails);
    return h;
}

float max_diff_16(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, bool is_bf16, bool & non_finite) {
    const size_t n = a.size() / 2u;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, a.data() + i * 2u, 2u);
        std::memcpy(&ub, b.data() + i * 2u, 2u);
        float fa = 0.0f, fb = 0.0f;
        if (is_bf16) {
            fa = bf16_to_f32(ua);
            fb = bf16_to_f32(ub);
        } else {
            __half ha, hb;
            std::memcpy(&ha, &ua, 2u);
            std::memcpy(&hb, &ub, 2u);
            fa = __half2float(ha);
            fb = __half2float(hb);
        }
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            non_finite = true;
            return INFINITY;
        }
        mx = std::max(mx, std::fabs(fa - fb));
    }
    return mx;
}

void poison_part(float * d_part, size_t total_floats, int & fails) {
    std::vector<uint32_t> fill(total_floats, kPartPoisonBits);
    ck_cuda(cudaMemcpy(d_part, fill.data(), total_floats * sizeof(uint32_t), cudaMemcpyHostToDevice),
            "poison_part", fails);
}

void verify_part_usage(const float * d_part, size_t total_floats, size_t used_floats, const char * tag, int & fails) {
    std::vector<uint32_t> got(total_floats, 0u);
    ck_cuda(cudaMemcpy(got.data(), d_part, total_floats * sizeof(uint32_t), cudaMemcpyDeviceToHost),
            "verify_part_usage", fails);
    for (size_t i = 0; i < used_floats; ++i) {
        float f = 0.0f;
        std::memcpy(&f, &got[i], sizeof(f));
        if (!std::isfinite(f)) {
            std::printf("FAIL [multicta_norm]: %s left non-finite at part[%zu]=0x%08x\n", tag, i, got[i]);
            ++fails;
            return;
        }
    }
    for (size_t i = used_floats; i < total_floats; ++i) {
        if (got[i] != kPartPoisonBits) {
            std::printf("FAIL [multicta_norm]: %s overwrote untouched/canary part[%zu]=0x%08x\n", tag, i, got[i]);
            ++fails;
            return;
        }
    }
}

std::vector<uint8_t> cpu_post_resid_only(const std::vector<float> & x_in, const std::vector<float> & pr_in,
                                         const std::vector<float> & post_w, int rows, int cols,
                                         float post_eps, float post_offset) {
    auto x_b = encode_bf16(x_in);
    auto pr_b = encode_bf16(pr_in);
    std::vector<uint8_t> out(size_t(rows) * size_t(cols) * 2u);
    for (int r = 0; r < rows; ++r) {
        const size_t base = size_t(r) * size_t(cols);
        double sum = 0.0;
        for (int i = 0; i < cols; ++i) {
            uint16_t up = 0;
            std::memcpy(&up, pr_b.data() + (base + size_t(i)) * 2u, 2u);
            const float a = bf16_to_f32(up);
            sum += double(a) * double(a);
        }
        const float inv = 1.0f / std::sqrt(float(sum) / float(cols) + post_eps);
        for (int i = 0; i < cols; ++i) {
            uint16_t ux = 0, up = 0;
            std::memcpy(&ux, x_b.data() + (base + size_t(i)) * 2u, 2u);
            std::memcpy(&up, pr_b.data() + (base + size_t(i)) * 2u, 2u);
            const float po = bf16_to_f32(f32_to_bf16((post_w[size_t(i)] + post_offset) * (bf16_to_f32(up) * inv)));
            const uint16_t xn = f32_to_bf16(bf16_to_f32(ux) + po);
            std::memcpy(out.data() + (base + size_t(i)) * 2u, &xn, 2u);
        }
    }
    return out;
}

}  // namespace

namespace tqllm {

int check_multicta_norm_prep() {
    namespace mk = tqllm_muse;
    int fails = 0;
    float worst_diff = 0.0f;
    const bool sm70 = dev_is_sm70(fails);

    const int dims[] = {128, 256, 288, 384, 2048, 4096, 6656, 12288};
    const int row_counts[] = {1, 2, 5, 16, 17, 32, 64, 65};
    const mk::PrepOut modes[] = {
        mk::PrepOut::Bf16, mk::PrepOut::F16Plain, mk::PrepOut::F16Tq3Rot32, mk::PrepOut::F16Tq4Rot128
    };
    float * d_part = nullptr;
    ck_cuda(cudaMalloc(&d_part, kPartAllocFloats * sizeof(float)), "cudaMalloc(d_part)", fails);

    for (int cols : dims) {
        const auto vw1 = det_values(size_t(cols), 911 + uint32_t(cols), 0.7f);
        const auto vw2 = det_values(size_t(cols), 921 + uint32_t(cols), 0.7f);
        auto * dw1 = dev_f32(vw1, fails);
        auto * dw2 = dev_f32(vw2, fails);
        const int n_splits = std::min((cols + 127) / 128, 64);

        for (int rows : row_counts) {
            if (rows >= 64 && cols == 12288) continue;
            const size_t n_rc = size_t(rows) * size_t(cols);
            const auto vx = det_values(n_rc, 931 + uint32_t(cols + rows), 0.8f);
            const auto vpr = det_values(n_rc, 941 + uint32_t(cols + rows), 0.6f);
            auto * dx_ref = dev_bf16(vx, fails);
            auto * dx_got = dev_bf16(vx, fails);
            auto * dx_det = dev_bf16(vx, fails);
            auto * dpr = dev_bf16(vpr, fails);
            void * out_ref = nullptr, * out_got = nullptr, * out_det = nullptr;
            ck_cuda(cudaMalloc(&out_ref, n_rc * 2u), "cudaMalloc(out_ref)", fails);
            ck_cuda(cudaMalloc(&out_got, n_rc * 2u), "cudaMalloc(out_got)", fails);
            ck_cuda(cudaMalloc(&out_det, n_rc * 2u), "cudaMalloc(out_det)", fails);
            const size_t active_3pass = (sm70 && rows <= 64 && cols > 128) ? (2u * size_t(rows) * size_t(n_splits)) : 0u;

            for (mk::PrepOut mode : modes) {
                const bool out_bf16 = (mode == mk::PrepOut::Bf16);
                auto x_bytes = encode_bf16(vx);

                ck_cuda(cudaMemcpy(dx_ref, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice), "cp_ref1", fails);
                ck_cuda(cudaMemcpy(dx_got, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice), "cp_got1", fails);
                ck_cuda(cudaMemcpy(dx_det, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice), "cp_det1", fails);
                mk::rms_scaleless_and_prenorm(dx_ref, dw1, out_ref, rows, cols, 1e-5f, 1.0f, mode, nullptr);
                poison_part(d_part, kPartAllocFloats, fails);
                mk::rms_scaleless_and_prenorm(dx_got, dw1, out_got, rows, cols, 1e-5f, 1.0f, mode, nullptr,
                                              d_part, kPartMaxFloats);
                ck_last("rms_scaleless_and_prenorm", fails);
                verify_part_usage(d_part, kPartAllocFloats, active_3pass, "rms_scaleless", fails);
                mk::rms_scaleless_and_prenorm(dx_det, dw1, out_det, rows, cols, 1e-5f, 1.0f, mode, nullptr,
                                              d_part, kPartMaxFloats);
                ck_last("rms_scaleless_det", fails);

                bool nf1 = false;
                const float dx_d1 = max_diff_16(host_bytes(dx_ref, n_rc * 2u, fails),
                                                host_bytes(dx_got, n_rc * 2u, fails), true, nf1);
                const float do_d1 = max_diff_16(host_bytes(out_ref, n_rc * 2u, fails),
                                                host_bytes(out_got, n_rc * 2u, fails), out_bf16, nf1);
                if (!nf1) worst_diff = std::max({worst_diff, dx_d1, do_d1});
                if (nf1 || dx_d1 > 2e-2f || do_d1 > 3e-2f ||
                    host_bytes(dx_got, n_rc * 2u, fails) != host_bytes(dx_det, n_rc * 2u, fails) ||
                    host_bytes(out_got, n_rc * 2u, fails) != host_bytes(out_det, n_rc * 2u, fails)) {
                    std::printf("FAIL [multicta_norm]: rms_scaleless cols=%d rows=%d mode=%d nf=%d dx=%.5f do=%.5f\n",
                                cols, rows, int(mode), int(nf1), dx_d1, do_d1);
                    ++fails;
                }

                ck_cuda(cudaMemcpy(dx_ref, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice), "cp_ref2", fails);
                ck_cuda(cudaMemcpy(dx_got, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice), "cp_got2", fails);
                ck_cuda(cudaMemcpy(dx_det, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice), "cp_det2", fails);
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx_ref, dw2, 1e-5f, 1.0f, out_ref,
                                            rows, cols, mode, nullptr);
                poison_part(d_part, kPartAllocFloats, fails);
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx_got, dw2, 1e-5f, 1.0f, out_got,
                                            rows, cols, mode, nullptr, d_part, kPartMaxFloats);
                ck_last("post_resid_prenorm_prep", fails);
                verify_part_usage(d_part, kPartAllocFloats, active_3pass, "post_resid", fails);
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx_det, dw2, 1e-5f, 1.0f, out_det,
                                            rows, cols, mode, nullptr, d_part, kPartMaxFloats);
                ck_last("post_resid_det", fails);

                bool nf2 = false;
                const float dx_d2 = max_diff_16(host_bytes(dx_ref, n_rc * 2u, fails),
                                                host_bytes(dx_got, n_rc * 2u, fails), true, nf2);
                const float do_d2 = max_diff_16(host_bytes(out_ref, n_rc * 2u, fails),
                                                host_bytes(out_got, n_rc * 2u, fails), out_bf16, nf2);
                if (!nf2) worst_diff = std::max({worst_diff, dx_d2, do_d2});
                if (nf2 || dx_d2 > 2e-2f || do_d2 > 3e-2f ||
                    host_bytes(dx_got, n_rc * 2u, fails) != host_bytes(dx_det, n_rc * 2u, fails) ||
                    host_bytes(out_got, n_rc * 2u, fails) != host_bytes(out_det, n_rc * 2u, fails)) {
                    std::printf("FAIL [multicta_norm]: post_resid cols=%d rows=%d mode=%d nf=%d dx=%.5f do=%.5f\n",
                                cols, rows, int(mode), int(nf2), dx_d2, do_d2);
                    ++fails;
                }
            }
            cudaFree(dx_ref); cudaFree(dx_got); cudaFree(dx_det); cudaFree(dpr);
            cudaFree(out_ref); cudaFree(out_got); cudaFree(out_det);
        }

        // Fallback guards + next_w==nullptr independent ref & split-boundary 0-ULP parity.
        if (cols == 2048 || cols == 4096) {
            for (int rows : {1, 8, 16, 32, 64}) {
                if (cols == 4096 && (rows == 8 || rows == 32)) continue;
                const size_t f_rc = size_t(rows) * size_t(cols);
                const auto vx_f = det_values(f_rc, 955 + uint32_t(rows + cols), 0.7f);
                const auto vpr_f = det_values(f_rc, 956 + uint32_t(rows + cols), 0.5f);
                const auto x_bytes = encode_bf16(vx_f);
                auto * dx_fused = dev_bf16(vx_f, fails);
                auto * dx_split = dev_bf16(vx_f, fails);
                auto * dpr_f = dev_bf16(vpr_f, fails);
                void * o_fused = nullptr, * o_split = nullptr;
                ck_cuda(cudaMalloc(&o_fused, f_rc * 2u), "cudaMalloc(o_fused)", fails);
                ck_cuda(cudaMalloc(&o_split, f_rc * 2u), "cudaMalloc(o_split)", fails);

                if (rows == 1 && cols == 2048) {
                    auto * dx_fb = dev_bf16(vx_f, fails);
                    mk::rms_scaleless_and_prenorm(dx_fused, dw1, o_fused, 1, cols, 1e-5f, 1.0f, mk::PrepOut::Bf16, nullptr);
                    poison_part(d_part, kPartAllocFloats, fails);
                    mk::rms_scaleless_and_prenorm(dx_fb, dw1, o_split, 1, cols, 1e-5f, 1.0f, mk::PrepOut::Bf16, nullptr,
                                                  d_part, 1u);
                    ck_last("small_part_fallback", fails);
                    verify_part_usage(d_part, kPartAllocFloats, 0u, "small_part_fallback", fails);
                    if (host_bytes(dx_fused, f_rc * 2u, fails) != host_bytes(dx_fb, f_rc * 2u, fails) ||
                        host_bytes(o_fused, f_rc * 2u, fails) != host_bytes(o_split, f_rc * 2u, fails)) {
                        std::printf("FAIL [multicta_norm]: small part_floats fallback\n");
                        ++fails;
                    }
                    mk::rms_centered_prep(dx_fused, dw2, o_fused, 1, cols, 1e-5f, 1.0f, mk::PrepOut::Bf16, nullptr);
                    poison_part(d_part, kPartAllocFloats, fails);
                    mk::rms_centered_prep(dx_fused, dw2, o_split, 1, cols, 1e-5f, 1.0f, mk::PrepOut::Bf16, nullptr,
                                          d_part, 1u);
                    ck_last("centered_small_part_fallback", fails);
                    verify_part_usage(d_part, kPartAllocFloats, 0u, "centered_small_part_fallback", fails);
                    if (host_bytes(o_fused, f_rc * 2u, fails) != host_bytes(o_split, f_rc * 2u, fails)) {
                        std::printf("FAIL [multicta_norm]: rms_centered_prep small part_floats fallback\n");
                        ++fails;
                    }
                    cudaFree(dx_fb);
                }

                for (mk::PrepOut mode : modes) {
                    ck_cuda(cudaMemcpy(dx_fused, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice), "cp_fused", fails);
                    ck_cuda(cudaMemcpy(dx_split, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice), "cp_split", fails);
                    mk::post_resid_prenorm_prep(dpr_f, dw1, 1e-8f, 1.0f, dx_fused, dw2, 1e-5f, 1.0f, o_fused,
                                                rows, cols, mode, nullptr, d_part, kPartMaxFloats);
                    poison_part(d_part, kPartAllocFloats, fails);
                    mk::post_resid_prenorm_prep(dpr_f, dw1, 1e-8f, 1.0f, dx_split, nullptr, 0.0f, 0.0f, nullptr,
                                                rows, cols, mode, nullptr, d_part, kPartMaxFloats);
                    ck_last("post_resid_only", fails);
                    verify_part_usage(d_part, kPartAllocFloats, sm70 ? (size_t(rows) * size_t(n_splits)) : 0u,
                                      "post_resid_only", fails);
                    poison_part(d_part, kPartAllocFloats, fails);
                    mk::rms_centered_prep(dx_split, dw2, o_split, rows, cols, 1e-5f, 1.0f, mode, nullptr,
                                          d_part, kPartMaxFloats);
                    ck_last("rms_centered_prep", fails);
                    verify_part_usage(d_part, kPartAllocFloats, sm70 ? (size_t(rows) * size_t(n_splits)) : 0u,
                                      "rms_centered_prep", fails);
                    if (host_bytes(dx_fused, f_rc * 2u, fails) != host_bytes(dx_split, f_rc * 2u, fails) ||
                        host_bytes(o_fused, f_rc * 2u, fails) != host_bytes(o_split, f_rc * 2u, fails)) {
                        std::printf("FAIL [multicta_norm]: boundary split parity cols=%d rows=%d mode=%d\n",
                                    cols, rows, int(mode));
                        ++fails;
                    }
                    if (mode == mk::PrepOut::Bf16 && cols == 2048 && rows == 16) {
                        const auto cpu_x = cpu_post_resid_only(vx_f, vpr_f, vw1, rows, cols, 1e-8f, 1.0f);
                        bool nf_cpu = false;
                        const float cd = max_diff_16(cpu_x, host_bytes(dx_split, f_rc * 2u, fails), true, nf_cpu);
                        if (nf_cpu || cd > 2e-2f) {
                            std::printf("FAIL [multicta_norm]: next_w==nullptr cpu ref nf=%d diff=%.5f\n",
                                        int(nf_cpu), cd);
                            ++fails;
                        }
                    }
                }
                cudaFree(dx_fused); cudaFree(dx_split); cudaFree(dpr_f);
                cudaFree(o_fused); cudaFree(o_split);
            }
        }

        // Row-count invariance (rows=1 vs {16, 32, 64}) and CUDA-graph capture/replay safety (including cols=12288).
        for (int g_rows : {16, 32, 64}) {
            if (g_rows == 64 && cols != 2048 && cols != 4096) continue;
            if ((g_rows == 16 || g_rows == 32) && cols > 6656 && cols != 12288) continue;
            if (g_rows == 32 && cols != 2048 && cols != 12288) continue;
            for (mk::PrepOut gmode : {mk::PrepOut::F16Tq3Rot32, mk::PrepOut::F16Tq4Rot128}) {
                const size_t g_elems = size_t(g_rows) * size_t(cols);
                const auto vx = det_values(g_elems, 971 + uint32_t(cols + g_rows), 0.7f);
                const auto vpr = det_values(g_elems, 981 + uint32_t(cols + g_rows), 0.5f);
                const auto x_bytes = encode_bf16(vx);
                auto * dx1 = dev_bf16(vx, fails);
                auto * dxn = dev_bf16(vx, fails);
                auto * dxg = dev_bf16(vx, fails);
                auto * dpr = dev_bf16(vpr, fails);
                void * o1 = nullptr, * on1 = nullptr, * on2 = nullptr, * og1 = nullptr, * og2 = nullptr;
                ck_cuda(cudaMalloc(&o1, size_t(cols) * 2u), "cudaMalloc(o1)", fails);
                ck_cuda(cudaMalloc(&on1, g_elems * 2u), "cudaMalloc(on1)", fails);
                ck_cuda(cudaMalloc(&on2, g_elems * 2u), "cudaMalloc(on2)", fails);
                ck_cuda(cudaMalloc(&og1, g_elems * 2u), "cudaMalloc(og1)", fails);
                ck_cuda(cudaMalloc(&og2, g_elems * 2u), "cudaMalloc(og2)", fails);

                mk::rms_scaleless_and_prenorm(dx1, dw1, o1, 1, cols, 1e-5f, 1.0f, gmode, nullptr, d_part, kPartMaxFloats);
                mk::rms_scaleless_and_prenorm(dxn, dw1, on1, g_rows, cols, 1e-5f, 1.0f, gmode, nullptr,
                                              d_part, kPartMaxFloats);
                ck_last("row_inv_rms", fails);
                if (host_bytes(dx1, size_t(cols) * 2u, fails) != host_bytes(dxn, size_t(cols) * 2u, fails) ||
                    host_bytes(o1, size_t(cols) * 2u, fails) != host_bytes(on1, size_t(cols) * 2u, fails)) {
                    std::printf("FAIL [multicta_norm]: row-invariance rms_scaleless cols=%d rows=%d mode=%d\n",
                                cols, g_rows, int(gmode));
                    ++fails;
                }
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx1, dw2, 1e-5f, 1.0f, o1,
                                            1, cols, gmode, nullptr, d_part, kPartMaxFloats);
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dxn, dw2, 1e-5f, 1.0f, on2,
                                            g_rows, cols, gmode, nullptr, d_part, kPartMaxFloats);
                ck_last("row_inv_post", fails);
                if (host_bytes(dx1, size_t(cols) * 2u, fails) != host_bytes(dxn, size_t(cols) * 2u, fails) ||
                    host_bytes(o1, size_t(cols) * 2u, fails) != host_bytes(on2, size_t(cols) * 2u, fails)) {
                    std::printf("FAIL [multicta_norm]: row-invariance post_resid cols=%d rows=%d mode=%d\n",
                                cols, g_rows, int(gmode));
                    ++fails;
                }

                cudaStream_t cap_stream = nullptr;
                ck_cuda(cudaStreamCreate(&cap_stream), "cudaStreamCreate", fails);
                ck_cuda(cudaMemcpyAsync(dxg, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice, cap_stream),
                        "cp_graph", fails);
                ck_cuda(cudaStreamSynchronize(cap_stream), "sync_graph_pre", fails);
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    mk::rms_scaleless_and_prenorm(dxg, dw1, og1, g_rows, cols, 1e-5f, 1.0f, gmode,
                                                  cap_stream, d_part, kPartMaxFloats);
                    mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dxg, dw2, 1e-5f, 1.0f, og2,
                                                g_rows, cols, gmode, cap_stream, d_part, kPartMaxFloats);
                    if (cudaStreamEndCapture(cap_stream, &graph) == cudaSuccess &&
                        cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                        ck_cuda(cudaGraphLaunch(exec, cap_stream), "cudaGraphLaunch_1", fails);
                        ck_cuda(cudaStreamSynchronize(cap_stream), "sync_graph_1", fails);
                        if (host_bytes(dxg, g_elems * 2u, fails) != host_bytes(dxn, g_elems * 2u, fails) ||
                            host_bytes(og1, g_elems * 2u, fails) != host_bytes(on1, g_elems * 2u, fails) ||
                            host_bytes(og2, g_elems * 2u, fails) != host_bytes(on2, g_elems * 2u, fails)) {
                            std::printf("FAIL [multicta_norm]: cuda graph mismatch cols=%d rows=%d mode=%d\n",
                                        cols, g_rows, int(gmode));
                            ++fails;
                        }
                        ck_cuda(cudaMemcpyAsync(dxg, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice, cap_stream),
                                "cp_graph_replay", fails);
                        ck_cuda(cudaGraphLaunch(exec, cap_stream), "cudaGraphLaunch_2", fails);
                        ck_cuda(cudaStreamSynchronize(cap_stream), "sync_graph_2", fails);
                        if (host_bytes(dxg, g_elems * 2u, fails) != host_bytes(dxn, g_elems * 2u, fails) ||
                            host_bytes(og1, g_elems * 2u, fails) != host_bytes(on1, g_elems * 2u, fails) ||
                            host_bytes(og2, g_elems * 2u, fails) != host_bytes(on2, g_elems * 2u, fails)) {
                            std::printf("FAIL [multicta_norm]: cuda graph replay mismatch cols=%d rows=%d mode=%d\n",
                                        cols, g_rows, int(gmode));
                            ++fails;
                        }
                    } else {
                        std::printf("FAIL [multicta_norm]: cuda graph instantiate failed cols=%d\n", cols);
                        ++fails;
                    }
                } else {
                    std::printf("FAIL [multicta_norm]: cuda stream capture begin failed cols=%d\n", cols);
                    ++fails;
                }
                if (exec) cudaGraphExecDestroy(exec);
                if (graph) cudaGraphDestroy(graph);
                cudaStreamDestroy(cap_stream);
                cudaFree(dx1); cudaFree(dxn); cudaFree(dxg); cudaFree(dpr);
                cudaFree(o1); cudaFree(on1); cudaFree(on2); cudaFree(og1); cudaFree(og2);
            }
        }
        cudaFree(dw1); cudaFree(dw2);
    }

    cudaFree(d_part);
    std::printf("case %-18s worst_diff=%.5f -> %s\n", "multicta_norm_prep", worst_diff, fails ? "FAIL" : "PASS");
    return fails;
}

}  // namespace tqllm
