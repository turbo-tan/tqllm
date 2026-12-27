// Unit tests for multi-CTA Muse norm/prep kernels (parity vs single-CTA reference, determinism,
// row-count invariance, and CUDA-graph capture safety across hidden dims and row counts).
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

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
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

__nv_bfloat16 * dev_bf16(const std::vector<float> & v) {
    auto bytes = encode_bf16(v);
    __nv_bfloat16 * p = nullptr;
    cudaMalloc(&p, bytes.size());
    cudaMemcpy(p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice);
    return p;
}

float * dev_f32(const std::vector<float> & v) {
    float * p = nullptr;
    cudaMalloc(&p, v.size() * sizeof(float));
    cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    return p;
}

std::vector<uint8_t> host_bytes(const void * p, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost);
    return h;
}

float max_diff_16(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, bool is_bf16) {
    const size_t n = a.size() / 2u;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, a.data() + i * 2u, 2u);
        std::memcpy(&ub, b.data() + i * 2u, 2u);
        float fa = 0.0f, fb = 0.0f;
        if (is_bf16) {
            uint32_t ba = uint32_t(ua) << 16, bb = uint32_t(ub) << 16;
            std::memcpy(&fa, &ba, 4u);
            std::memcpy(&fb, &bb, 4u);
        } else {
            __half ha, hb;
            std::memcpy(&ha, &ua, 2u);
            std::memcpy(&hb, &ub, 2u);
            fa = __half2float(ha);
            fb = __half2float(hb);
        }
        mx = std::max(mx, std::fabs(fa - fb));
    }
    return mx;
}

}  // namespace

namespace tqllm {

int check_multicta_norm_prep() {
    namespace mk = tqllm_muse;
    int fails = 0;
    float worst_diff = 0.0f;

    const int dims[] = {128, 256, 288, 384, 2048, 4096, 6656, 12288};
    const int row_counts[] = {1, 2, 5, 16, 17, 33};
    const mk::PrepOut modes[] = {
        mk::PrepOut::Bf16, mk::PrepOut::F16Plain, mk::PrepOut::F16Tq3Rot32, mk::PrepOut::F16Tq4Rot128
    };
    const size_t part_floats = 32u * 64u * 2u;
    float * d_part = nullptr;
    cudaMalloc(&d_part, part_floats * sizeof(float));

    for (int cols : dims) {
        const auto vw1 = det_values(size_t(cols), 911 + uint32_t(cols), 0.7f);
        const auto vw2 = det_values(size_t(cols), 921 + uint32_t(cols), 0.7f);
        auto * dw1 = dev_f32(vw1);
        auto * dw2 = dev_f32(vw2);
        for (int rows : row_counts) {
            if (rows == 33 && cols == 12288) continue;  // covered by smaller row/dim combinations
            const size_t n_rc = size_t(rows) * size_t(cols);
            const auto vx = det_values(n_rc, 931 + uint32_t(cols + rows), 0.8f);
            const auto vpr = det_values(n_rc, 941 + uint32_t(cols + rows), 0.6f);
            auto * dx_ref = dev_bf16(vx);
            auto * dx_got = dev_bf16(vx);
            auto * dx_det = dev_bf16(vx);
            auto * dpr = dev_bf16(vpr);
            void * out_ref = nullptr;
            void * out_got = nullptr;
            void * out_det = nullptr;
            cudaMalloc(&out_ref, n_rc * 2u);
            cudaMalloc(&out_got, n_rc * 2u);
            cudaMalloc(&out_det, n_rc * 2u);

            for (mk::PrepOut mode : modes) {
                const bool out_bf16 = (mode == mk::PrepOut::Bf16);
                auto x_bytes = encode_bf16(vx);

                cudaMemcpy(dx_ref, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dx_got, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dx_det, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice);
                mk::rms_scaleless_and_prenorm(dx_ref, dw1, out_ref, rows, cols, 1e-5f, 1.0f, mode, nullptr);
                mk::rms_scaleless_and_prenorm(dx_got, dw1, out_got, rows, cols, 1e-5f, 1.0f, mode, nullptr,
                                              d_part, part_floats);
                mk::rms_scaleless_and_prenorm(dx_det, dw1, out_det, rows, cols, 1e-5f, 1.0f, mode, nullptr,
                                              d_part, part_floats);
                const float dx_d1 = max_diff_16(host_bytes(dx_ref, n_rc * 2u), host_bytes(dx_got, n_rc * 2u), true);
                const float do_d1 = max_diff_16(host_bytes(out_ref, n_rc * 2u), host_bytes(out_got, n_rc * 2u), out_bf16);
                worst_diff = std::max({worst_diff, dx_d1, do_d1});
                if (dx_d1 > 2e-2f || do_d1 > 3e-2f ||
                    host_bytes(dx_got, n_rc * 2u) != host_bytes(dx_det, n_rc * 2u) ||
                    host_bytes(out_got, n_rc * 2u) != host_bytes(out_det, n_rc * 2u)) {
                    std::printf("FAIL [multicta_norm]: rms_scaleless cols=%d rows=%d mode=%d dx=%.5f do=%.5f\n",
                                cols, rows, int(mode), dx_d1, do_d1);
                    ++fails;
                }

                cudaMemcpy(dx_ref, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dx_got, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dx_det, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice);
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx_ref, dw2, 1e-5f, 1.0f, out_ref,
                                            rows, cols, mode, nullptr);
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx_got, dw2, 1e-5f, 1.0f, out_got,
                                            rows, cols, mode, nullptr, d_part, part_floats);
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx_det, dw2, 1e-5f, 1.0f, out_det,
                                            rows, cols, mode, nullptr, d_part, part_floats);
                const float dx_d2 = max_diff_16(host_bytes(dx_ref, n_rc * 2u), host_bytes(dx_got, n_rc * 2u), true);
                const float do_d2 = max_diff_16(host_bytes(out_ref, n_rc * 2u), host_bytes(out_got, n_rc * 2u), out_bf16);
                worst_diff = std::max({worst_diff, dx_d2, do_d2});
                if (dx_d2 > 2e-2f || do_d2 > 3e-2f ||
                    host_bytes(dx_got, n_rc * 2u) != host_bytes(dx_det, n_rc * 2u) ||
                    host_bytes(out_got, n_rc * 2u) != host_bytes(out_det, n_rc * 2u)) {
                    std::printf("FAIL [multicta_norm]: post_resid cols=%d rows=%d mode=%d dx=%.5f do=%.5f\n",
                                cols, rows, int(mode), dx_d2, do_d2);
                    ++fails;
                }
            }
            cudaFree(dx_ref); cudaFree(dx_got); cudaFree(dx_det); cudaFree(dpr);
            cudaFree(out_ref); cudaFree(out_got); cudaFree(out_det);
        }

        // Fallback when part_floats is insufficient or next_w == nullptr.
        if (cols == 2048) {
            const size_t f_rc = size_t(cols);
            const auto vx_f = det_values(f_rc, 955, 0.7f);
            const auto vpr_f = det_values(f_rc, 956, 0.5f);
            auto * dx_a = dev_bf16(vx_f);
            auto * dx_b = dev_bf16(vx_f);
            auto * dpr_f = dev_bf16(vpr_f);
            void * oa = nullptr, * ob = nullptr;
            cudaMalloc(&oa, f_rc * 2u);
            cudaMalloc(&ob, f_rc * 2u);
            mk::rms_scaleless_and_prenorm(dx_a, dw1, oa, 1, cols, 1e-5f, 1.0f, mk::PrepOut::Bf16, nullptr);
            mk::rms_scaleless_and_prenorm(dx_b, dw1, ob, 1, cols, 1e-5f, 1.0f, mk::PrepOut::Bf16, nullptr, d_part, 1u);
            if (host_bytes(dx_a, f_rc * 2u) != host_bytes(dx_b, f_rc * 2u) ||
                host_bytes(oa, f_rc * 2u) != host_bytes(ob, f_rc * 2u)) {
                std::printf("FAIL [multicta_norm]: small part_floats fallback\n");
                ++fails;
            }
            mk::post_resid_prenorm_prep(dpr_f, dw1, 1e-8f, 1.0f, dx_a, nullptr, 0.0f, 0.0f, nullptr,
                                        1, cols, mk::PrepOut::Bf16, nullptr);
            mk::post_resid_prenorm_prep(dpr_f, dw1, 1e-8f, 1.0f, dx_b, nullptr, 0.0f, 0.0f, nullptr,
                                        1, cols, mk::PrepOut::Bf16, nullptr, d_part, part_floats);
            if (host_bytes(dx_a, f_rc * 2u) != host_bytes(dx_b, f_rc * 2u)) {
                std::printf("FAIL [multicta_norm]: next_w==nullptr fallback\n");
                ++fails;
            }
            cudaFree(dx_a); cudaFree(dx_b); cudaFree(dpr_f); cudaFree(oa); cudaFree(ob);
        }

        // Row-count invariance (row 0 of rows=1 == row 0 of rows=16) and CUDA-graph capture safety.
        if (cols > 6656) {
            cudaFree(dw1); cudaFree(dw2);
            continue;
        }
        for (mk::PrepOut gmode : {mk::PrepOut::F16Tq3Rot32, mk::PrepOut::F16Tq4Rot128}) {
            const int g_rows = 16;
            const size_t g_elems = size_t(g_rows) * size_t(cols);
            const auto vx = det_values(g_elems, 971 + uint32_t(cols), 0.7f);
            const auto vpr = det_values(g_elems, 981 + uint32_t(cols), 0.5f);
            const auto x_bytes = encode_bf16(vx);
            auto * dx1 = dev_bf16(vx);
            auto * dx16 = dev_bf16(vx);
            auto * dxg = dev_bf16(vx);
            auto * dpr = dev_bf16(vpr);
            void * o1 = nullptr, * o16 = nullptr, * og = nullptr;
            cudaMalloc(&o1, size_t(cols) * 2u);
            cudaMalloc(&o16, g_elems * 2u);
            cudaMalloc(&og, g_elems * 2u);

            mk::rms_scaleless_and_prenorm(dx1, dw1, o1, 1, cols, 1e-5f, 1.0f, gmode, nullptr, d_part, part_floats);
            mk::rms_scaleless_and_prenorm(dx16, dw1, o16, g_rows, cols, 1e-5f, 1.0f, gmode, nullptr, d_part, part_floats);
            if (host_bytes(dx1, size_t(cols) * 2u) != host_bytes(dx16, size_t(cols) * 2u) ||
                host_bytes(o1, size_t(cols) * 2u) != host_bytes(o16, size_t(cols) * 2u)) {
                std::printf("FAIL [multicta_norm]: row-invariance rms_scaleless cols=%d mode=%d\n", cols, int(gmode));
                ++fails;
            }
            mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx1, dw2, 1e-5f, 1.0f, o1,
                                        1, cols, gmode, nullptr, d_part, part_floats);
            mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx16, dw2, 1e-5f, 1.0f, o16,
                                        g_rows, cols, gmode, nullptr, d_part, part_floats);
            if (host_bytes(dx1, size_t(cols) * 2u) != host_bytes(dx16, size_t(cols) * 2u) ||
                host_bytes(o1, size_t(cols) * 2u) != host_bytes(o16, size_t(cols) * 2u)) {
                std::printf("FAIL [multicta_norm]: row-invariance post_resid cols=%d mode=%d\n", cols, int(gmode));
                ++fails;
            }

            cudaStream_t cap_stream = nullptr;
            cudaStreamCreate(&cap_stream);
            cudaMemcpyAsync(dxg, x_bytes.data(), x_bytes.size(), cudaMemcpyHostToDevice, cap_stream);
            cudaStreamSynchronize(cap_stream);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                mk::rms_scaleless_and_prenorm(dxg, dw1, og, g_rows, cols, 1e-5f, 1.0f, gmode,
                                              cap_stream, d_part, part_floats);
                mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dxg, dw2, 1e-5f, 1.0f, og,
                                            g_rows, cols, gmode, cap_stream, d_part, part_floats);
                if (cudaStreamEndCapture(cap_stream, &graph) == cudaSuccess &&
                    cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                    cudaGraphLaunch(exec, cap_stream);
                    cudaStreamSynchronize(cap_stream);
                    if (host_bytes(dxg, g_elems * 2u) != host_bytes(dx16, g_elems * 2u) ||
                        host_bytes(og, g_elems * 2u) != host_bytes(o16, g_elems * 2u)) {
                        std::printf("FAIL [multicta_norm]: cuda graph capture mismatch cols=%d mode=%d\n", cols, int(gmode));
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
            cudaFree(dx1); cudaFree(dx16); cudaFree(dxg); cudaFree(dpr);
            cudaFree(o1); cudaFree(o16); cudaFree(og);
        }
        cudaFree(dw1); cudaFree(dw2);
    }

    cudaFree(d_part);
    std::printf("case %-18s worst_diff=%.5f -> %s\n", "multicta_norm_prep", worst_diff, fails ? "FAIL" : "PASS");
    return fails;
}

}  // namespace tqllm
