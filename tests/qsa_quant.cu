// QSA quantized KV formats (qsa-q8 and qsa-q8q4): quantization and selected-position attention against BF16 at both
// decode (split_grouped) and prefill (tensor cores) Flash-Next shapes, plus dense prefill path and kv_format registry.
#include "formats/kv/kv_qsa.cuh"
#include "formats/kv/kv_format.hpp"
#include "formats/kv/kv_records.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / std::sqrt(std::max(1e-30, na * nb));
}

int main() {
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 7) { std::printf("qsa_quant: skipped (sm < 70)\n"); return 77; }

    const auto * f8 = tqllm::kv_format("qsa-q8");
    const auto * f84 = tqllm::kv_format("qsa-q8q4");
    if (!f8->selected_ok() || !f84->selected_ok() || f8->key_bytes(1, 2, 256) != 544 ||
        f8->value_bytes(1, 2, 256) != 544 || f84->value_bytes(1, 2, 256) != 288) {
        std::printf("FAIL: kv_format metadata mismatch\n");
        return 1;
    }

    const int heads = 24, kvh = 2, dim = 256, cells = 4096, width = 2048;
    bool ok = true;
    for (int tokens : {1, 8, 48}) {
        std::mt19937 rng(100 + tokens);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__nv_bfloat16> k(size_t(cells) * kvh * dim), v(k.size());
        for (auto & x : k) x = __float2bfloat16(nd(rng));
        for (auto & x : v) x = __float2bfloat16(nd(rng));
        std::vector<float> q(size_t(tokens) * heads * dim);
        for (auto & x : q) x = 0.25f * nd(rng);
        std::vector<int32_t> pos(size_t(tokens) * width);
        std::vector<uint8_t> val(pos.size());
        std::uniform_int_distribution<int> pp(0, cells - 1), vv(0, 9);
        for (size_t i = 0; i < pos.size(); ++i) { pos[i] = pp(rng); val[i] = vv(rng) != 0; }

        __nv_bfloat16 * dk = nullptr, * dv = nullptr, * dk_den = nullptr, * dv_den = nullptr;
        void * dk_q8 = nullptr, * dv_q8 = nullptr, * dv_q4 = nullptr;
        float * dq = nullptr, * dref = nullptr, * dqout = nullptr;
        int32_t * dp = nullptr;
        uint8_t * dval = nullptr;
        cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2);
        cudaMalloc(&dk_den, k.size() * 2); cudaMalloc(&dv_den, v.size() * 2);
        cudaMalloc(&dk_q8, size_t(cells) * kvh * sizeof(tqllm_cuda::Q8KV256));
        cudaMalloc(&dv_q8, size_t(cells) * kvh * sizeof(tqllm_cuda::Q8KV256));
        cudaMalloc(&dv_q4, size_t(cells) * kvh * sizeof(tqllm_cuda::Q4KV256));
        cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dref, q.size() * 4); cudaMalloc(&dqout, q.size() * 4);
        cudaMalloc(&dp, pos.size() * 4); cudaMalloc(&dval, val.size());

        cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);

        // Quantize in two slices + verify optional dense mirror fills dk_den / dv_den cleanly
        const int half = cells / 2;
        tqllm_cuda::qsa_quantize_kv(dk, dv, dk_q8, dv_q8, kvh, dim, half, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, nullptr, nullptr, dk_den, dv_den, cells);
        tqllm_cuda::qsa_quantize_kv(dk + size_t(half) * kvh * dim, dv + size_t(half) * kvh * dim, dk_q8, dv_q8, kvh, dim, cells - half, half,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, nullptr, nullptr, dk_den, dv_den, cells);
        tqllm_cuda::qsa_quantize_kv(dk, dv, dk_q8, dv_q4, kvh, dim, cells, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);

        std::vector<__nv_bfloat16> hdk(k.size());
        cudaMemcpy(hdk.data(), dk_den, k.size() * 2, cudaMemcpyDeviceToHost);
        const bool mirror_eq = std::memcmp(hdk.data(), k.data(), k.size() * 2) == 0;

        tqllm_cuda::QsaDeviceSelection sel{dp, dval, width};
        tqllm_cuda::qsa_attention_selected_fmt(dq, dk, dv, sel, nullptr, nullptr, dref, tokens, cells - tokens,
                                               heads, kvh, dim, tqllm_cuda::QsaKvKind::Bf16, tqllm_cuda::QsaKvKind::Bf16, nullptr);
        std::vector<float> href(q.size()), hq8(q.size()), hq84(q.size());
        cudaMemcpy(href.data(), dref, q.size() * 4, cudaMemcpyDeviceToHost);

        f8->attend_selected({dk_q8, dv_q8, dq, dqout, dp, dval, width, tokens, cells - tokens, heads, kvh, dim, nullptr, nullptr, nullptr});
        cudaMemcpy(hq8.data(), dqout, q.size() * 4, cudaMemcpyDeviceToHost);

        f84->attend_selected({dk_q8, dv_q4, dq, dqout, dp, dval, width, tokens, cells - tokens, heads, kvh, dim, nullptr, nullptr, nullptr});
        cudaMemcpy(hq84.data(), dqout, q.size() * 4, cudaMemcpyDeviceToHost);

        const double c8 = cosine_sim(href, hq8), c84 = cosine_sim(href, hq84);
        ok = ok && mirror_eq && c8 > 0.9995 && c84 > 0.992;
        std::printf("tokens %d: qsa-q8 cos=%.6f, qsa-q8q4 cos=%.6f, mirror=%s\n",
                    tokens, c8, c84, mirror_eq ? "ok" : "MISMATCH");

        if (tokens >= 32) {
            const bool d0 = tqllm_cuda::qsa_attention_dense_tc_fmt(dq, dk, dv, dref, tokens, cells - tokens, heads, kvh, dim,
                                                                   tqllm_cuda::QsaKvKind::Bf16, tqllm_cuda::QsaKvKind::Bf16, nullptr);
            const bool d1 = tqllm_cuda::qsa_attention_dense_tc_fmt(dq, dk_q8, dv_q4, dqout, tokens, cells - tokens, heads, kvh, dim,
                                                                   tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
            cudaMemcpy(href.data(), dref, q.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hq84.data(), dqout, q.size() * 4, cudaMemcpyDeviceToHost);
            const double cd = cosine_sim(href, hq84);
            ok = ok && d0 && d1 && cd > 0.992;
            std::printf("dense tc tokens %d: qsa-q8q4 cos=%.6f\n", tokens, cd);
        }

        cudaFree(dk); cudaFree(dv); cudaFree(dk_den); cudaFree(dv_den);
        cudaFree(dk_q8); cudaFree(dv_q8); cudaFree(dv_q4);
        cudaFree(dq); cudaFree(dref); cudaFree(dqout); cudaFree(dp); cudaFree(dval);
    }

    std::printf("qsa_quant: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
