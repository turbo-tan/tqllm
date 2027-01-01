// QSA quantized KV formats (qsa-q8 and qsa-q8q4): quantization and selected-position attention against BF16 at both
// G=12 (HG=4) and G=8 (HG=8) Flash-Next shapes, including alone-vs-8 bitwise parity, tree-draft masks, two-user
// independence, dense prefill path, kv_format registry, and optional QSA_BENCH=1 + QSA_BENCH_BLOCKS=<blocks_131k.bin>.
#include "formats/kv/kv_qsa.cuh"
#include "formats/kv/kv_format.hpp"
#include "formats/kv/kv_records.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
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

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float mx = 0.f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

static size_t count_diff_bits(const std::vector<float> & a, const std::vector<float> & b) {
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        diff += (ua != ub);
    }
    return diff;
}

__global__ void fill_q8_bench_k(tqllm_cuda::Q8KV256 * dst, int64_t total_hr, uint32_t seed) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_hr) return;
    uint32_t x = seed ^ uint32_t(idx * 747796405u + 2891336453u);
    auto next = [&]() { x = x * 1664525u + 1013904223u; return x; };
    for (int b = 0; b < 8; ++b) dst[idx].d[b] = __float2half(0.003f + 0.0005f * float(next() & 7u));
    for (int d = 0; d < 256; ++d) dst[idx].q[d] = int8_t(int(next() % 201u) - 100);
}

__global__ void fill_q4_bench_k(tqllm_cuda::Q4KV256 * dst, int64_t total_hr, uint32_t seed) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_hr) return;
    uint32_t x = seed ^ uint32_t(idx * 277803737u + 1442695041u);
    auto next = [&]() { x = x * 1664525u + 1013904223u; return x; };
    for (int b = 0; b < 8; ++b) dst[idx].d[b] = __float2half(0.04f + 0.008f * float(next() & 7u));
    for (int i = 0; i < 128; ++i) dst[idx].q[i] = uint8_t(next() & 0xffu);
}

__global__ void fill_q_bench_k(float * dst, int64_t n, uint32_t seed) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = seed ^ uint32_t(i * 2246822519u + 3266489917u);
    x ^= x >> 13; x *= 1274126177u; x ^= x >> 16;
    dst[i] = (float(int(x & 0xFFFFu) - 32768) / 32768.f) * 0.5f;
}

static bool test_g8_shapes(const tqllm::KvFormat * f8, const tqllm::KvFormat * f84) {
    const int heads = 16, kvh = 2, dim = 256, cells = 4096, width = 2051;
    bool ok = true;
    for (int tokens : {1, 8, 48}) {
        std::mt19937 rng(200 + tokens);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__nv_bfloat16> k(size_t(cells) * kvh * dim), v(k.size());
        for (auto & x : k) x = __float2bfloat16(nd(rng));
        for (auto & x : v) x = __float2bfloat16(nd(rng));
        std::vector<float> q(size_t(tokens) * heads * dim);
        for (auto & x : q) x = 0.25f * nd(rng);
        std::vector<int32_t> pos(size_t(tokens) * width);
        std::vector<uint8_t> val(pos.size());
        std::uniform_int_distribution<int> vv(0, 9);
        std::vector<int32_t> pool(cells);
        for (int c = 0; c < cells; ++c) pool[c] = c;
        for (int t = 0; t < tokens; ++t) {
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int r = 0; r < width; ++r) {
                pos[size_t(t) * width + r] = pool[r];
                val[size_t(t) * width + r] = vv(rng) != 0;
            }
        }

        __nv_bfloat16 * dk = nullptr, * dv = nullptr;
        void * dk_q8 = nullptr, * dv_q8 = nullptr, * dv_q4 = nullptr;
        float * dq = nullptr, * dref = nullptr, * dper = nullptr, * dqout = nullptr, * d1 = nullptr;
        int32_t * dp = nullptr;
        uint8_t * dval = nullptr;
        cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2);
        cudaMalloc(&dk_q8, size_t(cells) * kvh * sizeof(tqllm_cuda::Q8KV256));
        cudaMalloc(&dv_q8, size_t(cells) * kvh * sizeof(tqllm_cuda::Q8KV256));
        cudaMalloc(&dv_q4, size_t(cells) * kvh * sizeof(tqllm_cuda::Q4KV256));
        cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dref, q.size() * 4);
        cudaMalloc(&dper, q.size() * 4); cudaMalloc(&dqout, q.size() * 4);
        cudaMalloc(&d1, size_t(heads) * dim * 4);
        cudaMalloc(&dp, pos.size() * 4); cudaMalloc(&dval, val.size());
        cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);

        tqllm_cuda::qsa_quantize_kv(dk, dv, dk_q8, dv_q8, kvh, dim, cells, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, nullptr);
        tqllm_cuda::qsa_quantize_kv(dk, dv, dk_q8, dv_q4, kvh, dim, cells, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
        const int first = cells - tokens;
        tqllm_cuda::QsaDeviceSelection sel{dp, dval, width};
        tqllm_cuda::qsa_attention_selected_fmt(dq, dk, dv, sel, nullptr, nullptr, dref, tokens, first,
                                               heads, kvh, dim, tqllm_cuda::QsaKvKind::Bf16, tqllm_cuda::QsaKvKind::Bf16, nullptr);
        std::vector<float> href(q.size()), hgrp(q.size()), hper(q.size()), h1(size_t(heads) * dim), hs(size_t(heads) * dim);
        cudaMemcpy(href.data(), dref, q.size() * 4, cudaMemcpyDeviceToHost);

        auto check_fmt = [&](const char * tag, const tqllm::KvFormat * fmt, void * vk, double min_bf16_cos) {
            tqllm_cuda::qsa_set_split_grouped(true);
            fmt->attend_selected({dk_q8, vk, dq, dqout, dp, dval, width, tokens, first, heads, kvh, dim, nullptr, nullptr, nullptr});
            cudaMemcpy(hgrp.data(), dqout, q.size() * 4, cudaMemcpyDeviceToHost);
            const double c_bf16 = cosine_sim(href, hgrp);
            bool local_ok = c_bf16 > min_bf16_cos;
            if (tokens < 32) {
                tqllm_cuda::qsa_set_split_grouped(false);
                fmt->attend_selected({dk_q8, vk, dq, dper, dp, dval, width, tokens, first, heads, kvh, dim, nullptr, nullptr, nullptr});
                tqllm_cuda::qsa_set_split_grouped(true);
                cudaMemcpy(hper.data(), dper, q.size() * 4, cudaMemcpyDeviceToHost);
                const double c_per = cosine_sim(hper, hgrp);
                const float md = max_abs_diff(hper, hgrp);
                size_t diff_bits = 0;
                if (tokens == 8) {
                    for (int t = 0; t < tokens; ++t) {
                        fmt->attend_selected({dk_q8, vk, dq + size_t(t) * heads * dim, d1,
                                              dp + size_t(t) * width, dval + size_t(t) * width,
                                              width, 1, first + t, heads, kvh, dim, nullptr, nullptr, nullptr});
                        cudaMemcpy(h1.data(), d1, h1.size() * 4, cudaMemcpyDeviceToHost);
                        std::memcpy(hs.data(), hgrp.data() + size_t(t) * heads * dim, hs.size() * 4);
                        diff_bits += count_diff_bits(h1, hs);
                    }
                }
                local_ok = local_ok && c_per > 0.99999 && md < 2e-3f && diff_bits == 0;
                std::printf("G=8 tokens %d %s: bf16_cos=%.6f per_cos=%.7f max_diff=%.2e alone_diff=%zu\n",
                            tokens, tag, c_bf16, c_per, md, diff_bits);
            } else {
                std::printf("G=8 tokens %d %s: bf16_cos=%.6f\n", tokens, tag, c_bf16);
            }
            return local_ok;
        };
        ok = check_fmt("qsa-q8", f8, dv_q8, 0.9995) && ok;
        ok = check_fmt("qsa-q8q4", f84, dv_q4, 0.992) && ok;

        cudaFree(dk); cudaFree(dv); cudaFree(dk_q8); cudaFree(dv_q8); cudaFree(dv_q4);
        cudaFree(dq); cudaFree(dref); cudaFree(dper); cudaFree(dqout); cudaFree(d1); cudaFree(dp); cudaFree(dval);
    }

    // Tree-draft case (tokens=8, non-block-aligned ancestor cells, valid=0 gaps, >= first+t, -1)
    {
        const int tokens = 8, first = cells - 16;
        std::mt19937 rng(4242);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__nv_bfloat16> k(size_t(cells) * kvh * dim), v(k.size());
        for (auto & x : k) x = __float2bfloat16(nd(rng));
        for (auto & x : v) x = __float2bfloat16(nd(rng));
        std::vector<float> q(size_t(tokens) * heads * dim);
        for (auto & x : q) x = 0.25f * nd(rng);
        std::vector<int32_t> pos(size_t(tokens) * width, -1);
        std::vector<uint8_t> val(pos.size(), 0);
        for (int t = 0; t < tokens; ++t) {
            std::unordered_set<int> seen;
            for (int r = 0; r < 1900; ++r) {
                const int b = (r < 400) ? (r * 2 + 1) : (r * 2 + t);
                const int p = (b * 4 + (r & 3)) % (first - 8);
                if (seen.insert(p).second) { pos[size_t(t) * width + r] = p; val[size_t(t) * width + r] = (r % 11 != 0); }
            }
            for (int a = 0; a < 12; ++a) {
                const int p = (a == 9) ? (first + t + 1) : (a == 10 ? -1 : first + (a % std::max(1, t + 1)));
                pos[size_t(t) * width + 1900 + a] = p;
                val[size_t(t) * width + 1900 + a] = (a % 3 != 1);
            }
        }
        __nv_bfloat16 * dk = nullptr, * dv = nullptr;
        void * dk_q8 = nullptr, * dv_q4 = nullptr;
        float * dq = nullptr, * dper = nullptr, * dgrp = nullptr, * d1 = nullptr;
        int32_t * dp = nullptr; uint8_t * dval = nullptr;
        cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2);
        cudaMalloc(&dk_q8, size_t(cells) * kvh * sizeof(tqllm_cuda::Q8KV256));
        cudaMalloc(&dv_q4, size_t(cells) * kvh * sizeof(tqllm_cuda::Q4KV256));
        cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dper, q.size() * 4); cudaMalloc(&dgrp, q.size() * 4); cudaMalloc(&d1, size_t(heads) * dim * 4);
        cudaMalloc(&dp, pos.size() * 4); cudaMalloc(&dval, val.size());
        cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);
        tqllm_cuda::qsa_quantize_kv(dk, dv, dk_q8, dv_q4, kvh, dim, cells, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
        tqllm_cuda::qsa_set_split_grouped(true);
        f84->attend_selected({dk_q8, dv_q4, dq, dgrp, dp, dval, width, tokens, first, heads, kvh, dim, nullptr, nullptr, nullptr});
        tqllm_cuda::qsa_set_split_grouped(false);
        f84->attend_selected({dk_q8, dv_q4, dq, dper, dp, dval, width, tokens, first, heads, kvh, dim, nullptr, nullptr, nullptr});
        tqllm_cuda::qsa_set_split_grouped(true);
        std::vector<float> hgrp(q.size()), hper(q.size()), h1(size_t(heads) * dim), hs(size_t(heads) * dim);
        cudaMemcpy(hgrp.data(), dgrp, q.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hper.data(), dper, q.size() * 4, cudaMemcpyDeviceToHost);
        size_t diff_bits = 0;
        for (int t = 0; t < tokens; ++t) {
            f84->attend_selected({dk_q8, dv_q4, dq + size_t(t) * heads * dim, d1,
                                  dp + size_t(t) * width, dval + size_t(t) * width,
                                  width, 1, first + t, heads, kvh, dim, nullptr, nullptr, nullptr});
            cudaMemcpy(h1.data(), d1, h1.size() * 4, cudaMemcpyDeviceToHost);
            std::memcpy(hs.data(), hgrp.data() + size_t(t) * heads * dim, hs.size() * 4);
            diff_bits += count_diff_bits(h1, hs);
        }
        const double cp = cosine_sim(hper, hgrp);
        const float md = max_abs_diff(hper, hgrp);
        const bool tok_ok = cp > 0.99999 && md < 2e-3f && diff_bits == 0;
        std::printf("G=8 tree-draft qsa-q8q4: per_cos=%.7f max_diff=%.2e alone_diff=%zu\n", cp, md, diff_bits);
        ok = ok && tok_ok;
        cudaFree(dk); cudaFree(dv); cudaFree(dk_q8); cudaFree(dv_q4);
        cudaFree(dq); cudaFree(dper); cudaFree(dgrp); cudaFree(d1); cudaFree(dp); cudaFree(dval);
    }

    // Two-user independence case (two distinct KV pools, widths, first_cells, tokens=8 and tokens=4)
    {
        struct User { int tokens, cells, width, first; uint32_t seed; };
        const User users[2] = {{8, 3072, 2051, 3000, 701}, {4, 2560, 1337, 2500, 907}};
        for (int u = 0; u < 2; ++u) {
            const auto & U = users[u];
            std::mt19937 rng(U.seed);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<__nv_bfloat16> k(size_t(U.cells) * kvh * dim), v(k.size());
            for (auto & x : k) x = __float2bfloat16(nd(rng));
            for (auto & x : v) x = __float2bfloat16(nd(rng));
            std::vector<float> q(size_t(U.tokens) * heads * dim);
            for (auto & x : q) x = 0.25f * nd(rng);
            std::vector<int32_t> pos(size_t(U.tokens) * U.width);
            std::vector<uint8_t> val(pos.size());
            std::uniform_int_distribution<int> pp(0, U.cells - 1), vv(0, 9);
            for (size_t i = 0; i < pos.size(); ++i) { pos[i] = pp(rng); val[i] = vv(rng) != 0; }
            __nv_bfloat16 * dk = nullptr, * dv = nullptr; void * dk_q8 = nullptr, * dv_q4 = nullptr;
            float * dq = nullptr, * dper = nullptr, * dgrp = nullptr, * d1 = nullptr;
            int32_t * dp = nullptr; uint8_t * dval = nullptr;
            cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2);
            cudaMalloc(&dk_q8, size_t(U.cells) * kvh * sizeof(tqllm_cuda::Q8KV256));
            cudaMalloc(&dv_q4, size_t(U.cells) * kvh * sizeof(tqllm_cuda::Q4KV256));
            cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dper, q.size() * 4); cudaMalloc(&dgrp, q.size() * 4); cudaMalloc(&d1, size_t(heads) * dim * 4);
            cudaMalloc(&dp, pos.size() * 4); cudaMalloc(&dval, val.size());
            cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);
            tqllm_cuda::qsa_quantize_kv(dk, dv, dk_q8, dv_q4, kvh, dim, U.cells, 0,
                                        tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
            tqllm_cuda::qsa_set_split_grouped(true);
            f84->attend_selected({dk_q8, dv_q4, dq, dgrp, dp, dval, U.width, U.tokens, U.first, heads, kvh, dim, nullptr, nullptr, nullptr});
            tqllm_cuda::qsa_set_split_grouped(false);
            f84->attend_selected({dk_q8, dv_q4, dq, dper, dp, dval, U.width, U.tokens, U.first, heads, kvh, dim, nullptr, nullptr, nullptr});
            tqllm_cuda::qsa_set_split_grouped(true);
            std::vector<float> hgrp(q.size()), hper(q.size()), h1(size_t(heads) * dim), hs(size_t(heads) * dim);
            cudaMemcpy(hgrp.data(), dgrp, q.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hper.data(), dper, q.size() * 4, cudaMemcpyDeviceToHost);
            size_t diff_bits = 0;
            for (int t = 0; t < U.tokens; ++t) {
                f84->attend_selected({dk_q8, dv_q4, dq + size_t(t) * heads * dim, d1,
                                      dp + size_t(t) * U.width, dval + size_t(t) * U.width,
                                      U.width, 1, U.first + t, heads, kvh, dim, nullptr, nullptr, nullptr});
                cudaMemcpy(h1.data(), d1, h1.size() * 4, cudaMemcpyDeviceToHost);
                std::memcpy(hs.data(), hgrp.data() + size_t(t) * heads * dim, hs.size() * 4);
                diff_bits += count_diff_bits(h1, hs);
            }
            const double cp = cosine_sim(hper, hgrp);
            const float md = max_abs_diff(hper, hgrp);
            const bool u_ok = cp > 0.99999 && md < 2e-3f && diff_bits == 0;
            std::printf("G=8 two-user[%d] tok=%d w=%d qsa-q8q4: per_cos=%.7f max_diff=%.2e alone_diff=%zu\n",
                        u, U.tokens, U.width, cp, md, diff_bits);
            ok = ok && u_ok;
            cudaFree(dk); cudaFree(dv); cudaFree(dk_q8); cudaFree(dv_q4);
            cudaFree(dq); cudaFree(dper); cudaFree(dgrp); cudaFree(d1); cudaFree(dp); cudaFree(dval);
        }
    }
    return ok;
}

static bool bench_real_blocks(const char * path, const tqllm::KvFormat * f8, const tqllm::KvFormat * f84) {
    FILE * fp = std::fopen(path, "rb");
    if (!fp) { std::printf("FAIL: cannot open QSA_BENCH_BLOCKS=%s\n", path); return false; }
    struct L { int tokens, width, first; std::vector<int32_t> p; std::vector<uint8_t> v; int32_t * dp; uint8_t * dv; tqllm_cuda::Q8KV256 * dk; tqllm_cuda::Q4KV256 * dv4; float * dq; };
    std::vector<L> layers;
    int max_pos = 0;
    while (true) {
        int32_t hdr[4];
        if (std::fread(hdr, 4, 4, fp) != 4) break;
        L l{}; l.tokens = hdr[1]; l.width = hdr[2]; l.first = hdr[3];
        l.p.resize(size_t(l.tokens) * l.width); l.v.resize(l.p.size());
        if (std::fread(l.p.data(), 4, l.p.size(), fp) != l.p.size() ||
            std::fread(l.v.data(), 1, l.v.size(), fp) != l.v.size()) { std::fclose(fp); return false; }
        for (size_t i = 0; i < l.p.size(); ++i) if (l.v[i] && l.p[i] >= 0 && l.p[i] < l.first + int(i / l.width)) max_pos = std::max(max_pos, l.p[i]);
        layers.push_back(std::move(l));
    }
    std::fclose(fp);
    if (layers.size() != 10) { std::printf("FAIL: expected 10 layers in %s, got %zu\n", path, layers.size()); return false; }
    const int heads = 16, kvh = 2, dim = 256, pool_rows = max_pos + 64;
    const int64_t total_hr = int64_t(pool_rows) * kvh;
    float * dout = nullptr;
    cudaMalloc(&dout, size_t(8) * heads * dim * 4);
    for (size_t i = 0; i < layers.size(); ++i) {
        auto & l = layers[i];
        cudaMalloc(&l.dp, l.p.size() * 4); cudaMalloc(&l.dv, l.v.size());
        cudaMemcpy(l.dp, l.p.data(), l.p.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(l.dv, l.v.data(), l.v.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&l.dk, size_t(total_hr) * sizeof(tqllm_cuda::Q8KV256));
        cudaMalloc(&l.dv4, size_t(total_hr) * sizeof(tqllm_cuda::Q4KV256));
        cudaMalloc(&l.dq, size_t(l.tokens) * heads * dim * 4);
        const int gb = int((total_hr + 255) / 256);
        fill_q8_bench_k<<<gb, 256>>>(l.dk, total_hr, 1000u + uint32_t(i) * 97u);
        fill_q4_bench_k<<<gb, 256>>>(l.dv4, total_hr, 5000u + uint32_t(i) * 131u);
        const int64_t qn = int64_t(l.tokens) * heads * dim;
        fill_q_bench_k<<<int((qn + 255) / 256), 256>>>(l.dq, qn, 9000u + uint32_t(i) * 211u);
    }
    cudaDeviceSynchronize();
    tqllm_cuda::qsa_set_split_grouped(true);
    auto bench_one = [&](const char * label, const tqllm::KvFormat * fmt, bool is_q8_both) {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int s = 0; s < 5; ++s)
            for (const auto & l : layers)
                fmt->attend_selected({l.dk, is_q8_both ? static_cast<const void *>(l.dk) : static_cast<const void *>(l.dv4),
                                      l.dq, dout, l.dp, l.dv, l.width, l.tokens, l.first, heads, kvh, dim, nullptr, nullptr, nullptr});
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int s = 0; s < 100; ++s)
            for (const auto & l : layers)
                fmt->attend_selected({l.dk, is_q8_both ? static_cast<const void *>(l.dk) : static_cast<const void *>(l.dv4),
                                      l.dq, dout, l.dp, l.dv, l.width, l.tokens, l.first, heads, kvh, dim, nullptr, nullptr, nullptr});
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
        std::printf("BENCH %s (heads=16 kvh=2 tokens=8 width=2051): %.2f us/layer\n", label, ms * 1000.0 / (100.0 * layers.size()));
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    };
    bench_one("qsa-q8q4", f84, false);
    bench_one("qsa-q8", f8, true);
    for (auto & l : layers) { cudaFree(l.dp); cudaFree(l.dv); cudaFree(l.dk); cudaFree(l.dv4); cudaFree(l.dq); }
    cudaFree(dout);
    return cudaDeviceSynchronize() == cudaSuccess;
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
        std::uniform_int_distribution<int> vv(0, 9);
        std::vector<int32_t> pool(cells);
        for (int c = 0; c < cells; ++c) pool[c] = c;
        for (int t = 0; t < tokens; ++t) {
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int r = 0; r < width; ++r) {
                pos[size_t(t) * width + r] = pool[r];
                val[size_t(t) * width + r] = vv(rng) != 0;
            }
        }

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

    ok = test_g8_shapes(f8, f84) && ok;
    if (std::getenv("QSA_BENCH")) {
        const char * bp = std::getenv("QSA_BENCH_BLOCKS");
        ok = bp && bench_real_blocks(bp, f8, f84) && ok;
    }

    std::printf("qsa_quant: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
