// QSA prefill attention on the tensor cores against the grouped kernels at the Flash-Next verify shape
// (3 rows, 24 heads, 2 kv heads, dim 256, 2048+ selected positions, some invalid / out of range). Outputs must be
// at the Flash-Next prefill shape; max relative error <= 2e-2 (bf16 Q and P). Prints the time per call of both.
#include "qwen4exp_kernels.cuh"
#include "device_caps.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
int main(int argc, char ** argv) {
    const bool only_128k = argc > 1 && std::strcmp(argv[1], "--128k") == 0;
    int dev = 0, major = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 7) { std::printf("qsa_tc: skipped (sm < 70)\n"); return 77; }
    const int heads = 24, kvh = 2, dim = 256, cells = 32768;  // 12 query heads per kv head
    bool ok = true;
    if (!only_128k) for (int width : {2048, 2560}) for (int tokens : {64, 256}) {
        std::mt19937 rng(width + tokens);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__nv_bfloat16> k(size_t(cells) * kvh * dim), v(k.size());
        for (auto & x : k) x = __float2bfloat16(nd(rng)); for (auto & x : v) x = __float2bfloat16(nd(rng));
        std::vector<float> q(size_t(tokens) * heads * dim); for (auto & x : q) x = 0.2f * nd(rng);
        std::vector<int32_t> pos(size_t(tokens) * width); std::vector<uint8_t> val(pos.size());
        std::uniform_int_distribution<int> pp(-4, cells + 4), vv(0, 9);
        for (size_t i = 0; i < pos.size(); ++i) { pos[i] = pp(rng); val[i] = vv(rng) != 0; }
        __nv_bfloat16 * dk, * dv; float * dq, * dout; int32_t * dp; uint8_t * dval;
        cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2); cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dout, q.size() * 4);
        cudaMalloc(&dp, pos.size() * 4); cudaMalloc(&dval, val.size());
        cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);
        tqllm_cuda::QsaDeviceSelection sel; sel.positions = dp; sel.valid = dval; sel.width = width;
        std::vector<float> out[5]; float us[5]; float * dsc, * dinv; cudaMalloc(&dsc, size_t(tokens) * heads * width * 4); cudaMalloc(&dinv, size_t(tokens) * heads * 4);
        for (int mode = 0; mode < 5; ++mode) {
            tqllm_cuda::qsa_set_tc(mode);  // 0 grouped, 1 tensor cores 4 warps, 2 tensor cores 8 warps
            tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, tokens, cells - tokens, heads, kvh, dim, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error\n"); return 1; }
            out[mode].resize(q.size()); cudaMemcpy(out[mode].data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
            for (int r = 0; r < 50; ++r) tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, tokens, cells - tokens, heads, kvh, dim, nullptr);
            cudaEventRecord(e1); cudaEventSynchronize(e1); float ms = 0; cudaEventElapsedTime(&ms, e0, e1); us[mode] = 1000.f * ms / 50;
        }
        double num = 0, den = 0;
        for (size_t i = 0; i < q.size(); ++i) { num = std::max(num, double(std::fabs(out[1][i] - out[0][i]))); den = std::max(den, double(std::fabs(out[0][i]))); }
        const double rel = num / std::max(den, 1e-30);
        ok = ok && rel < 2e-2;
        const bool same = std::memcmp(out[1].data(), out[2].data(), q.size() * 4) == 0;  // 8 warps: the same values as 4
        const bool pipe = std::memcmp(out[2].data(), out[3].data(), q.size() * 4) == 0;  // overlapped gathers: the same values
        double rel4 = 0;
        for (size_t i = 0; i < q.size(); ++i) rel4 = std::max(rel4, double(std::fabs(out[4][i] - out[0][i])));
        rel4 /= std::max(den, 1e-30);
        ok = ok && same && pipe && rel4 < 2e-2;
        std::printf("QSA prefill width %d tokens %d: fast TK64 %.1f us vs 8w %.1f us (%.2fx), max rel err %.2e\n", width, tokens, us[4], us[2], us[2] / us[4], rel4);
        std::printf("QSA prefill width %d tokens %d: overlapped gathers %.1f us vs %.1f us (%.2fx), %s\n", width, tokens, us[3], us[2], us[2] / us[3], pipe ? "bit-identical" : "DIFFERENT");
        std::printf("QSA prefill width %d tokens %d: tensor-core 4 warps %.1f us, 8 warps %.1f us (%.2fx), %s\n", width, tokens, us[1], us[2], us[1] / us[2], same ? "bit-identical" : "DIFFERENT");
        std::printf("QSA prefill width %d tokens %d: grouped %.1f us, tensor-core %.1f us (%.2fx), max rel err %.2e\n",
                    width, tokens, us[0], us[1], us[0] / us[1], rel);
        cudaFree(dsc); cudaFree(dinv);
        cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dout); cudaFree(dp); cudaFree(dval);
    }
    // dense mode (no selection lists): bit-identical to the same kernel on an explicit identity selection with the causal
    // cut as invalid rows, and within bf16 error of the split-K dense kernel it replaces in prefill
    if (!only_128k) for (int pos : {0, 1000}) for (int tokens : {64, 1048}) {
        const int width = pos + tokens, kcells = width;
        std::mt19937 rng(pos + tokens + 7);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__nv_bfloat16> k(size_t(kcells) * kvh * dim), v(k.size());
        for (auto & x : k) x = __float2bfloat16(nd(rng)); for (auto & x : v) x = __float2bfloat16(nd(rng));
        std::vector<float> q(size_t(tokens) * heads * dim); for (auto & x : q) x = 0.2f * nd(rng);
        std::vector<int32_t> ip(size_t(tokens) * width); std::vector<uint8_t> iv(ip.size());
        for (int t = 0; t < tokens; ++t) for (int i = 0; i < width; ++i) { ip[size_t(t) * width + i] = i; iv[size_t(t) * width + i] = i <= pos + t; }
        __nv_bfloat16 * dk, * dv; float * dq, * dout; int32_t * dp; uint8_t * dval; float * dsc, * dinv;
        cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2); cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dout, q.size() * 4);
        cudaMalloc(&dp, ip.size() * 4); cudaMalloc(&dval, iv.size());
        cudaMalloc(&dsc, size_t(tokens) * heads * width * 4); cudaMalloc(&dinv, size_t(tokens) * heads * 4);
        cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, ip.data(), ip.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dval, iv.data(), iv.size(), cudaMemcpyHostToDevice);
        tqllm_cuda::qsa_set_tc(3);
        std::vector<float> dense3(q.size());
        tqllm_cuda::qsa_attention_dense_tc(dq, dk, dv, dout, tokens, pos + 1, heads, kvh, dim, nullptr);
        cudaDeviceSynchronize(); cudaMemcpy(dense3.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        tqllm_cuda::qsa_set_tc(2);
        std::vector<float> dense(q.size()), ident(q.size()), split(q.size());
        float us_dense = 0, us_split = 0;
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        const bool took = tqllm_cuda::qsa_attention_dense_tc(dq, dk, dv, dout, tokens, pos + 1, heads, kvh, dim, nullptr);
        cudaDeviceSynchronize(); cudaMemcpy(dense.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        cudaEventRecord(e0); for (int r = 0; r < 20; ++r) tqllm_cuda::qsa_attention_dense_tc(dq, dk, dv, dout, tokens, pos + 1, heads, kvh, dim, nullptr);
        cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&us_dense, e0, e1); us_dense *= 1000.f / 20;
        tqllm_cuda::QsaDeviceSelection sel; sel.positions = dp; sel.valid = dval; sel.width = width;
        tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, tokens, pos + 1, heads, kvh, dim, nullptr);
        cudaDeviceSynchronize(); cudaMemcpy(ident.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<float> ws(tqllm_cuda::fn_dense_attention_workspace(heads, dim, tokens, pos)); float * dws; cudaMalloc(&dws, ws.size() * 4);
        tqllm_cuda::fn_dense_attention(dq, dk, dv, dout, heads, kvh, dim, tokens, pos, nullptr, dws);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error\n"); return 1; }
        cudaMemcpy(split.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        cudaEventRecord(e0); for (int r = 0; r < 20; ++r) tqllm_cuda::fn_dense_attention(dq, dk, dv, dout, heads, kvh, dim, tokens, pos, nullptr, dws);
        cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&us_split, e0, e1); us_split *= 1000.f / 20;
        double num = 0, den = 0;
        for (size_t i = 0; i < q.size(); ++i) { num = std::max(num, double(std::fabs(dense[i] - split[i]))); den = std::max(den, double(std::fabs(split[i]))); }
        const double rel = num / std::max(den, 1e-30);
        const bool same = took && std::memcmp(dense.data(), ident.data(), q.size() * 4) == 0 && std::memcmp(dense.data(), dense3.data(), q.size() * 4) == 0;
        ok = ok && same && rel < 2e-2;
        std::printf("QSA dense pos %d tokens %d: tensor-core %.1f us, split-K %.1f us (%.2fx), max rel err %.2e, identity selection %s\n",
                    pos, tokens, us_dense, us_split, us_split / us_dense, rel, same ? "bit-identical" : "DIFFERENT");
        cudaFree(dws); cudaFree(dsc); cudaFree(dinv); cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dout); cudaFree(dp); cudaFree(dval);
    }
    // G=8, width=2051 (Flash-Next Qwen4-35B-A3B shape): exercises 4-token grouped union QSA (qsa_prefill_tc_grp4_k<8>)
    if (!only_128k) {
        const int g8_heads = 16, g8_kvh = 2, g8_width = 2051, g8_tokens = 128, g8_cells = 8192;
        std::mt19937 rng(4242);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__nv_bfloat16> k(size_t(g8_cells) * g8_kvh * dim), v(k.size());
        for (auto & x : k) x = __float2bfloat16(nd(rng));
        for (auto & x : v) x = __float2bfloat16(nd(rng));
        std::vector<float> q(size_t(g8_tokens) * g8_heads * dim);
        for (auto & x : q) x = 0.2f * nd(rng);
        std::vector<int32_t> pos(size_t(g8_tokens) * g8_width);
        std::vector<uint8_t> val(pos.size());
        std::uniform_int_distribution<int> pp(0, g8_cells - 1);
        for (int t = 0; t < g8_tokens; ++t) {
            for (int r = 0; r < g8_width; ++r) {
                // mimic mostly shared blocks + unique per token, unique positions per token
                pos[size_t(t) * g8_width + r] = (r < 1900) ? (r * 3) : pp(rng);
                val[size_t(t) * g8_width + r] = (r < 2048) ? 1 : 0;
            }
            // guarantee uniqueness of valid positions per token
            std::vector<char> seen(g8_cells, 0);
            for (int r = 0; r < g8_width; ++r) if (val[size_t(t) * g8_width + r]) {
                int p = pos[size_t(t) * g8_width + r];
                if (p < 0 || p >= g8_cells || seen[p]) val[size_t(t) * g8_width + r] = 0;
                else seen[p] = 1;
            }
        }
        __nv_bfloat16 * dk, * dv; float * dq, * dout, * dsc, * dinv; int32_t * dp; uint8_t * dval;
        cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2); cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dout, q.size() * 4);
        cudaMalloc(&dp, pos.size() * 4); cudaMalloc(&dval, val.size());
        cudaMalloc(&dsc, size_t(g8_tokens) * g8_heads * g8_width * 4); cudaMalloc(&dinv, size_t(g8_tokens) * g8_heads * 4);
        cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);
        tqllm_cuda::QsaDeviceSelection sel{dp, dval, g8_width};
        std::vector<float> ref(q.size()), got(q.size());
        tqllm_cuda::qsa_set_tc(0);
        tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, g8_tokens, g8_cells - g8_tokens, g8_heads, g8_kvh, dim, nullptr);
        cudaDeviceSynchronize(); cudaMemcpy(ref.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        tqllm_cuda::qsa_set_tc(4);
        tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, g8_tokens, g8_cells - g8_tokens, g8_heads, g8_kvh, dim, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("G=8 grp4 CUDA error\n"); return 1; }
        cudaMemcpy(got.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        double num = 0, den = 0;
        for (size_t i = 0; i < q.size(); ++i) { num = std::max(num, double(std::fabs(got[i] - ref[i]))); den = std::max(den, double(std::fabs(ref[i]))); }
        const double rel = num / std::max(den, 1e-30);
        ok = ok && rel < 2e-2;
        auto time_grp = [&](int runs) {
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            for (int i = 0; i < 3; ++i) tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, g8_tokens, g8_cells - g8_tokens, g8_heads, g8_kvh, dim, nullptr);
            cudaEventRecord(a);
            for (int i = 0; i < runs; ++i) tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, g8_tokens, g8_cells - g8_tokens, g8_heads, g8_kvh, dim, nullptr);
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms = 0.f; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b);
            return ms * 1e3 / runs;
        };
        const double us_grp = time_grp(20);
        std::printf("QSA G=8 grp4 width %d tokens %d: max rel err %.2e (%.1f us)\n", g8_width, g8_tokens, rel, us_grp);
        tqllm_cuda::qsa_set_tc(8);
        tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, g8_tokens, g8_cells - g8_tokens, g8_heads, g8_kvh, dim, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("G=8 grp8 CUDA error\n"); return 1; }
        cudaMemcpy(got.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        double num8 = 0;
        for (size_t i = 0; i < q.size(); ++i) num8 = std::max(num8, double(std::fabs(got[i] - ref[i])));
        const double rel8 = num8 / std::max(den, 1e-30);
        ok = ok && rel8 < 2e-2;
        const double us_grp8 = time_grp(20);
        std::printf("QSA G=8 grp8 width %d tokens %d: max rel err %.2e (%.1f us)\n", g8_width, g8_tokens, rel8, us_grp8);
        cudaFree(dsc); cudaFree(dinv); cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dout); cudaFree(dp); cudaFree(dval);
    }
    {
        // Regression test: >= 32K cells cause qsa_group_union_k hash collisions mod H_SZ=8192;
        // repeated calls must produce bit-identical outputs across blk collisions.
        const int long_cells = 131072, long_tokens = 32, long_width = 2051;
        const int g8_heads = 16, g8_kvh = 2;
        std::mt19937 rng(long_cells);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__nv_bfloat16> lk(size_t(long_cells) * g8_kvh * dim), lv(lk.size());
        std::vector<float> lq(size_t(long_tokens) * g8_heads * dim);
        for (size_t i = 0; i < lk.size(); ++i) {
            const uint32_t hk = uint32_t((i ^ (i >> 8) ^ (i >> 16)) * 1315423911u);
            const uint32_t hv = uint32_t(((i + 7) ^ (i >> 9) ^ (i >> 17)) * 2654435761u);
            lk[i] = __float2bfloat16(float(int(hk & 255u) - 128) / 128.0f);
            lv[i] = __float2bfloat16(float(int(hv & 255u) - 128) / 128.0f);
        }
        for (size_t i = 0; i < lq.size(); ++i) lq[i] = 0.2f * nd(rng);
        std::vector<int32_t> lpos(size_t(long_tokens) * long_width);
        std::vector<uint8_t> lval(lpos.size(), 0);
        for (int t = 0; t < long_tokens; ++t) {
            for (int r = 0; r < long_width; ++r) {
                // Stride across 0..first_cells-1 so blk = pos >> 2 collides mod 8192 in qsa_group_union_k.
                const int p = ((r * 61 + t * 5) % (long_cells - long_tokens));
                lpos[size_t(t) * long_width + r] = p;
                lval[size_t(t) * long_width + r] = (r < 2048) ? 1 : 0;
            }
        }
        __nv_bfloat16 * dk, * dv; float * dq, * dout, * dsc, * dinv; int32_t * dp; uint8_t * dval;
        cudaMalloc(&dk, lk.size() * 2); cudaMalloc(&dv, lv.size() * 2);
        cudaMalloc(&dq, lq.size() * 4); cudaMalloc(&dout, lq.size() * 4);
        cudaMalloc(&dp, lpos.size() * 4); cudaMalloc(&dval, lval.size());
        cudaMalloc(&dsc, size_t(long_tokens) * g8_heads * long_width * 4);
        cudaMalloc(&dinv, size_t(long_tokens) * g8_heads * 4);
        cudaMemcpy(dk, lk.data(), lk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, lv.data(), lv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, lq.data(), lq.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, lpos.data(), lpos.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dval, lval.data(), lval.size(), cudaMemcpyHostToDevice);
        tqllm_cuda::QsaDeviceSelection sel{dp, dval, long_width};
        std::vector<float> ref(lq.size()), base(lq.size()), got(lq.size());
        tqllm_cuda::qsa_set_tc(0);
        tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, long_tokens, long_cells - long_tokens, g8_heads, g8_kvh, dim, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("G=8 128K ref CUDA error\n"); return 1; }
        cudaMemcpy(ref.data(), dout, lq.size() * 4, cudaMemcpyDeviceToHost);
        double den = 0.0;
        for (float v : ref) den = std::max(den, double(std::fabs(v)));
        if (!(den > 1e-6)) { std::printf("G=8 128K degenerate ref den=%.3e\n", den); return 1; }
        for (int tc_mode : {4, 8}) {
            tqllm_cuda::qsa_set_tc(tc_mode);
            size_t mismatches = 0;
            double max_rel = 0.0;
            for (int r = 0; r < 4; ++r) {
                cudaMemset(dout, 0, lq.size() * 4);
                tqllm_cuda::qsa_attention_grouped(dq, dk, dv, sel, dsc, dinv, dout, long_tokens, long_cells - long_tokens, g8_heads, g8_kvh, dim, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("G=8 128K grp%d CUDA error\n", tc_mode); return 1; }
                cudaMemcpy(got.data(), dout, lq.size() * 4, cudaMemcpyDeviceToHost);
                if (r == 0) {
                    base = got;
                    double num = 0.0;
                    for (size_t i = 0; i < got.size(); ++i) num = std::max(num, double(std::fabs(got[i] - ref[i])));
                    max_rel = num / std::max(den, 1e-30);
                } else if (std::memcmp(got.data(), base.data(), got.size() * sizeof(float)) != 0) {
                    ++mismatches;
                }
            }
            const bool pass = mismatches == 0 && max_rel < 2e-2;
            ok = ok && pass;
            std::printf("QSA G=8 128K grp%d repeatability: mismatches=%zu/3 max_rel=%.2e (den=%.3e)\n", tc_mode, mismatches, max_rel, den);
        }
        cudaFree(dsc); cudaFree(dinv); cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dout); cudaFree(dp); cudaFree(dval);
    }
    tqllm_cuda::qsa_set_tc(4);
    std::printf(ok ? "QSA_TC PASS\n" : "QSA_TC FAIL\n");
    return ok ? 0 : 1;
}
