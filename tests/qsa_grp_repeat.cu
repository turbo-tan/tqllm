// --exact on promises the same text on every run. With a VMM K/V buffer (TQFN_KV_HOST) some of a prompt's picks may sit in
// host memory (free memory decides which pages), and those slices read through QsaGather, which renumbers rows in claim
// order (atomics). Read by the grouped kernel, a row's rounding then followed its slice and the claim order: the same 10K-token
// prompt gave other text per request and per run (3090). A VMM buffer now always reads per query (kv_reads_per_query): the
// gathered result must equal the in-place one bit for bit, on every repeat (Flash-Next Qwen4-35B-A3B shape: 16 heads,
// 2 kv heads, dim 256, 64 queries x 2051 picks over 9K cells).
#include "qwen4exp_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "formats/kv/kv_format.hpp"
#include "formats/kv/kv_qsa.cuh"
#include "models/qwen/qwen4exp/memory_plan.hpp"
// A block read in slices (the gather rows of the whole block do not fit) must give the bits of the whole block in place:
// KvSelected::block picks the kernel, not the slice. Also: the slices of one block share the row cache. Returns failures.
static int slices_match(const char * format, int heads, int kvh, int tokens) {
    constexpr int dim = 256, width = 2051, pos = 9000, step = 16;
    const int cells = pos + tokens;
    const tqllm::KvFormat & f = *tqllm::kv_format(format);
    std::mt19937 rng(20261229); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__nv_bfloat16> k(size_t(cells) * kvh * dim), v(k.size());
    for (auto & x : k) x = __float2bfloat16(nd(rng));
    for (auto & x : v) x = __float2bfloat16(nd(rng));
    std::vector<float> q(size_t(tokens) * heads * dim), ref(q.size()), got(q.size());
    for (auto & x : q) x = 0.2f * nd(rng);
    std::vector<int32_t> picks(size_t(tokens) * width), all(cells); std::vector<uint8_t> val(picks.size(), 1);
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < cells; ++c) all[size_t(c)] = c;
        std::shuffle(all.begin(), all.begin() + pos, rng);
        std::copy_n(all.begin(), width, picks.begin() + size_t(t) * width);
    }
    const size_t kb = f.key_bytes(1, kvh, dim), vb = f.value_bytes(1, kvh, dim);
    __nv_bfloat16 * bk, * bv; float * dq, * dout; int32_t * dp; uint8_t * dval; void * dk, * dv;
    cudaMalloc(&bk, k.size() * 2); cudaMalloc(&bv, v.size() * 2); cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dout, q.size() * 4);
    cudaMalloc(&dp, picks.size() * 4); cudaMalloc(&dval, val.size()); cudaMalloc(&dk, kb * cells); cudaMalloc(&dv, vb * cells);
    cudaMemcpy(bk, k.data(), k.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(bv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, picks.data(), picks.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);
    using Kind = tqllm_cuda::QsaKvKind;
    if (f.compressed()) tqllm_cuda::qsa_quantize_kv(bk, bv, dk, dv, kvh, dim, cells, 0, Kind::Q8, vb == kb ? Kind::Q8 : Kind::Q4, nullptr);
    else { cudaMemcpy(dk, bk, kb * cells, cudaMemcpyDeviceToDevice); cudaMemcpy(dv, bv, vb * cells, cudaMemcpyDeviceToDevice); }
    tqllm::KvSelected a{dk, dv, dq, dout, dp, dval, width, tokens, pos + 1, heads, kvh, dim};
    a.any_host = true;  // a VMM buffer
    f.attend_selected(a);
    bool ok = cudaDeviceSynchronize() == cudaSuccess;
    cudaMemcpy(ref.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost); cudaMemset(dout, 0xff, q.size() * 4);
    uint64_t hits = 0;
    {
        tqllm_cuda::QsaGather gather(cells, kb, vb, 8192, step * width);
        gather.reset_cache(dk, nullptr);  // as attention_core does for a stale stamp
        for (int s0 = 0; s0 < tokens; s0 += step) {
            tqllm::KvSelected b = a;
            b.tokens = std::min(step, tokens - s0); b.block = tokens;
            gather.run(dp + size_t(s0) * width, dval + size_t(s0) * width, b.tokens, width, pos + s0 + 1, dk, dv, nullptr, cells,
                       tqllm::flashnext::qsa_gather_written_from(true, s0 > 0, pos, tokens));
            b.keys = gather.keys(); b.values = gather.values(); b.positions = gather.positions();
            b.valid = dval + size_t(s0) * width; b.first_cells = b.tokens * width + 1;
            b.query = dq + size_t(s0) * heads * dim; b.output = dout + size_t(s0) * heads * dim;
            f.attend_selected(b);
        }
        ok = cudaDeviceSynchronize() == cudaSuccess && ok;
        hits = gather.stats().cache_hits;
    }
    cudaMemcpy(got.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
    int differ = 0;
    const size_t row = size_t(heads) * dim;
    for (int t = 0; t < tokens; ++t) differ += std::memcmp(&ref[t * row], &got[t * row], row * 4) != 0;
    ok = ok && differ == 0 && hits > 0;
    std::printf("QSA %s %d/%d heads, %d queries in slices of %d: %d differ from the whole block, %llu rows from the cache: %s\n", format, heads,
                kvh, tokens, step, differ, (unsigned long long) hits, ok ? "ok" : "FAIL");
    cudaFree(bk); cudaFree(bv); cudaFree(dq); cudaFree(dout); cudaFree(dp); cudaFree(dval); cudaFree(dk); cudaFree(dv);
    return !ok;
}
int main() {
    int dev = 0, major = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8) { std::printf("qsa_grp_repeat: skipped (sm < 80)\n"); return 77; }
    const int heads = 16, kvh = 2, dim = 256, tokens = 64, width = 2051, cut0 = 9000, reps = 8;
    const int cells = cut0 + tokens;
    const size_t row = size_t(kvh) * dim * sizeof(__nv_bfloat16);
    std::mt19937 rng(20261215);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__nv_bfloat16> k(size_t(cells) * kvh * dim), v(k.size());
    for (auto & x : k) x = __float2bfloat16(nd(rng));
    for (auto & x : v) x = __float2bfloat16(nd(rng));
    std::vector<float> q(size_t(tokens) * heads * dim);
    for (auto & x : q) x = 0.2f * nd(rng);
    // each query picks `width` distinct cells below its cut, in score order (not cell order), as the indexer does; the
    // queries overlap heavily, so many picks race to claim the same cell
    std::vector<int32_t> pos(size_t(tokens) * width); std::vector<uint8_t> val(pos.size(), 1);
    std::vector<int32_t> all(cells);
    for (int t = 0; t < tokens; ++t) {
        const int cut = cut0 + t;
        for (int c = 0; c < cut; ++c) all[size_t(c)] = c;
        std::shuffle(all.begin(), all.begin() + cut, rng);
        for (int i = 0; i < width; ++i) pos[size_t(t) * width + i] = all[size_t(i)];
    }
    __nv_bfloat16 * dk, * dv; float * dq, * dout; int32_t * dp; uint8_t * dval;
    cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2); cudaMalloc(&dq, q.size() * 4); cudaMalloc(&dout, q.size() * 4);
    cudaMalloc(&dp, pos.size() * 4); cudaMalloc(&dval, val.size());
    cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dval, val.data(), val.size(), cudaMemcpyHostToDevice);
    tqllm_cuda::QsaGather gather(cells, row);
    // in place, per query (any_host: the engine's flag for a VMM buffer)
    std::vector<float> ref(q.size()), got(q.size());
    tqllm_cuda::QsaDeviceSelection in_place; in_place.positions = dp; in_place.valid = dval; in_place.width = width;
    tqllm_cuda::qsa_attention_grouped(dq, dk, dv, in_place, nullptr, nullptr, dout, tokens, cut0, heads, kvh, dim, nullptr, true);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error\n"); return 1; }
    cudaMemcpy(ref.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
    int differ = 0;
    for (int r = 0; r < reps; ++r) {
        cudaMemset(dout, 0xff, q.size() * 4);
        gather.run(dp, dval, tokens, width, cut0, dk, dv, nullptr);
        tqllm_cuda::QsaDeviceSelection sel; sel.positions = gather.positions(); sel.valid = dval; sel.width = width;
        tqllm_cuda::qsa_attention_grouped(dq, static_cast<const __nv_bfloat16 *>(gather.keys()), static_cast<const __nv_bfloat16 *>(gather.values()),
                                          sel, nullptr, nullptr, dout, tokens, tokens * width + 1, heads, kvh, dim, nullptr, true);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error\n"); return 1; }
        cudaMemcpy(got.data(), dout, q.size() * 4, cudaMemcpyDeviceToHost);
        differ += std::memcmp(ref.data(), got.data(), q.size() * 4) != 0;
    }
    int sliced = 0;
    for (const char * format : {"bf16", "qsa-q8", "qsa-q8q4"}) sliced += slices_match(format, 16, 2, 41);  // block of the prefill kernel
    sliced += slices_match("bf16", 24, 2, 22);  // block above the split scratch, slices below it
    const bool ok = differ == 0 && sliced == 0;
    std::printf("QSA gather %d queries x %d picks, per-query reads: %d of %d gathered runs differ from in place\n", tokens, width, differ, reps);
    std::printf("qsa_grp_repeat: %s\n", ok ? "PASS" : "FAIL");
    cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dout); cudaFree(dp); cudaFree(dval);
    return ok ? 0 : 1;
}
