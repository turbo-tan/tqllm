// Grouped expert GEMM (prefill) on plain and TQFN_TILED banks: every u4h expert format must implement it, the tiled bank
// must give the same bytes as the plain one, and the result must match the dedup matvec within FP16 / BF16 rounding.
// The bank is tiled by the engines' own rule (expert_tile_bpb, as a pinned pack / resident banks are tiled) and every
// format then runs with the tiled flag on: a format the rule leaves plain must still read its plain bank correctly.
#include "packed_experts.hpp"
#include "device_caps.hpp"
#include "weight_format.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;
static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }
static void require(bool ok, const std::string & msg) { if (!ok) throw std::runtime_error(msg); }
template<class T> struct Device {
    T * p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); check(cudaMemset(p, 0, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T> & x) { check(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) { std::vector<T> x(n); check(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return x; }
};
static std::vector<int> dedup_map(const std::vector<int> & slots, int topk, bool per_expert, int & groups) {
    std::map<int, std::vector<int>> by;
    for (int a = 0; a < int(slots.size()); ++a) by[slots[a]].push_back(a);
    std::vector<int> map;
    for (auto & [slot, as] : by)
        for (size_t c0 = 0; c0 < as.size(); c0 += tqllm_cuda::kDedupCols) {
            std::vector<int> g(tqllm_cuda::kDedupStride, 0);
            const int nc = int(std::min<size_t>(tqllm_cuda::kDedupCols, as.size() - c0));
            g[0] = slot; g[1] = nc;
            for (int c = 0; c < nc; ++c) { const int a = as[c0 + c]; g[2 + c] = per_expert ? a : a / topk; g[2 + tqllm_cuda::kDedupCols + c] = a; }
            map.insert(map.end(), g.begin(), g.end());
        }
    groups = int(map.size() / tqllm_cuda::kDedupStride);
    return map;
}
static float bf(__nv_bfloat16 v) { return __bfloat162float(v); }

static void run(uint32_t type, int rows, int cols, bool per_expert) {
    const int experts = 6, n = 90, topk = 4, A = n * topk;
    uint64_t elems = 0, bytes = 0; require(gguf_block_layout(type, elems, bytes), "block layout");
    std::mt19937 rng(type * 31 + cols + per_expert);
    std::vector<char> raw(size_t(experts) * rows * cols / elems * bytes);
    for (auto & b : raw) b = char(rng());
    const auto half = __float2half_rn(0.02f);
    for (size_t b = 0; b < raw.size(); b += bytes) {
        if (type == GGML_NVFP4G) {  // F32 global, then 8 E4M3 group scales (0x38 = 1.0): finite values
            const float g = 0.02f; std::memcpy(raw.data() + b, &g, 4); std::memset(raw.data() + b + 4, 0x38, 8);
            continue;
        }
        if (type == GGML_IQ1_M) {  // FP16 d scattered over top nibbles of scales[0..3] at offset 48
            uint16_t hu = 0; std::memcpy(&hu, &half, 2);
            uint16_t sc[4]; std::memcpy(sc, raw.data() + b + 48, 8);
            for (int j = 0; j < 4; ++j) sc[j] = uint16_t((sc[j] & 0x0FFFu) | (((hu >> (4 * j)) & 0xFu) << 12));
            std::memcpy(raw.data() + b + 48, sc, 8);
            continue;
        }
        if (type == GGML_Q2_K) {  // scales[16], qs[64], d (fp16), dmin (fp16) at offsets 80 / 82
            std::memcpy(raw.data() + b + 80, &half, 2);
            std::memcpy(raw.data() + b + 82, &half, 2);
            continue;
        }
        if (type == GGML_Q3_K) {  // hmask[32], qs[64], scales[12], d (fp16) at offset 108
            std::memcpy(raw.data() + b + 108, &half, 2);
            continue;
        }
        std::memcpy(raw.data() + b, &half, 2);
        if (type == GGML_Q4_K) std::memcpy(raw.data() + b + 2, &half, 2);  // Q4_K: d and dmin are both FP16 scales
    }
    std::vector<std::unique_ptr<Device<char>>> owned;
    Upload up = [&](const void * h, size_t nb) { owned.push_back(std::make_unique<Device<char>>(nb)); check(cudaMemcpy(owned.back()->p, h, nb, cudaMemcpyHostToDevice)); return (const void *)owned.back()->p; };
    const auto * format = expert_weight_format(type); require(format, "format");
    const Mat m = format->load(raw, experts * rows, cols, up, nullptr);
    // reference: the dedup matvec, or the per-assignment expert matvec for formats without one (IQ1_S, IQ2_XXS)
    const bool dedup = m.fmt->has_expert_dedup();
    require(dedup || m.fmt->has_expert_matvec(), std::string(m.fmt->name()) + ": no expert matvec kernel");
    const int bpb = (cols / 32) % 4 ? 0 : tqllm::expert_tile_bpb(m.fmt);  // what the engines tile (Flash-Next pack, resident banks); 64-column rows never are

    // skewed routing: expert 0 gets more than 64 tokens (two column tiles), expert 5 a few
    std::vector<int> slots(A);
    for (int a = 0; a < A; ++a) slots[a] = (a % topk == 0) ? 0 : int(1 + rng() % (experts - 1));
    std::vector<int> cnt(experts, 0); int cap = 1;
    for (int a = 0; a < A; ++a) cap = std::max(cap, ++cnt[slots[a]]);
    std::vector<int> grp(size_t(experts) * cap, 0), fill(experts, 0);
    for (int a = 0; a < A; ++a) grp[size_t(slots[a]) * cap + fill[slots[a]]++] = a;
    Device<int> dcnt(experts), dgrp(grp.size()); dcnt.put(cnt); dgrp.put(grp);

    std::vector<__half> x(size_t(cols) * (per_expert ? A : n));
    for (auto & v : x) v = __float2half_rn(float(int(rng() % 2001) - 1000) / 1000.f);
    Device<__half> dx(x.size()); dx.put(x);
    Device<__nv_bfloat16> yd(size_t(A) * rows), yg(size_t(A) * rows), yt(size_t(A) * rows);

    int groups = 0; const auto map = dedup_map(slots, topk, per_expert, groups);
    Device<int> dm(map.size()), dids(static_cast<size_t>(A)); dm.put(map); dids.put(slots);
    if (dedup) m.fmt->expert_matvec_dedup(m, dx.p, yd.p, rows, dm.p, groups, nullptr);
    else m.fmt->expert_matvec(m, dx.p, yd.p, rows, dids.p, n, topk, per_expert, nullptr);
    require(m.fmt->expert_gemm(m, dx.p, yg.p, rows, dcnt.p, dgrp.p, cap, experts, topk, per_expert, nullptr),
            std::string(m.fmt->name()) + ": expert_gemm not implemented (prefill would skip this projection)");
    check(cudaDeviceSynchronize());
    const auto d = yd.get(size_t(A) * rows), g = yg.get(size_t(A) * rows);
    double num = 0, den = 0;
    for (size_t i = 0; i < d.size(); ++i) { const double e = bf(g[i]) - bf(d[i]); num += e * e; den += double(bf(d[i])) * bf(d[i]); }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    require(rel < 1e-2, std::string(m.fmt->name()) + ": grouped GEMM vs dedup rel err " + std::to_string(rel));
    double rel_mmq = -1;
    std::vector<__nv_bfloat16> mq_plain;
    if (tqllm_cuda::mmq_supports(m.fmt->gemm_f32_id(), cols)) {  // int8 tensor-core path (MMQ on the bank), per format
        const int fid = m.fmt->gemm_f32_id(), ny = per_expert ? A : n;
        Device<uint8_t> yq(tqllm_cuda::mmq_act_bytes(ny, cols)); Device<int2> tiles(tqllm_cuda::mmq_max_tiles(cap, experts));
        Device<__nv_bfloat16> ym(size_t(A) * rows);
        tqllm_cuda::mmq_quantize_act(dx.p, ny, cols, yq.p, nullptr, tqllm_cuda::mmq_act_layout(fid));
        require(tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux, false, rows, cols, dcnt.p, cnt.data(), dgrp.p, cap,
                                            experts, per_expert ? 1 : topk, yq.p, ny, ym.p, tiles.p, tqllm_cuda::mmq_max_tiles(cap, experts), nullptr, nullptr, nullptr),
                std::string(m.fmt->name()) + ": MMQ refused");
        check(cudaDeviceSynchronize());
        mq_plain = ym.get(size_t(A) * rows);
        double nm = 0;
        for (size_t i = 0; i < d.size(); ++i) { const double e = bf(mq_plain[i]) - bf(g[i]); nm += e * e; }
        rel_mmq = std::sqrt(nm / std::max(den, 1e-30));
        if (!(rel_mmq < 3e-2)) for (int i = 0; i < 4; ++i) std::printf("  [%d] mmq %g grouped %g\n", i, bf(mq_plain[i]), bf(g[i]));
        require(rel_mmq < 3e-2, std::string(m.fmt->name()) + ": MMQ vs grouped GEMM rel err " + std::to_string(rel_mmq));
    }

    // the engine's flow: the bank tiled where expert_tile_bpb says so, then the decode matvec and the prefill GEMM with the
    // tiled flag on (set for the whole process once any bank is tiled) must give the plain bank's bytes
    bool tiled = false;
    {
        const size_t code = size_t(experts) * rows * (cols / 32) * (bpb ? bpb : 1);
        Mat mt = m; std::unique_ptr<Device<char>> dt;
        if (bpb) {
            require(rows % 16 == 0 && (cols / 32) % 4 == 0, std::string(m.fmt->name()) + ": tileable bank with an untileable shape");
            std::vector<char> plain(code), t(code);
            check(cudaMemcpy(plain.data(), m.p, code, cudaMemcpyDeviceToHost));
            for (int e = 0; e < experts; ++e)
                tqllm_cuda::tile_expert_rows(plain.data() + size_t(e) * rows * (cols / 32) * bpb, t.data() + size_t(e) * rows * (cols / 32) * bpb, rows, cols, bpb);
            dt = std::make_unique<Device<char>>(code); check(cudaMemcpy(dt->p, t.data(), code, cudaMemcpyHostToDevice));
            mt.p = dt->p; tiled = true;
        }
        Device<__nv_bfloat16> ym(size_t(A) * rows), ymt(size_t(A) * rows);
        m.fmt->expert_matvec(m, dx.p, ym.p, rows, dids.p, n, topk, per_expert, nullptr);
        tqllm_cuda::set_tiled_experts(true);
        mt.fmt->expert_gemm(mt, dx.p, yt.p, rows, dcnt.p, dgrp.p, cap, experts, topk, per_expert, nullptr);
        mt.fmt->expert_matvec(mt, dx.p, ymt.p, rows, dids.p, n, topk, per_expert, nullptr);
        check(cudaDeviceSynchronize());
        tqllm_cuda::set_tiled_experts(false);
        const auto tt = yt.get(size_t(A) * rows), mv = ym.get(size_t(A) * rows), mvt = ymt.get(size_t(A) * rows);
        require(std::memcmp(tt.data(), g.data(), g.size() * sizeof(g[0])) == 0,
                std::string(m.fmt->name()) + (tiled ? ": tiled" : ": plain (untiled) bank under the tiled flag:") + " grouped GEMM differs from plain");
        require(std::memcmp(mvt.data(), mv.data(), mv.size() * sizeof(mv[0])) == 0,
                std::string(m.fmt->name()) + (tiled ? ": tiled" : ": plain (untiled) bank under the tiled flag:") + " expert matvec differs from plain");
        if (tiled && !mq_plain.empty()) {
            const int fid = m.fmt->gemm_f32_id(), ny = per_expert ? A : n;
            Device<uint8_t> yq(tqllm_cuda::mmq_act_bytes(ny, cols)); Device<int2> tiles(tqllm_cuda::mmq_max_tiles(cap, experts));
            Device<__nv_bfloat16> ymt_mmq(size_t(A) * rows);
            tqllm_cuda::mmq_quantize_act(dx.p, ny, cols, yq.p, nullptr, tqllm_cuda::mmq_act_layout(fid));
            require(tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(mt.p), mt.aux, true, rows, cols, dcnt.p, cnt.data(), dgrp.p, cap,
                                                experts, per_expert ? 1 : topk, yq.p, ny, ymt_mmq.p, tiles.p, tqllm_cuda::mmq_max_tiles(cap, experts), nullptr, nullptr, nullptr),
                    std::string(m.fmt->name()) + ": tiled MMQ refused");
            check(cudaDeviceSynchronize());
            const auto mq_tiled = ymt_mmq.get(size_t(A) * rows);
            require(std::memcmp(mq_tiled.data(), mq_plain.data(), mq_plain.size() * sizeof(mq_plain[0])) == 0,
                    std::string(m.fmt->name()) + ": tiled MMQ differs from plain MMQ");
        }
    }
    std::printf("expert gemm %s (u4h %d) rows %d cols %d per_expert %d: rel err vs dedup %.2e%s", m.fmt->name(), m.fmt->u4h_id(),
                rows, cols, per_expert, rel, tiled ? ", tiled bit-identical" : ", plain under the tiled flag bit-identical");
    if (rel_mmq >= 0) std::printf(", MMQ vs grouped %.2e", rel_mmq);
    std::printf("\n");
}
int main() {
    tqllm::skip_test_without_mma("expert_gemm_tiled");
    try {
        tqllm_cuda::mmq_warm();  // MMQ kernels need their shared-memory limit set once
        for (bool pe : {false, true}) {
            run(GGML_IQ4_NL, 64, 640, pe);   // Flash-Next down projection (IQ4L, 640 columns)
            run(GGML_IQ4_NL, 80, 256, pe);
            run(GGML_IQ4_NL, 32, 1856, pe);  // Nemotron 30B down projection: 29 x 64 columns, stays untiled
            run(GGML_IQ3_XXS, 64, 512, pe);
            run(GGML_IQ3_S, 64, 512, pe);
            run(GGML_IQ2_S, 48, 256, pe);
            run(GGML_IQ1_S, 64, 512, pe);    // MiniMax-M3.1-Flash experts (layers 8-54), batched prefill
            run(GGML_IQ1_M, 64, 512, pe);    // GSQ-RCO low-bit routed experts (blk.1 IQ1_M)
            run(GGML_IQ2_XXS, 64, 512, pe);  // MiniMax experts (layers 3-7, 55-59); Flash-Next GSQ-RCO gate/up
            run(GGML_IQ2_XS, 64, 512, pe);   // Flash-Next GSQ-RCO / DS41 gate/up (fallback=true)
            run(GGML_IQ2_XS, 128, 512, pe);  // IQ2_XS MMQ fast path (rows % 128 == 0)
            run(GGML_Q2_K, 64, 512, pe);     // Q2_K MMQ D2S6 (fallback=true)
            run(GGML_Q2_K, 128, 512, pe);    // Q2_K MMQ D2S6 fast path (rows % 128 == 0)
            run(GGML_Q3_K, 64, 512, pe);     // Q3_K MMQ D4 (fallback=true)
            run(GGML_Q3_K, 128, 512, pe);    // Q3_K MMQ D4 fast path (rows % 128 == 0)
            run(GGML_Q4_K, 64, 512, pe);
            run(GGML_Q5_0, 64, 512, pe);     // Q5_0 -> I8H (15), scale per 16, tiled
            run(GGML_Q8_0, 64, 512, pe);     // Q8_0 -> Q8E (18), scale per 32, tiled
            run(GGML_NVFP4G, 64, 512, pe);  // NVIDIA's Flash-Next NVFP4 experts (NVF4)
        }
        std::puts("expert gemm tiled PASS");
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
