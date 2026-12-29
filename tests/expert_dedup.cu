// Dedup grouped expert matvec (one block per unique expert) must equal the per-assignment grouped matvec bit for bit.
#include "device_caps.hpp"
#include "volta_expert.hpp"
#include "weight_format.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;
static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }
static void require(bool ok, const char * msg) { if (!ok) throw std::runtime_error(msg); }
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
// shared experts across 3 tokens, one used 3 times; heavy: 10 tokens all on slot 0 and 6 on slot 1 (groups of more than
// kDedupCols columns split, the verify blocks of up to 8 rows put a hot expert on every token)
static const std::vector<int> kLight = {0, 1, 2, 3,  1, 0, 4, 5,  2, 1, 5, 3};
static std::vector<int> heavy() {
    std::vector<int> s;
    for (int t = 0; t < 10; ++t) { s.push_back(0); s.push_back(t < 6 ? 1 : 2 + t % 4); s.push_back(2 + t % 3); s.push_back(5); }
    return s;
}
// 300 tokens over 6 experts: ~150 groups, past the launch grid's kDedupGridGroups (blocks walk several real groups)
static std::vector<int> many() {
    std::vector<int> s; std::mt19937 g(5);
    for (int t = 0; t < 300; ++t) for (int q = 0; q < 4; ++q) s.push_back(int(g() % 6));
    return s;
}
// tail skip (decode_rules tail_skip_targets): a skipped assignment points at its token's first choice, so one token holds
// the same slot two or three times; 12 tokens share first choice 0 (one slot's columns span two groups of kDedupCols)
static std::vector<int> skipped() {
    std::vector<int> s;
    for (int t = 0; t < 12; ++t) {
        const int first = t < 9 ? 0 : 1 + t % 2;
        s.push_back(first); s.push_back(2 + t % 4); s.push_back(t % 3 ? first : 5); s.push_back(first);
    }
    return s;
}
static void run(uint32_t type, int rows, int cols, bool per_expert, const std::vector<int> & slots = kLight) {
    const int experts = 6, topk = 4, n = int(slots.size()) / topk;
    uint64_t elems = 0, bytes = 0; require(gguf_block_layout(type, elems, bytes), "block layout");
    std::mt19937 rng(type * 31 + cols + per_expert);
    std::vector<char> raw(size_t(experts) * rows * cols / elems * bytes);
    for (auto & b : raw) b = char(rng());
    const auto half = __float2half_rn(0.02f);
    for (size_t b = 0; b < raw.size(); b += bytes) {
        if (type == GGML_IQ1_M) {  // FP16 d scattered over top nibbles of scales[0..3] at offset 48
            uint16_t hu = 0; std::memcpy(&hu, &half, 2);
            uint16_t sc[4]; std::memcpy(sc, raw.data() + b + 48, 8);
            for (int j = 0; j < 4; ++j) sc[j] = uint16_t((sc[j] & 0x0FFFu) | (((hu >> (4 * j)) & 0xFu) << 12));
            std::memcpy(raw.data() + b + 48, sc, 8);
        } else if (type == GGML_Q2_K) {
            std::memcpy(raw.data() + b + 80, &half, 2);
            std::memcpy(raw.data() + b + 82, &half, 2);
        } else if (type == GGML_Q3_K) {
            std::memcpy(raw.data() + b + 108, &half, 2);
        } else {
            std::memcpy(raw.data() + b, &half, 2);  // sane d at block start
        }
    }
    std::vector<std::unique_ptr<Device<char>>> owned;
    Upload up = [&](const void * h, size_t nb) { owned.push_back(std::make_unique<Device<char>>(nb)); check(cudaMemcpy(owned.back()->p, h, nb, cudaMemcpyHostToDevice)); return (const void *)owned.back()->p; };
    const auto * format = weight_format(type); require(format, "format");
    const Mat m = format->load(raw, experts * rows, cols, up, nullptr);
    require(m.fmt->has_expert_matvec() && m.fmt->has_expert_dedup(), "native format lacks grouped / dedup kernels");
    if (!tqllm::has_mma_m16n8() && !tqllm_cuda::volta::ex_supported(m.fmt->u4h_id())) {  // Volta: volta_expert.cu formats only
        std::printf("dedup %s: skipped below sm_80 (no Volta expert kernel for this format)\n", m.fmt->name());
        return;
    }
    const int A = int(slots.size());
    Device<int> ids(A); ids.put(slots);
    std::vector<__half> x(size_t(cols) * (per_expert ? A : n));
    for (size_t j = 0; j < x.size(); ++j) x[j] = __float2half_rn(float(int(rng() % 2001) - 1000) / 1000.f);
    Device<__half> dx(x.size()); dx.put(x);
    Device<__nv_bfloat16> ref(size_t(A) * rows), got(size_t(A) * rows);
    m.fmt->expert_matvec(m, dx.p, ref.p, rows, ids.p, n, topk, per_expert, nullptr);
    int groups = 0; const auto map = dedup_map(slots, topk, per_expert, groups);
    Device<int> dm(map.size()); dm.put(map);
    m.fmt->expert_matvec_dedup(m, dx.p, got.p, rows, dm.p, groups, nullptr);
    check(cudaDeviceSynchronize());
    const auto a = ref.get(size_t(A) * rows), b = got.get(size_t(A) * rows);
    require(std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0, "dedup differs from per-assignment grouped matvec");
    {  // the device path's map: its groups, then 200 groups of slot -1, launched for all of them (grid smaller than the count)
        std::vector<int> padded(map); padded.resize(map.size() + size_t(200) * tqllm_cuda::kDedupStride, -1);
        Device<int> dp(padded.size()); dp.put(padded);
        Device<__nv_bfloat16> gp(size_t(A) * rows);
        m.fmt->expert_matvec_dedup(m, dx.p, gp.p, rows, dp.p, groups + 200, nullptr);
        check(cudaDeviceSynchronize());
        const auto c = gp.get(size_t(A) * rows);
        require(std::memcmp(a.data(), c.data(), a.size() * sizeof(a[0])) == 0, "padded dedup map differs from per-assignment grouped matvec");
        if (!per_expert) {
            Device<__nv_bfloat16> ga(size_t(A) * rows), gb(size_t(A) * rows);
            m.fmt->expert_matvec_dedup2(m, m, dx.p, ga.p, gb.p, rows, dp.p, groups + 200, nullptr);
            check(cudaDeviceSynchronize());
            const auto d = ga.get(size_t(A) * rows), e = gb.get(size_t(A) * rows);
            require(std::memcmp(a.data(), d.data(), a.size() * sizeof(a[0])) == 0 && std::memcmp(a.data(), e.data(), a.size() * sizeof(a[0])) == 0,
                    "padded paired dedup differs from per-assignment grouped matvec");
        }
    }
    if (!per_expert) {  // the paired gate / up launch (one matrix twice here) against the same reference
        Device<__nv_bfloat16> ga(size_t(A) * rows), gb(size_t(A) * rows);
        m.fmt->expert_matvec_dedup2(m, m, dx.p, ga.p, gb.p, rows, dm.p, groups, nullptr);
        check(cudaDeviceSynchronize());
        const auto c = ga.get(size_t(A) * rows), d = gb.get(size_t(A) * rows);
        require(std::memcmp(a.data(), c.data(), a.size() * sizeof(a[0])) == 0 && std::memcmp(a.data(), d.data(), a.size() * sizeof(a[0])) == 0,
                "paired dedup differs from per-assignment grouped matvec");
        if (m.fmt->has_expert_matvec_dedup2_swiglu()) {
            Device<__half> ref_ax(size_t(A) * rows), got_ax(size_t(A) * rows);
            tqllm_cuda::fn_swiglu_bf16_h(ga.p, gb.p, ref_ax.p, int64_t(A) * rows, nullptr);
            m.fmt->expert_matvec_dedup2_swiglu(m, m, dx.p, got_ax.p, rows, dm.p, groups, nullptr);
            check(cudaDeviceSynchronize());
            const auto ra = ref_ax.get(size_t(A) * rows), rb = got_ax.get(size_t(A) * rows);
            require(std::memcmp(ra.data(), rb.data(), ra.size() * sizeof(ra[0])) == 0,
                    "paired dedup swiglu differs from dedup2 + fn_swiglu_bf16_h");
        }
    }
    if (std::string(m.fmt->name()) == "I8H") {  // grouped fmt 15 vs the per-assignment row-sliced matvec MTP used before
        Device<__nv_bfloat16> sl(size_t(A) * rows);
        for (int j = 0; j < A; ++j) {
            Mat v = m; v.rows = rows;
            v.p = static_cast<const char *>(m.p) + size_t(slots[j]) * rows * m.fmt->row_bytes(cols);
            v.aux = static_cast<const char *>(m.aux) + size_t(slots[j]) * rows * m.fmt->aux_row_bytes(cols);
            v.fmt->matvec(v, dx.p + size_t(per_expert ? j : j / topk) * cols, sl.p + size_t(j) * rows, 1, nullptr);
        }
        check(cudaDeviceSynchronize()); const auto c = sl.get(size_t(A) * rows);
        require(std::memcmp(a.data(), c.data(), a.size() * sizeof(a[0])) == 0, "grouped I8H differs from the row-sliced matvec");
    }
    std::printf("dedup %s rows %d cols %d per_expert %d: %d groups for %d assignments, bit-identical\n", m.fmt->name(), rows, cols, per_expert, groups, A);
}
// The IQ3_XXS / IQ2_S decode kernel (quant_u4h_dedup.inc) against u4h_matvec_k's dedup launch it replaces, single and
// paired, tiled and not: d drawn over every finite FP16 (zero, subnormal, negative, large) when wide_d, 1-8 columns per
// group, more groups than the launch grid, and the padded device map.
static void fast_vs_old(uint32_t type, int rows, int cols, const std::vector<int> & slots, bool wide_d) {
    const int experts = 6;
    uint64_t elems = 0, bytes = 0; require(gguf_block_layout(type, elems, bytes), "block layout");
    std::mt19937 rng(type * 7 + rows + cols + int(slots.size()) + wide_d);
    std::vector<char> raw(size_t(experts) * rows * cols / elems * bytes);
    for (auto & b : raw) b = char(rng());
    for (size_t b = 0; b < raw.size(); b += bytes) {
        uint16_t d = uint16_t(rng());
        if (!wide_d) { const auto h = __float2half_rn(0.02f); std::memcpy(&d, &h, 2); }
        else while ((d & 0x7C00) == 0x7C00) d = uint16_t(rng());  // inf / NaN scales make every output NaN
        std::memcpy(raw.data() + b, &d, 2);
    }
    std::vector<std::unique_ptr<Device<char>>> owned;
    Upload up = [&](const void * h, size_t nb) { owned.push_back(std::make_unique<Device<char>>(nb)); check(cudaMemcpy(owned.back()->p, h, nb, cudaMemcpyHostToDevice)); return (const void *)owned.back()->p; };
    const Mat m = weight_format(type)->load(raw, experts * rows, cols, up, nullptr);
    const int fmt = m.fmt->u4h_id();
    require(tqllm_cuda::dedup_fast_enabled(fmt), "decode dedup kernel not enabled for this format");
    const int A = int(slots.size()), n = A / 4;
    std::vector<__half> x(size_t(cols) * n);
    for (auto & v : x) v = __float2half_rn(float(int(rng() % 2001) - 1000) / 1000.f);
    Device<__half> dx(x.size()); dx.put(x);
    int groups = 0; auto map = dedup_map(slots, 4, false, groups);
    map.resize(map.size() + size_t(200) * tqllm_cuda::kDedupStride, -1);
    Device<int> dm(map.size()); dm.put(map);
    const int bpb = (cols / 32) % 4 ? 0 : tqllm_cuda::tiled_block_bytes(fmt);
    const size_t tb = size_t(experts) * rows * (cols / 32) * bpb;
    std::vector<char> h(tb), tiled(tb);
    check(cudaMemcpy(h.data(), m.p, tb, cudaMemcpyDeviceToHost));
    tqllm_cuda::tile_expert_rows(h.data(), tiled.data(), experts * rows, cols, bpb);
    Device<char> dt(tb); check(cudaMemcpy(dt.p, tiled.data(), tb, cudaMemcpyHostToDevice));
    for (bool tl : {false, true}) {
        Mat mm = m; if (tl) mm.p = dt.p;
        tqllm_cuda::set_tiled_experts(tl);
        std::vector<__nv_bfloat16> out[2][3];
        for (int fast = 0; fast < 2; ++fast) {
            tqllm_cuda::set_dedup_fast(fmt, fast == 1);
            Device<__nv_bfloat16> y1(size_t(A) * rows), ya(size_t(A) * rows), yb(size_t(A) * rows);
            mm.fmt->expert_matvec_dedup(mm, dx.p, y1.p, rows, dm.p, groups + (tl ? 200 : 0), nullptr);
            mm.fmt->expert_matvec_dedup2(mm, mm, dx.p, ya.p, yb.p, rows, dm.p, groups + (tl ? 0 : 200), nullptr);
            check(cudaDeviceSynchronize());
            out[fast][0] = y1.get(size_t(A) * rows), out[fast][1] = ya.get(size_t(A) * rows), out[fast][2] = yb.get(size_t(A) * rows);
        }
        tqllm_cuda::set_dedup_fast(fmt, true);
        tqllm_cuda::set_tiled_experts(false);
        for (int q = 0; q < 3; ++q)
            require(std::memcmp(out[0][q].data(), out[1][q].data(), out[0][q].size() * 2) == 0, "decode dedup kernel differs from u4h_matvec_k");
    }
    std::printf("decode dedup kernel %s rows %d cols %d, %d groups, d %s: bit-identical to u4h_matvec_k (single, paired, tiled or not)\n",
                m.fmt->name(), rows, cols, groups, wide_d ? "every finite FP16" : "0.02");
}
static std::vector<int> group_sizes() {  // groups of 1, 2, 3, 6, 8 and 8 columns, 7 tokens
    std::vector<int> s;
    const int sizes[] = {1, 2, 3, 6, 8, 8};
    for (int e = 0; e < 6; ++e) s.insert(s.end(), size_t(sizes[e]), e);
    return s;
}
int main() {
    try {
        for (uint32_t type : {uint32_t(GGML_IQ3_XXS), uint32_t(GGML_IQ2_S)})
            for (bool wide : {false, true}) {
                fast_vs_old(type, 64, 2560, kLight, wide);
                fast_vs_old(type, 640, 2560, heavy(), wide);
                fast_vs_old(type, 32, 256, many(), wide);
                fast_vs_old(type, 64, 768, skipped(), wide);
                fast_vs_old(type, 32, 2560, group_sizes(), wide);
            }
        for (bool pe : {false, true}) {
            run(GGML_IQ4_NL, 40, 256, pe);
            run(GGML_IQ3_XXS, 40, 512, pe);
            run(GGML_IQ2_S, 24, 256, pe);
            run(GGML_IQ4_NL, 17, 640, pe);
            run(GGML_IQ4_NL, 32, 1856, pe);
            run(GGML_Q8_0, 40, 640, pe);   // loads as I8H (MTP experts), 640-column down projection
            run(GGML_Q8_0, 24, 2560, pe);
            run(GGML_Q4_1, 40, 2560, pe);  // loads as u4h (an MLX affine 4-bit checkpoint's routed experts): gate / up
            run(GGML_Q4_1, 24, 640, pe);   // down
            run(GGML_GSQ_Q2_0, 40, 640, pe);   // the ISTA files' 2-bit experts (dot_warp)
            run(GGML_GSQ_Q2_0, 136, 640, pe, heavy());  // two full 64-row blocks and a partial one
            run(GGML_GSQ_Q2_0, 24, 2560, pe, heavy());
            run(GGML_GSQ_Q2_0, 16, 3072, pe, heavy());  // wide rows (dot_wide)
            run(GGML_IQ3_XXS, 40, 2560, pe, heavy());
            run(GGML_IQ3_XXS, 40, 256, pe, many());
            run(GGML_GSQ_Q2_0, 72, 640, pe, many());
            run(GGML_IQ2_S, 24, 2560, pe, heavy());
            run(GGML_IQ2_XXS, 24, 256, pe);  // IQ2_XXS / IQ2_XS: dedup kernels for the ISTA files' 2-bit gate / up
            run(GGML_IQ2_XXS, 24, 2560, pe, heavy());
            run(GGML_IQ2_XS, 24, 256, pe);
            run(GGML_IQ2_XS, 24, 2560, pe, heavy());
            run(GGML_IQ1_S, 24, 256, pe);          // fmt 11 dedup (Udq): DS41 / MiniMax experts
            run(GGML_IQ1_S, 24, 2560, pe, heavy());
            run(GGML_IQ1_S, 40, 256, pe, many());
            run(GGML_IQ1_M, 24, 256, pe);          // fmt 17 dedup (Udq): IQ1_M experts
            run(GGML_IQ1_M, 24, 2560, pe, heavy());
            run(GGML_IQ1_M, 40, 256, pe, many());
            run(GGML_IQ4_NL, 40, 640, pe, heavy());
            run(GGML_Q4_1, 40, 2560, pe, heavy());
            run(GGML_IQ3_S, 40, 2560, pe, skipped());  // the Flash-Next experts' format
            run(GGML_IQ3_S, 40, 768, pe, skipped());
            run(GGML_IQ3_XXS, 40, 2560, pe, skipped());
            run(GGML_GSQ_Q2_0, 136, 640, pe, skipped());
            run(GGML_Q2_K, 40, 4096, pe, heavy());  // GLM-5.3-Flash experts: gate / up (Q2_K), down (Q3_K / Q2_K)
            run(GGML_Q2_K, 24, 2048, pe, many());
            run(GGML_Q3_K, 40, 4096, pe, heavy());
            run(GGML_Q3_K, 24, 2048, pe, skipped());
            run(GGML_Q4_K, 40, 4096, pe, heavy());
            run(GGML_IQ4_XS, 40, 2048, pe, heavy());
            run(GGML_IQ4_XS, 24, 512, pe, skipped());
        }
        std::puts("expert dedup PASS");
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
