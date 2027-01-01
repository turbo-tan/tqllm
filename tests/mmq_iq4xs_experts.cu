// Grouped-expert MMQ on IQ4_XS and Q4_K (IQ4_XS: loaded as IQ4N, the Flash-Next IQ4_XS file's gate/up experts [2560] -> 640) against a
// CPU reference from the GGUF blocks: listed assignments match within the q8_1 activation rounding, unlisted rows stay
// untouched. Buffers are allocated to their exact size, so compute-sanitizer memcheck reports any read past them
// (the server hit an out-of-bounds read in mul_mat_q<IQ4_XS> during the layer-major warm-up).
#include "core/device_caps.hpp"
#include "experts/routed_work.hpp"
#include "formats/weight/weight_format.hpp"
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include "quant_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }
template <typename T> static T * upload(const std::vector<T> & v) { T * d; check(cudaMalloc(&d, v.size() * sizeof(T))); check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }

static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static bool run_case(int K, int ROWS, int SLOTS, int A, int div = 1, int pad = 0, bool fused = false, int type = 23) {  // 23 IQ4_XS, 12 Q4_K
    std::mt19937 rng(11); std::uniform_int_distribution<int> byte(0, 255); std::normal_distribution<float> nd(0.f, 1.f);
    const int nb = K / 256, BB = type == 12 ? 144 : 136; const char * tn = type == 12 ? "Q4_K" : "IQ4_XS";
    // GGUF blocks for SLOTS experts of [ROWS][K] (one matrix of SLOTS * ROWS rows, as a bank holds them)
    std::vector<char> raw(size_t(SLOTS) * ROWS * nb * BB);
    std::vector<float> w(size_t(SLOTS) * ROWS * K);
    for (size_t b = 0; b < size_t(SLOTS) * ROWS * nb; ++b) {
        uint8_t * blk = reinterpret_cast<uint8_t *>(raw.data()) + b * BB;
        const __half d = __float2half(0.0005f * (1.f + std::fabs(nd(rng))));
        std::memcpy(blk, &d, 2);
        for (int i = 2; i < BB; ++i) blk[i] = uint8_t(byte(rng));
        if (type == 12) {  // d, dmin, 8 scales and 8 mins of 6 bits in 12 bytes, then 64 weights per 32 bytes (low nibbles first)
            const __half dm = __float2half(0.0007f); std::memcpy(blk + 2, &dm, 2); const uint8_t * sc = blk + 4;
            for (int g = 0; g < 8; ++g) {
                const int scale = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4), mn = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
                for (int j = 0; j < 32; ++j) w[b * 256 + g * 32 + j] = __half2float(d) * float(scale * ((blk[16 + g / 2 * 32 + j] >> (4 * (g % 2))) & 15)) - __half2float(dm) * float(mn);
            }
            continue;
        }
        uint16_t sh; std::memcpy(&sh, blk + 2, 2);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = __half2float(d) * float(ls - 32);
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = blk[8 + ib * 16 + j];
                w[b * 256 + ib * 32 + j] = dl * kv[q & 0xF];
                w[b * 256 + ib * 32 + j + 16] = dl * kv[q >> 4];
            }
        }
    }
    const auto * fmt = tqllm::weight_format(type);
    std::vector<void *> keep;
    tqllm::Upload up = [&](const void * h, size_t bytes) { void * p; check(cudaMalloc(&p, bytes)); check(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice)); keep.push_back(p); return static_cast<const void *>(p); };
    const tqllm::Mat m = fmt->load(raw, SLOTS * ROWS, K, up, nullptr);
    const int id = m.fmt->u4h_id();

    const int NY = (A + div - 1) / div;  // div > 1: assignment a reads input row a / div (top-k experts per token)
    std::vector<__half> x(size_t(NY) * K); for (auto & v : x) v = __float2half(nd(rng));
    std::vector<std::vector<int>> lists(SLOTS);
    for (int a = 0; a < A; ++a) if (rng() % 4) { const int s = int(rng() % SLOTS); if (s != 1) lists[size_t(s)].push_back(a); }
    int cap = 1; for (auto & l : lists) cap = std::max(cap, int(l.size()));
    std::vector<int> counts(SLOTS), groups(size_t(SLOTS) * cap, pad);  // pad: what the unused list entries hold (the server's pinned list is not cleared)
    for (int s = 0; s < SLOTS; ++s) { counts[size_t(s)] = int(lists[size_t(s)].size()); for (size_t i = 0; i < lists[size_t(s)].size(); ++i) groups[size_t(s) * cap + i] = lists[size_t(s)][i]; }
    __half * dx = upload(x); int * dcounts = upload(counts); int * dgroups = upload(groups);
    void * yq; check(cudaMalloc(&yq, tqllm_cuda::mmq_act_bytes(NY, K)));
    tqllm_cuda::mmq_quantize_act(dx, NY, K, yq, nullptr, tqllm_cuda::mmq_act_layout(id));
    const int ntiles = tqllm_cuda::mmq_max_tiles(cap, SLOTS); int2 * tiles; check(cudaMalloc(&tiles, size_t(ntiles) * sizeof(int2)));
    __nv_bfloat16 * dy; check(cudaMalloc(&dy, size_t(A) * ROWS * 2)); check(cudaMemset(dy, 0x7b, size_t(A) * ROWS * 2));
    if (!tqllm_cuda::mmq_supports(id, K)) { std::printf("%s (id %d) K %d: MMQ unsupported\n", tn, id, K); return false; }
    // fused: the up projection with the SwiGLU in its epilogue (gate rows in, fp16 activations out), as the server runs it
    std::vector<__nv_bfloat16> gate(size_t(A) * ROWS); for (auto & g : gate) g = __float2bfloat16(nd(rng));
    __nv_bfloat16 * dgate = fused ? upload(gate) : nullptr; __half * dact = nullptr;
    if (fused) { check(cudaMalloc(&dact, size_t(A) * ROWS * 2)); check(cudaMemset(dact, 0, size_t(A) * ROWS * 2)); }
    const bool ok = tqllm_cuda::mmq_expert_gemm(id, static_cast<const uint8_t *>(m.p), m.aux, false, ROWS, K, dcounts, counts.data(), dgroups,
                                                cap, SLOTS, div, yq, NY, dy, tiles, ntiles, nullptr, dgate, dact);
    if (fused) { check(cudaDeviceSynchronize()); cudaFree(dgate); cudaFree(dact);
                 std::printf("%s fused K %d rows %d slots %d A %d div %d cap %d: ran\n", tn, K, ROWS, SLOTS, A, div, cap);
                 for (void * p : keep) cudaFree(p); return ok; }
    check(cudaDeviceSynchronize());
    if (!ok) { std::printf("%s: gemm refused\n", tn); return false; }
    std::vector<uint16_t> y(size_t(A) * ROWS); check(cudaMemcpy(y.data(), dy, y.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<int> slot_of(A, -1); for (int s = 0; s < SLOTS; ++s) for (int a : lists[size_t(s)]) slot_of[size_t(a)] = s;
    double worst = 0; size_t untouched_bad = 0, checked = 0;
    for (int a = 0; a < A; ++a) {
        if (slot_of[size_t(a)] < 0) { for (int r = 0; r < ROWS; ++r) untouched_bad += y[size_t(a) * ROWS + r] != 0x7b7b; continue; }
        if (a % 7) continue;  // a sample of the listed assignments against the CPU reference
        const int s = slot_of[size_t(a)]; double e2 = 0, r2 = 0;
        for (int r = 0; r < ROWS; ++r) {
            double ref = 0; const float * wr = &w[(size_t(s) * ROWS + r) * K];
            for (int c = 0; c < K; ++c) ref += double(wr[c]) * double(__half2float(x[size_t(a / div) * K + c]));
            __nv_bfloat16 b; std::memcpy(&b, &y[size_t(a) * ROWS + r], 2);
            const double d = double(__bfloat162float(b)) - ref; e2 += d * d; r2 += ref * ref;
        }
        worst = std::max(worst, std::sqrt(e2 / std::max(r2, 1e-30))); ++checked;
    }
    const bool pass = worst < 2e-2 && untouched_bad == 0 && checked > 0;
    std::printf("%s K %d rows %d slots %d A %d div %d pad %d cap %d: worst rms rel err %.2e over %zu rows, %zu unlisted values written: %s\n",
                tn, K, ROWS, SLOTS, A, div, pad, cap, worst, checked, untouched_bad, pass ? "PASS" : "FAIL");
    for (void * p : keep) cudaFree(p);
    cudaFree(dx), cudaFree(dcounts), cudaFree(dgroups), cudaFree(yq), cudaFree(tiles), cudaFree(dy);
    return pass;
}

static bool run_pair_case(int K, int ROWS, int SLOTS, int A, int div, int pad) {
    std::mt19937 rng(23); std::uniform_int_distribution<int> byte(0, 255); std::normal_distribution<float> nd(0.f, 1.f);
    const int nb = K / 256;
    auto make_raw = [&]() {
        std::vector<char> raw(size_t(SLOTS) * ROWS * nb * 136);
        for (size_t b = 0; b < size_t(SLOTS) * ROWS * nb; ++b) {
            uint8_t * blk = reinterpret_cast<uint8_t *>(raw.data()) + b * 136;
            const __half d = __float2half(0.0005f * (1.f + std::fabs(nd(rng))));
            std::memcpy(blk, &d, 2);
            for (int i = 2; i < 136; ++i) blk[i] = uint8_t(byte(rng));
        }
        return raw;
    };
    const auto * fmt = tqllm::weight_format(23);
    std::vector<void *> keep;
    tqllm::Upload up = [&](const void * h, size_t bytes) { void * p; check(cudaMalloc(&p, bytes)); check(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice)); keep.push_back(p); return static_cast<const void *>(p); };
    const tqllm::Mat mg = fmt->load(make_raw(), SLOTS * ROWS, K, up, nullptr);
    const tqllm::Mat mu = fmt->load(make_raw(), SLOTS * ROWS, K, up, nullptr);
    const int id = mg.fmt->u4h_id();
    const int NY = (A + div - 1) / div;
    std::vector<__half> x(size_t(NY) * K); for (auto & v : x) v = __float2half(nd(rng));
    std::vector<std::vector<int>> lists(SLOTS);
    for (int a = 0; a < A; ++a) if (rng() % 4) { const int s = int(rng() % SLOTS); if (s != 1) lists[size_t(s)].push_back(a); }
    int cap = 1; for (auto & l : lists) cap = std::max(cap, int(l.size()));
    std::vector<int> counts(SLOTS), groups(size_t(SLOTS) * cap, pad);
    for (int s = 0; s < SLOTS; ++s) { counts[size_t(s)] = int(lists[size_t(s)].size()); for (size_t i = 0; i < lists[size_t(s)].size(); ++i) groups[size_t(s) * cap + i] = lists[size_t(s)][i]; }
    __half * dx = upload(x); int * dcounts = upload(counts); int * dgroups = upload(groups);
    void * yq; check(cudaMalloc(&yq, tqllm_cuda::mmq_act_bytes(NY, K)));
    tqllm_cuda::mmq_quantize_act(dx, NY, K, yq, nullptr);
    const int ntiles = tqllm_cuda::mmq_max_tiles(cap, SLOTS); int2 * tiles; check(cudaMalloc(&tiles, size_t(ntiles) * sizeof(int2)));
    __nv_bfloat16 * dg, * du; __half * da_ref, * da_pair;
    check(cudaMalloc(&dg, size_t(A) * ROWS * 2)); check(cudaMalloc(&du, size_t(A) * ROWS * 2));
    check(cudaMalloc(&da_ref, size_t(A) * ROWS * 2)); check(cudaMalloc(&da_pair, size_t(A) * ROWS * 2));
    check(cudaMemset(da_ref, 0x7b, size_t(A) * ROWS * 2)); check(cudaMemset(da_pair, 0x7b, size_t(A) * ROWS * 2));
    const bool ok0 = tqllm_cuda::mmq_expert_gemm(id, static_cast<const uint8_t *>(mg.p), mg.aux, false, ROWS, K, dcounts, counts.data(), dgroups,
                                                 cap, SLOTS, div, yq, NY, dg, tiles, ntiles, nullptr);
    const bool ok1 = tqllm_cuda::mmq_expert_gemm(id, static_cast<const uint8_t *>(mu.p), mu.aux, false, ROWS, K, dcounts, counts.data(), dgroups,
                                                 cap, SLOTS, div, yq, NY, du, tiles, ntiles, nullptr, dg, da_ref);
    const bool ok2 = tqllm_cuda::mmq_expert_gemm_pair(id, static_cast<const uint8_t *>(mg.p), mg.aux, static_cast<const uint8_t *>(mu.p), mu.aux,
                                                      false, ROWS, K, dcounts, counts.data(), dgroups, cap, SLOTS, div, yq, NY, da_pair, tiles, ntiles, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<uint16_t> h0(size_t(A) * ROWS), h1(size_t(A) * ROWS);
    check(cudaMemcpy(h0.data(), da_ref, h0.size() * 2, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(h1.data(), da_pair, h1.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<int> slot_of(A, -1); for (int s = 0; s < SLOTS; ++s) for (int a : lists[size_t(s)]) slot_of[size_t(a)] = s;
    float worst = 0.f; size_t untouched_bad = 0, exact_diff = 0;
    for (int a = 0; a < A; ++a) {
        if (slot_of[size_t(a)] < 0) { for (int r = 0; r < ROWS; ++r) untouched_bad += h1[size_t(a) * ROWS + r] != 0x7b7b; continue; }
        for (int r = 0; r < ROWS; ++r) {
            const size_t idx = size_t(a) * ROWS + r;
            if (h0[idx] != h1[idx]) {
                ++exact_diff;
                __half a0, a1; std::memcpy(&a0, &h0[idx], 2); std::memcpy(&a1, &h1[idx], 2);
                worst = std::max(worst, std::fabs(__half2float(a0) - __half2float(a1)));
            }
        }
    }
    const bool pass = ok0 && ok1 && ok2 && worst <= 1e-3f && untouched_bad == 0;
    std::printf("IQ4_XS pair K %d rows %d slots %d A %d div %d: ok=%d/%d/%d worst=%.2e diff=%zu untouched_bad=%zu: %s\n",
                K, ROWS, SLOTS, A, div, int(ok0), int(ok1), int(ok2), worst, exact_diff, untouched_bad, pass ? "PASS" : "FAIL");
    for (void * p : keep) cudaFree(p);
    cudaFree(dx), cudaFree(dcounts), cudaFree(dgroups), cudaFree(yq), cudaFree(tiles), cudaFree(dg), cudaFree(du), cudaFree(da_ref), cudaFree(da_pair);
    return pass;
}

static bool run_staged_refill_parity_case(int E, int K, int n, int stage_k, int slots, int layer, bool cpu_pool) {
    const int A = n * K;
    const int tail_start = tqllm::route_tail_start(n, K);
    std::mt19937 rng(101 + layer + (cpu_pool ? 7 : 0));
    std::vector<int> routed(static_cast<size_t>(A));
    // Skew routing frequency so tail_count and total_count tie-break and cap matter.
    std::discrete_distribution<int> pick({
        40, 30, 25, 20, 18, 16, 14, 12, 10, 9, 8, 7, 6, 5, 4, 3
    });
    for (int a = 0; a < A; ++a) {
        const int base = (pick(rng) * 17 + a / 32) % E;
        routed[size_t(a)] = base;
    }

    tqllm::RouteCounts cpu_counts;
    cpu_counts.count(routed.data(), size_t(A), E, tail_start, "staged_refill_test");
    const std::vector<int> cpu_refill = tqllm::flashnext::bank_experts_tail(
        cpu_counts.tail, cpu_counts.total, layer, size_t(slots), cpu_pool);

    const int groups = (E + stage_k - 1) / stage_k;
    const size_t idx_elems = size_t(E) * (1 + size_t(n));
    int * d_routed = upload(routed);
    int * d_idx = nullptr;
    int * d_cnt = nullptr;
    check(cudaMalloc(&d_idx, idx_elems * sizeof(int)));
    check(cudaMalloc(&d_cnt, size_t(2 * E) * sizeof(int)));
    check(cudaMemset(d_cnt, 0x5a, size_t(2 * E) * sizeof(int)));

    tqllm_cuda::mmq_build_staged_passes(d_routed, A, tail_start, E, stage_k, n, d_idx, d_cnt, d_cnt + E, nullptr);
    check(cudaDeviceSynchronize());

    std::vector<int> h_counts(size_t(2 * E));
    std::vector<int> h_idx(idx_elems);
    check(cudaMemcpy(h_counts.data(), d_cnt, size_t(2 * E) * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(h_idx.data(), d_idx, idx_elems * sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_routed);
    cudaFree(d_idx);
    cudaFree(d_cnt);

    std::vector<int> gpu_cnt(h_counts.begin(), h_counts.begin() + E);
    std::vector<int> gpu_tail(h_counts.begin() + E, h_counts.end());
    const std::vector<int> gpu_refill = tqllm::flashnext::bank_experts_tail(
        gpu_tail, gpu_cnt, layer, size_t(slots), cpu_pool);

    bool counts_ok = (gpu_cnt == cpu_counts.total) && (gpu_tail == cpu_counts.tail);
    bool refill_ok = (gpu_refill == cpu_refill) && !gpu_refill.empty() && int(gpu_refill.size()) <= slots;
    size_t staged_assigns = 0;
    for (int g = 0; g < groups; ++g) {
        const int wg = std::min(stage_k, E - g * stage_k);
        const size_t at_g = size_t(g) * size_t(stage_k) * (1 + size_t(n));
        for (int sl = 0; sl < wg; ++sl) {
            const int e = g * stage_k + sl;
            const int c = h_idx[at_g + sl];
            if (c != cpu_counts.total[size_t(e)]) counts_ok = false;
            staged_assigns += size_t(c);
        }
    }
    const bool pass = counts_ok && refill_ok && (staged_assigns == size_t(A));
    std::printf("Staged refill parity E=%d K=%d n=%d stage=%d slots=%d layer=%d cpu_pool=%d: "
                "refill_len=%zu (exact=%d) counts=%d: %s\n",
                E, K, n, stage_k, slots, layer, int(cpu_pool),
                gpu_refill.size(), int(refill_ok), int(counts_ok), pass ? "PASS" : "FAIL");
    return pass;
}

// Two bank passes that share one tile list: one row per expert, then 129. The second needs more tiles than the first has.
static bool run_growing_pass_case(int K, int ROWS) {
    struct Tiles { int2 * p = nullptr; size_t count; explicit Tiles(size_t n) : count(n) { check(cudaMalloc(&p, n * sizeof(int2))); } ~Tiles() { cudaFree(p); } };
    constexpr int SLOTS = 2; std::mt19937 rng(7); std::uniform_int_distribution<int> byte(0, 255); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<char> raw(size_t(SLOTS) * ROWS * (K / 256) * 136); for (auto & b : raw) b = char(byte(rng));
    for (size_t b = 0; b < raw.size(); b += 136) { const __half d = __float2half(0.0005f); std::memcpy(raw.data() + b, &d, 2); }
    std::vector<void *> keep;
    tqllm::Upload up = [&](const void * h, size_t n) { void * q; check(cudaMalloc(&q, n)); check(cudaMemcpy(q, h, n, cudaMemcpyHostToDevice)); keep.push_back(q); return static_cast<const void *>(q); };
    const tqllm::Mat m = tqllm::weight_format(23)->load(raw, SLOTS * ROWS, K, up, nullptr);
    std::unique_ptr<Tiles> tiles; bool pass = true, refused = false;
    for (const int each : {1, 129}) {
        const int A = SLOTS * each;
        std::vector<__half> x(size_t(A) * K); for (auto & v : x) v = __float2half(nd(rng));
        const std::vector<int> counts(SLOTS, each); std::vector<int> groups(static_cast<size_t>(A)); for (int i = 0; i < A; ++i) groups[size_t(i)] = i;
        __half * dx = upload(x); int * dc = upload(counts), * dg = upload(groups);
        void * yq; check(cudaMalloc(&yq, tqllm_cuda::mmq_act_bytes(A, K))); tqllm_cuda::mmq_quantize_act(dx, A, K, yq, nullptr);
        std::vector<uint16_t> got[2];
        const auto gemm = [&](Tiles & t, std::vector<uint16_t> & out) {
            __nv_bfloat16 * y; check(cudaMalloc(&y, size_t(A) * ROWS * 2));
            bool ok = false; std::exception_ptr err;
            try { ok = tqllm_cuda::mmq_expert_gemm(m.fmt->u4h_id(), static_cast<const uint8_t *>(m.p), m.aux, false, ROWS, K, dc, counts.data(), dg, each, SLOTS, 1, yq, A, y, t.p, int(t.count), nullptr); }
            catch (...) { err = std::current_exception(); }
            out.resize(size_t(A) * ROWS); check(cudaMemcpy(out.data(), y, out.size() * 2, cudaMemcpyDeviceToHost)); cudaFree(y);
            if (err) std::rethrow_exception(err);
            return ok;
        };
        if (tiles) try { (void) gemm(*tiles, got[0]); } catch (const std::runtime_error &) { refused = true; }  // the first pass's list
        tqllm_cuda::fit_tile_list(tiles, each, SLOTS);
        Tiles roomy(4096);
        pass = gemm(*tiles, got[0]) && gemm(roomy, got[1]) && got[0] == got[1] && pass;
        cudaFree(dx), cudaFree(dc), cudaFree(dg), cudaFree(yq);
    }
    for (void * q : keep) cudaFree(q);
    pass = pass && refused;
    std::printf("IQ4_XS growing pass K %d rows %d: first list refused=%d: %s\n", K, ROWS, int(refused), pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    tqllm::skip_test_without_mma("mmq_iq4xs_experts");
    bool pass = run_case(2560, 640, 3, 200);         // small
    pass = run_case(2560, 640, 48, 2000) && pass;    // Flash-Next IQ4_XS gate / up at a staging group
    pass = run_case(2560, 640, 48, 4096, 8) && pass;           // 512 tokens x top-8, input row per token (the warm-up pass)
    pass = run_case(2560, 640, 48, 4096, 8, 1 << 28) && pass;  // same, unused list entries hold garbage
    // the server's failing pass (Flash-Next IQ4_XS warm-up, layer 0): 512 tokens x top-10, 192 staged slots, cap 18
    pass = run_case(2560, 640, 192, 5120, 10, 1 << 28) && pass;
    pass = run_case(2560, 640, 192, 5120, 10, 1 << 28, true) && pass;
    pass = run_pair_case(2048, 512, 48, 2000, 8, 1 << 28) && pass;
    // every way into the tile loaders and the output step: whole row tiles, a partial last row tile, few and many columns
    pass = run_case(512, 2048, 48, 4096, 8, 1 << 28, false, 12) && pass;  // Qwen4-35B down experts
    pass = run_case(512, 2048, 48, 4096, 8, 1 << 28, true, 12) && pass;
    pass = run_case(512, 2048, 192, 600, 8, 0, false, 12) && pass;
    pass = run_case(768, 1000, 24, 2000, 1, 0, false, 12) && pass;
    pass = run_case(2048, 1000, 24, 2000) && pass;
    pass = run_case(2048, 512, 192, 600, 8) && pass;
    pass = run_staged_refill_parity_case(256, 10, 512, 48, 192, 3, false) && pass;
    pass = run_staged_refill_parity_case(256, 10, 512, 48, 128, 17, true) && pass;
    pass = run_staged_refill_parity_case(256, 10, 120, 48, 96, 29, false) && pass;
    pass = run_growing_pass_case(2560, 640) && pass;
    std::printf(pass ? "MMQ_IQ4XS PASS\n" : "MMQ_IQ4XS FAIL\n");
    return pass ? 0 : 1;
}
