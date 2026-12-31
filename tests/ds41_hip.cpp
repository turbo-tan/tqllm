// Native AMD ROCm/HIP DeepSeek-V4.1 kernel & end-to-end FITQ 2.0 parity test (RDNA3/RDNA4 wave32).
#include "common_kernels.cuh"
#include "device_caps.hpp"
#include "ds41_config.hpp"
#include "ds41_cpu_ref.hpp"
#include "ds41_cuda.hpp"
#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"
#include "ds41_fitq2_test_util.hpp"
#include "ds41_fp4_kv.cuh"
#include "ds41_kernels.cuh"
#include "engine.hpp"
#include "fitq_mat.hpp"
#include "gguf.hpp"
#include "hf_test_util.hpp"
#include "hip_test_device.hpp"
#include "int8_gemm.cuh"
#include "moe_common.cuh"
#include "moe_cpu_pool.hpp"
#include "moe_kernels.cuh"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "registry.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct TestFail : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void ck(cudaError_t e, const char * expr = "cuda") {
    if (e != cudaSuccess) {
        throw TestFail(std::string("FAIL ") + expr + ": " + cudaGetErrorString(e));
    }
}

#define CHK(cond) do { if (!(cond)) { \
    throw TestFail(std::string("FAIL ") + __FILE__ + ":" + std::to_string(__LINE__) + ": " + #cond); \
} } while (0)

struct DirCleanup {
    std::filesystem::path p;
    ~DirCleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
};

struct ScopedStream {
    cudaStream_t s = nullptr;
    ScopedStream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"); }
    ~ScopedStream() {
        if (s) {
            (void) cudaStreamSynchronize(s);
            (void) cudaStreamDestroy(s);
        }
    }
    ScopedStream(const ScopedStream &) = delete;
    ScopedStream & operator=(const ScopedStream &) = delete;
};

template <class T>
struct DevBuf {
    T * p = nullptr;
    explicit DevBuf(size_t count) { ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T))); }
    ~DevBuf() { if (p) (void) cudaFree(p); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void put(const std::vector<T> & v) {
        if (!v.empty()) ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> out(count);
        if (count) ck(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

uint32_t fbits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

uint16_t hbits(__half x) {
    uint16_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

void update_max_finite(double & acc, double a, double b) {
    CHK(std::isfinite(a) && std::isfinite(b));
    const double d = std::abs(a - b);
    if (d > acc) acc = d;
}

float decode_e2m1_host(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t mag = m <= 1u ? (m ? 0x3f000000u : 0u) : (0x3f000000u + (m << 22));
    const uint32_t u = ((c & 8u) << 28) | mag;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

float decode_e4m3_host(uint32_t u) {
    if (u == 127u) return INFINITY;
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    if (e == 0u) return float(m) * (1.0f / 512.0f);
    const uint32_t bits = ((e + 120u) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

float decode_e8m0_host(uint32_t u) {
    const uint32_t bits = (u & 0xffu) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

void test_ds41_stubs_and_caps() {
    const auto caps = tqllm::device_caps();
    CHK(caps.bf16 && !caps.mma_m16n8 && caps.dp4a);

    // Six WMMA launchers must return false on null inputs, and the unported pack4 stub must return false.
    CHK(!tqllm_cuda::ds41_dequant_ik_fp4_to_f16(nullptr, nullptr, 1, 128, nullptr));
    CHK(!tqllm_cuda::ds41_idx_score_tc_fp4(nullptr, nullptr, nullptr, nullptr, nullptr,
                                           32, 128, 8, false, 2, 0, 1, 1, 1, 1, nullptr));
    CHK(!tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(nullptr, nullptr, 0, 1, 512, nullptr));
    CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             16, 512, 16, 32, 0, 16, 1.f, true, 2, nullptr));
    CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc_f16_fp8(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, 32, 512, 64, 16, 32, 0, 16, 1.f, true, 2, nullptr));
    CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc_split(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                   nullptr, 16, 512, 16, 32, 0, 16, 1.f, true, 2, nullptr));
    CHK(!tqllm_cuda::ds41_sparse_attn_mqa_pack4(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                16, 512, 16, 32, 0, 16, 1.f, true, 2, nullptr));

    // Unreachable grouped INT8 / resident MMQ stubs must throw cleanly if called directly.
    auto expect_throw = [](auto && fn) {
        bool threw = false;
        try { fn(); } catch (const std::runtime_error &) { threw = true; }
        CHK(threw);
    };
    tqllm_cuda::Int8Gemm g;
    expect_throw([&] { g.quant_x_f32(nullptr, 1, 1, 1, nullptr); });
    expect_throw([&] { g.gemm_prequant_batched(nullptr, 0, nullptr, 0, 1, 1, 1, nullptr, 1, 0, 1, nullptr); });
    expect_throw([&] { tqllm_cuda::int8_quant_grouped_rows(nullptr, 1, 1, 1, nullptr, nullptr, nullptr); });
    expect_throw([&] { tqllm_cuda::int8_i32_grouped_to_f32_scaled(nullptr, nullptr, 1, 1, 1, nullptr, nullptr, nullptr); });
    expect_throw([&] { tqllm_cuda::int8_i32_grouped_to_i8_scaled(nullptr, nullptr, nullptr, 1, 1, 1, nullptr, nullptr, nullptr); });
    expect_throw([&] { tqllm_cuda::mmq_build_resident_pass(nullptr, 1, nullptr, 1, 1, nullptr, nullptr, nullptr); });

    // Ref-count no-ops must not crash or throw.
    tqllm_cuda::acquire_tiled_experts(true);
    tqllm_cuda::release_tiled_experts(true);
    tqllm_cuda::acquire_expert_mt(8, 2);
    tqllm_cuda::release_expert_mt(8, 2);
    std::fprintf(stderr, "ds41-hip: stubs & caps OK\n");
}

void test_moe_cpu_mailbox() {
    auto f2bf = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return uint16_t(u >> 16);
    };
    auto bfr = [&](float v) -> float {
        const uint32_t u = uint32_t(f2bf(v)) << 16;
        float o = 0.f;
        std::memcpy(&o, &u, 4);
        return o;
    };
    auto make_kq_rows = [](uint32_t type, int nrows, int cols, std::mt19937 & rng) {
        const int64_t rb = tqllm::cpu::kq_row_bytes(type, cols);
        std::vector<uint8_t> w(static_cast<size_t>(rb * nrows));
        for (auto & b : w) b = uint8_t(rng());
        const int bb = int(rb / (cols / 256));
        for (int64_t k = 0; k < int64_t(w.size()) / bb; ++k) {
            uint8_t * p = w.data() + k * bb;
            const uint16_t d = uint16_t(0x1400 + rng() % 0x0400), m = uint16_t(0x1000 + rng() % 0x0400);
            const int off = (type == 14u) ? 208 : 0;
            std::memcpy(p + off, &d, 2);
            if (type != 14u) std::memcpy(p + off + 2, &m, 2);
        }
        return w;
    };

    const int H = 256, F = 256, E = 16, K = 4, N = 5, layers = 2, ncpu = 6;
    std::mt19937 rng(73);
    std::vector<int> slot(E, -1), cold_slot(E, -1), remap(ncpu, -1);
    {
        int c = 0;
        for (int e : {0, 3, 5, 8, 11, 14}) {
            slot[size_t(e)] = c;
            cold_slot[size_t(e)] = c;
            ++c;
        }
    }
    struct Lw { uint32_t td; std::vector<uint8_t> g, u, d; };
    std::vector<Lw> lw(layers);
    tqllm::MoeCpuPool pool(H, F, layers);
    for (int l = 0; l < layers; ++l) {
        const uint32_t td = l ? 13u : 14u;
        lw[size_t(l)] = {td, make_kq_rows(12u, ncpu * F, H, rng), make_kq_rows(12u, ncpu * F, H, rng),
                         make_kq_rows(td, ncpu * H, F, rng)};
        pool.set_layer(l, 12u, 12u, td, lw[size_t(l)].g, lw[size_t(l)].u, lw[size_t(l)].d, ncpu);
    }
    pool.start(3);

    auto make_x = [&](uint32_t seed) {
        std::mt19937 xr(seed);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__half> xv(static_cast<size_t>(N) * H);
        for (auto & v : xv) v = __float2half_rn(nd(xr));
        return xv;
    };
    const auto x_a = make_x(1001u), x_b = make_x(2002u);

    // Ensure >= 12 CPU assignments across N*K = 20 (exercises cpu_wait_k r += gridDim.x looping >1x per block).
    const std::vector<int> ids = {
        0, 1, 3, 2,
        5, 0, 8, 4,
        11, 6, 14, 7,
        3, 8, 9, 11,
        14, 10, 0, 5,
    };
    const std::vector<int> no_cpu_ids(size_t(N * K), 1);  // expert 1 is GPU-only (slot == -1)

    DevBuf<int> d_ids(ids.size()), d_nocpu_ids(no_cpu_ids.size()), d_slot(slot.size());
    DevBuf<int> d_dev(3 + tqllm::MoeCpuReq::kMaxAssign);
    DevBuf<__half> d_x(x_a.size());
    DevBuf<__nv_bfloat16> d_out(size_t(N) * size_t(K + 1) * size_t(H));
    d_ids.put(ids); d_nocpu_ids.put(no_cpu_ids); d_slot.put(slot); d_x.put(x_a);
    ck(cudaMemset(d_dev.p, 0, (3 + tqllm::MoeCpuReq::kMaxAssign) * sizeof(int)));
    ck(cudaDeviceSynchronize());

    const tqllm_cuda::MoeCpuLink lk{
        pool.req_dev(), static_cast<__half *>(pool.x_dev()), static_cast<const __nv_bfloat16 *>(pool.out_dev()),
        reinterpret_cast<const unsigned *>(pool.done_dev()), reinterpret_cast<unsigned *>(d_dev.p),
        reinterpret_cast<unsigned *>(d_dev.p + 1), d_dev.p + 3, d_dev.p + 2,
    };

    ScopedStream st;
    // 1. Boundary & alignment validation on moe_cpu_post / moe_cpu_wait.
    auto expect_invalid = [](auto && fn) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument &) { threw = true; }
        CHK(threw);
    };
    expect_invalid([&] { tqllm_cuda::moe_cpu_post(d_ids.p, 64, 10, 11, d_slot.p, 0, d_x.p, H, lk, st.s); });
    expect_invalid([&] { tqllm_cuda::moe_cpu_post(d_ids.p, 65, 10, 10, d_slot.p, 0, d_x.p, H, lk, st.s); });
    expect_invalid([&] { tqllm_cuda::moe_cpu_post(d_ids.p, 64, 11, 11, d_slot.p, 0, d_x.p, H, lk, st.s); });
    expect_invalid([&] { tqllm_cuda::moe_cpu_post(d_ids.p, 1, 641, 641, d_slot.p, 0, d_x.p, H, lk, st.s); });
    expect_invalid([&] { tqllm_cuda::moe_cpu_post(d_ids.p, 1, 1, 1, d_slot.p, 0, d_x.p, 12, lk, st.s); });
    expect_invalid([&] { tqllm_cuda::moe_cpu_post(d_ids.p, 1, 1, 1, d_slot.p, 0, d_x.p + 1, H, lk, st.s); });
    {
        auto bad_lk = lk;
        bad_lk.x = lk.x + 1;
        expect_invalid([&] { tqllm_cuda::moe_cpu_post(d_ids.p, 1, 1, 1, d_slot.p, 0, d_x.p, H, bad_lk, st.s); });
        bad_lk = lk;
        bad_lk.out = lk.out + 1;
        expect_invalid([&] { tqllm_cuda::moe_cpu_wait(bad_lk, d_out.p, H, st.s); });
    }
    expect_invalid([&] { tqllm_cuda::moe_cpu_wait(lk, d_out.p, 12, st.s); });
    expect_invalid([&] { tqllm_cuda::moe_cpu_wait(lk, d_out.p + 1, H, st.s); });

    // Exact 640-row boundary (n=64, k=10, kv=10, all GPU-only so zero CPU work) must succeed.
    {
        DevBuf<int> d_ids640(640);
        d_ids640.put(std::vector<int>(640, 1));
        ck(cudaDeviceSynchronize());
        tqllm_cuda::moe_cpu_post(d_ids640.p, 64, 10, 10, d_slot.p, 0, d_x.p, H, lk, st.s);
        tqllm_cuda::moe_cpu_wait(lk, d_out.p, H, st.s);
        ck(cudaStreamSynchronize(st.s));
    }

    auto reference = [&](int l, int e_slot, int t, const std::vector<__half> & xv, std::vector<uint16_t> & y) {
        const auto & w = lw[size_t(l)];
        std::vector<float> xf(H), g(F), u(F), a(F), o(H);
        for (int j = 0; j < H; ++j) xf[size_t(j)] = __half2float(xv[size_t(t) * H + j]);
        tqllm::cpu::Xq xq, aq;
        tqllm::cpu::quantize_x(xf.data(), H, xq);
        const int64_t rg = tqllm::cpu::kq_row_bytes(12u, H), rd = tqllm::cpu::kq_row_bytes(w.td, F);
        tqllm::cpu::kq_matvec(12u, w.g.data() + int64_t(e_slot) * F * rg, H, xq, 0, F, g.data());
        tqllm::cpu::kq_matvec(12u, w.u.data() + int64_t(e_slot) * F * rg, H, xq, 0, F, u.data());
        for (int j = 0; j < F; ++j) {
            const float gv = bfr(g[size_t(j)]), uv = bfr(u[size_t(j)]);
            a[size_t(j)] = bfr(gv / (1.f + std::exp(-gv)) * uv);
        }
        tqllm::cpu::quantize_x(a.data(), F, aq);
        tqllm::cpu::kq_matvec(w.td, w.d.data() + int64_t(e_slot) * H * rd, F, aq, 0, H, o.data());
        y.resize(static_cast<size_t>(H));
        for (int j = 0; j < H; ++j) y[size_t(j)] = f2bf(o[size_t(j)]);
    };

    const uint16_t sentinel = 0x7FC1u;
    const __nv_bfloat16 sentinel_bf = __ushort_as_bfloat16(sentinel);
    std::vector<uint16_t> ref_row;

    // 2. Exact bit-for-bit BF16 row parity across layers (kv=K and padded kv=K+1) + sentinel preservation.
    for (int kv : {K, K + 1}) {
        const size_t n_elems = size_t(N) * size_t(kv) * size_t(H);
        const std::vector<__nv_bfloat16> fill(n_elems, sentinel_bf);
        for (int l = 0; l < layers; ++l) {
            d_out.put(fill);
            ck(cudaStreamSynchronize(cudaStreamPerThread));
            tqllm_cuda::moe_cpu_post(d_ids.p, N, K, kv, d_slot.p, l, d_x.p, H, lk, st.s);
            tqllm_cuda::moe_cpu_wait(lk, d_out.p, H, st.s);
            ck(cudaStreamSynchronize(st.s));
            const auto got_bf = d_out.get(n_elems);
            for (int t = 0; t < N; ++t) {
                for (int j = 0; j < kv; ++j) {
                    const __nv_bfloat16 * row = got_bf.data() + size_t(t * kv + j) * size_t(H);
                    const int e = (j < K) ? ids[size_t(t * K + j)] : -1;
                    if (e < 0 || slot[size_t(e)] < 0) {
                        for (int d = 0; d < H; ++d) CHK(__bfloat16_as_ushort(row[d]) == sentinel);
                    } else {
                        reference(l, slot[size_t(e)], t, x_a, ref_row);
                        CHK(std::memcmp(row, ref_row.data(), size_t(H) * sizeof(__nv_bfloat16)) == 0);
                    }
                }
            }
        }
    }

    // 3. Zero-CPU-assignment fast path (want == 0) leaves all output rows untouched.
    {
        const size_t n_elems = size_t(N * K * H);
        const std::vector<__nv_bfloat16> fill(n_elems, sentinel_bf);
        d_out.put(fill);
        ck(cudaStreamSynchronize(cudaStreamPerThread));
        tqllm_cuda::moe_cpu_post(d_nocpu_ids.p, N, K, K, d_slot.p, 0, d_x.p, H, lk, st.s);
        tqllm_cuda::moe_cpu_wait(lk, d_out.p, H, st.s);
        ck(cudaStreamSynchronize(st.s));
        const auto got_bf = d_out.get(n_elems);
        for (size_t i = 0; i < n_elems; ++i) CHK(__bfloat16_as_ushort(got_bf[i]) == sentinel);
    }

    // 4. Residency stats [4] contract + canary[4] boundary + resident remap skipping CPU row.
    {
        remap[0] = 0;  // mark expert 0 (cold_slot 0) resident in VRAM -> skipped by CPU mailbox
        DevBuf<int> d_cold(cold_slot.size()), d_remap(remap.size()), d_log(ids.size());
        constexpr unsigned long long kCanary = 0xDEADBEEF12345678ull;
        DevBuf<unsigned long long> d_stats(5);
        d_cold.put(cold_slot); d_remap.put(remap); d_stats.put({0ull, 0ull, 0ull, 0ull, kCanary});
        const size_t n_elems = size_t(N * K * H);
        const std::vector<__nv_bfloat16> fill(n_elems, sentinel_bf);
        d_out.put(fill);
        ck(cudaStreamSynchronize(cudaStreamPerThread));
        tqllm_cuda::MoeResLink rl{d_cold.p, d_remap.p, d_log.p, d_stats.p};
        tqllm_cuda::moe_cpu_post(d_ids.p, N, K, K, d_slot.p, 0, d_x.p, H, lk, st.s, rl);
        tqllm_cuda::moe_cpu_wait(lk, d_out.p, H, st.s);
        ck(cudaStreamSynchronize(st.s));
        const auto stats = d_stats.get(5);
        const auto log_got = d_log.get(ids.size());
        unsigned long long exp_cpu = 0, exp_res = 0;
        for (int e : ids) {
            if (e == 0) ++exp_res;
            else if (slot[size_t(e)] >= 0) ++exp_cpu;
        }
        CHK(stats[0] == 1ull && stats[1] == exp_cpu && stats[2] == exp_res &&
            stats[3] == static_cast<unsigned long long>(N * K) && stats[4] == kCanary);
        CHK(log_got == ids);
        const auto got_bf = d_out.get(n_elems);
        for (int d = 0; d < H; ++d) CHK(__bfloat16_as_ushort(got_bf[size_t(d)]) == sentinel);  // assignment 0 is remapped expert 0
    }

    // 5. Captured HIP graph of 8 alternating-layer mailbox jobs, replayed 8 times with alternating inputs x_a / x_b.
    {
        constexpr int kJobs = 8;
        const size_t n_elems = size_t(N * K * H);
        std::vector<std::unique_ptr<DevBuf<__nv_bfloat16>>> g_outs;
        g_outs.reserve(kJobs);
        for (int j = 0; j < kJobs; ++j) g_outs.push_back(std::make_unique<DevBuf<__nv_bfloat16>>(n_elems));

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        struct GraphGuard {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t e = nullptr;
            ~GraphGuard() {
                if (e) (void) cudaGraphExecDestroy(e);
                if (g) (void) cudaGraphDestroy(g);
            }
        } gg;
        ck(cudaStreamBeginCapture(st.s, cudaStreamCaptureModeThreadLocal), "begin mailbox graph");
        for (int j = 0; j < kJobs; ++j) {
            tqllm_cuda::moe_cpu_post(d_ids.p, N, K, K, d_slot.p, j & 1, d_x.p, H, lk, st.s);
            tqllm_cuda::moe_cpu_wait(lk, g_outs[size_t(j)]->p, H, st.s);
        }
        ck(cudaStreamEndCapture(st.s, &gr), "end mailbox graph");
        gg.g = gr;
        ck(cudaGraphInstantiate(&ge, gr, 0), "instantiate mailbox graph");
        gg.e = ge;

        for (int rep = 0; rep < 8; ++rep) {
            const auto & xv = (rep & 1) ? x_b : x_a;
            d_x.put(xv);
            ck(cudaStreamSynchronize(cudaStreamPerThread));
            ck(cudaGraphLaunch(ge, st.s), "launch mailbox graph");
            ck(cudaStreamSynchronize(st.s), "sync mailbox graph");
            for (int j : {0, kJobs - 1}) {
                const auto got_bf = g_outs[size_t(j)]->get(n_elems);
                for (int a = 0; a < N * K; ++a) {
                    const int e = ids[size_t(a)];
                    if (slot[size_t(e)] < 0) continue;
                    reference(j & 1, slot[size_t(e)], a / K, xv, ref_row);
                    CHK(std::memcmp(got_bf.data() + size_t(a) * size_t(H), ref_row.data(),
                                    size_t(H) * sizeof(__nv_bfloat16)) == 0);
                }
            }
        }
    }
    std::fprintf(stderr, "ds41-hip: moe_cpu_post/wait mailbox (bounds, bit-exact BF16, padded kv, stats[4], c==0, graph replay) OK\n");
}

template <int hc, int T>
void check_hc_mixes_case(int iters) {
    constexpr int H = 131, dim = hc * H, n = (2 + hc) * hc;
    constexpr float rms_eps = 0.0625f, eps = 0.01f;
    std::vector<float> h(static_cast<size_t>(T) * dim), raw(static_cast<size_t>(T) * n), scale = {-0.75f, 1.25f, 0.875f}, base(n);
    for (int i = 0; i < n; ++i) base[size_t(i)] = 0.25f * std::cos(float(i));
    for (int i = 0; i < T * n; ++i) raw[size_t(i)] = std::sin(float(i * 3 + 1));
    for (int i = 0; i < T * dim; ++i) h[size_t(i)] = (1 + i / dim) * float(i % 31 - 15) / 32.f;

    DevBuf<float> d_h(h.size()), d_raw(raw.size()), d_sc(scale.size()), d_bs(base.size());
    DevBuf<float> d_pre(static_cast<size_t>(T) * hc), d_post(static_cast<size_t>(T) * hc), d_comb(static_cast<size_t>(T) * hc * hc);
    d_h.put(h); d_raw.put(raw); d_sc.put(scale); d_bs.put(base);
    tqllm_cuda::ds41_hc_mixes(d_h.p, d_raw.p, d_sc.p, d_bs.p, d_pre.p, d_post.p, d_comb.p,
                              hc, H, iters, rms_eps, eps, T, nullptr);
    ck(cudaDeviceSynchronize());

    const auto pre = d_pre.get(size_t(T) * hc);
    const auto post = d_post.get(size_t(T) * hc);
    const auto comb = d_comb.get(size_t(T) * hc * hc);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) {
            const double v = h[size_t(t * dim + i)];
            ss += v * v;
        }
        const double rms = std::sqrt(ss / dim + rms_eps);
        auto logit = [&](int i, int s) { return raw[size_t(t * n + i)] / rms * scale[size_t(s)] + base[size_t(i)]; };
        for (int i = 0; i < hc; ++i) {
            CHK(std::abs(pre[size_t(t * hc + i)] - (1.0 / (1.0 + std::exp(-logit(i, 0))) + eps)) < 1e-6);
            CHK(std::abs(post[size_t(t * hc + i)] - (2.0 / (1.0 + std::exp(-logit(hc + i, 1))))) < 1e-6);
        }
        double cm[hc][hc];
        for (int r = 0; r < hc; ++r)
            for (int c = 0; c < hc; ++c) cm[r][c] = std::exp(logit(2 * hc + r * hc + c, 2));
        for (int pass = 0; pass < 2 * iters; ++pass) {
            for (int i = 0; i < hc; ++i) {
                auto at = [&](int j) -> double & { return (pass & 1) ? cm[j][i] : cm[i][j]; };
                double sum = pass == 0 ? 0.0 : eps;
                for (int j = 0; j < hc; ++j) sum += at(j);
                for (int j = 0; j < hc; ++j) at(j) = at(j) / sum + (pass == 0 ? eps : 0.0);
            }
        }
        for (int i = 0; i < hc * hc; ++i)
            CHK(std::abs(comb[size_t(t * hc * hc + i)] - cm[i / hc][i % hc]) < 1e-6);
    }
}

void test_hc_and_basic_kernels() {
    // Exercises both HC4 fast wave-sync path (kHc4Mask = 0xffffu + double __shfl_sync) and general hc=3 path.
    check_hc_mixes_case<4, 3>(1);
    check_hc_mixes_case<4, 5>(20);
    check_hc_mixes_case<3, 2>(10);

    // Partial-warp FP4 midpoint-to-even + full CKV/IK packed FP4 bit-exact roundtrip.
    {
        constexpr int width = 16;
        std::vector<float> h(width, 0.29296875f);
        h[0] = 1.40625f;
        DevBuf<float> d(width);
        d.put(h);
        tqllm_cuda::ds41_fp4_round(d.p, 1, width, width, true, nullptr);
        ck(cudaDeviceSynchronize());
        const auto got = d.get(width);
        CHK(got[0] == 1.40625f && got[15] == 0.234375f);
    }
    {
        const int D = 512, idx_d = 128, n_rows = 8, dst_row0 = 3, total_rows = dst_row0 + n_rows;
        std::vector<float> h_ckv(size_t(n_rows) * D, 0.0f), h_ik(size_t(n_rows) * idx_d, 0.0f);
        const float grid[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        for (int blk = 0; blk < 126; ++blk) {
            const float sc = decode_e4m3_host(uint32_t(blk + 1));
            for (int j = 0; j < 16; ++j) h_ckv[size_t(blk) * 16 + j] = grid[j] * sc;
        }
        const float ties[16] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f,
                                -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5.0f, -0.0f};
        for (int j = 0; j < 16; ++j) h_ckv[126 * 16 + j] = ties[j];
        h_ckv[127 * 16 + 0] = INFINITY; h_ckv[127 * 16 + 1] = -INFINITY;
        h_ckv[127 * 16 + 2] = 1.0f;     h_ckv[127 * 16 + 3] = -0.0f;
        h_ckv[128 * 16 + 0] = NAN;      h_ckv[128 * 16 + 1] = 2.0f;
        std::mt19937 rng(0x4f4b56u);
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        for (size_t i = 129 * 16; i < h_ckv.size(); ++i) h_ckv[i] = dist(rng);
        for (int b = 0; b < n_rows * (idx_d / 32); ++b) {
            const float sc = (b == 0) ? std::ldexp(1.0f, -126) :
                             (b == 1) ? std::ldexp(1.0f, 126) :
                             (b == 2) ? INFINITY : std::ldexp(1.0f, (b * 9) % 40 - 20);
            for (int j = 0; j < 32; ++j) {
                h_ik[size_t(b) * 32 + j] = (b == 2 && j == 0) ? INFINITY :
                                           (b == 2 && j == 1) ? 1.0f :
                                           (b == 3 && j == 0) ? NAN :
                                           (b == 2 ? -0.0f : grid[j & 15] * sc);
            }
        }
        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);
        CHK(ckv_rb == 288u && ik_rb == 80u);

        DevBuf<float> d_ckv_in(h_ckv.size()), d_ik_in(h_ik.size());
        DevBuf<float> d_ckv_ref(size_t(total_rows) * D), d_ik_ref(size_t(total_rows) * idx_d);
        DevBuf<uint8_t> d_ckv_fp4(size_t(total_rows) * ckv_rb), d_ik_fp4(size_t(total_rows) * ik_rb);
        ck(cudaMemset(d_ckv_fp4.p, 0xa5, size_t(total_rows) * ckv_rb));
        ck(cudaMemset(d_ik_fp4.p, 0xa5, size_t(total_rows) * ik_rb));
        d_ckv_in.put(h_ckv); d_ik_in.put(h_ik);

        tqllm_cuda::ds41_ckv_write_fp4(d_ckv_in.p, d_ik_in.p, d_ckv_fp4.p, d_ik_fp4.p, D, idx_d, dst_row0, n_rows, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ckv_in.p, n_rows, D, 16, true, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ik_in.p, n_rows, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_ckv_write(d_ckv_in.p, d_ik_in.p, d_ckv_ref.p, d_ik_ref.p, D, idx_d, dst_row0, n_rows, nullptr);
        ck(cudaDeviceSynchronize());

        const auto ref_ckv = d_ckv_ref.get(size_t(total_rows) * D);
        const auto ref_ik = d_ik_ref.get(size_t(total_rows) * idx_d);
        const auto got_ckv = d_ckv_fp4.get(size_t(total_rows) * ckv_rb);
        const auto got_ik = d_ik_fp4.get(size_t(total_rows) * ik_rb);
        for (size_t i = 0; i < size_t(dst_row0) * ckv_rb; ++i) CHK(got_ckv[i] == 0xa5);
        for (size_t i = 0; i < size_t(dst_row0) * ik_rb; ++i) CHK(got_ik[i] == 0xa5);
        for (int r = dst_row0; r < total_rows; ++r) {
            const uint8_t * rc = got_ckv.data() + size_t(r) * ckv_rb;
            for (int d = 0; d < D; ++d) {
                const uint32_t nib = (uint32_t(rc[d >> 1]) >> ((d & 1) << 2)) & 0xfu;
                const float dec = decode_e2m1_host(nib) * decode_e4m3_host(rc[(D >> 1) + (d >> 4)]);
                const float exp = ref_ckv[size_t(r) * D + d];
                CHK(std::isnan(exp) ? std::isnan(dec) : fbits(dec) == fbits(exp));
            }
            const uint8_t * ri = got_ik.data() + size_t(r) * ik_rb;
            for (int d = 0; d < idx_d; ++d) {
                const uint32_t nib = (uint32_t(ri[d >> 1]) >> ((d & 1) << 2)) & 0xfu;
                const float dec = decode_e2m1_host(nib) * decode_e8m0_host(ri[(idx_d >> 1) + (d >> 5)]);
                const float exp = ref_ik[size_t(r) * idx_d + d];
                CHK(std::isnan(exp) ? std::isnan(dec) : fbits(dec) == fbits(exp));
            }
        }
    }

    // SqrtSoftplus router sum+epsilon normalization.
    {
        DevBuf<float> d_logits(2), d_w(2);
        DevBuf<int> d_ids(2);
        d_logits.put({-86.f, -86.f});
        tqllm_cuda::moe_common::route_sqrt_softplus(d_logits.p, nullptr, d_ids.p, d_w.p, 2, 2, true, 1.f, nullptr, 1);
        ck(cudaDeviceSynchronize());
        const auto ids = d_ids.get(2);
        const auto w = d_w.get(2);
        const double p = std::sqrt(std::log1p(std::exp(-86.0)));
        const double expected = p / (2.0 * p + 1e-20);
        CHK(ids[0] == 0 && ids[1] == 1 && std::abs(w[0] - expected) < 1e-6 && w[0] == w[1]);
    }
    std::fprintf(stderr, "ds41-hip: hc_mixes (HC4/HC3) + FP4/CKV bit-exact + sqrt_softplus OK\n");
}

enum class IdxCase { Plain, All, Sparse, Source, Ties, NegInfTies };

template <int T, int pos0, int ratio, int stride, int blocks, int K = 512>
void check_indexer_case(IdxCase mode) {
    constexpr int H = 32, D = 128, B = 8, guard = 16, rows = (pos0 + T) / ratio;
    constexpr int max_blocks = (stride + B - 1) / B;
    constexpr float canary = -0x1p100f;
    const bool neg_inf_ties = mode == IdxCase::NegInfTies;
    const bool masked = mode == IdxCase::All || mode == IdxCase::Sparse || neg_inf_ties;
    const bool ties = mode == IdxCase::Ties;

    std::vector<float> hq(static_cast<size_t>(T) * H * D), hw(static_cast<size_t>(T) * H), hk(static_cast<size_t>(rows) * D);
    std::vector<float> pq(static_cast<size_t>(T) * (H + 1) * D, 0.f), pw(static_cast<size_t>(T) * (H + 1), 0.f);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = ties ? 0.f : std::cos(float(i));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = ties ? 0.f : std::sin(float(i + 1)) / 64.f;
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = ties ? 0.f : std::sin(float(i + 7));
    if (neg_inf_ties) {
        std::fill(hq.begin(), hq.end(), 1.f);
        std::fill(hk.begin(), hk.end(), 1.f);
        std::fill(hw.begin(), hw.end(), -INFINITY);
    } else if (ties) {
        hq[H * D - 1] = hw[H - 1] = 1.f;
        for (int k = 1; k < rows; ++k) hk[size_t(k) * D + D - 1] = 1.f;
        hk[2 * D - 1] = INFINITY;
        hk[size_t(rows) * D - 1] = 1.f + 0x1p-23f;
    } else if (mode == IdxCase::All) {
        std::fill_n(hk.begin(), D, 0.f);
        hk[0] = 1.f;
        for (int h = 0; h < H; ++h) hq[size_t(h) * D] = float(h < 3);
        hw[0] = 1.f; hw[1] = 0x1p-24f; hw[2] = -1.f;
    }
    for (int t = 0; t < T; ++t) {
        std::copy_n(hq.data() + size_t(t) * H * D, H * D, pq.data() + size_t(t) * (H + 1) * D);
        std::copy_n(hw.data() + size_t(t) * H, H, pw.data() + size_t(t) * (H + 1));
    }

    auto keep = [&](int t, int b) {
        if (b >= blocks || b * B >= (pos0 + t + 1) / ratio) return false;
        if (neg_inf_ties) return b >= blocks / 2;
        return mode == IdxCase::All || (mode == IdxCase::Sparse && t && (b + t) % 3);
    };
    std::vector<uint8_t> init_mask(static_cast<size_t>(T) * blocks);
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < blocks; ++b) init_mask[size_t(t) * blocks + b] = keep(t, b);

    DevBuf<float> d_q(hq.size()), d_w(hw.size()), d_pq(pq.size()), d_pw(pw.size()), d_k(hk.size());
    d_q.put(hq); d_w.put(hw); d_pq.put(pq); d_pw.put(pw); d_k.put(hk);

    struct Out {
        std::vector<float> scores, maxima;
        std::vector<uint8_t> mask;
        std::vector<int> ids, counts;
    };
    auto run = [&](float * dq, float * dw, int heads) {
        std::vector<float> sc(static_cast<size_t>(T) * stride + 2 * guard, canary);
        std::vector<float> mx(static_cast<size_t>(T) * max_blocks, canary);
        std::vector<int> id(static_cast<size_t>(T) * K, -1), cnt(T, -1);
        DevBuf<float> d_sc(sc.size()), d_mx(mx.size());
        DevBuf<uint8_t> d_mk(init_mask.size());
        DevBuf<int> d_id(id.size()), d_cnt(cnt.size());
        d_sc.put(sc); d_mx.put(mx); d_mk.put(init_mask); d_id.put(id); d_cnt.put(cnt);
        tqllm_cuda::ds41_indexer_select(dq, dw, d_k.p, d_mk.p, d_mk.p, d_id.p, d_cnt.p, d_sc.p + guard,
                                        d_mx.p, heads, D, K, B, 2048, mode == IdxCase::Source, masked,
                                        ratio, pos0, stride, blocks, T, nullptr);
        ck(cudaDeviceSynchronize());
        return Out{d_sc.get(sc.size()), d_mx.get(mx.size()), d_mk.get(init_mask.size()),
                   d_id.get(id.size()), d_cnt.get(cnt.size())};
    };

    const Out b = run(d_pq.p, d_pw.p, H + 1);
    const Out a = run(d_q.p, d_w.p, H);
    CHK(std::memcmp(a.scores.data(), b.scores.data(), a.scores.size() * sizeof(float)) == 0);
    CHK(a.ids == b.ids && a.counts == b.counts && a.mask == b.mask);
    CHK(std::memcmp(a.maxima.data(), b.maxima.data(), a.maxima.size() * sizeof(float)) == 0);
    for (int t = 0; t < T; ++t) {
        const int n = (pos0 + t + 1) / ratio;
        CHK(a.counts[size_t(t)] == std::min(n, K));
        if (mode == IdxCase::Source && n) CHK(a.mask[size_t(t) * blocks + (n - 1) / B] == 1);
        for (int i = 1; i < a.counts[size_t(t)]; ++i)
            CHK(a.ids[size_t(t) * K + i] > a.ids[size_t(t) * K + i - 1]);
        if (ties) {
            for (int i = 0; i < K; ++i)
                CHK(a.ids[size_t(t) * K + i] == (i == K - 1 ? n - 1 : i + 1));
        }
        if (neg_inf_ties) {
            for (int i = 0; i < K; ++i) CHK(a.ids[size_t(t) * K + i] == i);
        }
    }
    for (int i = 0; i < guard; ++i)
        CHK(a.scores[size_t(i)] == canary && a.scores[size_t(guard + T * stride + i)] == canary);
}

void test_indexer_and_mqa_and_dspark() {
    check_indexer_case<2, 1100, 2, 600, 80, 512>(IdxCase::Plain);
    check_indexer_case<2, 1100, 2, 600, 80, 512>(IdxCase::All);
    check_indexer_case<3, 1100, 2, 600, 80, 512>(IdxCase::Sparse);
    check_indexer_case<2, 1100, 2, 600, 80, 512>(IdxCase::Source);
    check_indexer_case<1, 1100, 2, 600, 80, 512>(IdxCase::Ties);
    check_indexer_case<1, 1100, 2, 600, 80, 512>(IdxCase::NegInfTies);

    // MQA sparse attention: wrapped ring + compressed KV (FP32 & FP4 CKV, FP32 & FP16 SWA; SIMT prefill==single bitwise + WMMA parity) + Split-K.
    auto run_mqa = [](int nh, int D, int win, int pos0, int ckv_rows, int max_topk, bool has_ckv,
                      bool ckv_fp4, bool swa_fp16, const std::vector<int> & counts) {
        const int T = int(counts.size());
        const int ring_cap = win + T - 1;
        const size_t n = size_t(T) * nh * D;
        std::vector<float> hq(n), hs(nh), hr(size_t(ring_cap) * D), hc(size_t(ckv_rows) * D);
        std::vector<int> hids(size_t(T) * max_topk);
        for (int h = 0; h < nh; ++h) hs[size_t(h)] = (h == 0) ? -INFINITY : (-0.3f + 0.07f * float(h));
        for (int r = 0; r < ring_cap; ++r)
            for (int d = 0; d < D; ++d) hr[size_t(r) * D + d] = std::sin(float(r * 17 + d * 3)) * 0.25f;
        for (int r = 0; r < ckv_rows; ++r)
            for (int d = 0; d < D; ++d) hc[size_t(r) * D + d] = std::cos(float(r * 13 + d * 5)) * 0.25f;
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < max_topk; ++i) hids[size_t(t) * max_topk + i] = (i * 5 + t * 3) % ckv_rows;
            for (int h = 0; h < nh; ++h)
                for (int d = 0; d < D; ++d)
                    hq[(size_t(t) * nh + h) * D + d] = std::sin(float(t * 29 + h * 11 + d)) * 0.2f;
        }
        DevBuf<float> d_q(n), d_s(nh), d_r_f32(hr.size()), d_c_f32(hc.size()), d_out(n), d_single(n);
        DevBuf<__half> d_r_f16(hr.size());
        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        DevBuf<uint8_t> d_c_fp4(size_t(ckv_rows) * ckv_rb);
        DevBuf<int> d_ids(hids.size()), d_cnt(counts.size());
        d_q.put(hq); d_s.put(hs); d_r_f32.put(hr); d_c_f32.put(hc); d_ids.put(hids); d_cnt.put(counts);

        std::vector<float> ref_r = hr, ref_c = hc;
        if (swa_fp16) {
            std::vector<__half> h_r16(hr.size());
            for (size_t i = 0; i < hr.size(); ++i) { h_r16[i] = __float2half_rn(hr[i]); ref_r[i] = __half2float(h_r16[i]); }
            d_r_f16.put(h_r16);
        }
        if (ckv_fp4) {
            tqllm_cuda::ds41_ckv_write_fp4(d_c_f32.p, nullptr, d_c_fp4.p, nullptr, D, 0, 0, ckv_rows, nullptr);
            tqllm_cuda::ds41_fp4_round(d_c_f32.p, ckv_rows, D, 16, true, nullptr);
            ck(cudaDeviceSynchronize());
            ref_c = d_c_f32.get(hc.size());
        }
        const void * ring_ptr = swa_fp16 ? static_cast<const void *>(d_r_f16.p) : static_cast<const void *>(d_r_f32.p);
        const void * ckv_ptr = has_ckv ? (ckv_fp4 ? static_cast<const void *>(d_c_fp4.p) : static_cast<const void *>(d_c_f32.p)) : nullptr;
        const float scale = 1.f / std::sqrt(float(D));
        tqllm_cuda::ds41_sparse_attn(d_q.p, d_s.p, ring_ptr, ckv_ptr, d_ids.p, d_cnt.p, d_out.p,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr,
                                     nullptr, 0, ckv_fp4, swa_fp16);
        for (int t = 0; t < T; ++t) {
            const size_t off = size_t(t) * nh * D;
            tqllm_cuda::ds41_sparse_attn(d_q.p + off, d_s.p, ring_ptr, ckv_ptr,
                                         d_ids.p + size_t(t) * max_topk, d_cnt.p + t, d_single.p + off,
                                         nh, D, win, ring_cap, pos0 + t, max_topk, scale, has_ckv, 1, nullptr,
                                         nullptr, 0, ckv_fp4, swa_fp16);
        }
        ck(cudaDeviceSynchronize());
        const auto got = d_out.get(n), single = d_single.get(n);
        if (ckv_fp4 && D == 512 && nh >= 16 && T > 1) {
            double max_gs = 0.0;
            for (size_t i = 0; i < n; ++i) update_max_finite(max_gs, double(got[i]), double(single[i]));
            CHK(max_gs < 1e-5);
        } else {
            CHK(std::memcmp(got.data(), single.data(), n * sizeof(float)) == 0);
        }
        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t;
            const int n_swa = std::min(pos + 1, win);
            const int p_start = pos + 1 - n_swa;
            const int n_comp = has_ckv ? std::clamp(counts[size_t(t)], 0, max_topk) : 0;
            for (int h = 0; h < nh; ++h) {
                const float * qh = hq.data() + (size_t(t) * nh + h) * D;
                double m = std::max(double(hs[size_t(h)]), -1e30);
                std::vector<double> scores;
                for (int i = 0; i < n_swa; ++i) {
                    const float * kv = ref_r.data() + size_t((p_start + i) % ring_cap) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                    scores.push_back(dot * scale);
                    m = std::max(m, scores.back());
                }
                for (int i = 0; i < n_comp; ++i) {
                    const float * kv = ref_c.data() + size_t(hids[size_t(t) * max_topk + i]) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                    scores.push_back(dot * scale);
                    m = std::max(m, scores.back());
                }
                double den = std::exp(double(hs[size_t(h)]) - m);
                std::vector<double> w(scores.size());
                for (size_t i = 0; i < scores.size(); ++i) den += (w[i] = std::exp(scores[i] - m));
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_swa; ++i) acc += w[size_t(i)] * ref_r[size_t((p_start + i) % ring_cap) * D + d];
                    for (int i = 0; i < n_comp; ++i)
                        acc += w[size_t(n_swa + i)] * ref_c[size_t(hids[size_t(t) * max_topk + i]) * D + d];
                    const double gv = got[(size_t(t) * nh + h) * D + d];
                    CHK(std::isfinite(gv));
                    max_err = std::max(max_err, std::abs(gv - acc / den));
                }
            }
        }
        CHK(max_err < 1e-5);
    };
    run_mqa(13, 512, 11, 23, 19, 13, true, false, false, {0, 9, 11, 13, 8});
    run_mqa(12, 512, 11, 23, 19, 13, true, true, true, {0, 7, 13, 5});  // nh<16 stays SIMT -> bitwise prefill==single
    run_mqa(16, 512, 11, 23, 19, 13, true, true, true, {0, 7, 13, 5});  // nh>=16 exercises dual-FP16 WMMA
    run_mqa(11, 96, 11, 2, 8, 8, false, false, false, {0, 0, 0, 0});

    // Split-K FlashDecoding (T=1, D=512 & D=96, S=16, -inf & NaN sink).
    for (int D : {512, 96}) {
        for (float sp_sink : {-INFINITY, NAN}) {
            const int nh = 64, win = 256, ring_cap = 300, pos0 = 417, max_topk = 192, n_comp = 160, splits = 16;
            const int ckv_rows = max_topk + 17;
            const float scale = 1.f / std::sqrt(float(D));
            std::vector<float> hq(size_t(nh) * D), hs(nh), hr(size_t(ring_cap) * D), hc(size_t(ckv_rows) * D);
            std::vector<int> hids(max_topk);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.08f * std::sin(0.11f * float(i) + 0.5f);
            for (int h = 0; h < nh; ++h) hs[size_t(h)] = (h == nh - 1) ? sp_sink : (-0.3f + 0.05f * float(h));
            for (size_t i = 0; i < hr.size(); ++i) hr[i] = 0.08f * std::cos(0.07f * float(i) - 0.3f);
            for (size_t i = 0; i < hc.size(); ++i) hc[i] = 0.08f * std::sin(0.13f * float(i) + 1.1f);
            for (int i = 0; i < max_topk; ++i) hids[size_t(i)] = (i * 5 + 3) % ckv_rows;
            DevBuf<float> d_q(hq.size()), d_s(nh), d_r(hr.size()), d_c(hc.size()), d_ref(hq.size()), d_sp(hq.size());
            DevBuf<float> d_scr(size_t(splits) * size_t(nh) * (size_t(D) + 2));
            DevBuf<int> d_ids(max_topk), d_cnt(1);
            d_q.put(hq); d_s.put(hs); d_r.put(hr); d_c.put(hc); d_ids.put(hids); d_cnt.put({n_comp});
            tqllm_cuda::ds41_sparse_attn(d_q.p, d_s.p, d_r.p, d_c.p, d_ids.p, d_cnt.p, d_ref.p,
                                         nh, D, win, ring_cap, pos0, max_topk, scale, true, 1, nullptr);
            tqllm_cuda::ds41_sparse_attn(d_q.p, d_s.p, d_r.p, d_c.p, d_ids.p, d_cnt.p, d_sp.p,
                                         nh, D, win, ring_cap, pos0, max_topk, scale, true, 1, nullptr, d_scr.p, splits);
            ck(cudaDeviceSynchronize());
            const auto ref = d_ref.get(hq.size()), sp = d_sp.get(hq.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                if (int(i / D) == nh - 1 && std::isnan(sp_sink)) {
                    CHK(std::isnan(ref[i]) && std::isnan(sp[i]));
                } else {
                    CHK(std::isfinite(ref[i]) && std::isfinite(sp[i]) && std::abs(ref[i] - sp[i]) < 1e-5f);
                }
            }
        }
    }

    // DSpark argmax tie-breaking + confidence dot + rowscale roundtrip + cublasGemmStridedBatchedEx.
    {
        const int V = 10000;
        std::vector<float> lg(V, -1.0f), add(V, 0.25f);
        lg[3721] = 4.5f; add[3721] = 0.5f;  // tied max = 5.0
        lg[8192] = 4.0f; add[8192] = 1.0f;  // tied max = 5.0 -> lowest index 3721 must win
        DevBuf<float> d_lg(V), d_add(V), d_tv(tqllm_cuda::kDsparkArgmaxBlocks);
        DevBuf<int> d_ti(tqllm_cuda::kDsparkArgmaxBlocks), d_out(1);
        d_lg.put(lg); d_add.put(add);
        tqllm_cuda::ds41_dspark_add_argmax(d_lg.p, d_add.p, V, d_tv.p, d_ti.p, d_out.p, nullptr);
        ck(cudaDeviceSynchronize());
        CHK(d_out.get(1)[0] == 3721);

        const int H = 128, R = 64;
        std::vector<float> cw(H + R), hn(H), mv(R);
        double dot = 0.3;
        for (int i = 0; i < H; ++i) { cw[size_t(i)] = 0.02f * std::sin(float(i)); hn[size_t(i)] = std::cos(float(i)); dot += double(cw[size_t(i)]) * hn[size_t(i)]; }
        for (int i = 0; i < R; ++i) { cw[size_t(H + i)] = 0.03f * std::cos(float(i)); mv[size_t(i)] = std::sin(float(i)); dot += double(cw[size_t(H + i)]) * mv[size_t(i)]; }
        DevBuf<float> d_cw(cw.size()), d_hn(H), d_mv(R), d_prob(1);
        d_cw.put(cw); d_hn.put(hn); d_mv.put(mv);
        tqllm_cuda::ds41_dspark_conf_dot(d_cw.p, d_hn.p, d_mv.p, H, R, d_prob.p, nullptr, 0.3f);
        ck(cudaDeviceSynchronize());
        const double want_p = 1.0 / (1.0 + std::exp(-dot));
        CHK(std::abs(d_prob.get(1)[0] - want_p) < 1e-6);

        // Rowscale roundtrip: row 0 normal range (scale == 1), row 1 > 65504 (dynamic scale prevents FP16 inf).
        const int rs_rows = 2, rs_cols = 64;
        std::vector<float> rx(size_t(rs_rows * rs_cols));
        for (int j = 0; j < rs_cols; ++j) {
            rx[size_t(j)] = 3.5f * std::sin(float(j + 1));
            rx[size_t(rs_cols + j)] = 100000.0f * std::cos(float(j + 1));
        }
        DevBuf<float> d_rx(rx.size()), d_rs(rs_rows), d_ry(rx.size());
        DevBuf<__half> d_rh(rx.size());
        d_rx.put(rx);
        tqllm_cuda::ds41_dspark_f32_to_half_rowscale(d_rx.p, d_rh.p, d_rs.p, rs_rows, rs_cols, nullptr);
        ck(cudaDeviceSynchronize());
        const auto h_rh = d_rh.get(rx.size());
        const auto h_scales = d_rs.get(rs_rows);
        CHK(h_scales[0] == 1.0f && h_scales[1] > 1.0f);
        std::vector<float> h_ry(rx.size());
        for (size_t i = 0; i < rx.size(); ++i) {
            h_ry[i] = __half2float(h_rh[i]);
            CHK(std::isfinite(h_ry[i]));
        }
        d_ry.put(h_ry);
        tqllm_cuda::ds41_dspark_scale_rows(d_ry.p, d_rs.p, rs_rows, rs_cols, nullptr);
        ck(cudaDeviceSynchronize());
        const auto got_ry = d_ry.get(rx.size());
        for (size_t i = 0; i < rx.size(); ++i) {
            CHK(std::isfinite(got_ry[i]));
            const float tol = std::max(5e-3f, std::fabs(rx[i]) * 2e-3f);
            CHK(std::fabs(got_ry[i] - rx[i]) <= tol);
        }

        // Direct cublasGemmStridedBatchedEx FP16->FP32 parity (exercises hipBLAS shim used by non-A8 DS4.1 OA).
        const int batch = 2, bm = 16, bn = 8, bk = 32;
        std::vector<__half> ha(size_t(batch * bm * bk)), hb(size_t(batch * bk * bn));
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = __float2half_rn(0.25f * std::sin(float(i + 1)));
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = __float2half_rn(0.25f * std::cos(float(i + 2)));
        DevBuf<__half> d_ba(ha.size()), d_bb(hb.size());
        DevBuf<float> d_bc(size_t(batch * bm * bn));
        d_ba.put(ha); d_bb.put(hb);
        cublasHandle_t blas = nullptr;
        struct BlasGuard {
            cublasHandle_t h = nullptr;
            ~BlasGuard() { if (h) (void) cublasDestroy(h); }
        } bg;
        CHK(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS && blas != nullptr);
        bg.h = blas;
        const float alpha = 1.0f, beta = 0.0f;
        CHK(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, bm, bn, bk, &alpha,
                                       d_ba.p, CUDA_R_16F, bk, int64_t(bm * bk),
                                       d_bb.p, CUDA_R_16F, bk, int64_t(bk * bn),
                                       &beta, d_bc.p, CUDA_R_32F, bm, int64_t(bm * bn),
                                       batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        ck(cudaDeviceSynchronize());
        const auto got_bc = d_bc.get(size_t(batch * bm * bn));
        for (int g = 0; g < batch; ++g) {
            for (int n = 0; n < bn; ++n) {
                for (int m = 0; m < bm; ++m) {
                    double ref = 0.0;
                    for (int k = 0; k < bk; ++k) {
                        ref += double(__half2float(ha[size_t(g * bm * bk + m * bk + k)])) *
                               double(__half2float(hb[size_t(g * bk * bn + n * bk + k)]));
                    }
                    const float got = got_bc[size_t(g * bm * bn + n * bm + m)];
                    CHK(std::isfinite(got) && std::abs(double(got) - ref) < 2e-3);
                }
            }
        }
    }
    std::fprintf(stderr, "ds41-hip: indexer radix top-k + MQA (FP32/FP4/FP16/Split-K D=512&96) + DSpark + strided-batched GEMM OK\n");
}

void test_ds41_wmma_idx() {
    constexpr int H = 32, ID = 128, B = 8;
    const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(ID, 32);

    // 1. ds41_dequant_ik_fp4_to_f16: normal E8M0 (103..140) + underflow/subnormal (0, 102) + overflow/Inf saturation
    //    (141, 200, 253, 254, 255 matching CUDA idx_clamp_h16) + trailing guard + invalid-arg refusals.
    {
        const int n_rows = 77;
        std::vector<uint8_t> raw(size_t(n_rows) * ik_rb, 0u);
        std::vector<uint16_t> want_h(size_t(n_rows) * ID, 0u);
        static constexpr uint8_t kExps[11] = {0u, 102u, 103u, 113u, 127u, 140u, 141u, 200u, 253u, 254u, 255u};
        for (int r = 0; r < n_rows; ++r) {
            uint8_t * rp = raw.data() + size_t(r) * ik_rb;
            for (int blk = 0; blk < 4; ++blk) {
                const uint8_t eb = kExps[(r + blk) % 11];
                rp[64 + blk] = eb;
                const float sc = decode_e8m0_host(eb);
                for (int j = 0; j < 16; ++j) {
                    const uint32_t c0 = uint32_t((r * 7 + blk * 3 + j) & 15);
                    const uint32_t c1 = uint32_t((r * 5 + blk * 11 + j + 8) & 15);
                    rp[blk * 16 + j] = uint8_t(c0 | (c1 << 4));
                    auto ref_h = [&](uint32_t c) -> uint16_t {
                        const float v = decode_e2m1_host(c) * sc;
                        // Matches CUDA ds41_idx_tc.cu::idx_clamp_h16 = fminf(fmaxf(v, -65504.f), 65504.f).
                        const float cl = std::fmin(std::fmax(v, -65504.f), 65504.f);
                        return hbits(__float2half_rn(cl));
                    };
                    want_h[size_t(r) * ID + size_t(blk * 32 + 2 * j + 0)] = ref_h(c0);
                    want_h[size_t(r) * ID + size_t(blk * 32 + 2 * j + 1)] = ref_h(c1);
                }
            }
        }
        DevBuf<uint8_t> d_ik(raw.size() + 16);
        DevBuf<__half> d_f16(size_t(n_rows) * ID + 8);
        d_ik.put(raw);
        ck(cudaMemset(d_f16.p, 0xff, (size_t(n_rows) * ID + 8) * sizeof(__half)));
        CHK(!tqllm_cuda::ds41_dequant_ik_fp4_to_f16(d_ik.p + 1, d_f16.p, n_rows, ID, nullptr));
        CHK(!tqllm_cuda::ds41_dequant_ik_fp4_to_f16(d_ik.p, d_f16.p + 1, n_rows, ID, nullptr));
        CHK(!tqllm_cuda::ds41_dequant_ik_fp4_to_f16(d_ik.p, d_f16.p, n_rows, 64, nullptr));
        CHK(!tqllm_cuda::ds41_dequant_ik_fp4_to_f16(d_ik.p, d_f16.p, 0, ID, nullptr));
        CHK(tqllm_cuda::ds41_dequant_ik_fp4_to_f16(d_ik.p, d_f16.p, n_rows, ID, nullptr));
        ck(cudaDeviceSynchronize());
        const auto got = d_f16.get(size_t(n_rows) * ID + 8);
        for (size_t i = 0; i < size_t(n_rows) * ID; ++i) {
            CHK(hbits(got[i]) == want_h[i]);
        }
        for (size_t i = size_t(n_rows) * ID; i < got.size(); ++i) {
            CHK(hbits(got[i]) == 0xffffu);
        }
    }

    // 2. ds41_idx_score_tc_fp4: unmasked ik_f16 (T=7), masked ik_f16 across >256 blocks (skip_masked_writes=false/true),
    //    on-the-fly FP4 (T=1 unmasked + T=5 masked skip_w=false/true with d_pos & max_valid_cap > valid_len), + refusals.
    {
        const int T = 9, ratio = 2, pos0 = 4200, rows = (pos0 + T) / ratio;  // 2104 rows -> 263 blocks (> 256)
        const int stride = rows + 24;
        const int max_blk = (rows + B - 1) / B;
        std::vector<float> hq(size_t(T) * H * ID), hw(size_t(T) * H), hk_src(size_t(rows) * ID);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.25f * std::sin(float(i * 13 + 1) * 0.017f);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = (std::cos(float(i * 7 + 3)) - 0.1f) / 64.f;
        for (size_t i = 0; i < hk_src.size(); ++i) hk_src[i] = 0.35f * std::cos(float(i * 11 + 5) * 0.013f);

        DevBuf<float> d_q(hq.size()), d_w(hw.size()), d_k_f32(hk_src.size());
        DevBuf<uint8_t> d_k_fp4(size_t(rows) * ik_rb);
        DevBuf<__half> d_k_f16(size_t(rows) * ID);
        d_q.put(hq); d_w.put(hw); d_k_f32.put(hk_src);
        tqllm_cuda::ds41_fp4_round(d_q.p, T * H, ID, 32, false, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(nullptr, d_k_f32.p, nullptr, d_k_fp4.p, 0, ID, 0, rows, nullptr);
        tqllm_cuda::ds41_fp4_round(d_k_f32.p, rows, ID, 32, false, nullptr);
        CHK(tqllm_cuda::ds41_dequant_ik_fp4_to_f16(d_k_fp4.p, d_k_f16.p, rows, ID, nullptr));
        ck(cudaDeviceSynchronize());
        const auto rq = d_q.get(hq.size());
        const auto rk = d_k_f32.get(hk_src.size());

        auto ref_score = [&](int t, int k) -> double {
            double s = 0.0;
            for (int h = 0; h < H; ++h) {
                double dot = 0.0;
                const float * qp = rq.data() + (size_t(t) * H + h) * ID;
                const float * kp = rk.data() + size_t(k) * ID;
                for (int d = 0; d < ID; ++d) dot += double(qp[d]) * double(kp[d]);
                if (dot > 0.0) s += dot * double(hw[size_t(t) * H + h]);
            }
            return s;
        };

        DevBuf<float> d_sc(size_t(T) * stride);
        // 2a. Unmasked ik_f16 (T=7 exercises partial last 4-token CTA + padded stride + 0xFF sentinel)
        ck(cudaMemset(d_sc.p, 0xff, size_t(T) * stride * sizeof(float)));
        CHK(tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p, d_w.p, d_k_fp4.p, nullptr, d_sc.p,
                                              H, ID, B, false, ratio, pos0, (pos0 + 7) / ratio,
                                              stride, max_blk, 7, nullptr, nullptr, d_k_f16.p, false));
        ck(cudaDeviceSynchronize());
        {
            const auto got = d_sc.get(size_t(7) * stride);
            double md = 0.0;
            for (int t = 0; t < 7; ++t) {
                const int vl = (pos0 + t + 1) / ratio;
                for (int k = 0; k < vl; ++k) CHK(std::isfinite(got[size_t(t) * stride + k]));
                for (int k : {0, 1, 15, 16, 31, 32, 47, 48, 63, 64, 511, vl - 2, vl - 1}) {
                    update_max_finite(md, double(got[size_t(t) * stride + k]), ref_score(t, k));
                }
                for (int k = vl; k < stride; ++k) CHK(fbits(got[size_t(t) * stride + k]) == 0xffffffffu);
            }
            CHK(md < 1e-4);
        }

        // 2b. Masked ik_f16 (T=9, 3 windows: window 0 sparse, window 1 completely empty, window 2 sparse;
        //     multi-128-block-window CTA coverage + full causal tail sentinel check)
        std::vector<uint8_t> h_mask(size_t(T) * max_blk, 0u);
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < max_blk; ++b) {
                if (b >= 128 && b < 256) continue;  // empty middle window
                if (((b * 5 + t * 3) % 19) == 0 || b == max_blk - 1) h_mask[size_t(t) * max_blk + b] = 1u;
            }
        }
        DevBuf<uint8_t> d_mask(h_mask.size());
        d_mask.put(h_mask);
        for (bool skip_w : {false, true}) {
            ck(cudaMemset(d_sc.p, 0xff, size_t(T) * stride * sizeof(float)));
            CHK(tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p, d_w.p, d_k_fp4.p, d_mask.p, d_sc.p,
                                                  H, ID, B, true, ratio, pos0, rows,
                                                  stride, max_blk, T, nullptr, nullptr, d_k_f16.p, skip_w));
            ck(cudaDeviceSynchronize());
            const auto got = d_sc.get(size_t(T) * stride);
            double md = 0.0;
            for (int t = 0; t < T; ++t) {
                const int vl = (pos0 + t + 1) / ratio;
                for (int b = 0; b < max_blk; ++b) {
                    const bool act = h_mask[size_t(t) * max_blk + b] != 0u;
                    const int k0 = b * B;
                    const int k1 = std::min(vl, k0 + B);
                    for (int k = k0; k < k1; ++k) {
                        const float v = got[size_t(t) * stride + k];
                        if (act) {
                            update_max_finite(md, double(v), ref_score(t, k));
                        } else if (skip_w) {
                            CHK(fbits(v) == 0xffffffffu);
                        } else {
                            CHK(std::isinf(v) && v < 0.f);
                        }
                    }
                }
                for (int k = vl; k < stride; ++k) CHK(fbits(got[size_t(t) * stride + k]) == 0xffffffffu);
            }
            CHK(md < 1e-4);
        }

        // 2c. On-the-fly FP4 path (ik_f16 == nullptr): T=1 unmasked + T=5 masked (skip_w=false/true) with d_pos & max_valid > vl
        {
            const int dpos_val = 200;  // actual valid_len = 100..102, much smaller than max_valid = rows (2104)
            DevBuf<int> d_pos(1);
            d_pos.put({dpos_val});
            ck(cudaMemset(d_sc.p, 0xff, size_t(1) * stride * sizeof(float)));
            CHK(tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p, d_w.p, d_k_fp4.p, nullptr, d_sc.p,
                                                  H, ID, B, false, ratio, 0, rows,
                                                  stride, max_blk, 1, nullptr, d_pos.p, nullptr, false));
            ck(cudaDeviceSynchronize());
            {
                const auto got1 = d_sc.get(size_t(stride));
                const int vl = (dpos_val + 1) / ratio;
                double md = 0.0;
                for (int k = 0; k < vl; ++k) update_max_finite(md, double(got1[size_t(k)]), ref_score(0, k));
                for (int k = vl; k < stride; ++k) CHK(fbits(got1[size_t(k)]) == 0xffffffffu);
                CHK(md < 1e-4);
            }
            for (bool skip_w : {false, true}) {
                ck(cudaMemset(d_sc.p, 0xff, size_t(5) * stride * sizeof(float)));
                CHK(tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p, d_w.p, d_k_fp4.p, d_mask.p, d_sc.p,
                                                      H, ID, B, true, ratio, 0, rows,
                                                      stride, max_blk, 5, nullptr, d_pos.p, nullptr, skip_w));
                ck(cudaDeviceSynchronize());
                const auto got = d_sc.get(size_t(5) * stride);
                double md = 0.0;
                for (int t = 0; t < 5; ++t) {
                    const int vl = (dpos_val + t + 1) / ratio;
                    for (int k = 0; k < vl; ++k) {
                        const bool act = h_mask[size_t(t) * max_blk + (k / B)] != 0u;
                        const float v = got[size_t(t) * stride + k];
                        if (act) update_max_finite(md, double(v), ref_score(t, k));
                        else if (skip_w) CHK(fbits(v) == 0xffffffffu);
                        else CHK(std::isinf(v) && v < 0.f);
                    }
                    for (int k = vl; k < stride; ++k) CHK(fbits(got[size_t(t) * stride + k]) == 0xffffffffu);
                }
                CHK(md < 1e-4);
            }
        }

        // 2d. Refusals
        CHK(!tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p, d_w.p, d_k_fp4.p, nullptr, d_sc.p,
                                               16, ID, B, false, ratio, pos0, rows, stride, max_blk, 4, nullptr));
        CHK(!tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p, d_w.p, d_k_fp4.p, nullptr, d_sc.p,
                                               H, 64, B, false, ratio, pos0, rows, stride, max_blk, 4, nullptr));
        CHK(!tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p, d_w.p, d_k_fp4.p, nullptr, d_sc.p,
                                               H, ID, B, true, ratio, pos0, rows, stride, max_blk, 4, nullptr));
        CHK(!tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p, d_w.p, d_k_fp4.p, nullptr, d_sc.p,
                                               H, ID, B, false, 0, pos0, rows, stride, max_blk, 4, nullptr));
        CHK(!tqllm_cuda::ds41_idx_score_tc_fp4(d_q.p + 1, d_w.p, d_k_fp4.p, nullptr, d_sc.p,
                                               H, ID, B, false, ratio, pos0, rows, stride, max_blk, 4, nullptr));
    }
    std::fprintf(stderr, "ds41-hip: WMMA FP16 indexer (dequant IK + unmasked/masked/FP4 + refusals) OK\n");
}

void test_ds41_wmma_mqa() {
    constexpr int D = 512, RD = 64;
    const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);

    // 3. ds41_dequant_ckv_fp4_to_f16 (row0 > 0 incremental offset + E4M3FN subnormals/127)
    {
        const int row0 = 5, n_rows = 19, tot = row0 + n_rows;
        std::vector<uint8_t> raw(size_t(tot) * ckv_rb, 0u);
        for (int r = row0; r < tot; ++r) {
            uint8_t * rp = raw.data() + size_t(r) * ckv_rb;
            for (int b = 0; b < 32; ++b) {
                const uint8_t sc = (r == tot - 1 && b == 31) ? 127u : uint8_t((r * 7 + b * 3) % 127);
                rp[256 + b] = sc;
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c0 = uint32_t((r + b + j) & 15);
                    const uint32_t c1 = uint32_t((r + b + j + 5) & 15);
                    rp[b * 8 + j] = uint8_t(c0 | (c1 << 4));
                }
            }
        }
        DevBuf<uint8_t> d_c(raw.size() + 16);
        DevBuf<__half> d_f16(size_t(tot) * D + 8);
        d_c.put(raw);
        ck(cudaMemset(d_f16.p, 0x5a, (size_t(tot) * D + 8) * sizeof(__half)));
        CHK(!tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(d_c.p + 1, d_f16.p, row0, n_rows, D, nullptr));
        CHK(!tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(d_c.p, d_f16.p + 1, row0, n_rows, D, nullptr));
        CHK(!tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(d_c.p, d_f16.p, -1, n_rows, D, nullptr));
        CHK(!tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(d_c.p, d_f16.p, row0, n_rows, 256, nullptr));
        CHK(tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(d_c.p, d_f16.p, row0, n_rows, D, nullptr));
        ck(cudaDeviceSynchronize());
        const auto got = d_f16.get(size_t(tot) * D + 8);
        for (size_t i = 0; i < size_t(row0) * D; ++i) CHK(hbits(got[i]) == 0x5a5au);
        for (size_t i = size_t(tot) * D; i < got.size(); ++i) CHK(hbits(got[i]) == 0x5a5au);
        for (int r = row0; r < tot; ++r) {
            const uint8_t * rp = raw.data() + size_t(r) * ckv_rb;
            for (int d = 0; d < D; ++d) {
                const uint32_t nib = (uint32_t(rp[d >> 1]) >> ((d & 1) << 2)) & 0xfu;
                const float exp = decode_e2m1_host(nib) * decode_e4m3_host(rp[256 + (d >> 4)]);
                const float gv = __half2float(got[size_t(r) * D + d]);
                if (std::isnan(exp)) CHK(std::isnan(gv));
                else if (std::isinf(exp)) CHK(std::isinf(gv) && std::signbit(gv) == std::signbit(exp));
                else CHK(gv == __half2float(__float2half_rn(exp)));
            }
        }
    }

    // 4. ds41_sparse_attn_mqa_tc (16-head dual-FP16 nh=20 + 32-head fast_fp16 nh=64 with/without ckv_f16),
    //    ds41_sparse_attn_mqa_tc_f16_fp8 (parity vs unfused + rope_tail + fp8_round_to_half),
    //    and ds41_sparse_attn_mqa_tc_split (T=1 & T=4 with d_pos, empty splits, and -Inf/NaN sink).
    {
        const int nh = 64, T = 5, win = 24, ring_cap = 36, pos0 = 40, ckv_rows = 45, max_topk = 29;
        const float scale = 1.f / std::sqrt(float(D));
        const std::vector<int> counts = {0, 17, 29, 9, 21};
        std::vector<float> hq(size_t(T) * nh * D), hs(nh), hr(size_t(ring_cap) * D), hc(size_t(ckv_rows) * D), hfr(RD / 2);
        std::vector<int> hids(size_t(T) * max_topk);
        for (int h = 0; h < nh; ++h) hs[size_t(h)] = (h == 0) ? -INFINITY : (-0.25f + 0.03f * float(h));
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.2f * std::sin(float(i * 7 + 3) * 0.019f);
        for (size_t i = 0; i < hr.size(); ++i) hr[i] = 0.25f * std::cos(float(i * 5 + 1) * 0.017f);
        for (size_t i = 0; i < hc.size(); ++i) hc[i] = 0.25f * std::sin(float(i * 11 + 2) * 0.013f);
        for (int i = 0; i < RD / 2; ++i) hfr[size_t(i)] = std::pow(10000.f, -2.f * float(i) / float(RD));
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < max_topk; ++i) hids[size_t(t) * max_topk + i] = (i * 7 + t * 5) % ckv_rows;

        DevBuf<float> d_q(hq.size()), d_s(nh), d_r32(hr.size()), d_c32(hc.size()), d_fr(hfr.size());
        DevBuf<__half> d_r16(hr.size()), d_cf16(size_t(ckv_rows) * D);
        DevBuf<uint8_t> d_cfp4(size_t(ckv_rows) * ckv_rb);
        DevBuf<int> d_ids(hids.size()), d_cnt(counts.size());
        d_q.put(hq); d_s.put(hs); d_r32.put(hr); d_c32.put(hc); d_fr.put(hfr); d_ids.put(hids); d_cnt.put(counts);
        std::vector<__half> hr16(hr.size());
        for (size_t i = 0; i < hr.size(); ++i) hr16[i] = __float2half_rn(hr[i]);
        d_r16.put(hr16);
        tqllm_cuda::ds41_ckv_write_fp4(d_c32.p, nullptr, d_cfp4.p, nullptr, D, 0, 0, ckv_rows, nullptr);
        CHK(tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(d_cfp4.p, d_cf16.p, 0, ckv_rows, D, nullptr));

        // Independent FP32/FP4 CPU reference oracle for MQA verification
        std::vector<float> ref_r16(hr.size());
        for (size_t i = 0; i < hr.size(); ++i) ref_r16[i] = __half2float(hr16[i]);
        tqllm_cuda::ds41_fp4_round(d_c32.p, ckv_rows, D, 16, true, nullptr);
        ck(cudaDeviceSynchronize());
        const auto ref_c = d_c32.get(hc.size());
        auto cpu_mqa_ref = [&](int r_nh, const std::vector<float> & r_swa) {
            std::vector<float> out(size_t(T) * size_t(r_nh) * D, 0.f);
            for (int t = 0; t < T; ++t) {
                const int pos = pos0 + t;
                const int n_swa = std::min(pos + 1, win);
                const int p_start = pos + 1 - n_swa;
                const int n_comp = std::clamp(counts[size_t(t)], 0, max_topk);
                for (int h = 0; h < r_nh; ++h) {
                    const float * qh = hq.data() + (size_t(t) * r_nh + h) * D;
                    double m = std::max(double(hs[size_t(h)]), -1e30);
                    std::vector<double> scores;
                    scores.reserve(size_t(n_swa + n_comp));
                    for (int i = 0; i < n_swa; ++i) {
                        const float * kv = r_swa.data() + size_t((p_start + i) % ring_cap) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                        scores.push_back(dot * scale);
                        m = std::max(m, scores.back());
                    }
                    for (int i = 0; i < n_comp; ++i) {
                        const float * kv = ref_c.data() + size_t(hids[size_t(t) * max_topk + i]) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                        scores.push_back(dot * scale);
                        m = std::max(m, scores.back());
                    }
                    double den = std::exp(double(hs[size_t(h)]) - m);
                    std::vector<double> w(scores.size());
                    for (size_t i = 0; i < scores.size(); ++i) den += (w[i] = std::exp(scores[i] - m));
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int i = 0; i < n_swa; ++i) acc += w[size_t(i)] * r_swa[size_t((p_start + i) % ring_cap) * D + d];
                        for (int i = 0; i < n_comp; ++i) acc += w[size_t(n_swa + i)] * ref_c[size_t(hids[size_t(t) * max_topk + i]) * D + d];
                        out[(size_t(t) * r_nh + h) * D + d] = float(acc / den);
                    }
                }
            }
            return out;
        };

        DevBuf<float> d_out_h16(hq.size()), d_out_h32_fp4(hq.size()), d_out_h32_f16(hq.size());
        DevBuf<float> d_out_dual64(hq.size()), d_unfused(hq.size());
        DevBuf<__half> d_fused_fp4(hq.size()), d_fused_f16(hq.size()), d_ref_half(hq.size());

        // 4a. 16-head dual-FP16 on partial head count nh=20 (BOTH SWA F32 & SWA F16) vs CPU FP64 oracle + trailing sentinel
        for (bool swa16 : {false, true}) {
            ck(cudaMemset(d_out_h16.p, 0xff, hq.size() * sizeof(float)));
            const void * rp = swa16 ? static_cast<const void *>(d_r16.p) : static_cast<const void *>(d_r32.p);
            CHK(tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q.p, d_s.p, rp, d_cfp4.p, d_ids.p, d_cnt.p, d_out_h16.p,
                                                    20, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true, swa16, false));
            ck(cudaDeviceSynchronize());
            const auto o_h16 = d_out_h16.get(hq.size());
            const auto ref20 = cpu_mqa_ref(20, swa16 ? ref_r16 : hr);
            double max_h16_err = 0.0;
            const size_t used20 = size_t(T) * 20u * D;
            for (size_t i = 0; i < used20; ++i) update_max_finite(max_h16_err, double(o_h16[i]), double(ref20[i]));
            CHK(max_h16_err < 1e-4);
            for (size_t i = used20; i < hq.size(); ++i) CHK(fbits(o_h16[i]) == 0xffffffffu);
        }

        // 4b. 32-head fast_fp16 (nh=64) on-the-fly FP4 vs pre-dequantized ckv_f16 AND vs independent dual-FP16 oracle
        ck(cudaMemset(d_out_dual64.p, 0xff, hq.size() * sizeof(float)));
        ck(cudaMemset(d_out_h32_fp4.p, 0xff, hq.size() * sizeof(float)));
        ck(cudaMemset(d_out_h32_f16.p, 0xff, hq.size() * sizeof(float)));
        ck(cudaMemset(d_fused_fp4.p, 0xff, hq.size() * sizeof(__half)));
        ck(cudaMemset(d_fused_f16.p, 0xff, hq.size() * sizeof(__half)));
        CHK(tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q.p, d_s.p, d_r16.p, d_cfp4.p, d_ids.p, d_cnt.p, d_out_dual64.p,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true, true, false));
        CHK(tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q.p, d_s.p, d_r16.p, d_cfp4.p, d_ids.p, d_cnt.p, d_out_h32_fp4.p,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true, true, true, nullptr));
        CHK(tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q.p, d_s.p, d_r16.p, d_cfp4.p, d_ids.p, d_cnt.p, d_out_h32_f16.p,
                                                nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true, true, true, d_cf16.p));
        // Fused Inv-RoPE + Block-32 E4M3FN -> __half (both with and without ckv_f16)
        CHK(tqllm_cuda::ds41_sparse_attn_mqa_tc_f16_fp8(d_q.p, d_s.p, d_r16.p, d_cfp4.p, nullptr, d_ids.p, d_cnt.p,
                                                        d_fused_fp4.p, d_fr.p, nh, D, RD, win, ring_cap, pos0, max_topk,
                                                        scale, true, T, nullptr, true, true));
        CHK(tqllm_cuda::ds41_sparse_attn_mqa_tc_f16_fp8(d_q.p, d_s.p, d_r16.p, d_cfp4.p, d_cf16.p, d_ids.p, d_cnt.p,
                                                        d_fused_f16.p, d_fr.p, nh, D, RD, win, ring_cap, pos0, max_topk,
                                                        scale, true, T, nullptr, true, true));
        // Unfused reference: copy d_out_h32_f16 -> d_unfused, run ds41_rope_tail(inverse=true), then ds41_fp8_round_to_half
        ck(cudaMemcpy(d_unfused.p, d_out_h32_f16.p, hq.size() * sizeof(float), cudaMemcpyDeviceToDevice));
        tqllm_cuda::ds41_rope_tail(d_unfused.p, nh, D, RD, d_fr.p, pos0, 1, true, T, nullptr);
        tqllm_cuda::ds41_fp8_round_to_half(d_unfused.p, d_ref_half.p, T * nh, D, nullptr);
        ck(cudaDeviceSynchronize());

        const auto o_dual64 = d_out_dual64.get(hq.size());
        const auto o_h32_fp4 = d_out_h32_fp4.get(hq.size());
        const auto o_h32_f16 = d_out_h32_f16.get(hq.size());
        const auto f_fp4 = d_fused_fp4.get(hq.size());
        const auto f_f16 = d_fused_f16.get(hq.size());
        const auto ref_h = d_ref_half.get(hq.size());
        CHK(std::memcmp(o_h32_fp4.data(), o_h32_f16.data(), o_h32_fp4.size() * sizeof(float)) == 0);
        CHK(std::memcmp(f_fp4.data(), f_f16.data(), f_fp4.size() * sizeof(__half)) == 0);
        double max_h32_vs_dual = 0.0;
        for (size_t i = 0; i < o_dual64.size(); ++i) update_max_finite(max_h32_vs_dual, double(o_h32_f16[i]), double(o_dual64[i]));
        CHK(max_h32_vs_dual < 5e-3);
        double max_fused_diff = 0.0;
        for (size_t i = 0; i < ref_h.size(); ++i) {
            update_max_finite(max_fused_diff, double(__half2float(f_f16[i])), double(__half2float(ref_h[i])));
        }
        CHK(max_fused_diff < 1e-4);

        // 4c. Split-K FlashDecoding (T=4 SWA F16 & F32, T=8 with d_pos) vs dual-FP16 MQA oracle
        const int sp_win = 140, sp_rcap = 160, sp_pos0 = 150, splits = 8;
        std::vector<float> hr_big32(size_t(sp_rcap) * D);
        std::vector<__half> hr_big16(size_t(sp_rcap) * D);
        for (size_t i = 0; i < hr_big32.size(); ++i) {
            hr_big32[i] = 0.2f * std::cos(float(i * 5 + 3) * 0.011f);
            hr_big16[i] = __float2half_rn(hr_big32[i]);
        }
        DevBuf<float> d_rb32(hr_big32.size());
        DevBuf<__half> d_rb16(hr_big16.size());
        d_rb32.put(hr_big32);
        d_rb16.put(hr_big16);
        DevBuf<int> d_pos(1);
        d_pos.put({sp_pos0});
        // Prepare 8-token query/ids/counts so we also test the upper T=8 Split-K boundary.
        const int sp_T8 = 8;
        std::vector<float> hq8(size_t(sp_T8) * nh * D);
        std::vector<int> hids8(size_t(sp_T8) * max_topk), hcnt8(sp_T8);
        for (size_t i = 0; i < hq8.size(); ++i) hq8[i] = 0.2f * std::sin(float(i * 7 + 3) * 0.019f);
        for (int t = 0; t < sp_T8; ++t) {
            hcnt8[size_t(t)] = counts[size_t(t % T)];
            for (int i = 0; i < max_topk; ++i) hids8[size_t(t) * max_topk + i] = (i * 7 + t * 5) % ckv_rows;
        }
        DevBuf<float> d_q8(hq8.size()), d_scr(size_t(sp_T8) * splits * nh * (D + 2));
        DevBuf<float> d_out_sp(hq8.size()), d_out_tc(hq8.size());
        DevBuf<int> d_ids8(hids8.size()), d_cnt8(hcnt8.size());
        d_q8.put(hq8); d_ids8.put(hids8); d_cnt8.put(hcnt8);

        for (auto [sp_T, swa16] : std::vector<std::pair<int, bool>>{{4, true}, {4, false}, {8, true}}) {
            ck(cudaMemset(d_out_sp.p, 0xff, size_t(sp_T) * nh * D * sizeof(float)));
            const void * rp = swa16 ? static_cast<const void *>(d_rb16.p) : static_cast<const void *>(d_rb32.p);
            // Pass pos0=128 (distinct from *d_pos=150 so test proves d_pos overrides pos0, while max_rows>=128 selects TC Split-K).
            tqllm_cuda::ds41_sparse_attn(d_q8.p, d_s.p, rp, d_cfp4.p, d_ids8.p, d_cnt8.p, d_out_sp.p,
                                         nh, D, sp_win, sp_rcap, 128, max_topk, scale, true, sp_T, nullptr,
                                         d_scr.p, splits, true, swa16, d_pos.p, false);
            CHK(tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q8.p, d_s.p, rp, d_cfp4.p, d_ids8.p, d_cnt8.p, d_out_tc.p,
                                                    nh, D, sp_win, sp_rcap, sp_pos0, max_topk, scale, true, sp_T, nullptr,
                                                    true, swa16, false));
            ck(cudaDeviceSynchronize());
            const auto o_sp = d_out_sp.get(size_t(sp_T) * nh * D);
            const auto o_tc = d_out_tc.get(size_t(sp_T) * nh * D);
            double max_sp_diff = 0.0;
            for (size_t i = 0; i < o_sp.size(); ++i) update_max_finite(max_sp_diff, double(o_sp[i]), double(o_tc[i]));
            CHK(max_sp_diff < 1e-5);
        }

        // 4d. Empty trailing splits (total = 3 < splits = 8) + NaN sink propagation (raw partials + end-to-end reduce)
        {
            std::vector<float> hs_nan = hs;
            hs_nan[nh - 1] = NAN;
            DevBuf<float> d_sn(nh), d_pacc(size_t(splits) * nh * D), d_pmd(size_t(splits) * nh * 2), d_e2e(size_t(nh) * D);
            d_sn.put(hs_nan);
            ck(cudaMemset(d_pacc.p, 0xff, size_t(splits) * nh * D * sizeof(float)));
            ck(cudaMemset(d_pmd.p, 0xff, size_t(splits) * nh * 2 * sizeof(float)));
            d_pos.put({2});  // n_swa = 3, has_ckv = false -> total = 3 < splits = 8 -> splits 3..7 empty
            CHK(tqllm_cuda::ds41_sparse_attn_mqa_tc_split(d_q.p, d_sn.p, d_rb16.p, d_cfp4.p, d_ids.p, d_cnt.p,
                                                          d_pacc.p, d_pmd.p, nh, D, sp_win, sp_rcap, 0, max_topk,
                                                          scale, false, splits, nullptr, true, true, d_pos.p, 1));
            // End-to-end reduce with d_pos=2 (empty splits) + NaN sink via ds41_sparse_attn (pos0=140 keeps max_rows>=128)
            ck(cudaMemset(d_e2e.p, 0x5a, size_t(nh) * D * sizeof(float)));
            tqllm_cuda::ds41_sparse_attn(d_q.p, d_sn.p, d_rb16.p, d_cfp4.p, d_ids.p, d_cnt.p, d_e2e.p,
                                         nh, D, sp_win, sp_rcap, 140, max_topk, scale, false, 1, nullptr,
                                         d_scr.p, splits, true, true, d_pos.p, false);
            ck(cudaDeviceSynchronize());
            const auto pmd = d_pmd.get(size_t(splits) * nh * 2);
            for (int sp = 3; sp < splits; ++sp) {
                for (int h = 0; h < nh; ++h) {
                    CHK(pmd[(size_t(sp) * nh + size_t(h)) * 2 + 0] == -1e30f);
                    CHK(pmd[(size_t(sp) * nh + size_t(h)) * 2 + 1] == 0.0f);
                }
            }
            CHK(std::isnan(pmd[(size_t(0) * nh + (nh - 1)) * 2 + 1]));
            const auto e2e = d_e2e.get(size_t(nh) * D);
            for (int d = 0; d < D; ++d) {
                CHK(std::isfinite(e2e[size_t(d)]));
                CHK(std::isnan(e2e[size_t(nh - 1) * D + size_t(d)]));
            }
        }

        // 4e. Refusals on all 3 MQA launchers (misaligned q+1 / out_h+1, max_topk>512, T==1, split_k==1, Split-K overflow)
        CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q.p + 1, d_s.p, d_r16.p, d_cfp4.p, d_ids.p, d_cnt.p, d_out_h32_fp4.p,
                                                 nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true, true, true));
        CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q.p, d_s.p, d_r16.p, d_cfp4.p, d_ids.p, d_cnt.p, d_out_h32_fp4.p,
                                                 nh, D, win, ring_cap, pos0, 513, scale, true, T, nullptr, true, true, false));
        CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q.p, d_s.p, d_r16.p, d_cfp4.p, d_ids.p, d_cnt.p, d_out_h32_fp4.p,
                                                 nh, D, win, ring_cap, pos0, max_topk, scale, true, 1, nullptr, true, true, false));
        CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc_f16_fp8(d_q.p + 1, d_s.p, d_r16.p, d_cfp4.p, d_cf16.p, d_ids.p, d_cnt.p,
                                                         d_fused_f16.p, d_fr.p, nh, D, RD, win, ring_cap, pos0, max_topk,
                                                         scale, true, T, nullptr, true, true));
        CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc_f16_fp8(d_q.p, d_s.p, d_r16.p, d_cfp4.p, d_cf16.p, d_ids.p, d_cnt.p,
                                                         d_fused_f16.p + 1, d_fr.p, nh, D, RD, win, ring_cap, pos0, max_topk,
                                                         scale, true, T, nullptr, true, true));
        CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc_split(d_q.p + 1, d_s.p, d_rb16.p, d_cfp4.p, d_ids.p, d_cnt.p,
                                                       d_scr.p, d_scr.p, nh, D, sp_win, sp_rcap, 0, max_topk,
                                                       scale, true, splits, nullptr, true, true, d_pos.p, 1));
        CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc_split(d_q.p, d_s.p, d_rb16.p, d_cfp4.p, d_ids.p, d_cnt.p,
                                                       d_scr.p, d_scr.p, nh, D, sp_win, sp_rcap, 0, max_topk,
                                                       scale, true, 1, nullptr, true, true, d_pos.p, 1));
        CHK(!tqllm_cuda::ds41_sparse_attn_mqa_tc_split(d_q.p, d_s.p, d_rb16.p, d_cfp4.p, d_ids.p, d_cnt.p,
                                                       d_scr.p, d_scr.p, nh, D, sp_win, sp_rcap, 0, INT_MAX,
                                                       scale, true, splits, nullptr, true, true, d_pos.p, 1));
    }
    std::fprintf(stderr, "ds41-hip: WMMA FP16 indexer (ik_f16 unmasked/masked/skip + FP4/d_pos) & MQA (dual-FP16/h32/fused-RoPE-FP8/Split-K) OK\n");
}

void test_f32_cpu_ref_parity() {
    using namespace tqllm;
    using ST = tqllm_test::SafetensorEntry;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_test_ds41_hip_ref_" + std::to_string(os::process_id()));
    DirCleanup cleanup{dir};
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    const uint64_t L = 2, H = 64, F = 64, V = 64, qr = 64, og = 2, orank = 64, hc = 4, edim = 32;
    const uint64_t nh = 4, D = 64, rd = 32, E = 4, ih = 4, idim = 32, swa_w = 16, idx_topk = 4, cblk = 4;
    {
        std::ofstream cfg(dir / "config.json");
        cfg << R"({"architectures":["DeepseekV41ForCausalLM"],"vocab_size":)" << V
            << R"(,"hidden_size":)" << H << R"(,"num_hidden_layers":)" << L
            << R"(,"num_attention_heads":)" << nh << R"(,"head_dim":)" << D
            << R"(,"qk_rope_head_dim":)" << rd << R"(,"q_lora_rank":)" << qr
            << R"(,"o_groups":)" << og << R"(,"o_lora_rank":)" << orank
            << R"(,"sliding_window":)" << swa_w << R"(,"max_position_embeddings":1024)"
            << R"(,"rope_theta":10000,"compress_rope_theta":100000,"rms_norm_eps":1e-6)"
            << R"(,"hc_mult":)" << hc << R"(,"hc_sinkhorn_iters":10,"hc_eps":1e-6)"
            << R"(,"n_routed_experts":)" << E << R"(,"num_experts_per_tok":2,"n_shared_experts":1)"
            << R"(,"moe_intermediate_size":)" << F << R"(,"routed_scaling_factor":1.0,"norm_topk_prob":true,"swiglu_limit":10.0)"
            << R"(,"index_n_heads":)" << ih << R"(,"index_head_dim":)" << idim
            << R"(,"index_topk":)" << idx_topk << R"(,"candidate_block_size":)" << cblk
            << R"(,"candidate_topk_blocks":4,"candidate_source_layer_id":0)"
            << R"(,"compress_ratios":[2,0],"kv_source_layer_ids":[0],"index_source_layer_ids":[0])"
            << R"(,"engram_layer_ids":[1],"engram_max_ngram_size":3,"engram_n_heads":2,"engram_head_dim":)" << edim
            << R"(,"engram_pad_token_id":2,"engram_vocab_size":16,"bos_token_id":0,"eos_token_id":1,"pad_token_id":2})";
        std::string vocab = R"({"a":3,"b":4)";
        for (uint64_t i = 5; i < V; ++i) vocab += ",\"t" + std::to_string(i) + "\":" + std::to_string(i);
        vocab += "}";
        std::ofstream(dir / "tokenizer.json") << R"({"model":{"vocab":)" << vocab
            << R"(,"merges":["a b"]},"added_tokens":[{"id":0,"content":"<bos>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<pad>","special":true}]})";
        std::ofstream(dir / "tokenizer_config.json") << R"({"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>"})";
    }
    std::map<std::string, ST> ts;
    ts["embed.weight"] = {"F32", {V, H}, tqllm_test::f32_rand_bytes(V * H, 11, 0.25f)};
    ts["norm.weight"] = {"F32", {H}, tqllm_test::f32_rand_bytes(H, 12, 0.05f, 1.0f)};
    ts["head.weight"] = {"F32", {V, H}, tqllm_test::f32_rand_bytes(V * H, 13, 0.15f)};
    for (uint64_t l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const uint32_t s0 = uint32_t(100 + l * 100);
        ts[p + "attn_norm.weight"] = {"F32", {H}, tqllm_test::f32_rand_bytes(H, s0 + 1, 0.05f, 1.0f)};
        ts[p + "ffn_norm.weight"] = {"F32", {H}, tqllm_test::f32_rand_bytes(H, s0 + 2, 0.05f, 1.0f)};
        ts[p + "attn.wq_a.weight"] = {"F32", {qr, H}, tqllm_test::f32_rand_bytes(qr * H, s0 + 3, 0.12f)};
        ts[p + "attn.q_norm.weight"] = {"F32", {qr}, tqllm_test::f32_rand_bytes(qr, s0 + 4, 0.05f, 1.0f)};
        ts[p + "attn.wq_b.weight"] = {"F32", {nh * D, qr}, tqllm_test::f32_rand_bytes(nh * D * qr, s0 + 5, 0.12f)};
        ts[p + "attn.wkv.weight"] = {"F32", {D, H}, tqllm_test::f32_rand_bytes(D * H, s0 + 6, 0.12f)};
        ts[p + "attn.kv_norm.weight"] = {"F32", {D}, tqllm_test::f32_rand_bytes(D, s0 + 7, 0.05f, 1.0f)};
        ts[p + "attn.attn_sink"] = {"F32", {nh}, tqllm_test::f32_rand_bytes(nh, s0 + 8, 0.1f)};
        ts[p + "attn.wo_a.weight"] = {"F32", {og * orank, (nh * D) / og}, tqllm_test::f32_rand_bytes(og * orank * (nh * D) / og, s0 + 9, 0.12f)};
        ts[p + "attn.wo_b.weight"] = {"F32", {H, og * orank}, tqllm_test::f32_rand_bytes(H * og * orank, s0 + 10, 0.12f)};
        for (const char * k : {"attn", "ffn"}) {
            const uint64_t mix = (2 + hc) * hc;
            const uint32_t ks = s0 + (std::strcmp(k, "attn") == 0 ? 15u : 20u);
            ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, tqllm_test::f32_rand_bytes(mix * hc * H, ks, 0.02f)};
            ts[p + "hc_" + k + "_base"] = {"F32", {mix}, tqllm_test::f32_rand_bytes(mix, ks + 1, 0.05f)};
            ts[p + "hc_" + k + "_scale"] = {"F32", {3}, tqllm_test::f32_rand_bytes(3, ks + 2, 0.02f, 0.1f)};
        }
        if (l == 0) {
            ts[p + "attn.compressor.wkv.weight"] = {"F32", {D, H}, tqllm_test::f32_rand_bytes(D * H, s0 + 25, 0.12f)};
            ts[p + "attn.compressor.wgate.weight"] = {"F32", {D, H}, tqllm_test::f32_rand_bytes(D * H, s0 + 26, 0.12f)};
            ts[p + "attn.compressor.norm.weight"] = {"F32", {D}, tqllm_test::f32_rand_bytes(D, s0 + 27, 0.05f, 1.0f)};
            ts[p + "attn.indexer.wk.weight"] = {"F32", {idim, D}, tqllm_test::f32_rand_bytes(idim * D, s0 + 28, 0.12f)};
            ts[p + "attn.indexer.k_norm.weight"] = {"F32", {idim}, tqllm_test::f32_rand_bytes(idim, s0 + 29, 0.05f, 1.0f)};
            ts[p + "attn.indexer.wq_b.weight"] = {"F32", {ih * idim, qr}, tqllm_test::f32_rand_bytes(ih * idim * qr, s0 + 30, 0.12f)};
            ts[p + "attn.indexer.weights_proj.weight"] = {"F32", {ih, H}, tqllm_test::f32_rand_bytes(ih * H, s0 + 31, 0.12f)};
        }
        if (l == 1) {
            ts[p + "engram.wkv.weight"] = {"F32", {H * (hc + 1), 4 * edim}, tqllm_test::f32_rand_bytes(H * (hc + 1) * 4 * edim, s0 + 36, 0.12f)};
            ts[p + "engram.k_weight"] = {"F32", {hc, H}, tqllm_test::f32_rand_bytes(hc * H, s0 + 37, 0.2f)};
            ts[p + "engram.q_weight"] = {"F32", {hc, H}, tqllm_test::f32_rand_bytes(hc * H, s0 + 38, 0.2f)};
        }
        ts[p + "ffn.gate.weight"] = {"F32", {E, H}, tqllm_test::f32_rand_bytes(E * H, s0 + 40, 0.15f)};
        ts[p + "ffn.gate.bias"] = {"F32", {E}, tqllm_test::f32_rand_bytes(E, s0 + 41, 0.05f)};
        ts[p + "ffn.shared_experts.w1.weight"] = {"F32", {F, H}, tqllm_test::f32_rand_bytes(F * H, s0 + 42, 0.12f)};
        ts[p + "ffn.shared_experts.w3.weight"] = {"F32", {F, H}, tqllm_test::f32_rand_bytes(F * H, s0 + 43, 0.12f)};
        ts[p + "ffn.shared_experts.w2.weight"] = {"F32", {H, F}, tqllm_test::f32_rand_bytes(H * F, s0 + 44, 0.12f)};
        for (uint64_t e = 0; e < E; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            ts[ep + "w1.weight"] = {"F32", {F, H}, tqllm_test::f32_rand_bytes(F * H, s0 + 50 + uint32_t(e * 3), 0.12f)};
            ts[ep + "w3.weight"] = {"F32", {F, H}, tqllm_test::f32_rand_bytes(F * H, s0 + 51 + uint32_t(e * 3), 0.12f)};
            ts[ep + "w2.weight"] = {"F32", {H, F}, tqllm_test::f32_rand_bytes(H * F, s0 + 52 + uint32_t(e * 3), 0.12f)};
        }
    }
    tqllm_test::write_safetensors(dir / "model.safetensors", ts);
    {
        const uint64_t erows = 17 + 19 + 23 + 29;
        std::mt19937 erng(9001);
        std::uniform_int_distribution<int> e4(0, 120);
        std::vector<char> eq(size_t(erows * edim)), es(size_t(erows * (edim / 32u)), char(125));
        for (char & c : eq) c = char(uint8_t(e4(erng)));
        std::map<std::string, ST> ets;
        ets["layers.1.engram.embed.weight"] = {"F8_E4M3", {erows, edim}, std::move(eq)};
        ets["layers.1.engram.embed.scale"] = {"U8", {erows, edim / 32u}, std::move(es)};
        tqllm_test::write_safetensors(dir / "ngram_embedding.safetensors", ets);
    }

    const GgufFile g = gguf_open(dir.string());
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
    std::vector<uint32_t> prompt(24);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 5 + 3) % V);
    std::vector<int32_t> prompt_i32(prompt.begin(), prompt.end());

    Ds41CpuRef cpu_ref(g, cfg, Ds41ActQuant::Reference);
    const auto ref_seq = cpu_ref.forward_sequence(prompt_i32);
    const float * ref_last = ref_seq.data() + (prompt.size() - 1) * size_t(V);
    const uint32_t ref_tok = uint32_t(std::max_element(ref_last, ref_last + V) - ref_last);

    auto eng = make_ds41_engine(g, cfg, 256u, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
    eng->set_ignore_eos(true);
    eng->spec_begin(prompt, 1, -1);
    std::vector<float> got_lg;
    CHK(eng->first_logits(got_lg) && got_lg.size() == V);
    const auto got_one = eng->spec_finish(nullptr);
    double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0;
    for (size_t i = 0; i < V; ++i) {
        CHK(std::isfinite(got_lg[i]));
        dot += double(got_lg[i]) * ref_last[i];
        na += double(got_lg[i]) * got_lg[i];
        nb += double(ref_last[i]) * ref_last[i];
        max_diff = std::max(max_diff, std::abs(double(got_lg[i]) - ref_last[i]));
    }
    const double cos_ref = dot / std::sqrt(na * nb);
    CHK(cos_ref > 0.9995 && max_diff < 5e-3 && got_one.size() == 1 && got_one[0] == ref_tok);

    // Verify incremental decode matches Ds41CpuRef across the prompt + 6 generated steps.
    auto eng_inc = make_ds41_engine(g, cfg, 256u, {0, uint32_t(cfg.n_layer)}, {}, 0, true, 0, nullptr, false);
    eng_inc->set_ignore_eos(true);
    uint32_t cur = 0;
    for (size_t i = 0; i < prompt.size(); ++i) {
        cur = eng_inc->step(prompt[i], uint32_t(i), i + 1 == prompt.size(), nullptr);
    }
    CHK(cur == ref_tok);
    std::vector<int32_t> full_i32 = prompt_i32;
    std::vector<uint32_t> gen_toks = {cur};
    for (int s = 0; s < 5; ++s) {
        full_i32.push_back(int32_t(cur));
        cur = eng_inc->step(cur, uint32_t(prompt.size()) + uint32_t(s), true, nullptr);
        gen_toks.push_back(cur);
    }
    const auto ref_ext = cpu_ref.forward_sequence(full_i32);
    for (size_t s = 0; s < gen_toks.size(); ++s) {
        const float * row = ref_ext.data() + (prompt.size() - 1u + s) * size_t(V);
        const uint32_t want = uint32_t(std::max_element(row, row + V) - row);
        CHK(gen_toks[s] == want);
    }
    std::fprintf(stderr, "ds41-hip: end-to-end F32+Engram Ds41CpuRef parity OK (cos=%.6f max_diff=%.5f, 6 inc steps exact)\n",
                 cos_ref, max_diff);
}

void test_fitq2_end_to_end_parity() {
    using namespace tqllm;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_test_ds41_hip_" + std::to_string(os::process_id()));
    DirCleanup cleanup{dir};

    const std::string fdir = tqllm_test::write_synth_fitq2_target_folder(
        dir.string(), /*graph_eligible=*/false, /*experts_override=*/8, "fitq2", /*with_dspark=*/true);
    const EngineEntry * reg_ent = find_engine(fdir);
    CHK(reg_ent != nullptr && reg_ent->name == "deepseek41");
    const GgufFile g = gguf_open(fdir);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);

    const uint32_t ctx = 512, V = uint32_t(cfg.vocab);
    const LayerRange full{0, uint32_t(cfg.n_layer)};
    std::vector<uint32_t> short_p(20), long_p(140);
    for (size_t i = 0; i < short_p.size(); ++i) short_p[i] = uint32_t((i * 5 + 3) % V);
    for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = uint32_t((i * 7 + (i / 13) * 3 + 3) % V);

    // 1. FITQ2 A8 workspace invariants + prefill vs incremental decode parity + verify(4) + commit(2).
    auto eng_chunk = make_ds41_engine(g, cfg, ctx, full, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
    auto & dsc = static_cast<Ds41Cuda &>(*eng_chunk);
    CHK(dsc.a8_dense_ws != nullptr && dsc.a8_shared_act_buf != nullptr && dsc.a8_exp_fmt != nullptr);
    CHK(dsc.moe_a8_in_desc.size() == size_t(cfg.n_layer) && dsc.moe_a8_in_desc[0].meta != nullptr);
    CHK(dsc.i8_gemm == nullptr && dsc.head.mat.fmt && dsc.head.mat.fmt->has_a8());
    ds41_set_prefill_window(*eng_chunk, 0);
    eng_chunk->set_ignore_eos(true);

    eng_chunk->spec_begin(short_p, 1, -1);
    std::vector<float> got_short_lg;
    CHK(eng_chunk->first_logits(got_short_lg) && got_short_lg.size() == V);
    const auto short_one = eng_chunk->spec_finish(nullptr);
    CHK(short_one.size() == 1);
    const uint32_t tok_after_short = short_one[0];

    std::vector<uint32_t> step_toks;
    {
        auto eng_seq = make_ds41_engine(g, cfg, ctx, full, {}, 0, true, 0, nullptr, false);
        eng_seq->set_ignore_eos(true);
        for (size_t i = 0; i < short_p.size(); ++i) {
            const uint32_t t = eng_seq->step(short_p[i], uint32_t(i), i + 1 == short_p.size(), nullptr);
            if (i + 1 == short_p.size()) CHK(t == tok_after_short);
        }
        uint32_t cur = tok_after_short;
        for (int i = 0; i < 6; ++i) {
            cur = eng_seq->step(cur, uint32_t(short_p.size()) + uint32_t(i), true, nullptr);
            step_toks.push_back(cur);
        }
    }
    {
        auto eng_ver = make_ds41_engine(g, cfg, ctx, full, {}, 0, true, 0, nullptr, false);
        eng_ver->set_ignore_eos(true);
        CHK(eng_ver->prefill_state(short_p, 0));
        const uint32_t v_in[4] = {tok_after_short, step_toks[0], step_toks[1], step_toks[2]};
        uint32_t v_out[4] = {};
        eng_ver->verify(v_in, 4, uint32_t(short_p.size()), v_out);
        for (int i = 0; i < 4; ++i) CHK(v_out[i] == step_toks[size_t(i)]);
        eng_ver->commit(2);
        CHK(eng_ver->step(step_toks[1], uint32_t(short_p.size()) + 2u, true, nullptr) == step_toks[2]);
        CHK(eng_ver->step(step_toks[2], uint32_t(short_p.size()) + 3u, true, nullptr) == step_toks[3]);
    }

    // 2. Chunked (pf_window=0) vs layer-major (pf_window=128) prefill parity on long prompt.
    const auto tok_short = eng_chunk->generate_spec(short_p, 8, -1, nullptr);
    eng_chunk->spec_abort(0);
    eng_chunk->spec_begin(long_p, 8, -1);
    std::vector<float> lg_chunk, lg_lm;
    CHK(eng_chunk->first_logits(lg_chunk));
    while (eng_chunk->spec_advance()) {}
    const auto tok_long_chunk = eng_chunk->spec_finish(nullptr);

    auto eng_lm = make_ds41_engine(g, cfg, ctx, full, {}, 0, true, 0, nullptr, false);
    ds41_set_prefill_window(*eng_lm, 128);
    CHK(ds41_prefill_window(*eng_lm) == 128);
    eng_lm->set_ignore_eos(true);
    eng_lm->spec_begin(long_p, 8, -1);
    CHK(eng_lm->first_logits(lg_lm));
    while (eng_lm->spec_advance()) {}
    const auto tok_long_lm = eng_lm->spec_finish(nullptr);

    float diff_cl = 0.f;
    for (size_t i = 0; i < V; ++i) {
        CHK(std::isfinite(lg_chunk[i]) && std::isfinite(lg_lm[i]));
        diff_cl = std::max(diff_cl, std::fabs(lg_chunk[i] - lg_lm[i]));
    }
    CHK(diff_cl < 0.05f && tok_long_chunk == tok_long_lm);

    // 3. Bounded partial VRAM bank (evictions) matches full-bank layer-major.
    {
        const auto & gt = g.tensors.at("blk.0.ffn_gate_exps.weight");
        const size_t cap4_budget = size_t(cfg.n_layer) * 4u * 3u * size_t(gt.bytes / gt.ne[2]);
        auto bounded = make_ds41_engine(g, cfg, ctx, full, {}, cap4_budget, true, 0, nullptr, false);
        ds41_set_prefill_window(*bounded, 128);
        CHK(ds41_prefill_window(*bounded) == 128);
        bounded->set_ignore_eos(true);
        bounded->spec_begin(long_p, 8, -1);
        std::vector<float> lg_b;
        CHK(bounded->first_logits(lg_b));
        while (bounded->spec_advance()) {}
        const auto tok_b = bounded->spec_finish(nullptr);
        for (int l = 0; l < cfg.n_layer; ++l) {
            const int cap_l = ds41_bank_capacity(*bounded, l);
            CHK(cap_l >= 4 && cap_l < 8);
        }
        float diff_b = 0.f;
        for (size_t i = 0; i < V; ++i) {
            CHK(std::isfinite(lg_b[i]));
            diff_b = std::max(diff_b, std::fabs(lg_b[i] - lg_lm[i]));
        }
        CHK(diff_b < 1e-4f && tok_b == tok_long_lm);
    }

    // 4. Embedded BF16 DSpark MTP (both GPU BF16 experts and CPU Q8_0 offload via moe_cpu_post/wait) matches baseline.
    for (bool cpu_exp : {false, true}) {
        auto eng_ds = make_ds41_engine(g, cfg, ctx, full, {}, 0, true, 0, nullptr, false,
                                       0, fdir, /*dspark_cpu_experts=*/cpu_exp);
        auto & dse = static_cast<Ds41Cuda &>(*eng_ds);
        CHK(dse.dspark != nullptr && dse.dspark->cpu_experts_enabled() == cpu_exp);
        dse.dspark->set_conf_thresh(0.0f);  // ensure DSpark drafts every step regardless of random confidence weights
        eng_ds->set_ignore_eos(true);
        uint64_t st[5] = {};
        const auto tok_ds = eng_ds->generate_spec(short_p, 8, 4, st);
        CHK(st[0] > 0u && st[1] > 0u && tok_ds == tok_short);
    }

    // 5. Production-shape FITQ 2.0 model (D=512, nh=16, ih=32, idim=128, swa_w=128): exercises WMMA FP16 indexer,
    //    FP4 CKV D=512, WMMA Split-K MQA, HIP per-layer decode/verify graph capture & replay, and prefill/step/verify parity.
    {
        const std::string gdir = tqllm_test::write_synth_fitq2_target_folder(
            dir.string(), /*graph_eligible=*/true, /*experts_override=*/8, "fitq2-prod", /*with_dspark=*/false);
        const GgufFile gg = gguf_open(gdir);
        const Ds41Config gcfg = ds41_parse_config(gg);
        ds41_validate_schema(gg, gcfg);
        const LayerRange gfull{0, uint32_t(gcfg.n_layer)};

        auto eng = make_ds41_engine(gg, gcfg, ctx, gfull, {}, 0, true, 0, nullptr, false);
        eng->set_ignore_eos(true);
        auto & ds = static_cast<Ds41Cuda &>(*eng);
        CHK(ds.can_graph_decode_layer(ds.local[0], 0, int(long_p.size())));
        CHK(ds.can_graph_verify_layer(ds.local[0], 0, int(long_p.size()), 4));
        ds.spec_begin(long_p, 1, 0);
        uint32_t cur = ds.spec_tokens(0).at(0);
        std::vector<uint32_t> seq_toks = {cur};
        for (int s = 0; s < 6; ++s) {
            cur = ds.step(cur, uint32_t(long_p.size()) + uint32_t(s), true, nullptr);
            seq_toks.push_back(cur);
        }
        const auto & dg0 = ds.decode_graphs.at(0);
        CHK(bool(dg0.pre[0]) && bool(dg0.pre[1]) && bool(dg0.moe_hit));

        // Graphed decode must match eager (graphs disabled) decode identically.
        {
            auto eng_e = make_ds41_engine(gg, gcfg, ctx, gfull, {}, 0, true, 0, nullptr, false);
            eng_e->set_ignore_eos(true);
            auto & dse = static_cast<Ds41Cuda &>(*eng_e);
            dse.set_decode_graphs_disabled(true);
            dse.spec_begin(long_p, 1, 0);
            uint32_t ecur = dse.spec_tokens(0).at(0);
            CHK(ecur == seq_toks[0]);
            for (int s = 0; s < 6; ++s) {
                ecur = dse.step(ecur, uint32_t(long_p.size()) + uint32_t(s), true, nullptr);
                CHK(ecur == seq_toks[size_t(s + 1)]);
            }
        }

        auto eng_v = make_ds41_engine(gg, gcfg, ctx, gfull, {}, 0, true, 0, nullptr, false);
        eng_v->set_ignore_eos(true);
        CHK(eng_v->prefill_state(long_p, 0));
        uint32_t v_out[4] = {};
        eng_v->verify(seq_toks.data(), 4, uint32_t(long_p.size()), v_out);
        for (int i = 0; i < 4; ++i) CHK(v_out[i] == seq_toks[size_t(i + 1)]);
        eng_v->commit(2);
        // Second verify(4) at long_p.size()+2 exercises cached verify HIP graph replay with updated d_pos.
        uint32_t v_out2[4] = {};
        eng_v->verify(seq_toks.data() + 2, 4, uint32_t(long_p.size()) + 2u, v_out2);
        for (int i = 0; i < 4; ++i) CHK(v_out2[i] == seq_toks[size_t(i + 3)]);
        eng_v->commit(2);
        CHK(eng_v->step(seq_toks[4], uint32_t(long_p.size()) + 4u, true, nullptr) == seq_toks[5]);
        const auto & dg0_v = static_cast<Ds41Cuda &>(*eng_v).decode_graphs.at(0);
        CHK(bool(dg0_v.verify[2].pre[0]) || bool(dg0_v.verify[2].pre[1]));
        std::fprintf(stderr, "ds41-hip: HIP layer graphs OK (decode pre[0]/pre[1]/moe_hit + verify[4] capture+replay exact vs eager)\n");
    }

    std::fprintf(stderr, "ds41-hip: end-to-end FITQ2+Engram+DSpark(GPU+CPU)+prod-shape(D=512,nh=16) parity OK (chunk-vs-lm=%.5f)\n", diff_cl);
}

void test_cublas_sgemm_tn() {
    cublasHandle_t h = nullptr;
    CHK(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && h != nullptr);
    struct HandleGuard {
        cublasHandle_t h = nullptr;
        ~HandleGuard() { if (h) (void) cublasDestroy(h); }
    } hg{h};

    std::mt19937 rng(0x5EED1234u);
    auto make_vec = [&](size_t n, float amp) {
        std::uniform_real_distribution<float> dist(-amp, amp);
        std::vector<float> v(n);
        for (float & x : v) x = dist(rng);
        return v;
    };
    auto ref_tn = [](int m, int n, int k, float a_sc, const std::vector<float> & a, int lda,
                     const std::vector<float> & b, int ldb, float b_sc, const std::vector<float> & c_in, int ldc) {
        std::vector<float> out = c_in;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                double acc = 0.0;
                for (int p = 0; p < k; ++p)
                    acc += double(a[size_t(i) * size_t(lda) + size_t(p)]) *
                           double(b[size_t(j) * size_t(ldb) + size_t(p)]);
                const size_t idx = size_t(j) * size_t(ldc) + size_t(i);
                out[idx] = (b_sc == 0.f) ? float(double(a_sc) * acc)
                                         : float(double(a_sc) * acc + double(b_sc) * double(c_in[idx]));
            }
        }
        return out;
    };
    auto check_case = [&](int m, int n, int k, int lda, int ldb, int ldc, int a_off, int b_off,
                          float a_sc, float b_sc, bool nan_c, bool alias_ab = false) {
        constexpr float kCanary = -42.5f;
        const auto ha = make_vec(size_t(m) * size_t(lda), 0.15f);
        const auto hb = alias_ab ? ha : make_vec(size_t(n) * size_t(ldb), 0.15f);
        std::vector<float> hc(size_t(n) * size_t(ldc), kCanary);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
                hc[size_t(j) * size_t(ldc) + size_t(i)] =
                    nan_c ? std::numeric_limits<float>::quiet_NaN() : float((i + j) % 7 - 3) * 0.25f;
        DevBuf<float> da{ha.size() + size_t(a_off)}, db{hb.size() + size_t(b_off)}, dc{hc.size()};
        ck(cudaMemcpy(da.p + a_off, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice), "cp a");
        if (!alias_ab) ck(cudaMemcpy(db.p + b_off, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "cp b");
        dc.put(hc);
        const float * pb = alias_ab ? (da.p + a_off) : (db.p + b_off);
        CHK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &a_sc, da.p + a_off, lda, pb, ldb, &b_sc, dc.p, ldc) ==
            CUBLAS_STATUS_SUCCESS);
        ck(cudaStreamSynchronize(cudaStreamPerThread), "sync sgemm");
        const auto ref = ref_tn(m, n, k, a_sc, ha, lda, hb, ldb, b_sc, hc, ldc);
        const auto got = dc.get(ref.size());
        float md = 0.f;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                const size_t idx = size_t(j) * size_t(ldc) + size_t(i);
                CHK(std::isfinite(got[idx]));
                md = std::max(md, std::fabs(got[idx] - ref[idx]));
            }
            for (int i = m; i < ldc; ++i) CHK(got[size_t(j) * size_t(ldc) + size_t(i)] == kCanary);
        }
        CHK(md < 2e-4f);
    };

    // 4x4_w8: DS4.1 hc_fn shape (beta=0 & -0.0f over NaN C, beta!=0), n<=4 with gx*gy>48 + k4<stride (warps 2..7
    // skip p4), and odd m/n/k with k4%stride!=0 + k_tail + ldc canary.
    check_case(24, 39, 2048, 2048, 2048, 24, 0, 0, 1.25f, 0.f, true);
    check_case(24, 39, 2048, 2048, 2048, 24, 0, 0, 1.25f, -0.0f, true);
    check_case(24, 39, 2048, 2048, 2048, 24, 0, 0, 1.25f, -0.5f, false);
    check_case(257, 3, 256, 256, 256, 260, 0, 0, 0.75f, 0.25f, false);
    check_case(25, 5, 263, 264, 264, 29, 0, 0, 0.75f, 0.f, true);

    // 4x8_w4: aligned float4 + k_tail, single-clause vec_ok falsifiers (A+1 only, B+1 only, lda%4!=0 only,
    // ldb%4!=0 only), A==B aliasing (kv_compact A^T A), and k=255 rocBLAS fallback.
    check_case(131, 37, 515, 516, 516, 138, 0, 0, 0.75f, 0.25f, false);
    check_case(131, 37, 515, 516, 516, 138, 1, 0, 0.75f, 0.25f, false);
    check_case(131, 37, 515, 516, 516, 138, 0, 1, 0.75f, 0.25f, false);
    check_case(131, 37, 515, 517, 516, 138, 0, 0, 0.75f, 0.25f, false);
    check_case(131, 37, 515, 516, 517, 138, 0, 0, 0.75f, 0.25f, false);
    check_case(64, 64, 512, 512, 512, 64, 0, 0, 1.f, 0.f, true, true);
    check_case(24, 39, 255, 256, 256, 24, 0, 0, 1.f, 0.f, true);

    // alpha=+/-0.0f with NaN A/B falls back cleanly to hipblasSgemm; sticky HIP error is preserved without consumption.
    for (float a0 : {0.f, -0.0f}) {
        const int m = 24, n = 16, k = 512;
        DevBuf<float> da{size_t(m) * size_t(k)}, db{size_t(n) * size_t(k)}, dc{size_t(m) * size_t(n)};
        da.put(std::vector<float>(size_t(m) * size_t(k), std::numeric_limits<float>::quiet_NaN()));
        db.put(std::vector<float>(size_t(n) * size_t(k), std::numeric_limits<float>::quiet_NaN()));
        dc.put(std::vector<float>(size_t(m) * size_t(n), 3.5f));
        const float b_half = 0.5f;
        CHK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &a0, da.p, k, db.p, k, &b_half, dc.p, m) ==
            CUBLAS_STATUS_SUCCESS);
        ck(cudaStreamSynchronize(cudaStreamPerThread), "sync alpha0");
        for (float v : dc.get(size_t(m) * size_t(n))) CHK(std::isfinite(v) && std::fabs(v - 1.75f) < 1e-6f);
    }
    {
        const int m = 24, n = 16, k = 512;
        DevBuf<float> da{size_t(m) * size_t(k)}, db{size_t(n) * size_t(k)}, dc{size_t(m) * size_t(n)};
        const float one = 1.f, zero = 0.f;
        void * oom_ptr = nullptr;
        CHK(cudaMalloc(&oom_ptr, size_t(1) << 62) == cudaErrorMemoryAllocation);
        CHK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, da.p, k, db.p, k, &zero, dc.p, m) !=
            CUBLAS_STATUS_SUCCESS);
        CHK(cudaGetLastError() == cudaErrorMemoryAllocation);
    }

    // Explicit-stream capture for both 4x4_w8 and 4x8_w4, mutating host alpha/beta after capture, replayed elsewhere.
    {
        ScopedStream cap_s, replay_s;
        CHK(cublasSetStream(h, cap_s.s) == CUBLAS_STATUS_SUCCESS);
        for (auto [m, n, k] : std::vector<std::tuple<int, int, int>>{{24, 39, 512}, {131, 37, 515}}) {
            const auto ha = make_vec(size_t(m) * size_t(k), 0.15f);
            const auto hb = make_vec(size_t(n) * size_t(k), 0.15f);
            const std::vector<float> hc_nan(size_t(m) * size_t(n), std::numeric_limits<float>::quiet_NaN());
            DevBuf<float> da{ha.size()}, db{hb.size()}, dc{hc_nan.size()};
            da.put(ha); db.put(hb);
            float a_sc = 1.25f, b_sc = 0.f;
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gx = nullptr;
            ck(cudaStreamBeginCapture(cap_s.s, cudaStreamCaptureModeThreadLocal), "begin cap");
            CHK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &a_sc, da.p, k, db.p, k, &b_sc, dc.p, m) ==
                CUBLAS_STATUS_SUCCESS);
            ck(cudaStreamEndCapture(cap_s.s, &gr), "end cap");
            CHK(gr != nullptr);
            a_sc = -99.f; b_sc = 77.f;  // Must not affect captured by-value kernel args.
            ck(cudaGraphInstantiate(&gx, gr, 0), "instantiate");
            dc.put(hc_nan);
            ck(cudaGraphLaunch(gx, replay_s.s), "replay");
            ck(cudaStreamSynchronize(replay_s.s), "sync replay");
            const auto ref = ref_tn(m, n, k, 1.25f, ha, k, hb, k, 0.f, hc_nan, m);
            const auto got = dc.get(ref.size());
            float md = 0.f;
            for (size_t i = 0; i < ref.size(); ++i) {
                CHK(std::isfinite(got[i]));
                md = std::max(md, std::fabs(got[i] - ref[i]));
            }
            CHK(md < 2e-4f);
            ck(cudaGraphExecDestroy(gx), "destroy gx");
            ck(cudaGraphDestroy(gr), "destroy gr");
        }
    }
    std::fprintf(stderr, "ds41-hip: tall-skinny FP32 TN SGEMM fast path (4x4_w8 + 4x8_w4 + capture) OK\n");
}

void test_common_mv_f32() {
    ScopedStream st;
    std::mt19937 rng(4109);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto make_rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (float & x : v) x = dist(rng);
        return v;
    };
    struct Case { int rows, cols, sp; std::vector<int> ncs; std::vector<std::pair<int, int>> offs; };
    const std::vector<Case> cases = {
        {29,  300,  0, {1, 2, 3, 4, 5, 6, 7, 8, 9, 20}, {{0, 0}, {1, 0}, {0, 1}, {1, 1}}},
        {37,  777,  0, {1, 2, 6, 8, 64, 70},            {{0, 0}}},
        {72,  300,  0, {1, 6, 8, 9},                    {{1, 0}, {0, 1}}},
        {72,  301,  0, {1, 2, 6, 8, 13},                {{0, 0}}},
        { 1,    3,  0, {1, 6, 9},                       {{0, 0}}},
        {24, 4096, 16, {1, 2, 3, 4, 5, 6, 7, 8, 9, 20}, {{0, 0}, {1, 0}, {0, 1}}},
        {24, 4097, 16, {1, 2, 6, 8, 9},                 {{0, 0}}},
        { 1,    4,  8, {1, 6, 9},                       {{0, 0}, {0, 1}}},
    };
    for (const auto & tc : cases) {
        const int max_nc = *std::max_element(tc.ncs.begin(), tc.ncs.end());
        const auto hW = make_rnd(size_t(tc.rows) * size_t(tc.cols) + 1);
        const auto hX = make_rnd(size_t(max_nc) * size_t(tc.cols) + 1);
        DevBuf<float> dW{hW.size()}, dX{hX.size()};
        DevBuf<float> dY{size_t(max_nc) * size_t(tc.rows)}, dY1{size_t(tc.rows)};
        DevBuf<float> dPart{tc.sp ? size_t(max_nc) * size_t(tc.rows) * size_t(tc.sp) : 1u};
        dW.put(hW); dX.put(hX);
        auto run = [&](const float * wptr, const float * xptr, float * yptr, int n) {
            if (tc.sp) tqllm_cuda::common::mv_f32_splitk(wptr, xptr, yptr, dPart.p, tc.rows, tc.cols, n, tc.sp, st.s);
            else tqllm_cuda::common::mv_f32(wptr, xptr, yptr, tc.rows, tc.cols, n, st.s);
        };
        for (auto [wo, xo] : tc.offs) {
            for (int nc : tc.ncs) {
                if ((wo || xo) && nc != 6 && nc != 9) continue;
                ck(cudaMemsetAsync(dY.p, 0, size_t(nc) * size_t(tc.rows) * sizeof(float), st.s), "zero dY");
                run(dW.p + wo, dX.p + xo, dY.p, nc);
                ck(cudaStreamSynchronize(st.s), "sync mv_f32");
                const auto got = dY.get(size_t(nc) * size_t(tc.rows));
                if (wo == 0 && xo == 0 && (nc == 1 || nc == 6)) {
                    for (int t = 0; t < nc; ++t) {
                        for (int r = 0; r < tc.rows; ++r) {
                            double ref = 0.0;
                            for (int c = 0; c < tc.cols; ++c)
                                ref += double(hW[size_t(r) * size_t(tc.cols) + size_t(c)]) *
                                       double(hX[size_t(t) * size_t(tc.cols) + size_t(c)]);
                            const float g = got[size_t(t) * size_t(tc.rows) + size_t(r)];
                            CHK(std::isfinite(g));
                            CHK(std::abs(double(g) - ref) <= 1e-4 * std::max(1.0, std::abs(ref)));
                        }
                    }
                }
                if (nc > 1) {
                    for (int t = 0; t < nc; ++t) {
                        ck(cudaMemsetAsync(dY1.p, 0, size_t(tc.rows) * sizeof(float), st.s), "zero dY1");
                        run(dW.p + wo, dX.p + xo + size_t(t) * size_t(tc.cols), dY1.p, 1);
                        ck(cudaStreamSynchronize(st.s), "sync mv_f32 step");
                        const auto step = dY1.get(size_t(tc.rows));
                        for (int r = 0; r < tc.rows; ++r) {
                            const float g = got[size_t(t) * size_t(tc.rows) + size_t(r)];
                            CHK(std::isfinite(g) && fbits(g) == fbits(step[size_t(r)]));
                        }
                    }
                }
            }
        }
    }
    std::fprintf(stderr, "ds41-hip: common mv_f32 & mv_f32_splitk (vec4/scalar/misaligned/0-ULP wave32) OK\n");
}

}  // namespace

int main() {
    if (tqllm::hip_select_wave32_device() < 0) {
        std::puts("SKIP: no wave32 RDNA3/RDNA4 HIP device available");
        return 77;
    }
    try {
        test_ds41_stubs_and_caps();
        test_common_mv_f32();
        test_cublas_sgemm_tn();
        test_moe_cpu_mailbox();
        test_hc_and_basic_kernels();
        test_indexer_and_mqa_and_dspark();
        test_ds41_wmma_idx();
        test_ds41_wmma_mqa();
        test_f32_cpu_ref_parity();
        test_fitq2_end_to_end_parity();
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 1;
    }
    std::puts("PASS: ds41-hip");
    return 0;
}
